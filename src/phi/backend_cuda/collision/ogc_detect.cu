#include <algorithm>
#include <cmath>
#include <cstdint>

#include <cuda_runtime.h>

#include "collision/contact_query.hpp"
#include "nk/contact/contact_identity.hpp"
#include "nk/model/generated/views.hpp"
#include "nk/solve/point_endpoint.hpp"
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/launch_grid.cuh"
#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/op_schema.hpp"
#include "phi/backend_cuda/collision/bvh_work_share.cuh"
#include "phi/backend_cuda/collision/ogc_mesh.cuh"
#include "phi/backend_cuda/collision/ogc_order.cuh"

namespace nuka::phi {
namespace {

constexpr uint32_t kBlockSize = 128u;
constexpr uint32_t kMaxFeatureChunks = 65535u;
constexpr uint32_t kFeatureChunkWaves = 256u;

__device__ bool VertexInTriangle(const collision::MeshSurfaceView& view,
                                 const collision::MeshSurfaceInfo& info,
                                 uint32_t vertex, uint32_t triangle) {
    if (triangle >= info.triangle_count) return false;
    const size_t at = (size_t{info.triangle_offset} + triangle) * 3u;
    return view.triangles[at] == vertex || view.triangles[at + 1u] == vertex ||
           view.triangles[at + 2u] == vertex;
}

// Whether `other` is among the cooked surface neighbours of environment particle `vertex`.
__device__ bool OgcSurfaceNeighbour(const ModelView& model, uint32_t vertex, uint32_t other) {
    uint32_t low = model.particle_surface_neighbour_offsets[vertex];
    uint32_t high = model.particle_surface_neighbour_offsets[vertex + 1u];
    while (low < high) {
        const uint32_t middle = low + (high - low) / 2u;
        const uint32_t value = model.particle_surface_neighbours[middle];
        if (value == other) return true;
        if (value < other) low = middle + 1u;
        else high = middle;
    }
    return false;
}

__global__ void ClearOgcSlotsKernel(OgcDetectParams p, DataView data) {
    const uint32_t item = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = p.env_count * p.slot_capacity;
    if (item >= total) return;
    const uint32_t env = item / p.slot_capacity;
    const uint32_t ordinal = item % p.slot_capacity;
    const size_t slot = size_t{env} * p.slot_stride + p.slot_base + ordinal;
    data.ucontact_count[slot] = 0u;
    data.dat_pair_kind[slot] = 0u;
    if (ordinal == 0u) {
        data.ogc_contact_count[env] = 0u;
        if (p.slot_base == 0u) data.contact_count[env] = 0u;
    }
}

// A source primitive and one target leaf its traversal reached, tested by any free lane of the warp.
struct OgcCandidate {
    uint32_t item;
    uint32_t source_surface;
    uint32_t target_surface;
    uint32_t target;
    float query;
};

__device__ float OgcParticleQuery(const OgcDetectParams& p, const ModelView& model,
                                  const DataView& data, uint32_t env, uint32_t source_surface,
                                  uint32_t target_surface) {
    const float radius = model.particle_surface_self_thickness[source_surface] +
                         model.particle_surface_self_thickness[target_surface];
    const float source_speed = data.particle_surface_max_speed[
        size_t{env} * p.surfaces_per_env + source_surface];
    const float target_speed = data.particle_surface_max_speed[
        size_t{env} * p.surfaces_per_env + target_surface];
    return collision::ContactQueryRadius(radius + p.margin + p.dt * (source_speed + target_speed), p.query_reach);
}

__device__ void OgcEmitParticleFace(const OgcDetectParams& p, const ModelView& model,
                                    const DataView& data, const OgcCandidate& c) {
    const uint32_t item = c.item;
    const uint32_t env = item / p.particles_per_env;
    const uint32_t target_surface = c.target_surface;
    const auto view = OgcParticleView(p, model, data, env);
    const auto target_info = model.particle_surface_info[target_surface];
    const math::Vec3 source = data.particle_pos[item];
    const float query = c.query;
    const uint32_t triangle = c.target;
    const auto feature = collision::OgcFacetFeature(view, target_info,
        model.particle_surface_edges, model.particle_surface_triangle_edges,
        model.particle_surface_edge_info[target_surface],
        {model.particle_surface_vertex_triangle_offsets,
         model.particle_surface_vertex_triangles},
        triangle, source, query);
    if (!(feature.feasible && feature.owner_triangle == triangle &&
          feature.distance <= query && feature.distance > 0.0f)) return;
    const uint32_t source_local = item - env * p.particles_per_env;
    const auto face = OgcParticleFaceMaterial(model, model.particle_self_half_thickness, view, target_info, triangle,
                                              feature.barycentric);
    const float radius = model.particle_self_half_thickness[source_local] + face.half_thickness;
    if (c.source_surface == target_surface) {
        // Features of one surface within their contact distance at rest, and near along the surface, are
        // neighbours, not contacts; rest-close layers of a fold or roll stay contacts.
        const size_t tri_at = (size_t{target_info.triangle_offset} + triangle) * 3u;
        uint32_t corner[3];
        math::Vec3 rest[3];
        for (uint32_t j = 0u; j < 3u; ++j) {
            corner[j] = target_info.vertex_offset + view.triangles[tri_at + j];
            rest[j] = model.particle_rest_pos[corner[j]];
        }
        const math::Vec3 source_rest = model.particle_rest_pos[source_local];
        if ((collision::ClosestTrianglePoint(source_rest, rest[0], rest[1], rest[2]).point - source_rest)
                .LengthSq() < radius * radius &&
            (OgcSurfaceNeighbour(model, source_local, corner[0]) ||
             OgcSurfaceNeighbour(model, source_local, corner[1]) ||
             OgcSurfaceNeighbour(model, source_local, corner[2]))) return;
    }
    const uint32_t ordinal = OgcClaimSlot(p, data, env);
    if (ordinal >= p.slot_capacity) {
        atomicOr(data.env_status + env, kEnvStatusPairOverflow);
        return;
    }
    const uint32_t slot = env * p.slot_stride + p.slot_base + ordinal;
    const size_t at = size_t{slot} * nk::kPairDrivenPtsPerSlot;
    const uint32_t endpoint = env * p.point_endpoints_per_env + p.point_endpoint_first +
                              ordinal * 2u + 1u;
    const uint32_t first = env * p.point_endpoint_terms_per_env + p.point_endpoint_term_first +
                           ordinal * 6u + 3u;
    if (!OgcTriangleEndpoint(p, model, data, env, target_info, triangle,
        feature.barycentric, source, endpoint, first)) return;
    data.ucontact_point[at] = source;
    data.ucontact_witness_a[at] = source;
    data.ucontact_witness_b[at] = feature.point;
    data.ucontact_normal[at] = feature.normal;
    data.ucontact_depth[at] = radius - feature.distance;
    data.ucontact_a[at] = item;
    data.ucontact_b[at] = endpoint;
    data.ucontact_a_kind[at] = nk::kUContactSideParticle;
    data.ucontact_b_kind[at] = nk::kUContactSidePointEndpoint;
    data.ucontact_gen[at] = 1u;
    data.ucontact_law[slot] = nk::kContactLawSpeculative;
    data.ucontact_friction[slot] = fmaxf(model.particle_friction[source_local], face.friction);
    nk::CanonicalContactDescriptor descriptor;
    descriptor.a.type = constraint::CollidableType::Particle;
    descriptor.a.handle = item;
    descriptor.b.type = constraint::CollidableType::ParticleSurface;
    descriptor.b.handle = env * p.surfaces_per_env + target_surface;
    descriptor.feature_a = 0u;
    descriptor.feature_b =
        ((target_info.triangle_offset + triangle) << 2u) | feature.kind;
    descriptor.contact_kind = nk::kContactKindOgcVertexFace;
    descriptor.normal = feature.normal;
    const nk::ContactId id = nk::MakeContactId(descriptor);
    data.ucontact_id_pair[at] = id.pair;
    data.ucontact_id_feature[at] = id.feature;
    data.ucontact_count[slot] = 1u;
    atomicAdd(data.contact_count + env, 1u);
}

__device__ void OgcEmitParticleEdge(const OgcDetectParams& p, const ModelView& model,
                                    const DataView& data, const OgcCandidate& c) {
    const uint32_t env = c.item / p.edges_per_env;
    const uint32_t local_edge = c.item % p.edges_per_env;
    const uint32_t source_surface = c.source_surface, target_surface = c.target_surface;
    const auto view = OgcParticleView(p, model, data, env);
    const auto source_info = model.particle_surface_info[source_surface];
    const auto source_edges = model.particle_surface_edge_info[source_surface];
    const auto target_info = model.particle_surface_info[target_surface];
    const auto target_edges = model.particle_surface_edge_info[target_surface];
    const uint32_t source_edge = local_edge - source_edges.edge_offset;
    const uint32_t target_edge = c.target;
    const auto edge_a = model.particle_surface_edges[local_edge];
    const auto edge_b = model.particle_surface_edges[target_edges.edge_offset + target_edge];
    const float query = c.query;
    const collision::MeshVertexIncidence incidence{
        model.particle_surface_vertex_edge_offsets, model.particle_surface_vertex_edges};
    const auto pair = collision::OgcEdgeContact(
        view, source_info, model.particle_surface_edges, incidence,
        source_edges, source_edge, view, target_info,
        model.particle_surface_edges, incidence, target_edges, target_edge, query);
    if (!(pair.feasible && pair.owner_edge_a == source_edge &&
          pair.owner_edge_b == target_edge &&
          pair.distance <= query && pair.distance > 0.0f)) return;
    const uint32_t vertices_a[2] = {edge_a.vertex0, edge_a.vertex1};
    const uint32_t vertices_b[2] = {edge_b.vertex0, edge_b.vertex1};
    // Each edge's thickness and friction interpolate its vertices at its witness point.
    float radius = 0.0f, mu_a = 0.0f, mu_b = 0.0f;
    for (uint32_t j = 0u; j < 2u; ++j) {
        const float weight_a = j == 0u ? 1.0f - pair.weight_a : pair.weight_a;
        const float weight_b = j == 0u ? 1.0f - pair.weight_b : pair.weight_b;
        radius += weight_a * model.particle_self_half_thickness[source_info.vertex_offset + vertices_a[j]] +
                  weight_b * model.particle_self_half_thickness[target_info.vertex_offset + vertices_b[j]];
    }
    if (source_surface == target_surface) {
        const auto* rest = model.particle_rest_pos;
        const uint32_t a0 = source_info.vertex_offset + vertices_a[0];
        const uint32_t b0 = target_info.vertex_offset + vertices_b[0], b1 = target_info.vertex_offset + vertices_b[1];
        const auto at_rest = collision::OgcClosestSegments(
            rest[a0], rest[source_info.vertex_offset + vertices_a[1]], rest[b0], rest[b1]);
        if ((at_rest.a - at_rest.b).LengthSq() < radius * radius &&
            (OgcSurfaceNeighbour(model, a0, b0) || OgcSurfaceNeighbour(model, a0, b1))) return;
    }
    const uint32_t ordinal = OgcClaimSlot(p, data, env);
    if (ordinal >= p.slot_capacity) {
        atomicOr(data.env_status + env, kEnvStatusPairOverflow);
        return;
    }
    const uint32_t slot = env * p.slot_stride + p.slot_base + ordinal;
    const size_t at = size_t{slot} * nk::kPairDrivenPtsPerSlot;
    const uint32_t endpoint_a = env * p.point_endpoints_per_env + p.point_endpoint_first +
                                ordinal * 2u;
    const uint32_t endpoint_b = endpoint_a + 1u;
    const uint32_t first_a = env * p.point_endpoint_terms_per_env + p.point_endpoint_term_first +
                             ordinal * 6u;
    const uint32_t first_b = first_a + 3u;
    for (uint32_t j = 0u; j < 2u; ++j) {
        const uint32_t local_a = source_info.vertex_offset + vertices_a[j];
        const uint32_t local_b = target_info.vertex_offset + vertices_b[j];
        const float weight_a = j == 0u ? 1.0f - pair.weight_a : pair.weight_a;
        const float weight_b = j == 0u ? 1.0f - pair.weight_b : pair.weight_b;
        mu_a += weight_a * model.particle_friction[local_a];
        mu_b += weight_b * model.particle_friction[local_b];
    }
    const math::Vec3 reaction_point = (pair.point_a + pair.point_b) * 0.5f;
    if (!OgcEdgeEndpoint(p, model, data, env, source_info, edge_a, pair.weight_a,
                         reaction_point, endpoint_a, first_a) ||
        !OgcEdgeEndpoint(p, model, data, env, target_info, edge_b, pair.weight_b,
                         reaction_point, endpoint_b, first_b)) return;
    data.ucontact_point[at] = (pair.point_a + pair.point_b) * 0.5f;
    data.ucontact_witness_a[at] = pair.point_a;
    data.ucontact_witness_b[at] = pair.point_b;
    data.ucontact_normal[at] = pair.normal;
    data.ucontact_depth[at] = radius - pair.distance;
    data.ucontact_a[at] = endpoint_a;
    data.ucontact_b[at] = endpoint_b;
    data.ucontact_a_kind[at] = nk::kUContactSidePointEndpoint;
    data.ucontact_b_kind[at] = nk::kUContactSidePointEndpoint;
    data.ucontact_gen[at] = 1u;
    data.ucontact_law[slot] = nk::kContactLawSpeculative;
    data.ucontact_friction[slot] = fmaxf(mu_a, mu_b);
    nk::CanonicalContactDescriptor descriptor;
    descriptor.a.type = constraint::CollidableType::ParticleSurface;
    descriptor.a.handle = env * p.surfaces_per_env + source_surface;
    descriptor.b.type = constraint::CollidableType::ParticleSurface;
    descriptor.b.handle = env * p.surfaces_per_env + target_surface;
    descriptor.feature_a = source_edges.edge_offset + source_edge;
    descriptor.feature_b = target_edges.edge_offset + target_edge;
    descriptor.contact_kind = nk::kContactKindOgcEdgeEdge;
    descriptor.normal = pair.normal;
    const nk::ContactId id = nk::MakeContactId(descriptor);
    data.ucontact_id_pair[at] = id.pair;
    data.ucontact_id_feature[at] = id.feature;
    data.ucontact_count[slot] = 1u;
    atomicAdd(data.contact_count + env, 1u);
}

__global__ void OgcParticleVertexFaceKernel(OgcDetectParams p, ModelView model,
                                             DataView data) {
    __shared__ OgcCandidate queue[kBlockSize / kWarpLanes][2u * kWarpLanes];
    const uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t item = thread / kTreeShares, share = thread % kTreeShares;
    bool active = item < p.env_count * p.particles_per_env;
    const uint32_t env = item / p.particles_per_env;
    const uint32_t local_particle = item % p.particles_per_env;
    const auto view = OgcParticleView(p, model, data, env);
    // Surfaces partition the vertices, so at most one source surface holds this one.
    uint32_t source_surface = 0u;
    for (; active && source_surface < p.surfaces_per_env; ++source_surface) {
        const auto info = model.particle_surface_info[source_surface];
        if (local_particle >= info.vertex_offset &&
            local_particle - info.vertex_offset < info.vertex_count) break;
    }
    active = active && source_surface < p.surfaces_per_env;
    const auto source_info = active ? model.particle_surface_info[source_surface]
                                    : collision::MeshSurfaceInfo{};
    const uint32_t source_vertex = local_particle - source_info.vertex_offset;
    const math::Vec3 source = active ? data.particle_pos[item] : math::Vec3{};
    uint32_t target_surface = 0u, cursor = 0u, end = 0u;
    collision::MeshSurfaceInfo target_info{};
    float query = 0.0f;
    const auto enter = [&]() {
        cursor = end = 0u;
        if (target_surface >= p.surfaces_per_env) return;
        if (!nkops::ParticleSelfPair(model.particle_surface_self_contact, source_surface, target_surface)) return;
        target_info = model.particle_surface_info[target_surface];
        query = OgcParticleQuery(p, model, data, env, source_surface, target_surface);
        if (!(query > 0.0f) || !collision::MeshSurfaceRangeValid(view, target_info)) return;
        if (!TreeShare(view.nodes + target_info.node_offset, target_info.node_count, share,
                       &cursor, &end))
            atomicOr(data.env_status + env, kEnvStatusContactGeometryUnavailable);
    };
    if (active) enter();
    const auto next = [&](OgcCandidate* candidate) {
        while (target_surface < p.surfaces_per_env) {
            if (cursor >= end) {
                ++target_surface;
                enter();
                continue;
            }
            const auto& node = view.nodes[target_info.node_offset + cursor];
            if (node.escape <= cursor || node.escape > target_info.node_count) {
                atomicOr(data.env_status + env, kEnvStatusContactGeometryUnavailable);
                cursor = end;
                continue;
            }
            if (collision::MeshBoundsDistanceSquared(source, node) > query * query) {
                cursor = node.escape;
                continue;
            }
            ++cursor;
            if (node.triangle == ~0u) continue;
            if (source_surface == target_surface &&
                VertexInTriangle(view, source_info, source_vertex, node.triangle)) continue;
            *candidate = {item, source_surface, target_surface, node.triangle, query};
            return true;
        }
        return false;
    };
    TestInWarpBatches(queue[threadIdx.x / kWarpLanes], active, next,
        [&](const OgcCandidate& c) { OgcEmitParticleFace(p, model, data, c); });
}

__global__ void OgcParticleEdgeEdgeKernel(OgcDetectParams p, ModelView model,
                                           DataView data) {
    __shared__ OgcCandidate queue[kBlockSize / kWarpLanes][2u * kWarpLanes];
    const uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t item = thread / kTreeShares, share = thread % kTreeShares;
    bool active = item < p.env_count * p.edges_per_env;
    const uint32_t env = item / p.edges_per_env;
    const uint32_t local_edge = item % p.edges_per_env;
    const auto view = OgcParticleView(p, model, data, env);
    const auto* edge_nodes = data.particle_surface_edge_nodes +
        size_t{env} * p.edge_nodes_per_env;
    // Surfaces partition the edges, so at most one source surface holds this one.
    uint32_t source_surface = 0u;
    for (; active && source_surface < p.surfaces_per_env; ++source_surface) {
        const auto edges = model.particle_surface_edge_info[source_surface];
        if (local_edge >= edges.edge_offset && local_edge - edges.edge_offset < edges.edge_count)
            break;
    }
    active = active && source_surface < p.surfaces_per_env;
    const auto source_edges = active ? model.particle_surface_edge_info[source_surface]
                                     : collision::MeshEdgeInfo{};
    const uint32_t source_edge = local_edge - source_edges.edge_offset;
    const auto edge_a = active ? model.particle_surface_edges[local_edge] : collision::MeshEdge{};
    math::Vec3 midpoint{};
    float half_length = 0.0f;
    if (active) {
        const auto source_info = model.particle_surface_info[source_surface];
        const math::Vec3 a0 = collision::MeshSurfaceVertex(view, source_info, edge_a.vertex0);
        const math::Vec3 a1 = collision::MeshSurfaceVertex(view, source_info, edge_a.vertex1);
        midpoint = (a0 + a1) * 0.5f;
        half_length = sqrtf((a1 - a0).LengthSq()) * 0.5f;
    }
    uint32_t target_surface = source_surface, cursor = 0u, end = 0u;
    collision::MeshEdgeInfo target_edges{};
    float query = 0.0f, broad_radius = 0.0f;
    const auto enter = [&]() {
        cursor = end = 0u;
        if (target_surface >= p.surfaces_per_env) return;
        if (!nkops::ParticleSelfPair(model.particle_surface_self_contact, source_surface, target_surface)) return;
        target_edges = model.particle_surface_edge_info[target_surface];
        query = OgcParticleQuery(p, model, data, env, source_surface, target_surface);
        if (!(query > 0.0f)) return;
        broad_radius = query + half_length;
        if (!TreeShare(edge_nodes + target_edges.node_offset, target_edges.node_count, share,
                       &cursor, &end))
            atomicOr(data.env_status + env, kEnvStatusContactGeometryUnavailable);
    };
    if (active) enter();
    const auto next = [&](OgcCandidate* candidate) {
        while (target_surface < p.surfaces_per_env) {
            if (cursor >= end) {
                ++target_surface;
                enter();
                continue;
            }
            const auto& node = edge_nodes[target_edges.node_offset + cursor];
            if (node.escape <= cursor || node.escape > target_edges.node_count) {
                atomicOr(data.env_status + env, kEnvStatusContactGeometryUnavailable);
                cursor = end;
                continue;
            }
            if (collision::MeshBoundsDistanceSquared(midpoint, node) >
                broad_radius * broad_radius) {
                cursor = node.escape;
                continue;
            }
            ++cursor;
            if (node.triangle == ~0u) continue;
            const uint32_t target_edge = node.triangle;
            if (target_edge >= target_edges.edge_count) {
                atomicOr(data.env_status + env, kEnvStatusContactGeometryUnavailable);
                cursor = end;
                continue;
            }
            if (source_surface == target_surface && target_edge <= source_edge) continue;
            const auto edge_b = model.particle_surface_edges[
                target_edges.edge_offset + target_edge];
            if (source_surface == target_surface &&
                (edge_a.vertex0 == edge_b.vertex0 || edge_a.vertex0 == edge_b.vertex1 ||
                 edge_a.vertex1 == edge_b.vertex0 || edge_a.vertex1 == edge_b.vertex1)) continue;
            *candidate = {item, source_surface, target_surface, target_edge, query};
            return true;
        }
        return false;
    };
    TestInWarpBatches(queue[threadIdx.x / kWarpLanes], active, next,
        [&](const OgcCandidate& c) { OgcEmitParticleEdge(p, model, data, c); });
}

struct SphereFaceCandidate {
    uint32_t env, body, surface, triangle;
    float query;
};

__global__ void OgcSphereFaceKernel(OgcDetectParams p, ModelView model, DataView data) {
    __shared__ SphereFaceCandidate queue[kBlockSize / kWarpLanes][2u * kWarpLanes];
    const uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t item = thread / kTreeShares, share = thread % kTreeShares;
    const uint32_t pairs = p.bodies_per_env * p.surfaces_per_env;
    const uint32_t env = item / pairs;
    const uint32_t body = item % pairs / p.surfaces_per_env;
    const uint32_t surface = item % p.surfaces_per_env;
    bool active = env < p.env_count;
    const auto shape = active ? nkops::LoadPrimShape(model.shape_table, body) : nkops::PrimShapeDev{};
    active = active && shape.kind == collision::kShapeSphere && (shape.contype | shape.conaffinity) != 0u;
    const auto view = OgcParticleView(p, model, data, env);
    const auto info = model.particle_surface_info[surface];
    const auto center = active ? data.body_pose[size_t{env} * p.bodies_per_env + body].position : math::Vec3{};
    uint32_t cursor = 0u, end = 0u;
    float query = 0.0f;
    if (active) {
        active = collision::MeshSurfaceRangeValid(view, info);
        const float speed = data.particle_surface_max_speed[size_t{env} * p.surfaces_per_env + surface];
        query = shape.params[0] + collision::ContactQueryRadius(collision::ContactMotionRadius(
            model.particle_surface_thickness[surface] + p.margin, p.dt, speed,
            OgcBodySpeed(p, data, env, body), p.relaxation), p.query_reach);
        if (active && !TreeShare(view.nodes + info.node_offset, info.node_count, share, &cursor, &end)) {
            atomicOr(data.env_status + env, kEnvStatusContactGeometryUnavailable);
            active = false;
        }
    }
    const auto next = [&](SphereFaceCandidate* candidate) {
        while (cursor < end) {
            const auto node = view.nodes[info.node_offset + cursor];
            if (node.escape <= cursor || node.escape > info.node_count) {
                atomicOr(data.env_status + env, kEnvStatusContactGeometryUnavailable);
                cursor = end;
                return false;
            }
            if (collision::MeshBoundsDistanceSquared(center, node) > query * query) {
                cursor = node.escape;
                continue;
            }
            ++cursor;
            if (node.triangle == ~0u) continue;
            *candidate = {env, body, surface, node.triangle, query};
            return true;
        }
        return false;
    };
    TestInWarpBatches(queue[threadIdx.x / kWarpLanes], active, next, [&](const SphereFaceCandidate& c) {
        const auto target_view = OgcParticleView(p, model, data, c.env);
        const auto target_info = model.particle_surface_info[c.surface];
        const auto source = data.body_pose[size_t{c.env} * p.bodies_per_env + c.body].position;
        const auto feature = collision::OgcFacetFeature(target_view, target_info, model.particle_surface_edges,
            model.particle_surface_triangle_edges, model.particle_surface_edge_info[c.surface],
            {model.particle_surface_vertex_triangle_offsets, model.particle_surface_vertex_triangles},
            c.triangle, source, c.query);
        if (!feature.feasible || feature.owner_triangle != c.triangle ||
            !(feature.distance >= 0.0f && feature.distance <= c.query)) return;
        const uint32_t ordinal = OgcClaimSlot(p, data, c.env);
        if (ordinal >= p.slot_capacity) return;
        const auto face = OgcParticleFaceMaterial(model, model.particle_half_thickness,
            target_view, target_info, c.triangle, feature.barycentric);
        const auto sphere = nkops::LoadPrimShape(model.shape_table, c.body);
        const float friction = scene::ParticleBodyFriction(face.friction,
            OgcBodyFriction(model, data, c.body, c.env, p.num_material_buckets));
        OgcEmitMixedFace(p, model, data, c.env, ordinal, false, 0u, c.body, 0u,
            true, c.surface, c.surface, target_info, c.triangle, source,
            sphere.params[0] + face.half_thickness, friction, feature, sphere.params[0]);
    });
}

__global__ void FinalizeOgcCountKernel(OgcDetectParams p, DataView data) {
    const uint64_t env = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (env >= p.env_count) return;
    const uint32_t count = data.ogc_contact_count[env];
    data.ogc_contact_count[env] = min(count, p.slot_capacity);
    if (count > p.slot_capacity) atomicOr(data.env_status + env, kEnvStatusPairOverflow);
}

Status OpOgcDetect(const ModelView& model, const DataView& data,
                   const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const OgcDetectParams*>(params);
    if (!p || !(p->dt > 0.0f) || !std::isfinite(p->dt) ||
        !(p->relaxation > 0.0f && p->relaxation < 1.0f) ||
        !(p->margin >= 0.0f) || !std::isfinite(p->margin)) return Status::InvalidArgument;
    const bool mixed = p->mesh_vertex_sources > 0u || p->mesh_edge_sources > 0u;
    const bool body_surfaces = p->bodies_per_env > 0u && p->surfaces_per_env > 0u;
    if (p->slot_capacity == 0u ||
        (p->surfaces_per_env == 0u && !mixed) || p->env_count == 0u)
        return Status::Ok;
    if (p->slot_base > p->slot_stride ||
        p->slot_capacity > p->slot_stride - p->slot_base ||
        (p->surfaces_per_env > 0u &&
            (p->point_endpoint_first + uint64_t{p->slot_capacity} * 2u > p->point_endpoints_per_env ||
             p->point_endpoint_term_first + uint64_t{p->slot_capacity} * 6u > p->point_endpoint_terms_per_env ||
             !data.point_endpoint_ranges || !data.point_endpoint_terms || !model.particle_surface_info ||
             (p->triangles_per_env > 0u && (!model.particle_surface_triangles ||
                                           !data.particle_surface_nodes ||
                                           !model.particle_surface_triangle_edges)) ||
             (p->edges_per_env > 0u && (!model.particle_surface_edges ||
                                       !data.particle_surface_edge_nodes)) ||
             !model.particle_surface_edge_info || !model.particle_surface_thickness ||
             !model.particle_half_thickness || !model.particle_friction || !model.particle_rest_pos ||
             !model.particle_surface_neighbour_offsets || !data.particle_pos ||
             !data.particle_surface_max_speed)) ||
        (body_surfaces && (!model.shape_table || !data.body_pose || !data.body_aabb_lo ||
            !data.body_aabb_hi || !data.body_linear_velocity || !data.body_angular_velocity || !data.mat_buckets)) ||
        (mixed && (!model.mesh_surface_info || !model.mesh_edge_info ||
                   !model.mesh_triangles || !model.mesh_bvh_nodes ||
                   !model.mesh_edges || !model.mesh_edge_nodes ||
                   !model.mesh_triangle_edges || !model.hull_verts ||
                   (p->mesh_vertex_sources > 0u && !model.mesh_vertex_sources) ||
                   (p->mesh_edge_sources > 0u && !model.mesh_edge_sources) ||
                   !model.shape_table || !data.body_pose ||
                   !data.body_aabb_lo || !data.body_aabb_hi ||
                   !data.body_linear_velocity || !data.body_angular_velocity ||
                   !data.dat_body_speed ||
                   !data.mat_buckets ||
                   (p->excluded_pairs > 0u && !model.excluded_pairs) ||
                   (p->articulations_per_env > 0u &&
                    (!model.link_to_articulation || !model.articulation_link_offset ||
                     !model.articulation_link_count || !model.parent_link ||
                     !model.joint_type || !model.link_local_pose || !model.parent_offset ||
                     !model.link_geom_kind || !model.link_geom_local ||
                     !model.mesh_vertex_reach || !data.q || !data.qdot ||
                     !data.joint_angular_velocity || !data.dat_joint_rate)))) ||
        !data.ogc_contact_count || !data.contact_count ||
        !data.ucontact_count || !data.ucontact_point || !data.ucontact_normal ||
        !data.ucontact_witness_a || !data.ucontact_witness_b ||
        !data.ucontact_depth || !data.ucontact_a || !data.ucontact_b ||
        !data.ucontact_a_kind || !data.ucontact_b_kind || !data.ucontact_gen ||
        !data.ucontact_law || !data.ucontact_friction ||
        !data.ucontact_id_pair || !data.ucontact_id_feature || !data.env_status ||
        !data.dat_pair_kind || !data.dat_pair_owner_a || !data.dat_pair_owner_b ||
        !data.dat_pair_feature_a || !data.dat_pair_feature_b)
        return Status::InvalidArgument;
    const uint64_t slots = uint64_t{p->env_count} * p->slot_capacity;
    const uint64_t particles = uint64_t{p->env_count} * p->particles_per_env;
    const uint64_t edges = uint64_t{p->env_count} * p->edges_per_env;
    const uint64_t vertices = uint64_t{p->env_count} *
        (p->particles_per_env + p->mesh_vertex_sources);
    const uint64_t mixed_edges = uint64_t{p->env_count} *
        (p->edges_per_env + p->mesh_edge_sources);
    const uint64_t sources = uint64_t{p->env_count} *
        (p->particles_per_env + p->edges_per_env +
         (mixed ? p->particles_per_env + p->edges_per_env +
                  p->mesh_vertex_sources + p->mesh_edge_sources : 0u));
    const uint64_t surfaces = uint64_t{p->surfaces_per_env} + p->bodies_per_env;
    const uint64_t mixed_pairs = uint64_t{p->env_count} * surfaces * surfaces;
    const uint64_t body_surface_pairs = uint64_t{p->env_count} * p->bodies_per_env * p->surfaces_per_env;
    const uint64_t links = uint64_t{p->env_count} * p->links_per_env;
    if (slots > UINT32_MAX || particles + edges > UINT32_MAX ||
        particles > UINT32_MAX / kTreeShares || edges > UINT32_MAX / kTreeShares ||
        vertices > UINT32_MAX || mixed_edges > UINT32_MAX || sources > UINT32_MAX ||
        links > UINT32_MAX || mixed_pairs > UINT32_MAX / kTreeShares ||
        body_surface_pairs > UINT32_MAX / kTreeShares)
        return Status::InvalidArgument;
    if (slots > static_cast<uint64_t>(std::numeric_limits<int>::max()) || !data.contact_cache_scratch ||
        p->workspace_bytes <= ogc_order::Layout(static_cast<uint32_t>(slots)).temp_offset)
        return Status::InvalidArgument;
    LaunchCuda(ClearOgcSlotsKernel,
               dim3((static_cast<uint32_t>(slots) + kBlockSize - 1u) / kBlockSize),
               dim3(kBlockSize), 0u, stream, *p, data);
    if (mixed && p->articulations_per_env > 0u && links > 0u)
        LaunchCuda(OgcJointRateKernel,
                   dim3((static_cast<uint32_t>(links) + kBlockSize - 1u) / kBlockSize),
                   dim3(kBlockSize), 0u, stream, *p, model, data);
    if (mixed && p->bodies_per_env > 0u)
        LaunchCuda(OgcBodySpeedKernel,
                   dim3((p->env_count * p->bodies_per_env + kBlockSize - 1u) / kBlockSize),
                   dim3(kBlockSize), 0u, stream, *p, data);
    if (p->surfaces_per_env == 0u && p->ogc_body_pairs == 0u)
        return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
    if (particles > 0u)
        LaunchCuda(OgcParticleVertexFaceKernel,
                   dim3((static_cast<uint32_t>(particles) * kTreeShares + kBlockSize - 1u) / kBlockSize),
                   dim3(kBlockSize), 0u, stream, *p, model, data);
    if (edges > 0u)
        LaunchCuda(OgcParticleEdgeEdgeKernel,
                   dim3((static_cast<uint32_t>(edges) * kTreeShares + kBlockSize - 1u) / kBlockSize),
                   dim3(kBlockSize), 0u, stream, *p, model, data);
    if (body_surfaces)
        LaunchCuda(OgcSphereFaceKernel,
                   dim3((static_cast<uint32_t>(body_surface_pairs) * kTreeShares + kBlockSize - 1u) / kBlockSize),
                   dim3(kBlockSize), 0u, stream, *p, model, data);
    // Each pair's source features split into block-sized chunks; a pair block without nearby targets exits
    // after its screen, so the chunks may take up to kFeatureChunkWaves resident waves.
    const uint32_t pair_blocks = p->env_count * static_cast<uint32_t>(surfaces) *
        ((static_cast<uint32_t>(surfaces) + kWarpLanes - 1u) / kWarpLanes);
    const auto chunks = [&](auto kernel, uint32_t features, uint32_t* count) {
        uint32_t resident = 0u;
        const cudaError_t status = ResidentGridSize(kernel, kBlockSize, 0u, UINT32_MAX, &resident);
        const uint32_t wanted = (features + kBlockSize - 1u) / kBlockSize;
        const uint64_t budget = uint64_t{resident} * kFeatureChunkWaves / std::max(pair_blocks, 1u);
        *count = static_cast<uint32_t>(std::max<uint64_t>(1u, std::min<uint64_t>({wanted, budget, kMaxFeatureChunks})));
        return status;
    };
    uint32_t vertex_chunks = 1u, edge_chunks = 1u;
    if (chunks(OgcMixedVertexFaceKernel, p->surface_vertex_max, &vertex_chunks) != cudaSuccess ||
        chunks(OgcMixedEdgeEdgeKernel, p->surface_edge_max, &edge_chunks) != cudaSuccess)
        return Status::Failed;
    if (mixed && vertices > 0u)
        LaunchCuda(OgcMixedVertexFaceKernel, dim3(pair_blocks, vertex_chunks),
                   dim3(kBlockSize), 0u, stream, *p, model, data);
    if (mixed && mixed_edges > 0u)
        LaunchCuda(OgcMixedEdgeEdgeKernel, dim3(pair_blocks, edge_chunks),
                   dim3(kBlockSize), 0u, stream, *p, model, data);
    LaunchCuda(FinalizeOgcCountKernel,
               dim3((p->env_count - 1u) / kBlockSize + 1u),
               dim3(kBlockSize), 0u, stream, *p, data);
    // Slot order follows the contact records, not the order in which threads claimed slots.
    const ogc_order::Workspace workspace(data.contact_cache_scratch, p->workspace_bytes,
                                         static_cast<uint32_t>(slots));
    if (ogc_order::Canonicalize(*p, data, workspace, stream) != cudaSuccess) return Status::Failed;
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace

uint64_t OgcOrderScratchBytes(uint32_t slot_capacity, uint32_t env_count) {
    return ogc_order::ScratchBytes(slot_capacity, env_count);
}

void RegisterNkOgcDetectOps() {
    SetCudaOp(NkOp::OgcDetect, &OpOgcDetect);
}

}  // namespace nuka::phi
