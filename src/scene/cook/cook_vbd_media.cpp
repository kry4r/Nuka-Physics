// Host cooking for vertex-block deformable media (cloth, tetrahedra, and cables).

#include "scene/cook/cook_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "import/cooker/mesh_surface_cooker.hpp"
#include "nk/solve/vertex_block_hierarchy.hpp"
#include "nk/solve/vertex_block_schedule.hpp"
#include "runtime/soft/cloth_topology.hpp"
#include "runtime/soft/tetmesh_topology.hpp"
#include "scene/asset/nka.hpp"

namespace nuka::scene::cook {

static_assert(static_cast<uint32_t>(MembraneLaw::Stvk) == nk::kVbdMembraneStvk &&
              static_cast<uint32_t>(MembraneLaw::NeoHookean) == nk::kVbdMembraneNeoHookean);

namespace {

struct CableLayout {
    uint32_t chain = 0u;
    uint32_t slab = 0u;
};

CableLayout CableParticleLayout(const MediaRecord& media) {
    const MediaRecord::CableLine& c = media.cable_line;
    CableLayout out;
    if (c.segments < 1u || c.radius <= 0.0f) return out;
    out.chain = c.segments + 1u;
    const math::Vec3& he = c.slab.half_extents;
    if (he.x > 0.0f && he.y > 0.0f && he.z > 0.0f) out.slab = 8u;
    return out;
}

std::array<math::Vec3, 8> CableSlabCorners(const MediaRecord::CableLine& c) {
    const math::Vec3& he = c.slab.half_extents;
    const math::Vec3 center = c.end - math::Vec3{0.0f, 0.0f, he.z};
    std::array<math::Vec3, 8> corners{};
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float sx = (k & 1u) ? 1.0f : -1.0f;
        const float sy = (k & 2u) ? 1.0f : -1.0f;
        const float sz = (k & 4u) ? 1.0f : -1.0f;
        corners[k] = center + math::Vec3{sx * he.x, sy * he.y, sz * he.z};
    }
    return corners;
}

std::vector<uint32_t> CableSlabBoxTriangles(uint32_t base) {
    static const uint32_t faces[6][4] = {
        {0u, 4u, 6u, 2u}, {1u, 3u, 7u, 5u},
        {0u, 1u, 5u, 4u}, {2u, 6u, 7u, 3u},
        {0u, 2u, 3u, 1u}, {4u, 5u, 7u, 6u},
    };
    std::vector<uint32_t> tris;
    tris.reserve(36u);
    for (const auto& f : faces) {
        tris.insert(tris.end(), {base + f[0], base + f[1], base + f[2]});
        tris.insert(tris.end(), {base + f[0], base + f[2], base + f[3]});
    }
    return tris;
}

struct ClothGeometry {
    std::vector<math::Vec3> rest;
    std::vector<runtime::soft::ClothTriangle> triangles;
    std::vector<std::array<math::Vec3, 3>> material_faces;
    std::map<std::pair<uint32_t, uint32_t>, float> hinge_rest;
};

NkaMesh ReadClothMesh(const AssetRef& ref) {
    const auto bytes = NkaFile::Open(ref.nka_path).LoadChunk(ref.fourcc, ref.index);
    NkaMesh mesh;
    if (ref.fourcc == NkaTagMesh()) mesh = DecodeMesh(bytes);
    else if (ref.fourcc == NkaTagCmsh())
        DecodeCollisionMesh(bytes, mesh.positions, mesh.indices);
    else throw std::invalid_argument("Cloth requires a MESH or CMSH asset");
    if (mesh.positions.empty() || mesh.positions.size() % 3u != 0u ||
        mesh.indices.empty() || mesh.indices.size() % 3u != 0u)
        throw std::invalid_argument("Cloth asset requires vertices and triangle indices");
    return mesh;
}

ClothGeometry BuildClothGeometry(const MediaRecord& media) {
    ClothGeometry out;
    if (!media.baked.Empty()) {
        const NkaMesh mesh = ReadClothMesh(media.baked);
        const auto& local = media.cloth_mesh.local_transform;
        const auto& q = local.rotation;
        const float qnorm2 = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
        if (!std::isfinite(qnorm2) || std::abs(qnorm2 - 1.0f) > 1.0e-4f)
            throw std::invalid_argument("Cloth mesh rotation must be a unit quaternion");
        out.rest.reserve(mesh.positions.size() / 3u);
        for (size_t i = 0u; i < mesh.positions.size(); i += 3u) {
            const auto p = local.TransformPoint({mesh.positions[i], mesh.positions[i + 1u],
                                                 mesh.positions[i + 2u]});
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                throw std::invalid_argument("Cloth mesh contains a non-finite vertex");
            out.rest.push_back(p);
        }
        std::vector<uint8_t> used(out.rest.size(), 0u);
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> edges;
        std::set<std::array<uint32_t, 3>> faces;
        for (size_t i = 0u; i < mesh.indices.size(); i += 3u) {
            const uint32_t a = mesh.indices[i], b = mesh.indices[i + 1u], c = mesh.indices[i + 2u];
            if (a >= out.rest.size() || b >= out.rest.size() || c >= out.rest.size() ||
                a == b || a == c || b == c)
                throw std::invalid_argument("Cloth asset has an invalid triangle");
            const float area2 = (out.rest[b] - out.rest[a]).Cross(out.rest[c] - out.rest[a]).Length();
            if (!(area2 > 0.0f) || !std::isfinite(area2))
                throw std::invalid_argument("Cloth asset has a degenerate triangle");
            std::array<uint32_t, 3> sorted{a, b, c};
            std::sort(sorted.begin(), sorted.end());
            if (!faces.insert(sorted).second)
                throw std::invalid_argument("Cloth asset has duplicate faces");
            const uint32_t ids[] = {a, b, c};
            for (uint32_t j = 0; j < 3u; ++j) {
                const uint32_t u = ids[j], v = ids[(j + 1u) % 3u];
                used[u] = 1u;
                auto& count = edges[{std::min(u, v), std::max(u, v)}];
                if (++count > 2u)
                    throw std::invalid_argument("Cloth asset must have manifold edges");
            }
            out.triangles.push_back({{a, b, c}});
        }
        if (std::find(used.begin(), used.end(), uint8_t{0}) != used.end())
            throw std::invalid_argument("Cloth asset contains vertices without faces");
        if (!media.cloth_mesh.material_mesh.Empty()) {
            const auto pattern = ReadClothMesh(media.cloth_mesh.material_mesh);
            if (pattern.indices.size() != mesh.indices.size())
                throw std::invalid_argument("Cloth material faces must correspond to the surface corners");
            for (size_t i = 0u; i < pattern.indices.size(); i += 3u) {
                std::array<math::Vec3, 3> face;
                for (size_t j = 0u; j < 3u; ++j) {
                    const size_t vertex = pattern.indices[i + j];
                    if (vertex >= pattern.positions.size() / 3u)
                        throw std::invalid_argument("Cloth material vertex is out of range");
                    face[j] = {pattern.positions[3u * vertex], pattern.positions[3u * vertex + 1u],
                               pattern.positions[3u * vertex + 2u]};
                    if (!std::isfinite(face[j].x) || !std::isfinite(face[j].y) || face[j].z != 0.0f)
                        throw std::invalid_argument("Cloth material coordinates must be finite planar metres");
                }
                const float area2 = (face[1] - face[0]).Cross(face[2] - face[0]).Length();
                if (!(area2 > 0.0f) || !std::isfinite(area2))
                    throw std::invalid_argument("Cloth material face is degenerate");
                out.material_faces.push_back(face);
            }
        }
        std::vector<uint32_t> original;
        original.reserve(out.triangles.size() * 3u);
        for (const auto& triangle : out.triangles)
            original.insert(original.end(), {triangle.v[0], triangle.v[1], triangle.v[2]});
        const auto oriented = import::cooker::OrientMeshWinding(
            reinterpret_cast<const float*>(out.rest.data()), static_cast<uint32_t>(out.rest.size()),
            original.data(), static_cast<uint32_t>(out.triangles.size()), false);
        for (size_t face = 0u; face < out.triangles.size(); ++face) {
            const size_t at = face * 3u;
            for (size_t corner = 0u; corner < 3u; ++corner)
                out.triangles[face].v[corner] = oriented[at + corner];
            if (!out.material_faces.empty() && oriented[at + 1u] != original[at + 1u])
                std::swap(out.material_faces[face][1], out.material_faces[face][2]);
        }
        if (!media.cloth_mesh.hinge_rest_angles.empty()) {
            std::map<std::pair<uint32_t, uint32_t>, bool> rewound;
            for (size_t face = 0u; face < out.triangles.size(); ++face) {
                const auto& v = out.triangles[face].v;
                for (uint32_t j = 0u; j < 3u; ++j)
                    rewound.try_emplace({std::min(v[j], v[(j + 1u) % 3u]), std::max(v[j], v[(j + 1u) % 3u])},
                                        oriented[face * 3u + 1u] != original[face * 3u + 1u]);
            }
            for (const auto& hinge : media.cloth_mesh.hinge_rest_angles) {
                const auto edge = std::make_pair(std::min(hinge.a, hinge.b), std::max(hinge.a, hinge.b));
                const auto found = rewound.find(edge);
                if (found == rewound.end() || edges.at(edge) != 2u || !std::isfinite(hinge.angle))
                    throw std::invalid_argument("Cloth hinge rest angle needs a finite angle on an interior edge");
                if (!out.hinge_rest.emplace(edge, found->second ? -hinge.angle : hinge.angle).second)
                    throw std::invalid_argument("Cloth hinge rest angles repeat an edge");
            }
        }
        return out;
    }
    if (!media.cloth_mesh.hinge_rest_angles.empty())
        throw std::invalid_argument("Cloth hinge rest angles need a baked cloth mesh");
    const auto& g = media.cloth_grid;
    if (g.nx < 2u || g.ny < 2u || g.spacing <= 0.0f) return out;
    const float x0 = g.origin.x - 0.5f * static_cast<float>(g.nx - 1u) * g.spacing;
    const float y0 = g.origin.y - 0.5f * static_cast<float>(g.ny - 1u) * g.spacing;
    for (uint32_t j = 0u; j < g.ny; ++j)
        for (uint32_t i = 0u; i < g.nx; ++i)
            out.rest.push_back({x0 + static_cast<float>(i) * g.spacing,
                                y0 + static_cast<float>(j) * g.spacing, g.origin.z});
    const auto idx = [nx = g.nx](uint32_t i, uint32_t j) { return j * nx + i; };
    for (uint32_t j = 0u; j + 1u < g.ny; ++j)
        for (uint32_t i = 0u; i + 1u < g.nx; ++i) {
            out.triangles.push_back({{idx(i, j), idx(i + 1u, j), idx(i + 1u, j + 1u)}});
            out.triangles.push_back({{idx(i, j), idx(i + 1u, j + 1u), idx(i, j + 1u)}});
        }
    return out;
}

NkaTetMesh ReadTetGeometry(const MediaRecord& media) {
    if (!media.baked.Empty()) {
        if (media.baked.fourcc != NkaTagTets()) throw std::invalid_argument("Tetrahedra require a TETS asset");
        return DecodeTetMesh(NkaFile::Open(media.baked.nka_path).LoadChunk(NkaTagTets(), media.baked.index));
    }
    const auto& s = media.tet_sphere;
    if (!(s.radius > 0 && s.cell_len > 0 && s.cells >= 2))
        throw std::invalid_argument("Tetrahedra require a baked mesh or a valid sphere lattice");
    const auto lattice = runtime::soft::BuildSphereTetLattice(s.center, s.radius, s.cells, s.cell_len);
    NkaTetMesh mesh;
    for (const auto& p : lattice.rest) mesh.positions.insert(mesh.positions.end(), {p.x, p.y, p.z});
    for (const auto& t : lattice.tets) mesh.indices.insert(mesh.indices.end(), t.v, t.v + 4);
    return mesh;
}

void SetTetRest(nk::VbdElement& element, const NkaTetMesh& mesh, size_t tet, float mu, float lambda) {
    double dm[3][3];
    if (!mesh.rest_inverse.empty()) {
        const float* a = mesh.rest_inverse.data() + 9u * tet;
        const double c[3][3] = {
            {double(a[4]) * a[8] - double(a[5]) * a[7], double(a[2]) * a[7] - double(a[1]) * a[8],
             double(a[1]) * a[5] - double(a[2]) * a[4]},
            {double(a[5]) * a[6] - double(a[3]) * a[8], double(a[0]) * a[8] - double(a[2]) * a[6],
             double(a[2]) * a[3] - double(a[0]) * a[5]},
            {double(a[3]) * a[7] - double(a[4]) * a[6], double(a[1]) * a[6] - double(a[0]) * a[7],
             double(a[0]) * a[4] - double(a[1]) * a[3]}};
        const double det = double(a[0]) * c[0][0] + double(a[1]) * c[1][0] + double(a[2]) * c[2][0];
        if (!(std::isfinite(det) && det != 0)) throw std::invalid_argument("Singular tetrahedron rest inverse");
        for (size_t i = 0; i < 3; ++i)
            for (size_t j = 0; j < 3; ++j) dm[i][j] = c[i][j] / det;
    } else {
        const auto& rest = mesh.rest_positions.empty() ? mesh.positions : mesh.rest_positions;
        for (size_t i = 0; i < 3; ++i)
            for (size_t j = 0; j < 3; ++j)
                dm[i][j] = double(rest[3u * element.vertex[j + 1u] + i]) - rest[3u * element.vertex[0] + i];
    }
    double q0[3], q1[3];
    const double a = std::sqrt(dm[0][0] * dm[0][0] + dm[1][0] * dm[1][0] + dm[2][0] * dm[2][0]);
    if (!(a > 0 && std::isfinite(a))) throw std::invalid_argument("Degenerate tetrahedron rest edge");
    double b = 0, c = 0;
    for (size_t i = 0; i < 3; ++i) {
        q0[i] = dm[i][0] / a;
        b += q0[i] * dm[i][1];
        c += q0[i] * dm[i][2];
    }
    double norm = 0;
    for (size_t i = 0; i < 3; ++i) {
        q1[i] = dm[i][1] - b * q0[i];
        norm += q1[i] * q1[i];
    }
    const double d = std::sqrt(norm);
    if (!(d > 0 && std::isfinite(d))) throw std::invalid_argument("Degenerate tetrahedron rest face");
    double h = 0;
    for (size_t i = 0; i < 3; ++i) {
        q1[i] /= d;
        h += q1[i] * dm[i][2];
    }
    const double n[3] = {q0[1] * q1[2] - q0[2] * q1[1], q0[2] * q1[0] - q0[0] * q1[2],
                         q0[0] * q1[1] - q0[1] * q1[0]};
    const double f = n[0] * dm[0][2] + n[1] * dm[1][2] + n[2] * dm[2][2];
    if (!(f != 0 && std::isfinite(f))) throw std::invalid_argument("Degenerate tetrahedron rest volume");
    nk::vbd::TetRest::Set(element, float(1 / a), float(-b / (a * d)), float((b * h - c * d) / (a * d * f)),
                          float(1 / d), float(-h / (d * f)), float(1 / f), mu, lambda);
    for (float v : element.rest)
        if (!std::isfinite(v))
            throw std::invalid_argument("Tetrahedron rest metric exceeds float range");
    if (!(nk::vbd::TetRest(element).Volume() > 0 && std::isfinite(nk::vbd::TetRest(element).Volume())))
        throw std::invalid_argument("Tetrahedron rest volume exceeds float range");
}

}  // namespace

namespace detail {

void SetParticleOgcCapacity(nk::ModelCapacities& cap, uint32_t cloth_vertices) {
    const bool has_body_mesh = cap.mesh_vertex_source_count > 0u ||
                               cap.mesh_edge_source_count > 0u;
    const uint64_t cloth_sources = uint64_t{cloth_vertices} +
                                   cap.particle_surface_edges_per_env + cap.ogc_surface_reserve_per_env;
    const uint64_t body_features = uint64_t{cap.mesh_vertex_source_count} +
                                   cap.mesh_edge_source_count;
    const uint64_t ogc_slots = cloth_sources +
        (has_body_mesh ? cloth_sources + body_features : 0u);
    if (ogc_slots > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("mesh contact capacity exceeds device indexing");
    cap.ogc_contacts_per_env = cap.particle_surfaces_per_env > 0u || has_body_mesh
        ? static_cast<uint32_t>(ogc_slots) : 0u;
}

// Rest edge paths bound each self-contacting vertex's local surface neighbourhood.
void SetParticleSurfaceNeighbours(nk::Model::ModelParticles& mp, nk::ModelCapacities& cap) {
    mp.surface_neighbour_offsets.clear();
    mp.surface_neighbours.clear();
    cap.particle_surface_neighbours_per_env = 0u;
    if (mp.surface_info.empty()) return;
    std::vector<std::vector<uint32_t>> lists(mp.initial_pos.size());
    std::vector<float> distance;
    std::vector<uint32_t> reached;
    using Entry = std::pair<float, uint32_t>;
    for (size_t surface = 0u; surface < mp.surface_info.size(); ++surface) {
        if (mp.surface_self_contact[surface] == 0u) continue;
        const auto& edges = mp.surface_edge_info[surface];
        const uint32_t begin = edges.vertex_offset, count = mp.surface_info[surface].vertex_count;
        std::vector<std::vector<std::pair<uint32_t, float>>> adjacent(count);
        float longest = 0.0f;
        for (uint32_t e = 0u; e < edges.edge_count; ++e) {
            const auto& edge = mp.surface_edges[edges.edge_offset + e];
            const float length = (mp.initial_pos[begin + edge.vertex1] - mp.initial_pos[begin + edge.vertex0]).Length();
            adjacent[edge.vertex0].push_back({edge.vertex1, length});
            adjacent[edge.vertex1].push_back({edge.vertex0, length});
            longest = std::max(longest, length);
        }
        const float reach = 2.0f * (2.0f * mp.surface_self_thickness[surface] + longest);
        distance.assign(count, INFINITY);
        for (uint32_t source = 0u; source < count; ++source) {
            std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
            distance[source] = 0.0f;
            reached.assign(1u, source);
            queue.push({0.0f, source});
            while (!queue.empty()) {
                const auto [at, vertex] = queue.top();
                queue.pop();
                if (at > distance[vertex]) continue;
                for (const auto& [next, length] : adjacent[vertex]) {
                    const float along = at + length;
                    if (!(along <= reach) || !(along < distance[next])) continue;
                    if (distance[next] == INFINITY) reached.push_back(next);
                    distance[next] = along;
                    queue.push({along, next});
                }
            }
            auto& list = lists[begin + source];
            for (const uint32_t vertex : reached) {
                list.push_back(begin + vertex);
                distance[vertex] = INFINITY;
            }
            std::sort(list.begin(), list.end());
        }
    }
    mp.surface_neighbour_offsets.reserve(lists.size() + 1u);
    mp.surface_neighbour_offsets.push_back(0u);
    for (const auto& list : lists) {
        mp.surface_neighbours.insert(mp.surface_neighbours.end(), list.begin(), list.end());
        if (mp.surface_neighbours.size() > std::numeric_limits<uint32_t>::max())
            throw std::invalid_argument("particle surface neighbours exceed device indexing");
        mp.surface_neighbour_offsets.push_back(static_cast<uint32_t>(mp.surface_neighbours.size()));
    }
    cap.particle_surface_neighbours_per_env = static_cast<uint32_t>(mp.surface_neighbours.size());
}

void StageVertexBlocks(nk::Model& model, const VbdCookInput& in, uint32_t particle_base) {
    nk::Model::ModelParticles& mp = model.particles;
    nk::ModelCapacities& cap = model.capacities;
    if (uint64_t{in.vbd_begin} + in.vbd_count > in.positions.size())
        throw std::invalid_argument("vertex-block range exceeds its soft particles");
    mp.vbd_elements.clear();
    for (nk::VbdElement element : in.vbd_elements) {
        for (uint32_t j = 0u; j < nk::VbdElementVertexCount(element.kind); ++j) {
            if (element.vertex[j] < in.vbd_begin || element.vertex[j] - in.vbd_begin >= in.vbd_count)
                throw std::invalid_argument("vertex-block element leaves its vertex range");
            element.vertex[j] -= in.vbd_begin;
        }
        mp.vbd_elements.push_back(element);
    }
    cap.vbd_particle_begin = in.vbd_count > 0u ? particle_base + in.vbd_begin : 0u;
    cap.vbd_vertices_per_env = in.vbd_count;
    nk::BuildVertexBlockSchedule(&model);
    nk::BuildVertexBlockHierarchy(&model);
}

void AppendSoftMedium(VbdCookInput& dst, const VbdCookInput& src) {
    const uint32_t base = static_cast<uint32_t>(dst.positions.size());
    dst.positions.insert(dst.positions.end(), src.positions.begin(), src.positions.end());
    dst.velocities.insert(dst.velocities.end(), src.velocities.begin(), src.velocities.end());
    dst.inv_mass.insert(dst.inv_mass.end(), src.inv_mass.begin(), src.inv_mass.end());
    dst.half_thickness.insert(dst.half_thickness.end(), src.half_thickness.begin(), src.half_thickness.end());
    dst.self_half_thickness.insert(dst.self_half_thickness.end(), src.self_half_thickness.begin(),
                                   src.self_half_thickness.end());
    dst.friction.insert(dst.friction.end(), src.friction.begin(), src.friction.end());
    for (std::array<uint32_t, 3> t : src.aero_triangles) {
        t[0] += base;
        t[1] += base;
        t[2] += base;
        dst.aero_triangles.push_back(t);
    }
    for (auto surface : src.surfaces) {
        for (uint32_t& vertex : surface.triangles) vertex += base;
        for (uint32_t& vertex : surface.edges) vertex += base;
        dst.surfaces.push_back(std::move(surface));
    }
    dst.aero_drag_normal = src.aero_drag_normal;
    dst.aero_drag_tangent = src.aero_drag_tangent;
    dst.aero_drag_max_dv = src.aero_drag_max_dv;
    if (src.vbd_count == 0u) return;
    if (dst.vbd_count != 0u && dst.vbd_begin + dst.vbd_count != base + src.vbd_begin)
        throw std::invalid_argument("vertex-block media must be contiguous in the soft slice");
    if (dst.vbd_count == 0u) dst.vbd_begin = base + src.vbd_begin;
    dst.vbd_count += src.vbd_count;
    for (nk::VbdElement element : src.vbd_elements) {
        for (uint32_t j = 0u; j < nk::VbdElementVertexCount(element.kind); ++j) element.vertex[j] += base;
        dst.vbd_elements.push_back(element);
    }
}

void AppendVbdRenderSurfaces(const std::vector<MediaRecord>& media, uint32_t& base,
                             std::vector<MediaRenderSurface>& surfaces) {
    const auto tag = [&](size_t first, const MediaRecord& m) {
        for (size_t i = first; i < surfaces.size(); ++i) surfaces[i].medium = m.id;
    };
    const auto append_soft = [&](const MediaRecord& m) {
        if (m.kind == MediaRecord::Kind::SoftTet) {
            const auto input = BuildTetVertexBlockInput(m);
            MediaRenderSurface s;
            s.triangles = input.surfaces.front().triangles;
            for (auto& vertex : s.triangles) vertex += base;
            s.particle_first = base;
            s.particle_count = uint32_t(input.positions.size());
            s.render_material_id = m.render_material_id;
            s.normal_offset = m.render_skin.normal_offset;
            s.smooth_iters = m.render_skin.smooth_iters;
            s.smooth_lambda = m.render_skin.smooth_lambda;
            surfaces.push_back(std::move(s));
            base += uint32_t(input.positions.size());
            return;
        }
        if (m.kind == MediaRecord::Kind::Cable) {
            const CableLayout cl = CableParticleLayout(m);
            if (cl.chain > 0u) {
                MediaRenderSurface beads;
                beads.particle_radius = m.cable_line.radius;
                beads.particle_first = base;
                beads.particle_count = cl.chain;
                beads.render_material_id = m.render_material_id;
                ApplyGrainSkin(beads, m.render_skin);
                surfaces.push_back(std::move(beads));
            }
            if (cl.slab == 8u) {
                MediaRenderSurface box;
                box.triangles = CableSlabBoxTriangles(base + cl.chain);
                box.particle_first = base + cl.chain;
                box.particle_count = cl.slab;
                box.render_material_id =
                    m.cable_line.slab.render_material_id != kInvalidMaterial
                        ? m.cable_line.slab.render_material_id
                        : m.render_material_id;
                surfaces.push_back(std::move(box));
            }
            base += cl.chain + cl.slab;
            return;
        }
        std::vector<uint32_t> tris;
        const auto geometry = BuildClothGeometry(m);
        const uint32_t verts = static_cast<uint32_t>(geometry.rest.size());
        for (const auto& tri : geometry.triangles)
            tris.insert(tris.end(), {tri.v[0], tri.v[1], tri.v[2]});
        if (!tris.empty()) {
            for (uint32_t& t : tris) t += base;
            MediaRenderSurface s;
            s.triangles = std::move(tris);
            s.particle_first = base;
            s.particle_count = verts;
            for (const auto& face : geometry.material_faces)
                for (const auto& corner : face) s.corner_uvs.insert(s.corner_uvs.end(), {corner.x, corner.y});
            s.normal_offset = m.render_skin.normal_offset;
            s.smooth_iters = m.render_skin.smooth_iters;
            s.smooth_lambda = m.render_skin.smooth_lambda;
            s.render_material_id = m.render_material_id;
            surfaces.push_back(std::move(s));
        }
        base += verts;
    };
    for (const MediaRecord& m : media) {
        if (!IsVertexBlockMedium(m)) continue;
        const size_t first = surfaces.size();
        append_soft(m);
        tag(first, m);
    }
}

}  // namespace detail

void CookVbdParticles(nk::Model& model, uint32_t env_count, const VbdCookInput& in) {
    const uint32_t envs = env_count > 0 ? env_count : 1u;
    nk::ModelCapacities& cap = model.capacities;
    if (cap.env_count == 1u || cap.env_count == 0u) cap.env_count = envs;

    nk::Model::ModelParticles& mp = model.particles;
    mp.mode = nk::Model::ParticleMode::Vbd;
    mp.initial_pos = in.positions;
    mp.half_thickness = in.half_thickness;
    mp.self_half_thickness = in.self_half_thickness.empty() ? in.half_thickness : in.self_half_thickness;
    mp.friction = in.friction;
    mp.initial_vel = in.velocities;
    mp.inv_mass = in.inv_mass;
    if (mp.initial_vel.size() != mp.initial_pos.size()) {
        mp.initial_vel.assign(mp.initial_pos.size(), math::Vec3::Zero());
    }
    if (mp.inv_mass.size() != mp.initial_pos.size()) {
        mp.inv_mass.assign(mp.initial_pos.size(), 1.0f);
    }

    mp.aero_tri_verts.clear();
    mp.aero_tri_area.clear();
    const uint32_t an = static_cast<uint32_t>(in.aero_triangles.size());
    mp.aero_tri_verts.reserve(static_cast<size_t>(an) * 3u);
    mp.aero_tri_area.reserve(an);
    for (uint32_t t = 0; t < an; ++t) {
        const std::array<uint32_t, 3>& tri = in.aero_triangles[t];
        if (tri[0] >= in.positions.size() || tri[1] >= in.positions.size() ||
            tri[2] >= in.positions.size() || tri[0] == tri[1] ||
            tri[0] == tri[2] || tri[1] == tri[2])
            throw std::invalid_argument("invalid aerodynamic triangle indices");
        for (uint32_t j = 0; j < 3u; ++j) mp.aero_tri_verts.push_back(tri[j]);
        float area = 0.0f;
        if (tri[0] < in.positions.size() && tri[1] < in.positions.size() &&
            tri[2] < in.positions.size()) {
            const math::Vec3 e1 = in.positions[tri[1]] - in.positions[tri[0]];
            const math::Vec3 e2 = in.positions[tri[2]] - in.positions[tri[0]];
            area = 0.5f * e1.Cross(e2).Length();
        }
        mp.aero_tri_area.push_back(area);
    }
    mp.aero_drag_normal = in.aero_drag_normal;
    mp.aero_drag_tangent = in.aero_drag_tangent;
    mp.aero_drag_max_dv = in.aero_drag_max_dv;

    mp.surface_info.clear();
    mp.surface_triangles.clear();
    mp.surface_tree.clear();
    mp.surface_edge_info.clear();
    mp.surface_edges.clear();
    mp.surface_edge_tree.clear();
    mp.surface_triangle_edges.clear();
    mp.surface_triangle_vertex_owner.clear();
    mp.surface_thickness.clear();
    mp.surface_self_thickness.clear();
    mp.surface_self_contact.clear();
    uint64_t surface_reserve = 0u;
    for (const auto& surface : in.surfaces) {
        if ((surface.triangles.empty() && surface.edges.empty()) ||
            surface.triangles.size() % 3u != 0u || surface.edges.size() % 2u != 0u ||
            (!surface.triangles.empty() && !surface.edges.empty()))
            throw std::invalid_argument("invalid deformable collision surface");
        const auto& vertices = surface.triangles.empty() ? surface.edges : surface.triangles;
        const auto bounds = std::minmax_element(vertices.begin(), vertices.end());
        const uint32_t begin = *bounds.first;
        if (*bounds.second >= mp.initial_pos.size() || *bounds.second >= mp.half_thickness.size() ||
            *bounds.second >= mp.self_half_thickness.size())
            throw std::invalid_argument("deformable collision surface has invalid vertex indices");
        const uint32_t count = *bounds.second - begin + 1u;
        const float* positions = reinterpret_cast<const float*>(mp.initial_pos.data() + begin);
        std::vector<uint32_t> local(vertices.size());
        for (size_t i = 0u; i < vertices.size(); ++i) local[i] = vertices[i] - begin;
        import::cooker::CookedMeshSurface cooked;
        import::cooker::CookedMeshEdges cooked_edges;
        std::vector<uint32_t> oriented;
        if (surface.triangles.empty()) {
            cooked.info.vertex_count = count;
            cooked_edges = import::cooker::CookWireEdges(
                positions, count, local.data(), static_cast<uint32_t>(local.size() / 2u));
        } else {
            oriented = import::cooker::OrientMeshWinding(
                positions, count, local.data(), static_cast<uint32_t>(local.size() / 3u), false);
            cooked = import::cooker::CookMeshSurface(
                positions, count, oriented.data(), static_cast<uint32_t>(oriented.size() / 3u));
            if (surface.oriented) cooked.info.flags |= collision::kMeshSurfaceOriented;
            cooked_edges = import::cooker::CookMeshEdges(
                positions, count, oriented.data(), static_cast<uint32_t>(oriented.size() / 3u), false);
        }
        cooked.info.vertex_offset = begin;
        cooked.info.triangle_offset = static_cast<uint32_t>(mp.surface_triangles.size() / 3u);
        cooked.info.node_offset = static_cast<uint32_t>(mp.surface_tree.size());
        mp.surface_info.push_back(cooked.info);
        mp.surface_triangles.insert(mp.surface_triangles.end(), oriented.begin(), oriented.end());
        mp.surface_tree.insert(mp.surface_tree.end(), cooked.nodes.begin(), cooked.nodes.end());
        cooked_edges.info.edge_offset = static_cast<uint32_t>(mp.surface_edges.size());
        cooked_edges.info.node_offset = static_cast<uint32_t>(mp.surface_edge_tree.size());
        cooked_edges.info.vertex_offset = cooked.info.vertex_offset;
        mp.surface_edge_info.push_back(cooked_edges.info);
        mp.surface_edges.insert(mp.surface_edges.end(), cooked_edges.edges.begin(), cooked_edges.edges.end());
        mp.surface_edge_tree.insert(mp.surface_edge_tree.end(), cooked_edges.nodes.begin(), cooked_edges.nodes.end());
        mp.surface_triangle_edges.insert(mp.surface_triangle_edges.end(),
            cooked_edges.triangle_edges.begin(), cooked_edges.triangle_edges.end());
        mp.surface_triangle_vertex_owner.insert(mp.surface_triangle_vertex_owner.end(),
            cooked_edges.triangle_vertex_owner.begin(), cooked_edges.triangle_vertex_owner.end());
        mp.surface_thickness.push_back(*std::max_element(mp.half_thickness.begin() + begin,
                                                         mp.half_thickness.begin() + begin + count));
        mp.surface_self_thickness.push_back(*std::max_element(mp.self_half_thickness.begin() + begin,
                                                              mp.self_half_thickness.begin() + begin + count));
        mp.surface_self_contact.push_back(surface.self_contact ? 1u : 0u);
        const uint64_t budget = uint64_t{surface.contact_pairs_per_vertex} * count;
        const uint64_t features = uint64_t{count} + cooked_edges.info.edge_count;
        surface_reserve += budget > features ? budget - features : 0u;
    }
    if (surface_reserve > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("mesh contact capacity exceeds device indexing");
    cap.ogc_surface_reserve_per_env = static_cast<uint32_t>(surface_reserve);
    cap.particle_surfaces_per_env = static_cast<uint32_t>(mp.surface_info.size());
    cap.particle_surface_triangles = static_cast<uint32_t>(mp.surface_triangles.size() / 3u);
    cap.particle_surface_nodes_per_env = static_cast<uint32_t>(mp.surface_tree.size());
    cap.particle_surface_edges_per_env = static_cast<uint32_t>(mp.surface_edges.size());
    cap.particle_surface_edge_nodes_per_env = static_cast<uint32_t>(mp.surface_edge_tree.size());
    detail::SetParticleSurfaceNeighbours(mp, cap);

    const uint32_t rigid_base = detail::RigidContactBase(model);
    cap.particles_per_env = static_cast<uint32_t>(mp.initial_pos.size());
    detail::SetParticleOgcCapacity(cap, cap.particles_per_env);
    cap.aero_tris_per_env = an;
    detail::StageVertexBlocks(model, in, 0u);
    GrowContactBudgetForParticles(cap, rigid_base, model.MpmParticlesPerEnv());
}

bool IsVertexBlockMedium(const MediaRecord& media) {
    return media.method == MediaRecord::Method::Vbd;
}

VbdCookInput BuildTetVertexBlockInput(const MediaRecord& media) {
    const auto mesh = ReadTetGeometry(media);
    const size_t count = mesh.positions.size() / 3u, tet_count = mesh.indices.size() / 4u;
    if (!count || !tet_count || count > UINT32_MAX || tet_count > UINT32_MAX / 4u)
        throw std::invalid_argument("Tetrahedron mesh exceeds vertex-block index range");
    const auto& contact = media.vbd;
    if (!(std::isfinite(contact.half_thickness) && contact.half_thickness >= 0 &&
          std::isfinite(contact.self_half_thickness) && contact.self_half_thickness >= 0 &&
          std::isfinite(contact.friction) && contact.friction >= 0))
        throw std::invalid_argument("Invalid tetrahedron contact material");
    VbdCookInput in;
    for (size_t i = 0; i < count; ++i) {
        in.positions.push_back({mesh.positions[3 * i], mesh.positions[3 * i + 1], mesh.positions[3 * i + 2]});
        in.velocities.push_back(mesh.velocities.empty() ? math::Vec3{} :
            math::Vec3{mesh.velocities[3 * i], mesh.velocities[3 * i + 1], mesh.velocities[3 * i + 2]});
    }
    std::vector<double> mass(count, 0);
    std::set<std::array<uint32_t, 4>> unique;
    std::vector<runtime::soft::TetMeshTet> tets;
    for (size_t i = 0; i < tet_count; ++i) {
        const auto id = mesh.material_ids.empty() ? 0u : mesh.material_ids[i];
        if (id >= std::max(size_t{1}, media.tet_materials.size()))
            throw std::invalid_argument("Tetrahedron material ID exceeds its table");
        const auto& m = media.tet_materials.empty() ? media.vbd : media.tet_materials[id];
        if (!(std::isfinite(m.youngs) && m.youngs > 0 && std::isfinite(m.poisson) && m.poisson > -1 &&
              m.poisson < 0.5f && std::isfinite(m.damping) && m.damping >= 0 &&
              std::isfinite(m.density) && m.density >= 0 && (!mesh.inverse_masses.empty() || m.density > 0)))
            throw std::invalid_argument("Tetrahedron requires finite E > 0, -1 < nu < 0.5 and a mass definition");
        nk::VbdElement e;
        e.kind = nk::kVbdTet;
        e.damping = m.damping;
        std::array<uint32_t, 4> key;
        for (size_t j = 0; j < 4; ++j) key[j] = e.vertex[j] = mesh.indices[4 * i + j];
        std::sort(key.begin(), key.end());
        if (!unique.insert(key).second) throw std::invalid_argument("Duplicate tetrahedron");
        const float mu = m.youngs / (2.0f * (1.0f + m.poisson));
        const float lambda = m.youngs * m.poisson / ((1.0f + m.poisson) * (1.0f - 2.0f * m.poisson));
        SetTetRest(e, mesh, i, mu, lambda);
        in.vbd_elements.push_back(e);
        runtime::soft::TetMeshTet t;
        for (size_t j = 0; j < 4; ++j) {
            t.v[j] = e.vertex[j];
            mass[e.vertex[j]] += nk::vbd::TetRest(e).Volume() * double(m.density) / 4;
        }
        tets.push_back(t);
    }
    in.inv_mass = mesh.inverse_masses;
    if (in.inv_mass.empty()) {
        for (double value : mass) {
            const float inverse = float(1.0 / value);
            if (!(inverse > 0 && std::isfinite(inverse)))
                throw std::invalid_argument("Tetrahedron vertex has invalid lumped mass");
            in.inv_mass.push_back(inverse);
        }
    }
    in.half_thickness.assign(count, contact.half_thickness);
    in.self_half_thickness.assign(count, SelfHalfThickness(contact));
    in.friction.assign(count, contact.friction);
    CookParticleSurface surface;
    surface.triangles = runtime::soft::ExtractBoundaryTriangles(in.positions, tets);
    surface.self_contact = contact.self_contact;
    surface.contact_pairs_per_vertex = contact.contact_pairs_per_vertex;
    in.surfaces.push_back(std::move(surface));
    in.vbd_count = uint32_t(count);
    return in;
}

VbdCookInput BuildClothVertexBlockInput(const MediaRecord& media) {
    VbdCookInput in;
    const auto geometry = BuildClothGeometry(media);
    const auto& rest = geometry.rest;
    const auto& tris = geometry.triangles;
    if (rest.empty()) return in;
    const bool areal = media.vbd.surface_density > 0.0f;
    const auto validate = [areal](const MediaVbdMaterial& material) {
        if (!std::isfinite(material.surface_density) || material.surface_density < 0.0f ||
            !std::isfinite(material.particle_mass) || material.particle_mass < 0.0f ||
            !std::isfinite(material.half_thickness) || material.half_thickness < 0.0f ||
            !std::isfinite(material.self_half_thickness) || material.self_half_thickness < 0.0f ||
            (material.surface_density > 0.0f && material.particle_mass > 0.0f) ||
            (material.surface_density > 0.0f) != areal)
            throw std::invalid_argument("Cloth requires finite nonnegative thickness and one mass definition");
        if (!(material.stretch_stiffness > 0.0f))
            throw std::invalid_argument("Cloth requires a positive stretch_stiffness");
    };
    validate(media.vbd);
    std::vector<const MediaVbdMaterial*> vertex_material(rest.size(), &media.vbd);
    std::vector<std::vector<bool>> member(media.cloth_regions.size(), std::vector<bool>(rest.size(), false));
    for (size_t r = 0u; r < media.cloth_regions.size(); ++r) {
        const auto& region = media.cloth_regions[r];
        validate(region.material);
        for (uint32_t vertex : region.vertices) {
            if (vertex >= rest.size()) throw std::invalid_argument("Cloth region vertex is out of range");
            member[r][vertex] = true;
            vertex_material[vertex] = &region.material;
        }
    }
    std::vector<const MediaVbdMaterial*> face_material(tris.size(), &media.vbd);
    std::vector<runtime::soft::ShellMaterial> shells(tris.size());
    for (size_t f = 0u; f < tris.size(); ++f) {
        for (size_t r = media.cloth_regions.size(); r-- > 0u;)
            if (member[r][tris[f].v[0]] && member[r][tris[f].v[1]] && member[r][tris[f].v[2]]) {
                face_material[f] = &media.cloth_regions[r].material;
                break;
            }
        shells[f].stretch_stiffness = face_material[f]->stretch_stiffness;
        shells[f].poisson = face_material[f]->poisson;
        shells[f].bend_stiffness = face_material[f]->bend_stiffness;
        shells[f].damping = face_material[f]->damping;
        shells[f].compression_ratio = face_material[f]->compression_ratio;
        shells[f].membrane = static_cast<uint32_t>(face_material[f]->membrane);
    }
    runtime::soft::BuildClothVertexBlocks(rest, tris, geometry.material_faces, geometry.hinge_rest, shells,
                                          in.vbd_elements);
    in.vbd_begin = 0u;
    in.vbd_count = static_cast<uint32_t>(rest.size());

    in.positions = rest;
    CookParticleSurface collision_surface;
    for (const auto& tri : tris)
        collision_surface.triangles.insert(collision_surface.triangles.end(), {tri.v[0], tri.v[1], tri.v[2]});
    collision_surface.self_contact = media.vbd.self_contact;
    collision_surface.contact_pairs_per_vertex = media.vbd.contact_pairs_per_vertex;
    in.surfaces.push_back(std::move(collision_surface));
    in.velocities.assign(rest.size(), math::Vec3::Zero());
    std::vector<float> masses(rest.size(), 0.0f);
    for (size_t vertex = 0u; vertex < rest.size(); ++vertex) {
        in.half_thickness.push_back(vertex_material[vertex]->half_thickness);
        in.self_half_thickness.push_back(SelfHalfThickness(*vertex_material[vertex]));
        in.friction.push_back(vertex_material[vertex]->friction);
        if (!areal)
            masses[vertex] = vertex_material[vertex]->particle_mass > 0.0f ? vertex_material[vertex]->particle_mass : 0.01f;
    }
    if (areal) {
        for (size_t i = 0u; i < tris.size(); ++i) {
            const auto& tri = tris[i];
            const auto face = geometry.material_faces.empty()
                ? std::array<math::Vec3, 3>{rest[tri.v[0]], rest[tri.v[1]], rest[tri.v[2]]}
                : geometry.material_faces[i];
            const auto a = face[0], b = face[1], c = face[2];
            const float share = (b - a).Cross(c - a).Length() * (face_material[i]->surface_density / 6.0f);
            for (uint32_t vertex : tri.v) masses[vertex] += share;
        }
    }
    in.inv_mass.reserve(masses.size());
    for (float mass : masses) {
        if (!(mass > 0.0f) || !std::isfinite(1.0f / mass))
            throw std::invalid_argument("Cloth vertex mass must be finite and positive");
        in.inv_mass.push_back(1.0f / mass);
    }
    if (media.baked.Empty()) {
        const auto& g = media.cloth_grid;
        const uint32_t nx = g.nx, ny = g.ny;
        const auto idx = [nx](uint32_t i, uint32_t j) { return j * nx + i; };
        using Pin = MediaRecord::ClothPin;
        Pin pin = g.pin;
        if (pin == Pin::FromFree) pin = g.free ? Pin::None : Pin::Perimeter;
        const uint32_t last_i = nx - 1u, last_j = ny - 1u;
        if (pin == Pin::Perimeter) {
            for (uint32_t k = 0u; k < nx; ++k) {
                in.inv_mass[idx(k, 0u)] = 0.0f;
                in.inv_mass[idx(k, last_j)] = 0.0f;
            }
            for (uint32_t k = 0u; k < ny; ++k) {
                in.inv_mass[idx(0u, k)] = 0.0f;
                in.inv_mass[idx(last_i, k)] = 0.0f;
            }
        } else if (pin == Pin::EdgeX0 || pin == Pin::EdgeX1) {
            const uint32_t i = pin == Pin::EdgeX0 ? 0u : last_i;
            for (uint32_t k = 0u; k < ny; ++k) in.inv_mass[idx(i, k)] = 0.0f;
        } else if (pin == Pin::EdgeY0 || pin == Pin::EdgeY1) {
            const uint32_t j = pin == Pin::EdgeY0 ? 0u : last_j;
            for (uint32_t k = 0u; k < nx; ++k) in.inv_mass[idx(k, j)] = 0.0f;
        }
    }
    for (uint32_t vertex : media.cloth_mesh.pinned_vertices) {
        if (vertex >= in.inv_mass.size())
            throw std::invalid_argument("Cloth pinned vertex is out of range");
        in.inv_mass[vertex] = 0.0f;
    }
    in.aero_drag_normal = media.vbd.aero_drag_normal;
    in.aero_drag_tangent = media.vbd.aero_drag_tangent;
    in.aero_drag_max_dv = media.vbd.aero_drag_max_dv;
    if (media.vbd.aero_drag_normal > 0.0f || media.vbd.aero_drag_tangent > 0.0f) {
        in.aero_triangles.reserve(tris.size());
        for (const auto& t : tris) {
            in.aero_triangles.push_back({t.v[0], t.v[1], t.v[2]});
        }
    }
    return in;
}

std::vector<uint32_t> BuildClothSurfaceTriangles(const MediaRecord& media) {
    std::vector<uint32_t> triangles;
    for (const auto& tri : BuildClothGeometry(media).triangles)
        triangles.insert(triangles.end(), {tri.v[0], tri.v[1], tri.v[2]});
    return triangles;
}

VbdCookInput BuildCableVertexBlockInput(const MediaRecord& media) {
    VbdCookInput in;
    const MediaRecord::CableLine& c = media.cable_line;
    const CableLayout layout = CableParticleLayout(media);
    if (layout.chain == 0u) return in;
    if (!(media.vbd.stretch_stiffness > 0.0f))
        throw std::invalid_argument("Cable requires a positive stretch_stiffness");

    const uint32_t np = layout.chain;
    const float seg = static_cast<float>(c.segments);
    std::vector<uint32_t> chain;
    for (uint32_t i = 0u; i < np; ++i) {
        const float t = static_cast<float>(i) / seg;
        in.positions.push_back(c.start * (1.0f - t) + c.end * t);
        chain.push_back(i);
    }
    const float mass = media.vbd.particle_mass > 0.0f ? media.vbd.particle_mass : 0.01f;
    in.inv_mass.assign(np, 1.0f / mass);
    using Pin = MediaRecord::CableLine::Pin;
    if (c.pin == Pin::Start || c.pin == Pin::Both) in.inv_mass[0] = 0.0f;
    if (c.pin == Pin::End || c.pin == Pin::Both) in.inv_mass[np - 1u] = 0.0f;
    runtime::soft::RodMaterial rod;
    rod.stretch_stiffness = media.vbd.stretch_stiffness;
    rod.bend_stiffness = media.vbd.bend_stiffness;
    rod.damping = media.vbd.damping;
    runtime::soft::BuildRodVertexBlocks(in.positions, chain, rod, in.vbd_elements);

    in.half_thickness.assign(np, c.radius);
    in.self_half_thickness.assign(np, media.vbd.self_half_thickness > 0.0f ? media.vbd.self_half_thickness : c.radius);
    in.friction.assign(np, media.vbd.friction);
    CookParticleSurface wire;
    wire.self_contact = media.vbd.self_contact;
    wire.contact_pairs_per_vertex = media.vbd.contact_pairs_per_vertex;
    wire.edges.reserve(size_t(c.segments) * 2u);
    for (uint32_t i = 0u; i < c.segments; ++i) {
        wire.edges.push_back(i);
        wire.edges.push_back(i + 1u);
    }
    in.surfaces.push_back(std::move(wire));

    if (layout.slab == 8u) {
        const std::array<math::Vec3, 8> corners = CableSlabCorners(c);
        const float slab_mass = c.slab.mass > 0.0f ? c.slab.mass : mass;
        const float stiffness = c.slab.stiffness > 0.0f ? c.slab.stiffness : media.vbd.stretch_stiffness;
        const uint32_t base = np;
        for (uint32_t k = 0u; k < 8u; ++k) {
            in.positions.push_back(corners[k]);
            in.inv_mass.push_back(1.0f / slab_mass);
            in.half_thickness.push_back(0.0f);
            in.self_half_thickness.push_back(0.0f);
            in.friction.push_back(media.vbd.friction);
        }
        for (uint32_t i = 0u; i < 8u; ++i)
            for (uint32_t j = i + 1u; j < 8u; ++j)
                in.vbd_elements.push_back(runtime::soft::VertexBlockSpring(base + i, base + j,
                    (corners[j] - corners[i]).Length(), stiffness, media.vbd.damping));
        const uint32_t end_p = np - 1u;
        for (uint32_t k = 4u; k < 8u; ++k)
            in.vbd_elements.push_back(runtime::soft::VertexBlockSpring(end_p, base + k,
                (corners[k] - in.positions[end_p]).Length(), stiffness, media.vbd.damping));
        in.surfaces.push_back({CableSlabBoxTriangles(base), {}, media.vbd.self_contact,
                               media.vbd.contact_pairs_per_vertex});
    }

    in.velocities.assign(in.positions.size(), math::Vec3::Zero());
    in.vbd_begin = 0u;
    in.vbd_count = static_cast<uint32_t>(in.positions.size());
    return in;
}

}  // namespace nuka::scene::cook
