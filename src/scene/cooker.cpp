// ---------------------------------------------------------------------------
// nuka::scene::CookScene implementation
// ---------------------------------------------------------------------------

#include "scene/cooker.hpp"

#include "collision/mesh_surface.hpp"
#include "collision/sdf/fine_sdf_baker.hpp"
#include "import/cooker/convex_decomposition.hpp"
#include "import/cooker/mesh_surface_cooker.hpp"
#include "import/cooker/mesh_simplifier.hpp"
#include "import/cooker/sdf_bake_backend.hpp"
#include "import/cooker/sparse_sdf_cooker.hpp"
#include "runtime/sdf/sparse_sdf_query.cuh"  // PackSdfCellKey codec (shared)
#include "scene/asset/asset_cache.hpp"       // M2c: content-addressed cook cache

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nuka::scene {

namespace {

// V-HACD content-hash cache dir (M2c). The AssetCache root: DecomposeMeshCached
// persists "<sha256>.nukacvx" files here, byte-identical to the AssetCache hull
// layout, so the disk cache and AssetCache share one content-addressed store.
// The key is over INPUTS (mesh bytes + params), so a hit is bit-identical to a
// cold cook (the V-HACD determinism test + the cooker goldens prove it). The
// on-disk store is regenerable and gitignored; a decomposition-logic change is
// handled by clearing the dir (no input change => same key by design).
constexpr const char* kDecomposeCacheDir = ".nuka_cache";

float SampledOneSidedHausdorff(const std::vector<float>& source_vertices,
                              const std::vector<uint32_t>& source_triangles,
                              const import::cooker::SimplifiedMesh& reduced) {
    const auto cooked = import::cooker::CookMeshSurface(
        reduced.vertices.data(), static_cast<uint32_t>(reduced.vertices.size() / 3u),
        reduced.indices.data(), static_cast<uint32_t>(reduced.indices.size() / 3u));
    const collision::MeshSurfaceView view{
        reduced.vertices.data(), reduced.indices.data(), cooked.nodes.data(),
        {static_cast<uint32_t>(reduced.vertices.size() / 3u),
         static_cast<uint32_t>(reduced.indices.size() / 3u),
         static_cast<uint32_t>(cooked.nodes.size())}};
    const auto info = cooked.info;
    if (!collision::MeshSurfaceRangeValid(view, info))
        throw std::invalid_argument("Reduced collision mesh has no queryable surface");
    const auto point = [&](uint32_t index) {
        const size_t at = size_t(index) * 3u;
        return math::Vec3{source_vertices[at], source_vertices[at + 1u], source_vertices[at + 2u]};
    };
    float maximum_sq = 0.0f;
    const auto sample = [&](math::Vec3 position) {
        float squared = std::numeric_limits<float>::max();
        collision::MeshSurfacePoint nearest;
        math::Vec3 normal{};
        if (!collision::MeshNearestSearch(view, info, position, squared, nearest, normal) ||
            nearest.triangle == ~0u || !std::isfinite(squared))
            throw std::invalid_argument("Reduced collision mesh nearest-point query failed");
        maximum_sq = std::max(maximum_sq, squared);
    };
    for (size_t i = 0u; i < source_triangles.size(); i += 3u) {
        const math::Vec3 a = point(source_triangles[i]);
        const math::Vec3 b = point(source_triangles[i + 1u]);
        const math::Vec3 c = point(source_triangles[i + 2u]);
        sample(a);
        sample(b);
        sample(c);
        sample((a + b) * 0.5f);
        sample((b + c) * 0.5f);
        sample((c + a) * 0.5f);
        sample((a + b + c) * (1.0f / 3.0f));
    }
    return std::sqrt(maximum_sq);
}

// The smallest triangle altitude bounds both the shortest edge and the flattest face.
float MinTriangleAltitude(const std::vector<float>& vertices, const std::vector<uint32_t>& indices) {
    double minimum = std::numeric_limits<double>::infinity();
    for (size_t i = 0u; i + 2u < indices.size(); i += 3u) {
        double p[3][3];
        for (uint32_t k = 0u; k < 3u; ++k)
            for (uint32_t axis = 0u; axis < 3u; ++axis)
                p[k][axis] = vertices[size_t(indices[i + k]) * 3u + axis];
        double longest = 0.0;
        for (uint32_t k = 0u; k < 3u; ++k) {
            const double* a = p[k];
            const double* b = p[(k + 1u) % 3u];
            longest = std::max(longest, (b[0] - a[0]) * (b[0] - a[0]) +
                (b[1] - a[1]) * (b[1] - a[1]) + (b[2] - a[2]) * (b[2] - a[2]));
        }
        const double u[3] = {p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]};
        const double v[3] = {p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]};
        const double cross[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                                 u[0] * v[1] - u[1] * v[0]};
        const double twice_area = std::sqrt(cross[0] * cross[0] + cross[1] * cross[1] +
                                            cross[2] * cross[2]);
        minimum = std::min(minimum, longest > 0.0 ? twice_area / std::sqrt(longest) : 0.0);
    }
    return static_cast<float>(minimum);
}

struct AccuracyBoundedMesh {
    import::cooker::SimplifiedMesh mesh;
    float sampled_error = 0.0f;
    float reverse_error = 0.0f;
};

// The simplifier admits only collapses within max_error both ways; both distances are measured
// again on the result.
AccuracyBoundedMesh SimplifyWithinError(const std::vector<float>& source_vertices,
                                        const std::vector<uint32_t>& source_triangles,
                                        uint32_t target_triangles, float max_error) {
    AccuracyBoundedMesh result;
    result.mesh = import::cooker::SimplifyMeshQem(
        source_vertices.data(), static_cast<uint32_t>(source_vertices.size() / 3u),
        source_triangles.data(), static_cast<uint32_t>(source_triangles.size() / 3u),
        target_triangles, max_error);
    result.sampled_error = SampledOneSidedHausdorff(source_vertices, source_triangles, result.mesh);
    result.reverse_error = SampledOneSidedHausdorff(result.mesh.vertices, result.mesh.indices,
                                                    {source_vertices, source_triangles});
    return result;
}

math::Transform ResolveWorldTransform(const SceneIR& scene, BodyId body_id) {
    const auto& body = scene.GetBody(body_id);
    if (body.parent_id == kInvalidBody) {
        return body.local_transform;
    }
    return ResolveWorldTransform(scene, body.parent_id) * body.local_transform;
}

import::cooker::DecomposeMode ToCookerMode(DecomposeMode mode) {
    switch (mode) {
        case DecomposeMode::Force: return import::cooker::DecomposeMode::Force;
        case DecomposeMode::Skip:  return import::cooker::DecomposeMode::Skip;
        case DecomposeMode::Auto:  break;
    }
    return import::cooker::DecomposeMode::Auto;
}

// Exact identity test: identity-local shapes skip the geometry bake below, so
// their cooked bytes (hulls, SDF cache keys) are untouched.
bool IsIdentityLocal(const math::Transform& t) {
    return t.position.x == 0.0f && t.position.y == 0.0f && t.position.z == 0.0f &&
           t.rotation.w == 1.0f && t.rotation.x == 0.0f &&
           t.rotation.y == 0.0f && t.rotation.z == 0.0f;
}

// Preserve the authored triangle order and store its query hierarchy.
uint32_t AppendConvexGeometry(CookedConvexGeometry& geom,
                              const std::vector<float>& vertices,
                              const std::vector<uint32_t>& indices,
                              float volume, bool convex,
                              const import::cooker::MeshSurfaceCookOptions& options = {}) {
    if (vertices.size() % 3u != 0u || indices.size() % 3u != 0u)
        throw std::invalid_argument("Collision mesh arrays must contain complete vertices and triangles");
    const auto oriented_indices = import::cooker::OrientMeshWinding(vertices.data(),
        static_cast<uint32_t>(vertices.size() / 3u), indices.data(),
        static_cast<uint32_t>(indices.size() / 3u));
    auto surface = import::cooker::CookMeshSurfaceCached(vertices.data(),
        static_cast<uint32_t>(vertices.size() / 3u), oriented_indices.data(),
        static_cast<uint32_t>(oriented_indices.size() / 3u), convex, options);
    const auto found = std::find(geom.surface_cache_keys.begin(), geom.surface_cache_keys.end(),
                                 surface.cache_key);
    if (found != geom.surface_cache_keys.end())
        return static_cast<uint32_t>(found - geom.surface_cache_keys.begin());
    auto edge_topology = import::cooker::CookMeshEdges(vertices.data(),
        static_cast<uint32_t>(vertices.size() / 3u), oriented_indices.data(),
        static_cast<uint32_t>(oriented_indices.size() / 3u));
    const uint32_t index = geom.Count();
    geom.vertex_offsets.push_back(static_cast<uint32_t>(geom.vertices.size() / 3));
    geom.vertex_counts.push_back(static_cast<uint32_t>(vertices.size() / 3));
    geom.index_offsets.push_back(static_cast<uint32_t>(geom.indices.size()));
    geom.index_counts.push_back(static_cast<uint32_t>(oriented_indices.size()));
    geom.volumes.push_back(volume);
    surface.info.vertex_offset = geom.vertex_offsets.back();
    surface.info.triangle_offset = geom.index_offsets.back() / 3u;
    surface.info.node_offset = static_cast<uint32_t>(geom.surface_nodes.size());
    geom.surface_info.push_back(surface.info);
    edge_topology.info.edge_offset = static_cast<uint32_t>(geom.edges.size());
    edge_topology.info.node_offset = static_cast<uint32_t>(geom.edge_nodes.size());
    geom.edge_info.push_back(edge_topology.info);
    geom.edges.insert(geom.edges.end(), edge_topology.edges.begin(), edge_topology.edges.end());
    geom.edge_nodes.insert(geom.edge_nodes.end(), edge_topology.nodes.begin(), edge_topology.nodes.end());
    geom.triangle_edges.insert(geom.triangle_edges.end(),
        edge_topology.triangle_edges.begin(), edge_topology.triangle_edges.end());
    geom.triangle_vertex_owner.insert(geom.triangle_vertex_owner.end(),
        edge_topology.triangle_vertex_owner.begin(), edge_topology.triangle_vertex_owner.end());
    geom.surface_covers.push_back(std::move(surface.cover));
    geom.surface_cache_keys.push_back(std::move(surface.cache_key));
    geom.surface_cache_hits.push_back(surface.cache_hit ? 1u : 0u);
    geom.surface_cover_hierarchy.push_back(surface.cover_hierarchy ? 1u : 0u);
    geom.surface_nodes.insert(geom.surface_nodes.end(), surface.nodes.begin(), surface.nodes.end());
    geom.vertices.insert(geom.vertices.end(), vertices.begin(), vertices.end());
    geom.indices.insert(geom.indices.end(), oriented_indices.begin(), oriented_indices.end());
    return index;
}

// Append one cooked SparseSdfData into the blob's CookedSdfTable and return its
// SDF index. Cells are stored flat/concatenated; the per-SDF slice is
// [key_offsets[idx], +key_counts[idx]).
uint32_t AppendSdf(CookedSdfTable& table,
                   const import::cooker::SparseSdfData& sdf) {
    const uint32_t index = table.Count();
    table.origins.push_back({sdf.origin[0], sdf.origin[1], sdf.origin[2]});
    table.voxel_sizes.push_back(sdf.voxel_size);
    table.dims_x.push_back(sdf.dims[0]);
    table.dims_y.push_back(sdf.dims[1]);
    table.dims_z.push_back(sdf.dims[2]);
    table.key_offsets.push_back(static_cast<uint32_t>(table.cell_keys.size()));
    table.key_counts.push_back(sdf.CellCount());
    table.cell_keys.insert(table.cell_keys.end(), sdf.cell_keys.begin(), sdf.cell_keys.end());
    table.cell_values.insert(table.cell_values.end(), sdf.cell_values.begin(),
                             sdf.cell_values.end());
    for (uint32_t n = 0; n < sdf.CellCount(); ++n) {
        table.cell_gradients.push_back({sdf.cell_gradients[3 * n + 0],
                                        sdf.cell_gradients[3 * n + 1],
                                        sdf.cell_gradients[3 * n + 2]});
    }
    return index;
}

// Cook a narrow-band SDF per UNIQUE convex-geometry piece, deduplicated by
// content hash. Two identical pieces share ONE stored SDF (exit-crit 7).
// piece_sdf_indices is parallel to the convex-geometry pieces.
//
// `unique_out` / `total_out` report the dedup stats; `bytes_out` the total
// narrow-band bytes (R-C ~80MB cap surfaced by the caller).
void CookSdfsForGeometry(const CookedConvexGeometry& geom,
                         CookedSdfTable& table,
                         uint32_t* unique_out,
                         uint32_t* total_out,
                         uint64_t* bytes_out) {
    const import::cooker::SparseSdfParams params;  // defaults (auto voxel size)
    // v0.7 p07 seam: route bake through the swappable backend (CPU now; the
    // v1.0 GPU backend drops in via DefaultSdfBakeBackend with no caller change).
    const import::cooker::SdfBakeBackend& backend =
        import::cooker::DefaultSdfBakeBackend();
    // M2c: wrap the cold bake in the content-addressed AssetCache so the cooked
    // SDF persists to disk (keyed by ComputeSdfCacheKey, the same key the backend
    // dedups on within a cook). A cache HIT is bit-identical to the cold bake
    // (the SDF0 (de)serialization is exact), so the ContactMetadata D1 + cooker
    // goldens stay green. The in-process by_hash map below still dedups within a
    // single cook; the AssetCache adds cross-cook / cross-process persistence.
    AssetCache asset_cache(kDecomposeCacheDir);
    std::unordered_map<std::string, uint32_t> by_hash;  // hash -> sdf index
    table.piece_sdf_indices.assign(geom.Count(), kNoSdf);

    uint32_t total = 0;
    uint64_t bytes = 0;
    for (uint32_t piece = 0; piece < geom.Count(); ++piece) {
        // This SDF baker uses convex face signs; other surfaces retain exact BVH queries.
        if (piece >= geom.surface_info.size() ||
            (geom.surface_info[piece].flags & collision::kMeshSurfaceConvex) == 0u) continue;
        const uint32_t vbase = geom.vertex_offsets[piece];
        const uint32_t vcount = geom.vertex_counts[piece];
        const uint32_t ibase = geom.index_offsets[piece];
        const uint32_t icount = geom.index_counts[piece];
        if (vcount == 0u || icount == 0u) {
            continue;  // leave kNoSdf
        }
        const float* vptr = geom.vertices.data() + static_cast<size_t>(vbase) * 3u;
        const uint32_t* iptr = geom.indices.data() + ibase;
        const uint32_t tri_count = icount / 3u;
        math::Vec3 center{};
        for (uint32_t v = 0u; v < vcount; ++v)
            center += math::Vec3{vptr[v * 3u], vptr[v * 3u + 1u], vptr[v * 3u + 2u]} /
                      static_cast<float>(vcount);
        bool outward = true;
        for (uint32_t t = 0u; t < tri_count; ++t) {
            const auto vertex = [&](uint32_t corner) -> math::Vec3 {
                const size_t at = static_cast<size_t>(iptr[t * 3u + corner]) * 3u;
                return {vptr[at], vptr[at + 1u], vptr[at + 2u]};
            };
            const auto a = vertex(0u), b = vertex(1u), c = vertex(2u);
            if ((b - a).Cross(c - a).Dot(center - a) >= 0.0f) outward = false;
        }
        if (!outward) continue;

        ++total;
        const std::string key =
            backend.CacheKey(vptr, vcount, iptr, tri_count, params);
        const auto it = by_hash.find(key);
        if (it != by_hash.end()) {
            table.piece_sdf_indices[piece] = it->second;  // dedup: reuse
            continue;
        }
        const auto sdf = asset_cache.GetOrCookSdf(
            vptr, vcount, iptr, tri_count, params,
            [&] { return backend.Bake(vptr, vcount, iptr, tri_count, params); });
        if (sdf.CellCount() == 0u) {
            continue;  // degenerate; leave kNoSdf
        }
        const uint32_t sdf_index = AppendSdf(table, sdf);
        by_hash.emplace(key, sdf_index);
        table.piece_sdf_indices[piece] = sdf_index;
        bytes += sdf.NarrowBandBytes();
    }

    if (unique_out) *unique_out = table.Count();
    if (total_out)  *total_out = total;
    if (bytes_out)  *bytes_out = bytes;
}

// Bake a narrow-band SDF per body FROM that body's VISUAL trimesh and bind it to
// that body's collision row, so particle/MPM/rigid contact rides the true
// silhouette (kills clip-through + gives a rounded grippable surface) instead of
// the inset collision primitive. Keys off a DATA property — a colliding body
// whose sibling visual shape carries triangles — never a scene name. The visual
// triangles are expressed in the body's COLLISION-primitive frame (the frame the
// runtime poses the body row in: link_pose o link_geom_local) so the cooked grid
// samples correctly under FK. Reuses the shared SDF bake backend + content-hash
// cache (deterministic, dedup'd against the convex-piece SDFs).
void CookLinkVisualSdfs(const SceneIR& scene, CookedBlob& blob) {
    blob.sdfs.body_sdf_indices.assign(blob.body_count, kNoSdf);
    const auto& shapes = scene.Shapes();

    // Per body: the FIRST colliding shape (its local frame anchors the bake). A body
    // may carry SEVERAL visual geoms (the Go2 trunk has 5 shell pieces); merge them
    // ALL so the SDF hugs the WHOLE silhouette, not one detail piece.
    auto collides = [](const CollisionShapeRecord& s) {
        return s.contype != 0u || s.conaffinity != 0u;
    };
    std::vector<uint32_t> body_collide_shape(blob.body_count, ~0u);
    // Bake anchor = the frame the runtime poses the body row in: the body's FIRST
    // bounded-primitive shape's local frame, identity for a mesh-collided body.
    std::vector<uint32_t> body_anchor_shape(blob.body_count, ~0u);
    for (uint32_t i = 0; i < shapes.size(); ++i) {
        const CollisionShapeRecord& s = shapes[i];
        if (s.body_id >= blob.body_count) continue;
        if (collides(s) && body_collide_shape[s.body_id] == ~uint32_t(0))
            body_collide_shape[s.body_id] = i;
        const bool is_primitive = s.type == ShapeType::Sphere ||
                                  s.type == ShapeType::Box ||
                                  s.type == ShapeType::Capsule ||
                                  s.type == ShapeType::Cylinder;
        if (is_primitive && body_anchor_shape[s.body_id] == ~uint32_t(0))
            body_anchor_shape[s.body_id] = i;
    }

    // Solid fill (scoped here) so a deep interior point has a signed value+gradient
    // and a penetrating particle recovers instead of sinking through the unbanded core.
    import::cooker::SparseSdfParams params;
    params.voxel_size = 0.004f;
    params.band_voxels = 12u;
    params.solid = true;
    const import::cooker::SdfBakeBackend& backend =
        import::cooker::DefaultSdfBakeBackend();
    AssetCache asset_cache(kDecomposeCacheDir);
    std::unordered_map<std::string, uint32_t> by_hash;  // hash -> sdf index

    for (uint32_t b = 0; b < blob.body_count; ++b) {
        const uint32_t cs = body_collide_shape[b];
        if (cs == ~uint32_t(0)) continue;
        // Express every visual geom on this body in the runtime body-row frame
        // (see body_anchor_shape) and concatenate; indices rebase into the pool.
        const uint32_t anchor = body_anchor_shape[b];
        const math::Transform to_collision =
            anchor != ~uint32_t(0) ? shapes[anchor].local_transform.Inverse()
                                   : math::Transform::Identity();
        std::vector<float> verts;
        std::vector<uint32_t> idx;
        for (uint32_t i = 0; i < shapes.size(); ++i) {
            const CollisionShapeRecord& vis = shapes[i];
            if (vis.body_id != b || collides(vis)) continue;
            if (vis.mesh_vertices.empty() || vis.mesh_indices.empty()) continue;
            const math::Transform xform = to_collision * vis.local_transform;
            const uint32_t base = static_cast<uint32_t>(verts.size() / 3u);
            const uint32_t vn = static_cast<uint32_t>(vis.mesh_vertices.size() / 3u);
            for (uint32_t v = 0; v < vn; ++v) {
                const math::Vec3 p = xform.TransformPoint(
                    {vis.mesh_vertices[v * 3u], vis.mesh_vertices[v * 3u + 1u],
                     vis.mesh_vertices[v * 3u + 2u]});
                verts.push_back(p.x); verts.push_back(p.y); verts.push_back(p.z);
            }
            for (uint32_t e : vis.mesh_indices) idx.push_back(base + e);
        }
        const uint32_t vcount = static_cast<uint32_t>(verts.size() / 3u);
        const uint32_t tcount = static_cast<uint32_t>(idx.size() / 3u);
        if (vcount == 0u || tcount == 0u) continue;

        const std::string key =
            backend.CacheKey(verts.data(), vcount, idx.data(), tcount, params);
        const auto it = by_hash.find(key);
        if (it != by_hash.end()) { blob.sdfs.body_sdf_indices[b] = it->second; continue; }
        const bool diag = std::getenv("NK_SDF_COOK_DIAG") != nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        const auto sdf = asset_cache.GetOrCookSdf(
            verts.data(), vcount, idx.data(), tcount, params,
            [&] { return backend.Bake(verts.data(), vcount, idx.data(), tcount, params); });
        if (diag) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[sdf_cook] body %u verts=%u tris=%u cells=%u %.0f ms\n",
                         b, vcount, tcount, sdf.CellCount(), ms);
        }
        if (sdf.CellCount() == 0u) continue;  // degenerate; leave kNoSdf.
        const uint32_t sdf_idx = AppendSdf(blob.sdfs, sdf);
        by_hash.emplace(key, sdf_idx);
        blob.sdfs.body_sdf_indices[b] = sdf_idx;
    }
}

uint32_t AppendFineSdf(CookedFineSdfTable& table,
                       const collision::sdf::FineSdfData& fsdf) {
    const uint32_t index = table.Count();
    collision::sdf::FineSdfHeader hdr = fsdf.header;
    collision::sdf::FineSdfAuxHeader aux = fsdf.aux;
    hdr.coarse_cell_offset = static_cast<uint32_t>(table.coarse_cells.size());
    hdr.coarse_phi_offset = static_cast<uint32_t>(table.coarse_phi.size());
    hdr.brick_offset = static_cast<uint32_t>(table.brick_bounds.size());
    hdr.occ_l0_offset = static_cast<uint32_t>(table.occupancy_l0.size());
    aux.occ_l1_offset = static_cast<uint32_t>(table.occupancy_l1.size());
    table.headers.push_back(hdr);
    table.aux_headers.push_back(aux);
    table.coarse_cells.insert(table.coarse_cells.end(),
                              fsdf.coarse_cells.begin(), fsdf.coarse_cells.end());
    table.coarse_phi.insert(table.coarse_phi.end(),
                            fsdf.coarse_phi.begin(), fsdf.coarse_phi.end());
    table.brick_bounds.insert(table.brick_bounds.end(),
                              fsdf.brick_bounds.begin(), fsdf.brick_bounds.end());
    table.occupancy_l1.insert(table.occupancy_l1.end(),
                              fsdf.occupancy_l1.begin(), fsdf.occupancy_l1.end());
    table.occupancy_l0.insert(table.occupancy_l0.end(),
                              fsdf.occupancy_l0.begin(), fsdf.occupancy_l0.end());
    table.bricks.insert(table.bricks.end(), fsdf.bricks.begin(), fsdf.bricks.end());
    return index;
}

collision::sdf::FineSdfData GetOrBakeFineSdf(
    const collision::sdf::FineSdfBakeBackend& backend,
    const std::string& cache_key,
    const float* vertices, uint32_t vertex_count,
    const uint32_t* indices, uint32_t triangle_count,
    const collision::sdf::FineSdfParams& params) {
    const std::filesystem::path cache_dir(kDecomposeCacheDir);
    const std::filesystem::path cache_file = cache_dir / (cache_key + ".nukafsdf");
    collision::sdf::FineSdfData fsdf{};
    if (collision::sdf::LoadFineSdfFile(cache_file.string(), &fsdf)) {
        return fsdf;
    }
    fsdf = backend.Bake(vertices, vertex_count, indices, triangle_count, params);
    if (!fsdf.Empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cache_dir, ec);
        (void)collision::sdf::SaveFineSdfFile(cache_file.string(), fsdf);
    }
    return fsdf;
}

void CookFineSdfsForGeometry(const CookedConvexGeometry& geom,
                             CookedFineSdfTable& table,
                             const collision::sdf::FineSdfParams& params,
                             std::unordered_map<std::string, uint32_t>& by_hash) {
    const auto& backend = collision::sdf::DefaultFineSdfBakeBackend();
    table.piece_fine_sdf_indices.assign(geom.Count(), kNoSdf);
    for (uint32_t piece = 0u; piece < geom.Count(); ++piece) {
        const uint32_t vbase = geom.vertex_offsets[piece];
        const uint32_t vcount = geom.vertex_counts[piece];
        const uint32_t ibase = geom.index_offsets[piece];
        const uint32_t icount = geom.index_counts[piece];
        if (vcount == 0u || icount < 3u) continue;
        const float* vptr = geom.vertices.data() + static_cast<size_t>(vbase) * 3u;
        const uint32_t* iptr = geom.indices.data() + ibase;
        const uint32_t tri_count = icount / 3u;
        const std::string key = backend.CacheKey(vptr, vcount, iptr, tri_count, params);
        const auto it = by_hash.find(key);
        if (it != by_hash.end()) {
            table.piece_fine_sdf_indices[piece] = it->second;
            continue;
        }
        const auto fsdf = GetOrBakeFineSdf(backend, key, vptr, vcount, iptr, tri_count, params);
        if (fsdf.Empty()) continue;
        const uint32_t idx = AppendFineSdf(table, fsdf);
        by_hash.emplace(key, idx);
        table.piece_fine_sdf_indices[piece] = idx;
    }
}

void CookLinkVisualFineSdfs(const SceneIR& scene,
                            CookedBlob& blob,
                            const collision::sdf::FineSdfParams& params,
                            std::unordered_map<std::string, uint32_t>& by_hash) {
    blob.fine_sdfs.body_fine_sdf_indices.assign(blob.body_count, kNoSdf);
    const auto& shapes = scene.Shapes();
    auto collides = [](const CollisionShapeRecord& s) {
        return s.contype != 0u || s.conaffinity != 0u;
    };
    std::vector<uint32_t> body_collide_shape(blob.body_count, ~0u);
    std::vector<uint32_t> body_anchor_shape(blob.body_count, ~0u);
    for (uint32_t i = 0u; i < shapes.size(); ++i) {
        const CollisionShapeRecord& s = shapes[i];
        if (s.body_id >= blob.body_count) continue;
        if (collides(s) && body_collide_shape[s.body_id] == ~uint32_t(0))
            body_collide_shape[s.body_id] = i;
        const bool is_primitive = s.type == ShapeType::Sphere ||
                                  s.type == ShapeType::Box ||
                                  s.type == ShapeType::Capsule ||
                                  s.type == ShapeType::Cylinder;
        if (is_primitive && body_anchor_shape[s.body_id] == ~uint32_t(0))
            body_anchor_shape[s.body_id] = i;
    }
    const auto& backend = collision::sdf::DefaultFineSdfBakeBackend();
    for (uint32_t b = 0u; b < blob.body_count; ++b) {
        if (body_collide_shape[b] == ~uint32_t(0)) continue;
        const uint32_t anchor = body_anchor_shape[b];
        const math::Transform to_collision =
            anchor != ~uint32_t(0) ? shapes[anchor].local_transform.Inverse()
                                   : math::Transform::Identity();
        std::vector<float> verts;
        std::vector<uint32_t> idx;
        for (uint32_t i = 0u; i < shapes.size(); ++i) {
            const CollisionShapeRecord& vis = shapes[i];
            if (vis.body_id != b || collides(vis)) continue;
            if (vis.mesh_vertices.empty() || vis.mesh_indices.empty()) continue;
            const math::Transform xform = to_collision * vis.local_transform;
            const uint32_t base = static_cast<uint32_t>(verts.size() / 3u);
            const uint32_t vn = static_cast<uint32_t>(vis.mesh_vertices.size() / 3u);
            for (uint32_t v = 0u; v < vn; ++v) {
                const math::Vec3 p = xform.TransformPoint(
                    {vis.mesh_vertices[v * 3u], vis.mesh_vertices[v * 3u + 1u],
                     vis.mesh_vertices[v * 3u + 2u]});
                verts.push_back(p.x); verts.push_back(p.y); verts.push_back(p.z);
            }
            for (uint32_t e : vis.mesh_indices) idx.push_back(base + e);
        }
        const uint32_t vcount = static_cast<uint32_t>(verts.size() / 3u);
        const uint32_t tcount = static_cast<uint32_t>(idx.size() / 3u);
        if (vcount == 0u || tcount == 0u) continue;
        const std::string key = backend.CacheKey(verts.data(), vcount, idx.data(), tcount, params);
        const auto it = by_hash.find(key);
        if (it != by_hash.end()) {
            blob.fine_sdfs.body_fine_sdf_indices[b] = it->second;
            continue;
        }
        const auto fsdf = GetOrBakeFineSdf(
            backend, key, verts.data(), vcount, idx.data(), tcount, params);
        if (fsdf.Empty()) continue;
        const uint32_t fsdf_idx = AppendFineSdf(blob.fine_sdfs, fsdf);
        by_hash.emplace(key, fsdf_idx);
        blob.fine_sdfs.body_fine_sdf_indices[b] = fsdf_idx;
    }
}

// Resolve the cooked per-shape friction μ from the per-shape override and the
// (optional) per-material default. Friction resolution precedence (v0.8 C1a):
//   1. shape.friction_mu  if >= 0   (explicit per-shape override)
//   2. else material.friction_mu    if the shape has a valid material_id
//   3. else 1.0f                    (MuJoCo default)
float ResolveShapeFriction(const SceneIR& scene, const CollisionShapeRecord& src) {
    if (src.friction_mu >= 0.0f) {
        return src.friction_mu;                              // (1) per-shape override
    }
    if (src.material_id < scene.Materials().size()) {        // (2) per-material default
        return scene.Materials()[src.material_id].friction_mu;
    }
    return 1.0f;                                             // (3) MuJoCo default
}

// Push one cooked shape row AND its parallel contact-param row in lockstep, so
// the two tables can never desync. A single source CollisionShapeRecord may
// emit MULTIPLE cooked rows (one per V-HACD piece) — each call here appends one
// row to BOTH tables, and all pieces of a mesh inherit the parent's contact
// metadata (resolved_friction is computed once per source shape). (v0.8 C1a)
void PushShapeRow(CookedShapeTable& shapes,
                  CookedContactParamTable& contact_params,
                  const CollisionShapeRecord& src,
                  ShapeType type,
                  uint32_t convex_geometry_index,
                  float resolved_friction) {
    shapes.types.push_back(type);
    shapes.body_ids.push_back(src.body_id);
    shapes.material_ids.push_back(src.material_id);
    shapes.local_transforms.push_back(src.local_transform);
    shapes.half_extents.push_back(src.half_extents);
    shapes.radii.push_back(src.radius);
    shapes.half_heights.push_back(src.half_height);
    shapes.convex_geometry_indices.push_back(convex_geometry_index);
    shapes.mesh_contact_modes.push_back(static_cast<uint8_t>(src.mesh_contact));
    shapes.source_ids.push_back(src.id);

    // Parallel contact-param row (copied verbatim except the resolved friction).
    contact_params.contypes.push_back(src.contype);
    contact_params.names.push_back(src.name);
    contact_params.conaffinities.push_back(src.conaffinity);
    contact_params.groups.push_back(src.collision_group);
    contact_params.solref0.push_back(src.solref[0]);
    contact_params.solref1.push_back(src.solref[1]);
    for (int k = 0; k < 5; ++k) {
        contact_params.solimp.push_back(src.solimp[k]);  // flattened, row-major
    }
    contact_params.frictions.push_back(resolved_friction);
    contact_params.friction_spin.push_back(src.friction_spin);
    contact_params.friction_roll.push_back(src.friction_roll);
    contact_params.law_sources.push_back(src.law_source);
    contact_params.condims.push_back(src.condim);
    contact_params.priorities.push_back(src.priority);
    contact_params.solmix.push_back(src.solmix);
    contact_params.margins.push_back(src.margin);
    contact_params.gaps.push_back(src.gap);
}

// Bake the cook-time filtered-pair policy (v0.8 C1c). Called AFTER bodies /
// joints / shapes are cooked. Implements three of MuJoCo's four filtering
// precedence levels (research doc §8); the fourth (contype/conaffinity bitmask)
// stays a per-pair runtime check from CookedContactParamTable.
//
//   excluded_body_pairs = union of:
//     (a) scene.ExcludePairs()  -- authored <contact><exclude>, already (min,max)
//     (b) weld auto-exclude -- Fixed joints weld bodies into clusters; pairs within
//         a cluster and between a cluster and its joint parent's cluster are excluded
//         (MuJoCo's weldbody and filterparent rules). Joints with a kInvalidBody parent
//         or child (e.g. a floating-base Free joint) are SKIPPED.
//     ...canonicalized (min,max), deduplicated, ascending-sorted (binary search).
//   LIMITATION: bodies welded together WITHOUT a joint (a Fixed weld expressed
//   purely structurally, not as a JointRecord) do not form clusters in v0.8.
//
//   explicit_pairs = scene.ContactPairs() copied as-authored (NOT geom-merged):
//     each ContactPairOverride's params are stored verbatim into the
//     MergedContactParams (C1b pre-filled MuJoCo defaults for omitted attrs).
//     v0.8 does NOT merge omitted <pair> attributes with the per-geom params.
//     geom1/geom2 canonicalized (min,max) and ascending-sorted (binary search).
//     These are in SOURCE-shape space; the source->cooked-row expansion for a
//     decomposed mesh is a C2 concern (see CookedExplicitPair doc).
//
//   system_pairs = default all-enabled (forward-looking seam for C2).
void BuildFilteredPairPolicy(const SceneIR& scene, CookedBlob& blob) {
    CookedFilterPolicy& policy = blob.filter_policy;

    // -- excluded_body_pairs ------------------------------------------------
    std::vector<std::pair<BodyId, BodyId>> excludes;
    excludes.reserve(scene.ExcludePairs().size() + scene.Joints().size());

    for (const auto& p : scene.ExcludePairs()) {
        BodyId a = p.first, b = p.second;
        if (b < a) std::swap(a, b);  // re-canonicalize defensively
        excludes.emplace_back(a, b);
    }
    const BodyId body_count = static_cast<BodyId>(scene.Bodies().size());
    std::vector<BodyId> parent(body_count, kInvalidBody);
    std::vector<uint8_t> jointed(body_count, 0u), movable(body_count, 0u);
    for (const auto& j : scene.Joints()) {
        if (j.parent_body >= body_count || j.child_body >= body_count ||
            j.parent_body == j.child_body) {
            continue;  // floating-base / parentless joint: no body pair
        }
        parent[j.child_body] = j.parent_body;
        jointed[j.child_body] = 1u;
        movable[j.child_body] |= j.type != JointType::Fixed;
    }
    auto weld = [&](BodyId body) {
        for (BodyId hops = 0; hops < body_count && jointed[body] && !movable[body]; ++hops)
            body = parent[body];
        return body;
    };
    std::vector<std::vector<BodyId>> clusters(body_count);
    for (BodyId body = 0; body < body_count; ++body) clusters[weld(body)].push_back(body);
    auto exclude = [&](BodyId a, BodyId b) {
        if (a != b) excludes.emplace_back(std::min(a, b), std::max(a, b));
    };
    for (BodyId root = 0; root < body_count; ++root) {
        const auto& members = clusters[root];
        for (size_t i = 0; i < members.size(); ++i)
            for (size_t k = i + 1; k < members.size(); ++k) exclude(members[i], members[k]);
        if (members.empty() || parent[root] == kInvalidBody) continue;
        for (BodyId other : clusters[weld(parent[root])])
            for (BodyId member : members) exclude(member, other);
    }
    std::sort(excludes.begin(), excludes.end());
    excludes.erase(std::unique(excludes.begin(), excludes.end()), excludes.end());
    policy.excluded_body_pairs = std::move(excludes);

    // -- explicit_pairs (as-authored, NOT merged) ---------------------------
    std::vector<CookedExplicitPair> explicit_pairs;
    explicit_pairs.reserve(scene.ContactPairs().size());
    for (const auto& ov : scene.ContactPairs()) {
        CookedExplicitPair ep;
        ep.geom1 = ov.geom1;
        ep.geom2 = ov.geom2;
        if (ep.geom2 < ep.geom1) std::swap(ep.geom1, ep.geom2);  // canonical
        // The contact profile carries one rolling coefficient for both tangent axes.
        if (ov.friction[4] != ov.friction[3])
            throw std::runtime_error("Contact pair rolling friction must be equal about both tangent axes");
        ep.params.condim        = ov.condim;
        ep.params.mu1           = ov.friction[0];
        ep.params.mu2           = ov.friction[1];
        ep.params.friction_spin = ov.friction[2];
        ep.params.friction_roll = ov.friction[3];
        for (int k = 0; k < 2; ++k) ep.params.solref[k] = ov.solref[k];
        for (int k = 0; k < 2; ++k) ep.params.solreffriction[k] = ov.solreffriction[k];
        for (int k = 0; k < 5; ++k) ep.params.solimp[k] = ov.solimp[k];
        ep.params.margin        = ov.margin;
        ep.params.gap           = ov.gap;
        explicit_pairs.push_back(ep);
    }
    std::sort(explicit_pairs.begin(), explicit_pairs.end(),
              [](const CookedExplicitPair& x, const CookedExplicitPair& y) {
                  if (x.geom1 != y.geom1) return x.geom1 < y.geom1;
                  return x.geom2 < y.geom2;
              });
    policy.explicit_pairs = std::move(explicit_pairs);

    // -- system_pairs: default all-enabled (SystemPairMatrix ctor). ----------
}

// Joints must form trees of revolute, prismatic, spherical and fixed joints rooted at fixed or free bodies.
void ValidateJointTopology(const SceneIR& scene) {
    const auto& bodies = scene.Bodies();
    const auto& joints = scene.Joints();
    const BodyId body_count = static_cast<BodyId>(bodies.size());
    std::vector<JointId> incoming(body_count, kInvalidJoint);
    std::vector<BodyId> group(body_count);
    for (BodyId body = 0u; body < body_count; ++body) group[body] = body;
    auto root = [&](BodyId body) {
        while (group[body] != body) body = group[body] = group[group[body]];
        return body;
    };
    for (JointId id = 0u; id < joints.size(); ++id) {
        const JointRecord& joint = joints[id];
        const std::string name = "Joint '" + joint.name + "'";
        if (joint.child_body >= body_count || joint.child_body == joint.parent_body)
            throw std::invalid_argument(name + " needs a child body distinct from its parent");
        const std::string child = "body '" + bodies[joint.child_body].name + "'";
        if (incoming[joint.child_body] != kInvalidJoint)
            throw std::invalid_argument(name + " gives " + child + " a second parent joint after '" +
                                        joints[incoming[joint.child_body]].name + "'");
        incoming[joint.child_body] = id;
        if (joint.type == JointType::Free) continue;
        if (joint.parent_body >= body_count)
            throw std::invalid_argument(name + " attaches " + child + " to the world; articulation "
                                        "roots must be fixed bodies or use a free joint");
        const BodyId a = root(joint.parent_body);
        const BodyId b = root(joint.child_body);
        if (a == b) throw std::invalid_argument(name + " closes a kinematic loop at " + child);
        group[a] = b;
    }
}

} // namespace

CookedBlob CookScene(const SceneIR& scene) {
    return CookScene(scene, CookSceneOptions{});
}

CookedBlob CookScene(const SceneIR& scene, const CookSceneOptions& options) {
    ValidateJointTopology(scene);
    CookedBlob blob;
    blob.solver_options = scene.SolverOptions();

    const auto& bodies = scene.Bodies();
    blob.body_count = static_cast<uint32_t>(bodies.size());
    blob.bodies.poses.reserve(bodies.size());
    blob.bodies.local_poses.reserve(bodies.size());
    blob.bodies.inertial_frames.reserve(bodies.size());
    blob.bodies.masses.reserve(bodies.size());
    blob.bodies.inertias.reserve(bodies.size());
    blob.bodies.inv_masses.reserve(bodies.size());
    blob.bodies.inv_inertias.reserve(bodies.size());
    blob.bodies.is_static.reserve(bodies.size());
    blob.bodies.gravity_compensation.reserve(bodies.size());

    for (const auto& b : bodies) {
        blob.bodies.poses.push_back(ResolveWorldTransform(scene, b.id));
        blob.bodies.local_poses.push_back(b.local_transform);
        blob.bodies.inertial_frames.push_back(b.inertial_transform);
        blob.bodies.masses.push_back(b.is_static ? 0.0f : b.mass);
        blob.bodies.inertias.push_back(b.is_static ? math::Vec3::Zero() : b.inertia);

        if (b.is_static) {
            blob.bodies.inv_masses.push_back(0.0f);
            blob.bodies.inv_inertias.push_back(math::Vec3::Zero());
        } else {
            blob.bodies.inv_masses.push_back((b.mass > 0.0f) ? (1.0f / b.mass) : 0.0f);
            blob.bodies.inv_inertias.push_back({
                (b.inertia.x > 0.0f) ? (1.0f / b.inertia.x) : 0.0f,
                (b.inertia.y > 0.0f) ? (1.0f / b.inertia.y) : 0.0f,
                (b.inertia.z > 0.0f) ? (1.0f / b.inertia.z) : 0.0f
            });
        }

        blob.bodies.is_static.push_back(b.is_static ? uint8_t(1) : uint8_t(0));
        blob.bodies.gravity_compensation.push_back(b.gravity_compensation);
    }

    const auto& joints = scene.Joints();
    blob.joint_count = static_cast<uint32_t>(joints.size());
    blob.joints.types.reserve(joints.size());
    blob.joints.parent_bodies.reserve(joints.size());
    blob.joints.child_bodies.reserve(joints.size());
    blob.joints.axes.reserve(joints.size());
    blob.joints.parent_frames.reserve(joints.size());
    blob.joints.child_frames.reserve(joints.size());
    blob.joints.lower_limits.reserve(joints.size());
    blob.joints.upper_limits.reserve(joints.size());
    blob.joints.limit_flags.reserve(joints.size());
    blob.joints.dampings.reserve(joints.size());
    blob.joints.armatures.reserve(joints.size());
    blob.joints.initial_positions.reserve(joints.size());
    blob.joints.frictionlosses.reserve(joints.size());
    blob.joints.actuator_force_limits.reserve(joints.size());
    blob.joints.actuator_gravity_compensation.reserve(joints.size());
    blob.joints.stiffnesses.reserve(joints.size());
    blob.joints.spring_references.reserve(joints.size());
    blob.joints.mimic_sources.reserve(joints.size());
    blob.joints.mimic_multipliers.reserve(joints.size());
    blob.joints.mimic_offsets.reserve(joints.size());

    for (const auto& j : joints) {
        blob.joints.types.push_back(j.type);
        blob.joints.parent_bodies.push_back(j.parent_body);
        blob.joints.child_bodies.push_back(j.child_body);
        // A joint turns or slides by its coordinate along the unit axis, as MuJoCo, URDF and USD define it.
        blob.joints.axes.push_back(j.axis.Normalized());
        blob.joints.parent_frames.push_back(j.parent_frame);
        blob.joints.child_frames.push_back(j.child_frame);
        blob.joints.lower_limits.push_back(j.lower_limit);
        blob.joints.upper_limits.push_back(j.upper_limit);
        blob.joints.limit_flags.push_back(
            static_cast<uint8_t>((j.has_lower_limit ? 1u : 0u) |
                                 (j.has_upper_limit ? 2u : 0u)));
        blob.joints.dampings.push_back(j.damping);
        blob.joints.armatures.push_back(j.armature);
        blob.joints.initial_positions.push_back(j.initial_position);
        blob.joints.frictionlosses.push_back(j.frictionloss);
        blob.joints.actuator_force_limits.push_back(j.actuator_force_limit);
        blob.joints.actuator_gravity_compensation.push_back(j.actuator_gravity_compensation ? 1u : 0u);
        blob.joints.stiffnesses.push_back(j.stiffness);
        blob.joints.spring_references.push_back(j.spring_reference);
        blob.joints.law_sources.push_back(j.law_source);
        blob.joints.limit_references.push_back(j.limit_reference);
        blob.joints.friction_references.push_back(j.friction_reference);
        blob.joints.limit_margins.push_back(j.limit_margin);
        blob.joints.mimic_sources.push_back(j.mimic_source);
        blob.joints.mimic_multipliers.push_back(j.mimic_multiplier);
        blob.joints.mimic_offsets.push_back(j.mimic_offset);
    }

    const auto& shapes = scene.Shapes();
    blob.shapes.types.reserve(shapes.size());
    blob.shapes.body_ids.reserve(shapes.size());
    blob.shapes.material_ids.reserve(shapes.size());
    blob.shapes.local_transforms.reserve(shapes.size());
    blob.shapes.half_extents.reserve(shapes.size());
    blob.shapes.radii.reserve(shapes.size());
    blob.shapes.half_heights.reserve(shapes.size());
    blob.shapes.convex_geometry_indices.reserve(shapes.size());
    blob.shapes.mesh_contact_modes.reserve(shapes.size());
    // Contact-param table is parallel to the shape rows (>= shapes.size() once
    // meshes decompose); reserve the lower bound. v0.8 C1a.
    blob.contact_params.contypes.reserve(shapes.size());
    blob.contact_params.conaffinities.reserve(shapes.size());
    blob.contact_params.groups.reserve(shapes.size());
    blob.contact_params.solref0.reserve(shapes.size());
    blob.contact_params.solref1.reserve(shapes.size());
    blob.contact_params.solimp.reserve(shapes.size() * 5);
    blob.contact_params.frictions.reserve(shapes.size());
    blob.contact_params.condims.reserve(shapes.size());
    blob.contact_params.priorities.reserve(shapes.size());
    blob.contact_params.solmix.reserve(shapes.size());
    blob.contact_params.margins.reserve(shapes.size());
    blob.contact_params.gaps.reserve(shapes.size());

    for (const auto& s : shapes) {
        // Resolve friction ONCE per source shape; all cooked rows this shape
        // emits (incl. every V-HACD piece) inherit the same contact metadata.
        const float resolved_friction = ResolveShapeFriction(scene, s);

        const bool is_mesh =
            (s.type == ShapeType::TriMesh || s.type == ShapeType::ConvexHull);
        const bool has_geometry = !s.mesh_vertices.empty() && !s.mesh_indices.empty();
        const bool shape_collides = (s.contype != 0u) || (s.conaffinity != 0u);
        if (is_mesh && shape_collides && !has_geometry)
            throw std::invalid_argument("Collision mesh '" + s.name + "' on body " +
                std::to_string(s.body_id) + " requires vertices and triangles");

        // Primitives and unresolved visual-only meshes retain their authored row.
        if (!is_mesh || !has_geometry) {
            PushShapeRow(blob.shapes, blob.contact_params, s, s.type,
                         kNoConvexGeometry, resolved_friction);
            continue;
        }

        // Bake a colliding mesh's authored local pose into its geometry: cooked
        // convex pieces are consumed as BODY-frame data (no local-pose lane).
        CollisionShapeRecord baked;
        const CollisionShapeRecord* rowp = &s;
        if (shape_collides && !IsIdentityLocal(s.local_transform)) {
            baked = s;
            for (size_t v = 0; v + 2 < baked.mesh_vertices.size(); v += 3) {
                const math::Vec3 p = s.local_transform.TransformPoint(
                    {baked.mesh_vertices[v + 0], baked.mesh_vertices[v + 1],
                     baked.mesh_vertices[v + 2]});
                baked.mesh_vertices[v + 0] = p.x;
                baked.mesh_vertices[v + 1] = p.y;
                baked.mesh_vertices[v + 2] = p.z;
            }
            baked.local_transform = math::Transform::Identity();
            rowp = &baked;
        }
        const CollisionShapeRecord& r = *rowp;
        const std::string shape_name = r.name.empty()
            ? scene.GetBody(r.body_id).name : r.name;
        if (r.mesh_vertices.size() % 3u != 0u || r.mesh_indices.size() % 3u != 0u ||
            r.mesh_vertices.size() / 3u > uint64_t(~uint32_t(0)) ||
            r.mesh_indices.size() > uint64_t(~uint32_t(0)))
            throw std::invalid_argument("Collision mesh arrays exceed complete triangle storage");

        const auto mode = ToCookerMode(r.decompose_mode);
        if (mode != import::cooker::DecomposeMode::Force) {
            uint32_t source_edges = 0u;
            uint32_t nonmanifold_edges = 0u;
            // An error limit alone asks for the fewest triangles within it, down to 64.
            const bool reduce = r.mesh_triangle_limit > 0u || r.mesh_error_limit > 0.0f;
            const float error_limit = r.mesh_error_limit > 0.0f ? r.mesh_error_limit : 0.001f;
            const uint32_t seed_triangles = r.mesh_triangle_limit > 0u ? r.mesh_triangle_limit : 64u;
            if (shape_collides && r.type == ShapeType::TriMesh) {
                const auto topology = import::cooker::CookMeshEdges(
                    r.mesh_vertices.data(), static_cast<uint32_t>(r.mesh_vertices.size() / 3u),
                    r.mesh_indices.data(), static_cast<uint32_t>(r.mesh_indices.size() / 3u));
                source_edges = topology.topology_edge_count;
                nonmanifold_edges = topology.info.nonmanifold_count;
                if (reduce && uint64_t{nonmanifold_edges} * 100u > source_edges)
                    throw std::runtime_error("Collision shape " + std::to_string(r.id) +
                        " (" + shape_name + ") has " + std::to_string(nonmanifold_edges) +
                        " nonmanifold edges among " + std::to_string(source_edges));
            }
            auto surface_options = options.mesh_surface;
            surface_options.oriented_surface = r.mesh_oriented;
            surface_options.decompose = surface_options.decompose && shape_collides &&
                mode == import::cooker::DecomposeMode::Auto;
            const bool simplify = shape_collides && r.type == ShapeType::TriMesh &&
                r.mesh_contact == CollisionShapeRecord::MeshContact::Ogc && reduce &&
                r.mesh_indices.size() / 3u > seed_triangles;
            import::cooker::SimplifiedMesh reduced;
            float sampled_error = 0.0f, reverse_error = 0.0f;
            if (simplify) {
                try {
                    auto result = SimplifyWithinError(
                        r.mesh_vertices, r.mesh_indices, seed_triangles, error_limit);
                    sampled_error = result.sampled_error;
                    reverse_error = result.reverse_error;
                    reduced = std::move(result.mesh);
                } catch (const std::exception& error) {
                    throw std::runtime_error("Collision shape " + std::to_string(r.id) +
                        " (" + shape_name + "): " + error.what());
                }
            }
            const uint32_t geom_index = AppendConvexGeometry(blob.convex_geometry,
                simplify ? reduced.vertices : r.mesh_vertices,
                simplify ? reduced.indices : r.mesh_indices, 0.0f,
                r.type == ShapeType::ConvexHull, surface_options);
            if (shape_collides && r.type == ShapeType::TriMesh) {
                CookedMeshReport report;
                report.shape_id = r.id;
                report.body_id = r.body_id;
                report.name = shape_name;
                report.target_triangles = r.mesh_triangle_limit;
                report.actual_triangles = simplify
                    ? static_cast<uint32_t>(reduced.indices.size() / 3u)
                    : static_cast<uint32_t>(r.mesh_indices.size() / 3u);
                report.source_edges = source_edges;
                report.nonmanifold_edges = nonmanifold_edges;
                report.sampled_one_sided_hausdorff = sampled_error;
                report.sampled_reverse_hausdorff = reverse_error;
                report.min_altitude = MinTriangleAltitude(
                    simplify ? reduced.vertices : r.mesh_vertices,
                    simplify ? reduced.indices : r.mesh_indices);
                std::fprintf(stderr,
                    "[MeshCook] shape=%s body=%u target=%u actual=%u sampled_error_mm=%.6g "
                    "reverse_error_mm=%.6g nonmanifold=%u/%u min_altitude_um=%.6g "
                    "error_limit_mm=%.6g source=%u\n",
                    report.name.c_str(), report.body_id, report.target_triangles,
                    report.actual_triangles,
                    static_cast<double>(report.sampled_one_sided_hausdorff) * 1000.0,
                    static_cast<double>(report.sampled_reverse_hausdorff) * 1000.0,
                    report.nonmanifold_edges, report.source_edges,
                    static_cast<double>(report.min_altitude) * 1.0e6,
                    reduce ? static_cast<double>(error_limit) * 1000.0 : 0.0,
                    static_cast<uint32_t>(r.mesh_indices.size() / 3u));
                if (reduce && (report.sampled_one_sided_hausdorff > error_limit ||
                               report.sampled_reverse_hausdorff > error_limit))
                    throw std::runtime_error("Collision shape " + std::to_string(r.id) +
                        " (" + shape_name + ") sampled Hausdorff error exceeds its limit");
                blob.mesh_reports.push_back(std::move(report));
            }
            PushShapeRow(blob.shapes, blob.contact_params, r, r.type,
                         geom_index, resolved_friction);
            continue;
        }

        // Only explicit decomposition may replace the authored surface by convex pieces.
        import::cooker::ValidateMeshSurfaceInput(r.mesh_vertices.data(),
            static_cast<uint32_t>(r.mesh_vertices.size() / 3u), r.mesh_indices.data(),
            static_cast<uint32_t>(r.mesh_indices.size() / 3u));
        import::cooker::ConvexDecompositionParams params;
        params.max_pieces = r.decompose_max_pieces;
        bool decompose_hit = false;
        const auto result = import::cooker::DecomposeMeshCached(
            r.mesh_vertices.data(),
            static_cast<uint32_t>(r.mesh_vertices.size() / 3),
            r.mesh_indices.data(),
            static_cast<uint32_t>(r.mesh_indices.size() / 3),
            params,
            kDecomposeCacheDir,
            &decompose_hit);
        (void)decompose_hit;

        if (!result.succeeded || result.pieces.empty()) {
            throw std::runtime_error("Requested collision mesh decomposition failed");
        }

        for (const auto& piece : result.pieces) {
            const uint32_t geom_index = AppendConvexGeometry(
                blob.convex_geometry, piece.vertices, piece.indices, piece.volume, true);
            PushShapeRow(blob.shapes, blob.contact_params, r,
                         ShapeType::ConvexHull, geom_index, resolved_friction);
        }
    }

    blob.shape_count = static_cast<uint32_t>(blob.shapes.types.size());

    // v0.8 C1c: bake the filtered-pair policy now that bodies / joints / shapes
    // are cooked (excludes derive from joints; explicit pairs from shapes).
    BuildFilteredPairPolicy(scene, blob);

    // v0.7 p07: cook a narrow-band SDF per unique convex-geometry piece,
    // deduplicated by content hash. The leaf cooker stays dependency-free, so
    // the dedup/byte stats are returned here; we SURFACE an over-budget scene on
    // stderr (R-C ~80MB cap). The detailed stats remain reachable via
    // CookedSdfTable (Count() vs piece count; sum of per-cell bytes) for callers
    // / tests that want them.
    if (options.bake_sdf) {
        uint32_t unique = 0, total = 0;
        uint64_t bytes = 0;
        CookSdfsForGeometry(blob.convex_geometry, blob.sdfs, &unique, &total, &bytes);
        constexpr uint64_t kSdfMemoryCapBytes = 80ull * 1024ull * 1024ull;  // R-C
        if (bytes > kSdfMemoryCapBytes) {
            std::fprintf(stderr,
                         "[nuka cooker] WARNING: cooked SDF memory %llu bytes "
                         "(%u unique of %u pieces) exceeds the ~80MB cap (R-C); "
                         "consider coarser voxel_size or more aggressive sharing.\n",
                         static_cast<unsigned long long>(bytes), unique, total);
        }
    }

    // Per-body visual-mesh SDF (the tight silhouette for particle/MPM/rigid
    // contact). A no-op for primitive-only scenes (no visual trimesh to bake).
    if (options.bake_fine_sdf) {
        std::unordered_map<std::string, uint32_t> fine_by_hash;
        CookFineSdfsForGeometry(blob.convex_geometry, blob.fine_sdfs,
                                options.fine_sdf_params, fine_by_hash);
        if (options.bake_link_sdf) {
            CookLinkVisualFineSdfs(scene, blob, options.fine_sdf_params, fine_by_hash);
        }
    } else if (options.bake_link_sdf) {
        CookLinkVisualSdfs(scene, blob);
    }

    const auto& sensors = scene.Sensors();
    blob.sensor_count = static_cast<uint32_t>(sensors.size());
    blob.sensors.types.reserve(sensors.size());
    blob.sensors.attached_bodies.reserve(sensors.size());
    blob.sensors.local_transforms.reserve(sensors.size());
    blob.sensors.sample_rates_hz.reserve(sensors.size());

    for (const auto& s : sensors) {
        blob.sensors.types.push_back(s.type);
        blob.sensors.attached_bodies.push_back(s.mount_index);
        blob.sensors.local_transforms.push_back(s.local_offset);
        blob.sensors.sample_rates_hz.push_back(s.sample_rate_hz);
    }

    const auto& materials = scene.Materials();
    blob.material_count = static_cast<uint32_t>(materials.size());
    blob.materials.base_colors.reserve(materials.size());
    blob.materials.alphas.reserve(materials.size());
    blob.materials.roughnesses.reserve(materials.size());
    blob.materials.metallics.reserve(materials.size());

    for (const auto& m : materials) {
        blob.materials.base_colors.push_back(m.base_color);
        blob.materials.alphas.push_back(m.alpha);
        blob.materials.roughnesses.push_back(m.roughness);
        blob.materials.metallics.push_back(m.metallic);
    }

    const auto& cameras = scene.Cameras();
    blob.camera_count = static_cast<uint32_t>(cameras.size());
    blob.cameras.attached_bodies.reserve(cameras.size());
    blob.cameras.local_transforms.reserve(cameras.size());
    blob.cameras.vertical_fovs_degrees.reserve(cameras.size());
    blob.cameras.near_clips.reserve(cameras.size());
    blob.cameras.far_clips.reserve(cameras.size());

    for (const auto& c : cameras) {
        blob.cameras.attached_bodies.push_back(c.attached_body);
        blob.cameras.local_transforms.push_back(c.local_transform);
        blob.cameras.vertical_fovs_degrees.push_back(c.vertical_fov_degrees);
        blob.cameras.near_clips.push_back(c.near_clip);
        blob.cameras.far_clips.push_back(c.far_clip);
    }

    const auto& lights = scene.Lights();
    blob.light_count = static_cast<uint32_t>(lights.size());
    blob.lights.types.reserve(lights.size());
    blob.lights.attached_bodies.reserve(lights.size());
    blob.lights.local_transforms.reserve(lights.size());
    blob.lights.colors.reserve(lights.size());
    blob.lights.intensities.reserve(lights.size());

    for (const auto& l : lights) {
        blob.lights.types.push_back(l.type);
        blob.lights.attached_bodies.push_back(l.attached_body);
        blob.lights.local_transforms.push_back(l.local_transform);
        blob.lights.colors.push_back(l.color);
        blob.lights.intensities.push_back(l.intensity);
    }

    const auto& actuators = scene.Actuators();
    blob.actuator_count = static_cast<uint32_t>(actuators.size());
    blob.actuators.types.reserve(actuators.size());
    blob.actuators.joint_ids.reserve(actuators.size());
    blob.actuators.gains.reserve(actuators.size());
    blob.actuators.force_limits.reserve(actuators.size());
    blob.actuators.dampings.reserve(actuators.size());

    for (const auto& a : actuators) {
        blob.actuators.types.push_back(a.type);
        blob.actuators.joint_ids.push_back(a.joint_id);
        blob.actuators.gains.push_back(a.gain);
        blob.actuators.force_limits.push_back(a.force_limit);
        blob.actuators.dampings.push_back(a.damping);
    }

    return blob;
}

} // namespace nuka::scene
