// Host cooking for heightfields, sparse SDF grids, and collision mesh surfaces.

#include "scene/cook/cook_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

#include "collision/sdf/fine_sdf_types.hpp"
#include "collision/shape_kind.hpp"
#include "import/cooker/mesh_surface_cooker.hpp"
#include "nk/model/contact_capacity.hpp"
#include "nk/solve/collidable_owner.hpp"
#include "nk/solve/nk_row.hpp"
#include "scene/terrain/heightfield.hpp"

namespace nuka::scene::cook {

namespace {

void BindPrimitiveSurface(nk::Model& model, const float* vertices, uint32_t vertex_count,
                          const uint32_t* triangles, uint32_t triangle_count, uint32_t body) {
    nk::ModelCapacities& cap = model.capacities;
    auto surface = import::cooker::CookMeshSurface(vertices, vertex_count, triangles, triangle_count);
    auto edges = import::cooker::CookMeshEdges(vertices, vertex_count, triangles, triangle_count, false);
    surface.info.vertex_offset = static_cast<uint32_t>(model.hull_verts.size() / 3u);
    surface.info.triangle_offset = static_cast<uint32_t>(model.mesh_triangles.size() / 3u);
    surface.info.node_offset = static_cast<uint32_t>(model.mesh_bvh_nodes.size());
    edges.info.vertex_offset = surface.info.vertex_offset;
    edges.info.edge_offset = static_cast<uint32_t>(model.mesh_edges.size());
    edges.info.node_offset = static_cast<uint32_t>(model.mesh_edge_nodes.size());
    model.hull_verts.insert(model.hull_verts.end(), vertices, vertices + 3u * vertex_count);
    model.mesh_triangles.insert(model.mesh_triangles.end(), triangles, triangles + 3u * triangle_count);
    model.mesh_bvh_nodes.insert(model.mesh_bvh_nodes.end(), surface.nodes.begin(), surface.nodes.end());
    model.mesh_edges.insert(model.mesh_edges.end(), edges.edges.begin(), edges.edges.end());
    model.mesh_edge_nodes.insert(model.mesh_edge_nodes.end(), edges.nodes.begin(), edges.nodes.end());
    model.mesh_triangle_edges.insert(model.mesh_triangle_edges.end(),
        edges.triangle_edges.begin(), edges.triangle_edges.end());
    model.mesh_triangle_vertex_owner.insert(model.mesh_triangle_vertex_owner.end(),
        edges.triangle_vertex_owner.begin(), edges.triangle_vertex_owner.end());
    if (model.mesh_surface_info.size() <= body) model.mesh_surface_info.resize(body + 1u);
    if (model.mesh_edge_info.size() <= body) model.mesh_edge_info.resize(body + 1u);
    model.mesh_surface_info[body] = surface.info;
    model.mesh_edge_info[body] = edges.info;
    cap.max_hull_verts = static_cast<uint32_t>(model.hull_verts.size() / 3u);
    cap.max_mesh_triangles = static_cast<uint32_t>(model.mesh_triangles.size() / 3u);
    cap.max_mesh_bvh_nodes = static_cast<uint32_t>(model.mesh_bvh_nodes.size());
    cap.max_mesh_edges = static_cast<uint32_t>(model.mesh_edges.size());
    cap.max_mesh_edge_nodes = static_cast<uint32_t>(model.mesh_edge_nodes.size());
}

// Excludes immovable non-link rows from pairing with the static heightfield leaf.
void ExcludeStaticRowsFromField(nk::Model& model, uint32_t field_row) {
    nk::ModelCapacities& cap = model.capacities;
    const auto staged = [&](const std::vector<uint32_t>& table) {
        std::vector<uint32_t> values(cap.bodies_per_env, ~0u);
        std::copy_n(table.begin(), std::min(table.size(), values.size()), values.begin());
        return values;
    };
    const auto link = staged(model.body_to_link);
    const auto articulation = staged(model.body_to_articulation);
    const auto proxy = staged(model.body_collidable_body);
    for (uint32_t row = 0u; row < field_row; ++row) {
        const nk::CollidableOwner owner = nk::ResolveCollidableOwner(
            model.shape_table_rows[row].body_id, 0u, row, cap.bodies_per_env, cap.links_per_env,
            cap.articulations_per_env, link.data(), articulation.data(), proxy.data());
        if (owner.kind == nk::kNkSideStatic ||
            (owner.kind == nk::kNkSideRigid && model.body_init[owner.body].inv_mass == 0.0f))
            model.excluded_pairs.push_back((uint64_t{row} << 32u) | field_row);
    }
    std::sort(model.excluded_pairs.begin(), model.excluded_pairs.end());
    model.excluded_pairs.erase(std::unique(model.excluded_pairs.begin(), model.excluded_pairs.end()),
                               model.excluded_pairs.end());
    cap.max_excluded_pairs = static_cast<uint32_t>(model.excluded_pairs.size());
}

}  // namespace

namespace detail {

// Surface samples retain the first occurrence of each vertex and edge midpoint.
uint32_t CookHullSamples(const CookedConvexGeometry& geo, uint32_t piece,
                         std::vector<float>& out) {
    if (piece >= geo.Count()) return 0u;
    const uint32_t voff = geo.vertex_offsets[piece];
    const uint32_t vcnt = geo.vertex_counts[piece];
    const uint32_t ioff = geo.index_offsets[piece];
    const uint32_t icnt = geo.index_counts[piece];
    const uint32_t start = static_cast<uint32_t>(out.size() / 3u);
    std::set<std::array<float, 3>> points;
    const auto append = [&](const std::array<float, 3>& point) {
        if (points.insert(point).second) out.insert(out.end(), point.begin(), point.end());
    };
    for (uint32_t v = 0; v < vcnt; ++v) {
        const size_t at = (static_cast<size_t>(voff) + v) * 3u;
        append({geo.vertices[at], geo.vertices[at + 1], geo.vertices[at + 2]});
    }
    std::vector<uint64_t> seen;
    seen.reserve(icnt);
    auto edge_key = [](uint32_t a, uint32_t b) -> uint64_t {
        const uint32_t lo = a < b ? a : b, hi = a < b ? b : a;
        return (static_cast<uint64_t>(lo) << 32) | hi;
    };
    for (uint32_t t = 0; t + 2 < icnt; t += 3u) {
        const uint32_t i0 = geo.indices[ioff + t + 0];
        const uint32_t i1 = geo.indices[ioff + t + 1];
        const uint32_t i2 = geo.indices[ioff + t + 2];
        seen.push_back(edge_key(i0, i1));
        seen.push_back(edge_key(i1, i2));
        seen.push_back(edge_key(i2, i0));
    }
    std::sort(seen.begin(), seen.end());
    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
    for (const uint64_t edge : seen) {
        const size_t pa = (static_cast<size_t>(voff) + static_cast<uint32_t>(edge >> 32u)) * 3u;
        const size_t pb = (static_cast<size_t>(voff) + static_cast<uint32_t>(edge)) * 3u;
        std::array<float, 3> midpoint;
        for (uint32_t axis = 0u; axis < 3u; ++axis)
            midpoint[axis] = 0.5f * (geo.vertices[pa + axis] + geo.vertices[pb + axis]);
        append(midpoint);
    }
    return static_cast<uint32_t>(out.size() / 3u) - start;
}

void BindShapeMesh(const CookedBlob& blob, const nk::ModelShape& shape,
                   nk::Model::PairDrivenShape& row, uint32_t body,
                   std::vector<MeshBinding>& mesh_bindings, nk::Model& model) {
    nk::ModelCapacities& cap = model.capacities;
    if (shape.kind == static_cast<uint8_t>(ShapeType::Box)) {
        const auto h = shape.half_extents;
        if (!(h.x > 0.0f && h.y > 0.0f && h.z > 0.0f))
            throw std::invalid_argument("box mesh requires positive half extents");
        const std::array<float, 24> vertices = {
            -h.x, -h.y, -h.z,  h.x, -h.y, -h.z,
             h.x,  h.y, -h.z, -h.x,  h.y, -h.z,
            -h.x, -h.y,  h.z,  h.x, -h.y,  h.z,
             h.x,  h.y,  h.z, -h.x,  h.y,  h.z};
        const std::array<uint32_t, 36> triangles = {
            0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
            0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5,
            2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7};
        BindPrimitiveSurface(model, vertices.data(), 8u, triangles.data(), 12u, body);
        return;
    }
    if (shape.kind == static_cast<uint8_t>(ShapeType::Cylinder)) {
        // 32-segment prism with two cap rings and two cap centers.
        constexpr uint32_t kSeg = 32u;
        const float r = shape.radius;
        const float hh = shape.half_height;
        if (!(r > 0.0f && hh > 0.0f))
            throw std::invalid_argument("cylinder mesh requires positive radius and half height");
        std::vector<float> vertices;
        vertices.reserve(3u * (2u * kSeg + 2u));
        for (const float z : {-hh, hh}) {
            for (uint32_t i = 0; i < kSeg; ++i) {
                const float t = 6.28318530718f * static_cast<float>(i) / static_cast<float>(kSeg);
                vertices.insert(vertices.end(), {r * std::cos(t), r * std::sin(t), z});
            }
        }
        vertices.insert(vertices.end(), {0.0f, 0.0f, -hh, 0.0f, 0.0f, hh});
        std::vector<uint32_t> triangles;
        triangles.reserve(3u * 4u * kSeg);
        for (uint32_t i = 0; i < kSeg; ++i) {
            const uint32_t j = (i + 1u) % kSeg;
            triangles.insert(triangles.end(), {i, j, kSeg + j, i, kSeg + j, kSeg + i});
            triangles.insert(triangles.end(), {2u * kSeg, j, i, 2u * kSeg + 1u, kSeg + i, kSeg + j});
        }
        BindPrimitiveSurface(model, vertices.data(), 2u * kSeg + 2u, triangles.data(), 4u * kSeg, body);
        return;
    }
    const uint32_t piece = shape.convex_geometry_index;
    const auto& geometry = blob.convex_geometry;
    if (piece >= geometry.Count()) return;
    if (piece >= geometry.surface_info.size())
        throw std::runtime_error("CookToModel: collision mesh has no surface topology");
    auto& binding = mesh_bindings[piece];
    if (binding.info.node_count == 0u) {
        const auto& source = geometry.surface_info[piece];
        binding.info = source;
        binding.info.vertex_offset = static_cast<uint32_t>(model.hull_verts.size() / 3u);
        binding.info.triangle_offset = static_cast<uint32_t>(model.mesh_triangles.size() / 3u);
        binding.info.node_offset = static_cast<uint32_t>(model.mesh_bvh_nodes.size());
        for (uint32_t v = 0u; v < source.vertex_count; ++v) {
            const size_t at = (static_cast<size_t>(source.vertex_offset) + v) * 3u;
            const math::Vec3 p{geometry.vertices[at], geometry.vertices[at + 1u],
                                geometry.vertices[at + 2u]};
            binding.radius = std::max(binding.radius, std::sqrt(p.LengthSq()));
            binding.extents.x = std::max(binding.extents.x, std::fabs(p.x));
            binding.extents.y = std::max(binding.extents.y, std::fabs(p.y));
            binding.extents.z = std::max(binding.extents.z, std::fabs(p.z));
            model.hull_verts.insert(model.hull_verts.end(), {p.x, p.y, p.z});
        }
        const size_t triangle_begin = static_cast<size_t>(source.triangle_offset) * 3u;
        model.mesh_triangles.insert(model.mesh_triangles.end(),
            geometry.indices.begin() + triangle_begin,
            geometry.indices.begin() + triangle_begin + static_cast<size_t>(source.triangle_count) * 3u);
        model.mesh_bvh_nodes.insert(model.mesh_bvh_nodes.end(),
            geometry.surface_nodes.begin() + source.node_offset,
            geometry.surface_nodes.begin() + source.node_offset + source.node_count);
        if (piece >= geometry.edge_info.size())
            throw std::runtime_error("CookToModel: collision mesh has no edge topology");
        const auto& source_edges = geometry.edge_info[piece];
        collision::MeshEdgeInfo edge_binding = source_edges;
        edge_binding.vertex_offset = binding.info.vertex_offset;
        edge_binding.edge_offset = static_cast<uint32_t>(model.mesh_edges.size());
        edge_binding.node_offset = static_cast<uint32_t>(model.mesh_edge_nodes.size());
        model.mesh_edges.insert(model.mesh_edges.end(),
            geometry.edges.begin() + source_edges.edge_offset,
            geometry.edges.begin() + source_edges.edge_offset + source_edges.edge_count);
        model.mesh_edge_nodes.insert(model.mesh_edge_nodes.end(),
            geometry.edge_nodes.begin() + source_edges.node_offset,
            geometry.edge_nodes.begin() + source_edges.node_offset + source_edges.node_count);
        const size_t first_edge_ref = static_cast<size_t>(source.triangle_offset) * 3u;
        model.mesh_triangle_edges.insert(model.mesh_triangle_edges.end(),
            geometry.triangle_edges.begin() + first_edge_ref,
            geometry.triangle_edges.begin() + first_edge_ref + static_cast<size_t>(source.triangle_count) * 3u);
        model.mesh_triangle_vertex_owner.insert(model.mesh_triangle_vertex_owner.end(),
            geometry.triangle_vertex_owner.begin() + first_edge_ref,
            geometry.triangle_vertex_owner.begin() + first_edge_ref +
                static_cast<size_t>(source.triangle_count) * 3u);
        binding.edge_info = edge_binding;
        binding.sample_offset = static_cast<uint32_t>(model.samp_points.size() / 3u);
        binding.sample_count = CookHullSamples(geometry, piece, model.samp_points);
        cap.max_mesh_triangles = static_cast<uint32_t>(model.mesh_triangles.size() / 3u);
        cap.max_mesh_bvh_nodes = static_cast<uint32_t>(model.mesh_bvh_nodes.size());
        cap.max_mesh_edges = static_cast<uint32_t>(model.mesh_edges.size());
        cap.max_mesh_edge_nodes = static_cast<uint32_t>(model.mesh_edge_nodes.size());
    }
    if (model.mesh_surface_info.size() <= body) model.mesh_surface_info.resize(body + 1u);
    model.mesh_surface_info[body] = binding.info;
    if (model.mesh_edge_info.size() <= body) model.mesh_edge_info.resize(body + 1u);
    model.mesh_edge_info[body] = binding.edge_info;
    if (model.samp_ranges.size() < static_cast<size_t>(body + 1u) * 2u)
        model.samp_ranges.resize(static_cast<size_t>(body + 1u) * 2u, 0u);
    model.samp_ranges[body * 2u] = binding.sample_offset;
    model.samp_ranges[body * 2u + 1u] = binding.sample_count;
    row.hull_vert_offset = binding.info.vertex_offset;
    row.hull_vert_count = binding.info.vertex_count;
    row.params[0] = binding.radius;
    row.params[1] = binding.extents.x;
    row.params[2] = binding.extents.y;
    row.params[3] = binding.extents.z;
    if (piece < blob.fine_sdfs.piece_fine_sdf_indices.size() &&
        blob.fine_sdfs.piece_fine_sdf_indices[piece] != kNoSdf) {
        row.sdf_grid = collision::sdf::FineSdfPackHandle(
            blob.fine_sdfs.piece_fine_sdf_indices[piece]);
    } else if (piece < blob.sdfs.piece_sdf_indices.size()) {
        row.sdf_grid = blob.sdfs.piece_sdf_indices[piece];
    }
}

void StageCookedSdfs(const CookedBlob& blob, nk::Model& model) {
    nk::ModelCapacities& cap = model.capacities;
    const CookedSdfTable& sdf = blob.sdfs;
    if (sdf.Count() > 0) {
        model.sdf_grids.reserve(sdf.Count());
        uint32_t cell_cursor = 0;
        for (uint32_t g = 0; g < sdf.Count(); ++g) {
            nk::Model::SdfGrid grid;
            grid.origin = sdf.origins[g];
            grid.voxel_size = sdf.voxel_sizes[g];
            grid.dims[0] = sdf.dims_x[g];
            grid.dims[1] = sdf.dims_y[g];
            grid.dims[2] = sdf.dims_z[g];
            grid.cell_offset = cell_cursor;
            grid.cell_count = sdf.key_counts[g];
            model.sdf_grids.push_back(grid);
            const uint32_t off = sdf.key_offsets[g];
            for (uint32_t c = 0; c < grid.cell_count; ++c) {
                model.sdf_cell_keys.push_back(sdf.cell_keys[off + c]);
                model.sdf_cell_values.push_back(sdf.cell_values[off + c]);
                model.sdf_cell_gradients.push_back(sdf.cell_gradients[off + c]);
            }
            cell_cursor += grid.cell_count;
        }
    }
    cap.max_samp_points = static_cast<uint32_t>(model.samp_points.size() / 3u);
    cap.max_sdf_grids = static_cast<uint32_t>(model.sdf_grids.size());
    cap.max_sdf_cells = static_cast<uint32_t>(model.sdf_cell_keys.size());

    // Bind visual-link SDFs onto bodies without a piece-level SDF handle.
    for (uint32_t b = 0u; b < model.shape_table_rows.size(); ++b) {
        if (model.shape_table_rows[b].sdf_grid != ~0u) continue;
        if (b < blob.fine_sdfs.body_fine_sdf_indices.size() &&
            blob.fine_sdfs.body_fine_sdf_indices[b] != kNoSdf) {
            model.shape_table_rows[b].sdf_grid = collision::sdf::FineSdfPackHandle(
                blob.fine_sdfs.body_fine_sdf_indices[b]);
        } else if (b < blob.sdfs.body_sdf_indices.size() &&
                   blob.sdfs.body_sdf_indices[b] != kNoSdf) {
            model.shape_table_rows[b].sdf_grid = blob.sdfs.body_sdf_indices[b];
        }
    }

    const CookedFineSdfTable& fsdf = blob.fine_sdfs;
    if (fsdf.Count() > 0u) {
        model.fsdf_headers = fsdf.headers;
        model.fsdf_aux_headers = fsdf.aux_headers;
        model.fsdf_coarse_cells = fsdf.coarse_cells;
        model.fsdf_coarse_phi = fsdf.coarse_phi;
        model.fsdf_brick_bounds = fsdf.brick_bounds;
        model.fsdf_occupancy_l1 = fsdf.occupancy_l1;
        model.fsdf_occupancy_l0 = fsdf.occupancy_l0;
        model.fsdf_bricks = fsdf.bricks;
    }
    cap.max_fsdf_grids = static_cast<uint32_t>(model.fsdf_headers.size());
    cap.max_fsdf_coarse_cells = static_cast<uint32_t>(model.fsdf_coarse_cells.size());
    cap.max_fsdf_coarse_phi = static_cast<uint32_t>(model.fsdf_coarse_phi.size());
    cap.max_fsdf_bricks = static_cast<uint32_t>(model.fsdf_brick_bounds.size());
    cap.max_fsdf_occ_l1_words = static_cast<uint32_t>(model.fsdf_occupancy_l1.size());
    cap.max_fsdf_occ_l0_words = static_cast<uint32_t>(model.fsdf_occupancy_l0.size());
}

void PopulateMeshSourcesAndOgc(nk::Model& model, bool enable_contacts) {
    nk::ModelCapacities& cap = model.capacities;
    const auto paired = [&](uint32_t row) {
        return std::any_of(model.contact_pair_keys.begin(), model.contact_pair_keys.end(),
            [&](uint64_t key) {
                return (key >> 32u) == row || (key & 0xFFFFFFFFu) == row;
            });
    };
    cap.analytic_collidable_bodies = 0u;
    for (uint32_t body = 0u; body < cap.bodies_per_env && body < model.shape_table_rows.size(); ++body)
        if (((model.shape_table_rows[body].contype | model.shape_table_rows[body].conaffinity) != 0u ||
             paired(body)) &&
            (body >= model.mesh_surface_info.size() || model.mesh_surface_info[body].vertex_count == 0u))
            ++cap.analytic_collidable_bodies;
    for (uint32_t body = 0u; body < cap.bodies_per_env; ++body) {
        if (body >= model.shape_table_rows.size() ||
            ((model.shape_table_rows[body].contype == 0u ||
              model.shape_table_rows[body].conaffinity == 0u) && !paired(body))) continue;
        if (body < model.mesh_surface_info.size()) {
            const auto& surface = model.mesh_surface_info[body];
            for (uint32_t vertex = 0u; vertex < surface.vertex_count; ++vertex)
                model.mesh_vertex_sources.push_back((uint64_t{body} << 32u) | vertex);
        }
        if (body < model.mesh_edge_info.size()) {
            const auto& edges = model.mesh_edge_info[body];
            for (uint32_t edge = 0u; edge < edges.edge_count; ++edge)
                model.mesh_edge_sources.push_back((uint64_t{body} << 32u) | edge);
        }
    }
    if (model.mesh_vertex_sources.size() > std::numeric_limits<uint32_t>::max() ||
        model.mesh_edge_sources.size() > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("mesh source table exceeds device indexing");
    cap.mesh_vertex_source_count = static_cast<uint32_t>(model.mesh_vertex_sources.size());
    cap.mesh_edge_source_count = static_cast<uint32_t>(model.mesh_edge_sources.size());

    const uint64_t paired_features = enable_contacts ? nk::PairedMeshFeatureCount(model) : 0u;
    if (paired_features > 0u) {
        if (paired_features > std::numeric_limits<uint32_t>::max())
            throw std::invalid_argument("mesh contact capacity exceeds device indexing");
        SetOgcContactCapacity(model, static_cast<uint32_t>(paired_features));
    }
}

}  // namespace detail

uint32_t CookHeightfieldGrid(nk::Model& model, const ::nuka::terrain::HeightField& hf) {
    if (!::nuka::terrain::IsValid(hf)) return ~0u;
    if (hf.cell_x != hf.cell_y) return ~0u;

    const uint32_t nrow = hf.nrow, ncol = hf.ncol;
    const float cell = hf.cell_x;
    const float half_x = 0.5f * static_cast<float>(ncol - 1u) * cell;
    const float half_y = 0.5f * static_cast<float>(nrow - 1u) * cell;
    const math::Vec3 center{hf.origin.x + half_x, hf.origin.y + half_y, hf.base_z};

    const uint32_t cells = nrow * ncol;
    const uint32_t base = static_cast<uint32_t>(model.heightfield_heights.size());
    model.heightfield_heights.reserve(base + cells);
    for (uint32_t i = 0; i < cells; ++i) {
        model.heightfield_heights.push_back(hf.values[i]);
    }

    nk::HeightfieldData hfd;
    hfd.origin = math::Vec3{-half_x, -half_y, 0.0f};
    hfd.cell_size = cell;
    hfd.nrow = nrow;
    hfd.ncol = ncol;
    hfd.min_z = 0.0f;
    hfd.max_z = hf.scale_z;
    hfd.data_offset = base;
    model.heightfields.push_back(hfd);
    model.capacities.max_heightfield_cells =
        static_cast<uint32_t>(model.heightfield_heights.size());

    const uint32_t body_row = static_cast<uint32_t>(model.body_init.size());
    nk::Model::BodyInit bi;
    bi.pose = math::Transform::Identity();
    bi.pose.position = center;
    bi.inv_mass = 0.0f;
    bi.inv_inertia = math::Vec3{0, 0, 0};
    model.body_init.push_back(bi);

    nk::Model::PairDrivenShape sh;
    sh.kind = ::nuka::collision::kShapeHeightfield;
    sh.params[0] = half_x;
    sh.params[1] = half_y;
    sh.params[2] = 0.0f;
    sh.params[3] = hf.scale_z;
    sh.contype = 1u;
    sh.conaffinity = 1u;
    sh.sdf_grid = ~0u;
    sh.body_id = -1;
    sh.group = 0u;
    if (model.shape_table_rows.size() <= body_row) {
        model.shape_table_rows.resize(body_row + 1u);
    }
    model.shape_table_rows[body_row] = sh;
    return body_row;
}

uint32_t CookTerrainIntoModel(nk::Model& model,
                              const ::nuka::terrain::HeightField& hf,
                              uint32_t orig_bodies) {
    model.body_init.resize(orig_bodies);
    const uint32_t body_row = CookHeightfieldGrid(model, hf);

    nk::ModelCapacities& cap = model.capacities;
    cap.bodies_per_env = static_cast<uint32_t>(model.body_init.size());
    cap.max_bodies_total = static_cast<uint32_t>(model.shape_table_rows.size());
    if (body_row != ~0u) ExcludeStaticRowsFromField(model, body_row);
    const auto rigid_capacity = nk::ComputeRigidContactCapacity(model);
    const uint64_t rigid_pairs = rigid_capacity.CandidateCount();
    const uint64_t rigid_rows = rigid_capacity.RowsForSlots(rigid_pairs);
    detail::SetRowCapacity(cap, rigid_rows);
    cap.rigid_contact_rows_per_env = static_cast<uint32_t>(rigid_rows);
    const uint32_t rigid_base = static_cast<uint32_t>(rigid_pairs);
    cap.max_contacts_per_env = rigid_base;
    GrowContactBudgetForParticles(cap, rigid_base, model.MpmParticlesPerEnv());
    return body_row;
}

}  // namespace nuka::scene::cook
