#pragma once
// Device-side Fine-SDF table view, __ldg grid loader, and narrowphase dispatcher.

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

#include "collision/mesh_surface_types.hpp"
#include "collision/sdf/fine_sdf_eval.hpp"
#include "collision/sdf/fine_sdf_types.hpp"
#include "math/vec3.hpp"
#include "nk/model/generated/views.hpp"
#include "phi/backend.hpp"
#include "phi/op_schema.hpp"

namespace nuka::phi::nkops {

struct FineSdfTableView {
    const uint32_t* headers = nullptr;
    const uint32_t* aux_headers = nullptr;
    const uint32_t* coarse_cells = nullptr;
    const int16_t* coarse_phi = nullptr;
    const uint32_t* brick_bounds = nullptr;
    const uint64_t* occupancy_l1 = nullptr;
    const uint64_t* occupancy_l0 = nullptr;
    const int16_t* bricks = nullptr;
    uint32_t grid_count = 0u;
    uint32_t coarse_cell_total = 0u;
    uint32_t coarse_phi_total = 0u;
    uint32_t brick_total = 0u;
    uint32_t occ_l1_total = 0u;
    uint32_t occ_l0_total = 0u;
};

inline FineSdfTableView MakeFineSdfTableView(const ModelView& model,
                                             uint32_t grid_count,
                                             uint32_t coarse_cell_total,
                                             uint32_t coarse_phi_total,
                                             uint32_t brick_total,
                                             uint32_t occ_l1_total,
                                             uint32_t occ_l0_total) {
    return {model.fsdf_headers, model.fsdf_aux_headers, model.fsdf_coarse_cells,
            model.fsdf_coarse_phi, model.fsdf_brick_bounds, model.fsdf_occupancy_l1,
            model.fsdf_occupancy_l0, model.fsdf_bricks,
            grid_count, coarse_cell_total, coarse_phi_total, brick_total,
            occ_l1_total, occ_l0_total};
}

inline bool FineSdfTableStorageValid(const FineSdfTableView& t) {
    if (t.grid_count == 0u) return true;
    return t.headers && t.aux_headers && t.coarse_cells && t.coarse_phi &&
           (t.brick_total == 0u || (t.brick_bounds && t.bricks)) &&
           (t.occ_l1_total == 0u || t.occupancy_l1) &&
           (t.occ_l0_total == 0u || t.occupancy_l0);
}

__device__ inline bool LoadFineSdfGrid(const FineSdfTableView& table,
                                       uint32_t grid_handle,
                                       collision::sdf::FineSdfGridView& out) {
    namespace fsdf = ::nuka::collision::sdf;
    if (!fsdf::FineSdfIsHandle(grid_handle)) return false;
    const uint32_t idx = fsdf::FineSdfUnpackHandle(grid_handle);
    if (idx >= table.grid_count || !table.headers || !table.aux_headers) return false;

    const auto* hdr_ptr = reinterpret_cast<const fsdf::FineSdfHeader*>(
        table.headers + static_cast<size_t>(idx) * fsdf::kFineSdfHeaderWords);
    const auto* aux_ptr = reinterpret_cast<const fsdf::FineSdfAuxHeader*>(
        table.aux_headers + static_cast<size_t>(idx) * fsdf::kFineSdfAuxHeaderWords);
    out.header = *hdr_ptr;
    out.aux = *aux_ptr;

    const uint64_t n_cells = fsdf::FineSdfCoarseCellCount(out.header);
    const uint64_t n_corners = fsdf::FineSdfCoarseCornerCount(out.header);
    const uint64_t n_l1_bits = uint64_t{out.aux.occ_l1_dims[0]} *
                               out.aux.occ_l1_dims[1] * out.aux.occ_l1_dims[2];
    const uint64_t n_l1_words = fsdf::FineSdfBitWords(n_l1_bits);
    const uint64_t n_l0_words = fsdf::FineSdfBitWords(n_cells);
    if (!(out.header.voxel_size > 0.0f) || !(out.header.inv_voxel_size > 0.0f) ||
        out.header.coarse_cell_offset > table.coarse_cell_total ||
        n_cells > table.coarse_cell_total - out.header.coarse_cell_offset ||
        out.header.coarse_phi_offset > table.coarse_phi_total ||
        n_corners > table.coarse_phi_total - out.header.coarse_phi_offset ||
        out.header.brick_offset > table.brick_total ||
        out.aux.brick_count > table.brick_total - out.header.brick_offset ||
        out.aux.occ_l1_offset > table.occ_l1_total ||
        n_l1_words > table.occ_l1_total - out.aux.occ_l1_offset ||
        out.header.occ_l0_offset > table.occ_l0_total ||
        n_l0_words > table.occ_l0_total - out.header.occ_l0_offset) {
        return false;
    }

    out.coarse_cells = table.coarse_cells + out.header.coarse_cell_offset;
    out.coarse_phi = table.coarse_phi + out.header.coarse_phi_offset;
    out.brick_bounds = table.brick_bounds
        ? reinterpret_cast<const fsdf::FineSdfBrickBounds*>(
              table.brick_bounds + out.header.brick_offset)
        : nullptr;
    out.occupancy_l1 = table.occupancy_l1 ? (table.occupancy_l1 + out.aux.occ_l1_offset) : nullptr;
    out.occupancy_l0 = table.occupancy_l0 ? (table.occupancy_l0 + out.header.occ_l0_offset) : nullptr;
    out.bricks = table.bricks
        ? (table.bricks + static_cast<size_t>(out.header.brick_offset) * fsdf::kFineSdfBrickVoxels)
        : nullptr;
    return true;
}

__device__ inline collision::MeshSurfacePoint QueryFineSdfSurface(
    const FineSdfTableView& table, uint32_t grid_handle, math::Vec3 position) {
    collision::sdf::FineSdfGridView grid;
    if (!LoadFineSdfGrid(table, grid_handle, grid)) return {};
    return collision::sdf::FineSdfQuerySurface(grid, position);
}

Status LaunchPairDrivenFineSdf(const ModelView& model,
                               const DataView& data,
                               const NarrowphaseSdfParams& params,
                               const FineSdfTableView& fine_sdf,
                               cudaStream_t stream);

}  // namespace nuka::phi::nkops
