#pragma once
// Shared row-assembly helpers and cross-TU launchers for contacts, joints, and warm-start.

#include <cuda_runtime.h>

#include "phi/backend.hpp"
#include "phi/backend_cuda/assembly/contact_row_layout.cuh"
#include "phi/backend_cuda/common/launch_grid.cuh"
#include "phi/op_schema.hpp"

namespace nuka::phi::assembly_detail {

constexpr uint32_t kInvalidLink = ~0u;
constexpr float kFltMax = 3.402823466e+38f;
constexpr uint32_t kContactRowsBlock = kBlockSize;

// Compliant rows record their reference stiffness and deflection for the energy ledger.
__device__ inline void StoreCompliantSpring(float* storage, uint32_t rs, float spring, float pos, float damping) {
    if (storage == nullptr) return;
    storage[size_t{rs} * 4u] = spring;
    storage[size_t{rs} * 4u + 1u] = pos;
    storage[size_t{rs} * 4u + 2u] = damping;
}

__device__ inline bool ContactRowOffsets(uint32_t env, uint32_t slot, uint32_t point,
    uint32_t slots_per_env, const uint32_t* ranges, uint32_t* normal_row,
    uint32_t* tangent1_row, uint32_t* tangent2_row) {
    const auto range = nkops::ContactRowRangeFor(ranges, env * slots_per_env + slot);
    if (point >= range.points) return false;
    *normal_row = range.first + point;
    *tangent1_row = range.first + range.points + point;
    *tangent2_row = range.first + 2u * range.points + point;
    return true;
}

Status LaunchPackQdotFlat(const ModelView& model, const DataView& data,
                          uint32_t total_link_count, uint32_t articulation_count,
                          uint32_t max_dof, float* out_qdot_flat, cudaStream_t stream);
Status LaunchEmitJointRows(const ModelView& model, const DataView& data,
                           const AssembleRowsParams& p, cudaStream_t stream);
Status LaunchEmitLoopRows(const ModelView& model, const DataView& data,
                          const AssembleRowsParams& p, cudaStream_t stream);
Status LaunchEmitSpatialTendonRows(const ModelView& model, const DataView& data,
                                   const AssembleRowsParams& p, cudaStream_t stream);
Status LaunchFoldMimicJacobians(const DataView& data, uint32_t total_rows,
                                uint32_t max_dof, cudaStream_t stream);

}  // namespace nuka::phi::assembly_detail
