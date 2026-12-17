#pragma once
// Shared MLS-MPM transfer records, stencil constants, and stress-row launcher.

#include <cfloat>
#include <cstdint>
#include <cuda_runtime.h>

#include "math/vec3.hpp"
#include "nk/material/mpm_constitutive.hpp"
#include "nk/material/mpm_transfer.hpp"
#include "nk/model/generated/views.hpp"
#include "nk/solve/nk_row.hpp"
#include "nk/solve/point_endpoint.hpp"
#include "phi/backend_cuda/common/device_math.cuh"
#include "phi/backend_cuda/common/launch_grid.cuh"
#include "phi/backend_cuda/common/scratch_layout.cuh"
#include "phi/op_schema.hpp"

namespace nuka::phi::mpm_detail {

namespace m = ::nuka::math;
constexpr uint32_t kMpmBlockSize = kBlockSize;
constexpr uint32_t kSpatialComponents = 3u;
constexpr uint32_t kStencilWidth = nk::kMpmStencilWidth;
constexpr uint32_t kLatticeNodes = nk::kMpmLatticeStencilNodes;
constexpr uint32_t kStencilNodes = nk::kMpmStencilNodes;
constexpr uint32_t kAxisWeights = nk::kMpmLattices * kStencilWidth;
constexpr uint32_t kCellLatticeWidth = kStencilWidth + 1u;
constexpr uint32_t kCudaWarpThreads = 32u;
constexpr uint32_t kCellGroups = kMpmBlockSize / kCudaWarpThreads;
constexpr uint32_t kFullWarpMask = ~uint32_t{0};
static_assert(kMpmBlockSize % kCudaWarpThreads == 0u);
static_assert(kStencilNodes <= kCudaWarpThreads);
constexpr float kMinNodeMass = 1.0e-30f;

inline __host__ uint64_t AlignScratch(uint64_t v) {
    return nkops::AlignScratchBytes(v);
}

// Each material point owns its linearized stress and yield bounds.
// Pressure, bulk, shear, viscosity and deviator are integrated over its reference volume.
struct MpmPointStress {
    float volume;
    float pressure;
    float bulk;
    float shear;
    float viscosity;
    float deviator[nk::kMpmDeviatorComponents];
    float tension;
    float cone_slope;
    float cone_offset;
};

__device__ __forceinline__ MpmPointStress EmptyPointStress() {
    MpmPointStress volume{};
    volume.tension = volume.cone_slope = volume.cone_offset = FLT_MAX;
    return volume;
}

// The half-cell fixes the particle's cell on both lattices; each axis keeps its kernel weights
// per lattice node, and D^-1 is the inverse APIC inertia as xx, yy, zz, xy, xz, yz.
struct MpmTransferInput {
    m::Vec3 position;
    float mass;
    m::Vec3 velocity;
    float volume;
    int32_t half_cell[3];
    float weight[3][kAxisWeights];
    float inverse_moment[6];
    float affine[9];
    float stress[9];
    MpmPointStress rows;
};

struct alignas(float4) MpmCellTransfer {
    float mass;
    m::Vec3 momentum;
    float boundary_weight;
    m::Vec3 boundary_velocity;
};
static_assert(sizeof(MpmCellTransfer) == 2u * (1u + kSpatialComponents) * sizeof(float));


struct CudaMpmArithmetic {
    __device__ __forceinline__ static float Sum3(float a, float b, float c) {
        return nkops::Sum3Rn(a, b, c);
    }
};

// A half-cell's node on one lattice: the lattice's cell base plus the lane's corner offset.
__device__ __forceinline__ int64_t HalfCellNode(int64_t half_cell, uint32_t lattice, uint32_t corner) {
    return nk::MpmLatticeBase(half_cell, lattice) + static_cast<int64_t>(corner);
}

cudaError_t LaunchMpmStressRows(const MpmParams& p, const DataView& data,
                                uint32_t mpm_count, uint32_t particles_per_env,
                                const uint32_t* sorted_idx,
                                const MpmTransferInput* transfer_input,
                                cudaStream_t stream);

}  // namespace nuka::phi::mpm_detail
