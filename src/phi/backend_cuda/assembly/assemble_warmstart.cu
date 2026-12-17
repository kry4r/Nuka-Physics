// Contact warm-start matching, cache snapshotting, and cache rebuild kernels.

#include <cuda_runtime.h>

#include <limits>

#include "math/cuda_vec_ops.cuh"
#include "phi/backend_cuda/assembly/assemble_internal.cuh"
#include "phi/backend_cuda/assembly/contact_cache.cuh"
#include "phi/backend_cuda/assembly/union_types.cuh"
#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/launch.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::nkops;
using namespace ::nuka::phi::assembly_detail;
namespace mg = ::nuka::math::gpu;

// Only compacted current entries can hold a match; rows of other points keep their lambda.
__device__ inline void WarmContactPoint(
    const math::Vec3* current_normal, const float* cache_lambda, const math::Vec3* cache_normal,
    const NkRow* rows, uint32_t env, uint32_t slot_count, const uint32_t* row_ranges,
    float* lambda, uint32_t point_index, uint32_t match) {
    const uint32_t points_per_env = slot_count * nk::kPairDrivenPtsPerSlot;
    const uint32_t local_point = point_index - env * points_per_env;
    const uint32_t slot = local_point / 4u;
    const uint32_t point = local_point & 3u;
    const math::Vec3 n = current_normal[point_index];
    if (n.Dot(cache_normal[match]) <= 0.25f) return;
    uint32_t normal_row = 0u, tangent1_row = 0u, tangent2_row = 0u;
    if (!ContactRowOffsets(env, slot, point, slot_count, row_ranges, &normal_row, &tangent1_row,
                           &tangent2_row)) return;
    if (rows[normal_row].flags & nk::nk_row_flags::kPyramidal) {
        const uint32_t stride = tangent1_row - normal_row;
        for (uint32_t edge = 0u; edge < 4u; ++edge)
            lambda[normal_row + edge * stride] = cache_lambda[match * 4u + edge];
        return;
    }
    const float normal_impulse = fmaxf(cache_lambda[match * 4u], 0.0f);
    math::Vec3 old_t1, old_t2, t1, t2;
    mg::ContactTangentBasis(cache_normal[match], &old_t1, &old_t2);
    mg::ContactTangentBasis(n, &t1, &t2);
    const math::Vec3 old_tangent_impulse =
        old_t1 * cache_lambda[match * 4u + 1u] + old_t2 * cache_lambda[match * 4u + 2u];
    const float tangent1 = old_tangent_impulse.Dot(t1);
    const float tangent2 = old_tangent_impulse.Dot(t2);
    lambda[normal_row] = normal_impulse;
    lambda[tangent1_row] = tangent1;
    lambda[tangent2_row] = tangent2;
}

__global__ void LocalContactWarmStartKernel(DataView data, contact_cache::KeySource keys,
                                            uint32_t slots, uint32_t decay_steps) {
    extern __shared__ uint32_t first[];
    const uint32_t env = blockIdx.x;
    const uint32_t match = contact_cache::MatchLocalPoint(keys, data, decay_steps, env, first);
    if (match != ~0u)
        WarmContactPoint(data.ucontact_normal, data.contact_cache_lambda, data.contact_cache_normal,
            reinterpret_cast<const NkRow*>(data.urows), env, slots, data.ucontact_row_range,
            data.lambda, env * keys.points_per_env + threadIdx.x, match);
}

__global__ void PrepareContactWarmStartKernel(
    const math::Vec3* __restrict__ current_normal,
    const float* __restrict__ cache_lambda,
    const math::Vec3* __restrict__ cache_normal,
    const uint32_t* __restrict__ matches,
    const uint32_t* __restrict__ order,
    const uint32_t* __restrict__ begins,
    const uint32_t* __restrict__ ends, const NkRow* rows,
    uint32_t env_count, uint32_t slot_count, const uint32_t* row_ranges, uint32_t blocks_per_env, float* __restrict__ lambda) {
    BeginProgrammaticKernel();
    const uint32_t points_per_env = slot_count * 4u;
    const uint32_t env = blockIdx.x / blocks_per_env;
    const uint32_t part = blockIdx.x % blocks_per_env;
    for (uint32_t entry = begins[env] + part * blockDim.x + threadIdx.x; entry < ends[env];
         entry += blocks_per_env * blockDim.x) {
        const uint32_t point_index = order[entry];
        if (point_index >= env_count * points_per_env) continue;
        const uint32_t match = matches[point_index];
        if (match == ~0u) continue;
        WarmContactPoint(current_normal, cache_lambda, cache_normal, rows, env, slot_count,
                         row_ranges, lambda, point_index, match);
    }
}

// The rebuild reads the snapshot only at retained points, so only those are copied; they all lie
// below the env's previous cache bound.
__global__ void SnapshotContactCacheKernel(
    uint32_t points_per_env, uint32_t env_blocks,
    const uint32_t* __restrict__ extent,
    const uint32_t* __restrict__ old_keep,
    const uint64_t* __restrict__ cache_pair,
    const uint64_t* __restrict__ cache_feature,
    const float* __restrict__ cache_lambda,
    const math::Vec3* __restrict__ cache_normal,
    const uint64_t* __restrict__ cache_material,
    const uint32_t* __restrict__ cache_age,
    uint64_t* __restrict__ snapshot_pair,
    uint64_t* __restrict__ snapshot_feature,
    float* __restrict__ snapshot_lambda,
    math::Vec3* __restrict__ snapshot_normal,
    uint64_t* __restrict__ snapshot_material,
    uint32_t* __restrict__ snapshot_age) {
    const uint32_t env = blockIdx.x / env_blocks;
    const uint32_t part = blockIdx.x - env * env_blocks;
    const uint32_t bound = contact_cache::PreviousBound(extent, env, points_per_env);
    for (uint32_t local = part * blockDim.x + threadIdx.x; local < bound;
         local += env_blocks * blockDim.x) {
        const uint32_t point_index = env * points_per_env + local;
        if (old_keep[point_index] == 0u) continue;
        snapshot_pair[point_index] = cache_pair[point_index];
        snapshot_feature[point_index] = cache_feature[point_index];
        for (uint32_t k = 0u; k < 4u; ++k)
            snapshot_lambda[point_index * 4u + k] = cache_lambda[point_index * 4u + k];
        snapshot_normal[point_index] = cache_normal[point_index];
        snapshot_material[point_index] = cache_material[point_index];
        snapshot_age[point_index] = cache_age[point_index];
    }
}

// Small caches stage retained values in registers before any lane overwrites the preceding cache.
template <bool Local>
__global__ void RebuildContactCacheKernel(DataView data, uint32_t slots, uint32_t env_blocks,
    const contact_cache::Ranks* ranks, const uint32_t* retained_sources) {
    const uint32_t n = slots * nk::kPairDrivenPtsPerSlot;
    const uint32_t env = blockIdx.x / env_blocks;
    const uint32_t part = blockIdx.x - env * env_blocks;
    const uint32_t begin = env * n, last = begin + n - 1u;
    const auto* rows = reinterpret_cast<const NkRow*>(data.urows);
    uint32_t bound = n, retained = ~0u;
    if constexpr (Local) {
        retained = contact_cache::LocalSource(data, n, env, bound);
    } else if (data.contact_cache_extent) {
        bound = min(data.contact_cache_extent[2u * env + 1u], n);
    }
    for (uint32_t local = part * blockDim.x + threadIdx.x; local < (Local ? blockDim.x : bound);
         local += env_blocks * blockDim.x) {
        const uint32_t index = begin + local;
        uint32_t normal = 0u, tangent1 = 0u, tangent2 = 0u;
        const bool owner = local < bound && data.contact_cache_current_owner[index] &&
            ContactRowOffsets(env, local / 4u, local % 4u, slots, data.ucontact_row_range,
                              &normal, &tangent1, &tangent2);
        if constexpr (!Local) {
            const uint32_t rank = ranks[index].free - ranks[begin].free;
            const uint32_t count = ranks[last].old + data.contact_cache_old_keep[last] - ranks[begin].old;
            retained = rank < count ? retained_sources[begin + rank] : ~0u;
        }
        uint64_t pair = 0u, feature = 0u, material = 0u;
        uint32_t age = 0u;
        float impulse[4] = {};
        math::Vec3 direction{};
        if (owner) {
            pair = data.ucontact_id_pair[index];
            feature = data.ucontact_id_feature[index];
            material = data.contact_material[index / 4u];
            direction = data.ucontact_normal[index];
            const uint32_t axes = nk::ContactPointAxes(rows[normal]);
            for (uint32_t k = 0u; k < 4u; ++k)
                if (k < axes) impulse[k] = data.lambda[normal + k * (tangent1 - normal)];
        } else if (local < bound && retained != ~0u) {
            pair = (Local ? data.contact_cache_pair : data.contact_cache_snapshot_pair)[retained];
            feature = (Local ? data.contact_cache_feature : data.contact_cache_snapshot_feature)[retained];
            material = (Local ? data.contact_cache_material : data.contact_cache_snapshot_material)[retained];
            direction = (Local ? data.contact_cache_normal : data.contact_cache_snapshot_normal)[retained];
            age = (Local ? data.contact_cache_age : data.contact_cache_snapshot_age)[retained] + 1u;
            for (uint32_t k = 0u; k < 4u; ++k)
                impulse[k] = (Local ? data.contact_cache_lambda : data.contact_cache_snapshot_lambda)[retained * 4u + k];
        }
        if constexpr (Local) __syncthreads();
        if (local >= bound) break;
        data.contact_cache_pair[index] = pair;
        data.contact_cache_feature[index] = feature;
        data.contact_cache_material[index] = material;
        data.contact_cache_normal[index] = direction;
        data.contact_cache_age[index] = age;
        for (uint32_t k = 0u; k < 4u; ++k) data.contact_cache_lambda[index * 4u + k] = impulse[k];
    }
}

Status OpContactWarmStart(const ModelView& /*model*/, const DataView& data,
                          const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const ContactWarmStartParams*>(params);
    if (p == nullptr || p->phase > 1u) return Status::InvalidArgument;
    if (p->slot_count == 0u || p->env_count == 0u) return Status::Ok;
    const uint64_t records_per_env = uint64_t{p->slot_count} * nk::kPairDrivenPtsPerSlot * 2u;
    if (p->env_count > static_cast<uint64_t>(std::numeric_limits<int>::max()) / records_per_env)
        return Status::InvalidArgument;
    const uint64_t count = uint64_t{p->env_count} * p->slot_count * nk::kPairDrivenPtsPerSlot;
    const uint32_t point_count = static_cast<uint32_t>(count);
    const uint32_t n = p->slot_count * nk::kPairDrivenPtsPerSlot;
    if (!data.contact_warm_start_counts) return Status::InvalidArgument;
    if (n <= contact_cache::kLocalPoints) {
        const dim3 threads((n + 31u) & ~31u);
        if (p->phase == 0u) {
            const size_t bytes = 2u * contact_cache::TableStride(2u * n) * sizeof(uint32_t);
            LaunchCuda(LocalContactWarmStartKernel, dim3(p->env_count), threads,
                       bytes, stream, data, contact_cache::Keys(data, point_count, n),
                       p->slot_count, p->decay_steps);
        } else {
            LaunchCuda(RebuildContactCacheKernel<true>, dim3(p->env_count), threads, 0u, stream,
                       data, p->slot_count, 1u, nullptr, nullptr);
        }
        return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
    }
    if (!data.contact_cache_scratch ||
        p->workspace_bytes <= contact_cache::Layout(point_count, p->env_count).temp_offset)
        return Status::InvalidArgument;
    contact_cache::Workspace workspace(data.contact_cache_scratch, p->workspace_bytes, point_count, p->env_count);
    constexpr uint32_t kBlock = 128u;
    if (p->phase == 0u) {
        const auto status = contact_cache::BuildIndex(data, point_count, p->slot_count * nk::kPairDrivenPtsPerSlot,
                                                     p->decay_steps, workspace, stream);
        if (status != cudaSuccess) return Status::Failed;
        const uint32_t env_blocks = contact_cache::EnvBlocks(
            p->slot_count * nk::kPairDrivenPtsPerSlot * 2u, p->env_count);
        LaunchCuda<true>(PrepareContactWarmStartKernel, dim3(p->env_count * env_blocks), dim3(kBlock), 0u,
                   stream, data.ucontact_normal, data.contact_cache_lambda,
                   data.contact_cache_normal, workspace.matches, workspace.order,
                   workspace.begins, workspace.ends, reinterpret_cast<const NkRow*>(data.urows),
                   p->env_count, p->slot_count,
                   data.ucontact_row_range, env_blocks, data.lambda);
    } else {
        const uint32_t points_per_env = p->slot_count * nk::kPairDrivenPtsPerSlot;
        const uint32_t point_blocks = contact_cache::EnvBlocks(points_per_env, p->env_count);
        LaunchCuda(SnapshotContactCacheKernel, dim3(p->env_count * point_blocks), dim3(kBlock), 0u,
                   stream, points_per_env, point_blocks, data.contact_cache_extent,
                   data.contact_cache_old_keep, data.contact_cache_pair,
                   data.contact_cache_feature, data.contact_cache_lambda,
                   data.contact_cache_normal, data.contact_cache_material,
                   data.contact_cache_age, data.contact_cache_snapshot_pair,
                   data.contact_cache_snapshot_feature,
                   data.contact_cache_snapshot_lambda,
                   data.contact_cache_snapshot_normal,
                   data.contact_cache_snapshot_material,
                   data.contact_cache_snapshot_age);
        if (cudaGetLastError() != cudaSuccess) return Status::Failed;
        const auto status = contact_cache::BuildRanks(data, point_count, points_per_env, workspace, stream);
        if (status != cudaSuccess) return Status::Failed;
        LaunchCuda(RebuildContactCacheKernel<false>, dim3(p->env_count * point_blocks), dim3(kBlock), 0u,
                   stream, data, p->slot_count, point_blocks, workspace.ranks, workspace.matches);
    }
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::Failed;
}

}  // namespace

uint64_t ContactCacheScratchBytes(uint32_t point_count, uint32_t env_count) {
    return contact_cache::ScratchBytes(point_count, env_count);
}

void RegisterNkAssembleWarmstartOps() {
    SetCudaOp(NkOp::ContactWarmStart, &OpContactWarmStart);
}

}  // namespace nuka::phi
