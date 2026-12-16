#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/launch_grid.cuh"
#include "phi/backend_cuda/ops/pal_ssn_owners.cuh"
#include "phi/backend_cuda/ops/word_spans.cuh"

namespace nuka::phi::pal {
namespace {

// Disjoint contact ranges map each normal row to its contact slot.
__global__ void MapRowContactsKernel(DataView data, BlockDescentSolveParams p, BlockScratch s) {
    const uint32_t contacts = p.env_count * p.contact_slots_per_env;
    for (uint32_t contact = blockIdx.x * blockDim.x + threadIdx.x; contact < contacts;
         contact += gridDim.x * blockDim.x) {
        const auto range = ContactRowRangeFor(data.ucontact_row_range, contact);
        const uint32_t env_first = contact / p.contact_slots_per_env * p.rows_per_env;
        for (uint32_t point = 0u; point < range.points; ++point) {
            const uint32_t row = range.first + point;
            if (row - env_first < p.contact_rows_per_env) s.row_contact[row] = contact;
        }
    }
}
template <typename Kernel, typename... Args>
cudaError_t LaunchWork(Kernel kernel, uint32_t work, uint32_t items_per_block,
                       cudaStream_t stream, Args... args) {
    if (work == 0u) return cudaSuccess;
    uint32_t grid = 0u;
    auto status = ResidentGridSize(kernel, kThreads, 0u,
                                   (work + items_per_block - 1u) / items_per_block, &grid);
    if (status != cudaSuccess) return status;
    LaunchCuda(kernel, dim3(grid), dim3(kThreads), 0u, stream, args...);
    return cudaGetLastError();
}

__global__ void WriteBlockJointLimitImpulsesKernel(DataView data, BlockDescentSolveParams p) {
    const auto* rows = reinterpret_cast<const NkRow*>(data.urows);
    const uint64_t total_links = uint64_t{p.base_link_count} * p.env_count;
    for (uint64_t link = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; link < total_links;
         link += uint64_t{gridDim.x} * blockDim.x) {
        const uint32_t env = static_cast<uint32_t>(link / p.base_link_count);
        const uint32_t local_link = static_cast<uint32_t>(link % p.base_link_count);
        const size_t lower = size_t{env} * p.rows_per_env + p.contact_rows_per_env + size_t{local_link} * 2u;
        data.joint_limit_impulse[2u * link] =
            (rows[lower].flags & nk::nk_row_flags::kActive) != 0u ? data.lambda[lower] : 0.0f;
        data.joint_limit_impulse[2u * link + 1u] =
            (rows[lower + 1u].flags & nk::nk_row_flags::kActive) != 0u ? data.lambda[lower + 1u] : 0.0f;
    }
}


__global__ void PositionHeads(const __grid_constant__ System a, DataView data) {
    const auto& p = a.p;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < *a.s.active_count; i += gridDim.x * blockDim.x) {
        auto& h = a.s.heads[i];
        for (uint32_t t = h.first; t < h.end; ++t) a.s.live[a.s.terms[t].reverse] = 0;
        if (PositionHead(a, data, h)) atomicExch(&a.s.env[h.slot / p.rows_per_env].pushes, 1u);
    }
}

__global__ void CommitPoints(const __grid_constant__ System a, DataView data) {
    const auto& s = a.s;
    for (uint32_t id = blockIdx.x * blockDim.x + threadIdx.x; id < a.PointCount(); id += gridDim.x * blockDim.x) {
        auto& x = s.points[id];
        const bool grid = id >= a.p.total_particle_count;
        const auto i = grid ? id - a.p.total_particle_count : id;
        const uint32_t per = (grid ? a.p.total_grid_count : a.p.total_particle_count) / a.p.env_count;
        if (a.status[i / per] & kEnvStatusSolverFailure) continue;
        if (a.position) {
            (grid ? data.grid_pseudo_vel : data.particle_pseudo_vel)[i] = s.env[i / per].pushes ? x.u : Vec3{};
            continue;
        }
        (grid ? data.grid_velocity : data.particle_vel)[i] = x.u;
        if (!grid && data.particle_row_impulse) {
            Vec3 impulse{};
            for (uint32_t q = s.offsets[id]; q < s.offsets[id + 1]; ++q) {
                const auto& t = s.terms[s.reverse[q]];
                const auto& h = s.heads[t.head];
                impulse += PointTranspose(t, h.axes, h.impulse);
            }
            data.particle_row_impulse[i] = impulse;
        }
        if (a.p.position_iterations && !grid && x.mass > 0) x.mass = 1 / data.particle_inv_mass[id];
    }
}

__global__ void CommitDense(const __grid_constant__ System a, ArticulationDeviceState state, DataView data) {
    StoreOwner(a, state, data, blockIdx.x, threadIdx.x);
}
}  // namespace

Status Commit(const ModelView& model, const DataView& data, System a, cudaStream_t stream) {
    const auto& p = a.p;
    if (LaunchWork(CommitPoints, p.total_particle_count + p.total_grid_count, kThreads, stream, a, data)
            != cudaSuccess) return Status::Failed;
    if (p.total_body_count || p.articulation_count) {
        const auto state = MakeArticulationDeviceState(model, data, p.base_link_count * p.env_count, p.articulation_count);
        if (a.position && p.base_link_count) {
            WordSpans clear;
            const size_t links = size_t{p.base_link_count} * p.env_count;
            clear.Fill(data.qdot_pseudo, links * sizeof(float));
            clear.Fill(data.link_velocity_pseudo, links * sizeof(LinkSpatialVel));
            if (LaunchWordSpans(clear, stream) != cudaSuccess) return Status::Failed;
        }
        LaunchCuda(CommitDense, p.total_body_count + p.articulation_count, kMaxArticulationDof, 0, stream, a, state, data);
    }
    if (!a.position && p.joint_limit_rows_per_env && data.joint_limit_impulse &&
        LaunchWork(WriteBlockJointLimitImpulsesKernel, p.base_link_count * p.env_count, kThreads, stream, data, p)
            != cudaSuccess) return Status::Failed;
    if (!a.position && p.position_iterations) {
        if (LaunchWork(MapRowContactsKernel, p.env_count * p.contact_slots_per_env, kThreads, stream, data, p, a.s)
                != cudaSuccess ||
            LaunchWork(PositionHeads, a.s.rows, kThreads, stream, a, data) != cudaSuccess) return Status::Failed;
    }
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace nuka::phi::pal
