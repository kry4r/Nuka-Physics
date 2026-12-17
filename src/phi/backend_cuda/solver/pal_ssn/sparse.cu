#include <cstring>
#include <cooperative_groups.h>
#include <cstdlib>
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/common/launch_grid.cuh"
#include "phi/backend_cuda/solver/pal_ssn/iteration.cuh"
#include "phi/backend_cuda/solver/solver_iface.cuh"

namespace nuka::phi::pal {
namespace {

struct Group {
    uint32_t rank, size, env;
    bool grid;
    uint32_t points, dense, elements, heads;
    const uint32_t *point_ids, *dense_ids, *head_ids;
    double* partial;
    double* shared;
    mutable uint32_t buffer = 0;

    __device__ uint32_t Elements() const { return elements; }
    __device__ uint32_t Points() const { return points; }
    __device__ void Sync() const {
        if (grid) cooperative_groups::this_grid().sync();
        else __syncthreads();
    }
    __device__ uint32_t Warp() const { return rank / warpSize; }
    __device__ uint32_t Warps() const { return size / warpSize; }
    __device__ uint32_t Lane() const { return rank % warpSize; }

    template<bool largest = false>
    __device__ __noinline__ double Reduce(double value) const {
        const auto join = [](double a, double b) { return largest ? fmax(a, b) : a + b; };
        for (int mask = 16; mask; mask >>= 1)
            value = join(value, __shfl_xor_sync(~0u, value, mask));
        __syncthreads();
        if (!Lane()) shared[threadIdx.x / warpSize] = value;
        __syncthreads();
        value = shared[0];
        for (uint32_t w = 1; w < kThreads / 32; ++w) value = join(value, shared[w]);
        if (grid) {
            auto* sums = partial + buffer * gridDim.x;
            buffer ^= 1;
            if (!threadIdx.x) sums[blockIdx.x] = value;
            Sync();
            value = 0;
            for (uint32_t i = Lane(); i < gridDim.x; i += warpSize) value = join(value, sums[i]);
            for (int mask = 16; mask; mask >>= 1)
                value = join(value, __shfl_xor_sync(~0u, value, mask));
        }
        return value;
    }
    __device__ float Max(float value) const { return float(Reduce<true>(isfinite(value) ? value : FLT_MAX)); }
};

__global__ void NewtonPCG(const __grid_constant__ System a, bool grid) {
    __shared__ double shared[kThreads / 32];
    for (uint32_t env = grid ? 0 : blockIdx.x; env < a.p.env_count; env += grid ? 1 : gridDim.x) {
        const auto& e = a.s.env[env];
        if ((a.position && !e.pushes) || (a.status[env] & kEnvStatusSolverFailure)) continue;
        const Group g{grid ? blockIdx.x * blockDim.x + threadIdx.x : threadIdx.x,
                      grid ? gridDim.x * blockDim.x : blockDim.x, env, grid,
                      e.points, e.dense, a.position ? 0 : a.vertices.layout.elements,
                      a.position ? e.position_heads : e.heads,
                      a.s.point_ids + env * (a.PointCount() / a.p.env_count),
                      a.s.dense_ids + env * (a.DenseCount() / a.p.env_count),
                      a.s.head_ids + e.first, a.s.partial, shared};
        if (a.cached_points) {
            for (uint32_t j = threadIdx.x; j < a.cached_points; j += blockDim.x) {
                const uint32_t id = env * a.cached_points + j;
                const auto& input = a.s.points[id];
                auto& x = a.PointAt(id);
                x.mass = input.mass;
                x.u = input.u;
                x.free = input.free;
                x.step = x.d = x.tail = {};
            }
            __syncthreads();
        }
        Iterate(a, g);
        g.Sync();
        for (uint32_t j = threadIdx.x; j < a.cached_points; j += blockDim.x) {
            const uint32_t id = env * a.cached_points + j;
            a.s.points[id].u = a.PointAt(id).u;
        }
    }
}
}  // namespace

Status InitDevice(int device_id) {
    int prev = -1;
    if (cudaGetDevice(&prev) != cudaSuccess) prev = -1;
    auto status = cudaSetDevice(device_id);
    if (status == cudaSuccess) {
        cudaFuncAttributes attrs{};
        int optin_limit = 0;
        status = cudaFuncGetAttributes(&attrs, NewtonPCG);
        if (status == cudaSuccess)
            status = cudaDeviceGetAttribute(&optin_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id);
        if (status == cudaSuccess && optin_limit > static_cast<int>(attrs.sharedSizeBytes)) {
            const int dynamic_limit = optin_limit - static_cast<int>(attrs.sharedSizeBytes);
            if (dynamic_limit > static_cast<int>(attrs.maxDynamicSharedSizeBytes))
                status = cudaFuncSetAttribute(NewtonPCG, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_limit);
        }
    }
    if (prev >= 0 && prev != device_id) (void)cudaSetDevice(prev);
    return status == cudaSuccess ? Status::Ok : Status::Failed;
}

bool Resident(const Params& p) {
    const auto hint = static_cast<nk::SolverScheduleHint>(p.schedule_hint);
    if (hint == nk::SolverScheduleHint::CooperativeGrid ||
        hint == nk::SolverScheduleHint::ResidentBlock)
        return false;
    const char* requested = std::getenv("NUKA_PAL_SCHEDULE");
    return !p.total_particle_count && !p.total_grid_count && p.max_dof <= 32 &&
           (p.total_body_count + p.articulation_count) / p.env_count <= 32 &&
           (!requested || std::strcmp(requested, "cooperative") != 0);
}

Status Solve(const System& a, cudaStream_t stream) {
    const auto& p = a.p;
    const uint32_t work = std::max({(p.total_particle_count + p.total_grid_count) / p.env_count,
        p.rows_per_env, p.vertex_blocks.elements, (p.total_body_count + p.articulation_count) / p.env_count, 1u});
    const auto hint = static_cast<nk::SolverScheduleHint>(p.schedule_hint);
    const char* requested = std::getenv("NUKA_PAL_SCHEDULE");
    const bool multi = hint == nk::SolverScheduleHint::CooperativeGrid ||
                       (hint == nk::SolverScheduleHint::Auto && requested && std::strcmp(requested, "cooperative") == 0);
    const bool single = hint == nk::SolverScheduleHint::ResidentBlock ||
                        (hint == nk::SolverScheduleHint::Auto && requested && std::strcmp(requested, "resident") == 0);
    uint32_t blocks = 0;
    if (ResidentGridSize(NewtonPCG, kThreads, 0, (work + kThreads - 1) / kThreads, &blocks) != cudaSuccess)
        return Status::Failed;
    // Estimate the occupied grid from transfer support instead of the entire empty grid volume.
    const uint32_t particles = p.total_particle_count / p.env_count;
    const uint64_t transfer = uint64_t{p.grid_particles_per_env} * nk::kMpmLattices;
    const auto nodes = std::min<uint64_t>(transfer, p.total_grid_count / p.env_count);
    const uint32_t support = std::max(p.vertex_blocks.elements, particles + uint32_t(nodes));
    if (support) blocks = std::min(blocks, (support + kThreads - 1) / kThreads);
    if (!single && (multi || (p.env_count == 1 && work > kThreads)) && RequireCooperativeLaunch() == cudaSuccess) {
        return LaunchCooperativeCuda(NewtonPCG, blocks, kThreads, 0, stream, a, true) == cudaSuccess
            ? Status::Ok : Status::Failed;
    }
    auto local = a;
    constexpr size_t shared_limit = 48 * 1024 - kThreads / 32 * (kMaxArticulationDof * sizeof(Vec3) + sizeof(double));
    if (!a.position && p.vertex_blocks.vertices && !p.total_grid_count && particles * sizeof(Point) <= shared_limit)
        local.cached_points = particles;
    LaunchCuda(NewtonPCG, p.env_count, kThreads, local.cached_points * sizeof(Point), stream, local, false);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}
}  // namespace nuka::phi::pal
