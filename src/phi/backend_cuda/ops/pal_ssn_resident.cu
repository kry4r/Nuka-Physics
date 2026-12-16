#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/ops/pal_ssn_iteration.cuh"

namespace nuka::phi::pal {
namespace {
struct WarpGroup {
    uint32_t rank, env, dense, heads;
    const uint32_t *dense_ids, *head_ids;
    static constexpr uint32_t size = 32;
    static constexpr const uint32_t* point_ids = nullptr;

    __device__ uint32_t Warp() const { return 0; }
    __device__ uint32_t Warps() const { return 1; }
    __device__ uint32_t Lane() const { return rank; }
    __device__ uint32_t Points() const { return 0; }
    __device__ uint32_t Elements() const { return 0; }
    __device__ void Sync() const { __syncwarp(); }
    __device__ double Reduce(double value) const {
        for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(~0u, value, mask);
        return value;
    }
    __device__ float Max(float value) const {
        if (!isfinite(value)) value = FLT_MAX;
        for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(~0u, value, mask));
        return value;
    }
};

__global__ void __launch_bounds__(kThreads, 6) NewtonResident(const __grid_constant__ System a,
                                                               uint32_t matrix_words) {
    extern __shared__ double scratch[];
    const uint32_t warp = threadIdx.x / warpSize;
    const uint32_t env = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    if (env >= a.p.env_count) return;
    const auto& e = a.s.env[env];
    if ((a.position && !e.pushes) || (a.status[env] & kEnvStatusSolverFailure)) return;
    const WarpGroup g{threadIdx.x % warpSize, env, e.dense, a.position ? e.position_heads : e.heads,
                      a.s.dense_ids + env * (a.DenseCount() / a.p.env_count), a.s.head_ids + e.first};
    // Cache both factors of the first live owner in this warp's shared allocation.
    double *inertia = nullptr, *factor = nullptr;
    if (g.dense && !g.rank) {
        auto& b = a.s.dense[g.dense_ids[0]];
        inertia = b.inertia;
        factor = b.factor;
        b.inertia = scratch + 2 * warp * matrix_words;
        b.factor = b.inertia + matrix_words;
    }
    g.Sync();
    Iterate(a, g);
    g.Sync();
    if (g.dense && !g.rank) {
        auto& b = a.s.dense[g.dense_ids[0]];
        b.inertia = inertia;
        b.factor = factor;
    }
}
}  // namespace

Status SolveResident(const System& a, cudaStream_t stream) {
    const auto width = std::max(a.p.max_dof, kRigid);
    const uint32_t words = width * width;
    const size_t bytes = 2 * words * sizeof(double);
    const uint32_t warps = std::min<uint32_t>(kThreads / 32, (48 * 1024) / bytes);
    LaunchCuda(NewtonResident, (a.p.env_count + warps - 1) / warps, 32 * warps, warps * bytes,
               stream, a, words);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}
}  // namespace nuka::phi::pal
