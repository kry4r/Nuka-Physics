#include <cstring>
#include <cooperative_groups.h>
#include <cstdlib>
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/common/launch_grid.cuh"
#include "phi/backend_cuda/solver/pal_ssn/iteration.cuh"
#include "phi/backend_cuda/solver/solver_iface.cuh"

namespace nuka::phi::pal {
namespace {

template<uint32_t NT, bool Grid>
struct Group {
    static constexpr bool kHasPoints = true;
    static constexpr bool kHasElements = true;
    static constexpr bool kHasStress = true;
    uint32_t rank, size, env;
    uint32_t points, dense, elements, heads;
    const uint32_t *point_ids, *dense_ids, *head_ids;
    double* partial;
    double (*shared)[NT / 32];
    mutable uint32_t buffer = 0;

    __device__ uint32_t Elements() const { return elements; }
    __device__ uint32_t Points() const { return points; }
    __device__ void Sync() const {
        if constexpr (Grid) cooperative_groups::this_grid().sync();
        else __syncthreads();
    }
    __device__ uint32_t Warp() const { return rank / warpSize; }
    __device__ uint32_t Warps() const { return size / warpSize; }
    __device__ uint32_t Lane() const { return rank % warpSize; }

    template<bool largest = false>
    __device__ double Reduce(double value) const {
        const auto join = [](double a, double b) { return largest ? fmax(a, b) : a + b; };
        if (largest || !__all_sync(~0u, value == 0.0)) {
            for (int mask = 16; mask; mask >>= 1)
                value = join(value, __shfl_xor_sync(~0u, value, mask));
        }
        auto* slot = shared[buffer];
        buffer ^= 1;
        if (!Lane()) slot[threadIdx.x / warpSize] = value;
        __syncthreads();
        if constexpr (!Grid) {
            constexpr uint32_t kW = NT / 32;
            if (threadIdx.x < warpSize) {
                double acc = Lane() < kW ? slot[Lane()] : (largest ? -DBL_MAX : 0.0);
                for (int mask = kW / 2; mask; mask >>= 1)
                    acc = join(acc, __shfl_xor_sync(~0u, acc, mask));
                if (!Lane()) slot[0] = acc;
            }
            __syncthreads();
            return slot[0];
        } else {
            if (!threadIdx.x) {
                double acc = slot[0];
                for (uint32_t w = 1; w < NT / 32; ++w) acc = join(acc, slot[w]);
                partial[(buffer ^ 1) * gridDim.x + blockIdx.x] = acc;
            }
            Sync();
            auto* sums = partial + (buffer ^ 1) * gridDim.x;
            if (threadIdx.x < warpSize) {
                value = largest ? -DBL_MAX : 0.0;
                for (uint32_t i = Lane(); i < gridDim.x; i += warpSize) value = join(value, sums[i]);
                for (int mask = 16; mask; mask >>= 1)
                    value = join(value, __shfl_xor_sync(~0u, value, mask));
                if (!Lane()) slot[0] = value;
            }
            __syncthreads();
            return slot[0];
        }
    }
    __device__ float Max(float value) const { return float(Reduce<true>(isfinite(value) ? value : FLT_MAX)); }
    __device__ float Ratio(double num, double den) const {
        if (fabs(num) > 1.e-30 && fabs(num) < 1.e30 && fabs(den) > 1.e-30 && fabs(den) < 1.e30)
            return float(num) / float(den);
        return float(num / den);
    }
};

template<uint32_t NT, uint32_t MinBlocks, bool Grid>
__global__ void __launch_bounds__(NT, MinBlocks) NewtonPCG(const __grid_constant__ System a,
    uint32_t dense_off, uint32_t dense_width) {
    extern __shared__ __align__(8) unsigned char pal_points[];
    __shared__ double shared[2][NT / 32];
    __shared__ Coordinate* orig_x;
    __shared__ float *orig_mass, *orig_factor, *orig_inertia;
    for (uint32_t env = Grid ? 0 : blockIdx.x; env < a.p.env_count; env += Grid ? 1 : gridDim.x) {
        const auto& e = a.s.env[env];
        if ((a.position && !e.pushes) || (a.status[env] & kEnvStatusSolverFailure)) continue;
        const Group<NT, Grid> g{Grid ? blockIdx.x * blockDim.x + threadIdx.x : threadIdx.x,
                                Grid ? gridDim.x * blockDim.x : blockDim.x, env,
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
        }
        const bool cache_dense = !Grid && dense_width && e.dense > 0 && a.s.dense[g.dense_ids[0]].dimension <= dense_width;
        float* shared_inertia = nullptr;
        Coordinate* shared_coords = nullptr;
        if (cache_dense) {
            auto& b = a.s.dense[g.dense_ids[0]];
            const uint32_t n = b.dimension;
            const uint32_t tri = dense_width * (dense_width + 1) / 2;
            shared_inertia = reinterpret_cast<float*>(pal_points + dense_off);
            float* shared_factor = shared_inertia + tri;
            float* shared_mass = shared_inertia + 2 * tri;
            shared_coords = reinterpret_cast<Coordinate*>(shared_mass + dense_width * dense_width);
            if (!threadIdx.x) {
                orig_x = b.x;
                orig_mass = b.mass;
                orig_factor = b.factor;
                orig_inertia = b.inertia;
            }
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < n * n; i += blockDim.x) shared_mass[i] = orig_mass[i];
            if (a.position && !b.wide_inertia) {
                const uint32_t icount = n * (n + 1) / 2;
                for (uint32_t i = threadIdx.x; i < icount; i += blockDim.x) shared_inertia[i] = orig_inertia[i];
            }
            if (threadIdx.x < n) {
                shared_coords[threadIdx.x].root = orig_x[threadIdx.x].root;
                shared_coords[threadIdx.x].u = shared_coords[threadIdx.x].free = orig_x[threadIdx.x].free;
                shared_coords[threadIdx.x].tail = 0;
            }
            __syncthreads();
            if (!threadIdx.x) {
                if (!a.position || !b.wide_inertia) b.inertia = shared_inertia;
                b.factor = shared_factor;
                b.mass = shared_mass;
                b.x = shared_coords;
            }
            __syncthreads();
        } else if (a.cached_points) {
            __syncthreads();
        }
        Iterate(a, g);
        g.Sync();
        if (cache_dense) {
            auto& b = a.s.dense[g.dense_ids[0]];
            const uint32_t n = b.dimension;
            if (threadIdx.x < n) orig_x[threadIdx.x].u = shared_coords[threadIdx.x].u;
            if (!a.position && a.p.position_iterations && !b.wide_inertia) {
                const uint32_t icount = n * (n + 1) / 2;
                for (uint32_t i = threadIdx.x; i < icount; i += blockDim.x) orig_inertia[i] = shared_inertia[i];
            }
            __syncthreads();
            if (!threadIdx.x) {
                b.inertia = orig_inertia;
                b.factor = orig_factor;
                b.mass = orig_mass;
                b.x = orig_x;
            }
            __syncthreads();
        }
        for (uint32_t j = threadIdx.x; j < a.cached_points; j += blockDim.x) {
            const uint32_t id = env * a.cached_points + j;
            a.s.points[id].u = a.PointAt(id).u;
        }
    }
}
}  // namespace

template<class Kernel>
cudaError_t ConfigureOptinSmem(Kernel kernel, int device_id) {
    cudaFuncAttributes attrs{};
    int optin_limit = 0;
    auto status = cudaFuncGetAttributes(&attrs, kernel);
    if (status == cudaSuccess)
        status = cudaDeviceGetAttribute(&optin_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id);
    if (status == cudaSuccess && optin_limit > static_cast<int>(attrs.sharedSizeBytes)) {
        const int dynamic_limit = optin_limit - static_cast<int>(attrs.sharedSizeBytes);
        if (dynamic_limit > static_cast<int>(attrs.maxDynamicSharedSizeBytes))
            status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_limit);
    }
    return status;
}

Status InitDevice(int device_id) {
    int prev = -1;
    if (cudaGetDevice(&prev) != cudaSuccess) prev = -1;
    auto status = cudaSetDevice(device_id);
    if (status == cudaSuccess) status = ConfigureOptinSmem(NewtonPCG<kSparseThreads, 1, false>, device_id);
    if (status == cudaSuccess) status = ConfigureOptinSmem(NewtonPCG<kSparseThreads, 2, false>, device_id);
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
    if (ResidentGridSize(NewtonPCG<kThreads, 4, true>, kThreads, 0, (work + kThreads - 1) / kThreads, &blocks) != cudaSuccess)
        return Status::Failed;
    // Estimate active work from transfer support and stress cells instead of empty grid volume.
    const uint32_t particles = p.total_particle_count / p.env_count;
    const uint64_t transfer = uint64_t{p.grid_particles_per_env} * nk::kMpmLattices;
    const auto nodes = std::min<uint64_t>(transfer, p.total_grid_count / p.env_count);
    const uint32_t support = std::max({p.vertex_blocks.elements, particles + uint32_t(nodes),
                                       p.material_cells_per_env * 2u, 1u});
    if (support) blocks = std::min(blocks, (support + kThreads - 1) / kThreads);
    constexpr size_t static_smem = kStripWarps * kMaxArticulationDof * sizeof(Vec3) +
        2 * (kSparseThreads / 32) * sizeof(double) + 512;
    constexpr size_t shared_limit = 48 * 1024 - static_smem;
    const bool cacheable_single = p.env_count == 1 && p.vertex_blocks.vertices &&
                                  !p.total_grid_count && particles * sizeof(Point) <= shared_limit &&
                                  support <= 1024;
    if (!single && (multi || (!cacheable_single && p.env_count == 1 && work > kThreads)) &&
        RequireCooperativeLaunch() == cudaSuccess) {
        auto coop = a;
        if (const uint32_t per_warp = a.s.packed_per_env / kStripWarps) {
            coop.packed_cols = a.s.packed_cols;
            coop.packed_capacity = per_warp;
            coop.packed_stride = per_warp;
        }
        return LaunchCooperativeCuda(NewtonPCG<kThreads, 4, true>, blocks, kThreads, 0, stream, coop,
                                     0u, 0u) == cudaSuccess
            ? Status::Ok : Status::Failed;
    }
    auto local = a;
    size_t smem = 0;
    if (p.vertex_blocks.vertices && !p.total_grid_count && particles * sizeof(Point) <= shared_limit) {
        local.cached_points = particles;
        smem = particles * sizeof(Point);
    }
    uint32_t dense_off = 0, dense_width = 0;
    smem = (smem + 7) & ~size_t{7};
    if (p.total_body_count || p.articulation_count) {
        const uint32_t w = std::max(p.max_dof, kRigid);
        const uint32_t tri = w * (w + 1) / 2;
        const size_t dense_bytes = ((2 * tri + w * w + (sizeof(Coordinate) / 4) * w + 1) & ~1u) * sizeof(float);
        if (smem + dense_bytes <= shared_limit) {
            dense_off = uint32_t(smem);
            dense_width = w;
            smem += dense_bytes;
        }
    }
    // Stage ElementAction in opt-in shared memory when <= 1 block/SM fits on-chip.
    static int sm_count = 0, optin_max = 0;
    if (!sm_count) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
            cudaDeviceGetAttribute(&optin_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        }
    }
    const size_t elem_bytes = size_t{p.vertex_blocks.elements} * sizeof(ElementAction);
    const size_t optin_cap = optin_max > int(static_smem) ? size_t(optin_max) - static_smem : shared_limit;
    const bool single_block_sm = sm_count > 0 && p.env_count <= uint32_t(sm_count);
    const bool stage_elem = single_block_sm && !a.position && elem_bytes && smem > 0 &&
                            ((smem + 15) & ~size_t{15}) + elem_bytes <= optin_cap;
    smem = (smem + 15) & ~size_t{15};
    if (stage_elem) {
        static bool optin256_ok = false, optin256_tried = false;
        if (!optin256_tried) {
            optin256_ok = cudaFuncSetAttribute(NewtonPCG<kSparseThreads, 1, false>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               int(optin_cap)) == cudaSuccess;
            optin256_tried = true;
        }
        if (optin256_ok) {
            local.cached_elem_action_off = uint32_t(smem);
            smem += elem_bytes;
        }
    }
    smem = (smem + 15) & ~size_t{15};
    const size_t pack_budget = stage_elem ? std::min(optin_cap, size_t{65536} - static_smem) : shared_limit;
    if (p.articulation_count && smem + kStripWarps * 16 * sizeof(Vec3) <= pack_budget) {
        const uint32_t per_warp = std::min<uint32_t>(64u, uint32_t((pack_budget - smem) / (kStripWarps * sizeof(Vec3))));
        local.packed_cols_off = uint32_t(smem);
        local.packed_capacity = per_warp;
        local.packed_stride = per_warp;
        smem += size_t{per_warp} * kStripWarps * sizeof(Vec3);
    }
    if (single_block_sm) {
        LaunchCuda(NewtonPCG<kSparseThreads, 1, false>, p.env_count, kSparseThreads, smem, stream,
                   local, dense_off, dense_width);
        return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
    }
    LaunchCuda(NewtonPCG<kSparseThreads, 2, false>, p.env_count, kSparseThreads, smem, stream,
               local, dense_off, dense_width);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}
}  // namespace nuka::phi::pal
