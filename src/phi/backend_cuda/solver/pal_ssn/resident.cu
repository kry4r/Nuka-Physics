#include <cub/block/block_scan.cuh>
#include "phi/backend_cuda/solver/pal_ssn/owners.cuh"
#include "phi/backend_cuda/common/word_spans.cuh"
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/solver/pal_ssn/iteration.cuh"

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

__device__ uint32_t DenseId(const Params& p, uint32_t env, uint32_t local) {
    const uint32_t bodies = p.total_body_count / p.env_count;
    return local < bodies ? env * bodies + local :
        p.total_body_count + env * (p.articulation_count / p.env_count) + local - bodies;
}

__device__ uint32_t DenseSide(const Params& p, const NkRowSide& side) {
    return side.kind == kNkSideRigid ? side.index :
           side.kind == kNkSideArtic ? p.total_body_count + side.index : ~0u;
}

__device__ uint32_t Before(uint32_t mask, uint32_t lane) {
    return __popc(mask & ((1u << lane) - 1));
}

// Use disjoint per-environment spans for the solve and publish packed readout after all warps finish.
static __device__ __noinline__ uint32_t Collect(const System& a, const DataView& data, uint32_t env, uint32_t lane) {
    const auto& p = a.p;
    const auto& s = a.s;
    const uint32_t first = env * p.rows_per_env;
    const uint32_t bound = ContactRowBound(data.contact_row_extent, env, p.contact_rows_per_env);
    const uint32_t skip = p.contact_rows_per_env - bound;
    const uint32_t start = env * p.incidence_per_env;
    uint32_t heads = 0, terms = 0;
    for (uint32_t batch = 0; batch < p.rows_per_env - skip; batch += warpSize) {
        const uint32_t i = batch + lane;
        const uint32_t slot = first + i + (i < bound ? 0 : skip);
        const uint32_t bits = i < p.rows_per_env - skip ? a.rows[slot].flags : 0;
        const bool keep = (bits & (flags::kActive | flags::kBlockTangent)) == flags::kActive;
        const uint32_t left = keep ? DenseSide(p, a.rows[slot].a) : ~0u;
        const uint32_t right = keep ? DenseSide(p, a.rows[slot].b) : ~0u;
        const auto active = __ballot_sync(~0u, keep);
        const auto x = __ballot_sync(~0u, left != ~0u);
        const auto y = __ballot_sync(~0u, right != ~0u && right != left);
        const uint32_t next = terms + __popc(x) + __popc(y);
        if (next > p.incidence_per_env) {
            if (!lane) a.Fail(env, ~0u, nk::BlockSolveFailure::InvalidRow);
            return 0;
        }
        if (keep) {
            const uint32_t id = first + heads + Before(active, lane);
            s.head_ids[id] = id;
            auto& h = s.heads[id];
            h.slot = slot;
            h.axes = (bits & flags::kBlockNormal) ? 3 : 1;
            h.position = false;
            h.first = start + terms + Before(x, lane) + Before(y, lane);
            uint32_t q = h.first;
            if (left != ~0u) {
                s.terms[q].head = id;
                s.terms[q++].owner = left;
            }
            if (right != ~0u && right != left) {
                s.terms[q].head = id;
                s.terms[q++].owner = right;
            }
            h.end = q;
            if (a.Axis(h, h.axes - 1) >= first + p.rows_per_env)
                a.Fail(env, ~0u, nk::BlockSolveFailure::InvalidRow, slot);
        }
        terms = next;
        heads += __popc(active);
    }
    __syncwarp();
    const uint32_t count = a.DenseCount() / p.env_count;
    const uint32_t bodies = p.total_body_count / p.env_count;
    const uint32_t owner = DenseId(p, env, lane);
    const auto local = [&](uint32_t id) {
        return id < p.total_body_count ? id - env * bodies :
               id - p.total_body_count - env * (count - bodies) + bodies;
    };
    uint32_t n = 0;
    for (uint32_t i = 0; i < terms; i += warpSize) {
        const auto index = start + i + lane;
        const auto target = i + lane < terms ? local(s.terms[index].owner) : ~0u;
        const auto keys = __match_any_sync(~0u, target);
        const auto offset = __shfl_sync(~0u, n, target & 31);
        if (i + lane < terms) s.terms[index].reverse = offset + Before(keys, lane);
        // A single leader per destination publishes this batch's count in the warp histogram.
        for (uint32_t batch = __ballot_sync(~0u, target != ~0u && lane == __ffs(keys) - 1); batch; batch &= batch - 1) {
            const uint32_t leader = __ffs(batch) - 1;
            const auto dst = __shfl_sync(~0u, target, leader);
            const auto amount = __shfl_sync(~0u, __popc(keys), leader);
            if (lane == dst) n += amount;
        }
    }
    uint32_t prefix = n;
    for (int k = 1; k < warpSize; k *= 2) {
        const auto below = __shfl_up_sync(~0u, prefix, k);
        if (lane >= k) prefix += below;
    }
    const uint32_t first_term = start + prefix - n;
    if (lane < count) {
        s.counts[owner] = n;
        s.offsets[owner] = first_term;
    }
    for (uint32_t i = 0; i < terms; i += warpSize) {
        const uint32_t index = start + i + lane;
        const auto target = i + lane < terms ? local(s.terms[index].owner) : 0;
        const auto offset = __shfl_sync(~0u, first_term, target);
        if (i + lane < terms) {
            auto& t = s.terms[index];
            t.reverse += offset;
            s.reverse[t.reverse] = index;
        }
    }
    if (!lane) s.env[env] = {first, heads};
    __syncwarp();
    return heads;
}

static __device__ __noinline__ uint32_t FilterPosition(const System& a, const DataView& data,
                                                       uint32_t env, uint32_t lane) {
    const auto& p = a.p;
    const auto& s = a.s;
    auto& e = s.env[env];
    uint32_t heads = 0;
    bool push = false;
    for (uint32_t k = 0; k < e.heads; k += warpSize) {
        const uint32_t id = e.first + k + lane;
        bool keep = false;
        if (k + lane < e.heads) {
            auto& h = s.heads[id];
            for (uint32_t q = h.first; q < h.end; ++q) s.live[s.terms[q].reverse] = 0;
            if (a.rows[h.slot].flags & flags::kSpeculative)
                s.row_contact[h.slot] = ContactSlotForRow(data.ucontact_row_range, env * p.contact_slots_per_env,
                                                         p.contact_slots_per_env, h.slot);
            push |= PositionHead(a, data, h);
            keep = h.position;
            if (keep && p.measure_contact_residual) {
                Store3(h.impulse + 3, Load3(h.impulse));
                Store3(h.residual + 3, Load3(h.residual));
            }
        }
        const auto mask = __ballot_sync(~0u, keep);
        if (keep) s.head_ids[e.first + heads + Before(mask, lane)] = id;
        heads += __popc(mask);
    }
    push = __any_sync(~0u, push);
    if (!lane) {
        e.position_heads = heads;
        e.pushes = push;
    }
    __syncwarp();
    return push ? heads : 0;
}

static __device__ __noinline__ uint32_t SelectOwners(const System& a, uint32_t env, uint32_t lane) {
    const auto& s = a.s;
    const uint32_t count = a.DenseCount() / a.p.env_count;
    const uint32_t id = DenseId(a.p, env, lane);
    bool keep = false;
    if (lane < count) {
        auto& b = s.dense[id];
        if (a.position) {
            for (uint32_t d = 0; d < b.dimension; ++d) b.x[d].u = b.x[d].free = b.x[d].tail = 0;
            b.reuse = false;
            for (uint32_t j = 0; b.dimension && j < s.counts[id]; ++j) {
                const auto& t = s.terms[s.reverse[s.offsets[id] + j]];
                if (s.heads[t.head].position) { keep = true; break; }
            }
        } else keep = b.dimension && s.counts[id];
    }
    const auto mask = __ballot_sync(~0u, keep);
    if (keep) s.dense_ids[env * count + Before(mask, lane)] = id;
    __syncwarp();
    return __popc(mask);
}

static __device__ __noinline__ void WriteOwners(const System& a, const ArticulationDeviceState& state,
                                                const DataView& data, uint32_t env, uint32_t lane) {
    const auto& p = a.p;
    const uint32_t bodies = p.total_body_count / p.env_count;
    for (uint32_t i = lane; i < bodies * kRigid; i += warpSize)
        StoreOwner(a, state, data, env * bodies + i / kRigid, i % kRigid);
    for (uint32_t i = bodies; i < a.DenseCount() / p.env_count; ++i)
        StoreOwner(a, state, data, DenseId(p, env, i), lane);
    if (!a.position && p.joint_limit_rows_per_env && data.joint_limit_impulse) {
        for (uint32_t i = lane; i < 2 * p.base_link_count; i += warpSize) {
            const auto slot = env * p.rows_per_env + p.contact_rows_per_env + i;
            data.joint_limit_impulse[env * 2 * p.base_link_count + i] =
                (a.rows[slot].flags & flags::kActive) ? data.lambda[slot] : 0;
        }
    }
    __syncwarp();
}

__global__ void __launch_bounds__(kThreads, 6) NewtonResident(const __grid_constant__ System a,
    const __grid_constant__ System position, const __grid_constant__ ArticulationDeviceState state,
    const __grid_constant__ DataView data, uint32_t width, uint32_t stride) {
    extern __shared__ __align__(8) float scratch[];
    const uint32_t warp = threadIdx.x / warpSize;
    const uint32_t lane = threadIdx.x % warpSize;
    const uint32_t env = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    if (env >= a.p.env_count) return;
    const auto& p = a.p;
    const auto& s = a.s;
    const uint32_t count = a.DenseCount() / p.env_count;
    const uint32_t heads = Collect(a, data, env, lane);
    auto* memory = scratch + warp * stride;
    auto* roots = reinterpret_cast<uint32_t*>(memory);
    const uint32_t bodies = p.total_body_count / p.env_count;
    if (lane < bodies) LoadOwner<true>(a, state, data, env * bodies + lane, 0, roots, roots[width]);
    __syncwarp();
    for (uint32_t i = bodies; i < count; ++i) {
        LoadOwner<true>(a, state, data, DenseId(p, env, i), lane, roots, roots[width]);
        __syncwarp();
    }
    if (a.status[env] & kEnvStatusSolverFailure) return;
    const uint32_t dense = SelectOwners(a, env, lane);
    const auto* dense_ids = s.dense_ids + env * count;
    const auto* head_ids = s.head_ids + env * p.rows_per_env;
    if (dense) {
        auto& b = s.dense[dense_ids[0]];
        auto* mass = memory + 2 * width * (width + 1);
        auto* coordinates = reinterpret_cast<Coordinate*>(mass + width * width);
        for (uint32_t i = lane; i < b.dimension * b.dimension; i += warpSize) mass[i] = b.mass[i];
        if (lane < b.dimension) {
            coordinates[lane].root = b.x[lane].root;
            coordinates[lane].u = coordinates[lane].free = b.x[lane].free;
            coordinates[lane].tail = 0;
        }
        __syncwarp();
        if (!lane) {
            b.inertia = memory;
            b.factor = memory + width * (width + 1);
            b.mass = mass;
            b.x = coordinates;
        }
        __syncwarp();
    }
    Iterate(a, WarpGroup{lane, env, dense, heads, dense_ids, head_ids});
    __syncwarp();
    WriteOwners(a, state, data, env, lane);
    if (!p.position_iterations) return;
    const uint32_t pushes = FilterPosition(a, data, env, lane);
    if (pushes && !(a.status[env] & kEnvStatusSolverFailure)) {
        const uint32_t incident = SelectOwners(position, env, lane);
        Iterate(position, WarpGroup{lane, env, incident, pushes, dense_ids, head_ids});
        __syncwarp();
        if (p.measure_contact_residual) {
            for (uint32_t i = lane; i < pushes; i += warpSize) {
                auto& h = s.heads[head_ids[i]];
                Store3(h.impulse, Load3(h.impulse + 3));
                Store3(h.residual, Load3(h.residual + 3));
                h.penalty = s.penalty[h.slot];
            }
        }
    }
    WriteOwners(position, state, data, env, lane);
}

// Pack the public schedule independently of the per-environment matrix operations.
constexpr uint32_t kPackThreads = 1024;
__global__ void ReadoutOffsets(const __grid_constant__ System a) {
    using Scan = cub::BlockScan<uint32_t, kPackThreads>;
    __shared__ Scan::TempStorage storage;
    const auto& s = a.s;
    const bool heads = blockIdx.x == 0;
    const uint32_t count = heads ? a.p.env_count : s.blocks;
    uint32_t total = 0;
    for (uint32_t start = 0; start < count; start += kPackThreads) {
        const uint32_t i = start + threadIdx.x;
        const uint32_t n = i < count ? (heads ? s.env[i].heads : s.counts[i]) : 0;
        uint32_t offset, sum;
        Scan(storage).ExclusiveSum(n, offset, sum);
        __syncthreads();
        if (i < count) {
            if (heads) s.env[i].first = total + offset;
            else {
                s.cursor[i] = s.offsets[i];
                s.offsets[i] = total + offset;
            }
        }
        total += sum;
    }
    if (threadIdx.x) return;
    if (heads) *s.active_count = total;
    else {
        s.offsets[count] = total;
        s.counts[count] = 0;
    }
}

__global__ void ReadoutRows(const __grid_constant__ System a) {
    const uint32_t env = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    if (env >= a.p.env_count) return;
    const uint32_t lane = threadIdx.x % warpSize;
    const auto& s = a.s;
    const auto& e = s.env[env];
    for (uint32_t j = lane; j < e.heads; j += warpSize) {
        const uint32_t id = env * a.p.rows_per_env + j;
        s.active_rows[e.first + j] = s.heads[id].slot;
        s.head_ids[e.first + j] = id;
    }
    for (uint32_t i = 0; i < a.DenseCount() / a.p.env_count; ++i) {
        const uint32_t id = DenseId(a.p, env, i);
        for (uint32_t j = lane; j < s.counts[id]; j += warpSize) {
            const auto& term = s.terms[s.reverse[s.cursor[id] + j]];
            s.incidence[s.offsets[id] + j] = s.heads[term.head].slot;
        }
    }
}
}  // namespace

Status SolveResident(const ModelView& model, const DataView& data, const System& a, cudaStream_t stream) {
    const auto& p = a.p;
    const auto& s = a.s;
    const auto width = std::max(p.max_dof, kRigid);
    const uint32_t words = (3 * width * width + (2 + sizeof(Coordinate) / 4) * width + 1) & ~1u;
    const size_t bytes = words * sizeof(float);
    const uint32_t warps = std::min<uint32_t>(kThreads / 32, (48 * 1024 - sizeof(Vec3) *
        (kThreads / 32) * kMaxArticulationDof) / bytes);
    WordSpans clear;
    if (p.clear_failure_diagnostics) {
        clear.Fill(s.failure_reasons, s.blocks * sizeof(uint32_t));
        clear.Fill(s.failure_rows, s.blocks * sizeof(uint32_t), ~0u);
        clear.Fill(s.failure_substeps, s.blocks * sizeof(uint32_t), ~0u);
        clear.Fill(s.failure_equations, size_t{s.blocks} * nk::kBlockSolveFailureEquationColumnCount * sizeof(double));
    }
    if (p.position_iterations) {
        clear.Fill(data.row_pseudo_lambda, s.rows * sizeof(float));
        const size_t links = size_t{p.base_link_count} * p.env_count;
        if (links) {
            clear.Fill(data.qdot_pseudo, links * sizeof(float));
            clear.Fill(data.link_velocity_pseudo, links * sizeof(LinkSpatialVel));
        }
    }
    if (LaunchWordSpans(clear, stream) != cudaSuccess) return Status::Failed;
    const auto state = MakeArticulationDeviceState(model, data, p.base_link_count * p.env_count, p.articulation_count);
    auto position = a;
    position.position = true;
    position.lambda = data.row_pseudo_lambda;
    LaunchCuda(NewtonResident, (p.env_count + warps - 1) / warps, 32 * warps, warps * bytes,
               stream, a, position, state, data, width, words);
    LaunchCuda(ReadoutOffsets, 2, kPackThreads, 0, stream, a);
    LaunchCuda(ReadoutRows, (p.env_count + kThreads / 32 - 1) / (kThreads / 32), kThreads, 0, stream, a);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}
}  // namespace nuka::phi::pal
