#define NUKA_PAL_RESIDENT_STRIPS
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
    static constexpr bool kHasPoints = false;
    static constexpr bool kHasElements = false;
    static constexpr bool kHasStress = false;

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
    __device__ float Ratio(double num, double den) const {
        return __shfl_sync(~0u, !rank ? float(num / den) : 0.0f, 0);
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

// Use disjoint per-environment spans and fold single-DOF fixed impulses directly into SMEM.
static __device__ __noinline__ uint3 Collect(const System& a, const uint32_t* contact_row_extent,
                                             float* shared_fixed, uint32_t width,
                                             uint32_t env, uint32_t lane) {
    const auto& p = a.p;
    const auto& s = a.s;
    const uint32_t first = env * p.rows_per_env;
    const uint32_t bound = ContactRowBound(contact_row_extent, env, p.contact_rows_per_env);
    const uint32_t skip = p.contact_rows_per_env - bound;
    const uint32_t start = env * p.incidence_per_env;
    const uint32_t count = a.DenseCount() / p.env_count;
    const bool allow_fold = shared_fixed != nullptr && !p.measure_contact_residual && !p.telemetry &&
                            !p.mimic_couplings && p.articulation_count == p.env_count;
    if (allow_fold && lane < width) shared_fixed[lane] = 0.0f;
    uint32_t heads = 0, terms = 0, sole = ~0u, folded_any = 0u;
    bool multi = false;
    for (uint32_t batch = 0; batch < p.rows_per_env - skip; batch += warpSize) {
        const uint32_t i = batch + lane;
        const uint32_t slot = first + i + (i < bound ? 0 : skip);
        const bool in_range = i < p.rows_per_env - skip;
        const uint32_t bits = in_range ? a.rows[slot].flags : 0;
        bool keep = (bits & (flags::kActive | flags::kBlockTangent)) == flags::kActive;
        bool fold_fixed = false;
        uint32_t fold_dof = 0;
        float fold_val = 0.0f;
        if (keep && allow_fold && (bits & flags::kUnitArticColumn) &&
            !(bits & (flags::kBlockNormal | flags::kContactNormal | flags::kJointLimit | flags::kTendonLimit))) {
            const auto& row = a.rows[slot];
            if (row.lower == row.upper && row.a.kind == kNkSideArtic && row.a.index == env &&
                row.b.kind == kNkSideStatic) {
                const uint32_t dof = uint32_t(row.a.jang.y);
                if (dof < width) {
                    fold_fixed = true;
                    fold_dof = dof;
                    fold_val = row.a.jang.x * row.lower;
                    if (a.lambda[slot] != row.lower) a.lambda[slot] = row.lower;
                    keep = false;
                }
            }
        }
        const uint32_t fm_all = __ballot_sync(~0u, fold_fixed);
        if (fm_all) {
            folded_any = 1u;
            for (uint32_t fm = fm_all; fm; fm &= fm - 1) {
                const uint32_t src = __ffs(fm) - 1;
                const uint32_t fdof = __shfl_sync(~0u, fold_dof, src);
                const float fval = __shfl_sync(~0u, fold_val, src);
                if (lane == fdof) shared_fixed[fdof] += fval;
            }
        }
        const uint32_t left = keep ? DenseSide(p, a.rows[slot].a) : ~0u;
        const uint32_t right = keep ? DenseSide(p, a.rows[slot].b) : ~0u;
        const auto active = __ballot_sync(~0u, keep);
        const auto x = __ballot_sync(~0u, left != ~0u);
        const auto y = __ballot_sync(~0u, right != ~0u && right != left);
        const uint32_t next = terms + __popc(x) + __popc(y);
        if (next > p.incidence_per_env) {
            if (!lane) a.Fail(env, ~0u, nk::BlockSolveFailure::InvalidRow);
            return {0u, ~0u, 0u};
        }
        const uint32_t cand = left != ~0u ? left : right;
        const uint32_t has_owner = __ballot_sync(~0u, cand != ~0u);
        if (has_owner && !multi) {
            if (sole == ~0u) sole = __shfl_sync(~0u, cand, __ffs(has_owner) - 1);
            const bool mismatch = (cand != ~0u && cand != sole) || (right != ~0u && right != sole);
            if (__any_sync(~0u, mismatch)) multi = true;
        }
        if (keep) {
            const uint32_t id = first + heads + Before(active, lane);
            s.head_ids[id] = id;
            const auto& row = a.rows[slot];
            auto& h = s.heads[id];
            h.slot = slot;
            h.axes = uint16_t((bits & flags::kBlockNormal) ? 3 : 1);
            h.stride = uint16_t(row.group_normal_count);
            h.hflags = 0;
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
            h.count = uint16_t(q - h.first);
            if (h.axes > 1 && a.Axis(h, h.axes - 1) >= first + p.rows_per_env)
                a.Fail(env, ~0u, nk::BlockSolveFailure::InvalidRow, slot);
            else {
                CacheLawRow(a, h, row);
                if (h.count == 1 && left != ~0u && left >= p.total_body_count) {
                    const uint32_t aidx = left - p.total_body_count;
                    const bool first_side = row.a.kind == kNkSideArtic && row.a.index == aidx;
                    const bool second_side = row.b.kind == kNkSideArtic && row.b.index == aidx;
                    const uint32_t strip = first_side != second_side ? (first_side ? 1u : 2u) : 0u;
                    auto& t0 = s.terms[h.first];
                    if (!p.mimic_couplings && (bits & flags::kUnitArticColumn) && first_side && !second_side) {
                        const uint32_t dof = uint32_t(row.a.jang.y);
                        t0.span = {dof, dof + 1u, row.a.jang.x, strip, h.stride * p.max_dof};
                    } else {
                        t0.span = {0u, p.max_dof, 0.0f, strip, h.stride * p.max_dof};
                    }
                    h.hflags |= kHeadSpanReady;
                }
            }
        }
        terms = next;
        heads += __popc(active);
    }
    __syncwarp();
    if (!multi) {
        if (folded_any && sole == ~0u) sole = p.total_body_count + env;
        if (lane < count) {
            const uint32_t owner = DenseId(p, env, lane);
            s.counts[owner] = owner == sole ? terms : 0;
            s.offsets[owner] = start;
        }
        if (!lane) s.env[env] = {first, heads};
        for (uint32_t i = lane; i < terms; i += warpSize) {
            const uint32_t index = start + i;
            s.terms[index].reverse = index;
            s.reverse[index] = index;
        }
        __syncwarp();
        return {heads, sole, folded_any};
    }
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
    return {heads, ~0u, folded_any};
}

// Compact subset of DataView pointers touched by the dense-only resident kernel.
struct ResidentData {
    const uint32_t* contact_row_extent;
    const float* body_inv_mass;
    const SymmetricMat3* body_world_inv_inertia;
    Vec3* body_linear_velocity;
    Vec3* body_angular_velocity;
    Vec3* body_pseudo_linear_velocity;
    Vec3* body_pseudo_angular_velocity;
    const uint32_t* mimic_root_dof;
    const float* mimic_root_scale;
    const float* m_reduced;
    const float* m;
    float* qdot_flat;
    float* qdot_pseudo_flat;
    float* qdot_pseudo;
    void* link_velocity_pseudo;
    float* joint_limit_impulse;
    float* lambda;
    float* row_pseudo_lambda;
    const float* row_penetration;
    const uint32_t* ucontact_row_range;
    const float* ucontact_depth;
    const float* chain_jacobian;
    const float* chain_jacobian_b;
};

static __device__ __noinline__ uint32_t FilterPosition(const System& a, const ResidentData& data,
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
            if (h.hflags & kHeadPosEligible) {
                if (h.hflags & kHeadSpeculative)
                    s.row_contact[h.slot] = ContactSlotForRow(data.ucontact_row_range, env * p.contact_slots_per_env,
                                                             p.contact_slots_per_env, h.slot);
                push |= PositionHead<false>(a, data, h);
                keep = (h.hflags & kHeadPosition) != 0;
                if (keep && p.measure_contact_residual) {
                    float* dst = s.saved + size_t{h.slot} * 6u;
                    Store3(dst, Load3(h.impulse));
                    Store3(dst + 3, Load3(h.residual));
                }
            }
        }
        const auto mask = __ballot_sync(~0u, keep);
        if (keep) s.head_ids[e.first + heads + Before(mask, lane)] = id;
        heads += __popc(mask);
    }
    push = __any_sync(~0u, push);
    if (push) {
        for (uint32_t k = 0; k < e.heads; k += warpSize) {
            if (k + lane < e.heads) {
                const auto& h = s.heads[e.first + k + lane];
                for (uint32_t q = h.first; q < h.End(); ++q) s.live[s.terms[q].reverse] = 0;
            }
        }
    }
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
                if (s.heads[t.head].hflags & kHeadPosition) { keep = true; break; }
            }
        } else keep = b.dimension && (s.counts[id] || b.fixed != nullptr);
    }
    const auto mask = __ballot_sync(~0u, keep);
    if (keep) s.dense_ids[env * count + Before(mask, lane)] = id;
    __syncwarp();
    return __popc(mask);
}

static __device__ __noinline__ void WriteOwners(const System& a, const ArticulationDeviceState& state,
                                                const ResidentData& data, uint32_t env, uint32_t lane) {
    const auto& p = a.p;
    const uint32_t bodies = p.total_body_count / p.env_count;
    for (uint32_t i = lane; i < bodies; i += warpSize) {
        const uint32_t id = env * bodies + i;
        if (!a.s.dense[id].dimension) continue;
        for (uint32_t d = 0; d < kRigid; ++d) StoreOwner(a, state, data, id, d);
    }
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

static __device__ __noinline__ void RunPositionPass(const System& pos, const ArticulationDeviceState& state,
                                                    const ResidentData& data, uint32_t env, uint32_t lane,
                                                    uint32_t pushes, const uint32_t* dense_ids,
                                                    const uint32_t* head_ids) {
    const uint32_t incident = SelectOwners(pos, env, lane);
    Iterate(pos, WarpGroup{lane, env, incident, pushes, dense_ids, head_ids});
    __syncwarp();
    if (pos.p.measure_contact_residual) {
        for (uint32_t i = lane; i < pushes; i += warpSize) {
            auto& h = pos.s.heads[head_ids[i]];
            const float* src = pos.s.saved + size_t{h.slot} * 6u;
            Store3(h.impulse, Load3(src));
            Store3(h.residual, Load3(src + 3));
            h.penalty = pos.s.penalty[h.slot];
        }
    }
    WriteOwners(pos, state, data, env, lane);
}

__global__ void __launch_bounds__(kThreads, 4) NewtonResident(const __grid_constant__ System a,
    const __grid_constant__ ArticulationDeviceState state, const __grid_constant__ ResidentData data,
    uint32_t width, uint32_t stride, uint32_t packed_cap) {
    extern __shared__ __align__(8) float scratch[];
    __shared__ alignas(System) unsigned char sh_sys_buf[sizeof(System)];
    __shared__ alignas(System) unsigned char sh_pos_buf[sizeof(System)];
    auto& sh_sys = *reinterpret_cast<System*>(sh_sys_buf);
    auto& sh_pos = *reinterpret_cast<System*>(sh_pos_buf);
    if (!threadIdx.x) {
        sh_sys = a;
        const uint32_t warps_blk = blockDim.x / warpSize;
        Vec3* tail = reinterpret_cast<Vec3*>(scratch + warps_blk * stride);
        sh_sys.strips = tail;
        sh_sys.strip_stride = width;
        if (packed_cap) {
            sh_sys.packed_cols = tail + warps_blk * width;
            sh_sys.packed_cols_off = 0;
            sh_sys.packed_capacity = packed_cap;
            sh_sys.packed_stride = packed_cap;
        }
        sh_pos = sh_sys;
        sh_pos.position = true;
        sh_pos.lambda = data.row_pseudo_lambda;
    }
    __syncthreads();
    const uint32_t warp = threadIdx.x / warpSize;
    const uint32_t lane = threadIdx.x % warpSize;
    const uint32_t env = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    if (env >= sh_sys.p.env_count) return;
    const auto& p = sh_sys.p;
    const auto& s = sh_sys.s;
    const uint32_t count = sh_sys.DenseCount() / p.env_count;
    auto* memory = scratch + warp * stride;
    const uint32_t tri = width * (width + 1) / 2;
    auto* shared_inertia = memory;
    auto* shared_factor = memory + tri;
    auto* shared_mass = memory + 2 * tri;
    auto* shared_coords = reinterpret_cast<Coordinate*>(shared_mass + width * width);
    auto* shared_fixed = reinterpret_cast<float*>(shared_coords + width);
    const uint3 collected = Collect(sh_sys, data.contact_row_extent, shared_fixed, width, env, lane);
    const uint32_t heads = collected.x, sole = collected.y;
    const bool has_fixed = collected.z != 0u;
    auto* roots = reinterpret_cast<uint32_t*>(memory);
    const uint32_t bodies = p.total_body_count / p.env_count;
    const bool direct_artic = sole != ~0u && sole >= p.total_body_count;
    if (lane < bodies) LoadOwner<true>(sh_sys, state, data, env * bodies + lane, 0, roots, roots[width]);
    __syncwarp();
    for (uint32_t i = bodies; i < count; ++i) {
        const uint32_t id = DenseId(p, env, i);
        if (direct_artic && id == sole) {
            LoadOwner<true>(sh_sys, state, data, id, lane, roots, roots[width],
                            shared_inertia, shared_factor, shared_mass, shared_coords);
        } else {
            LoadOwner<true>(sh_sys, state, data, id, lane, roots, roots[width]);
        }
        if (has_fixed && id == p.total_body_count + env && !lane) s.dense[id].fixed = shared_fixed;
        __syncwarp();
    }
    if (sh_sys.status[env] & kEnvStatusSolverFailure) return;
    const uint32_t dense = SelectOwners(sh_sys, env, lane);
    const auto* dense_ids = s.dense_ids + env * count;
    const auto* head_ids = s.head_ids + env * p.rows_per_env;
    if (dense && !(direct_artic && dense_ids[0] == sole)) {
        auto& b = s.dense[dense_ids[0]];
        for (uint32_t i = lane; i < b.dimension * b.dimension; i += warpSize) shared_mass[i] = b.mass[i];
        if (lane < b.dimension) {
            shared_coords[lane].root = b.x[lane].root;
            shared_coords[lane].u = shared_coords[lane].free = b.x[lane].free;
            shared_coords[lane].tail = 0;
        }
        __syncwarp();
        if (!lane) {
            b.inertia = shared_inertia;
            b.factor = shared_factor;
            b.mass = shared_mass;
            b.x = shared_coords;
        }
        __syncwarp();
    }
    Iterate(sh_sys, WarpGroup{lane, env, dense, heads, dense_ids, head_ids});
    __syncwarp();
    WriteOwners(sh_sys, state, data, env, lane);
    if (!p.position_iterations) return;
    const uint32_t pushes = FilterPosition(sh_sys, data, env, lane);
    if (pushes && !(sh_sys.status[env] & kEnvStatusSolverFailure))
        RunPositionPass(sh_pos, state, data, env, lane, pushes, dense_ids, head_ids);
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
    const uint32_t tri = width * (width + 1) / 2;
    const uint32_t words = (2 * tri + width * width + (sizeof(Coordinate) / 4 + 1) * width + 1) & ~1u;
    const uint32_t packed_cap = p.articulation_count ? (width <= 16 ? 4u * width : 3u * width) : 0u;
    const size_t bytes = words * sizeof(float) + size_t{width + packed_cap} * sizeof(Vec3);
    constexpr size_t static_smem = 2 * sizeof(System) + 1280;
    const uint32_t warps = std::min<uint32_t>(kThreads / 32, (48 * 1024 - static_smem) / bytes);
    WordSpans clear;
    if (p.clear_failure_diagnostics) {
        clear.Fill(s.failure_reasons, s.blocks * sizeof(uint32_t));
        clear.Fill(s.failure_rows, s.blocks * sizeof(uint32_t), ~0u);
        clear.Fill(s.failure_substeps, s.blocks * sizeof(uint32_t), ~0u);
        clear.Fill(s.failure_equations, size_t{s.blocks} * nk::kBlockSolveFailureEquationColumnCount * sizeof(double));
    }
    if (p.position_iterations) {
        clear.Fill(data.row_pseudo_lambda, size_t{s.rows} * sizeof(float));
        if (p.total_body_count) {
            clear.Fill(data.body_pseudo_linear_velocity, size_t{p.total_body_count} * sizeof(Vec3));
            clear.Fill(data.body_pseudo_angular_velocity, size_t{p.total_body_count} * sizeof(Vec3));
        }
        if (p.articulation_count)
            clear.Fill(data.qdot_pseudo_flat, size_t{p.articulation_count} * p.max_dof * sizeof(float));
        const size_t links = size_t{p.base_link_count} * p.env_count;
        if (links) {
            clear.Fill(data.qdot_pseudo, links * sizeof(float));
            clear.Fill(data.link_velocity_pseudo, links * sizeof(LinkSpatialVel));
        }
    }
    if (LaunchWordSpans(clear, stream) != cudaSuccess) return Status::Failed;
    const auto state = MakeArticulationDeviceState(model, data, p.base_link_count * p.env_count, p.articulation_count);
    const ResidentData rd{
        data.contact_row_extent, data.body_inv_mass, data.body_world_inv_inertia,
        data.body_linear_velocity, data.body_angular_velocity,
        data.body_pseudo_linear_velocity, data.body_pseudo_angular_velocity,
        data.mimic_root_dof, data.mimic_root_scale, data.m_reduced, data.m,
        data.qdot_flat, data.qdot_pseudo_flat, data.qdot_pseudo, data.link_velocity_pseudo,
        data.joint_limit_impulse, data.lambda, data.row_pseudo_lambda, data.row_penetration,
        data.ucontact_row_range, data.ucontact_depth, data.chain_jacobian, data.chain_jacobian_b,
    };
    LaunchCuda(NewtonResident, (p.env_count + warps - 1) / warps, 32 * warps, warps * bytes,
               stream, a, state, rd, width, words, packed_cap);
    if (p.measure_contact_residual || p.telemetry) {
        LaunchCuda(ReadoutOffsets, 2, kPackThreads, 0, stream, a);
        LaunchCuda(ReadoutRows, (p.env_count + kThreads / 32 - 1) / (kThreads / 32), kThreads, 0, stream, a);
    }
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}
}  // namespace nuka::phi::pal
