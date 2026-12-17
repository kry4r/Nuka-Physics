// Compacted warp-per-pair CUDA narrowphase for 2-level sparse narrow-band Fine-SDFs.

#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "collision/contact_query.hpp"
#include "collision/sdf/fine_sdf_eval.hpp"
#include "collision/sdf/fine_sdf_types.hpp"
#include "collision/shape_kind.hpp"
#include "constraint/contact_manifold.hpp"
#include "constraint/solver_contract.hpp"
#include "math/symmetric_mat3.hpp"
#include "math/transform.hpp"
#include "math/vec3.hpp"
#include "nk/contact/contact_identity.hpp"
#include "nk/contact/contact_profile.hpp"
#include "nk/solve/nk_row.hpp"
#include "phi/backend_cuda/collision/fine_sdf_query.cuh"
#include "phi/backend_cuda/collision/prims_types.cuh"
#include "phi/backend_cuda/collision/sdf_types.cuh"
#include "phi/backend_cuda/launch.cuh"
#include "phi/op_schema.hpp"

namespace nuka::phi {

namespace {

using namespace ::nuka::phi::nkops;
namespace fsdf = ::nuka::collision::sdf;

constexpr uint32_t kWarpSize = 32u;
constexpr uint32_t kBlockThreads = 128u;
constexpr uint32_t kWarpsPerBlock = kBlockThreads / kWarpSize;
constexpr uint32_t kPersistentGridCap = 144u;
constexpr uint32_t kMaxPts = constraint::ContactManifold::kMaxPoints;
constexpr uint32_t kAlignBytes = 256u;
constexpr float kTwoPi = 6.28318530718f;

inline uint64_t AlignUpBytes(uint64_t n) {
    return (n + kAlignBytes - 1u) & ~(uint64_t{kAlignBytes} - 1u);
}

struct FineContactCand {
    math::Vec3 point{};
    math::Vec3 normal{};
    math::Vec3 witness_a{};
    math::Vec3 witness_b{};
    float depth = -FLT_MAX;
    uint32_t feature_a = nk::kContactFeatureUnavailable;
    uint32_t feature_b = nk::kContactFeatureUnavailable;
    uint64_t sequence = ~uint64_t{0u};
    bool valid = false;
};

__device__ __forceinline__ math::Vec3 NormalizeSafe(math::Vec3 v, math::Vec3 fallback) {
    const float l2 = v.LengthSq();
    if (l2 > 1.0e-12f) return v * rsqrtf(l2);
    return fallback;
}

__device__ __forceinline__ math::SymmetricMat3 RotateSymMat3(math::Quat q,
                                                             const math::SymmetricMat3& H) {
    const math::Vec3 c0 = SdfRotate(q, {1.0f, 0.0f, 0.0f});
    const math::Vec3 c1 = SdfRotate(q, {0.0f, 1.0f, 0.0f});
    const math::Vec3 c2 = SdfRotate(q, {0.0f, 0.0f, 1.0f});
    const math::Vec3 r0{c0.x, c1.x, c2.x};
    const math::Vec3 r1{c0.y, c1.y, c2.y};
    const math::Vec3 r2{c0.z, c1.z, c2.z};
    const math::Vec3 hr0 = H.Multiply(r0);
    const math::Vec3 hr1 = H.Multiply(r1);
    const math::Vec3 hr2 = H.Multiply(r2);
    return {r0.Dot(hr0), r1.Dot(hr1), r2.Dot(hr2),
            r0.Dot(hr1), r0.Dot(hr2), r1.Dot(hr2)};
}

// Closed-form 3x3 SPD Cholesky solve H * dx = -g.
__device__ __forceinline__ math::Vec3 SolveSpd3x3(const math::SymmetricMat3& H, math::Vec3 g) {
    const float l00 = sqrtf(fmaxf(H.xx, 1.0e-12f));
    const float inv00 = 1.0f / l00;
    const float l10 = H.xy * inv00;
    const float l20 = H.xz * inv00;
    const float l11 = sqrtf(fmaxf(H.yy - l10 * l10, 1.0e-12f));
    const float inv11 = 1.0f / l11;
    const float l21 = (H.yz - l20 * l10) * inv11;
    const float l22 = sqrtf(fmaxf(H.zz - l20 * l20 - l21 * l21, 1.0e-12f));
    const float inv22 = 1.0f / l22;

    const float y0 = -g.x * inv00;
    const float y1 = (-g.y - l10 * y0) * inv11;
    const float y2 = (-g.z - l20 * y0 - l21 * y1) * inv22;

    const float x2 = y2 * inv22;
    const float x1 = (y1 - l21 * x2) * inv11;
    const float x0 = (y0 - l10 * x1 - l20 * x2) * inv00;
    return {x0, x1, x2};
}

__device__ __forceinline__ bool IsFineSdfPair(const float* shape_table,
                                              const uint8_t* mesh_contact_mode,
                                              uint32_t bodies_per_env,
                                              uint32_t a, uint32_t b,
                                              uint32_t fsdf_grid_count) {
    if (a >= bodies_per_env || b >= bodies_per_env) return false;
    const PrimShapeDev sa = LoadPrimShape(shape_table, a);
    const PrimShapeDev sb = LoadPrimShape(shape_table, b);
    const bool has_fsdf =
        (fsdf::FineSdfIsHandle(sa.sdf_grid) && fsdf::FineSdfUnpackHandle(sa.sdf_grid) < fsdf_grid_count) ||
        (fsdf::FineSdfIsHandle(sb.sdf_grid) && fsdf::FineSdfUnpackHandle(sb.sdf_grid) < fsdf_grid_count);
    if (!has_fsdf) return false;
    return RouteMeshContact(sa.kind, sb.kind, mesh_contact_mode[a], mesh_contact_mode[b]) ==
           MeshContactRoute::Sdf;
}

// Count Fine-SDF pairs per env without atomics (1 warp per env).
__global__ void CountFineSdfPairsKernel(const uint32_t* __restrict__ candidate_pairs,
                                        const uint32_t* __restrict__ pair_count,
                                        const float* __restrict__ shape_table,
                                        const uint8_t* __restrict__ mesh_contact_mode,
                                        const uint32_t* __restrict__ ucount,
                                        uint32_t env_count,
                                        uint32_t bodies_per_env,
                                        uint32_t slot_stride,
                                        uint32_t rigid_slot_cap,
                                        uint32_t fsdf_grid_count,
                                        uint32_t* __restrict__ env_counts) {
    BeginProgrammaticKernel();
    const uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_tid == 0u) env_counts[env_count] = 0u;
    const uint32_t env = global_tid / kWarpSize;
    const uint32_t lane = threadIdx.x & (kWarpSize - 1u);
    if (env >= env_count) return;

    const uint32_t n_slots = min(pair_count[env], rigid_slot_cap);
    uint32_t count = 0u;
    for (uint32_t base = 0u; base < n_slots; base += kWarpSize) {
        const uint32_t slot = base + lane;
        bool active = false;
        if (slot < n_slots) {
            const uint32_t gid = env * slot_stride + slot;
            if (ucount[gid] == 0u) {
                const uint32_t a = candidate_pairs[static_cast<size_t>(gid) * 2u + 0u];
                const uint32_t b = candidate_pairs[static_cast<size_t>(gid) * 2u + 1u];
                active = IsFineSdfPair(shape_table, mesh_contact_mode, bodies_per_env,
                                       a, b, fsdf_grid_count);
            }
        }
        count += __popc(__ballot_sync(~0u, active));
    }
    if (lane == 0u) env_counts[env] = count;
}

// Compact active Fine-SDF pair gids in canonical ascending slot order per env.
__global__ void CompactFineSdfPairsKernel(const uint32_t* __restrict__ candidate_pairs,
                                          const uint32_t* __restrict__ pair_count,
                                          const float* __restrict__ shape_table,
                                          const uint8_t* __restrict__ mesh_contact_mode,
                                          const uint32_t* __restrict__ ucount,
                                          const uint32_t* __restrict__ sdf_pair_offsets,
                                          uint32_t env_count,
                                          uint32_t bodies_per_env,
                                          uint32_t slot_stride,
                                          uint32_t rigid_slot_cap,
                                          uint32_t fsdf_grid_count,
                                          uint32_t* __restrict__ sdf_active_pairs) {
    BeginProgrammaticKernel();
    const uint32_t env = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    const uint32_t lane = threadIdx.x & (kWarpSize - 1u);
    if (env >= env_count) return;

    const uint32_t out_begin = sdf_pair_offsets[env];
    const uint32_t out_end = sdf_pair_offsets[env + 1u];
    if (out_begin >= out_end) return;

    const uint32_t n_slots = min(pair_count[env], rigid_slot_cap);
    uint32_t cursor = out_begin;
    const uint32_t lane_mask = (1u << lane) - 1u;
    for (uint32_t base = 0u; base < n_slots; base += kWarpSize) {
        const uint32_t slot = base + lane;
        bool active = false;
        uint32_t gid = 0u;
        if (slot < n_slots) {
            gid = env * slot_stride + slot;
            if (ucount[gid] == 0u) {
                const uint32_t a = candidate_pairs[static_cast<size_t>(gid) * 2u + 0u];
                const uint32_t b = candidate_pairs[static_cast<size_t>(gid) * 2u + 1u];
                active = IsFineSdfPair(shape_table, mesh_contact_mode, bodies_per_env,
                                       a, b, fsdf_grid_count);
            }
        }
        const uint32_t mask = __ballot_sync(~0u, active);
        if (active) {
            const uint32_t pos = cursor + __popc(mask & lane_mask);
            if (pos < out_end) sdf_active_pairs[pos] = gid;
        }
        cursor += __popc(mask);
    }
}

// Accumulate emitted contacts per env deterministically without atomicAdd.
__global__ void AccumulateFineSdfContactCountsKernel(
    const uint32_t* __restrict__ sdf_pair_offsets,
    const uint32_t* __restrict__ sdf_active_pairs,
    const uint32_t* __restrict__ ucount,
    uint32_t env_count,
    uint32_t* __restrict__ contact_count) {
    BeginProgrammaticKernel();
    const uint32_t env = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    const uint32_t lane = threadIdx.x & (kWarpSize - 1u);
    if (env >= env_count || contact_count == nullptr) return;

    const uint32_t begin = sdf_pair_offsets[env];
    const uint32_t end = sdf_pair_offsets[env + 1u];
    if (begin >= end) return;

    uint32_t sum = 0u;
    for (uint32_t idx = begin + lane; idx < end; idx += kWarpSize) {
        sum += ucount[sdf_active_pairs[idx]];
    }
#pragma unroll
    for (uint32_t delta = 16u; delta > 0u; delta >>= 1u) {
        sum += __shfl_down_sync(~0u, sum, delta);
    }
    if (lane == 0u && sum > 0u) contact_count[env] += sum;
}

__device__ __forceinline__ void ResolvePairLawAndQuery(
    const ModelView& model, const DataView& data, const NarrowphaseSdfParams& p,
    uint32_t env, uint32_t a, uint32_t b,
    const PrimShapeDev& sa, const PrimShapeDev& sb,
    uint32_t& out_law, float& out_r_query, float& out_depth_offset) {
    uint32_t law = nk::kContactLawSpeculative;
    float separation = p.contact_margin;
    float query_margin = separation;

    const uint32_t authored = (model.contact_pair_keys && model.contact_pair_profiles)
        ? AuthoredPairProfile(model.contact_pair_keys, model.contact_pair_profiles,
                              p.contact_pairs, a, b)
        : ~0u;
    auto load_profile = [&](uint32_t index) -> const float* {
        if (!data.mat_buckets || index >= p.num_material_buckets) return nullptr;
        const float* row = data.mat_buckets +
                           (size_t{env} * p.num_material_buckets + index) * nk::kContactProfileWordCount;
        if (__float_as_uint(row[nk::kContactProfileSchema]) != nk::kContactProfileSchemaVersion ||
            (__float_as_uint(row[nk::kContactProfileFlags]) & ~nk::kContactProfileSupportedFlags) != 0u)
            return nullptr;
        return row;
    };
    const float* pa = load_profile(authored != ~0u ? authored : sa.contact_profile_index);
    const float* pb = load_profile(authored != ~0u ? authored : sb.contact_profile_index);
    const uint32_t src_a = pa ? __float_as_uint(pa[nk::kContactProfileLawSource])
                              : static_cast<uint32_t>(constraint::LawSource::None);
    const uint32_t src_b = pb ? __float_as_uint(pb[nk::kContactProfileLawSource])
                              : static_cast<uint32_t>(constraint::LawSource::None);
    if (src_a == static_cast<uint32_t>(constraint::LawSource::MuJoCo) ||
        src_b == static_cast<uint32_t>(constraint::LawSource::MuJoCo)) {
        law = nk::kContactLawCompliant;
    }
    if (law == nk::kContactLawCompliant) {
        const float ma = pa ? (pa[nk::kContactProfileMargin] + pa[nk::kContactProfileGap]) : 0.0f;
        const float mb = pb ? (pb[nk::kContactProfileMargin] + pb[nk::kContactProfileGap]) : 0.0f;
        query_margin = (authored != ~0u) ? ma : (ma + mb);
    }

    float r_query = query_margin;
    if (p.dt > 0.0f && data.body_linear_velocity && data.body_angular_velocity &&
        data.body_aabb_lo && data.body_aabb_hi) {
        auto speed = [&](uint32_t body) {
            const uint32_t at = env * p.bodies_per_env + body;
            const auto center = data.body_pose[at].position;
            const auto lo = data.body_aabb_lo[at] - center;
            const auto hi = data.body_aabb_hi[at] - center;
            const math::Vec3 ext{fmaxf(fabsf(lo.x), fabsf(hi.x)),
                                 fmaxf(fabsf(lo.y), fabsf(hi.y)),
                                 fmaxf(fabsf(lo.z), fabsf(hi.z))};
            const float prev = data.dat_body_motion ? data.dat_body_motion[at] : 0.0f;
            return fmaxf(prev, sqrtf(data.body_linear_velocity[at].LengthSq()) +
                               sqrtf(data.body_angular_velocity[at].LengthSq() * ext.LengthSq()));
        };
        r_query = fmaxf(query_margin, collision::ContactQueryRadius(
            collision::ContactMotionRadius(2.0f * separation, p.dt, speed(a), speed(b),
                                           kContactQueryRelaxation),
            p.query_reach > 0.0f ? p.query_reach : collision::kContactQueryReachMin));
    }
    out_law = law;
    out_r_query = r_query;
    out_depth_offset = (law != nk::kContactLawCompliant) ? separation : 0.0f;
}

// Continuous Primitive-vs-FineSDF warp handler (Sphere, Capsule, Box, Cylinder, Plane).
__device__ FineContactCand EvalPrimitiveVsFineSdfLane(
    uint32_t lane,
    const PrimShapeDev& prim_shape, const math::Transform& prim_xf,
    const fsdf::FineSdfGridView& grid, const math::Transform& sdf_xf,
    bool prim_is_a, float r_query, float depth_offset) {
    FineContactCand cand{};
    const float h = grid.header.voxel_size;
    const math::Vec3 px_local = SdfInverseTransformPoint(sdf_xf, prim_xf.position);
    const math::Vec3 ax_x = SdfInverseTransformPoint(sdf_xf, prim_xf.position + SdfRotate(prim_xf.rotation, {1, 0, 0})) - px_local;
    const math::Vec3 ax_y = SdfInverseTransformPoint(sdf_xf, prim_xf.position + SdfRotate(prim_xf.rotation, {0, 1, 0})) - px_local;
    const math::Vec3 ax_z = SdfInverseTransformPoint(sdf_xf, prim_xf.position + SdfRotate(prim_xf.rotation, {0, 0, 1})) - px_local;

    auto emit = [&](const math::Vec3& prim_pt_local, const fsdf::FineSdfSample& s,
                    float prim_radius, uint32_t prim_feat, uint64_t seq) {
        if (!s.valid || !isfinite(s.phi)) return;
        const float phi_geom = s.phi - prim_radius;
        if (phi_geom > r_query) return;
        const math::Vec3 n_loc = fsdf::FineSdfResolveNormal(grid, prim_pt_local, s.grad);
        const math::Vec3 w_sdf_loc = prim_pt_local - n_loc * s.phi;
        const math::Vec3 w_prim_loc = prim_pt_local - n_loc * prim_radius;
        const math::Vec3 w_sdf = SdfTransformPoint(sdf_xf, w_sdf_loc);
        const math::Vec3 w_prim = SdfTransformPoint(sdf_xf, w_prim_loc);
        const math::Vec3 n_world = NormalizeSafe(SdfRotate(sdf_xf.rotation, n_loc), {0, 0, 1});
        const uint32_t sdf_feat = fsdf::FineSdfMakePatchFeature(s.brick_linear_idx, n_loc);
        cand.point = (w_prim + w_sdf) * 0.5f;
        cand.normal = prim_is_a ? n_world : (n_world * -1.0f);
        cand.witness_a = prim_is_a ? w_prim : w_sdf;
        cand.witness_b = prim_is_a ? w_sdf : w_prim;
        cand.depth = -phi_geom + depth_offset;
        cand.feature_a = prim_is_a ? prim_feat : sdf_feat;
        cand.feature_b = prim_is_a ? sdf_feat : prim_feat;
        cand.sequence = seq;
        cand.valid = true;
    };

    if (prim_shape.kind == collision::kShapeSphere) {
        if (lane == 0u) {
            const float r = prim_shape.params[0];
            const auto s = fsdf::FineSdfEvalC2<false>(grid, px_local);
            emit(px_local, s, r, 0x10000000u, 0ull);
        }
        return cand;
    }

    if (prim_shape.kind == collision::kShapeCapsule) {
        const float r = prim_shape.params[0];
        const float hh = prim_shape.params[1];
        const math::Vec3 p0 = px_local - ax_z * hh;
        const math::Vec3 seg = ax_z * (2.0f * hh);
        const float seg_len = sqrtf(seg.LengthSq());
        float t = (lane < 16u) ? (static_cast<float>(lane) / 15.0f) : 0.0f;
        float f_val = FLT_MAX;
        if (lane < 16u) {
            f_val = fsdf::FineSdfEvalC2<false>(grid, p0 + seg * t).phi;
        }
        const float f_prev = __shfl_up_sync(~0u, f_val, 1);
        const float f_next = __shfl_down_sync(~0u, f_val, 1);
        const bool active = lane < 16u &&
                            (lane == 0u || lane == 15u || (f_val <= f_prev && f_val <= f_next));
        if (active) {
            for (int iter = 0; iter < 4; ++iter) {
                const auto s = fsdf::FineSdfEvalC2<true>(grid, p0 + seg * t);
                if (!s.valid || seg_len < 1.0e-7f) break;
                const float g1 = s.grad.Dot(seg);
                const float h1 = seg.Dot(s.hessian.Multiply(seg));
                const float denom = fmaxf(h1, seg_len / fmaxf(h, 1.0e-5f));
                float dt_step = -g1 / denom;
                const float max_dt = h / seg_len;
                dt_step = fmaxf(-max_dt, fminf(max_dt, dt_step));
                const float t_try = fmaxf(0.0f, fminf(1.0f, t + dt_step));
                const float f_try = fsdf::FineSdfEvalC2<false>(grid, p0 + seg * t_try).phi;
                if (f_try <= s.phi) t = t_try;
                else {
                    const float t_half = fmaxf(0.0f, fminf(1.0f, t + 0.5f * dt_step));
                    if (fsdf::FineSdfEvalC2<false>(grid, p0 + seg * t_half).phi <= s.phi) t = t_half;
                }
            }
            const math::Vec3 q = p0 + seg * t;
            const auto s = fsdf::FineSdfEvalC2<false>(grid, q);
            emit(q, s, r, 0x11000000u | lane, uint64_t{1u} << 48u | lane);
        }
        return cand;
    }

    if (prim_shape.kind == collision::kShapeBox) {
        const float ex = prim_shape.params[0];
        const float ey = prim_shape.params[1];
        const float ez = prim_shape.params[2];
        if (lane < 8u) {
            const float sx = (lane & 1u) ? ex : -ex;
            const float sy = (lane & 2u) ? ey : -ey;
            const float sz = (lane & 4u) ? ez : -ez;
            const math::Vec3 q = px_local + ax_x * sx + ax_y * sy + ax_z * sz;
            const auto s = fsdf::FineSdfEvalC2<false>(grid, q);
            emit(q, s, 0.0f, 0x12000000u | lane, uint64_t{2u} << 48u | lane);
        } else if (lane < 20u) {
            // 12 edges: 4 parallel to X, 4 to Y, 4 to Z.
            const uint32_t e = lane - 8u;
            const uint32_t axis = e >> 2u;
            const float s0 = (e & 1u) ? 1.0f : -1.0f;
            const float s1 = (e & 2u) ? 1.0f : -1.0f;
            math::Vec3 base = px_local;
            math::Vec3 dir{};
            float half_len = 0.0f;
            if (axis == 0u) { base = base + ax_y * (s0 * ey) + ax_z * (s1 * ez); dir = ax_x; half_len = ex; }
            else if (axis == 1u) { base = base + ax_x * (s0 * ex) + ax_z * (s1 * ez); dir = ax_y; half_len = ey; }
            else { base = base + ax_x * (s0 * ex) + ax_y * (s1 * ey); dir = ax_z; half_len = ez; }
            float u = 0.0f;
            for (int iter = 0; iter < 4; ++iter) {
                const auto s = fsdf::FineSdfEvalC2<true>(grid, base + dir * u);
                if (!s.valid) break;
                const float g1 = s.grad.Dot(dir);
                const float h1 = fmaxf(dir.Dot(s.hessian.Multiply(dir)), 1.0f / fmaxf(h, 1.0e-5f));
                const float du = fmaxf(-h, fminf(h, -g1 / h1));
                const float u_try = fmaxf(-half_len, fminf(half_len, u + du));
                if (fsdf::FineSdfEvalC2<false>(grid, base + dir * u_try).phi <= s.phi) u = u_try;
            }
            const math::Vec3 q = base + dir * u;
            emit(q, fsdf::FineSdfEvalC2<false>(grid, q), 0.0f,
                 0x12000100u | e, uint64_t{2u} << 48u | lane);
        } else {
            // Lanes 20..25 = 6 face centers; lanes 26..31 = 6 offset face seeds.
            const uint32_t f = (lane - 20u) % 6u;
            const bool shifted = lane >= 26u;
            const uint32_t axis = f >> 1u;
            const float sign = (f & 1u) ? 1.0f : -1.0f;
            math::Vec3 base = px_local;
            math::Vec3 tu{}, tv{};
            float eu = 0.0f, ev = 0.0f;
            if (axis == 0u) { base = base + ax_x * (sign * ex); tu = ax_y; tv = ax_z; eu = ey; ev = ez; }
            else if (axis == 1u) { base = base + ax_y * (sign * ey); tu = ax_x; tv = ax_z; eu = ex; ev = ez; }
            else { base = base + ax_z * (sign * ez); tu = ax_x; tv = ax_y; eu = ex; ev = ey; }
            float u = shifted ? (0.5f * eu) : 0.0f;
            float v = shifted ? (-0.5f * ev) : 0.0f;
            const float reg = 1.0f / fmaxf(h, 1.0e-5f);
            for (int iter = 0; iter < 4; ++iter) {
                const auto s = fsdf::FineSdfEvalC2<true>(grid, base + tu * u + tv * v);
                if (!s.valid) break;
                const float gu = s.grad.Dot(tu);
                const float gv = s.grad.Dot(tv);
                const math::Vec3 htu = s.hessian.Multiply(tu);
                const math::Vec3 htv = s.hessian.Multiply(tv);
                const float a00 = fmaxf(tu.Dot(htu), 0.0f) + reg;
                const float a11 = fmaxf(tv.Dot(htv), 0.0f) + reg;
                const float a01 = tu.Dot(htv);
                const float det = fmaxf(a00 * a11 - a01 * a01, 1.0e-12f);
                float du = -(a11 * gu - a01 * gv) / det;
                float dv = -(-a01 * gu + a00 * gv) / det;
                const float step = sqrtf(du * du + dv * dv);
                if (step > h) { const float sc = h / step; du *= sc; dv *= sc; }
                const float u_try = fmaxf(-eu, fminf(eu, u + du));
                const float v_try = fmaxf(-ev, fminf(ev, v + dv));
                if (fsdf::FineSdfEvalC2<false>(grid, base + tu * u_try + tv * v_try).phi <= s.phi) {
                    u = u_try; v = v_try;
                }
            }
            const math::Vec3 q = base + tu * u + tv * v;
            emit(q, fsdf::FineSdfEvalC2<false>(grid, q), 0.0f,
                 0x12000200u | f, uint64_t{2u} << 48u | lane);
        }
        return cand;
    }

    if (prim_shape.kind == collision::kShapeCylinder) {
        const float r = prim_shape.params[0];
        const float hh = prim_shape.params[1];
        const float reg = 1.0f / fmaxf(h, 1.0e-5f);
        if (lane < 16u) {
            const float z = (lane < 8u) ? hh : -hh;
            float theta = kTwoPi * static_cast<float>(lane & 7u) / 8.0f;
            for (int iter = 0; iter < 4; ++iter) {
                const float ct = cosf(theta), st = sinf(theta);
                const math::Vec3 q = px_local + ax_x * (r * ct) + ax_y * (r * st) + ax_z * z;
                const auto s = fsdf::FineSdfEvalC2<true>(grid, q);
                if (!s.valid) break;
                const math::Vec3 t_dir = ax_x * (-r * st) + ax_y * (r * ct);
                const float g1 = s.grad.Dot(t_dir);
                const float h1 = fmaxf(t_dir.Dot(s.hessian.Multiply(t_dir)),
                                       fmaxf(r * r, 1.0e-6f) * reg);
                const float dth = fmaxf(-0.35f, fminf(0.35f, -g1 / h1));
                const float th_try = theta + dth;
                const math::Vec3 q_try = px_local + ax_x * (r * cosf(th_try)) +
                                         ax_y * (r * sinf(th_try)) + ax_z * z;
                if (fsdf::FineSdfEvalC2<false>(grid, q_try).phi <= s.phi) theta = th_try;
            }
            const math::Vec3 q = px_local + ax_x * (r * cosf(theta)) +
                                 ax_y * (r * sinf(theta)) + ax_z * z;
            emit(q, fsdf::FineSdfEvalC2<false>(grid, q), 0.0f,
                 0x13000000u | lane, uint64_t{3u} << 48u | lane);
        } else if (lane < 24u) {
            float theta = kTwoPi * static_cast<float>(lane - 16u) / 8.0f;
            float z = 0.0f;
            for (int iter = 0; iter < 4; ++iter) {
                const float ct = cosf(theta), st = sinf(theta);
                const math::Vec3 q = px_local + ax_x * (r * ct) + ax_y * (r * st) + ax_z * z;
                const auto s = fsdf::FineSdfEvalC2<true>(grid, q);
                if (!s.valid) break;
                const math::Vec3 t_th = ax_x * (-r * st) + ax_y * (r * ct);
                const float g_th = s.grad.Dot(t_th);
                const float g_z = s.grad.Dot(ax_z);
                const float dth = fmaxf(-0.35f, fminf(0.35f, -g_th / fmaxf(t_th.Dot(s.hessian.Multiply(t_th)), fmaxf(r * r, 1.0e-6f) * reg)));
                const float dz = fmaxf(-h, fminf(h, -g_z / fmaxf(ax_z.Dot(s.hessian.Multiply(ax_z)), reg)));
                const float th_try = theta + dth;
                const float z_try = fmaxf(-hh, fminf(hh, z + dz));
                const math::Vec3 q_try = px_local + ax_x * (r * cosf(th_try)) +
                                         ax_y * (r * sinf(th_try)) + ax_z * z_try;
                if (fsdf::FineSdfEvalC2<false>(grid, q_try).phi <= s.phi) { theta = th_try; z = z_try; }
            }
            const math::Vec3 q = px_local + ax_x * (r * cosf(theta)) +
                                 ax_y * (r * sinf(theta)) + ax_z * z;
            emit(q, fsdf::FineSdfEvalC2<false>(grid, q), 0.0f,
                 0x13000100u | (lane - 16u), uint64_t{3u} << 48u | lane);
        } else {
            const uint32_t cap_idx = lane - 24u;
            const float z = (cap_idx < 4u) ? hh : -hh;
            const uint32_t sub = cap_idx & 3u;
            float u = (sub == 0u) ? 0.0f : (0.5f * r * cosf(kTwoPi * static_cast<float>(sub - 1u) / 3.0f));
            float v = (sub == 0u) ? 0.0f : (0.5f * r * sinf(kTwoPi * static_cast<float>(sub - 1u) / 3.0f));
            const math::Vec3 base = px_local + ax_z * z;
            for (int iter = 0; iter < 4; ++iter) {
                const auto s = fsdf::FineSdfEvalC2<true>(grid, base + ax_x * u + ax_y * v);
                if (!s.valid) break;
                const float gu = s.grad.Dot(ax_x);
                const float gv = s.grad.Dot(ax_y);
                float du = fmaxf(-h, fminf(h, -gu / fmaxf(ax_x.Dot(s.hessian.Multiply(ax_x)), reg)));
                float dv = fmaxf(-h, fminf(h, -gv / fmaxf(ax_y.Dot(s.hessian.Multiply(ax_y)), reg)));
                float u_try = u + du, v_try = v + dv;
                const float rad = sqrtf(u_try * u_try + v_try * v_try);
                if (rad > r && rad > 1.0e-7f) { u_try *= r / rad; v_try *= r / rad; }
                if (fsdf::FineSdfEvalC2<false>(grid, base + ax_x * u_try + ax_y * v_try).phi <= s.phi) {
                    u = u_try; v = v_try;
                }
            }
            const math::Vec3 q = base + ax_x * u + ax_y * v;
            emit(q, fsdf::FineSdfEvalC2<false>(grid, q), 0.0f,
                 0x13000200u | cap_idx, uint64_t{3u} << 48u | lane);
        }
        return cand;
    }

    if (prim_shape.kind == collision::kShapePlane) {
        // Plane normal is local +Z of prim_xf; search active surface bricks in parallel.
        const math::Vec3 plane_n_loc = NormalizeSafe(ax_z, {0, 0, 1});
        const uint32_t nx = grid.header.brick_dims[0];
        const uint32_t ny = grid.header.brick_dims[1];
        const uint32_t nz = grid.header.brick_dims[2];
        const uint32_t n_cells = nx * ny * nz;
        const float bw = static_cast<float>(fsdf::kFineSdfBrickEdge) * h;
        float best_h = FLT_MAX;
        math::Vec3 best_q{};
        uint32_t best_cell = ~0u;
        for (uint32_t c = lane; c < n_cells; c += kWarpSize) {
            if (!fsdf::FineSdfOccupancyL0Bit(grid, c)) continue;
            const uint32_t bx = c % nx;
            const uint32_t by = (c / nx) % ny;
            const uint32_t bz = c / (nx * ny);
            const math::Vec3 center{
                grid.header.origin[0] + (static_cast<float>(bx) + 0.5f) * bw,
                grid.header.origin[1] + (static_cast<float>(by) + 0.5f) * bw,
                grid.header.origin[2] + (static_cast<float>(bz) + 0.5f) * bw};
            const auto s = fsdf::FineSdfEvalC2<false>(grid, center);
            const math::Vec3 n_loc = fsdf::FineSdfResolveNormal(grid, center, s.grad);
            const math::Vec3 surf = center - n_loc * s.phi;
            const float ht = (surf - px_local).Dot(plane_n_loc);
            if (ht < best_h) {
                best_h = ht;
                best_q = surf;
                best_cell = c;
            }
        }
        if (best_cell != ~0u && best_h <= r_query) {
            const math::Vec3 w_sdf = SdfTransformPoint(sdf_xf, best_q);
            const math::Vec3 n_plane_w = NormalizeSafe(SdfRotate(prim_xf.rotation, {0, 0, 1}), {0, 0, 1});
            const math::Vec3 w_plane = w_sdf - n_plane_w * best_h;
            const uint32_t sdf_feat = fsdf::FineSdfMakePatchFeature(best_cell, plane_n_loc * -1.0f);
            cand.point = (w_sdf + w_plane) * 0.5f;
            cand.normal = prim_is_a ? (n_plane_w * -1.0f) : n_plane_w;
            cand.witness_a = prim_is_a ? w_plane : w_sdf;
            cand.witness_b = prim_is_a ? w_sdf : w_plane;
            cand.depth = -best_h + depth_offset;
            cand.feature_a = prim_is_a ? 0x14000000u : sdf_feat;
            cand.feature_b = prim_is_a ? sdf_feat : 0x14000000u;
            cand.sequence = (uint64_t{4u} << 48u) | best_cell;
            cand.valid = true;
        }
    }
    return cand;
}

// Compute tight world-space overlap AABB of two Fine-SDF local domains.
__device__ bool ComputeFineSdfOverlapWorldAabb(const fsdf::FineSdfGridView& ga,
                                               const math::Transform& xfa,
                                               const fsdf::FineSdfGridView& gb,
                                               const math::Transform& xfb,
                                               float expand,
                                               math::Vec3& out_lo,
                                               math::Vec3& out_hi) {
    auto world_aabb = [](const fsdf::FineSdfGridView& g, const math::Transform& xf,
                         math::Vec3& lo, math::Vec3& hi) {
        const float sx = static_cast<float>(g.header.brick_dims[0] * fsdf::kFineSdfBrickEdge) * g.header.voxel_size;
        const float sy = static_cast<float>(g.header.brick_dims[1] * fsdf::kFineSdfBrickEdge) * g.header.voxel_size;
        const float sz = static_cast<float>(g.header.brick_dims[2] * fsdf::kFineSdfBrickEdge) * g.header.voxel_size;
        const math::Vec3 o{g.header.origin[0], g.header.origin[1], g.header.origin[2]};
        lo = {FLT_MAX, FLT_MAX, FLT_MAX};
        hi = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        for (int c = 0; c < 8; ++c) {
            const math::Vec3 corner{o.x + ((c & 1) ? sx : 0.0f),
                                    o.y + ((c & 2) ? sy : 0.0f),
                                    o.z + ((c & 4) ? sz : 0.0f)};
            const math::Vec3 w = SdfTransformPoint(xf, corner);
            lo.x = fminf(lo.x, w.x); lo.y = fminf(lo.y, w.y); lo.z = fminf(lo.z, w.z);
            hi.x = fmaxf(hi.x, w.x); hi.y = fmaxf(hi.y, w.y); hi.z = fmaxf(hi.z, w.z);
        }
    };
    math::Vec3 loa, hia, lob, hib;
    world_aabb(ga, xfa, loa, hia);
    world_aabb(gb, xfb, lob, hib);
    out_lo = {fmaxf(loa.x, lob.x) - expand, fmaxf(loa.y, lob.y) - expand, fmaxf(loa.z, lob.z) - expand};
    out_hi = {fminf(hia.x, hib.x) + expand, fminf(hia.y, hib.y) + expand, fminf(hia.z, hib.z) + expand};
    return out_lo.x <= out_hi.x && out_lo.y <= out_hi.y && out_lo.z <= out_hi.z;
}

// Symmetric FineSDF-vs-FineSDF via L1/L0 occupancy seeding + 32-seed warp Levenberg-Marquardt.
__device__ FineContactCand EvalFineSdfVsFineSdfLane(
    uint32_t lane,
    const fsdf::FineSdfGridView& ga, const math::Transform& xfa,
    const fsdf::FineSdfGridView& gb, const math::Transform& xfb,
    float r_query, float depth_offset) {
    FineContactCand cand{};
    math::Vec3 ov_lo{}, ov_hi{};
    if (!ComputeFineSdfOverlapWorldAabb(ga, xfa, gb, xfb, r_query, ov_lo, ov_hi)) return cand;

    const bool seed_from_a = ga.aux.brick_count <= gb.aux.brick_count;
    const fsdf::FineSdfGridView& g_seed = seed_from_a ? ga : gb;
    const math::Transform& xf_seed = seed_from_a ? xfa : xfb;
    const fsdf::FineSdfGridView& g_other = seed_from_a ? gb : ga;
    const math::Transform& xf_other = seed_from_a ? xfb : xfa;

    // Project world overlap AABB into seeder local brick bounds.
    math::Vec3 sl_lo{FLT_MAX, FLT_MAX, FLT_MAX}, sl_hi{-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (int c = 0; c < 8; ++c) {
        const math::Vec3 w{(c & 1) ? ov_hi.x : ov_lo.x,
                           (c & 2) ? ov_hi.y : ov_lo.y,
                           (c & 4) ? ov_hi.z : ov_lo.z};
        const math::Vec3 loc = SdfInverseTransformPoint(xf_seed, w);
        sl_lo.x = fminf(sl_lo.x, loc.x); sl_lo.y = fminf(sl_lo.y, loc.y); sl_lo.z = fminf(sl_lo.z, loc.z);
        sl_hi.x = fmaxf(sl_hi.x, loc.x); sl_hi.y = fmaxf(sl_hi.y, loc.y); sl_hi.z = fmaxf(sl_hi.z, loc.z);
    }
    const float h_seed = g_seed.header.voxel_size;
    const float bw_seed = static_cast<float>(fsdf::kFineSdfBrickEdge) * h_seed;
    const float inv_bw = 1.0f / bw_seed;
    const int32_t bx0 = max(0, fsdf::FineSdfFloorInt((sl_lo.x - g_seed.header.origin[0]) * inv_bw));
    const int32_t by0 = max(0, fsdf::FineSdfFloorInt((sl_lo.y - g_seed.header.origin[1]) * inv_bw));
    const int32_t bz0 = max(0, fsdf::FineSdfFloorInt((sl_lo.z - g_seed.header.origin[2]) * inv_bw));
    const int32_t bx1 = min(static_cast<int32_t>(g_seed.header.brick_dims[0]) - 1,
                            fsdf::FineSdfFloorInt((sl_hi.x - g_seed.header.origin[0]) * inv_bw));
    const int32_t by1 = min(static_cast<int32_t>(g_seed.header.brick_dims[1]) - 1,
                            fsdf::FineSdfFloorInt((sl_hi.y - g_seed.header.origin[1]) * inv_bw));
    const int32_t bz1 = min(static_cast<int32_t>(g_seed.header.brick_dims[2]) - 1,
                            fsdf::FineSdfFloorInt((sl_hi.z - g_seed.header.origin[2]) * inv_bw));

    const float r_l1 = 0.5f * 1.7320508f * (4.0f * bw_seed);
    const float r_brick = 0.5f * 1.7320508f * bw_seed;
    const float h_other = g_other.header.voxel_size;

    bool has_seed = false;
    float best_seed_score = FLT_MAX;
    math::Vec3 seed_world{};
    uint32_t seed_key = ~0u;

    if (bx0 <= bx1 && by0 <= by1 && bz0 <= bz1) {
        const uint32_t sx0 = static_cast<uint32_t>(bx0) >> 2u;
        const uint32_t sy0 = static_cast<uint32_t>(by0) >> 2u;
        const uint32_t sz0 = static_cast<uint32_t>(bz0) >> 2u;
        const uint32_t sx1 = static_cast<uint32_t>(bx1) >> 2u;
        const uint32_t sy1 = static_cast<uint32_t>(by1) >> 2u;
        const uint32_t sz1 = static_cast<uint32_t>(bz1) >> 2u;

        // Scan L1 superblocks; each lane cooperatively tests 2 of the 64 bricks per superblock.
        for (uint32_t sz = sz0; sz <= sz1; ++sz) {
            for (uint32_t sy = sy0; sy <= sy1; ++sy) {
                for (uint32_t sx = sx0; sx <= sx1; ++sx) {
                    if (!fsdf::FineSdfOccupancyL1Bit(g_seed, sx, sy, sz)) continue;
                    const math::Vec3 c_l1_loc{
                        g_seed.header.origin[0] + (static_cast<float>(sx * 4u) + 2.0f) * bw_seed,
                        g_seed.header.origin[1] + (static_cast<float>(sy * 4u) + 2.0f) * bw_seed,
                        g_seed.header.origin[2] + (static_cast<float>(sz * 4u) + 2.0f) * bw_seed};
                    const math::Vec3 c_l1_other =
                        SdfInverseTransformPoint(xf_other, SdfTransformPoint(xf_seed, c_l1_loc));
                    if (fsdf::FineSdfEvalFast(g_other, c_l1_other) > r_l1 + r_query + h_other) {
                        continue;
                    }
                    for (uint32_t half = 0u; half < 2u; ++half) {
                        const uint32_t local_b = lane + half * kWarpSize;
                        const uint32_t bx = sx * 4u + (local_b & 3u);
                        const uint32_t by = sy * 4u + ((local_b >> 2u) & 3u);
                        const uint32_t bz = sz * 4u + ((local_b >> 4u) & 3u);
                        if (bx >= g_seed.header.brick_dims[0] ||
                            by >= g_seed.header.brick_dims[1] ||
                            bz >= g_seed.header.brick_dims[2]) continue;
                        const uint32_t cidx = fsdf::FineSdfCoarseCellIndex(g_seed.header, bx, by, bz);
                        if (!fsdf::FineSdfOccupancyL0Bit(g_seed, cidx)) continue;
                        const uint32_t cell = __ldg(g_seed.coarse_cells + cidx);
                        if (fsdf::FineSdfIsEmptyCell(cell)) continue;
                        const uint32_t bid = fsdf::FineSdfBrickId(cell);
                        float phi_s_mid = 0.0f;
                        if (g_seed.brick_bounds) {
                            const fsdf::FineSdfBrickBounds bb = g_seed.brick_bounds[bid];
                            const float pmin = static_cast<float>(bb.phi_min_q) * g_seed.header.phi_scale;
                            const float pmax = static_cast<float>(bb.phi_max_q) * g_seed.header.phi_scale;
                            if (pmin > r_query || pmax < -4.0f * h_seed) continue;
                            phi_s_mid = 0.5f * (pmin + pmax);
                        }
                        const math::Vec3 c_loc{
                            g_seed.header.origin[0] + (static_cast<float>(bx) + 0.5f) * bw_seed,
                            g_seed.header.origin[1] + (static_cast<float>(by) + 0.5f) * bw_seed,
                            g_seed.header.origin[2] + (static_cast<float>(bz) + 0.5f) * bw_seed};
                        const math::Vec3 c_world = SdfTransformPoint(xf_seed, c_loc);
                        const float phi_o = fsdf::FineSdfEvalFast(
                            g_other, SdfInverseTransformPoint(xf_other, c_world));
                        if (phi_o > r_brick + r_query + h_other) continue;
                        const float score = phi_s_mid + phi_o;
                        if (!has_seed || score < best_seed_score ||
                            (score == best_seed_score && cidx < seed_key)) {
                            has_seed = true;
                            best_seed_score = score;
                            seed_world = c_world;
                            seed_key = cidx;
                        }
                    }
                }
            }
        }
    }

    // Deterministic overlap lattice fallback covers deep-interior recovery and sparse overlaps.
    if (!has_seed) {
        if (lane < 27u) {
            const float fx = 0.2f + 0.3f * static_cast<float>(lane % 3u);
            const float fy = 0.2f + 0.3f * static_cast<float>((lane / 3u) % 3u);
            const float fz = 0.2f + 0.3f * static_cast<float>(lane / 9u);
            seed_world = {ov_lo.x + (ov_hi.x - ov_lo.x) * fx,
                          ov_lo.y + (ov_hi.y - ov_lo.y) * fy,
                          ov_lo.z + (ov_hi.z - ov_lo.z) * fz};
        } else {
            const math::Vec3 mid = (ov_lo + ov_hi) * 0.5f;
            const math::Vec3 ext = (ov_hi - ov_lo) * 0.25f;
            const uint32_t k = lane - 27u;
            seed_world = mid + math::Vec3{k == 1u ? ext.x : (k == 2u ? -ext.x : 0.0f),
                                          k == 3u ? ext.y : (k == 4u ? -ext.y : 0.0f), 0.0f};
        }
        has_seed = true;
        seed_key = 0x80000000u | lane;
    }

    // Run 32-seed warp Levenberg-Marquardt on the surface-balanced summed SDF objective.
    const float h_min = fminf(ga.header.voxel_size, gb.header.voxel_size);
    const float mu_bal = 1.0f / fmaxf(h_min, 1.0e-5f);
    const float lambda_lm = 0.5f * mu_bal;

    auto eval_objective = [&](const math::Vec3& x) -> float {
        const auto sa = fsdf::FineSdfEvalC2<false>(ga, SdfInverseTransformPoint(xfa, x));
        const auto sb = fsdf::FineSdfEvalC2<false>(gb, SdfInverseTransformPoint(xfb, x));
        const float diff = sa.phi - sb.phi;
        return sa.phi + sb.phi + 0.5f * mu_bal * diff * diff;
    };

    math::Vec3 x = seed_world;
    for (int iter = 0; iter < 6; ++iter) {
        const math::Vec3 pa_loc = SdfInverseTransformPoint(xfa, x);
        const math::Vec3 pb_loc = SdfInverseTransformPoint(xfb, x);
        const auto sa = fsdf::FineSdfEvalC2<true>(ga, pa_loc);
        const auto sb = fsdf::FineSdfEvalC2<true>(gb, pb_loc);
        if (!sa.valid || !sb.valid) break;

        const math::Vec3 ga_w = SdfRotate(xfa.rotation, sa.grad);
        const math::Vec3 gb_w = SdfRotate(xfb.rotation, sb.grad);
        const float diff = sa.phi - sb.phi;
        const math::Vec3 gdiff = ga_w - gb_w;
        const math::Vec3 grad = ga_w + gb_w + gdiff * (mu_bal * diff);

        const math::SymmetricMat3 Ha = RotateSymMat3(xfa.rotation, sa.hessian);
        const math::SymmetricMat3 Hb = RotateSymMat3(xfb.rotation, sb.hessian);
        const math::SymmetricMat3 H0{
            Ha.xx + Hb.xx, Ha.yy + Hb.yy, Ha.zz + Hb.zz,
            Ha.xy + Hb.xy, Ha.xz + Hb.xz, Ha.yz + Hb.yz};
        const float g0 = fabsf(H0.xy) + fabsf(H0.xz) - H0.xx;
        const float g1 = fabsf(H0.xy) + fabsf(H0.yz) - H0.yy;
        const float g2 = fabsf(H0.xz) + fabsf(H0.yz) - H0.zz;
        const float shift = fmaxf(0.0f, fmaxf(g0, fmaxf(g1, g2))) + lambda_lm;
        const math::SymmetricMat3 H{
            H0.xx + shift + mu_bal * gdiff.x * gdiff.x,
            H0.yy + shift + mu_bal * gdiff.y * gdiff.y,
            H0.zz + shift + mu_bal * gdiff.z * gdiff.z,
            H0.xy + mu_bal * gdiff.x * gdiff.y,
            H0.xz + mu_bal * gdiff.x * gdiff.z,
            H0.yz + mu_bal * gdiff.y * gdiff.z};

        math::Vec3 dx = SolveSpd3x3(H, grad);
        const float max_step = (sa.in_fine_band && sb.in_fine_band) ? h_min : (4.0f * h_min);
        const float step_len = sqrtf(dx.LengthSq());
        if (step_len > max_step && step_len > 1.0e-12f) dx = dx * (max_step / step_len);

        const float f0 = sa.phi + sb.phi + 0.5f * mu_bal * diff * diff;
        float alpha = 1.0f;
        for (int bt = 0; bt < 3; ++bt) {
            const math::Vec3 x_try = x + dx * alpha;
            if (eval_objective(x_try) <= f0) {
                x = x_try;
                break;
            }
            alpha *= 0.5f;
        }
    }

    const math::Vec3 pa_loc = SdfInverseTransformPoint(xfa, x);
    const math::Vec3 pb_loc = SdfInverseTransformPoint(xfb, x);
    const auto sa = fsdf::FineSdfEvalC2<false>(ga, pa_loc);
    const auto sb = fsdf::FineSdfEvalC2<false>(gb, pb_loc);
    if (!sa.valid || !sb.valid || !isfinite(sa.phi) || !isfinite(sb.phi)) return cand;

    const float phi_geom = sa.phi + sb.phi;
    if (phi_geom > r_query) return cand;

    const math::Vec3 na_loc = fsdf::FineSdfResolveNormal(ga, pa_loc, sa.grad);
    const math::Vec3 nb_loc = fsdf::FineSdfResolveNormal(gb, pb_loc, sb.grad);
    const math::Vec3 na_w = NormalizeSafe(SdfRotate(xfa.rotation, na_loc), {0, 0, -1});
    const math::Vec3 nb_w = NormalizeSafe(SdfRotate(xfb.rotation, nb_loc), {0, 0, 1});
    if (na_w.Dot(nb_w) >= 0.25f) return cand;

    const math::Vec3 n_sep = NormalizeSafe(nb_w - na_w, nb_w);
    const math::Vec3 wa = x - na_w * sa.phi;
    const math::Vec3 wb = x - nb_w * sb.phi;
    cand.point = (wa + wb) * 0.5f;
    cand.normal = n_sep;
    cand.witness_a = wa;
    cand.witness_b = wb;
    cand.depth = -phi_geom + depth_offset;
    cand.feature_a = fsdf::FineSdfMakePatchFeature(sa.brick_linear_idx, na_loc);
    cand.feature_b = fsdf::FineSdfMakePatchFeature(sb.brick_linear_idx, nb_loc);
    cand.sequence = (uint64_t{5u} << 48u) | seed_key;
    cand.valid = true;
    return cand;
}

// Warp-parallel mesh sample scan with 2-step tangential refinement against Fine-SDF.
__device__ FineContactCand EvalSamplesVsFineSdfLane(
    uint32_t lane,
    const float* samp_points, uint32_t soff, uint32_t scnt,
    const math::Transform& samp_xf,
    const fsdf::FineSdfGridView& grid, const math::Transform& sdf_xf,
    bool samp_is_a, float r_query, float depth_offset) {
    FineContactCand best{};
    const float h = grid.header.voxel_size;
    for (uint32_t s = lane; s < scnt; s += kWarpSize) {
        const size_t at = static_cast<size_t>(soff + s) * 3u;
        const math::Vec3 local{samp_points[at], samp_points[at + 1u], samp_points[at + 2u]};
        const math::Vec3 world = SdfTransformPoint(samp_xf, local);
        const math::Vec3 q = SdfInverseTransformPoint(sdf_xf, world);
        if (fsdf::FineSdfEvalFast(grid, q) > r_query + 0.5f * h) continue;
        const auto res = fsdf::FineSdfEvalC2<false>(grid, q);
        if (!res.valid || !isfinite(res.phi) || res.phi > r_query) continue;
        const float depth = -res.phi + depth_offset;
        if (!best.valid || depth > best.depth) {
            const math::Vec3 n_loc = fsdf::FineSdfResolveNormal(grid, q, res.grad);
            const math::Vec3 n_w = NormalizeSafe(SdfRotate(sdf_xf.rotation, n_loc), {0, 0, 1});
            const math::Vec3 w_sdf = SdfTransformPoint(sdf_xf, q - n_loc * res.phi);
            const uint32_t sdf_feat = fsdf::FineSdfMakePatchFeature(res.brick_linear_idx, n_loc);
            best.point = (world + w_sdf) * 0.5f;
            best.normal = samp_is_a ? n_w : (n_w * -1.0f);
            best.witness_a = samp_is_a ? world : w_sdf;
            best.witness_b = samp_is_a ? w_sdf : world;
            best.depth = depth;
            best.feature_a = samp_is_a ? s : sdf_feat;
            best.feature_b = samp_is_a ? sdf_feat : s;
            best.sequence = (uint64_t{6u} << 48u) | s;
            best.valid = true;
        }
    }
    return best;
}

__device__ __forceinline__ FineContactCand ShflCandidate(const FineContactCand& c, int src_lane) {
    FineContactCand out{};
    out.point.x = __shfl_sync(~0u, c.point.x, src_lane);
    out.point.y = __shfl_sync(~0u, c.point.y, src_lane);
    out.point.z = __shfl_sync(~0u, c.point.z, src_lane);
    out.normal.x = __shfl_sync(~0u, c.normal.x, src_lane);
    out.normal.y = __shfl_sync(~0u, c.normal.y, src_lane);
    out.normal.z = __shfl_sync(~0u, c.normal.z, src_lane);
    out.witness_a.x = __shfl_sync(~0u, c.witness_a.x, src_lane);
    out.witness_a.y = __shfl_sync(~0u, c.witness_a.y, src_lane);
    out.witness_a.z = __shfl_sync(~0u, c.witness_a.z, src_lane);
    out.witness_b.x = __shfl_sync(~0u, c.witness_b.x, src_lane);
    out.witness_b.y = __shfl_sync(~0u, c.witness_b.y, src_lane);
    out.witness_b.z = __shfl_sync(~0u, c.witness_b.z, src_lane);
    out.depth = __shfl_sync(~0u, c.depth, src_lane);
    out.feature_a = __shfl_sync(~0u, c.feature_a, src_lane);
    out.feature_b = __shfl_sync(~0u, c.feature_b, src_lane);
    out.sequence = __shfl_sync(~0u, c.sequence, src_lane);
    out.valid = __shfl_sync(~0u, c.valid ? 1 : 0, src_lane) != 0;
    return out;
}

// Warp-shuffle deterministic argmax of (valid, tier, score, -sequence).
__device__ int WarpArgMaxCand(uint32_t lane, bool valid, uint32_t tier, float score, uint64_t seq) {
    int best_lane = valid ? static_cast<int>(lane) : -1;
    uint32_t best_tier = tier;
    float best_score = score;
    uint64_t best_seq = seq;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const int o_lane = __shfl_xor_sync(~0u, best_lane, offset);
        const uint32_t o_tier = __shfl_xor_sync(~0u, best_tier, offset);
        const float o_score = __shfl_xor_sync(~0u, best_score, offset);
        const uint64_t o_seq = __shfl_xor_sync(~0u, best_seq, offset);
        bool take = false;
        if (o_lane >= 0) {
            if (best_lane < 0) take = true;
            else if (o_tier != best_tier) take = o_tier > best_tier;
            else if (o_score != best_score) take = o_score > best_score;
            else take = o_seq < best_seq;
        }
        if (take) {
            best_lane = o_lane;
            best_tier = o_tier;
            best_score = o_score;
            best_seq = o_seq;
        }
    }
    return best_lane;
}

__device__ void SolveFineSdfPairWarp(uint32_t gid,
                                     uint32_t lane,
                                     const ModelView& model,
                                     const DataView& data,
                                     const NarrowphaseSdfParams& p,
                                     const FineSdfTableView& fine_sdf) {
    const uint32_t env = gid / p.max_contacts_per_env;
    const uint32_t a = data.candidate_pairs[static_cast<size_t>(gid) * 2u + 0u];
    const uint32_t b = data.candidate_pairs[static_cast<size_t>(gid) * 2u + 1u];
    if (a >= p.bodies_per_env || b >= p.bodies_per_env) return;

    const PrimShapeDev sa = LoadPrimShape(model.shape_table, a);
    const PrimShapeDev sb = LoadPrimShape(model.shape_table, b);
    const math::Transform xfa = data.body_pose[env * p.bodies_per_env + a];
    const math::Transform xfb = data.body_pose[env * p.bodies_per_env + b];

    fsdf::FineSdfGridView grid_a{}, grid_b{};
    const bool has_a = LoadFineSdfGrid(fine_sdf, sa.sdf_grid, grid_a);
    const bool has_b = LoadFineSdfGrid(fine_sdf, sb.sdf_grid, grid_b);
    if (!has_a && !has_b) return;

    uint32_t law = nk::kContactLawSpeculative;
    float r_query = p.contact_margin;
    float depth_offset = p.contact_margin;
    ResolvePairLawAndQuery(model, data, p, env, a, b, sa, sb, law, r_query, depth_offset);

    float h_min = 0.001f;
    FineContactCand cand{};
    if (has_a && has_b) {
        h_min = fminf(grid_a.header.voxel_size, grid_b.header.voxel_size);
        cand = EvalFineSdfVsFineSdfLane(lane, grid_a, xfa, grid_b, xfb, r_query, depth_offset);
    } else if (has_b) {
        h_min = grid_b.header.voxel_size;
        if (sa.kind <= collision::kShapePlane || sa.kind == collision::kShapeCylinder) {
            cand = EvalPrimitiveVsFineSdfLane(lane, sa, xfa, grid_b, xfb, true, r_query, depth_offset);
        } else if (model.samp_points && model.samp_ranges) {
            const uint32_t soff = model.samp_ranges[a * 2u];
            const uint32_t scnt = model.samp_ranges[a * 2u + 1u];
            if (soff <= p.sample_point_count && scnt <= p.sample_point_count - soff) {
                cand = EvalSamplesVsFineSdfLane(lane, model.samp_points, soff, scnt,
                                                xfa, grid_b, xfb, true, r_query, depth_offset);
            }
        }
    } else {
        h_min = grid_a.header.voxel_size;
        if (sb.kind <= collision::kShapePlane || sb.kind == collision::kShapeCylinder) {
            cand = EvalPrimitiveVsFineSdfLane(lane, sb, xfb, grid_a, xfa, false, r_query, depth_offset);
        } else if (model.samp_points && model.samp_ranges) {
            const uint32_t soff = model.samp_ranges[b * 2u];
            const uint32_t scnt = model.samp_ranges[b * 2u + 1u];
            if (soff <= p.sample_point_count && scnt <= p.sample_point_count - soff) {
                cand = EvalSamplesVsFineSdfLane(lane, model.samp_points, soff, scnt,
                                                xfb, grid_a, xfa, false, r_query, depth_offset);
            }
        }
    }

    // Run deterministic depth-tiered area-maximizing 4-point warp-shuffle reduction.
    const uint32_t kk = min(static_cast<uint32_t>(p.max_contacts_per_pair), kMaxPts);
    const float dup_sq = (0.5f * h_min) * (0.5f * h_min);
    FineContactCand chosen[kMaxPts];
    uint32_t kept = 0u;
    bool eligible = cand.valid && isfinite(cand.depth);

    for (uint32_t slot = 0u; slot < kk; ++slot) {
        if (eligible && slot > 0u) {
            for (uint32_t j = 0u; j < slot; ++j) {
                const float d2 = (cand.point - chosen[j].point).LengthSq();
                if (d2 <= dup_sq && cand.normal.Dot(chosen[j].normal) > 0.95f) {
                    eligible = false;
                    break;
                }
            }
        }
        const uint32_t tier = (cand.depth > 0.0f) ? 1u : 0u;
        float score = -FLT_MAX;
        if (eligible) {
            if (slot == 0u) {
                score = cand.depth;
            } else if (slot == 1u) {
                if (chosen[0].depth > 0.0f && cand.depth < fminf(0.0f, chosen[0].depth - 4.0f * h_min)) {
                    score = -1.0f;
                } else {
                    score = (cand.point - chosen[0].point).LengthSq();
                }
            } else if (slot == 2u) {
                const math::Vec3 e01 = chosen[1].point - chosen[0].point;
                const math::Vec3 e0c = cand.point - chosen[0].point;
                const float area_sq = e01.Cross(e0c).LengthSq();
                const float min_d2 = fminf((cand.point - chosen[0].point).LengthSq(),
                                           (cand.point - chosen[1].point).LengthSq());
                score = area_sq > 1.0e-12f ? area_sq : min_d2;
            } else {
                const math::Vec3 e01 = chosen[1].point - chosen[0].point;
                const math::Vec3 ref = e01.Cross(chosen[2].point - chosen[0].point);
                const math::Vec3 cur = e01.Cross(cand.point - chosen[0].point);
                const float tri_sq = cur.LengthSq();
                const float min_d2 = fminf(
                    fminf((cand.point - chosen[0].point).LengthSq(),
                          (cand.point - chosen[1].point).LengthSq()),
                    (cand.point - chosen[2].point).LengthSq());
                score = (ref.Dot(cur) < 0.0f && tri_sq > 1.0e-12f) ? (tri_sq + min_d2) : min_d2;
            }
        }
        const bool ok = eligible && (slot == 0u || score > 0.0f);
        const int winner = WarpArgMaxCand(lane, ok, tier, score, cand.sequence);
        if (winner < 0) break;
        chosen[slot] = ShflCandidate(cand, winner);
        if (static_cast<int>(lane) == winner) eligible = false;
        ++kept;
    }

    // Lane 0 canonically orders kept points by (feature_a, feature_b, sequence) and writes ucontact_*.
    if (lane == 0u) {
        for (uint32_t i = 1u; i < kept; ++i) {
            FineContactCand key = chosen[i];
            int j = static_cast<int>(i) - 1;
            while (j >= 0) {
                const auto& cur = chosen[j];
                const bool gt = (cur.feature_a != key.feature_a)
                    ? (cur.feature_a > key.feature_a)
                    : ((cur.feature_b != key.feature_b)
                           ? (cur.feature_b > key.feature_b)
                           : (cur.sequence > key.sequence));
                if (!gt) break;
                chosen[j + 1] = chosen[j];
                --j;
            }
            chosen[j + 1] = key;
        }

        data.ucontact_count[gid] = kept;
        if (data.ucontact_law) data.ucontact_law[gid] = law;
        for (uint32_t i = 0u; i < kept; ++i) {
            const size_t at = static_cast<size_t>(gid) * kMaxPts + i;
            const auto& c = chosen[i];
            data.ucontact_point[at] = c.point;
            data.ucontact_normal[at] = c.normal;
            data.ucontact_depth[at] = c.depth;
            if (data.ucontact_witness_a) data.ucontact_witness_a[at] = c.witness_a;
            if (data.ucontact_witness_b) data.ucontact_witness_b[at] = c.witness_b;
            data.ucontact_a[at] = a;
            data.ucontact_b[at] = b;
            data.ucontact_a_kind[at] = nk::kUContactSideBody;
            data.ucontact_b_kind[at] = nk::kUContactSideBody;
            data.ucontact_gen[at] = 1u;

            nk::CanonicalContactDescriptor desc;
            desc.a.handle = a;
            desc.b.handle = b;
            desc.local_point_a = PrimInverseTransformPoint(xfa, c.point);
            desc.local_point_b = PrimInverseTransformPoint(xfb, c.point);
            desc.normal = c.normal;
            desc.feature_a = c.feature_a;
            desc.feature_b = c.feature_b;
            desc.manifold_slot = i;
            const nk::ContactId id = nk::MakeContactId(desc);
            data.ucontact_id_pair[at] = id.pair;
            data.ucontact_id_feature[at] = id.feature;
        }
    }
}

// Persistent CUDA-Graph-safe warp dispatcher over device-compacted active Fine-SDF pairs.
__global__ void PairDrivenFineSdfKernel(ModelView model,
                                        DataView data,
                                        NarrowphaseSdfParams p,
                                        FineSdfTableView fine_sdf) {
    BeginProgrammaticKernel();
    const uint32_t total = data.sdf_pair_offsets[p.env_count];
    if (total == 0u) return;
    const uint32_t global_warp = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    const uint32_t total_warps = gridDim.x * (blockDim.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1u);
    for (uint32_t idx = global_warp; idx < total; idx += total_warps) {
        const uint32_t gid = data.sdf_active_pairs[idx];
        SolveFineSdfPairWarp(gid, lane, model, data, p, fine_sdf);
    }
}

}  // namespace

uint64_t SdfPairScanScratchBytes(uint32_t env_count) {
    if (env_count == 0u) return 0u;
    const uint64_t counts_bytes = AlignUpBytes((uint64_t{env_count} + 1u) * sizeof(uint32_t));
    size_t cub_bytes = 0u;
    cub::DeviceScan::ExclusiveSum(
        nullptr, cub_bytes,
        static_cast<const uint32_t*>(nullptr),
        static_cast<uint32_t*>(nullptr),
        static_cast<int>(env_count + 1u));
    return counts_bytes + AlignUpBytes(static_cast<uint64_t>(cub_bytes));
}

namespace nkops {

Status LaunchPairDrivenFineSdf(const ModelView& model,
                               const DataView& data,
                               const NarrowphaseSdfParams& p,
                               const FineSdfTableView& fine_sdf,
                               cudaStream_t stream) {
    if (p.fsdf_grid_count == 0u || p.env_count == 0u) return Status::Ok;
    const uint32_t pair_slots = std::min(p.max_contacts_per_env, p.rigid_slot_cap);
    if (pair_slots == 0u) return Status::Ok;
    if (!data.sdf_active_pairs || !data.sdf_pair_offsets || !data.sdf_pair_scan_scratch) {
        return Status::InvalidArgument;
    }

    const uint64_t counts_bytes = AlignUpBytes((uint64_t{p.env_count} + 1u) * sizeof(uint32_t));
    auto* env_counts = reinterpret_cast<uint32_t*>(data.sdf_pair_scan_scratch);
    void* cub_temp = data.sdf_pair_scan_scratch + counts_bytes;
    size_t cub_bytes = 0u;
    cub::DeviceScan::ExclusiveSum(
        nullptr, cub_bytes,
        env_counts, data.sdf_pair_offsets, static_cast<int>(p.env_count + 1u));

    const uint32_t env_blocks = (p.env_count + kWarpsPerBlock - 1u) / kWarpsPerBlock;
    LaunchCuda<true>(CountFineSdfPairsKernel, dim3(env_blocks), dim3(kBlockThreads), 0u, stream,
                     data.candidate_pairs, data.pair_count,
                     static_cast<const float*>(model.shape_table), model.mesh_contact_mode,
                     data.ucontact_count, p.env_count, p.bodies_per_env,
                     p.max_contacts_per_env, p.rigid_slot_cap, p.fsdf_grid_count, env_counts);

    if (cub::DeviceScan::ExclusiveSum(cub_temp, cub_bytes, env_counts, data.sdf_pair_offsets,
                                      static_cast<int>(p.env_count + 1u), stream) != cudaSuccess) {
        return Status::Failed;
    }

    LaunchCuda<true>(CompactFineSdfPairsKernel, dim3(env_blocks), dim3(kBlockThreads), 0u, stream,
                     data.candidate_pairs, data.pair_count,
                     static_cast<const float*>(model.shape_table), model.mesh_contact_mode,
                     data.ucontact_count, data.sdf_pair_offsets, p.env_count, p.bodies_per_env,
                     p.max_contacts_per_env, p.rigid_slot_cap, p.fsdf_grid_count,
                     data.sdf_active_pairs);

    const uint32_t max_pairs = p.env_count * pair_slots;
    const uint32_t pair_blocks = std::min(
        (max_pairs + kWarpsPerBlock - 1u) / kWarpsPerBlock, kPersistentGridCap);
    LaunchCuda<true>(PairDrivenFineSdfKernel, dim3(std::max(1u, pair_blocks)),
                     dim3(kBlockThreads), 0u, stream, model, data, p, fine_sdf);

    if (data.contact_count != nullptr) {
        LaunchCuda<true>(AccumulateFineSdfContactCountsKernel, dim3(env_blocks),
                         dim3(kBlockThreads), 0u, stream, data.sdf_pair_offsets,
                         data.sdf_active_pairs, data.ucontact_count, p.env_count,
                         data.contact_count);
    }
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::Failed;
}

}  // namespace nkops

}  // namespace nuka::phi
