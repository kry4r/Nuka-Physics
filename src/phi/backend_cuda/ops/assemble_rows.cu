// All contact providers assemble solved rows and mass response through one common contract.

#include <cuda_runtime.h>
#include "phi/backend_cuda/ops/articulation_mass.cuh"
#include <cub/block/block_scan.cuh>

#include <algorithm>

#include "collision/contact_query.hpp"
#include "phi/backend_cuda/ops/contact_row_layout.cuh"
#include "constraint/solref_solimp.hpp"  // ComputeCompliantRow (HD)
#include "nk/contact/contact_profile.hpp"
#include "nk/solve/collidable_owner.hpp"
#include "nk/solve/point_endpoint.hpp"
#include "scene/contact_filter.hpp"
#include "math/cuda_vec_ops.cuh"
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/ops/contact_cache.cuh"
#include "phi/backend_cuda/ops/nk_op_registrations.cuh"
#include "phi/backend_cuda/ops/prims_types.cuh"  // LoadPrimShape (PairDriven side resolve)
#include "phi/backend_cuda/ops/registry.cuh"
#include "phi/backend_cuda/ops/row_coupling.cuh"
#include "phi/backend_cuda/ops/rigid_types.cuh"
#include "phi/backend_cuda/ops/union_types.cuh"
#include "phi/backend_cuda/ops/vertex_blocks.cuh"
#include "phi/backend_cuda/ops/word_spans.cuh"

namespace nuka::phi {

namespace {

using namespace ::nuka::phi::nkops;

constexpr uint32_t kInvalidLink = ~0u;
constexpr float kFltMax = 3.402823466e+38f;

// ContactProfileV1 is a packed mutable table. Cook and world upload validate it;
// Assembly consumes the canonical records through each collidable row.
constexpr uint64_t kContactProfileHashDomain = 0x4e554b4150524f46ull;

__device__ scene::ContactParamsIn DefaultProfile(float mu, float solref0,
                                                  float solref1,
                                                  const float* solimp) {
    scene::ContactParamsIn out;
    out.mu1 = mu;
    out.mu2 = mu;
    out.solref[0] = solref0;
    out.solref[1] = solref1;
    for (uint32_t i = 0u; i < 5u; ++i) out.solimp[i] = solimp[i];
    return out;
}

__device__ scene::ContactParamsIn ReadContactProfile(
    const float* table, uint32_t count, uint32_t index,
    const scene::ContactParamsIn& fallback) {
    if (table == nullptr || index >= count) return fallback;
    const float* w = table + static_cast<size_t>(index) * nk::kContactProfileWordCount;
    if (__float_as_uint(w[nk::kContactProfileSchema]) != nk::kContactProfileSchemaVersion ||
        (__float_as_uint(w[nk::kContactProfileFlags]) & ~nk::kContactProfileSupportedFlags) != 0u)
        return fallback;
    scene::ContactParamsIn out;
    out.mu1 = w[nk::kContactProfileMu1];
    out.geometric_friction = (__float_as_uint(w[nk::kContactProfileFlags]) &
                              nk::kContactProfileFlagGeometricFriction) != 0u;
    out.mu2 = w[nk::kContactProfileMu2];
    out.friction_spin = w[nk::kContactProfileSpin];
    out.friction_roll = w[nk::kContactProfileRoll];
    out.solref[0] = w[nk::kContactProfileSolref0];
    out.solref[1] = w[nk::kContactProfileSolref1];
    for (uint32_t i = 0u; i < 5u; ++i) out.solimp[i] = w[nk::kContactProfileSolimp0 + i];
    out.solmix = w[nk::kContactProfileSolmix];
    out.margin = w[nk::kContactProfileMargin];
    out.gap = w[nk::kContactProfileGap];
    out.priority = static_cast<int32_t>(__float_as_uint(w[nk::kContactProfilePriority]));
    out.condim = static_cast<uint8_t>(__float_as_uint(w[nk::kContactProfileCondim]));
    out.friction_stiffness = w[nk::kContactProfileFrictionStiffness];
    out.solreffriction[0] = w[nk::kContactProfileFrictionSolref0];
    out.solreffriction[1] = w[nk::kContactProfileFrictionSolref1];
    return out;
}

__device__ uint64_t HashContactProfileWord(uint64_t hash, uint32_t word) {
    hash ^= static_cast<uint64_t>(word);
    hash *= 0x100000001b3ull;
    return hash;
}

__device__ uint64_t HashMergedContactProfile(const scene::MergedContactParams& p) {
    uint64_t hash = kContactProfileHashDomain;
    hash = HashContactProfileWord(hash, nk::kContactProfileSchemaVersion);
    hash = HashContactProfileWord(hash, nk::kContactProfileFlagRefsafe);
    hash = HashContactProfileWord(hash, __float_as_uint(p.mu1));
    hash = HashContactProfileWord(hash, __float_as_uint(p.mu2));
    hash = HashContactProfileWord(hash, __float_as_uint(p.friction_spin));
    hash = HashContactProfileWord(hash, __float_as_uint(p.friction_roll));
    for (uint32_t i = 0u; i < 2u; ++i) hash = HashContactProfileWord(hash, __float_as_uint(p.solref[i]));
    for (uint32_t i = 0u; i < 5u; ++i) hash = HashContactProfileWord(hash, __float_as_uint(p.solimp[i]));
    hash = HashContactProfileWord(hash, __float_as_uint(p.margin));
    hash = HashContactProfileWord(hash, __float_as_uint(p.gap));
    hash = HashContactProfileWord(hash, p.condim);
    if (p.friction_stiffness >= 0.0f) hash = HashContactProfileWord(hash, __float_as_uint(p.friction_stiffness));
    if (p.solreffriction[0] != 0.0f || p.solreffriction[1] != 0.0f)
        for (uint32_t i = 0u; i < 2u; ++i) hash = HashContactProfileWord(hash, __float_as_uint(p.solreffriction[i]));
    return hash == 0u ? 0x9e3779b97f4a7c15ull : hash;
}

namespace mg = ::nuka::math::gpu;
using mg::Cross;
using mg::Dot;
using mg::Sub;

__forceinline__ __device__ float Dot3(math::Vec3 a, math::Vec3 b) {
    return mg::Dot(a, b);
}


__forceinline__ __device__ uint32_t JointDofCount(ArticulationJointType type) {
    return JointDofCountDevice(type);
}


constexpr uint32_t kContactRowsBlock = 128u;

// Ballots pack a fixed window in source order. Each result still writes its original slot.
template <uint32_t Items, class Live>
__device__ uint32_t PackWarpWindow(uint32_t total, Live live, uint32_t* ids) {
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t base = (blockIdx.x * blockDim.x + threadIdx.x - lane) * Items;
    uint32_t used = 0u;
#pragma unroll
    for (uint32_t tile = 0u; tile < Items; ++tile) {
        const uint32_t index = base + tile * 32u + lane;
        const bool active = index < total && live(index);
        const uint32_t bits = __ballot_sync(~0u, active);
        if (active) ids[used + __popc(bits & ((1u << lane) - 1u))] = index;
        used += __popc(bits);
    }
    __syncwarp();
    return used;
}

constexpr uint32_t kManifoldItems = 4u;

// A warp counts the joint coordinates of a short link array once for every chain in the tile.
struct JointPrefixes {
    uint32_t first, scalar, spherical, floating;
    __device__ uint32_t Index(const ArticulationDeviceState& state, uint32_t offset, uint32_t link) const {
        if (link - first >= 32u || offset < first) return LocalDofIndexDevice(state, offset, link);
        const uint32_t mask = (1u << (link - first)) - (1u << (offset - first));
        return __popc(mask & scalar) + 3u * __popc(mask & spherical) + 6u * __popc(mask & floating);
    }
};

__device__ inline void ComputeContactChain(
    const ArticulationDeviceState& state, const uint32_t* contact_link_indices,
    const math::Vec3* contact_point_world, const math::Vec3& normal,
    uint32_t contact, uint32_t dof_stride, float* out_chain_jacobian, const JointPrefixes& prefix) {
    const uint32_t contact_link = contact_link_indices[contact];
    if (contact_link >= state.total_link_count) {
        return;
    }

    const uint32_t articulation = state.link_to_articulation[contact_link];
    const uint32_t offset = state.articulation_link_offset[articulation];

    const math::Vec3 point = contact_point_world[contact];
    float* const out_row = out_chain_jacobian + static_cast<size_t>(contact) * dof_stride;

    for (uint32_t k = 0u; k < dof_stride; ++k) out_row[k] = 0.0f;
    uint32_t link = contact_link;
    while (link != kInvalidLink) {
        if (JointDofCount(state.joint_type[link]) != 0u) {
            const uint32_t dof_index = prefix.Index(state, offset, link);
            AccumulateChainJointForce(state, articulation, link, dof_index,
                                      dof_stride, point, normal,
                                      math::Vec3{0.0f, 0.0f, 0.0f}, out_row);
        }
        const uint32_t parent_local = state.parent_link[link];
        link = (parent_local == kInvalidLink) ? kInvalidLink : (offset + parent_local);
    }
}

// Merge repeated articulation owners before inversion to retain exact force cancellation.
__global__ void ComputeContactChainJacobianKernel(
    ArticulationDeviceState state, DataView data, uint32_t env_count, uint32_t rows_per_env,
    uint32_t contact_rows, uint32_t dof_stride, uint32_t links_per_env) {
    const uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32u;
    const uint32_t tiles = (contact_rows - 1u) / 32u + 1u;
    const uint32_t env = warp / tiles, tile = warp % tiles;
    if (env >= env_count) return;
    const uint32_t bound = ContactRowBound(data.contact_row_extent, env, contact_rows);
    if (tile * 32u >= bound) return;
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t first = links_per_env ? env * links_per_env : kInvalidLink;
    const uint32_t width = lane < links_per_env ? JointDofCount(state.joint_type[first + lane]) : 0u;
    const JointPrefixes prefix{first, __ballot_sync(~0u, width == 1u),
        __ballot_sync(~0u, width == 3u), __ballot_sync(~0u, width == 6u)};
    const uint32_t local = tile * 32u + lane;
    if (local >= bound) return;
    const uint32_t row = env * rows_per_env + local;
    const auto& contact = reinterpret_cast<const NkRow*>(data.urows)[row];
    if (!(contact.flags & nk::nk_row_flags::kActive)) return;
    float* jacobian = data.chain_jacobian;
    float* jacobian_b = data.chain_jacobian_b;
    ComputeContactChain(state, data.row_cj_link, data.row_cj_point, contact.a.jlin, row, dof_stride, jacobian, prefix);
    ComputeContactChain(state, data.row_cj_link_b, data.row_cj_point_b, contact.b.jlin, row, dof_stride, jacobian_b, prefix);
    if (contact.a.kind != kNkSideArtic || contact.b.kind != kNkSideArtic ||
        contact.a.index != contact.b.index) return;
    const size_t base = static_cast<size_t>(row) * dof_stride;
    for (uint32_t i = 0u; i < dof_stride; ++i) {
        jacobian[base + i] += jacobian_b[base + i];
        jacobian_b[base + i] = 0.0f;
    }
}


// Preserve the component-wise division and small-vector guard used by Vec3::Normalized.
__forceinline__ __device__ math::Vec3 NormalizedHostExpr(math::Vec3 v) {
    const float len = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len < 1e-12f) return {0.0f, 0.0f, 0.0f};
    return {v.x / len, v.y / len, v.z / len};
}

// Each articulation's flat velocity tile follows its actual joint DOF prefix; padding is zero.
__global__ void PackQdotFlatMultiKernel(ArticulationDeviceState state, uint32_t dof_stride,
                                        float* __restrict__ qdot_flat) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = state.articulation_count * dof_stride;
    if (gid >= total) return;
    const uint32_t articulation = gid / dof_stride;
    const uint32_t dof = gid - articulation * dof_stride;
    uint32_t link = ~0u, component = ~0u;
    if (!ArticulationDofLocation(state, articulation, dof, &link, &component)) {
        qdot_flat[gid] = 0.0f;
        return;
    }
    qdot_flat[gid] = DofVelocity(state, link, component);
}

// A coupled DOF moves with its root, v_t = s v_root, so each row's Jacobian folds onto the
// root columns, J <- J Z. Root columns are never folded themselves, so the order is fixed.
template <bool side_b>
__global__ void FoldMimicJacobianKernel(const NkRow* __restrict__ urows,
                                        const uint32_t* __restrict__ root_dof,
                                        const float* __restrict__ root_scale,
                                        uint32_t total_rows,
                                        uint32_t dof_stride,
                                        float* __restrict__ chain_jacobian) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= total_rows || !(urows[row].flags & nk::nk_row_flags::kActive)) return;
    const NkRowSide& endpoint = side_b ? urows[row].b : urows[row].a;
    if (endpoint.kind != kNkSideArtic) return;
    const size_t tile = size_t{endpoint.index} * dof_stride;
    float* const jacobian = chain_jacobian + size_t{row} * dof_stride;
    for (uint32_t k = 0u; k < dof_stride; ++k) {
        const uint32_t root = root_dof[tile + k];
        if (root == k || root >= dof_stride) continue;
        jacobian[root] += root_scale[tile + k] * jacobian[k];
        jacobian[k] = 0.0f;
    }
}

constexpr uint32_t kPdTangentRows = nk::kPairDrivenTangentRowsPerPt;


// Particle indices are global; body indices name environment-local collidables.
// Invalid endpoints return ~0u and never read a state array.
__device__ uint32_t ResolvePairSide(uint32_t side_kind,
                                    int32_t body_id,
                                    const uint32_t* body_to_link,
                                    const uint32_t* body_to_articulation,
                                    const uint32_t* body_collidable_body,
                                    uint32_t env, uint32_t index,
                                    uint32_t bodies_per_env, uint32_t base_link_count,
                                    uint32_t artics_per_env, uint32_t particles_per_env,
                                    uint32_t grid_nodes_per_env, uint32_t endpoints_per_env,
                                    uint32_t terms_per_env, const nk::PointEndpointRange* ranges,
                                    const nk::PointEndpointTerm* terms, uint32_t* out_artic, uint32_t* out_link,
                                    uint32_t* out_body, uint32_t* out_particle) {
    *out_artic = ~0u; *out_link = ~0u; *out_body = ~0u; *out_particle = ~0u;
    if (side_kind == nk::kUContactSidePointEndpoint) {
        const uint64_t first = uint64_t{env} * endpoints_per_env;
        if (!ranges || !terms || index < first || index >= first + endpoints_per_env) return ~0u;
        const auto range = ranges[index];
        const uint64_t begin = uint64_t{env} * terms_per_env;
        if (range.count == 0u || range.first < begin || uint64_t{range.first} + range.count > begin + terms_per_env)
            return ~0u;
        for (uint32_t i = 0u; i < range.count; ++i) {
            const auto& term = terms[range.first + i];
            if (i > 0u && terms[range.first + i - 1u].Key() >= term.Key()) return ~0u;
            if (term.kind != kNkSideParticle && term.kind != kNkSideGrid) return ~0u;
            const uint32_t stride = term.kind == kNkSideGrid ? grid_nodes_per_env : particles_per_env;
            if (term.index < uint64_t{env} * stride || term.index >= uint64_t{env + 1u} * stride) return ~0u;
            for (const auto& column : term.column)
                if (!isfinite(column.x) || !isfinite(column.y) || !isfinite(column.z)) return ~0u;
        }
        *out_particle = index;
        return kNkSidePointEndpoint;
    }
    if (side_kind == nk::kUContactSideParticle) {
        const uint64_t first = static_cast<uint64_t>(env) * particles_per_env;
        if (index < first || index >= first + particles_per_env) return ~0u;
        *out_particle = index;
        return kNkSideParticle;
    }
    if (side_kind == nk::kUContactSideGrid) {
        const uint64_t first = static_cast<uint64_t>(env) * grid_nodes_per_env;
        if (index < first || index >= first + grid_nodes_per_env) return ~0u;
        *out_particle = index;
        return kNkSideGrid;
    }
    if (side_kind == nk::kUContactSideBoundary)
        return index < nk::kMpmBoundaryCount ? kNkSideStatic : ~0u;
    if (side_kind != nk::kUContactSideBody) return ~0u;
    const nk::CollidableOwner owner = nk::ResolveCollidableOwner(
        body_id, env, index, bodies_per_env, base_link_count, artics_per_env,
        body_to_link, body_to_articulation, body_collidable_body);
    *out_artic = owner.articulation;
    *out_link = owner.link;
    *out_body = owner.body;
    return owner.kind;
}

__device__ void BeginRowRanges(uint32_t env, uint32_t* row_count, uint32_t* extent) {
    row_count[env] = 0u;
    if (extent != nullptr) {
        extent[2u * env] = extent[2u * env + 1u];
        extent[2u * env + 1u] = 1u;
    }
}

__global__ void InitializeWarpRangesKernel(
    const uint32_t* counts, uint32_t slot_count, uint32_t rigid_slots,
    uint32_t rows_per_env, uint32_t contact_rows, uint32_t* ranges,
    uint32_t* row_count, uint32_t* extent, uint64_t* contact_material, uint32_t env_count) {
    const uint32_t env = (blockIdx.x * blockDim.x + threadIdx.x) / 32u;
    if (env >= env_count) return;
    const uint32_t lane = threadIdx.x % 32u;
    if (lane == 0u) BeginRowRanges(env, row_count, extent);
    const uint32_t slot = env * slot_count + lane;
    const uint32_t points = lane < rigid_slots ? counts[slot] : 0u;
    uint32_t prefix = points;
#pragma unroll
    for (uint32_t delta = 1u; delta < 32u; delta <<= 1u) {
        const uint32_t v = __shfl_up_sync(~0u, prefix, delta);
        if (lane >= delta) prefix += v;
    }
    __syncwarp();
    if (lane >= rigid_slots) return;
    const uint32_t local = (prefix - points) * nk::kRigidContactRowsPerPt;
    ranges[size_t{slot} * 2u] = env * rows_per_env + local;
    ranges[size_t{slot} * 2u + 1u] = points;
    if (local < ContactRowBound(extent, env, contact_rows)) contact_material[slot] = 0u;
}

// Each environment prefixes rigid contact ranges and advances its occupied row extent.
template <uint32_t kThreads, uint32_t kItems>
__global__ void __launch_bounds__(kThreads) InitializePairDrivenRangesKernel(
    const uint32_t* counts, uint32_t slot_count, uint32_t rigid_slots,
    uint32_t rows_per_env, uint32_t contact_rows, uint32_t* ranges,
    uint32_t* row_count, uint32_t* extent, uint64_t* contact_material) {
    using Scan = cub::BlockScan<uint32_t, kThreads>;
    __shared__ typename Scan::TempStorage scratch;
    const uint32_t env = blockIdx.x;
    if (threadIdx.x == 0u) BeginRowRanges(env, row_count, extent);
    __syncthreads();
    const uint32_t bound = ContactRowBound(extent, env, contact_rows);
    uint32_t carry = 0u;
    for (uint32_t tile = 0u; tile < rigid_slots; tile += kThreads * kItems) {
        const uint32_t base = tile + threadIdx.x * kItems;
        uint32_t points[kItems], prefix[kItems], total;
#pragma unroll
        for (uint32_t i = 0u; i < kItems; ++i)
            points[i] = base + i < rigid_slots ? counts[env * slot_count + base + i] : 0u;
        Scan(scratch).ExclusiveSum(points, prefix, total);
#pragma unroll
        for (uint32_t i = 0u; i < kItems; ++i) {
            const uint32_t slot = base + i;
            if (slot >= rigid_slots) break;
            const uint32_t first = env * rows_per_env + (carry + prefix[i]) * nk::kRigidContactRowsPerPt;
            const size_t index = size_t{env * slot_count + slot} * 2u;
            ranges[index] = first;
            ranges[index + 1u] = points[i];
            if (first - env * rows_per_env < bound) contact_material[env * slot_count + slot] = 0u;
        }
        carry += total;
        __syncthreads();
    }
}

// Row initialization and fixed particle ranges span the device independently of environment count.
__global__ void ClearPairDrivenRowsKernel(
    uint32_t total_rows, uint32_t rows_per_env, uint32_t contact_rows,
    uint32_t slot_count, uint32_t rigid_slots, uint32_t rigid_rows, const uint32_t* extent,
    uint32_t* ranges, NkRow* urows, float* lambda, uint32_t* row_cj_link, uint32_t* row_cj_link_b,
    float* row_penetration, float* row_invweight, uint64_t* contact_material) {
    for (uint32_t row = blockIdx.x * blockDim.x + threadIdx.x; row < total_rows;
         row += gridDim.x * blockDim.x) {
        const uint32_t env = row / rows_per_env;
        const uint32_t local = row % rows_per_env;
        const uint32_t bound = ContactRowBound(extent, env, contact_rows);
        if (local < bound || local >= contact_rows) row_invweight[row] = 0.0f;
        if (local < bound) {
            lambda[row] = 0.0f;
            row_penetration[row] = 0.0f;
            row_cj_link[row] = kInvalidLink;
            row_cj_link_b[row] = kInvalidLink;
            urows[row].flags = 0u;
        }
        if (local < slot_count - rigid_slots) {
            const uint32_t slot = env * slot_count + rigid_slots + local;
            const uint32_t first = env * rows_per_env + rigid_rows +
                local * nk::kPairDrivenParticleRowsPerSlot;
            ranges[size_t{slot} * 2u] = first;
            ranges[size_t{slot} * 2u + 1u] = nk::kPairDrivenParticlePtsPerSlot;
            if (first - env * rows_per_env < bound) contact_material[slot] = 0u;
        }
    }
}

// Compliant rows record their reference stiffness and deflection for the energy ledger.
__device__ inline void StoreCompliantSpring(float* storage, uint32_t rs, float spring, float pos, float damping) {
    if (storage == nullptr) return;
    storage[size_t{rs} * 4u] = spring;
    storage[size_t{rs} * 4u + 1u] = pos;
    storage[size_t{rs} * 4u + 2u] = damping;
}

// Each candidate slot emits its manifold rows using ComputeCompliantRow.
// The tangent basis and collidable sides are shared with warm-start persistence.
__global__ void __launch_bounds__(kContactRowsBlock, 4) EmitPairDrivenRowsKernel(
    const uint32_t* __restrict__ ucontact_count,
    const uint32_t* __restrict__ row_ranges,
    const math::Vec3* __restrict__ ucontact_point,
    const math::Vec3* __restrict__ ucontact_witness_a,
    const math::Vec3* __restrict__ ucontact_witness_b,
    const math::Vec3* __restrict__ ucontact_normal,
    const float* __restrict__ ucontact_depth,
    const uint32_t* __restrict__ ucontact_a,
    const uint32_t* __restrict__ ucontact_b,
    const uint32_t* __restrict__ ucontact_a_kind,
    const uint32_t* __restrict__ ucontact_b_kind,
    const uint32_t* __restrict__ ucontact_law,
    const float* __restrict__ ucontact_friction,
    const math::Transform* __restrict__ body_pose,
    const math::Transform* __restrict__ body_inertial_frame,
    const float* __restrict__ shape_table,
    const uint32_t* __restrict__ body_to_link,
    const uint32_t* __restrict__ body_to_articulation,
    const uint32_t* __restrict__ body_collidable_body,
    const uint32_t* __restrict__ link_body,
    const float* __restrict__ body_invweight0,
    const float* __restrict__ mat_buckets,
    uint32_t num_material_buckets,
    const uint64_t* __restrict__ pair_keys,
    const uint32_t* __restrict__ pair_profiles,
    uint32_t pair_count,
    uint64_t* __restrict__ contact_material,
    uint32_t particles_per_env, uint32_t grid_nodes_per_env,
    uint32_t endpoints_per_env, uint32_t terms_per_env,
    const nk::PointEndpointRange* endpoint_ranges, const nk::PointEndpointTerm* endpoint_terms,
    const float* __restrict__ particle_friction,
    float solref0, float solref1,
    float solimp0, float solimp1, float solimp2, float solimp3, float solimp4,
    float dt, float impratio, bool refsafe, uint32_t cone, float overlap_recovery_velocity,
    bool position_pass,
    uint32_t env_count, uint32_t slot_count, uint32_t rows_per_env,
    uint32_t full_row_slot_count, uint32_t ogc_slot_count,
    uint32_t bodies_per_env, uint32_t base_link_count, uint32_t artics_per_env,
    NkRow* __restrict__ urows, float* __restrict__ lambda,
    uint32_t* __restrict__ row_cj_link, math::Vec3* __restrict__ row_cj_point,
    uint32_t* __restrict__ row_cj_link_b, math::Vec3* __restrict__ row_cj_point_b,
    uint32_t* __restrict__ row_count,
    float* __restrict__ row_penetration,
    float* __restrict__ row_reference_velocity_gain, float* __restrict__ row_invweight,
    float* __restrict__ row_compliant_storage,
    uint32_t* __restrict__ env_status,
    uint32_t* __restrict__ contact_row_extent) {
    const uint32_t total = env_count * slot_count;
    __shared__ uint32_t packed[kContactRowsBlock * kManifoldItems];
    uint32_t* ids = packed + threadIdx.x / 32u * 32u * kManifoldItems;
    const uint32_t used = PackWarpWindow<kManifoldItems>(total,
        [&](uint32_t slot) { return ucontact_count[slot] != 0u; }, ids);
    for (uint32_t entry = threadIdx.x % 32u; entry < used; entry += 32u) {
        const uint32_t gid = ids[entry];
        const uint32_t env = gid / slot_count;
        const uint32_t slot = gid - env * slot_count;
        const auto range = nkops::ContactRowRangeFor(row_ranges, gid);
        const uint32_t points_per_slot = range.points;
        const uint32_t base = range.first;

        uint32_t n_active = ucontact_count[gid];
        // The last occupied slot of each environment in the warp raises the extent past its rows.
        if (contact_row_extent != nullptr) {
            const uint32_t active = __activemask();
            const uint32_t filled = __ballot_sync(active, n_active > 0u) & __match_any_sync(active, env);
            if (filled != 0u &&
                (threadIdx.x & 31u) == 31u - static_cast<uint32_t>(__clz(static_cast<int>(filled))))
                atomicMax(contact_row_extent + 2u * env + 1u,
                          base - env * rows_per_env + points_per_slot *
                              (slot < full_row_slot_count ? nk::kRigidContactRowsPerPt : 1u + kPdTangentRows) + 1u);
        }
        const uint32_t law = ucontact_law != nullptr ? ucontact_law[gid] : nk::kContactLawCompliant;
        const bool speculative = law == nk::kContactLawSpeculative;
        const bool velocity_only = law == nk::kContactLawVelocity || speculative;
        const bool mujoco = law == nk::kContactLawCompliant;

        // Every point in the manifold shares a pair of collidables.
        uint32_t kind_a = kNkSideStatic, kind_b = kNkSideStatic;
        uint32_t art_a = ~0u, link_a = ~0u, body_a = ~0u, part_a = ~0u;
        uint32_t art_b = ~0u, link_b = ~0u, body_b = ~0u, part_b = ~0u;
        uint32_t local_a = ~0u, local_b = ~0u;
        uint32_t side_kind_a = nk::kUContactSideBody, side_kind_b = nk::kUContactSideBody;
        int32_t bid_a = -1, bid_b = -1;
        uint32_t profile_a = 0u, profile_b = 0u;
        uint32_t shape_kind_a = ~0u, shape_kind_b = ~0u;
        if (n_active > 0u) {
            local_a = ucontact_a[static_cast<size_t>(gid) * 4u];
            local_b = ucontact_b[static_cast<size_t>(gid) * 4u];
            side_kind_a = ucontact_a_kind[static_cast<size_t>(gid) * 4u];
            side_kind_b = ucontact_b_kind[static_cast<size_t>(gid) * 4u];
            // Only body-local indices carry shape material profiles.
            if (side_kind_a == nk::kUContactSideBody && local_a < bodies_per_env) {
                const PrimShapeDev shape = LoadPrimShape(shape_table, local_a);
                bid_a = shape.body_id;
                profile_a = shape.contact_profile_index;
                shape_kind_a = shape.kind;
            }
            if (side_kind_b == nk::kUContactSideBody && local_b < bodies_per_env) {
                const PrimShapeDev shape = LoadPrimShape(shape_table, local_b);
                bid_b = shape.body_id;
                profile_b = shape.contact_profile_index;
                shape_kind_b = shape.kind;
            }
            kind_a = ResolvePairSide(side_kind_a, bid_a, body_to_link,
                                     body_to_articulation, body_collidable_body,
                                     env, local_a, bodies_per_env,
                                     base_link_count, artics_per_env, particles_per_env, grid_nodes_per_env,
                                     endpoints_per_env, terms_per_env, endpoint_ranges, endpoint_terms,
                                     &art_a, &link_a,
                                     &body_a, &part_a);
            kind_b = ResolvePairSide(side_kind_b, bid_b, body_to_link,
                                     body_to_articulation, body_collidable_body,
                                     env, local_b, bodies_per_env,
                                     base_link_count, artics_per_env, particles_per_env, grid_nodes_per_env,
                                     endpoints_per_env, terms_per_env, endpoint_ranges, endpoint_terms,
                                     &art_b, &link_b,
                                     &body_b, &part_b);
            if (kind_a == ~0u || kind_b == ~0u) {
                if (env_status != nullptr) atomicOr(&env_status[env], kEnvStatusInvalidEndpoint);
                n_active = 0u;
                kind_a = kind_b = kNkSideStatic;
            }
        }
        const uint32_t idx_a = (kind_a == kNkSideArtic) ? art_a
                              : (kind_a == kNkSideRigid) ? body_a
                              : PointMassView::IsPointSide(kind_a) ? part_a : ~0u;
        const uint32_t idx_b = (kind_b == kNkSideArtic) ? art_b
                              : (kind_b == kNkSideRigid) ? body_b
                              : PointMassView::IsPointSide(kind_b) ? part_b : ~0u;

        math::Vec3 com_a{0, 0, 0}, com_b{0, 0, 0};
        if (kind_a == kNkSideRigid) com_a = BodyCenterOfMass(body_pose[idx_a], body_inertial_frame[idx_a]);
        if (kind_b == kNkSideRigid) com_b = BodyCenterOfMass(body_pose[idx_b], body_inertial_frame[idx_b]);

        const float default_solimp[5] = {solimp0, solimp1, solimp2, solimp3, solimp4};
        const float endpoint_mu = ucontact_friction != nullptr ? ucontact_friction[gid] : 0.0f;
        const float default_mu = kind_a == kNkSideGrid || kind_b == kNkSideGrid ? endpoint_mu : 1.0f;
        const scene::ContactParamsIn default_profile =
            DefaultProfile(default_mu, solref0, solref1, default_solimp);
        scene::ContactParamsIn side_a = ReadContactProfile(
            mat_buckets + size_t{env} * num_material_buckets * nk::kContactProfileWordCount,
            num_material_buckets, profile_a, default_profile);
        scene::ContactParamsIn side_b = ReadContactProfile(
            mat_buckets + size_t{env} * num_material_buckets * nk::kContactProfileWordCount,
            num_material_buckets, profile_b, default_profile);
        if (kind_a == kNkSideParticle)
            side_a = DefaultProfile(particle_friction[part_a - env * particles_per_env],
                                    solref0, solref1, default_solimp);
        if (kind_b == kNkSideParticle)
            side_b = DefaultProfile(particle_friction[part_b - env * particles_per_env],
                                    solref0, solref1, default_solimp);
        if (kind_a == kNkSideGrid || kind_a == kNkSidePointEndpoint || side_kind_a == nk::kUContactSideBoundary)
            side_a = DefaultProfile(endpoint_mu, solref0, solref1, default_solimp);
        if (kind_b == kNkSideGrid || kind_b == kNkSidePointEndpoint || side_kind_b == nk::kUContactSideBoundary)
            side_b = DefaultProfile(endpoint_mu, solref0, solref1, default_solimp);
        // An authored pair between two shapes applies its own profile instead of mixing the shapes'.
        const uint32_t authored = side_kind_a == nk::kUContactSideBody && side_kind_b == nk::kUContactSideBody &&
                                  local_a < bodies_per_env && local_b < bodies_per_env
            ? AuthoredPairProfile(pair_keys, pair_profiles, pair_count, local_a, local_b) : ~0u;
        scene::MergedContactParams merged = authored != ~0u
            ? scene::AuthoredContactParams(ReadContactProfile(
                  mat_buckets + size_t{env} * num_material_buckets * nk::kContactProfileWordCount,
                  num_material_buckets, authored, default_profile))
            : scene::MergeContactParams(side_a, side_b);
        if (authored == ~0u && (side_a.geometric_friction || side_b.geometric_friction) &&
            merged.mu1 == 0.0f && merged.mu2 == 0.0f) merged.condim = 1u;
        if (mujoco) {
            merged.mu1 = fmaxf(1.0e-5f, merged.mu1);
            merged.mu2 = fmaxf(1.0e-5f, merged.mu2);
        }
        // A zero force-space friction slope removes an elliptic contact's friction rows.
        const bool friction_slope = mujoco && cone == 1u && merged.friction_stiffness >= 0.0f;
        if (friction_slope && merged.friction_stiffness == 0.0f) merged.condim = 1u;
        if (kind_a == kNkSideParticle && side_kind_b == nk::kUContactSideBody) {
            merged.mu1 = scene::ParticleBodyFriction(side_a.mu1, side_b.mu1);
            merged.mu2 = scene::ParticleBodyFriction(side_a.mu2, side_b.mu2);
        } else if (kind_b == kNkSideParticle && side_kind_a == nk::kUContactSideBody) {
            merged.mu1 = scene::ParticleBodyFriction(side_b.mu1, side_a.mu1);
            merged.mu2 = scene::ParticleBodyFriction(side_b.mu2, side_a.mu2);
        }
        if (slot >= full_row_slot_count &&
            slot - full_row_slot_count < ogc_slot_count && n_active > 0u) {
            merged.mu1 = endpoint_mu;
            merged.mu2 = endpoint_mu;
        }
        const float* solref = merged.solref;
        const float* solimp = merged.solimp;
        const float mu1 = merged.mu1;
        const float mu2 = merged.mu2;
        const uint32_t weight_body_a = kind_a == kNkSideArtic ? env * bodies_per_env + link_body[link_a] : body_a;
        const uint32_t weight_body_b = kind_b == kNkSideArtic ? env * bodies_per_env + link_body[link_b] : body_b;
        const float invweight = mujoco ? body_invweight0[2u * weight_body_a] + body_invweight0[2u * weight_body_b] : 0.0f;
        const bool pyramidal = mujoco && cone == 0u && merged.condim == 3u;
        // Only a pyramid's edges depend on the frame's orientation, and MuJoCo aligns a capsule-plane frame
        // with the capsule axis.
        math::Vec3 frame_axis{0.0f, 0.0f, 0.0f};
        if (pyramidal && shape_kind_a == collision::kShapeCapsule && shape_kind_b == collision::kShapePlane)
            frame_axis = PrimRotate(body_pose[env * bodies_per_env + local_a].rotation, math::Vec3{0.0f, 0.0f, 1.0f});
        if (pyramidal && shape_kind_b == collision::kShapeCapsule && shape_kind_a == collision::kShapePlane)
            frame_axis = PrimRotate(body_pose[env * bodies_per_env + local_b].rotation, math::Vec3{0.0f, 0.0f, 1.0f});
        // The elliptic tangent time constant uses the authored friction slope when positive.
        float friction_reference[2] = {solref[0], solref[1]};
        if (mujoco && cone == 1u && (merged.solreffriction[0] != 0.0f || merged.solreffriction[1] != 0.0f)) {
            friction_reference[0] = merged.solreffriction[0];
            friction_reference[1] = merged.solreffriction[1];
        }
        if (friction_slope && merged.friction_stiffness > 0.0f) {
            const float denominator = merged.friction_stiffness * invweight *
                ((1.0f - solimp[1]) / impratio + solimp[1]);
            if (denominator > 0.0f && isfinite(2.0f / denominator)) {
                friction_reference[0] = 2.0f / denominator;
                friction_reference[1] = 1.0f;
            }
        }
        contact_material[gid] = n_active > 0u ? HashMergedContactProfile(merged) : 0u;
        if (n_active > 0u && velocity_only)
            contact_material[gid] = nk::ContactHashWord(contact_material[gid], law);
        if (mujoco) contact_material[gid] = nk::ContactHashWord(contact_material[gid], cone);
        const float kFltMaxLocal = kFltMax;

        uint32_t active_rows = 0u;
        for (uint32_t p = 0u; p < points_per_slot; ++p) {
            const bool live = p < n_active && p < 4u && (velocity_only ||
                ucontact_depth[static_cast<size_t>(gid) * 4u + p] + merged.margin > 0.0f);
            const size_t mp = static_cast<size_t>(gid) * 4u + p;
            const uint32_t normal_row = base + p;          // pts normal rows first.
            const uint32_t tangent1_row = base + points_per_slot + p;
            const uint32_t tangent2_row = base + 2u * points_per_slot + p;

            math::Vec3 n{0, 0, 1};
            math::Vec3 point{0, 0, 0};
            math::Vec3 point_a{0, 0, 0}, point_b{0, 0, 0};
            math::Vec3 t0{1, 0, 0}, t1v{0, 1, 0};
            const bool ogc_slot = slot >= full_row_slot_count &&
                slot - full_row_slot_count < ogc_slot_count;
            if (live) {
                n = NormalizedHostExpr(ucontact_normal[mp]);
                point = ucontact_point[mp];
                // Endpoint Jacobians share the force point. Witnesses describe the contact geometry.
                point_a = point_b = point;
                if (pyramidal) mg::MuJoCoContactFrame(ucontact_normal[mp], frame_axis, &t0, &t1v);
                else mg::ContactTangentBasis(ucontact_normal[mp], &t0, &t1v);
            }

            if (pyramidal) {
                const float edge_invweight = (invweight + mu1 * mu1 * invweight) * 2.0f * mu1 * mu1 / impratio;
                const float pos = -ucontact_depth[mp] - merged.margin;
                const auto compliant = constraint::ComputeCompliantRow(solref, solimp,
                    pos, pos, 0.0f, edge_invweight, dt, refsafe);
                const auto discrete = constraint::DiscretizeCompliantRow(compliant, dt);
                for (uint32_t edge = 0u; edge < 4u; ++edge) {
                    const uint32_t rs = base + edge * points_per_slot + p;
                    NkRow row{};
                    lambda[rs] = 0.0f;
                    row_penetration[rs] = 0.0f;
                    row_cj_link[rs] = row_cj_link_b[rs] = kInvalidLink;
                    if (live) {
                        const float mu = edge < 2u ? mu1 : mu2;
                        const math::Vec3 tangent = edge < 2u ? t0 : t1v;
                        const math::Vec3 dir = n + tangent * ((edge & 1u) ? -mu : mu);
                        row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kMuJoCo | nk::nk_row_flags::kPyramidal;
                        if (edge == 0u) row.flags |= nk::nk_row_flags::kContactNormal;
                        row.group_first = rs;
                        row.group_normal_count = 1u;
                        row.env = env;
                        row.rhs = discrete.bias;
                        row.compliance_alpha = discrete.R;
                        row.lower = 0.0f;
                        row.upper = kFltMaxLocal;
                        row.mu = mu1;
                        row.friction_secondary = mu2;
                        row.a.kind = kind_a; row.a.index = idx_a; row.a.jlin = dir;
                        row.b.kind = kind_b; row.b.index = idx_b; row.b.jlin = dir * -1.0f;
                        if (kind_a == kNkSideRigid) row.a.jang = (point - com_a).Cross(row.a.jlin);
                        if (kind_b == kNkSideRigid) row.b.jang = (point - com_b).Cross(row.b.jlin);
                        if (kind_a == kNkSideArtic) { row_cj_link[rs] = link_a; row_cj_point[rs] = point; }
                        if (kind_b == kNkSideArtic) { row_cj_link_b[rs] = link_b; row_cj_point_b[rs] = point; }
                        row_reference_velocity_gain[rs] = discrete.reference_gain;
                        row_invweight[rs] = edge_invweight;
                        StoreCompliantSpring(row_compliant_storage, rs, compliant.spring, pos, compliant.damping);
                        ++active_rows;
                    }
                    urows[rs] = row;
                }
                continue;
            }
            {
                const uint32_t rs = normal_row;
                NkRow row{};
                lambda[rs] = 0.0f;
                row_penetration[rs] = 0.0f;
                row_cj_link[rs] = kInvalidLink;
                row_cj_link_b[rs] = kInvalidLink;
                if (live) {
                    const float pos = -ucontact_depth[mp] - merged.margin;
                    // Reserve rounding error in each speculative contact's projected endpoint positions.
                    const math::Vec3 extent{fabsf(point.x) + fabsf(n.x * ucontact_depth[mp]),
                        fabsf(point.y) + fabsf(n.y * ucontact_depth[mp]),
                        fabsf(point.z) + fabsf(n.z * ucontact_depth[mp])};
                    const math::Vec3 witness_a = ogc_slot ? ucontact_witness_a[mp] : extent;
                    const math::Vec3 witness_b = ogc_slot ? ucontact_witness_b[mp] : extent;
                    const double projection_roundoff = speculative
                        ? collision::ContactProjectionRoundoff(witness_a, witness_b, n) : 0.0;
                    const float numerical_clearance = projection_roundoff > 0.0
                        ? nextafterf(float(projection_roundoff), FLT_MAX) : 0.0f;
                    const float depth = ucontact_depth[mp] + numerical_clearance;
                    row_penetration[rs] = speculative ? depth : fmaxf(ucontact_depth[mp], 0.0f);
                    constraint::CompliantContactRow compliant{};
                    if (!velocity_only)
                        compliant = constraint::ComputeCompliantRow(solref, solimp, pos, pos,
                            0.0f, invweight, dt, refsafe);
                    const auto discrete = constraint::DiscretizeCompliantRow(compliant, dt);
                    row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kContactNormal;
                    if (mujoco) row.flags |= nk::nk_row_flags::kMuJoCo;
                    if (merged.condim == 3u) row.flags |= nk::nk_row_flags::kBlockNormal;
                    if (law == nk::kContactLawVelocity) row.flags |= nk::nk_row_flags::kVelocityOnly;
                    if (speculative) row.flags |= nk::nk_row_flags::kSpeculative;
                    row.group_first = base;
                    row.group_normal_count = points_per_slot;
                    row.env = env;
                    row.rhs = discrete.bias;
                    // Split impulses recover overlap without adding physical kinetic energy.
                    if (speculative) row.rhs = (fminf(depth, 0.0f) +
                        (position_pass ? 0.0f : fminf(fmaxf(ucontact_depth[mp], 0.0f),
                                                    overlap_recovery_velocity * dt))) / (dt * dt);
                    row_reference_velocity_gain[rs] = discrete.reference_gain;
                    row_invweight[rs] = invweight;
                    StoreCompliantSpring(row_compliant_storage, rs, speculative ? 0.0f : compliant.spring, pos, compliant.damping);
                    row.compliance_alpha = discrete.R;
                    row.lower = 0.0f;
                    row.upper = kFltMaxLocal;
                    row.mu = mu1;
                    row.friction_secondary = mu2;
                    row.a.kind = kind_a; row.a.index = idx_a; row.a.jlin = n;
                    row.b.kind = kind_b; row.b.index = idx_b;
                    row.b.jlin = math::Vec3{-n.x, -n.y, -n.z};
                    if (kind_a == kNkSideRigid) row.a.jang = (point_a - com_a).Cross(row.a.jlin);
                    if (kind_b == kNkSideRigid) row.b.jang = (point_b - com_b).Cross(row.b.jlin);
                    if (kind_a == kNkSideArtic) { row_cj_link[rs] = link_a; row_cj_point[rs] = point_a; }
                    if (kind_b == kNkSideArtic) { row_cj_link_b[rs] = link_b; row_cj_point_b[rs] = point_b; }
                    ++active_rows;
                }
                if (row.flags & nk::nk_row_flags::kActive) urows[rs] = row;
                else urows[rs].flags = 0u;
            }

            const uint32_t tangent_rows[2] = {tangent1_row, tangent2_row};
            const math::Vec3 tangent_dirs[2] = {t0, t1v};
            for (uint32_t k = 0u; k < kPdTangentRows; ++k) {
                const uint32_t rs = tangent_rows[k];
                NkRow row{};
                lambda[rs] = 0.0f;
                row_penetration[rs] = 0.0f;
                row_cj_link[rs] = kInvalidLink;
                row_cj_link_b[rs] = kInvalidLink;
                if (live && merged.condim == 3u) {
                    const math::Vec3 dir = tangent_dirs[k];
                    row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kBlockTangent;
                    row.group_first = base;
                    row.group_normal_count = points_per_slot;
                    row.env = env;
                    row.rhs = 0.0f;
                    row.compliance_alpha = 0.0f;
                    if (mujoco) {
                        const float mu = k == 0u ? mu1 : mu2;
                        const float tangent_invweight = invweight / impratio * (mu1 * mu1) / (mu * mu);
                        const auto compliant = constraint::ComputeCompliantRow(friction_reference, solimp,
                            -ucontact_depth[mp] - merged.margin, 0.0f, 0.0f, tangent_invweight, dt, refsafe);
                        const auto discrete = constraint::DiscretizeCompliantRow(compliant, dt);
                        row.flags |= nk::nk_row_flags::kMuJoCo;
                        row.compliance_alpha = discrete.R;
                        row_reference_velocity_gain[rs] = discrete.reference_gain;
                        row_invweight[rs] = tangent_invweight;
                        StoreCompliantSpring(row_compliant_storage, rs, 0.0f, 0.0f, compliant.damping);
                    }
                    row.lower = -kFltMaxLocal;
                    row.upper = kFltMaxLocal;
                    row.mu = mu1;
                    row.friction_secondary = mu2;
                    row.a.kind = kind_a; row.a.index = idx_a; row.a.jlin = dir;
                    row.b.kind = kind_b; row.b.index = idx_b;
                    row.b.jlin = math::Vec3{-dir.x, -dir.y, -dir.z};
                    if (kind_a == kNkSideRigid) row.a.jang = (point_a - com_a).Cross(row.a.jlin);
                    if (kind_b == kNkSideRigid) row.b.jang = (point_b - com_b).Cross(row.b.jlin);
                    if (kind_a == kNkSideArtic) { row_cj_link[rs] = link_a; row_cj_point[rs] = point_a; }
                    if (kind_b == kNkSideArtic) { row_cj_link_b[rs] = link_b; row_cj_point_b[rs] = point_b; }
                    ++active_rows;
                }
                if (row.flags & nk::nk_row_flags::kActive) urows[rs] = row;
                else urows[rs].flags = 0u;
            }
        }
        if (active_rows > 0u) atomicAdd(&row_count[env], active_rows);
    }
}

__device__ inline void CountJointRow(uint32_t* row_count, uint32_t env) {
    const uint32_t lanes = __match_any_sync(__activemask(), env);
    if ((threadIdx.x & 31u) == static_cast<uint32_t>(__ffs(lanes) - 1))
        atomicAdd(&row_count[env], static_cast<uint32_t>(__popc(lanes)));
}

// Fixed slots keep their unit columns until reset or a law change. Mimic folding always needs fresh columns.
__device__ inline void PublishJointRow(NkRow row, uint32_t slot, uint32_t dof, float sign,
                                       NkRow* rows, float* jacobian, uint32_t stride,
                                       uint32_t* link_a, uint32_t* link_b, bool mimic,
                                       const ArticulationDeviceState& state, uint32_t link) {
    if (row.flags != 0u && !mimic) row.flags |= nk::nk_row_flags::kUnitArticColumn;
    if (row.flags == 0u) row.a.index = kInvalidLink;
    NkRow& previous = rows[slot];
    const bool unchanged = previous.flags == row.flags &&
        (row.flags != 0u ? previous.group_first == slot && previous.a.index == row.a.index
                         : previous.a.index == kInvalidLink);
    if (!unchanged || mimic) {
        if (row.flags != 0u && dof == kInvalidLink)
            dof = LocalDofIndexDevice(state, state.articulation_link_offset[row.a.index], link);
        if (row.flags != 0u && !mimic) {
            row.a.jang.x = sign;
            row.a.jang.y = static_cast<float>(dof);
        }
        float* column = jacobian + size_t{slot} * stride;
        for (uint32_t i = 0u; i < stride; ++i) column[i] = i == dof ? sign : 0.0f;
    }
    if (unchanged) {
        if (row.flags & (nk::nk_row_flags::kJointLimit | nk::nk_row_flags::kMuJoCo))
            previous.rhs = row.rhs;
        if (row.flags & nk::nk_row_flags::kMuJoCo) previous.compliance_alpha = row.compliance_alpha;
        if (row.flags & nk::nk_row_flags::kVelocityOnly) {
            previous.lower = row.lower;
            previous.upper = row.upper;
        }
    } else {
        rows[slot] = row;
        link_a[slot] = link_b[slot] = kInvalidLink;
    }
}

// Stable per-link lower/upper slots appended after the contact footprint.
// A scalar joint bound is a one-sided row with J = +/-e_joint over a zeroed J row.
__device__ void EmitJointLimitRow(
    uint32_t link, uint32_t side, const ArticulationDeviceState& state,
    const ModelView& model, const DataView& data, bool refsafe,
    const float* __restrict__ lower_limits,
    const float* __restrict__ upper_limits,
    const uint8_t* __restrict__ limit_flags,
    float dt, float baumgarte_max_velocity, bool position_pass,
    uint32_t base_link_count,
    uint32_t rows_per_env, uint32_t contact_rows_per_env,
    uint32_t dof_stride,
    NkRow* __restrict__ urows,
    float* __restrict__ lambda,
    float* __restrict__ chain_jacobian,
    uint32_t* __restrict__ row_cj_link,
    uint32_t* __restrict__ row_cj_link_b,
    float* __restrict__ row_penetration,
    uint32_t* __restrict__ row_count, bool mimic) {
    const uint32_t env = link / base_link_count;
    const uint32_t local_link = link - env * base_link_count;
    const bool scalar_joint = JointDofCount(state.joint_type[link]) == 1u;
    const uint8_t authored = limit_flags != nullptr ? limit_flags[link] : 0u;
    const uint32_t rs = env * rows_per_env + contact_rows_per_env + local_link * 2u + side;
    NkRow row{};
    uint32_t dof = ~0u;
    row_penetration[rs] = 0.0f;
    const uint8_t bit = static_cast<uint8_t>(1u << side);
    if (scalar_joint && (authored & bit) != 0u && dt > 0.0f) {
        const uint32_t articulation = state.link_to_articulation[link];
        const float bound = side == 0u ? lower_limits[link] : upper_limits[link];
        const float signed_distance =
            side == 0u ? state.q[link] - bound : bound - state.q[link];
        // With a position pass the row only stops further violation; that pass removes it.
        const float target_velocity =
            -(position_pass ? fmaxf(signed_distance, 0.0f) : signed_distance) / dt;
        const float capped_velocity =
            fminf(target_velocity, baumgarte_max_velocity);
        row.flags = nk::nk_row_flags::kActive |
                    (side == 0u ? nk::nk_row_flags::kJointLimitLower
                                : nk::nk_row_flags::kJointLimitUpper);
        row.group_first = rs;
        row.group_normal_count = 1u;
        row.env = env;
        row.rhs = capped_velocity / dt;
        row.lower = 0.0f;
        row.upper = kFltMax;
        row.a.kind = kNkSideArtic;
        row.a.index = articulation;
        row_penetration[rs] = fmaxf(-signed_distance, 0.0f);
        if (model.joint_law_source[link] == static_cast<uint32_t>(constraint::LawSource::MuJoCo)) {
            const float pos = signed_distance - model.joint_limit_margin[link];
            const float* reference = model.joint_limit_reference + size_t{link} * 7u;
            dof = LocalDofIndexDevice(state, state.articulation_link_offset[articulation], link);
            const float invweight = model.dof_invweight0[size_t{articulation} * dof_stride + dof];
            const auto compliant = constraint::ComputeCompliantRow(reference, reference + 2u,
                pos, pos, 0.0f, invweight, dt, refsafe);
            const auto discrete = constraint::DiscretizeCompliantRow(compliant, dt);
            row.flags |= nk::nk_row_flags::kMuJoCo;
            const bool lower_nearest = state.q[link] - lower_limits[link] < upper_limits[link] - state.q[link];
            if (pos >= 0.0f || lower_nearest != (side == 0u)) {
                row.flags &= ~nk::nk_row_flags::kActive;
                lambda[rs] = 0.0f;
            }
            row.rhs = discrete.bias;
            row.compliance_alpha = discrete.R;
            data.row_reference_velocity_gain[rs] = discrete.reference_gain;
            data.row_invweight[rs] = invweight;
            StoreCompliantSpring(data.row_compliant_storage, rs, compliant.spring, pos, compliant.damping);
        }
        if (row.flags & nk::nk_row_flags::kActive) CountJointRow(row_count, env);
    } else {
        lambda[rs] = 0.0f;
    }
    PublishJointRow(row, rs, dof, side == 0u ? 1.0f : -1.0f, urows, chain_jacobian, dof_stride,
                    row_cj_link, row_cj_link_b, mimic, state, link);
}

// Joint dry friction is a bounded impulse in the shared coupled velocity solve.
// Its Jacobian is e_joint, with no geometric position correction.
__device__ void EmitJointFrictionRows(
    uint32_t link, const ArticulationDeviceState& state, float dt,
    const ModelView& model, const DataView& data, bool refsafe,
    uint32_t base_link_count, uint32_t rows_per_env,
    uint32_t first_row_per_env, uint32_t dof_stride,
    NkRow* __restrict__ urows, float* __restrict__ lambda,
    float* __restrict__ chain_jacobian,
    uint32_t* __restrict__ row_cj_link, uint32_t* __restrict__ row_cj_link_b,
    float* __restrict__ row_penetration,
    uint32_t* __restrict__ row_count, bool mimic) {
    const uint32_t env = link / base_link_count;
    const uint32_t local_link = link - env * base_link_count;
    const uint32_t rs = env * rows_per_env + first_row_per_env + local_link;
    NkRow row{};
    uint32_t dof = ~0u;
    row_penetration[rs] = 0.0f;
    lambda[rs] = 0.0f;
    const float friction = state.joint_frictionloss[link];
    if (JointDofCount(state.joint_type[link]) == 1u && friction > 0.0f && dt > 0.0f) {
        const uint32_t articulation = state.link_to_articulation[link];
        row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kVelocityOnly;
        row.group_first = rs;
        row.group_normal_count = 1u;
        row.env = env;
        row.lower = -friction * dt;
        row.upper = friction * dt;
        row.a.kind = kNkSideArtic;
        row.a.index = articulation;
        if (model.joint_law_source[link] == static_cast<uint32_t>(constraint::LawSource::MuJoCo)) {
            const float* reference = model.joint_friction_reference + size_t{link} * 7u;
            dof = LocalDofIndexDevice(state, state.articulation_link_offset[articulation], link);
            const float invweight = model.dof_invweight0[size_t{articulation} * dof_stride + dof];
            const auto compliant = constraint::ComputeCompliantRow(reference, reference + 2u,
                0.0f, 0.0f, 0.0f, invweight, dt, refsafe);
            const auto discrete = constraint::DiscretizeCompliantRow(compliant, dt);
            row.flags |= nk::nk_row_flags::kMuJoCo;
            row.compliance_alpha = discrete.R;
            data.row_reference_velocity_gain[rs] = discrete.reference_gain;
            data.row_invweight[rs] = invweight;
            StoreCompliantSpring(data.row_compliant_storage, rs, 0.0f, 0.0f, compliant.damping);
        }
        CountJointRow(row_count, env);
    }
    PublishJointRow(row, rs, dof, 1.0f, urows, chain_jacobian, dof_stride,
                    row_cj_link, row_cj_link_b, mimic, state, link);
}

// An actuator's bounded effort is a fixed impulse with J = e_joint; its implicit
// dissipation is folded into the articulation mass instead.
__device__ void EmitJointDriveRows(
    uint32_t link, const ArticulationDeviceState& state, float dt, uint32_t base_link_count,
    uint32_t rows_per_env, uint32_t first_row, uint32_t dof_stride,
    const float* command, const float* lower, const float* upper,
    NkRow* urows, float* lambda, float* chain_jacobian,
    uint32_t* row_cj_link, uint32_t* row_cj_link_b,
    float* row_penetration, uint32_t* row_count, bool mimic) {
    const uint32_t env = link / base_link_count;
    const uint32_t local = link - env * base_link_count;
    const uint32_t slot = env * rows_per_env + first_row + local;
    NkRow row{};
    uint32_t dof = ~0u;
    row_penetration[slot] = lambda[slot] = 0.0f;
    if (JointDofCountDevice(state.joint_type[link]) == 1u &&
        fminf(fmaxf(command[link], lower[link]), upper[link]) != 0.0f) {
        const uint32_t articulation = state.link_to_articulation[link];
        row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kVelocityOnly;
        row.group_first = slot;
        row.group_normal_count = 1u;
        row.env = env;
        row.a.kind = kNkSideArtic;
        row.a.index = articulation;
        const float effort = fminf(fmaxf(command[link], lower[link]), upper[link]);
        row.lower = row.upper = effort * dt;
        // The row admits one impulse, so the first sweep already descends against it.
        lambda[slot] = row.lower;
        CountJointRow(row_count, env);
    }
    PublishJointRow(row, slot, dof, 1.0f, urows, chain_jacobian, dof_stride,
                    row_cj_link, row_cj_link_b, mimic, state, link);
}

// Joint slots use a flat grid. Every lane owns its full Jacobian row.
__global__ void EmitJointRowsKernel(
    ArticulationDeviceState state, AssembleRowsParams p, ModelView model,
    const float* lower_limits, const float* upper_limits, const uint8_t* limit_flags,
    DataView data) {
    const uint32_t L = p.base_link_count;
    const uint32_t limit_rows = p.joint_limit_rows_per_env;
    const uint32_t friction_rows = p.joint_friction_rows_per_env;
    const uint32_t slots = limit_rows + friction_rows + p.joint_drive_rows_per_env;
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= p.env_count * slots) return;
    // Group equal row laws so most warps execute a single emission routine.
    uint32_t env, local, kind;
    const uint32_t limits = p.env_count * limit_rows;
    const uint32_t frictions = p.env_count * friction_rows;
    if (id < limits) {
        env = id / limit_rows;
        const uint32_t slot = id % limit_rows;
        local = slot / 2u;
        kind = slot & 1u;
        if (limit_rows < L * 2u) return;
    } else if (id - limits < frictions) {
        env = (id - limits) / friction_rows;
        local = (id - limits) % friction_rows;
        kind = 2u;
        if (friction_rows < L) return;
    } else {
        env = (id - limits - frictions) / p.joint_drive_rows_per_env;
        local = (id - limits - frictions) % p.joint_drive_rows_per_env;
        kind = 3u;
        if (p.joint_drive_rows_per_env < L) return;
    }
    if (local >= L) return;
    const bool mimic = p.mimic_couplings_per_env > 0u;
    auto* const urows = reinterpret_cast<NkRow*>(data.urows);
    const uint32_t link = env * L + local;
    if (kind < 2u)
        EmitJointLimitRow(link, kind, state, model, data, p.refsafe, lower_limits, upper_limits, limit_flags,
            p.dt, p.baumgarte_max_velocity, p.position_pass != 0u,
            L, p.rows_per_env, p.contact_rows_per_env, p.max_dof,
            urows, data.lambda, data.chain_jacobian, data.row_cj_link,
            data.row_cj_link_b, data.row_penetration, data.row_count, mimic);
    else if (kind == 2u)
        EmitJointFrictionRows(link, state, p.dt, model, data, p.refsafe, L, p.rows_per_env,
            p.contact_rows_per_env + limit_rows, p.max_dof,
            urows, data.lambda, data.chain_jacobian, data.row_cj_link,
            data.row_cj_link_b, data.row_penetration, data.row_count, mimic);
    else
        EmitJointDriveRows(link, state, p.dt, L, p.rows_per_env,
            p.contact_rows_per_env + limit_rows + friction_rows,
            p.max_dof, data.drive_command, data.drive_lower, data.drive_upper,
            urows, data.lambda, data.chain_jacobian, data.row_cj_link,
            data.row_cj_link_b, data.row_penetration, data.row_count, mimic);
}

// Point couplings of a block's rows on the endpoint all three share, in one pass over its terms;
// each sum adds terms in the order a pairwise merge does. Order: 11, 22, 01, 02, 12.
__device__ void SharedPointCouplings(const PointMassView& points, const NkRowSide& side,
                                     const math::Vec3 (&jlin)[3], float (&coupling)[5]) {
    for (uint32_t c = 0u; c < 5u; ++c) coupling[c] = 0.0f;
    const uint32_t count = points.Count(side);
    const bool endpoint = side.kind == nk::kNkSidePointEndpoint;
    const auto* entries = endpoint ? points.terms + points.ranges[side.index].first : nullptr;
    nk::PointEndpointProjection projections[3];
    if (endpoint)
        for (uint32_t r = 0u; r < 3u; ++r)
            projections[r] = nk::ProjectPointEndpoint(entries, count, jlin[r]);
    for (uint32_t term = 0u; term < count; ++term) {
        uint32_t kind = side.kind, index = side.index;
        math::Vec3 u[3] = {jlin[0], jlin[1], jlin[2]};
        if (endpoint) {
            const auto& entry = entries[term];
            kind = entry.kind;
            index = entry.index;
            for (uint32_t r = 0u; r < 3u; ++r) u[r] = projections[r].At(entries, term, jlin[r]);
        }
        if (points.InverseMass(kind) == nullptr) continue;
        coupling[0] += points.Quad(kind, index, u[1], u[1]);
        coupling[1] += points.Quad(kind, index, u[2], u[2]);
        coupling[2] += points.Quad(kind, index, u[0], u[1]);
        coupling[3] += points.Quad(kind, index, u[0], u[2]);
        coupling[4] += points.Quad(kind, index, u[1], u[2]);
    }
}

// Tangent rows a block normal owns.
__device__ bool BlockTangentRows(const NkRow* urows, uint32_t normal_row, const NkRow& normal,
                                 uint32_t (&tangent)[2]) {
    if (!(normal.flags & nk::nk_row_flags::kActive) ||
        !(normal.flags & nk::nk_row_flags::kBlockNormal))
        return false;
    const uint32_t point = (normal_row - normal.group_first) % normal.group_normal_count;
    tangent[0] = normal.group_first + normal.group_normal_count + point;
    tangent[1] = normal.group_first + 2u * normal.group_normal_count + point;
    return (urows[tangent[0]].flags & nk::nk_row_flags::kBlockTangent) &&
           (urows[tangent[1]].flags & nk::nk_row_flags::kBlockTangent);
}

__device__ float ContactReferenceVelocity(
    const NkRow& row, uint32_t rs, uint32_t dof_stride,
    const float* chain_jacobian, const float* chain_jacobian_b,
    const float* step_qdot, const math::Vec3* step_body_linear,
    const math::Vec3* step_body_angular, const math::Vec3* step_particle,
    PointMassView point_masses) {
    float velocity = 0.0f;
    const NkRowSide sides[2] = {row.a, row.b};
    for (uint32_t s = 0; s < 2u; ++s) {
        const NkRowSide& side = sides[s];
        if (side.kind == kNkSideArtic) {
            const float* J = (s == 0u ? chain_jacobian : chain_jacobian_b) +
                             static_cast<size_t>(rs) * dof_stride;
            const float* velocity_tile = step_qdot +
                                         static_cast<size_t>(side.index) * dof_stride;
            for (uint32_t d = 0; d < dof_stride; ++d) velocity += J[d] * velocity_tile[d];
        } else if (side.kind == kNkSideRigid) {
            velocity += Dot3(side.jlin, step_body_linear[side.index]) +
                        Dot3(side.jang, step_body_angular[side.index]);
        } else if (PointMassView::IsPointSide(side.kind)) {
            for (uint32_t i = 0u; i < point_masses.Count(side); ++i) {
                const auto term = point_masses.At(side, i);
                if (term.kind == kNkSideParticle && step_particle != nullptr)
                    velocity += Dot3(term.jacobian, step_particle[term.index]);
            }
        }
    }
    return velocity;
}

// Prepares contact compliance, initial-velocity forcing and diagnostic block responses.
template <bool Response>
__global__ void PrepareContactRowsKernel(
    NkRow* __restrict__ urows,
    math::SymmetricMat3* __restrict__ contact_response,
    const float* __restrict__ chain_jacobian,
    const float* __restrict__ mass_factor,
    const float* __restrict__ chain_jacobian_b,
    const float* __restrict__ body_inv_mass,
    const math::SymmetricMat3* __restrict__ body_world_inv_inertia,
    PointMassView point_masses,
    const float* __restrict__ row_reference_velocity_gain,
    const float* __restrict__ step_qdot,
    const math::Vec3* __restrict__ step_body_linear,
    const math::Vec3* __restrict__ step_body_angular,
    const math::Vec3* __restrict__ step_particle,
    float* __restrict__ row_compliant_storage,
    uint32_t total_rows, uint32_t dof_stride, float dt, VertexBlockLayout vertex_blocks,
    uint32_t rows_per_env, uint32_t contact_rows_per_env, uint32_t measure,
    const uint32_t* __restrict__ contact_row_extent) {
    const uint32_t rs = blockIdx.x * blockDim.x + threadIdx.x;
    if (rs >= total_rows) return;
    // Contact rows past the active bound have no work.
    const uint32_t env_row = rs % rows_per_env;
    if (env_row < contact_rows_per_env &&
        env_row >= ContactRowBound(contact_row_extent, rs / rows_per_env, contact_rows_per_env)) return;
    if (!(urows[rs].flags & nk::nk_row_flags::kActive)) {
        return;
    }
    NkRow& row = urows[rs];
    if (TouchesVertexBlock(row.a, point_masses, vertex_blocks) ||
        TouchesVertexBlock(row.b, point_masses, vertex_blocks))
        row.flags |= nk::nk_row_flags::kVertexBlock;
    float initial_velocity = 0.0f;
    if (row.flags & nk::nk_row_flags::kMuJoCo) {
        initial_velocity = ContactReferenceVelocity(
            row, rs, dof_stride, chain_jacobian, chain_jacobian_b,
            step_qdot, step_body_linear, step_body_angular, step_particle, point_masses);
        row.rhs += row_reference_velocity_gain[rs] * initial_velocity;
    }
    if constexpr (!Response) return;
    const bool respond = measure != 0u &&
        (row.flags & (nk::nk_row_flags::kBlockNormal | nk::nk_row_flags::kContactNormal));
    const bool book = row_compliant_storage != nullptr && (row.flags & nk::nk_row_flags::kMuJoCo);
    if (!respond && !book) return;
    uint32_t tangent_rows[2] = {0u, 0u};
    const bool block = respond && BlockTangentRows(urows, rs, row, tangent_rows);
    const uint32_t tangent1_row = tangent_rows[0], tangent2_row = tangent_rows[1];
    // Pairs 11, 22, 01, 02, 12 of the normal and its tangents.
    SharedSideCoupling shared[5];
    if (block) {
        const NkRow& tangent1 = urows[tangent1_row];
        const NkRow& tangent2 = urows[tangent2_row];
        for (uint32_t s = 0u; s < 2u; ++s) {
            const NkRowSide& side = s == 0u ? row.a : row.b;
            const NkRowSide& side1 = s == 0u ? tangent1.a : tangent1.b;
            const NkRowSide& side2 = s == 0u ? tangent2.a : tangent2.b;
            if (!PointMassView::IsPointSide(side.kind) || side1.kind != side.kind ||
                side1.index != side.index || side2.kind != side.kind || side2.index != side.index)
                continue;
            float coupling[5];
            SharedPointCouplings(point_masses, side, {side.jlin, side1.jlin, side2.jlin}, coupling);
            for (uint32_t c = 0u; c < 5u; ++c) {
                shared[c].known |= 1u << s;
                shared[c].value[s] = coupling[c];
            }
        }
    }
    // The normal and each tangent reuse a forward solve per articulated side.
    extern __shared__ float forward_sides[];
    float* const storage = forward_sides + size_t{threadIdx.x} * 6u * dof_stride;
    const RowForward forward = ForwardRowSides(row, rs, chain_jacobian, chain_jacobian_b, mass_factor,
                                               dof_stride, storage);
    float diagonal = PairDrivenRowCoupling(
        row, forward, row, forward, mass_factor, body_inv_mass, body_world_inv_inertia, point_masses,
        dof_stride);
    if (book) {
        row_compliant_storage[size_t{rs} * 4u + 3u] = diagonal;
    }
    if (!respond) return;
    diagonal += row.compliance_alpha;
    if (!block) {
        contact_response[rs] = {diagonal, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        return;
    }
    const NkRow& tangent1 = urows[tangent1_row];
    const NkRow& tangent2 = urows[tangent2_row];
    const RowForward forward1 = ForwardRowSides(tangent1, tangent1_row, chain_jacobian, chain_jacobian_b,
                                                mass_factor, dof_stride, storage + size_t{2u} * dof_stride);
    const RowForward forward2 = ForwardRowSides(tangent2, tangent2_row, chain_jacobian, chain_jacobian_b,
                                                mass_factor, dof_stride, storage + size_t{4u} * dof_stride);
    const float k00 = diagonal;
    const float k11 = PairDrivenRowCoupling(
        tangent1, forward1, tangent1, forward1, mass_factor, body_inv_mass,
        body_world_inv_inertia, point_masses, dof_stride, shared[0]) + tangent1.compliance_alpha;
    const float k22 = PairDrivenRowCoupling(
        tangent2, forward2, tangent2, forward2, mass_factor, body_inv_mass,
        body_world_inv_inertia, point_masses, dof_stride, shared[1]) + tangent2.compliance_alpha;
    const float k01 = 0.5f * (
        PairDrivenRowCoupling(row, forward, tangent1, forward1, mass_factor, body_inv_mass,
                              body_world_inv_inertia, point_masses, dof_stride, shared[2]) +
        PairDrivenRowCoupling(tangent1, forward1, row, forward, mass_factor, body_inv_mass,
                              body_world_inv_inertia, point_masses, dof_stride, shared[2]));
    const float k02 = 0.5f * (
        PairDrivenRowCoupling(row, forward, tangent2, forward2, mass_factor, body_inv_mass,
                              body_world_inv_inertia, point_masses, dof_stride, shared[3]) +
        PairDrivenRowCoupling(tangent2, forward2, row, forward, mass_factor, body_inv_mass,
                              body_world_inv_inertia, point_masses, dof_stride, shared[3]));
    const float k12 = 0.5f * (
        PairDrivenRowCoupling(tangent1, forward1, tangent2, forward2, mass_factor, body_inv_mass,
                              body_world_inv_inertia, point_masses, dof_stride, shared[4]) +
        PairDrivenRowCoupling(tangent2, forward2, tangent1, forward1, mass_factor, body_inv_mass,
                              body_world_inv_inertia, point_masses, dof_stride, shared[4]));
    contact_response[rs] = {k00, k11, k22, k01, k02, k12};
}

__device__ bool ContactRowOffsets(uint32_t env, uint32_t slot, uint32_t point,
    uint32_t slots_per_env, const uint32_t* ranges, uint32_t* normal_row,
    uint32_t* tangent1_row, uint32_t* tangent2_row) {
    const auto range = nkops::ContactRowRangeFor(ranges, env * slots_per_env + slot);
    if (point >= range.points) return false;
    *normal_row = range.first + point;
    *tangent1_row = range.first + range.points + point;
    *tangent2_row = range.first + 2u * range.points + point;
    return true;
}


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

Status OpSnapshotStepVelocity(const ModelView& model, const DataView& data,
                              const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const SnapshotStepVelocityParams*>(params);
    if (p == nullptr || p->env_count == 0u) return Status::Failed;
    if (p->articulation_count > 0u && p->max_dof > 0u) {
        constexpr uint32_t block_size = 128u;
        const uint32_t total = p->articulation_count * p->max_dof;
        const auto state = MakeArticulationDeviceState(
            model, data, p->base_link_count * p->env_count, p->articulation_count);
        LaunchCuda(PackQdotFlatMultiKernel, dim3((total + block_size - 1u) / block_size),
                   dim3(block_size), 0u, stream, state, p->max_dof, data.step_qdot_flat);
    }
    const size_t bodies = static_cast<size_t>(p->total_body_count) * sizeof(math::Vec3);
    WordSpans snapshot;
    snapshot.Copy(data.step_body_linear_velocity, data.body_linear_velocity, bodies);
    snapshot.Copy(data.step_body_angular_velocity, data.body_angular_velocity, bodies);
    snapshot.Copy(data.step_particle_velocity, data.particle_vel,
                  static_cast<size_t>(p->total_particle_count) * sizeof(math::Vec3));
    if (LaunchWordSpans(snapshot, stream) != cudaSuccess) return Status::Failed;
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

Status OpAssembleRowsPairDriven(const ModelView& model, const DataView& data,
                                const AssembleRowsParams* p, cudaStream_t stream) {
    if (p->env_count == 0u || p->rows_per_env == 0u) {
        return Status::Ok;
    }
    constexpr uint32_t kBlockSize = kContactRowsBlock;
    const uint32_t total_rows = p->env_count * p->rows_per_env;
    const uint32_t full_slots = std::min(p->full_row_slot_count, p->union_slot_count);
    const uint32_t rigid_rows = p->contact_rows_per_env -
        (p->union_slot_count - full_slots) * nk::kPairDrivenParticleRowsPerSlot;
    if (full_slots <= 32u) {
        constexpr uint32_t warps = kBlockSize / 32u;
        LaunchCuda(InitializeWarpRangesKernel, dim3((p->env_count + warps - 1u) / warps),
                   dim3(kBlockSize), 0u, stream, data.ucontact_count, p->union_slot_count, full_slots,
                   p->rows_per_env, p->contact_rows_per_env, data.ucontact_row_range,
                   data.row_count, data.contact_row_extent, data.contact_material, p->env_count);
    } else {
        const bool wide = full_slots > 2048u;
        auto kernel = wide ? InitializePairDrivenRangesKernel<1024u, 8u> :
            full_slots <= 256u ? InitializePairDrivenRangesKernel<128u, 2u> :
                                 InitializePairDrivenRangesKernel<256u, 4u>;
        const uint32_t threads = wide ? 1024u : full_slots <= 256u ? 128u : 256u;
        LaunchCuda(kernel, dim3(p->env_count), dim3(threads), 0u, stream,
                   data.ucontact_count, p->union_slot_count, full_slots,
                   p->rows_per_env, p->contact_rows_per_env, data.ucontact_row_range,
                   data.row_count, data.contact_row_extent, data.contact_material);
    }
    LaunchCuda(ClearPairDrivenRowsKernel,
               dim3((total_rows + kBlockSize - 1u) / kBlockSize), dim3(kBlockSize), 0u, stream,
               total_rows, p->rows_per_env, p->contact_rows_per_env,
               p->union_slot_count, full_slots, rigid_rows, data.contact_row_extent,
               data.ucontact_row_range, reinterpret_cast<NkRow*>(data.urows),
               data.lambda, data.row_cj_link, data.row_cj_link_b, data.row_penetration,
               data.row_invweight, data.contact_material);
    const bool has_artic = p->max_dof > 0u && p->articulation_count > 0u;
    const uint32_t artics_per_env =
        (p->articulation_count > 0u && p->env_count > 0u)
            ? (p->articulation_count / p->env_count) : 0u;

    // Pack each articulation's actual DOFs into its padded flat velocity tile.
    if (has_artic) {
        const uint32_t total = p->articulation_count * p->max_dof;
        const uint32_t blocks = (total + kBlockSize - 1u) / kBlockSize;
        const auto state = MakeArticulationDeviceState(
            model, data, p->total_link_count, p->articulation_count);
        LaunchCuda(PackQdotFlatMultiKernel, dim3(blocks), dim3(kBlockSize), 0u, stream,
                   state, p->max_dof, data.qdot_flat);
    }

    // Assemble contact rows from the unified manifold.
    if (p->union_slot_count > 0u) {
        const uint32_t total = p->env_count * p->union_slot_count;
        const uint32_t blocks = (total - 1u) / (kBlockSize * kManifoldItems) + 1u;
        LaunchCuda(EmitPairDrivenRowsKernel, dim3(blocks), dim3(kBlockSize), 0u, stream,
                   static_cast<const uint32_t*>(data.ucontact_count), data.ucontact_row_range,
                   static_cast<const math::Vec3*>(data.ucontact_point),
                   static_cast<const math::Vec3*>(data.ucontact_witness_a),
                   static_cast<const math::Vec3*>(data.ucontact_witness_b),
                   static_cast<const math::Vec3*>(data.ucontact_normal),
                   static_cast<const float*>(data.ucontact_depth),
                   static_cast<const uint32_t*>(data.ucontact_a),
                   static_cast<const uint32_t*>(data.ucontact_b),
                   static_cast<const uint32_t*>(data.ucontact_a_kind),
                   static_cast<const uint32_t*>(data.ucontact_b_kind),
                   data.ucontact_law, data.ucontact_friction,
                   static_cast<const math::Transform*>(data.body_pose),
                   static_cast<const math::Transform*>(data.body_inertial_frame),
                   static_cast<const float*>(model.shape_table),
                   static_cast<const uint32_t*>(model.body_to_link),
                   static_cast<const uint32_t*>(model.body_to_articulation),
                   static_cast<const uint32_t*>(model.body_collidable_body),
                   model.link_body,
                   model.body_invweight0,
                   static_cast<const float*>(data.mat_buckets),
                   p->num_material_buckets,
                   static_cast<const uint64_t*>(model.contact_pair_keys),
                   static_cast<const uint32_t*>(model.contact_pair_profiles), p->contact_pairs,
                   data.contact_material,
                   p->particles_per_env, p->grid_nodes_per_env,
                   p->point_endpoints_per_env, p->point_endpoint_terms_per_env,
                   data.point_endpoint_ranges, data.point_endpoint_terms,
                   static_cast<const float*>(model.particle_friction),
                   p->solref[0], p->solref[1],
                   p->solimp[0], p->solimp[1], p->solimp[2], p->solimp[3], p->solimp[4],
                   p->dt, p->impratio, p->refsafe, p->cone, p->overlap_recovery_velocity,
                   p->position_pass != 0u,
                   p->env_count, p->union_slot_count, p->rows_per_env,
                   p->full_row_slot_count, p->ogc_slot_count,
                   p->bodies_per_env, p->base_link_count, artics_per_env,
                   reinterpret_cast<NkRow*>(data.urows), data.lambda,
                   data.row_cj_link, data.row_cj_point,
                   data.row_cj_link_b, data.row_cj_point_b,
                   data.row_count, data.row_penetration, data.row_reference_velocity_gain,
                   data.row_invweight, data.row_compliant_storage, data.env_status,
                   data.contact_row_extent);
    }

    if (has_artic && p->base_link_count > 0u &&
        (p->joint_limit_rows_per_env >= p->base_link_count * 2u ||
         p->joint_friction_rows_per_env >= p->base_link_count ||
         p->joint_drive_rows_per_env >= p->base_link_count)) {
        const auto state = MakeArticulationDeviceState(model, data, p->total_link_count, p->articulation_count);
        const uint32_t slots = p->joint_limit_rows_per_env + p->joint_friction_rows_per_env +
                               p->joint_drive_rows_per_env;
        LaunchCuda(EmitJointRowsKernel, dim3((p->env_count * slots + kBlockSize - 1u) / kBlockSize),
                   dim3(kBlockSize), 0u, stream,
                   state, *p, model, model.joint_limit_lower, model.joint_limit_upper,
                   model.joint_limit_flags, data);
    }

    if (has_artic) {
        const auto state = MakeArticulationDeviceState(model, data, p->total_link_count, p->articulation_count);
        const uint32_t tiles = p->contact_rows_per_env == 0u ? 0u :
            p->env_count * ((p->contact_rows_per_env - 1u) / 32u + 1u);
        if (tiles > 0u)
            LaunchCuda(ComputeContactChainJacobianKernel,
                       dim3((tiles - 1u) / (kBlockSize / 32u) + 1u), dim3(kBlockSize), 0u, stream,
                       state, data, p->env_count, p->rows_per_env, p->contact_rows_per_env,
                       p->max_dof, p->total_link_count / p->env_count);
        const uint32_t blocks = (total_rows + kBlockSize - 1u) / kBlockSize;
        // With mimic couplings the rows act on the reduced coordinates MimicReduce prepared.
        const bool mimic = p->mimic_couplings_per_env > 0u;
        if (mimic) {
            LaunchCuda(FoldMimicJacobianKernel<false>, dim3(blocks), dim3(kBlockSize), 0u, stream,
                       reinterpret_cast<const NkRow*>(data.urows),
                       static_cast<const uint32_t*>(data.mimic_root_dof),
                       static_cast<const float*>(data.mimic_root_scale),
                       total_rows, p->max_dof, data.chain_jacobian);
            LaunchCuda(FoldMimicJacobianKernel<true>, dim3(blocks), dim3(kBlockSize), 0u, stream,
                       reinterpret_cast<const NkRow*>(data.urows),
                       static_cast<const uint32_t*>(data.mimic_root_dof),
                       static_cast<const float*>(data.mimic_root_scale),
                       total_rows, p->max_dof, data.chain_jacobian_b);
        }
    }

    // Both endpoints contribute to contact preparation and diagnostic response.
    {
        const bool response = p->measure_contact_response != 0u || data.row_compliant_storage != nullptr;
        const uint32_t threads = !response || p->max_dof <= 16u ? kBlockSize : p->max_dof <= 32u ? 64u : 32u;
        const size_t bytes = response ? size_t{threads} * 6u * p->max_dof * sizeof(float) : 0u;
        const uint32_t blocks = (total_rows + threads - 1u) / threads;
        LaunchCuda(response ? PrepareContactRowsKernel<true> : PrepareContactRowsKernel<false>,
                   dim3(blocks), dim3(threads), bytes,
                   stream, reinterpret_cast<NkRow*>(data.urows),
                   data.row_contact_response,
                   static_cast<const float*>(data.chain_jacobian),
                   static_cast<const float*>(data.m_factor),
                   static_cast<const float*>(data.chain_jacobian_b),
                   static_cast<const float*>(data.body_inv_mass),
                   static_cast<const math::SymmetricMat3*>(data.body_world_inv_inertia),
                   PointMasses(data),
                   data.row_reference_velocity_gain, data.step_qdot_flat, data.step_body_linear_velocity,
                   data.step_body_angular_velocity, data.step_particle_velocity,
                   data.row_compliant_storage,
                   total_rows, p->max_dof, p->dt, p->vertex_blocks, p->rows_per_env,
                   p->contact_rows_per_env, p->measure_contact_response, data.contact_row_extent);
    }
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::Failed;
}

// --- op entry point ---------------------------------------------------------

Status OpAssembleRows(const ModelView& model, const DataView& data,
                      const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const AssembleRowsParams*>(params);
    if (p == nullptr) {
        return Status::Failed;
    }
    return p->family == kContactFamilyPairDriven
        ? OpAssembleRowsPairDriven(model, data, p, stream) : Status::Failed;
}

} // namespace

uint64_t ContactCacheScratchBytes(uint32_t point_count, uint32_t env_count) {
    return contact_cache::ScratchBytes(point_count, env_count);
}

uint64_t ArticulationThreadStackBytes(uint32_t) {
    return 512u;
}

void RegisterNkAssembleRowsOps() {
    SetCudaOp(NkOp::SnapshotStepVelocity, &OpSnapshotStepVelocity);
    SetCudaOp(NkOp::AssembleRows, &OpAssembleRows);
    SetCudaOp(NkOp::ContactWarmStart, &OpContactWarmStart);
}

} // namespace nuka::phi
