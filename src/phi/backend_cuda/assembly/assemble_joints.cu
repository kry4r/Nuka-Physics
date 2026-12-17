// Joint limit, friction, and drive row assembly, mimic Jacobian folding, and velocity snapshots.

#include <cuda_runtime.h>

#include "constraint/solref_solimp.hpp"
#include "constraint/solver_contract.hpp"
#include "phi/backend_cuda/assembly/assemble_internal.cuh"
#include "phi/backend_cuda/assembly/union_types.cuh"
#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/common/word_spans.cuh"
#include "phi/backend_cuda/dynamics/articulation_mass.cuh"
#include "phi/backend_cuda/launch.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::nkops;
using namespace ::nuka::phi::assembly_detail;

__forceinline__ __device__ uint32_t JointDofCount(ArticulationJointType type) {
    return JointDofCountDevice(type);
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

}  // namespace

namespace assembly_detail {

Status LaunchPackQdotFlat(const ModelView& model, const DataView& data,
                          uint32_t total_link_count, uint32_t articulation_count,
                          uint32_t max_dof, float* out_qdot_flat, cudaStream_t stream) {
    const uint32_t total = articulation_count * max_dof;
    const uint32_t blocks = (total + kContactRowsBlock - 1u) / kContactRowsBlock;
    const auto state = MakeArticulationDeviceState(model, data, total_link_count, articulation_count);
    LaunchCuda(PackQdotFlatMultiKernel, dim3(blocks), dim3(kContactRowsBlock), 0u, stream,
               state, max_dof, out_qdot_flat);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

Status LaunchEmitJointRows(const ModelView& model, const DataView& data,
                           const AssembleRowsParams& p, cudaStream_t stream) {
    if (p.base_link_count == 0u ||
        (p.joint_limit_rows_per_env < p.base_link_count * 2u &&
         p.joint_friction_rows_per_env < p.base_link_count &&
         p.joint_drive_rows_per_env < p.base_link_count))
        return Status::Ok;
    const auto state = MakeArticulationDeviceState(model, data, p.total_link_count, p.articulation_count);
    const uint32_t slots = p.joint_limit_rows_per_env + p.joint_friction_rows_per_env +
                           p.joint_drive_rows_per_env;
    LaunchCuda(EmitJointRowsKernel, dim3((p.env_count * slots + kContactRowsBlock - 1u) / kContactRowsBlock),
               dim3(kContactRowsBlock), 0u, stream,
               state, p, model, model.joint_limit_lower, model.joint_limit_upper,
               model.joint_limit_flags, data);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

Status LaunchFoldMimicJacobians(const DataView& data, uint32_t total_rows,
                                uint32_t max_dof, cudaStream_t stream) {
    const uint32_t blocks = (total_rows + kContactRowsBlock - 1u) / kContactRowsBlock;
    LaunchCuda(FoldMimicJacobianKernel<false>, dim3(blocks), dim3(kContactRowsBlock), 0u, stream,
               reinterpret_cast<const NkRow*>(data.urows),
               static_cast<const uint32_t*>(data.mimic_root_dof),
               static_cast<const float*>(data.mimic_root_scale),
               total_rows, max_dof, data.chain_jacobian);
    LaunchCuda(FoldMimicJacobianKernel<true>, dim3(blocks), dim3(kContactRowsBlock), 0u, stream,
               reinterpret_cast<const NkRow*>(data.urows),
               static_cast<const uint32_t*>(data.mimic_root_dof),
               static_cast<const float*>(data.mimic_root_scale),
               total_rows, max_dof, data.chain_jacobian_b);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace assembly_detail

uint64_t ArticulationThreadStackBytes(uint32_t) {
    return 512u;
}

void RegisterNkAssembleJointsOps() {
    SetCudaOp(NkOp::SnapshotStepVelocity, &OpSnapshotStepVelocity);
}

}  // namespace nuka::phi
