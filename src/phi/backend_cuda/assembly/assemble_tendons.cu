// Unified PAL-SSN row assembly for spatial tendon elasticity, limits, friction, and actuators.

#include <cuda_runtime.h>

#include "constraint/solref_solimp.hpp"
#include "nk/model/spatial_tendon.hpp"
#include "phi/backend_cuda/assembly/assemble_internal.cuh"
#include "phi/backend_cuda/assembly/union_types.cuh"
#include "phi/backend_cuda/launch.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::nkops;
using namespace ::nuka::phi::assembly_detail;

__device__ inline void PublishTendonRow(
    uint32_t rs, uint32_t env, uint32_t tendon_gid, const nk::TendonDesc& desc,
    float scale, NkRow row, const AssembleRowsParams& p, const DataView& data) {
    auto* const urows = reinterpret_cast<NkRow*>(data.urows);
    data.row_cj_link[rs] = kInvalidLink;
    data.row_cj_link_b[rs] = kInvalidLink;
    row.group_first = rs;
    row.group_normal_count = 1u;
    row.env = env;

    if ((row.flags & nk::nk_row_flags::kActive) != 0u) {
        const float* const rj = data.tendon_rigid_j != nullptr
            ? data.tendon_rigid_j + size_t{tendon_gid} * 12u : nullptr;

        if (desc.owner_a_kind == nk::kNkSideArtic) {
            row.a.kind = nk::kNkSideArtic;
            row.a.index = env * p.articulations_per_env + desc.owner_a_index;
            const float* const src = data.tendon_jacobian_a + size_t{tendon_gid} * p.max_dof;
            float* const dst = data.chain_jacobian + size_t{rs} * p.max_dof;
            for (uint32_t d = 0u; d < p.max_dof; ++d) dst[d] = scale * src[d];
        } else if (desc.owner_a_kind == nk::kNkSideRigid && rj != nullptr) {
            row.a.kind = nk::kNkSideRigid;
            row.a.index = env * p.bodies_per_env + desc.owner_a_index;
            row.a.jlin = {scale * rj[0], scale * rj[1], scale * rj[2]};
            row.a.jang = {scale * rj[3], scale * rj[4], scale * rj[5]};
        } else {
            row.a.kind = nk::kNkSideStatic;
            row.a.index = ~0u;
        }

        if (desc.owner_b_kind == nk::kNkSideArtic) {
            row.b.kind = nk::kNkSideArtic;
            row.b.index = env * p.articulations_per_env + desc.owner_b_index;
            const float* const src = data.tendon_jacobian_b + size_t{tendon_gid} * p.max_dof;
            float* const dst = data.chain_jacobian_b + size_t{rs} * p.max_dof;
            for (uint32_t d = 0u; d < p.max_dof; ++d) dst[d] = scale * src[d];
        } else if (desc.owner_b_kind == nk::kNkSideRigid && rj != nullptr) {
            row.b.kind = nk::kNkSideRigid;
            row.b.index = env * p.bodies_per_env + desc.owner_b_index;
            row.b.jlin = {scale * rj[6], scale * rj[7], scale * rj[8]};
            row.b.jang = {scale * rj[9], scale * rj[10], scale * rj[11]};
        } else {
            row.b.kind = nk::kNkSideStatic;
            row.b.index = ~0u;
        }
    }
    urows[rs] = row;
}

__global__ void EmitSpatialTendonRowsKernel(
    ModelView model, DataView data, AssembleRowsParams p) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = p.env_count * p.spatial_tendons_per_env;
    if (gid >= total) return;

    const uint32_t env = gid / p.spatial_tendons_per_env;
    const uint32_t tid = gid - env * p.spatial_tendons_per_env;
    const nk::TendonDesc desc = model.tendon_descs[tid];
    const nk::TendonRowSlots slots = nk::ResolveTendonRowSlots(desc);
    const uint32_t row_base = env * p.rows_per_env + p.first_tendon_row;
    const bool has_owner = desc.owner_a_kind != nk::kNkSideStatic || desc.owner_b_kind != nk::kNkSideStatic;
    const float L = data.tendon_length[gid];
    const float invw = data.tendon_invweight0 != nullptr ? data.tendon_invweight0[gid] : 0.0f;
    const float dt = p.dt;

    if (slots.elastic != nk::kInvalidTendonIndex) {
        const uint32_t rs = row_base + slots.elastic;
        data.lambda[rs] = 0.0f;
        data.row_penetration[rs] = 0.0f;
        data.row_reference_velocity_gain[rs] = 0.0f;
        data.row_invweight[rs] = 0.0f;
        NkRow row{};
        if (has_owner && dt > 0.0f) {
            float k_eff = desc.stiffness;
            float b_eff = desc.damping;
            float l_ref = desc.spring_length[0];
            float lo = -kFltMax;
            float hi = kFltMax;
            if ((desc.flags & nk::kTendonFlagUnilateralSpring) != 0u) {
                l_ref = desc.spring_length[1];
                if (k_eff > 0.0f && L < l_ref) b_eff = 0.0f;
                lo = 0.0f;
                hi = kFltMax;
            } else if (desc.spring_length[0] < desc.spring_length[1]) {
                if (L > desc.spring_length[1]) {
                    l_ref = desc.spring_length[1];
                    lo = 0.0f;
                    hi = kFltMax;
                } else if (L < desc.spring_length[0]) {
                    l_ref = desc.spring_length[0];
                    lo = -kFltMax;
                    hi = 0.0f;
                } else {
                    k_eff = 0.0f;
                    l_ref = L;
                }
            }
            const float denom = dt * k_eff + b_eff;
            if (denom > 0.0f) {
                row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kVelocityOnly |
                            nk::nk_row_flags::kTendonElastic;
                row.compliance_alpha = 1.0f / (dt * denom);
                row.rhs = k_eff * (L - l_ref) / (dt * denom);
                row.lower = lo;
                row.upper = hi;
            }
        }
        PublishTendonRow(rs, env, gid, desc, -1.0f, row, p, data);
    }

    if (slots.limit_lower != nk::kInvalidTendonIndex) {
        const bool mujoco = (desc.flags & nk::kTendonFlagMuJoCoLimit) != 0u;
        const bool distinct_bounds = desc.range[0] < desc.range[1];
        const bool lower_nearest = (L - desc.range[0]) <= (desc.range[1] - L);
        for (uint32_t side = 0u; side < 2u; ++side) {
            const uint32_t rs = row_base + (side == 0u ? slots.limit_lower : slots.limit_upper);
            data.lambda[rs] = 0.0f;
            data.row_penetration[rs] = 0.0f;
            data.row_reference_velocity_gain[rs] = 0.0f;
            data.row_invweight[rs] = 0.0f;
            NkRow row{};
            const float scale = side == 0u ? 1.0f : -1.0f;
            if (has_owner && dt > 0.0f) {
                const float signed_dist = side == 0u ? (L - desc.range[0]) : (desc.range[1] - L);
                if (mujoco) {
                    const float pos = signed_dist - desc.margin;
                    const bool chosen = !distinct_bounds || (lower_nearest == (side == 0u));
                    if (pos < 0.0f && chosen) {
                        const auto compliant = constraint::ComputeCompliantRow(
                            desc.solref_limit, desc.solimp_limit, pos, pos, 0.0f, invw, dt, p.refsafe);
                        const auto discrete = constraint::DiscretizeCompliantRow(compliant, dt);
                        row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kTendonLimit |
                                    nk::nk_row_flags::kMuJoCo;
                        row.rhs = discrete.bias;
                        row.compliance_alpha = discrete.R;
                        row.lower = 0.0f;
                        row.upper = kFltMax;
                        data.row_reference_velocity_gain[rs] = discrete.reference_gain;
                        data.row_invweight[rs] = invw;
                        StoreCompliantSpring(data.row_compliant_storage, rs, compliant.spring, pos, compliant.damping);
                    }
                } else {
                    const float target_vel = -(p.position_pass != 0u ? fmaxf(signed_dist, 0.0f) : signed_dist) / dt;
                    row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kTendonLimit;
                    row.rhs = fminf(target_vel, p.baumgarte_max_velocity) / dt;
                    row.compliance_alpha = 0.0f;
                    row.lower = 0.0f;
                    row.upper = kFltMax;
                    data.row_penetration[rs] = fmaxf(-signed_dist, 0.0f);
                }
            }
            PublishTendonRow(rs, env, gid, desc, scale, row, p, data);
        }
    }

    if (slots.friction != nk::kInvalidTendonIndex) {
        const uint32_t rs = row_base + slots.friction;
        data.lambda[rs] = 0.0f;
        data.row_penetration[rs] = 0.0f;
        data.row_reference_velocity_gain[rs] = 0.0f;
        data.row_invweight[rs] = 0.0f;
        NkRow row{};
        if (has_owner && desc.frictionloss > 0.0f && dt > 0.0f) {
            row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kVelocityOnly |
                        nk::nk_row_flags::kTendonFriction;
            row.lower = -desc.frictionloss * dt;
            row.upper = desc.frictionloss * dt;
            if ((desc.flags & nk::kTendonFlagMuJoCoFriction) != 0u) {
                const auto compliant = constraint::ComputeCompliantRow(
                    desc.solref_friction, desc.solimp_friction, 0.0f, 0.0f, 0.0f, invw, dt, p.refsafe);
                const auto discrete = constraint::DiscretizeCompliantRow(compliant, dt);
                row.flags |= nk::nk_row_flags::kMuJoCo;
                row.compliance_alpha = discrete.R;
                data.row_reference_velocity_gain[rs] = discrete.reference_gain;
                data.row_invweight[rs] = invw;
                StoreCompliantSpring(data.row_compliant_storage, rs, 0.0f, 0.0f, compliant.damping);
            }
        }
        PublishTendonRow(rs, env, gid, desc, 1.0f, row, p, data);
    }
}

__global__ void EmitTendonActuatorRowsKernel(
    ModelView model, DataView data, AssembleRowsParams p) {
    const uint32_t aid_global = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = p.env_count * p.tendon_actuators_per_env;
    if (aid_global >= total) return;

    const uint32_t env = aid_global / p.tendon_actuators_per_env;
    const uint32_t aid = aid_global - env * p.tendon_actuators_per_env;
    const nk::TendonActuatorDesc act = model.tendon_actuators[aid];
    const nk::TendonDesc desc = model.tendon_descs[act.tendon_index];
    const uint32_t tendon_gid = env * p.spatial_tendons_per_env + act.tendon_index;
    const uint32_t rs = env * p.rows_per_env + p.first_tendon_row + act.row_offset;

    data.lambda[rs] = 0.0f;
    data.row_penetration[rs] = 0.0f;
    data.row_reference_velocity_gain[rs] = 0.0f;
    data.row_invweight[rs] = 0.0f;

    NkRow row{};
    const bool has_owner = desc.owner_a_kind != nk::kNkSideStatic || desc.owner_b_kind != nk::kNkSideStatic;
    const float dt = p.dt;
    if (has_owner && dt > 0.0f && act.gear != 0.0f) {
        float u = data.tendon_ctrl[aid_global];
        if ((act.flags & nk::kTendonActHasCtrlRange) != 0u) {
            u = fminf(fmaxf(u, act.ctrl_range[0]), act.ctrl_range[1]);
        }
        float lo_imp = (act.flags & nk::kTendonActHasForceRange) != 0u ? (act.force_range[0] * dt) : -kFltMax;
        float hi_imp = (act.flags & nk::kTendonActHasForceRange) != 0u ? (act.force_range[1] * dt) : kFltMax;
        if ((act.flags & nk::kTendonActPullOnly) != 0u) {
            if (act.gear > 0.0f) hi_imp = fminf(hi_imp, 0.0f);
            else lo_imp = fmaxf(lo_imp, 0.0f);
        }
        if (lo_imp > hi_imp) lo_imp = hi_imp = 0.0f;

        if (act.mode == nk::kTendonActMotor) {
            const float imp = fminf(fmaxf((act.kp * u + act.bias) * dt, lo_imp), hi_imp);
            if (imp != 0.0f) {
                row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kVelocityOnly |
                            nk::nk_row_flags::kTendonDrive;
                row.lower = imp;
                row.upper = imp;
                data.lambda[rs] = imp;
            }
        } else if (act.mode == nk::kTendonActPosition) {
            const float denom = dt * act.kp + act.kv;
            if (denom > 0.0f) {
                const float L = data.tendon_length[tendon_gid];
                row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kVelocityOnly |
                            nk::nk_row_flags::kTendonDrive;
                row.compliance_alpha = 1.0f / (dt * denom);
                row.rhs = (act.kp * (u - act.gear * L) + act.bias) / (dt * denom);
                row.lower = lo_imp;
                row.upper = hi_imp;
            }
        } else if (act.mode == nk::kTendonActVelocity) {
            if (act.kv > 0.0f) {
                row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kVelocityOnly |
                            nk::nk_row_flags::kTendonDrive;
                row.compliance_alpha = 1.0f / (dt * act.kv);
                row.rhs = (act.kv * u + act.bias) / (dt * act.kv);
                row.lower = lo_imp;
                row.upper = hi_imp;
            }
        }
    }
    PublishTendonRow(rs, env, tendon_gid, desc, act.gear, row, p, data);
}

}  // namespace

namespace assembly_detail {

Status LaunchEmitSpatialTendonRows(
    const ModelView& model, const DataView& data,
    const AssembleRowsParams& p, cudaStream_t stream) {
    if (p.env_count == 0u || p.spatial_tendon_rows_per_env == 0u) return Status::Ok;
    constexpr uint32_t kThreads = 128u;
    if (p.spatial_tendons_per_env > 0u) {
        const uint32_t total_t = p.env_count * p.spatial_tendons_per_env;
        LaunchCuda(EmitSpatialTendonRowsKernel,
                   dim3((total_t + kThreads - 1u) / kThreads), dim3(kThreads),
                   0u, stream, model, data, p);
    }
    if (p.tendon_actuators_per_env > 0u) {
        const uint32_t total_a = p.env_count * p.tendon_actuators_per_env;
        LaunchCuda(EmitTendonActuatorRowsKernel,
                   dim3((total_a + kThreads - 1u) / kThreads), dim3(kThreads),
                   0u, stream, model, data, p);
    }
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::Failed;
}

}  // namespace assembly_detail

}  // namespace nuka::phi
