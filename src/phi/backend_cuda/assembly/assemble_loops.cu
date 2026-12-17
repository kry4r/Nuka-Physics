// Bilateral closed-loop constraint row assembly with midpoint anchors and LCA cancellation.

#include <cuda_runtime.h>

#include "constraint/solref_solimp.hpp"
#include "constraint/solver_contract.hpp"
#include "math/cuda_vec_ops.cuh"
#include "nk/model/loop_closure.hpp"
#include "phi/backend_cuda/assembly/assemble_internal.cuh"
#include "phi/backend_cuda/assembly/union_types.cuh"
#include "phi/backend_cuda/dynamics/articulation_types.cuh"
#include "phi/backend_cuda/dynamics/rigid_types.cuh"
#include "phi/backend_cuda/launch.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::nkops;
using namespace ::nuka::phi::assembly_detail;
namespace mg = ::nuka::math::gpu;

__device__ inline math::Transform ComposeXform(const math::Transform& parent,
                                               const math::Transform& local) {
    math::Transform out;
    out.position = mg::Add(parent.position, mg::RotateByQuatNormalized(parent.rotation, local.position));
    out.rotation = mg::QuatNormalizeRsqrt(mg::QuatMul(parent.rotation, local.rotation), 1.0e-12f);
    return out;
}

__device__ inline math::Quat QuatConj(math::Quat q) {
    return mg::MakeQuat(q.w, -q.x, -q.y, -q.z);
}

__device__ inline math::Quat MidpointQuat(math::Quat qa, math::Quat qb) {
    const float dot = qa.w * qb.w + qa.x * qb.x + qa.y * qb.y + qa.z * qb.z;
    const float s = dot < 0.0f ? -1.0f : 1.0f;
    return mg::QuatNormalizeRsqrt(
        mg::MakeQuat(qa.w + s * qb.w, qa.x + s * qb.x, qa.y + s * qb.y, qa.z + s * qb.z),
        1.0e-12f);
}

// World-frame geodesic rotation error from qb to qa so d/dt theta = omega_a - omega_b.
__device__ inline math::Vec3 RelRotationError(math::Quat qa, math::Quat qb) {
    math::Quat dq = mg::QuatMul(qa, QuatConj(qb));
    if (dq.w < 0.0f) dq = mg::MakeQuat(-dq.w, -dq.x, -dq.y, -dq.z);
    const math::Vec3 v = mg::MakeVec3(dq.x, dq.y, dq.z);
    const float vnorm = mg::Length(v);
    if (vnorm > 1.0e-7f) {
        return mg::Scale(v, 2.0f * atan2f(vnorm, dq.w) / vnorm);
    }
    return mg::Scale(v, 2.0f);
}

__device__ inline void AccumulateChainUntil(
    const ArticulationDeviceState& state, uint32_t articulation, uint32_t offset,
    uint32_t start_link, uint32_t stop_link, uint32_t dof_stride,
    math::Vec3 point, math::Vec3 force, math::Vec3 torque, float* out_row) {
    uint32_t link = start_link;
    while (link != stop_link && link != kInvalidLink) {
        if (JointDofCountDevice(state.joint_type[link]) != 0u) {
            const uint32_t dof_index = LocalDofIndexDevice(state, offset, link);
            AccumulateChainJointForce(state, articulation, link, dof_index,
                                      dof_stride, point, force, torque, out_row);
        }
        const uint32_t parent_local = state.parent_link[link];
        link = (parent_local == kInvalidLink) ? kInvalidLink : (offset + parent_local);
    }
}

__device__ inline math::Transform ResolveSidePose(
    uint32_t side_kind, uint32_t side_index, uint32_t env,
    uint32_t base_link_count, uint32_t bodies_per_env,
    const math::Transform* link_pose, const math::Transform* body_pose) {
    if (side_kind == kNkSideArtic && link_pose != nullptr) {
        return link_pose[env * base_link_count + side_index];
    }
    if (side_kind == kNkSideRigid && body_pose != nullptr) {
        return body_pose[env * bodies_per_env + side_index];
    }
    math::Transform identity;
    identity.position = mg::ZeroVec3();
    identity.rotation = mg::QuatIdentity();
    return identity;
}

__device__ inline void ResolveSideInvWeight(
    uint32_t side_kind, uint32_t side_index, uint32_t env,
    uint32_t base_link_count, uint32_t bodies_per_env,
    const uint32_t* link_body, const float* body_invweight0,
    float* out_lin, float* out_rot) {
    *out_lin = 0.0f;
    *out_rot = 0.0f;
    if (body_invweight0 == nullptr || side_kind == kNkSideStatic) return;
    uint32_t global_body = ~0u;
    if (side_kind == kNkSideArtic && link_body != nullptr) {
        const uint32_t local_body = link_body[env * base_link_count + side_index];
        if (local_body < bodies_per_env) global_body = env * bodies_per_env + local_body;
    } else if (side_kind == kNkSideRigid && side_index < bodies_per_env) {
        global_body = env * bodies_per_env + side_index;
    }
    if (global_body != ~0u) {
        *out_lin = body_invweight0[size_t{global_body} * 2u];
        *out_rot = body_invweight0[size_t{global_body} * 2u + 1u];
    }
}

__global__ void EmitLoopRowsKernel(
    ArticulationDeviceState state, ModelView model, DataView data,
    AssembleRowsParams p, uint32_t artics_per_env) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = p.env_count * p.bilateral_loop_count_per_env;
    if (idx >= total) return;

    const uint32_t env = idx / p.bilateral_loop_count_per_env;
    const uint32_t c = idx - env * p.bilateral_loop_count_per_env;
    const auto* descs = reinterpret_cast<const nk::LoopConstraintDesc*>(model.loop_constraints);

    // Thread c == 0 accounts for this environment's active loop rows without atomics.
    if (c == 0u && p.dt > 0.0f) {
        uint32_t active_rows = 0u;
        for (uint32_t k = 0u; k < p.bilateral_loop_count_per_env; ++k) {
            if ((descs[k].flags & nk::loop_flags::kActive) != 0u) active_rows += descs[k].row_count;
        }
        data.row_count[env] += active_rows;
    }

    const nk::LoopConstraintDesc desc = descs[c];
    const uint32_t base_rs =
        env * p.rows_per_env + p.first_bilateral_loop_row_per_env + desc.row_offset;
    auto* const urows = reinterpret_cast<NkRow*>(data.urows);
    const bool active = (desc.flags & nk::loop_flags::kActive) != 0u && p.dt > 0.0f;

    if (!active) {
        for (uint32_t k = 0u; k < desc.row_count; ++k) {
            const uint32_t rs = base_rs + k;
            urows[rs] = NkRow{};
            data.lambda[rs] = 0.0f;
            data.row_penetration[rs] = 0.0f;
            data.row_invweight[rs] = 0.0f;
            data.row_cj_link[rs] = kInvalidLink;
            data.row_cj_link_b[rs] = kInvalidLink;
        }
        return;
    }

    const math::Transform T_a = ResolveSidePose(
        desc.side_a_kind, desc.side_a_index, env, p.base_link_count, p.bodies_per_env,
        data.link_pose, data.body_pose);
    const math::Transform T_b = ResolveSidePose(
        desc.side_b_kind, desc.side_b_index, env, p.base_link_count, p.bodies_per_env,
        data.link_pose, data.body_pose);
    const math::Transform F_a = ComposeXform(T_a, desc.frame_a);
    const math::Transform F_b = ComposeXform(T_b, desc.frame_b);
    const math::Vec3 p_a = F_a.position;
    const math::Vec3 p_b = F_b.position;
    const math::Vec3 p_m = mg::Scale(mg::Add(p_a, p_b), 0.5f);
    const math::Vec3 dp = mg::Sub(p_a, p_b);
    const math::Quat q_m = MidpointQuat(F_a.rotation, F_b.rotation);
    const math::Vec3 e0 = mg::RotateByQuatNormalized(q_m, mg::UnitX());
    const math::Vec3 e1 = mg::RotateByQuatNormalized(q_m, mg::UnitY());
    const math::Vec3 e2 = mg::RotateByQuatNormalized(q_m, mg::UnitZ());

    math::Vec3 f_row[6];
    math::Vec3 tau_row[6];
    float g_row[6];
    float imp_row[6];
    uint8_t is_rot[6];
    const auto kind = static_cast<nk::LoopConstraintKind>(desc.type);
    const uint32_t n_rows = desc.row_count;

    if (kind == nk::LoopConstraintKind::DistanceRod) {
        const float dist = mg::Length(dp);
        const math::Vec3 fallback = mg::RotateByQuatNormalized(F_a.rotation, desc.axis_a);
        const math::Vec3 n = dist > 1.0e-7f ? mg::Scale(dp, 1.0f / dist)
                                            : mg::NormalizeOr(fallback, mg::UnitX());
        f_row[0] = n;
        tau_row[0] = mg::ZeroVec3();
        g_row[0] = dist - desc.rest_length;
        imp_row[0] = fabsf(g_row[0]);
        is_rot[0] = 0u;
    } else {
        const math::Vec3 axes[3] = {e0, e1, e2};
        const float pos_norm = mg::Length(dp);
        for (uint32_t k = 0u; k < 3u; ++k) {
            f_row[k] = axes[k];
            tau_row[k] = mg::ZeroVec3();
            g_row[k] = mg::Dot(axes[k], dp);
            imp_row[k] = pos_norm;
            is_rot[k] = 0u;
        }
        if (kind == nk::LoopConstraintKind::Revolute) {
            const math::Vec3 a_a = mg::RotateByQuatNormalized(F_a.rotation, desc.axis_a);
            const math::Vec3 a_b = mg::RotateByQuatNormalized(F_b.rotation, desc.axis_b);
            const math::Vec3 a_m = mg::NormalizeOr(mg::Add(a_a, a_b), a_a);
            math::Vec3 n1, n2;
            mg::ContactTangentBasis(a_m, &n1, &n2);
            const math::Vec3 cross_ab = mg::Cross(a_b, a_a);
            const float cnorm = mg::Length(cross_ab);
            const math::Vec3 theta = cnorm > 1.0e-7f
                ? mg::Scale(cross_ab, atan2f(cnorm, mg::Dot(a_b, a_a)) / cnorm)
                : cross_ab;
            const float g3 = mg::Dot(n1, theta);
            const float g4 = mg::Dot(n2, theta);
            const float rnorm = hypotf(g3, g4);
            f_row[3] = mg::ZeroVec3(); tau_row[3] = n1; g_row[3] = g3; imp_row[3] = rnorm; is_rot[3] = 1u;
            f_row[4] = mg::ZeroVec3(); tau_row[4] = n2; g_row[4] = g4; imp_row[4] = rnorm; is_rot[4] = 1u;
        } else if (kind == nk::LoopConstraintKind::Weld) {
            const math::Vec3 theta = RelRotationError(F_a.rotation, F_b.rotation);
            const float rnorm = mg::Length(theta);
            for (uint32_t k = 0u; k < 3u; ++k) {
                f_row[3u + k] = mg::ZeroVec3();
                tau_row[3u + k] = axes[k];
                g_row[3u + k] = mg::Dot(axes[k], theta);
                imp_row[3u + k] = rnorm;
                is_rot[3u + k] = 1u;
            }
        }
    }

    float invw_lin_a = 0.0f, invw_rot_a = 0.0f;
    float invw_lin_b = 0.0f, invw_rot_b = 0.0f;
    ResolveSideInvWeight(desc.side_a_kind, desc.side_a_index, env, p.base_link_count,
                         p.bodies_per_env, model.link_body, model.body_invweight0,
                         &invw_lin_a, &invw_rot_a);
    ResolveSideInvWeight(desc.side_b_kind, desc.side_b_index, env, p.base_link_count,
                         p.bodies_per_env, model.link_body, model.body_invweight0,
                         &invw_lin_b, &invw_rot_b);
    const float invw_lin = invw_lin_a + invw_lin_b;
    const float invw_rot = (invw_rot_a + invw_rot_b) / (desc.torquescale * desc.torquescale);

    const bool same_artic = desc.side_a_kind == kNkSideArtic &&
                            desc.side_b_kind == kNkSideArtic &&
                            desc.side_a_artic == desc.side_b_artic;
    const uint32_t art_a_global =
        desc.side_a_kind == kNkSideArtic ? (env * artics_per_env + desc.side_a_artic) : ~0u;
    const uint32_t art_b_global =
        desc.side_b_kind == kNkSideArtic ? (env * artics_per_env + desc.side_b_artic) : ~0u;
    const uint32_t link_a_global =
        desc.side_a_kind == kNkSideArtic ? (env * p.base_link_count + desc.side_a_index) : kInvalidLink;
    const uint32_t link_b_global =
        desc.side_b_kind == kNkSideArtic ? (env * p.base_link_count + desc.side_b_index) : kInvalidLink;
    const uint32_t offset_a =
        desc.side_a_kind == kNkSideArtic ? state.articulation_link_offset[art_a_global] : 0u;
    const uint32_t offset_b =
        desc.side_b_kind == kNkSideArtic ? state.articulation_link_offset[art_b_global] : 0u;
    const uint32_t lca_global =
        (same_artic && desc.lca_local_link != kInvalidLink) ? (offset_a + desc.lca_local_link)
                                                            : kInvalidLink;

    const uint32_t body_a_global =
        desc.side_a_kind == kNkSideRigid ? (env * p.bodies_per_env + desc.side_a_index) : ~0u;
    const uint32_t body_b_global =
        desc.side_b_kind == kNkSideRigid ? (env * p.bodies_per_env + desc.side_b_index) : ~0u;
    const math::Vec3 com_a = desc.side_a_kind == kNkSideRigid
        ? BodyCenterOfMass(data.body_pose[body_a_global], data.body_inertial_frame[body_a_global])
        : mg::ZeroVec3();
    const math::Vec3 com_b = desc.side_b_kind == kNkSideRigid
        ? BodyCenterOfMass(data.body_pose[body_b_global], data.body_inertial_frame[body_b_global])
        : mg::ZeroVec3();

    const bool mujoco = desc.law_source == static_cast<uint8_t>(constraint::LawSource::MuJoCo);
    const bool position_pass = p.position_pass != 0u;

    for (uint32_t k = 0u; k < n_rows; ++k) {
        const uint32_t rs = base_rs + k;
        NkRow row{};
        row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kBilateralLoop;
        row.group_first = rs;
        row.group_normal_count = 1u;
        row.env = env;
        row.lower = -kFltMax;
        row.upper = kFltMax;

        const float invw = is_rot[k] ? invw_rot : invw_lin;
        data.row_penetration[rs] = g_row[k];
        data.row_invweight[rs] = invw;
        data.row_cj_link[rs] = kInvalidLink;
        data.row_cj_link_b[rs] = kInvalidLink;

        if (mujoco) {
            const auto compliant = constraint::ComputeCompliantRow(
                desc.solref, desc.solimp, imp_row[k], g_row[k], 0.0f, invw, p.dt, p.refsafe);
            const auto discrete = constraint::DiscretizeCompliantRow(compliant, p.dt);
            row.flags |= nk::nk_row_flags::kMuJoCo;
            row.rhs = discrete.bias;
            row.compliance_alpha = discrete.R + desc.regularization * invw;
            data.row_reference_velocity_gain[rs] = discrete.reference_gain;
            StoreCompliantSpring(data.row_compliant_storage, rs,
                                 compliant.spring, g_row[k], compliant.damping);
        } else {
            if (position_pass) {
                row.rhs = 0.0f;
            } else {
                const float raw_vel = -0.2f * g_row[k] / p.dt;
                const float capped = fmaxf(-p.baumgarte_max_velocity,
                                           fminf(p.baumgarte_max_velocity, raw_vel));
                row.rhs = capped / p.dt;
            }
            row.compliance_alpha = desc.regularization * invw;
        }

        const math::Vec3 fk = f_row[k];
        const math::Vec3 tk = tau_row[k];
        const math::Vec3 neg_fk = mg::Neg(fk);
        const math::Vec3 neg_tk = mg::Neg(tk);

        if (same_artic) {
            row.a.kind = kNkSideArtic;
            row.a.index = art_a_global;
            row.b.kind = kNkSideStatic;
            row.b.index = ~0u;
            float* const jac = data.chain_jacobian + size_t{rs} * p.max_dof;
            for (uint32_t d = 0u; d < p.max_dof; ++d) jac[d] = 0.0f;
            AccumulateChainUntil(state, art_a_global, offset_a, link_a_global, lca_global,
                                 p.max_dof, p_m, fk, tk, jac);
            AccumulateChainUntil(state, art_a_global, offset_a, link_b_global, lca_global,
                                 p.max_dof, p_m, neg_fk, neg_tk, jac);
        } else {
            row.a.kind = desc.side_a_kind;
            if (desc.side_a_kind == kNkSideArtic) {
                row.a.index = art_a_global;
                float* const jac_a = data.chain_jacobian + size_t{rs} * p.max_dof;
                for (uint32_t d = 0u; d < p.max_dof; ++d) jac_a[d] = 0.0f;
                AccumulateChainUntil(state, art_a_global, offset_a, link_a_global, kInvalidLink,
                                     p.max_dof, p_m, fk, tk, jac_a);
            } else if (desc.side_a_kind == kNkSideRigid) {
                row.a.index = body_a_global;
                row.a.jlin = fk;
                row.a.jang = mg::Add(mg::Cross(mg::Sub(p_m, com_a), fk), tk);
            } else {
                row.a.index = ~0u;
            }

            row.b.kind = desc.side_b_kind;
            if (desc.side_b_kind == kNkSideArtic) {
                row.b.index = art_b_global;
                float* const jac_b = data.chain_jacobian_b + size_t{rs} * p.max_dof;
                for (uint32_t d = 0u; d < p.max_dof; ++d) jac_b[d] = 0.0f;
                AccumulateChainUntil(state, art_b_global, offset_b, link_b_global, kInvalidLink,
                                     p.max_dof, p_m, neg_fk, neg_tk, jac_b);
            } else if (desc.side_b_kind == kNkSideRigid) {
                row.b.index = body_b_global;
                row.b.jlin = neg_fk;
                row.b.jang = mg::Add(mg::Cross(mg::Sub(p_m, com_b), neg_fk), neg_tk);
            } else {
                row.b.index = ~0u;
            }
        }
        urows[rs] = row;
    }
}

}  // namespace

namespace assembly_detail {

Status LaunchEmitLoopRows(const ModelView& model, const DataView& data,
                          const AssembleRowsParams& p, cudaStream_t stream) {
    if (p.env_count == 0u || p.bilateral_loop_count_per_env == 0u ||
        p.bilateral_loop_rows_per_env == 0u || model.loop_constraints == nullptr) {
        return Status::Ok;
    }
    const uint32_t artics_per_env =
        p.articulation_count > 0u ? (p.articulation_count / p.env_count) : 0u;
    const auto state = p.articulation_count > 0u
        ? MakeArticulationDeviceState(model, data, p.total_link_count, p.articulation_count)
        : ArticulationDeviceState{};
    const uint32_t total = p.env_count * p.bilateral_loop_count_per_env;
    const uint32_t blocks = (total + kContactRowsBlock - 1u) / kContactRowsBlock;
    LaunchCuda(EmitLoopRowsKernel, dim3(blocks), dim3(kContactRowsBlock), 0u, stream,
               state, model, data, p, artics_per_env);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace assembly_detail

}  // namespace nuka::phi
