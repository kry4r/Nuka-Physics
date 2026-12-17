// Graph-safe, zero-atomic CUDA kinematics, Jacobians, reference weights, and force readout for spatial tendons.

#include <cuda_runtime.h>

#include "math/cuda_vec_ops.cuh"
#include "nk/model/spatial_tendon.hpp"
#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/dynamics/articulation_internal.cuh"
#include "phi/backend_cuda/launch.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::dynamics_detail;

__device__ inline math::Transform DeviceIdentityTransform() {
    math::Transform out;
    out.position = {0.0f, 0.0f, 0.0f};
    out.rotation.w = 1.0f;
    out.rotation.x = 0.0f;
    out.rotation.y = 0.0f;
    out.rotation.z = 0.0f;
    return out;
}

__device__ inline math::Transform ResolveOwnerPose(
    uint32_t owner_kind, uint32_t owner_index, uint32_t link_index,
    uint32_t env, uint32_t base_link_count, uint32_t bodies_per_env,
    const math::Transform* link_pose, const math::Transform* body_pose) {
    if (owner_kind == nk::kNkSideArtic && link_pose != nullptr) {
        return link_pose[env * base_link_count + link_index];
    }
    if (owner_kind == nk::kNkSideRigid && body_pose != nullptr) {
        return body_pose[env * bodies_per_env + owner_index];
    }
    return DeviceIdentityTransform();
}

__device__ inline math::Vec3 ResolveSiteWorld(
    const nk::TendonSiteDesc& site, uint32_t env, uint32_t base_link_count,
    uint32_t bodies_per_env, const math::Transform* link_pose,
    const math::Transform* body_pose) {
    if (site.owner_kind == nk::kNkSideStatic) return site.local_pos;
    const math::Transform xform = ResolveOwnerPose(
        site.owner_kind, site.owner_index, site.link_index,
        env, base_link_count, bodies_per_env, link_pose, body_pose);
    return mg::Add(xform.position, mg::RotateByQuatNormalized(xform.rotation, site.local_pos));
}

__device__ inline math::Transform ResolveWrapGeomWorld(
    const nk::TendonWrapGeomDesc& geom, uint32_t env, uint32_t base_link_count,
    uint32_t bodies_per_env, const math::Transform* link_pose,
    const math::Transform* body_pose) {
    if (geom.owner_kind == nk::kNkSideStatic) return geom.local_pose;
    const math::Transform xform = ResolveOwnerPose(
        geom.owner_kind, geom.owner_index, geom.link_index,
        env, base_link_count, bodies_per_env, link_pose, body_pose);
    return ComposeTransform(xform, geom.local_pose);
}

// Accumulates dL/dq = J_point^T * f_world into the tendon's articulation or rigid Jacobian buffer.
__device__ inline void AccumulateOwnerPointForce(
    const nk::TendonDesc& desc, uint32_t owner_kind, uint32_t owner_index,
    uint32_t link_index, math::Vec3 point_world, math::Vec3 force_world,
    uint32_t env, uint32_t articulations_per_env, uint32_t base_link_count,
    uint32_t bodies_per_env, uint32_t max_dof,
    const ArticulationDeviceState& state, const DataView& data,
    float* jac_a, float* jac_b, float* rigid_j) {
    if (owner_kind == nk::kNkSideStatic) return;
    if (owner_kind == nk::kNkSideArtic) {
        float* target = nullptr;
        if (desc.owner_a_kind == nk::kNkSideArtic && desc.owner_a_index == owner_index) {
            target = jac_a;
        } else if (desc.owner_b_kind == nk::kNkSideArtic && desc.owner_b_index == owner_index) {
            target = jac_b;
        }
        if (target == nullptr) return;
        const uint32_t global_artic = env * articulations_per_env + owner_index;
        const uint32_t offset = state.articulation_link_offset[global_artic];
        uint32_t walk = env * base_link_count + link_index;
        while (walk != kInvalidLink) {
            if (JointDofCountDevice(state.joint_type[walk]) != 0u) {
                AccumulateChainJointForce(
                    state, global_artic, walk,
                    LocalDofIndexDevice(state, offset, walk),
                    max_dof, point_world, force_world, math::Vec3{}, target);
            }
            const uint32_t parent = state.parent_link[walk];
            walk = (parent == kInvalidLink) ? kInvalidLink : (offset + parent);
        }
        return;
    }
    if (owner_kind == nk::kNkSideRigid && rigid_j != nullptr) {
        float* target = nullptr;
        if (desc.owner_a_kind == nk::kNkSideRigid && desc.owner_a_index == owner_index) {
            target = rigid_j;
        } else if (desc.owner_b_kind == nk::kNkSideRigid && desc.owner_b_index == owner_index) {
            target = rigid_j + 6u;
        }
        if (target == nullptr) return;
        const uint32_t gbody = env * bodies_per_env + owner_index;
        const math::Transform pose = data.body_pose[gbody];
        const math::Vec3 com = mg::Add(
            pose.position,
            mg::RotateByQuatNormalized(pose.rotation, data.body_inertial_frame[gbody].position));
        const math::Vec3 lever = mg::Sub(point_world, com);
        const math::Vec3 moment = mg::Cross(lever, force_world);
        target[0] += force_world.x;
        target[1] += force_world.y;
        target[2] += force_world.z;
        target[3] += moment.x;
        target[4] += moment.y;
        target[5] += moment.z;
    }
}

__device__ inline double DotArticVelocity(
    const ArticulationDeviceState& state, uint32_t global_artic,
    const float* jac, uint32_t max_dof) {
    if (jac == nullptr || max_dof == 0u) return 0.0;
    const uint32_t offset = state.articulation_link_offset[global_artic];
    const uint32_t count = state.articulation_link_count[global_artic];
    double sum = 0.0;
    uint32_t dof = 0u;
    for (uint32_t local = 0u; local < count && dof < max_dof; ++local) {
        const uint32_t link = offset + local;
        const uint32_t width = JointDofCountDevice(state.joint_type[link]);
        if (width == 1u) {
            sum += double(jac[dof]) * double(state.qdot[link]);
        } else {
            for (uint32_t c = 0u; c < width && dof + c < max_dof; ++c) {
                sum += double(jac[dof + c]) * double(DofVelocity(state, link, c));
            }
        }
        dof += width;
    }
    return sum;
}

__global__ void EvaluateSpatialTendonsKernel(
    ModelView model, DataView data, ArticulationDeviceState state,
    EvaluateSpatialTendonsParams p) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = p.env_count * p.spatial_tendons_per_env;
    if (gid >= total) return;

    const uint32_t env = gid / p.spatial_tendons_per_env;
    const uint32_t tid = gid - env * p.spatial_tendons_per_env;
    const nk::TendonDesc desc = model.tendon_descs[tid];

    float* const jac_a = (data.tendon_jacobian_a != nullptr && p.max_dof > 0u)
        ? data.tendon_jacobian_a + size_t{gid} * p.max_dof : nullptr;
    float* const jac_b = (data.tendon_jacobian_b != nullptr && p.max_dof > 0u)
        ? data.tendon_jacobian_b + size_t{gid} * p.max_dof : nullptr;
    float* const rigid_j = data.tendon_rigid_j != nullptr
        ? data.tendon_rigid_j + size_t{gid} * 12u : nullptr;

    if (jac_a != nullptr) {
        for (uint32_t d = 0u; d < p.max_dof; ++d) jac_a[d] = 0.0f;
    }
    if (jac_b != nullptr) {
        for (uint32_t d = 0u; d < p.max_dof; ++d) jac_b[d] = 0.0f;
    }
    if (rigid_j != nullptr) {
        for (uint32_t k = 0u; k < 12u; ++k) rigid_j[k] = 0.0f;
    }

    double length = 0.0;
    if (desc.kind == nk::kTendonKindSpatial) {
        bool has_prev = false;
        bool has_geom = false;
        uint32_t prev_site_idx = nk::kInvalidTendonIndex;
        math::Vec3 prev_pos{};
        uint32_t pending_geom_idx = nk::kInvalidTendonIndex;
        uint32_t pending_side_idx = nk::kInvalidTendonIndex;
        double divisor = 1.0;

        for (uint32_t i = 0u; i < desc.item_count; ++i) {
            const nk::TendonPathItem item = model.tendon_path_items[desc.item_offset + i];
            if (item.kind == nk::kTendonItemPulley) {
                divisor = double(item.coef);
                has_prev = false;
                has_geom = false;
                continue;
            }
            if (item.kind == nk::kTendonItemGeom) {
                pending_geom_idx = item.index;
                pending_side_idx = item.side_site;
                has_geom = true;
                continue;
            }
            if (item.kind != nk::kTendonItemSite) continue;

            const nk::TendonSiteDesc cur_site = model.tendon_sites[item.index];
            const math::Vec3 cur_pos = ResolveSiteWorld(
                cur_site, env, p.base_link_count, p.bodies_per_env,
                data.link_pose, data.body_pose);

            if (has_prev) {
                const nk::TendonSiteDesc prev_site = model.tendon_sites[prev_site_idx];
                const double inv_div = 1.0 / divisor;
                nk::TendonWrapGeomDesc geom{};
                math::Transform geom_pose = DeviceIdentityTransform();
                bool has_side = false;
                nk::Vec3d side_world{};
                if (has_geom) {
                    geom = model.tendon_wrap_geoms[pending_geom_idx];
                    geom_pose = ResolveWrapGeomWorld(
                        geom, env, p.base_link_count, p.bodies_per_env,
                        data.link_pose, data.body_pose);
                    if (pending_side_idx != nk::kInvalidTendonIndex) {
                        has_side = true;
                        const math::Vec3 sp = ResolveSiteWorld(
                            model.tendon_sites[pending_side_idx], env, p.base_link_count,
                            p.bodies_per_env, data.link_pose, data.body_pose);
                        side_world = nk::ToVec3d(sp);
                    }
                }
                const nk::SpatialWrapResult seg = nk::EvalSpatialSegment(
                    nk::ToVec3d(prev_pos), nk::ToVec3d(cur_pos), has_geom,
                    geom.geom_kind, geom_pose, double(geom.radius), has_side, side_world);
                length += seg.length * inv_div;

                const math::Vec3 f_prev = nk::ToVec3f(nk::Scale3d(seg.u0_world, -inv_div));
                const math::Vec3 f_cur = nk::ToVec3f(nk::Scale3d(seg.u1_world, inv_div));
                AccumulateOwnerPointForce(
                    desc, prev_site.owner_kind, prev_site.owner_index, prev_site.link_index,
                    prev_pos, f_prev, env, p.articulations_per_env, p.base_link_count,
                    p.bodies_per_env, p.max_dof, state, data, jac_a, jac_b, rigid_j);
                AccumulateOwnerPointForce(
                    desc, cur_site.owner_kind, cur_site.owner_index, cur_site.link_index,
                    cur_pos, f_cur, env, p.articulations_per_env, p.base_link_count,
                    p.bodies_per_env, p.max_dof, state, data, jac_a, jac_b, rigid_j);

                if (seg.wrapped && has_geom && geom.owner_kind != nk::kNkSideStatic) {
                    const math::Vec3 t0_w = nk::ToVec3f(seg.t0_world);
                    const math::Vec3 t1_w = nk::ToVec3f(seg.t1_world);
                    const math::Vec3 f_t0 = nk::ToVec3f(nk::Scale3d(seg.u0_world, inv_div));
                    const math::Vec3 f_t1 = nk::ToVec3f(nk::Scale3d(seg.u1_world, -inv_div));
                    AccumulateOwnerPointForce(
                        desc, geom.owner_kind, geom.owner_index, geom.link_index,
                        t0_w, f_t0, env, p.articulations_per_env, p.base_link_count,
                        p.bodies_per_env, p.max_dof, state, data, jac_a, jac_b, rigid_j);
                    AccumulateOwnerPointForce(
                        desc, geom.owner_kind, geom.owner_index, geom.link_index,
                        t1_w, f_t1, env, p.articulations_per_env, p.base_link_count,
                        p.bodies_per_env, p.max_dof, state, data, jac_a, jac_b, rigid_j);
                }
                has_geom = false;
            }
            prev_site_idx = item.index;
            prev_pos = cur_pos;
            has_prev = true;
        }
    } else {
        for (uint32_t i = 0u; i < desc.item_count; ++i) {
            const nk::TendonPathItem item = model.tendon_path_items[desc.item_offset + i];
            if (item.kind != nk::kTendonItemJoint) continue;
            const uint32_t glink = env * p.base_link_count + item.index;
            const uint32_t gartic = state.link_to_articulation[glink];
            const uint32_t local_artic = gartic - env * p.articulations_per_env;
            const uint32_t offset = state.articulation_link_offset[gartic];
            const uint32_t dof = LocalDofIndexDevice(state, offset, glink);
            length += double(item.coef) * double(state.q[glink]);
            float* target = nullptr;
            if (desc.owner_a_kind == nk::kNkSideArtic && desc.owner_a_index == local_artic) {
                target = jac_a;
            } else if (desc.owner_b_kind == nk::kNkSideArtic && desc.owner_b_index == local_artic) {
                target = jac_b;
            }
            if (target != nullptr && dof < p.max_dof) target[dof] += item.coef;
        }
    }

    double velocity = 0.0;
    if (desc.owner_a_kind == nk::kNkSideArtic) {
        velocity += DotArticVelocity(state, env * p.articulations_per_env + desc.owner_a_index, jac_a, p.max_dof);
    } else if (desc.owner_a_kind == nk::kNkSideRigid && rigid_j != nullptr) {
        const uint32_t gbody = env * p.bodies_per_env + desc.owner_a_index;
        const math::Vec3 vlin = data.body_linear_velocity[gbody];
        const math::Vec3 vang = data.body_angular_velocity[gbody];
        velocity += double(rigid_j[0]) * vlin.x + double(rigid_j[1]) * vlin.y + double(rigid_j[2]) * vlin.z +
                    double(rigid_j[3]) * vang.x + double(rigid_j[4]) * vang.y + double(rigid_j[5]) * vang.z;
    }
    if (desc.owner_b_kind == nk::kNkSideArtic) {
        velocity += DotArticVelocity(state, env * p.articulations_per_env + desc.owner_b_index, jac_b, p.max_dof);
    } else if (desc.owner_b_kind == nk::kNkSideRigid && rigid_j != nullptr) {
        const uint32_t gbody = env * p.bodies_per_env + desc.owner_b_index;
        const math::Vec3 vlin = data.body_linear_velocity[gbody];
        const math::Vec3 vang = data.body_angular_velocity[gbody];
        velocity += double(rigid_j[6]) * vlin.x + double(rigid_j[7]) * vlin.y + double(rigid_j[8]) * vlin.z +
                    double(rigid_j[9]) * vang.x + double(rigid_j[10]) * vang.y + double(rigid_j[11]) * vang.z;
    }

    data.tendon_length[gid] = float(length);
    data.tendon_velocity[gid] = float(velocity);
}

__global__ void ReadoutTendonTensionsKernel(
    ModelView model, DataView data, EvaluateSpatialTendonsParams p) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = p.env_count * p.spatial_tendons_per_env;
    if (gid >= total) return;

    const uint32_t env = gid / p.spatial_tendons_per_env;
    const uint32_t tid = gid - env * p.spatial_tendons_per_env;
    const nk::TendonDesc desc = model.tendon_descs[tid];
    const nk::TendonRowSlots slots = nk::ResolveTendonRowSlots(desc);
    const uint32_t row_base = env * p.rows_per_env + p.first_tendon_row;

    double impulse = 0.0;
    if (slots.elastic != nk::kInvalidTendonIndex) impulse += double(data.lambda[row_base + slots.elastic]);
    if (slots.limit_upper != nk::kInvalidTendonIndex) impulse += double(data.lambda[row_base + slots.limit_upper]);
    if (slots.limit_lower != nk::kInvalidTendonIndex) impulse -= double(data.lambda[row_base + slots.limit_lower]);
    if (slots.friction != nk::kInvalidTendonIndex) impulse -= double(data.lambda[row_base + slots.friction]);
    for (uint32_t a = 0u; a < p.tendon_actuators_per_env; ++a) {
        const nk::TendonActuatorDesc act = model.tendon_actuators[a];
        if (act.tendon_index == tid) {
            impulse -= double(act.gear) * double(data.lambda[row_base + act.row_offset]);
        }
    }
    data.tendon_tension[gid] = p.dt > 0.0f ? float(impulse / double(p.dt)) : 0.0f;
}

__global__ void ReadoutTendonActuatorForcesKernel(
    ModelView model, DataView data, EvaluateSpatialTendonsParams p) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = p.env_count * p.tendon_actuators_per_env;
    if (gid >= total) return;

    const uint32_t env = gid / p.tendon_actuators_per_env;
    const uint32_t aid = gid - env * p.tendon_actuators_per_env;
    const nk::TendonActuatorDesc act = model.tendon_actuators[aid];
    const uint32_t rs = env * p.rows_per_env + p.first_tendon_row + act.row_offset;
    data.tendon_act_force[gid] = p.dt > 0.0f ? (data.lambda[rs] / p.dt) : 0.0f;
}

__device__ inline float RigidTendonInvWeight(
    uint32_t gbody, const float* rj, const DataView& data) {
    const float inv_m = data.body_inv_mass[gbody];
    if (!(inv_m > 0.0f)) return 0.0f;
    const math::Vec3 jlin{rj[0], rj[1], rj[2]};
    const math::Vec3 jang{rj[3], rj[4], rj[5]};
    const math::Quat q = QuatNormalize(QuatMul(
        data.body_pose[gbody].rotation, data.body_inertial_frame[gbody].rotation));
    const math::Vec3 local_ang = RotateByQuatInverse(q, jang);
    const math::Vec3 inv_i = data.body_inv_inertia[gbody];
    return inv_m * Dot3(jlin, jlin) +
           local_ang.x * local_ang.x * inv_i.x +
           local_ang.y * local_ang.y * inv_i.y +
           local_ang.z * local_ang.z * inv_i.z;
}

__global__ void TendonReferenceWeightsKernel(
    ModelView model, DataView data, ReferenceWeightsParams p) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = p.env_count * p.spatial_tendons_per_env;
    if (gid >= total) return;

    const uint32_t env = gid / p.spatial_tendons_per_env;
    const uint32_t tid = gid - env * p.spatial_tendons_per_env;
    const nk::TendonDesc desc = model.tendon_descs[tid];
    const float* const rigid_j = data.tendon_rigid_j != nullptr
        ? data.tendon_rigid_j + size_t{gid} * 12u : nullptr;

    float invw = 0.0f;
    if (desc.owner_a_kind == nk::kNkSideArtic && p.max_dof > 0u && data.m_factor != nullptr) {
        const uint32_t gartic = env * p.articulations_per_env + desc.owner_a_index;
        const float* const factor = data.m_factor + size_t{gartic} * p.max_dof * p.max_dof;
        const float* const j = data.tendon_jacobian_a + size_t{gid} * p.max_dof;
        invw += nkops::MassCoupling<float>(factor, p.max_dof, j);
    } else if (desc.owner_a_kind == nk::kNkSideRigid && rigid_j != nullptr) {
        invw += RigidTendonInvWeight(env * p.bodies_per_env + desc.owner_a_index, rigid_j, data);
    }
    if (desc.owner_b_kind == nk::kNkSideArtic && p.max_dof > 0u &&
        data.m_factor != nullptr && data.tendon_jacobian_b != nullptr) {
        const uint32_t gartic = env * p.articulations_per_env + desc.owner_b_index;
        const float* const factor = data.m_factor + size_t{gartic} * p.max_dof * p.max_dof;
        const float* const j = data.tendon_jacobian_b + size_t{gid} * p.max_dof;
        invw += nkops::MassCoupling<float>(factor, p.max_dof, j);
    } else if (desc.owner_b_kind == nk::kNkSideRigid && rigid_j != nullptr) {
        invw += RigidTendonInvWeight(env * p.bodies_per_env + desc.owner_b_index, rigid_j + 6u, data);
    }
    data.tendon_invweight0[gid] = invw;
}

Status OpEvaluateSpatialTendons(
    const ModelView& model, const DataView& data,
    const void* params, cudaStream_t stream) {
    if (params == nullptr) return Status::Failed;
    const auto& p = *static_cast<const EvaluateSpatialTendonsParams*>(params);
    if (p.env_count == 0u || p.spatial_tendons_per_env == 0u) return Status::Ok;

    constexpr uint32_t kThreads = 128u;
    if (p.phase == 0u) {
        const uint32_t total = p.env_count * p.spatial_tendons_per_env;
        const auto state = MakeArticulationDeviceState(
            model, data, p.base_link_count * p.env_count,
            p.articulations_per_env * p.env_count);
        LaunchCuda(EvaluateSpatialTendonsKernel,
                   dim3((total + kThreads - 1u) / kThreads), dim3(kThreads),
                   0u, stream, model, data, state, p);
        return LaunchOk(stream);
    }
    const uint32_t total_t = p.env_count * p.spatial_tendons_per_env;
    LaunchCuda(ReadoutTendonTensionsKernel,
               dim3((total_t + kThreads - 1u) / kThreads), dim3(kThreads),
               0u, stream, model, data, p);
    if (p.tendon_actuators_per_env > 0u) {
        const uint32_t total_a = p.env_count * p.tendon_actuators_per_env;
        LaunchCuda(ReadoutTendonActuatorForcesKernel,
                   dim3((total_a + kThreads - 1u) / kThreads), dim3(kThreads),
                   0u, stream, model, data, p);
    }
    return LaunchOk(stream);
}

}  // namespace

namespace dynamics_detail {

Status LaunchTendonReferenceWeights(
    const ModelView& model, const DataView& data,
    const ReferenceWeightsParams& p, cudaStream_t stream) {
    if (p.env_count == 0u || p.spatial_tendons_per_env == 0u) return Status::Ok;
    constexpr uint32_t kThreads = 128u;
    const uint32_t total = p.env_count * p.spatial_tendons_per_env;
    LaunchCuda(TendonReferenceWeightsKernel,
               dim3((total + kThreads - 1u) / kThreads), dim3(kThreads),
               0u, stream, model, data, p);
    return LaunchOk(stream);
}

}  // namespace dynamics_detail

void RegisterNkSpatialTendonOps() {
    SetCudaOp(NkOp::EvaluateSpatialTendons, &OpEvaluateSpatialTendons);
}

}  // namespace nuka::phi
