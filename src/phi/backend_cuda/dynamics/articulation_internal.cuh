#pragma once
// Shared spatial math, kinematic helpers, and drive views for articulation dynamics.

#include <cuda_runtime.h>

#include <cfloat>
#include <limits>

#include "math/cuda_spatial_ops.cuh"
#include "math/cuda_vec_ops.cuh"
#include "math/quat.hpp"
#include "math/transform.hpp"
#include "phi/backend_cuda/common/device_math.cuh"
#include "phi/backend_cuda/common/launch_grid.cuh"
#include "phi/backend_cuda/dynamics/articulation_mass.cuh"
#include "phi/backend_cuda/dynamics/kinematics.cuh"
#include "phi/backend_cuda/dynamics/rigid_types.cuh"
#include "phi/backend_cuda/launch.cuh"

namespace nuka::phi::dynamics_detail {

using namespace ::nuka::phi::nkops;

constexpr uint32_t kAbaBlockSize = kBlockSize;
constexpr uint32_t kTreesPerBlock = kAbaBlockSize / 32u;

inline dim3 TreeBlocks(uint32_t count) {
    return dim3((count + kTreesPerBlock - 1u) / kTreesPerBlock);
}

inline Status LaunchOk(cudaStream_t /*stream*/) {
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::Failed;
}

constexpr uint32_t kInvalidLink = ~0u;
constexpr float kMinDiagonal = 1.0e-6f;

struct Mat3 {
    float m[9];
};

// Small-vector and spatial primitives come from math/cuda_vec_ops.cuh and
// math/cuda_spatial_ops.cuh.
namespace mg = ::nuka::math::gpu;
using mg::Add;
using mg::Add6InPlace;
using mg::Copy36;
using mg::Dot6;
using mg::MakeVec3;
using mg::Mat66MulVec6;
using mg::Scale;
using mg::Zero6;
using mg::Zero36;

__forceinline__ __device__ float Dot3(math::Vec3 a, math::Vec3 b) {
    return mg::Dot(a, b);
}

__forceinline__ __device__ math::Vec3 Cross3(math::Vec3 a, math::Vec3 b) {
    return mg::Cross(a, b);
}

__device__ inline Mat3 Mat3Transpose(const Mat3& matrix) {
    Mat3 out;
    out.m[0] = matrix.m[0];
    out.m[1] = matrix.m[3];
    out.m[2] = matrix.m[6];
    out.m[3] = matrix.m[1];
    out.m[4] = matrix.m[4];
    out.m[5] = matrix.m[7];
    out.m[6] = matrix.m[2];
    out.m[7] = matrix.m[5];
    out.m[8] = matrix.m[8];
    return out;
}

__device__ inline Mat3 Mat3Mul(const Mat3& a, const Mat3& b) {
    Mat3 out;
    for (uint32_t row = 0u; row < 3u; ++row) {
        for (uint32_t col = 0u; col < 3u; ++col) {
            out.m[row * 3u + col] =
                a.m[row * 3u + 0u] * b.m[col + 0u] +
                a.m[row * 3u + 1u] * b.m[col + 3u] +
                a.m[row * 3u + 2u] * b.m[col + 6u];
        }
    }
    return out;
}

__device__ inline Mat3 Mat3Identity() {
    Mat3 identity{{1.0f, 0.0f, 0.0f,
                   0.0f, 1.0f, 0.0f,
                   0.0f, 0.0f, 1.0f}};
    return identity;
}

__device__ inline Mat3 RotationFromQuat(math::Quat q) {
    const float norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if (norm_sq <= 1.0e-12f) {
        return Mat3Identity();
    }
    const float inv_norm = rsqrtf(norm_sq);
    q.w *= inv_norm;
    q.x *= inv_norm;
    q.y *= inv_norm;
    q.z *= inv_norm;

    const float xx = q.x * q.x;
    const float yy = q.y * q.y;
    const float zz = q.z * q.z;
    const float xy = q.x * q.y;
    const float xz = q.x * q.z;
    const float yz = q.y * q.z;
    const float wx = q.w * q.x;
    const float wy = q.w * q.y;
    const float wz = q.w * q.z;

    Mat3 out{{
        1.0f - 2.0f * (yy + zz),
        2.0f * (xy - wz),
        2.0f * (xz + wy),
        2.0f * (xy + wz),
        1.0f - 2.0f * (xx + zz),
        2.0f * (yz - wx),
        2.0f * (xz - wy),
        2.0f * (yz + wx),
        1.0f - 2.0f * (xx + yy)
    }};
    return out;
}

__device__ inline Mat3 RotationFromAxisAngle(math::Vec3 axis, float angle) {
    const float length_sq = Dot3(axis, axis);
    if (length_sq <= 1.0e-12f) {
        return Mat3Identity();
    }
    axis = Scale(axis, rsqrtf(length_sq));
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float t = 1.0f - c;
    Mat3 out{{
        t * axis.x * axis.x + c,
        t * axis.x * axis.y - s * axis.z,
        t * axis.x * axis.z + s * axis.y,
        t * axis.x * axis.y + s * axis.z,
        t * axis.y * axis.y + c,
        t * axis.y * axis.z - s * axis.x,
        t * axis.x * axis.z - s * axis.y,
        t * axis.y * axis.z + s * axis.x,
        t * axis.z * axis.z + c
    }};
    return out;
}

__device__ inline LinkSpatialTransform MakeMotionTransform(const Mat3& rotation,
                                                    math::Vec3 translation) {
    LinkSpatialTransform transform;
    Zero36(transform.X);
    for (uint32_t row = 0u; row < 3u; ++row) {
        for (uint32_t col = 0u; col < 3u; ++col) {
            transform.X[row * 6u + col] = rotation.m[row * 3u + col];
            transform.X[(row + 3u) * 6u + (col + 3u)] = rotation.m[row * 3u + col];
        }
    }
    const Mat3 skew{{
        0.0f, -translation.z, translation.y,
        translation.z, 0.0f, -translation.x,
        -translation.y, translation.x, 0.0f
    }};
    const Mat3 lower_left = Mat3Mul(rotation, skew);
    for (uint32_t row = 0u; row < 3u; ++row) {
        for (uint32_t col = 0u; col < 3u; ++col) {
            transform.X[(row + 3u) * 6u + col] = -lower_left.m[row * 3u + col];
        }
    }
    return transform;
}

__forceinline__ __device__ void TransformMotion(const LinkSpatialTransform& transform,
                                                const float* in,
                                                float* out) {
    mg::TransformMotion(transform.X, in, out);
}

__forceinline__ __device__ void TransformForceTranspose(const LinkSpatialTransform& transform,
                                                        const float* in,
                                                        float* out) {
    mg::TransformForceTranspose(transform.X, in, out);
}

__forceinline__ __device__ void TransformInertiaToParent(const LinkSpatialTransform& transform,
                                                         const float* child_inertia,
                                                         float* parent_delta) {
    mg::TransformInertiaToParent(transform.X, child_inertia, parent_delta);
}

using mg::ForceCross;
using mg::MotionCross;

__device__ inline void MotionSubspaceForJoint(ArticulationJointType type,
                                       math::Vec3 axis,
                                       float* out) {
    Zero6(out);
    const float length_sq = Dot3(axis, axis);
    if (length_sq > 1.0e-12f) {
        axis = Scale(axis, rsqrtf(length_sq));
    }
    if (type == ArticulationJointType::Revolute) {
        out[0] = axis.x;
        out[1] = axis.y;
        out[2] = axis.z;
    } else if (type == ArticulationJointType::Prismatic) {
        out[3] = axis.x;
        out[4] = axis.y;
        out[5] = axis.z;
    }
}

__device__ inline void GravityAcceleration(math::Vec3 gravity, float* out) {
    Zero6(out);
    out[3] = -gravity.x;
    out[4] = -gravity.y;
    out[5] = -gravity.z;
}


__device__ inline math::Vec3 RotateByQuatInverse(math::Quat q, math::Vec3 v) {
    return RotateByQuatInverseUnit(q, v);
}

__device__ inline math::Vec3 RotateByQuatForward(math::Quat q, math::Vec3 v) {
    return RotateByQuatUnit(q, v);
}

__device__ inline math::Vec3 RotateByQuat(math::Quat q, math::Vec3 v) {
    const float norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if (norm_sq > 1.0e-12f) {
        const float inv_norm = rsqrtf(norm_sq);
        q.w *= inv_norm;
        q.x *= inv_norm;
        q.y *= inv_norm;
        q.z *= inv_norm;
    }
    const math::Vec3 qv{q.x, q.y, q.z};
    const math::Vec3 t = math::gpu::Scale(Cross3(qv, v), 2.0f);
    const math::Vec3 wt = math::gpu::Scale(t, q.w);
    const math::Vec3 qvt = Cross3(qv, t);
    return math::gpu::Add(math::gpu::Add(v, wt), qvt);
}

__device__ inline void SpatialToArray(const LinkSpatialVel& value, float* out) {
    for (uint32_t i = 0u; i < 6u; ++i) {
        out[i] = value.v[i];
    }
}

__device__ inline void ArrayToSpatial(const float* in, LinkSpatialVel* out) {
    for (uint32_t i = 0u; i < 6u; ++i) {
        out->v[i] = in[i];
    }
}

__device__ inline void ArrayToAccel(const float* in, LinkSpatialAccel* out) {
    for (uint32_t i = 0u; i < 6u; ++i) {
        out->a[i] = in[i];
    }
}

__device__ inline void ArrayToForce(const float* in, LinkBiasForce* out) {
    for (uint32_t i = 0u; i < 6u; ++i) {
        out->p[i] = in[i];
    }
}

__device__ inline LinkSpatialTransform JointTransform(const ArticulationDeviceState& state,
                                               uint32_t link) {
    const ArticulationJointType type = state.joint_type[link];
    const math::Vec3 axis = state.joint_axis[link];
    const math::Transform local_pose = state.link_local_pose[link];
    const math::Vec3 parent_offset = state.parent_offset[link];
    Mat3 joint_rotation = Mat3Identity();
    math::Vec3 translation = Add(local_pose.position, parent_offset);
    if (type == ArticulationJointType::Revolute) {
        joint_rotation = RotationFromAxisAngle(axis, state.q[link]);
    } else if (type == ArticulationJointType::Prismatic) {
        translation = JointRelativeFrame(type, axis, local_pose, parent_offset, state.q[link], {}).position;
    } else if (type == ArticulationJointType::Spherical) {
        joint_rotation = RotationFromQuat(state.joint_rotation[link]);
    }
    const Mat3 local_rotation = RotationFromQuat(local_pose.rotation);
    const Mat3 rotation = Mat3Mul(local_rotation, joint_rotation);
    return MakeMotionTransform(Mat3Transpose(rotation), translation);
}

// A world wrench through the link COM contributes [R^T torque + COM x R^T force; R^T force].
__device__ inline void SubtractLinkWrench(const ArticulationDeviceState& state, uint32_t link,
                                   const nk::Spatial6* wrench, float bias_force[6]) {
    const nk::Spatial6 w = wrench[link];
    if (w.v[0] == 0.0f && w.v[1] == 0.0f && w.v[2] == 0.0f && w.v[3] == 0.0f &&
        w.v[4] == 0.0f && w.v[5] == 0.0f) return;
    const math::Quat rotation = state.link_pose[link].rotation;
    const math::Vec3 force = RotateByQuatInverse(rotation, MakeVec3(w.v[0], w.v[1], w.v[2]));
    const math::Vec3 torque = RotateByQuatInverse(rotation, MakeVec3(w.v[3], w.v[4], w.v[5]));
    const math::Vec3 moment = torque + state.link_inertial_frame[link].position.Cross(force);
    bias_force[0] -= moment.x;
    bias_force[1] -= moment.y;
    bias_force[2] -= moment.z;
    bias_force[3] -= force.x;
    bias_force[4] -= force.y;
    bias_force[5] -= force.z;
}

// A joint's own spatial velocity in its child frame: S qdot, or a spherical joint's spin.
__device__ inline void JointVelocity(const ArticulationDeviceState& state, uint32_t link, const float* subspace,
                              float* out) {
    for (uint32_t i = 0u; i < 6u; ++i) out[i] = subspace[i] * state.qdot[link];
    if (state.joint_type[link] != ArticulationJointType::Spherical) return;
    const math::Vec3 w = state.joint_angular_velocity[link];
    out[0] = w.x;
    out[1] = w.y;
    out[2] = w.z;
}

// Joint transforms and bias forces are per link; only the velocity sweep runs root to leaf.
template <bool Packed = false>
__device__ inline void PrepareArticulationKinematics(ArticulationDeviceState state,
    const nk::Spatial6* __restrict__ link_wrench, uint32_t apply_link_wrench, ArticulationTreeView tree,
    LinkSpatialTransform* transforms, LinkSpatialVel* velocity_bias_out,
    LinkBiasForce* bias_force_out) {
    using Group = TreeGroup<Packed>;
    const uint32_t articulation = Group::Index();
    if (articulation >= state.articulation_count) {
        return;
    }

    const uint32_t offset = state.articulation_link_offset[articulation];
    const uint32_t count = state.articulation_link_count[articulation];
    for (uint32_t local = Group::Lane(); local < count; local += Group::Width()) {
        const uint32_t link = offset + local;
        if (state.parent_link[link] == kInvalidLink &&
            state.joint_type[link] == ArticulationJointType::FloatingBase) {
            transforms[local] = MakeMotionTransform(Mat3Identity(), MakeVec3(0.0f, 0.0f, 0.0f));
            Zero6(state.joint_motion_subspace[link].s);
            float velocity_bias[6];
            Zero6(velocity_bias);
            ArrayToSpatial(velocity_bias, &velocity_bias_out[local]);
            continue;
        }
        transforms[local] = JointTransform(state, link);
        MotionSubspaceForJoint(state.joint_type[link], state.joint_axis[link],
                               state.joint_motion_subspace[link].s);
    }
    Group::Sync();
    for (uint32_t depth = 0u; depth <= tree.max_depth[articulation]; ++depth) {
        for (uint32_t local = Group::Lane(); local < count; local += Group::Width()) {
            const uint32_t link = offset + local;
            if (tree.depth[link] != depth) continue;
            const uint32_t parent = state.parent_link[link];
            if (parent == kInvalidLink && state.joint_type[link] == ArticulationJointType::FloatingBase) continue;

            float v_parent[6];
            Zero6(v_parent);
            if (parent != kInvalidLink) {
                SpatialToArray(state.link_velocity[offset + parent], v_parent);
            }

            float transformed_parent[6];
            TransformMotion(transforms[local], v_parent, transformed_parent);
            float joint_velocity[6];
            JointVelocity(state, link, state.joint_motion_subspace[link].s, joint_velocity);

            float velocity[6];
            for (uint32_t i = 0u; i < 6u; ++i) {
                velocity[i] = transformed_parent[i] + joint_velocity[i];
            }
            ArrayToSpatial(velocity, &state.link_velocity[link]);

            float velocity_bias[6];
            MotionCross(velocity, joint_velocity, velocity_bias);
            ArrayToSpatial(velocity_bias, &velocity_bias_out[local]);
        }
        Group::Sync();
    }
    for (uint32_t local = Group::Lane(); local < count; local += Group::Width()) {
        const uint32_t link = offset + local;
        float velocity[6];
        SpatialToArray(state.link_velocity[link], velocity);
        float inertia_velocity[6];
        Mat66MulVec6(state.link_inertia[link].I, velocity, inertia_velocity);
        float bias_force[6];
        ForceCross(velocity, inertia_velocity, bias_force);
        if (apply_link_wrench != 0u) SubtractLinkWrench(state, link, link_wrench, bias_force);
        ArrayToForce(bias_force, &bias_force_out[local]);
    }
    Group::Sync();
}

__device__ inline bool LinkGravityCompensation(const ArticulationDeviceState& state, const DataView& data,
    uint32_t link, uint32_t links_per_env, uint32_t bodies_per_env, math::Vec3 gravity, float* force) {
    if (links_per_env == 0u || bodies_per_env == 0u) return false;
    const uint32_t local_body = state.link_body[link];
    if (local_body >= bodies_per_env) return false;
    const uint32_t body = (link / links_per_env) * bodies_per_env + local_body;
    const float compensation = data.body_gravity_compensation[body];
    if (compensation == 0.0f) return false;
    const auto local = RotateByQuatInverse(state.link_pose[link].rotation, gravity);
    const float acceleration[6] = {0.0f, 0.0f, 0.0f,
        -compensation * local.x, -compensation * local.y, -compensation * local.z};
    Mat66MulVec6(state.link_inertia[link].I, acceleration, force);
    return true;
}

__forceinline__ __device__ math::Quat QuatMulForward(math::Quat a, math::Quat b) {
    return mg::QuatMul(a, b);
}

__forceinline__ __device__ math::Quat QuatNormalizeForward(math::Quat q) {
    return mg::QuatNormalizeForwardRsqrt(q, 1.0e-24f);
}

__device__ inline math::Vec3 AddVec(math::Vec3 a, math::Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

__device__ inline math::Vec3 ScaleVec(math::Vec3 v, float s) {
    return {v.x * s, v.y * s, v.z * s};
}

using mg::MakeQuat;
using mg::QuatIdentity;
using mg::QuatMul;

__forceinline__ __device__ math::Quat QuatNormalize(math::Quat q) {
    return mg::QuatNormalizeRsqrt(q, 1.0e-12f);
}


__device__ inline math::Transform ComposeTransform(const math::Transform& lhs,
                                            const math::Transform& rhs) {
    math::Transform out;
    out.position = AddVec(lhs.position, RotateByQuat(lhs.rotation, rhs.position));
    out.rotation = QuatNormalize(QuatMul(lhs.rotation, rhs.rotation));
    return out;
}

__device__ inline math::Transform RelativeTransform(const ArticulationDeviceState& state,
                                             uint32_t link) {
    return JointRelativeFrame(state.joint_type[link], state.joint_axis[link],
        state.link_local_pose[link], state.parent_offset[link], state.q[link], state.joint_rotation[link]);
}

struct DriveControlView {
    const float* target;
    const float* velocity_target;
    const float* acceleration_target;
    const float* stiffness;
    const float* damping;
    const float* force_limit;
    const float* joint_force_limit;
    const float* noload_speed;
    const float* feedforward;
    const math::Vec3* task_target;
    const math::Quat* task_rotation;
    const math::Transform* task_frame;
    const float* null_stiffness;
    const float* null_damping;
    const float* mass_factor;
    float* command;
    float* dissipation;
    float* lower;
    float* upper;
    float* mass;
    float* factor;
    float* jacobian;
    float* response;
    float* task_map;
    uint32_t* scratch;
    uint32_t* status;
};


inline DriveControlView MakeDriveControlView(const DataView& data) {
    return {data.drive_target, data.velocity_target, data.acceleration_target,
            data.drive_stiffness, data.drive_damping, data.drive_force_limit,
            data.drive_joint_force_limit, data.actuator_noload_speed, data.joint_f, data.task_target,
            data.task_rotation_target, data.task_local_pose,
            data.task_nullspace_stiffness, data.task_nullspace_damping, data.m_factor,
            data.drive_command, data.drive_dissipation, data.drive_lower,
            data.drive_upper, data.control_mass, data.control_factor,
            data.control_jacobian, data.control_response, data.control_task_map,
            data.control_scratch, data.env_status};
}

__device__ inline float ActuatorVelocityDerivative(const DriveControlView& drive, ArticulationControlMode mode,
                                           uint32_t link, float gravity_force) {
    if (drive.force_limit[link] > 0.0f && fabsf(drive.command[link] - gravity_force) > drive.force_limit[link])
        return 0.0f;
    return mode == ArticulationControlMode::PDPosition ? drive.damping[link] :
           mode == ArticulationControlMode::Velocity ? drive.stiffness[link] : 0.0f;
}

Status LaunchArticulationIntegratePosition(const ModelView& model, const DataView& data,
                                           const IntegratePositionParams& p, cudaStream_t stream);
Status LaunchTendonReferenceWeights(const ModelView& model, const DataView& data,
                                    const ReferenceWeightsParams& p, cudaStream_t stream);

}  // namespace nuka::phi::dynamics_detail
