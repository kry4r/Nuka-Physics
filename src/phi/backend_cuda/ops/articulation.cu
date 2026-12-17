// Articulation dynamics and bounded control share the model/data arenas.
// Controller mass response and contact impulses use the same physical inertia.

#include <cuda_runtime.h>

#include <cfloat>
#include <limits>

#include "core/checked_size.hpp"

#include "math/cuda_spatial_ops.cuh"
#include "math/cuda_vec_ops.cuh"
#include "math/quat.hpp"
#include "math/transform.hpp"
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/ops/articulation_mass.cuh"
#include "phi/backend_cuda/ops/kinematics.cuh"
#include "phi/backend_cuda/ops/nk_op_registrations.cuh"
#include "phi/backend_cuda/ops/registry.cuh"
#include "phi/backend_cuda/ops/rigid_types.cuh"

namespace nuka::phi {

namespace {

using namespace ::nuka::phi::nkops;

constexpr uint32_t kAbaBlockSize = 128u;
constexpr uint32_t kTreesPerBlock = kAbaBlockSize / 32u;

dim3 TreeBlocks(uint32_t count) {
    return dim3((count + kTreesPerBlock - 1u) / kTreesPerBlock);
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

__device__ Mat3 Mat3Transpose(const Mat3& matrix) {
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

__device__ Mat3 Mat3Mul(const Mat3& a, const Mat3& b) {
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

__device__ Mat3 Mat3Identity() {
    Mat3 identity{{1.0f, 0.0f, 0.0f,
                   0.0f, 1.0f, 0.0f,
                   0.0f, 0.0f, 1.0f}};
    return identity;
}

__device__ Mat3 RotationFromQuat(math::Quat q) {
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

__device__ Mat3 RotationFromAxisAngle(math::Vec3 axis, float angle) {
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

__device__ LinkSpatialTransform MakeMotionTransform(const Mat3& rotation,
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

__device__ void MotionSubspaceForJoint(ArticulationJointType type,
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

__device__ void GravityAcceleration(math::Vec3 gravity, float* out) {
    Zero6(out);
    out[3] = -gravity.x;
    out[4] = -gravity.y;
    out[5] = -gravity.z;
}

__device__ math::Vec3 RotateByQuatInverse(math::Quat q, math::Vec3 v) {
    const float norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if (norm_sq > 1.0e-12f) {
        const float inv = rsqrtf(norm_sq);
        q.w *= inv;
        q.x *= inv;
        q.y *= inv;
        q.z *= inv;
    }
    // Conjugate (inverse for a unit quaternion) negates the vector part.
    const math::Vec3 qv = MakeVec3(-q.x, -q.y, -q.z);
    const math::Vec3 t = Scale(Cross3(qv, v), 2.0f);
    return Add(v, Add(Scale(t, q.w), Cross3(qv, t)));
}

__device__ void SpatialToArray(const LinkSpatialVel& value, float* out) {
    for (uint32_t i = 0u; i < 6u; ++i) {
        out[i] = value.v[i];
    }
}

__device__ void ArrayToSpatial(const float* in, LinkSpatialVel* out) {
    for (uint32_t i = 0u; i < 6u; ++i) {
        out->v[i] = in[i];
    }
}

__device__ void ArrayToAccel(const float* in, LinkSpatialAccel* out) {
    for (uint32_t i = 0u; i < 6u; ++i) {
        out->a[i] = in[i];
    }
}

__device__ void ArrayToForce(const float* in, LinkBiasForce* out) {
    for (uint32_t i = 0u; i < 6u; ++i) {
        out->p[i] = in[i];
    }
}

__device__ LinkSpatialTransform JointTransform(const ArticulationDeviceState& state,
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
__device__ void SubtractLinkWrench(const ArticulationDeviceState& state, uint32_t link,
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
__device__ void JointVelocity(const ArticulationDeviceState& state, uint32_t link, const float* subspace,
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
__device__ void PrepareArticulationKinematics(ArticulationDeviceState state,
    const nk::Spatial6* __restrict__ link_wrench, uint32_t apply_link_wrench, ArticulationTreeView tree,
    LinkSpatialTransform* transforms) {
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
            ArrayToSpatial(velocity_bias, &state.link_velocity_bias[link]);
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
            ArrayToSpatial(velocity_bias, &state.link_velocity_bias[link]);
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
        ArrayToForce(bias_force, &state.link_bias_force[link]);
    }
    Group::Sync();
}

__device__ bool LinkGravityCompensation(const ArticulationDeviceState& state, const DataView& data,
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

__global__ void ProjectGravityCompensationKernel(ArticulationDeviceState state, ModelView model,
    DataView data, ArticulationTreeView tree, ApplyDrivesParams p) {
    using Group = TreeGroup<true>;
    const uint32_t articulation = Group::Index();
    if (articulation >= state.articulation_count) return;
    const uint32_t offset = state.articulation_link_offset[articulation];
    const uint32_t count = state.articulation_link_count[articulation];
    bool projects = false;
    for (uint32_t local = Group::Lane(); local < count; local += Group::Width()) {
        const uint32_t link = offset + local;
        data.joint_gravity_force[link] = 0.0f;
        projects |= JointDofCountDevice(state.joint_type[link]) == 1u &&
                    model.joint_actuator_gravity_compensation[link] != 0u;
    }
    if (!__any_sync(~0u, projects)) return;
    for (uint32_t local = Group::Lane(); local < count; local += Group::Width()) {
        const uint32_t link = offset + local;
        state.link_xup[link] = JointTransform(state, link);
        MotionSubspaceForJoint(state.joint_type[link], state.joint_axis[link],
                               state.joint_motion_subspace[link].s);
        if (!LinkGravityCompensation(state, data, link, p.links_per_env, p.bodies_per_env,
            {p.gravity[0], p.gravity[1], p.gravity[2]}, state.link_bias_force[link].p))
            Zero6(state.link_bias_force[link].p);
    }
    Group::Sync();
    for (uint32_t remaining = tree.max_depth[articulation] + 1u; remaining > 0u; --remaining) {
        for (uint32_t local = Group::Lane(); local < count; local += Group::Width()) {
            const uint32_t link = offset + local;
            if (tree.depth[link] != remaining - 1u) continue;
            for (uint32_t i = tree.child_range[2u * link]; i < tree.child_range[2u * link + 1u]; ++i) {
                const uint32_t child = tree.children[i];
                float force[6];
                TransformForceTranspose(state.link_xup[child], state.link_bias_force[child].p, force);
                Add6InPlace(state.link_bias_force[link].p, force);
            }
            if (JointDofCountDevice(state.joint_type[link]) == 1u &&
                model.joint_actuator_gravity_compensation[link] != 0u)
                data.joint_gravity_force[link] =
                    Dot6(state.joint_motion_subspace[link].s, state.link_bias_force[link].p);
        }
        Group::Sync();
    }
}

__global__ void BodyReferenceWeightsKernel(ModelView model, DataView data, uint32_t count) {
    for (uint32_t body = blockIdx.x * blockDim.x + threadIdx.x; body < count;
         body += blockDim.x * gridDim.x) {
        const auto inertia = data.body_inv_inertia[body];
        model.body_invweight0[2u * body] = data.body_inv_mass[body];
        model.body_invweight0[2u * body + 1u] = (inertia.x + inertia.y + inertia.z) / 3.0f;
    }
}

__global__ void ArticulationReferenceWeightsKernel(ArticulationDeviceState state, ModelView model,
    DataView data, ArticulationTreeView tree, ReferenceWeightsParams p) {
    const uint32_t articulation = blockIdx.x;
    extern __shared__ float shared[];
    const uint32_t offset = state.articulation_link_offset[articulation];
    const uint32_t count = state.articulation_link_count[articulation];
    float* const work = shared;
    uint32_t* const dof_link = reinterpret_cast<uint32_t*>(work + size_t{p.max_dof} * MassWorkStride(p.max_dof));
    uint32_t* const dof_component = dof_link + p.max_dof;
    uint32_t* const link_dof = dof_component + p.max_dof;
    const uint32_t dof = BuildDofMaps(state, articulation, p.max_dof, dof_link, dof_component, link_dof,
                                      data.env_status);
    if (dof == kInvalidLink) return;
    const auto workspace = CrbaWorkspaceFor(data.crba_scratch, articulation, p.max_dof);
    float* const row = workspace.Values(CrbaVector::Moment);
    float* const solution = workspace.Values(CrbaVector::QdotWork);
    float* const factor = data.m_factor + size_t{articulation} * p.max_dof * p.max_dof;
    float* const diagonal = model.dof_invweight0 + size_t{articulation} * p.max_dof;
    PrepareArticulationKinematics(state, data.link_wrench, 0u, tree, state.link_xup + offset);
    ComputeArticulationMass(state, p.max_dof,
        reinterpret_cast<LinkSpatialInertia*>(data.link_composite_inertia) + offset, state.link_xup + offset,
        data.m, nullptr, 0.0f, tree, link_dof);
    __syncthreads();
    FactorMass(data.m + size_t{articulation} * p.max_dof * p.max_dof, nullptr, work, factor, dof, p.max_dof);
    if (threadIdx.x == 0u) {
        for (uint32_t d = 0u; d < dof; ++d) {
            for (uint32_t i = 0u; i < dof; ++i) solution[i] = i == d ? 1.0f : 0.0f;
            SolveMass(factor, solution, dof, p.max_dof);
            diagonal[d] = solution[d];
        }
        if (state.joint_type[offset] == ArticulationJointType::FloatingBase) {
            const float rotation = (diagonal[0] + diagonal[1] + diagonal[2]) / 3.0f;
            const float translation = (diagonal[3] + diagonal[4] + diagonal[5]) / 3.0f;
            for (uint32_t i = 0u; i < 3u; ++i) {
                diagonal[i] = rotation;
                diagonal[i + 3u] = translation;
            }
        }
        for (uint32_t local = 0u; local < count; ++local) {
            const uint32_t link = offset + local;
            const uint32_t body = (articulation / p.articulations_per_env) * p.bodies_per_env +
                state.link_body[link];
            const auto pose = state.link_pose[link];
            const auto point = mg::Add(pose.position,
                mg::RotateByQuatNormalized(pose.rotation, state.link_inertial_frame[link].position));
            float weight[2] = {};
            for (uint32_t axis = 0u; axis < 6u; ++axis) {
                for (uint32_t d = 0u; d < dof; ++d) row[d] = 0.0f;
                const math::Vec3 unit{axis % 3u == 0u ? 1.0f : 0.0f,
                                     axis % 3u == 1u ? 1.0f : 0.0f,
                                     axis % 3u == 2u ? 1.0f : 0.0f};
                uint32_t walk = link;
                while (walk != kInvalidLink) {
                    if (JointDofCountDevice(state.joint_type[walk]) != 0u)
                        AccumulateChainJointForce(state, articulation, walk,
                            LocalDofIndexDevice(state, offset, walk), p.max_dof, point,
                            axis < 3u ? unit : math::Vec3{}, axis < 3u ? math::Vec3{} : unit, row);
                    const uint32_t parent = state.parent_link[walk];
                    walk = parent == kInvalidLink ? kInvalidLink : offset + parent;
                }
                for (uint32_t d = 0u; d < dof; ++d) solution[d] = row[d];
                SolveMass(factor, solution, dof, p.max_dof);
                for (uint32_t d = 0u; d < dof; ++d) weight[axis / 3u] += row[d] * solution[d];
            }
            model.body_invweight0[2u * body] = weight[0] / 3.0f;
            model.body_invweight0[2u * body + 1u] = weight[1] / 3.0f;
        }
    }
}

// One articulation owns the kinematics, bias, mass factor and unconstrained velocity update; the factor, the
// solve vectors and the DOF maps live in shared memory.
template <uint32_t Width, bool StageLinks = false>
__global__ void ArticulationDynamicsKernel(ArticulationDeviceState state, DataView data,
    ArticulationTreeView tree, ArticulationDynamicsParams p) {
    extern __shared__ float shared[];
    constexpr bool Packed = Width <= 32u;
    using Group = TreeGroup<Packed>;
    const uint32_t articulation = Group::Index();
    if (articulation >= state.articulation_count) return;
    const uint32_t lane = Group::Lane();
    const uint32_t offset = state.articulation_link_offset[articulation];
    const uint32_t count = state.articulation_link_count[articulation];
    const uint32_t stride = p.max_dof;
    const uint32_t work_words = stride * MassWorkStride(stride);
    const uint32_t comp_words = StageLinks ? p.max_links * (sizeof(LinkSpatialInertia) / sizeof(float)) : 0u;
    const uint32_t xform_words = StageLinks ? p.max_links * (sizeof(LinkSpatialTransform) / sizeof(float)) : 0u;
    const uint32_t overlay_words = StageLinks ? max(work_words, comp_words) : work_words;
    const uint32_t words = overlay_words + 4u * stride + p.max_links + xform_words;
    float* const work = shared + (Packed ? threadIdx.x / 32u * words : 0u);
    float* const velocity = work + overlay_words;
    float* const acceleration = velocity + stride;
    uint32_t* const dof_link = reinterpret_cast<uint32_t*>(acceleration + stride);
    uint32_t* const dof_component = dof_link + stride;
    uint32_t* const link_dof = dof_component + stride;
    const uint32_t dof = BuildDofMaps<Packed>(state, articulation, stride, dof_link, dof_component, link_dof,
                                      data.env_status);
    if (dof == kInvalidLink) return;
    float* const bias = data.articulation_bias + size_t{articulation} * stride;
    float* const factor = data.m_factor + size_t{articulation} * stride * stride;
    const math::Vec3 gravity{p.gravity[0], p.gravity[1], p.gravity[2]};
    // Transforms stay live across the solve; composite inertia shares SMEM with the later mass factor.
    auto* transforms = StageLinks ? reinterpret_cast<LinkSpatialTransform*>(link_dof + p.max_links) :
                                  state.link_xup + offset;
    auto* composite = StageLinks ? reinterpret_cast<LinkSpatialInertia*>(work) :
        reinterpret_cast<LinkSpatialInertia*>(data.link_composite_inertia) + offset;
    PrepareArticulationKinematics<Packed>(state, data.link_wrench, p.apply_link_wrench, tree, transforms);
    for (uint32_t depth = 0u; depth <= tree.max_depth[articulation]; ++depth) {
        for (uint32_t local = lane; local < count; local += Group::Width()) {
            const uint32_t link = offset + local;
            if (tree.depth[link] != depth) continue;
            float a[6];
            const uint32_t parent = state.parent_link[link];
            if (parent != kInvalidLink) {
                TransformMotion(transforms[local], state.link_acceleration[offset + parent].a, a);
            } else if (state.joint_type[link] == ArticulationJointType::FloatingBase) {
                const auto g = RotateByQuatInverse(state.base_pose[articulation].rotation, gravity);
                Zero6(a);
                a[3] = -g.x; a[4] = -g.y; a[5] = -g.z;
            } else {
                float world[6];
                GravityAcceleration(gravity, world);
                TransformMotion(transforms[local], world, a);
            }
            Add6InPlace(a, state.link_velocity_bias[link].v);
            ArrayToAccel(a, &state.link_acceleration[link]);
        }
        Group::Sync();
    }
    for (uint32_t local = lane; local < count; local += Group::Width()) {
        const uint32_t link = offset + local;
        float force[6];
        Mat66MulVec6(state.link_inertia[link].I, state.link_acceleration[link].a, force);
        Add6InPlace(state.link_bias_force[link].p, force);
        if (LinkGravityCompensation(state, data, link, p.links_per_env, p.bodies_per_env, gravity, force)) {
            for (uint32_t c = 0u; c < 6u; ++c) state.link_bias_force[link].p[c] -= force[c];
        }
    }
    Group::Sync();
    for (uint32_t remaining = tree.max_depth[articulation] + 1u; remaining > 0u; --remaining) {
        for (uint32_t local = lane; local < count; local += Group::Width()) {
            const uint32_t link = offset + local;
            if (tree.depth[link] != remaining - 1u) continue;
            for (uint32_t i = tree.child_range[2u * link]; i < tree.child_range[2u * link + 1u]; ++i) {
                const uint32_t child = tree.children[i];
                float force[6];
                TransformForceTranspose(transforms[child - offset], state.link_bias_force[child].p, force);
                Add6InPlace(state.link_bias_force[link].p, force);
            }
        }
        Group::Sync();
    }
    for (uint32_t d = lane; d < stride; d += Group::Width()) {
        if (d >= dof) { bias[d] = 0.0f; continue; }
        const uint32_t link = dof_link[d], component = dof_component[d];
        const bool scalar = component == kInvalidLink;
        velocity[d] = DofVelocity(state, link, component);
        bias[d] = scalar ? Dot6(state.joint_motion_subspace[link].s, state.link_bias_force[link].p)
                         : state.link_bias_force[link].p[component];
        if (scalar) bias[d] += data.joint_gravity_force[link];
        const bool spherical = state.joint_type[link] == ArticulationJointType::Spherical;
        const float damping = scalar ? state.joint_damping[link] +
            (p.fold_drive_damping != 0u ? data.drive_dissipation[link] : 0.0f)
            : spherical ? state.joint_damping[link] : 0.0f;
        const float spring = scalar ?
            state.joint_stiffness[link] * (state.q[link] - state.joint_spring_reference[link]) : 0.0f;
        acceleration[d] = (scalar ? state.tau[link] : 0.0f) - bias[d] - damping * velocity[d] - spring;
    }
    Group::Sync();
    if (p.reuse_mass == 0u) {
        ComputeArticulationMass<Packed>(state, stride,
            composite, transforms, data.m,
            p.fold_drive_damping != 0u ? data.drive_dissipation : nullptr, p.dt, tree, link_dof);
        Group::Sync();
    }
    const float* mass = data.m + size_t{articulation} * stride * stride;
    if constexpr (Packed) {
        WarpMassSolve<Width>(mass, factor, work, acceleration, dof, stride, p.reuse_mass != 0u);
    } else {
        if (p.reuse_mass == 0u) FactorMass(mass, nullptr, work, factor, dof, stride);
        else LoadMassFactor(factor, work, dof, stride);
        SolveMassBlock(work, acceleration, dof);
    }
    for (uint32_t local = lane; local < count; local += Group::Width()) {
        const uint32_t link = offset + local;
        state.qddot[link] = 0.0f;
        if (p.integrate_velocity != 0u) data.link_wrench[link] = {};
    }
    Group::Sync();
    for (uint32_t d = lane; d < dof; d += Group::Width()) {
        const uint32_t link = dof_link[d], component = dof_component[d];
        if (component == kInvalidLink) {
            state.qddot[link] = acceleration[d];
            if (p.integrate_velocity != 0u) state.qdot[link] = velocity[d] + p.dt * acceleration[d];
        } else if (p.integrate_velocity != 0u) {
            // The root's linear velocity steps with its origin's classical acceleration, as MuJoCo's free joint.
            const uint32_t i = component % 3u, j = (i + 1u) % 3u, k = (i + 2u) % 3u;
            const float transport = component < 3u ? 0.0f :
                velocity[d - component + j] * velocity[d - i + k] - velocity[d - component + k] * velocity[d - i + j];
            DofVelocity(state, link, component) = velocity[d] + p.dt * (acceleration[d] + transport);
        }
    }
    Group::Sync();
    for (uint32_t depth = 0u; depth <= tree.max_depth[articulation]; ++depth) {
        for (uint32_t local = lane; local < count; local += Group::Width()) {
            const uint32_t link = offset + local;
            if (tree.depth[link] != depth) continue;
            float a[6];
            const uint32_t parent = state.parent_link[link];
            if (state.joint_type[link] == ArticulationJointType::FloatingBase) {
                const auto g = RotateByQuatInverse(state.base_pose[articulation].rotation, gravity);
                for (uint32_t c = 0u; c < 6u; ++c) a[c] = acceleration[c];
                a[3] -= g.x; a[4] -= g.y; a[5] -= g.z;
            } else {
                if (parent != kInvalidLink) {
                    TransformMotion(transforms[local], state.link_acceleration[offset + parent].a, a);
                } else {
                    float world[6];
                    GravityAcceleration(gravity, world);
                    TransformMotion(transforms[local], world, a);
                }
                for (uint32_t c = 0u; c < 6u; ++c)
                    a[c] += state.link_velocity_bias[link].v[c] +
                            state.joint_motion_subspace[link].s[c] * state.qddot[link];
                if (state.joint_type[link] == ArticulationJointType::Spherical)
                    for (uint32_t c = 0u; c < 3u; ++c) a[c] += acceleration[link_dof[local] + c];
            }
            ArrayToAccel(a, &state.link_acceleration[link]);
        }
        Group::Sync();
    }
}

__global__ void FkLinkVelocitiesKernel(ArticulationDeviceState state, ArticulationTreeView tree) {
    using Group = TreeGroup<true>;
    const uint32_t articulation = Group::Index();
    if (articulation >= state.articulation_count) return;
    const uint32_t offset = state.articulation_link_offset[articulation];
    const uint32_t count = state.articulation_link_count[articulation];
    // A thread's first link keeps its joint transform and motion subspace through the sweep.
    LinkSpatialTransform own_transform{};
    float own_subspace[6] = {};
    if (Group::Lane() < count) {
        own_transform = JointTransform(state, offset + Group::Lane());
        MotionSubspaceForJoint(state.joint_type[offset + Group::Lane()], state.joint_axis[offset + Group::Lane()],
                               own_subspace);
    }
    for (uint32_t depth = 0u; depth <= tree.max_depth[articulation]; ++depth) {
        for (uint32_t local = Group::Lane(); local < count; local += Group::Width()) {
            const uint32_t link = offset + local;
            if (tree.depth[link] != depth) continue;
            const uint32_t parent = state.parent_link[link];
            if (parent == kInvalidLink && state.joint_type[link] == ArticulationJointType::FloatingBase)
                continue;
            float parent_velocity[6] = {};
            if (parent != kInvalidLink) SpatialToArray(state.link_velocity[offset + parent], parent_velocity);
            LinkSpatialTransform transform = own_transform;
            float subspace[6];
            for (uint32_t component = 0u; component < 6u; ++component) subspace[component] = own_subspace[component];
            if (local != Group::Lane()) {
                transform = JointTransform(state, link);
                MotionSubspaceForJoint(state.joint_type[link], state.joint_axis[link], subspace);
            }
            float velocity[6];
            TransformMotion(transform, parent_velocity, velocity);
            for (uint32_t component = 0u; component < 6u; ++component)
                velocity[component] += subspace[component] * state.qdot[link];
            if (state.joint_type[link] == ArticulationJointType::Spherical) {
                velocity[0] += state.joint_angular_velocity[link].x;
                velocity[1] += state.joint_angular_velocity[link].y;
                velocity[2] += state.joint_angular_velocity[link].z;
            }
            ArrayToSpatial(velocity, &state.link_velocity[link]);
        }
        Group::Sync();
    }
}

// A coupled joint takes its root's coordinate exactly; roots are never written here.
__global__ void SnapMimicJointsKernel(ArticulationDeviceState state,
                                      const uint32_t* __restrict__ mimic_source_link,
                                      const float* __restrict__ mimic_multiplier,
                                      const float* __restrict__ mimic_offset) {
    const uint32_t link = blockIdx.x * blockDim.x + threadIdx.x;
    if (link >= state.total_link_count) {
        return;
    }
    float scale = 1.0f;
    float shift = 0.0f;
    const uint32_t root = MimicRootDevice(state, mimic_source_link, mimic_multiplier,
                                          mimic_offset, link, &scale, &shift);
    if (root != link) {
        state.q[link] = scale * state.q[root] + shift;
    }
}

__device__ math::Vec3 RotateByQuatForward(math::Quat q, math::Vec3 v) {
    const float norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if (norm_sq > 1.0e-12f) {
        const float inv = rsqrtf(norm_sq);
        q.w *= inv;
        q.x *= inv;
        q.y *= inv;
        q.z *= inv;
    }
    const math::Vec3 qv = MakeVec3(q.x, q.y, q.z);
    const math::Vec3 t = Scale(Cross3(qv, v), 2.0f);
    return Add(v, Add(Scale(t, q.w), Cross3(qv, t)));
}

__forceinline__ __device__ math::Quat QuatMulForward(math::Quat a, math::Quat b) {
    return mg::QuatMul(a, b);
}

__forceinline__ __device__ math::Quat QuatNormalizeForward(math::Quat q) {
    return mg::QuatNormalizeForwardRsqrt(q, 1.0e-24f);
}


__device__ void IntegrateFloatingBasePose(ArticulationDeviceState state,
    uint32_t root, uint32_t articulation, const LinkSpatialVel* link_velocity_pseudo, float dt) {
    const float* rv = state.link_velocity[root].v;
    math::Transform pose = state.base_pose[articulation];

    float v[6];
    if (link_velocity_pseudo != nullptr) {
        const float* pv = link_velocity_pseudo[root].v;
        for (uint32_t i = 0u; i < 6u; ++i) v[i] = rv[i] + pv[i];
    } else {
        for (uint32_t i = 0u; i < 6u; ++i) v[i] = rv[i];
    }

    const math::Vec3 v_lin_body = MakeVec3(v[3], v[4], v[5]);
    const math::Vec3 v_lin_world = RotateByQuatForward(pose.rotation, v_lin_body);
    pose.position = Add(pose.position, Scale(v_lin_world, dt));

    math::Quat dq;
    dq.w = 1.0f;
    dq.x = 0.5f * v[0] * dt;
    dq.y = 0.5f * v[1] * dt;
    dq.z = 0.5f * v[2] * dt;
    pose.rotation = QuatNormalizeForward(QuatMulForward(pose.rotation, dq));
    // The linear velocity keeps its world direction through the turn.
    const math::Vec3 turned = RotateByQuatInverse(QuatNormalizeForward(dq), MakeVec3(rv[3], rv[4], rv[5]));
    state.link_velocity[root].v[3] = turned.x;
    state.link_velocity[root].v[4] = turned.y;
    state.link_velocity[root].v[5] = turned.z;

    state.base_pose[articulation] = pose;
}

__global__ void IntegratePositionArticulationKernel(ArticulationDeviceState state,
                                                    const float* __restrict__ qdot_pseudo,
                                                    const LinkSpatialVel* link_velocity_pseudo, float dt) {
    const uint32_t link = blockIdx.x * blockDim.x + threadIdx.x;
    if (link >= state.total_link_count) {
        return;
    }
    if (qdot_pseudo != nullptr) {
        state.q[link] += (state.qdot[link] + qdot_pseudo[link]) * dt;
    } else {
        state.q[link] += state.qdot[link] * dt;
    }
    if (state.parent_link[link] == kInvalidLink &&
        state.joint_type[link] == ArticulationJointType::FloatingBase)
        IntegrateFloatingBasePose(state, link, state.link_to_articulation[link], link_velocity_pseudo, dt);
    if (state.joint_type[link] == ArticulationJointType::Spherical) {
        math::Vec3 w = state.joint_angular_velocity[link];
        if (link_velocity_pseudo != nullptr)
            w = Add(w, MakeVec3(link_velocity_pseudo[link].v[0], link_velocity_pseudo[link].v[1],
                                link_velocity_pseudo[link].v[2]));
        math::Quat turn;
        turn.w = 1.0f;
        turn.x = 0.5f * w.x * dt;
        turn.y = 0.5f * w.y * dt;
        turn.z = 0.5f * w.z * dt;
        state.joint_rotation[link] = QuatNormalizeForward(QuatMulForward(state.joint_rotation[link], turn));
    }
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

DriveControlView MakeDriveControlView(const DataView& data) {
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

// Controllers provide an affine effort and its bounds to the common row solver.
// Passive joint damping stays in ABA; feedforward is an independent generalized load.
__global__ void ApplyAffineDriveKernel(ArticulationDeviceState state,
                                       DriveControlView drive, uint32_t mode,
                                       uint32_t links_per_env, bool implicit, float dt,
                                       const float* joint_gravity_force) {
    const uint32_t link = blockIdx.x * blockDim.x + threadIdx.x;
    if (link >= state.total_link_count) return;
    drive.command[link] = drive.dissipation[link] = 0.0f;
    drive.lower[link] = drive.upper[link] = 0.0f;
    state.tau[link] = 0.0f;
    if (JointDofCountDevice(state.joint_type[link]) != 1u) return;

    const auto control = static_cast<ArticulationControlMode>(mode);
    const bool inverse_dynamics = control == ArticulationControlMode::ComputedTorque ||
                                  control == ArticulationControlMode::Osc;
    const bool position_control = control == ArticulationControlMode::PDPosition || inverse_dynamics;
    const bool velocity_control = control == ArticulationControlMode::Velocity;
    if ((position_control && (!isfinite(drive.target[link]) ||
            !isfinite(drive.stiffness[link]) || drive.stiffness[link] < 0.0f ||
            !isfinite(drive.damping[link]) || (implicit && drive.damping[link] < 0.0f))) ||
        ((position_control || velocity_control) && !isfinite(drive.velocity_target[link])) ||
        (velocity_control && (!isfinite(drive.stiffness[link]) || drive.stiffness[link] < 0.0f)) ||
        (control == ArticulationControlMode::ComputedTorque && !isfinite(drive.acceleration_target[link])) ||
        (control == ArticulationControlMode::Actuator && !isfinite(drive.noload_speed[link]))) {
        atomicOr(drive.status + link / links_per_env, kEnvStatusControlFailure);
        return;
    }
    const float velocity = state.qdot[link];
    const float limit = drive.force_limit[link];
    float lower = limit > 0.0f ? -limit : -FLT_MAX;
    float upper = limit > 0.0f ? limit : FLT_MAX;
    float bias = 0.0f;
    float damping = 0.0f;
    switch (control) {
        case ArticulationControlMode::PDPosition:
            // An implicit spring is evaluated at the end of the step, adding dt kp to the damping.
            damping = drive.damping[link] + (implicit ? dt * drive.stiffness[link] : 0.0f);
            bias = drive.stiffness[link] * (drive.target[link] - state.q[link]) +
                   damping * drive.velocity_target[link];
            break;
        case ArticulationControlMode::Velocity:
            damping = drive.stiffness[link];
            bias = damping * drive.velocity_target[link];
            break;
        case ArticulationControlMode::Torque:
        case ArticulationControlMode::Actuator:
            bias = drive.target[link];
            if (control == ArticulationControlMode::Actuator && limit > 0.0f &&
                drive.noload_speed[link] > 0.0f) {
                const float speed_bias = limit * velocity / drive.noload_speed[link];
                lower = fminf(fmaxf(-limit - speed_bias, -limit), limit);
                upper = fminf(fmaxf(limit - speed_bias, -limit), limit);
            }
            break;
        case ArticulationControlMode::ComputedTorque:
        case ArticulationControlMode::Osc:
            break;
    }
    // The force limit bounds the whole effort; as in MuJoCo, a drive clamped at the step
    // start applies its clamped effort without the implicit damping derivative.
    const float effort = bias - damping * velocity;
    const float gravity_force = joint_gravity_force[link];
    const bool saturated = effort < lower || effort > upper;
    const float joint_limit = drive.joint_force_limit[link];
    if (implicit && joint_limit > 0.0f) {
        // A joint range clamps the step-start effort and, as in MuJoCo, keeps the implicit damping unclamped.
        bias = fminf(fmaxf(fminf(fmaxf(effort, lower), upper) + gravity_force, -joint_limit), joint_limit);
        damping = saturated ? 0.0f : damping;
        bias += damping * velocity;
        lower = -FLT_MAX;
        upper = FLT_MAX;
    } else if (!implicit || saturated) {
        bias = effort + gravity_force;
        damping = 0.0f;
        lower += gravity_force;
        upper += gravity_force;
        if (joint_limit > 0.0f) {
            lower = fminf(fmaxf(lower, -joint_limit), joint_limit);
            upper = fminf(fmaxf(upper, -joint_limit), joint_limit);
        }
    } else {
        // The row clamps the command bias = effort + damping * velocity.
        bias += gravity_force;
        lower += gravity_force + damping * velocity;
        upper += gravity_force + damping * velocity;
    }
    if (inverse_dynamics) {
        lower = (limit > 0.0f ? -limit : -FLT_MAX) + gravity_force;
        upper = (limit > 0.0f ? limit : FLT_MAX) + gravity_force;
        if (joint_limit > 0.0f) {
            lower = fminf(fmaxf(lower, -joint_limit), joint_limit);
            upper = fminf(fmaxf(upper, -joint_limit), joint_limit);
        }
    }
    const float feedforward = drive.feedforward[link];
    if (!isfinite(bias) || !isfinite(damping) || damping < 0.0f ||
        !isfinite(limit) || !isfinite(feedforward) || !isfinite(velocity) || !isfinite(state.q[link])) {
        atomicOr(drive.status + link / links_per_env, kEnvStatusControlFailure);
        return;
    }
    drive.command[link] = bias;
    drive.dissipation[link] = damping;
    drive.lower[link] = lower;
    drive.upper[link] = upper;
    state.tau[link] = inverse_dynamics ? 0.0f : feedforward;
}

__device__ float ActuatorVelocityDerivative(const DriveControlView& drive, ArticulationControlMode mode,
                                           uint32_t link, float gravity_force) {
    if (drive.force_limit[link] > 0.0f && fabsf(drive.command[link] - gravity_force) > drive.force_limit[link])
        return 0.0f;
    return mode == ArticulationControlMode::PDPosition ? drive.damping[link] :
           mode == ArticulationControlMode::Velocity ? drive.stiffness[link] : 0.0f;
}

// A MuJoCo integrator solves contacts with the plain mass, then maps the step's velocity change through
// (M + dt D)^-1 M; D holds joint damping and, for implicitfast, unclamped servo velocity gains.
__global__ void ArticulationDampingKernel(ArticulationDeviceState state, DataView data,
                                          DriveControlView drive, ArticulationDampingParams p) {
    extern __shared__ float shared[];
    const uint32_t articulation = blockIdx.x;
    const uint32_t stride = p.max_dof;
    float* const work = shared;
    float* const change = work + size_t{stride} * MassWorkStride(stride);
    float* const damping = change + stride;
    uint32_t* const dof_link = reinterpret_cast<uint32_t*>(damping + stride);
    uint32_t* const dof_component = dof_link + stride;
    const uint32_t dof = BuildDofMaps(state, articulation, stride, dof_link, dof_component, nullptr,
                                      data.env_status);
    if (dof == kInvalidLink) return;
    const size_t base = size_t{articulation} * stride;
    const auto control = static_cast<ArticulationControlMode>(p.mode);
    int damped = 0;
    for (uint32_t d = threadIdx.x; d < dof; d += blockDim.x) {
        const uint32_t link = dof_link[d], component = dof_component[d];
        const bool scalar = component == kInvalidLink;
        const bool spherical = state.joint_type[link] == ArticulationJointType::Spherical;
        float value = scalar || spherical ? state.joint_damping[link] : 0.0f;
        // Only the actuator's own range drops the derivative; a joint range keeps it, as in MuJoCo.
        if (scalar && p.actuator_derivative != 0u)
            value += ActuatorVelocityDerivative(drive, control, link, data.joint_gravity_force[link]);
        const float velocity = DofVelocity(state, link, component);
        damping[d] = p.dt * value;
        change[d] = damping[d] * (velocity - data.step_qdot_flat[base + d]);
        damped |= value != 0.0f;
    }
    if (__syncthreads_or(damped) == 0) return;
    FactorMass(data.m + base * stride, damping, work, nullptr, dof, stride);
    SolveMassBlock(work, change, dof);
    for (uint32_t d = threadIdx.x; d < dof; d += blockDim.x) {
        const uint32_t link = dof_link[d], component = dof_component[d];
        float& velocity = DofVelocity(state, link, component);
        velocity -= change[d];
        data.qdot_flat[base + d] = velocity;
        if (component == kInvalidLink && p.actuator_derivative != 0u && p.readout_drives != 0u) {
            const float derivative = ActuatorVelocityDerivative(drive, control, link, data.joint_gravity_force[link]);
            const float correction = derivative * (velocity - data.step_qdot_flat[base + d]);
            data.actuator_effort_requested[link] -= correction;
            data.actuator_effort[link] -= correction;
            state.tau[link] -= correction;
        }
    }
}

__global__ void ReadoutDrivesKernel(ArticulationDeviceState state,
                                    DriveControlView drive, const float* lambda,
                                    ReadoutDrivesParams params, float* requested,
                                    float* applied, float* saturated) {
    const uint32_t link = blockIdx.x * blockDim.x + threadIdx.x;
    if (link >= state.total_link_count) return;
    requested[link] = applied[link] = saturated[link] = 0.0f;
    if (JointDofCountDevice(state.joint_type[link]) != 1u) return;
    const uint32_t env = link / params.links_per_env;
    const uint32_t local = link - env * params.links_per_env;
    const uint32_t row = env * params.rows_per_env + params.first_drive_row + local;
    const float effort = drive.command[link] - drive.dissipation[link] * state.qdot[link];
    requested[link] = effort;
    applied[link] = lambda[row] / params.dt - drive.dissipation[link] * state.qdot[link];
    saturated[link] = drive.command[link] < drive.lower[link] ||
        drive.command[link] > drive.upper[link] ? 1.0f : 0.0f;
    state.tau[link] += applied[link];
}

// The world inertia tensor is refreshed before any contact impulses are applied.
__global__ void BodyIntegrateVelocityKernel(math::Vec3* body_linear_velocity,
                                      math::Vec3* body_angular_velocity,
                                      math::Vec3* body_force,
                                      math::Vec3* body_torque,
                                      const float* body_inv_mass,
                                      const float* body_gravity_compensation,
                                      const math::Transform* body_pose,
                                      const math::Transform* body_inertial_frame,
                                      const math::Vec3* body_inv_inertia,
                                      math::SymmetricMat3* body_world_inv_inertia,
                                      uint32_t total_body_count,
                                      math::Vec3 gravity,
                                      float dt, uint32_t clear_forces) {
    const uint32_t body = blockIdx.x * blockDim.x + threadIdx.x;
    if (body >= total_body_count) {
        return;
    }
    const math::Vec3 force = body_force[body];
    const math::Vec3 torque = body_torque[body];
    if (clear_forces != 0u) {
        body_force[body] = {};
        body_torque[body] = {};
    }
    if (body_inv_mass[body] <= 0.0f) {
        body_world_inv_inertia[body] = math::SymmetricMat3{};
        return;
    }
    body_world_inv_inertia[body] = BodyWorldInverseInertia(
        body_pose[body], body_inertial_frame[body], body_inv_inertia[body]);
    body_linear_velocity[body] +=
        (gravity * (1.0f - body_gravity_compensation[body]) + force * body_inv_mass[body]) * dt;
    body_angular_velocity[body] += body_world_inv_inertia[body].Multiply(torque) * dt;
}

__global__ void ClearGyroStatusKernel(uint32_t* status, uint32_t env_count) {
    const uint32_t env = blockIdx.x * blockDim.x + threadIdx.x;
    if (env < env_count) status[env] &= ~kEnvStatusGyroFailure;
}

// The midpoint momentum equation and Cayley pose update share one time layer.
__global__ void BodyIntegratePositionKernel(math::Transform* body_pose,
                                            const math::Vec3* body_linear_velocity,
                                            math::Vec3* body_angular_velocity,
                                            const math::Vec3* body_pseudo_lin_vel,
                                            const math::Vec3* body_pseudo_ang_vel,
                                            const float* body_inv_mass,
                                            const math::Transform* body_inertial_frame,
                                            const math::Vec3* body_inv_inertia,
                                            math::SymmetricMat3* body_world_inv_inertia,
                                            float* gyro_residual,
                                            uint32_t* gyro_iterations,
                                            uint32_t* gyro_status,
                                            uint32_t* env_status,
                                            uint32_t bodies_per_env,
                                            uint32_t total_body_count,
                                            float dt) {
    const uint32_t body = blockIdx.x * blockDim.x + threadIdx.x;
    if (body >= total_body_count) {
        return;
    }
    gyro_residual[body] = 0.0f;
    gyro_iterations[body] = gyro_status[body] = 0u;
    if (body_inv_mass[body] <= 0.0f) return;
    math::Transform pose = body_pose[body];
    const auto& frame = body_inertial_frame[body];
    const math::Vec3 inv_i = body_inv_inertia[body];
    const math::Quat principal = mg::QuatNormalizeRsqrt(mg::QuatMul(pose.rotation, frame.rotation), 1.0e-12f);
    const math::Quat inverse = mg::MakeQuat(principal.w, -principal.x, -principal.y, -principal.z);
    const math::Vec3 w0 = mg::RotateByQuatNormalized(inverse, body_angular_velocity[body]);
    const GyroResult gyro = SolveFreeRotation(w0, inv_i, dt);
    gyro_residual[body] = gyro.residual;
    gyro_iterations[body] = gyro.iterations;
    gyro_status[body] = gyro.status;
    if (gyro.status != 0u) {
        atomicOr(env_status + body / bodies_per_env, kEnvStatusGyroFailure);
        return;
    }
    const math::Vec3 momentum = mg::RotateByQuatNormalized(principal,
        {w0.x / inv_i.x, w0.y / inv_i.y, w0.z / inv_i.z});
    math::Vec3 v = body_linear_velocity[body];
    const math::Vec3 w = mg::RotateByQuatNormalized(principal, gyro.midpoint);
    const math::Vec3 center = BodyCenterOfMass(pose, frame);
    const math::Quat dq = mg::MakeQuat(1.0f, 0.5f * dt * w.x, 0.5f * dt * w.y, 0.5f * dt * w.z);
    math::Quat q = mg::QuatNormalizeRsqrt(mg::QuatMul(dq, pose.rotation), 1.0e-12f);
    if (body_pseudo_lin_vel != nullptr) {
        v += body_pseudo_lin_vel[body];
        const math::Vec3 wp = body_pseudo_ang_vel[body];
        const math::Quat pseudo = mg::MakeQuat(1.0f, 0.5f * dt * wp.x, 0.5f * dt * wp.y, 0.5f * dt * wp.z);
        q = mg::QuatNormalizeRsqrt(mg::QuatMul(pseudo, q), 1.0e-12f);
    }
    pose.rotation = q;
    const math::Vec3 offset = mg::RotateByQuatNormalized(q, frame.position);
    pose.position = mg::Sub(mg::Add(center, mg::Scale(v, dt)), offset);
    body_pose[body] = pose;
    const auto inverse_inertia = BodyWorldInverseInertia(pose, frame, inv_i);
    body_world_inv_inertia[body] = inverse_inertia;
    body_angular_velocity[body] = inverse_inertia.Multiply(momentum);
}

// --- FkWorldPoses ---

__device__ math::Vec3 AddVec(math::Vec3 a, math::Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

__device__ math::Vec3 ScaleVec(math::Vec3 v, float s) {
    return {v.x * s, v.y * s, v.z * s};
}

using mg::MakeQuat;
using mg::QuatIdentity;
using mg::QuatMul;

__forceinline__ __device__ math::Quat QuatNormalize(math::Quat q) {
    return mg::QuatNormalizeRsqrt(q, 1.0e-12f);
}

__device__ math::Vec3 RotateByQuat(math::Quat q, math::Vec3 v) {
    const float norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if (norm_sq > 1.0e-12f) {
        const float inv_norm = rsqrtf(norm_sq);
        q.w *= inv_norm;
        q.x *= inv_norm;
        q.y *= inv_norm;
        q.z *= inv_norm;
    }
    const math::Vec3 qv{q.x, q.y, q.z};
    const math::Vec3 t = ScaleVec(Cross3(qv, v), 2.0f);
    const math::Vec3 wt = ScaleVec(t, q.w);
    const math::Vec3 qvt = Cross3(qv, t);
    return AddVec(AddVec(v, wt), qvt);
}

__device__ math::Transform ComposeTransform(const math::Transform& lhs,
                                            const math::Transform& rhs) {
    math::Transform out;
    out.position = AddVec(lhs.position, RotateByQuat(lhs.rotation, rhs.position));
    out.rotation = QuatNormalize(QuatMul(lhs.rotation, rhs.rotation));
    return out;
}

__device__ math::Transform RelativeTransform(const ArticulationDeviceState& state,
                                             uint32_t link) {
    return JointRelativeFrame(state.joint_type[link], state.joint_axis[link],
        state.link_local_pose[link], state.parent_offset[link], state.q[link], state.joint_rotation[link]);
}

constexpr uint32_t kTaskDimension = 6u;

enum class ControlVector : uint32_t {
    Links, Dofs, Chain, Diagonal, Rhs, Solution, Bias, Posture, Count
};
constexpr uint32_t kControlVectorCount = static_cast<uint32_t>(ControlVector::Count);
static_assert(kControlVectorCount == 8u && sizeof(float) == sizeof(uint32_t));

struct ControlScratch {
    uint32_t* words;
    uint32_t max_dof;

    __device__ uint32_t* Indices(ControlVector vector) const {
        return words + size_t{static_cast<uint32_t>(vector)} * max_dof;
    }
    __device__ float* Values(ControlVector vector) const {
        return reinterpret_cast<float*>(Indices(vector));
    }
};

__device__ ControlScratch BindControlScratch(uint32_t* words, uint32_t articulation,
                                              uint32_t max_dof) {
    const size_t stride = size_t{max_dof} * kControlVectorCount;
    return {words + size_t{articulation} * stride, max_dof};
}

// LDL factors use arena storage sized from the articulation, without a controller-specific DOF cap.
__device__ bool FactorControlMass(float* matrix, uint32_t n, uint32_t stride,
                                   float* diagonal) {
    for (uint32_t j = 0u; j < n; ++j) {
        double pivot = matrix[j * stride + j];
        for (uint32_t k = 0u; k < j; ++k) {
            const double value = matrix[j * stride + k];
            pivot -= value * value * diagonal[k];
        }
        if (!(pivot > 0.0) || !isfinite(pivot)) return false;
        diagonal[j] = static_cast<float>(pivot);
        for (uint32_t i = j + 1u; i < n; ++i) {
            double value = matrix[i * stride + j];
            for (uint32_t k = 0u; k < j; ++k)
                value -= static_cast<double>(matrix[i * stride + k]) *
                         matrix[j * stride + k] * diagonal[k];
            matrix[i * stride + j] = static_cast<float>(value / pivot);
        }
    }
    return true;
}

__device__ void SolveControlMass(const float* factor, const float* diagonal,
                                  uint32_t n, uint32_t stride,
                                  const float* rhs, float* solution) {
    for (uint32_t i = 0u; i < n; ++i) {
        double value = rhs[i];
        for (uint32_t j = 0u; j < i; ++j)
            value -= static_cast<double>(factor[i * stride + j]) * solution[j];
        solution[i] = static_cast<float>(value);
    }
    for (uint32_t i = 0u; i < n; ++i) solution[i] /= diagonal[i];
    for (uint32_t ii = n; ii > 0u; --ii) {
        const uint32_t i = ii - 1u;
        double value = solution[i];
        for (uint32_t j = i + 1u; j < n; ++j)
            value -= static_cast<double>(factor[j * stride + i]) * solution[j];
        solution[i] = static_cast<float>(value);
    }
}

// A symmetric pseudoinverse discards unreachable task directions at the float precision floor.
__device__ void InvertTaskResponse(float* matrix, uint32_t n, float* inverse) {
    float vectors[kTaskDimension * kTaskDimension] = {};
    for (uint32_t i = 0u; i < n; ++i) vectors[i * kTaskDimension + i] = 1.0f;
    for (uint32_t sweep = 0u; sweep < 24u; ++sweep) {
        bool changed = false;
        for (uint32_t p = 0u; p < n; ++p) {
            for (uint32_t q = p + 1u; q < n; ++q) {
                const float app = matrix[p * kTaskDimension + p];
                const float aqq = matrix[q * kTaskDimension + q];
                const float apq = matrix[p * kTaskDimension + q];
                if (fabsf(apq) <= FLT_EPSILON * (fabsf(app) + fabsf(aqq))) continue;
                changed = true;
                const double theta = (static_cast<double>(aqq) - app) / (2.0 * apq);
                const float tangent = static_cast<float>(copysign(1.0, theta) /
                    (fabs(theta) + sqrt(1.0 + theta * theta)));
                const float cosine = rsqrtf(1.0f + tangent * tangent);
                const float sine = tangent * cosine;
                for (uint32_t k = 0u; k < n; ++k) {
                    if (k != p && k != q) {
                        const float kp = matrix[k * kTaskDimension + p];
                        const float kq = matrix[k * kTaskDimension + q];
                        matrix[k * kTaskDimension + p] = matrix[p * kTaskDimension + k] = cosine * kp - sine * kq;
                        matrix[k * kTaskDimension + q] = matrix[q * kTaskDimension + k] = sine * kp + cosine * kq;
                    }
                    const float vp = vectors[k * kTaskDimension + p];
                    const float vq = vectors[k * kTaskDimension + q];
                    vectors[k * kTaskDimension + p] = cosine * vp - sine * vq;
                    vectors[k * kTaskDimension + q] = sine * vp + cosine * vq;
                }
                matrix[p * kTaskDimension + p] = app - tangent * apq;
                matrix[q * kTaskDimension + q] = aqq + tangent * apq;
                matrix[p * kTaskDimension + q] = matrix[q * kTaskDimension + p] = 0.0f;
            }
        }
        if (!changed) break;
    }
    float largest = 0.0f;
    for (uint32_t i = 0u; i < n; ++i)
        largest = fmaxf(largest, matrix[i * kTaskDimension + i]);
    const float tolerance = largest * (8.0f * FLT_EPSILON);
    for (uint32_t r = 0u; r < n; ++r) {
        for (uint32_t c = 0u; c < n; ++c) {
            double value = 0.0;
            for (uint32_t k = 0u; k < n; ++k) {
                const float eigenvalue = matrix[k * kTaskDimension + k];
                if (eigenvalue > tolerance)
                    value += static_cast<double>(vectors[r * kTaskDimension + k]) *
                             vectors[c * kTaskDimension + k] / eigenvalue;
            }
            inverse[r * kTaskDimension + c] = static_cast<float>(value);
        }
    }
}

__device__ void StoreTaskColumn(float* jacobian, uint32_t stride, uint32_t dof,
                                 math::Vec3 linear, math::Vec3 angular) {
    jacobian[dof] = linear.x;
    jacobian[stride + dof] = linear.y;
    jacobian[2u * stride + dof] = linear.z;
    jacobian[3u * stride + dof] = angular.x;
    jacobian[4u * stride + dof] = angular.y;
    jacobian[5u * stride + dof] = angular.z;
}

__device__ math::Vec3 TaskOrientationError(math::Quat desired, math::Quat current) {
    current = QuatNormalize(current);
    desired = QuatNormalize(desired);
    math::Quat conjugate = current;
    conjugate.x = -conjugate.x;
    conjugate.y = -conjugate.y;
    conjugate.z = -conjugate.z;
    math::Quat error = QuatMul(desired, conjugate);
    const float sign = error.w < 0.0f ? -1.0f : 1.0f;
    const float length = sqrtf(error.x * error.x + error.y * error.y + error.z * error.z);
    const float scale = length > 1.0e-7f
        ? sign * 2.0f * atan2f(length, fabsf(error.w)) / length : sign * 2.0f;
    return {error.x * scale, error.y * scale, error.z * scale};
}

// S selects scalar actuators: H = (S M^-1 S^T)^-1 includes floating-base reaction.
// OSC uses B = J M^-1 S^T and projects posture forces through its dynamic nullspace.
__global__ void ApplyDynamicsDriveKernel(ArticulationDeviceState state,
                                          DriveControlView drive,
                                          ApplyDynamicsDrivesParams params) {
    const uint32_t articulation = blockIdx.x;
    if (articulation >= state.articulation_count || threadIdx.x != 0u) return;
    const uint32_t offset = state.articulation_link_offset[articulation];
    const uint32_t count = state.articulation_link_count[articulation];
    const uint32_t stride = params.max_dof;
    uint64_t actual_dof = 0u;
    for (uint32_t local = 0u; local < count; ++local)
        actual_dof += JointDofCountDevice(state.joint_type[offset + local]);
    if (actual_dof > stride) {
        atomicOr(drive.status + offset / params.links_per_env, kEnvStatusDofOverflow);
        return;
    }
    if (params.mode == static_cast<uint32_t>(ArticulationControlMode::Osc) &&
        params.task_link >= count) {
        atomicOr(drive.status + offset / params.links_per_env, kEnvStatusControlFailure);
        return;
    }
    for (uint32_t local = 0u; local < count; ++local) {
        const uint32_t link = offset + local;
        if (JointDofCountDevice(state.joint_type[link]) == 1u &&
            drive.lower[link] == 0.0f && drive.upper[link] == 0.0f)
            return;
    }
    if (params.mode == static_cast<uint32_t>(ArticulationControlMode::Osc)) {
        const auto target = drive.task_target[articulation];
        const auto rotation = drive.task_rotation[articulation];
        const auto frame = drive.task_frame[articulation];
        const uint32_t link = offset + params.task_link;
        if (!isfinite(target.x) || !isfinite(target.y) || !isfinite(target.z) ||
            !isfinite(rotation.w) || !isfinite(rotation.x) || !isfinite(rotation.y) || !isfinite(rotation.z) ||
            !isfinite(frame.position.x) || !isfinite(frame.position.y) || !isfinite(frame.position.z) ||
            !isfinite(frame.rotation.w) || !isfinite(frame.rotation.x) ||
            !isfinite(frame.rotation.y) || !isfinite(frame.rotation.z) ||
            !isfinite(drive.stiffness[link]) || drive.stiffness[link] < 0.0f ||
            !isfinite(drive.damping[link]) || drive.damping[link] < 0.0f ||
            !isfinite(drive.null_stiffness[articulation]) || drive.null_stiffness[articulation] < 0.0f ||
            !isfinite(drive.null_damping[articulation]) || drive.null_damping[articulation] < 0.0f) {
            atomicOr(drive.status + offset / params.links_per_env, kEnvStatusControlFailure);
            return;
        }
    }
    const auto scratch = BindControlScratch(drive.scratch, articulation, stride);
    uint32_t* const links = scratch.Indices(ControlVector::Links);
    uint32_t* const dofs = scratch.Indices(ControlVector::Dofs);
    uint32_t active = 0u;
    for (uint32_t local = 0u; local < count; ++local) {
        const uint32_t link = offset + local;
        if (JointDofCountDevice(state.joint_type[link]) == 1u) {
            links[active] = link;
            dofs[active] = LocalDofIndexDevice(state, offset, link);
            state.tau[link] = drive.feedforward[link];
            ++active;
        }
    }
    if (active == 0u) return;
    const size_t matrix_offset = static_cast<size_t>(articulation) * stride * stride;
    const float* mass_factor = drive.mass_factor + matrix_offset;
    float* factor = drive.factor + matrix_offset;
    float* mass = drive.mass + matrix_offset;
    float* const diagonal = scratch.Values(ControlVector::Diagonal);
    float* const rhs = scratch.Values(ControlVector::Rhs);
    float* const solution = scratch.Values(ControlVector::Solution);
    for (uint32_t c = 0u; c < active; ++c) {
        for (uint32_t d = 0u; d < actual_dof; ++d) solution[d] = d == dofs[c] ? 1.0f : 0.0f;
        SolveMass(mass_factor, solution, static_cast<uint32_t>(actual_dof), stride);
        for (uint32_t r = 0u; r < active; ++r) factor[r * stride + c] = solution[dofs[r]];
    }
    for (uint32_t r = 0u; r < active; ++r)
        for (uint32_t c = 0u; c < r; ++c) {
            const float value = 0.5f * (factor[r * stride + c] + factor[c * stride + r]);
            factor[r * stride + c] = factor[c * stride + r] = value;
        }
    if (!FactorControlMass(factor, active, stride, diagonal)) {
        atomicOr(drive.status + offset / params.links_per_env, kEnvStatusControlFailure);
        return;
    }
    for (uint32_t c = 0u; c < active; ++c) {
        for (uint32_t r = 0u; r < active; ++r) rhs[r] = r == c ? 1.0f : 0.0f;
        SolveControlMass(factor, diagonal, active, stride, rhs, solution);
        for (uint32_t r = 0u; r < active; ++r) mass[r * stride + c] = solution[r];
    }
    float* const bias = scratch.Values(ControlVector::Bias);
    for (uint32_t r = 0u; r < active; ++r) {
        double value = -state.joint_damping[links[r]] * state.qdot[links[r]];
        for (uint32_t c = 0u; c < active; ++c)
            value -= static_cast<double>(mass[r * stride + c]) * state.qddot[links[c]];
        bias[r] = static_cast<float>(value);
    }
    if (params.mode == static_cast<uint32_t>(ArticulationControlMode::ComputedTorque)) {
        for (uint32_t c = 0u; c < active; ++c) {
            const uint32_t link = links[c];
            rhs[c] = drive.acceleration_target[link] +
                drive.stiffness[link] * (drive.target[link] - state.q[link]) +
                drive.damping[link] * (drive.velocity_target[link] - state.qdot[link]);
        }
        for (uint32_t r = 0u; r < active; ++r) {
            double value = bias[r];
            for (uint32_t c = 0u; c < active; ++c)
                value += static_cast<double>(mass[r * stride + c]) * rhs[c];
            drive.command[links[r]] = static_cast<float>(value);
        }
    } else {
        const uint32_t task_link = offset + params.task_link;
        math::Transform local_task = drive.task_frame[articulation];
        local_task.rotation = QuatNormalize(local_task.rotation);
        const math::Transform task_pose = ComposeTransform(state.link_pose[task_link], local_task);
        const size_t task_offset = static_cast<size_t>(articulation) * stride * kTaskDimension;
        float* jacobian = drive.jacobian + task_offset;
        float* response = drive.response + task_offset;
        float* task_map = drive.task_map + task_offset;
        for (uint32_t i = 0u; i < stride * kTaskDimension; ++i) jacobian[i] = 0.0f;
        uint32_t* const chain = scratch.Indices(ControlVector::Chain);
        for (uint32_t i = 0u; i < stride; ++i) chain[i] = 0u;
        uint32_t walk = task_link;
        while (walk != kInvalidLink) {
            const auto type = state.joint_type[walk];
            const uint32_t dof = LocalDofIndexDevice(state, offset, walk);
            const math::Vec3 lever = mg::Sub(task_pose.position, state.link_pose[walk].position);
            if (type == ArticulationJointType::FloatingBase) {
                const math::Vec3 basis[3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
                for (uint32_t c = 0u; c < 3u; ++c) {
                    const auto axis = RotateByQuat(state.base_pose[articulation].rotation, basis[c]);
                    StoreTaskColumn(jacobian, stride, dof + c, Cross3(axis, lever), axis);
                    StoreTaskColumn(jacobian, stride, dof + 3u + c, axis, {});
                }
            } else if (type == ArticulationJointType::Spherical) {
                const math::Vec3 basis[3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
                for (uint32_t c = 0u; c < 3u; ++c) {
                    const auto axis = RotateByQuat(state.link_pose[walk].rotation, basis[c]);
                    StoreTaskColumn(jacobian, stride, dof + c, Cross3(axis, lever), axis);
                    chain[dof + c] = 1u;
                }
            } else if (JointDofCountDevice(type) == 1u) {
                const auto axis = RotateByQuat(state.link_pose[walk].rotation, state.joint_axis[walk]);
                const bool revolute = type == ArticulationJointType::Revolute;
                StoreTaskColumn(jacobian, stride, dof, revolute ? Cross3(axis, lever) : axis,
                                revolute ? axis : math::Vec3{});
                chain[dof] = 1u;
            }
            const uint32_t parent = state.parent_link[walk];
            walk = parent == kInvalidLink ? kInvalidLink : offset + parent;
        }
        const auto desired_rotation = drive.task_rotation[articulation];
        const float rotation_norm = desired_rotation.w * desired_rotation.w +
            desired_rotation.x * desired_rotation.x + desired_rotation.y * desired_rotation.y +
            desired_rotation.z * desired_rotation.z;
        const uint32_t task_rows = rotation_norm > 1.0e-12f ? 6u : 3u;
        for (uint32_t r = 0u; r < task_rows; ++r) {
            for (uint32_t d = 0u; d < actual_dof; ++d) solution[d] = jacobian[r * stride + d];
            SolveMass(mass_factor, solution, static_cast<uint32_t>(actual_dof), stride);
            for (uint32_t c = 0u; c < active; ++c) response[r * stride + c] = solution[dofs[c]];
        }
        for (uint32_t r = 0u; r < task_rows; ++r) {
            for (uint32_t c = 0u; c < active; ++c) {
                double value = 0.0;
                for (uint32_t a = 0u; a < active; ++a)
                    value += static_cast<double>(mass[c * stride + a]) * response[r * stride + a];
                task_map[r * stride + c] = static_cast<float>(value);
            }
        }
        float metric[kTaskDimension * kTaskDimension] = {};
        float inverse_metric[kTaskDimension * kTaskDimension] = {};
        for (uint32_t r = 0u; r < task_rows; ++r) {
            for (uint32_t c = 0u; c < task_rows; ++c) {
                double value = 0.0;
                for (uint32_t a = 0u; a < active; ++a)
                    value += static_cast<double>(response[r * stride + a]) * task_map[c * stride + a];
                metric[r * kTaskDimension + c] = static_cast<float>(value);
            }
        }
        InvertTaskResponse(metric, task_rows, inverse_metric);

        const float* velocity = state.link_velocity[task_link].v;
        const float* acceleration = state.link_acceleration[task_link].a;
        const math::Vec3 omega{velocity[0], velocity[1], velocity[2]};
        const math::Vec3 linear{velocity[3], velocity[4], velocity[5]};
        const math::Vec3 alpha{acceleration[0], acceleration[1], acceleration[2]};
        const math::Vec3 linear_accel{acceleration[3], acceleration[4], acceleration[5]};
        const auto rotation = state.link_pose[task_link].rotation;
        const auto task_velocity = RotateByQuat(rotation, AddVec(linear, Cross3(omega, local_task.position)));
        const auto task_angular = RotateByQuat(rotation, omega);
        const auto task_accel = AddVec(RotateByQuat(rotation,
            AddVec(AddVec(linear_accel, Cross3(omega, linear)),
                   AddVec(Cross3(alpha, local_task.position), Cross3(omega, Cross3(omega, local_task.position))))),
            {params.gravity[0], params.gravity[1], params.gravity[2]});
        const auto task_angular_accel = RotateByQuat(rotation, alpha);
        const auto position_error = mg::Sub(drive.task_target[articulation], task_pose.position);
        const auto orientation_error = task_rows == 6u ? TaskOrientationError(desired_rotation, task_pose.rotation) : math::Vec3{};
        const float kp = drive.stiffness[task_link], kd = drive.damping[task_link];
        float task_rhs[kTaskDimension] = {
            kp * position_error.x - kd * task_velocity.x - task_accel.x,
            kp * position_error.y - kd * task_velocity.y - task_accel.y,
            kp * position_error.z - kd * task_velocity.z - task_accel.z,
            kp * orientation_error.x - kd * task_angular.x - task_angular_accel.x,
            kp * orientation_error.y - kd * task_angular.y - task_angular_accel.y,
            kp * orientation_error.z - kd * task_angular.z - task_angular_accel.z};

        const float null_kp = drive.null_stiffness[articulation];
        const float null_kd = drive.null_damping[articulation];
        for (uint32_t c = 0u; c < active; ++c) {
            const uint32_t link = links[c];
            rhs[c] = chain[dofs[c]] ?
                null_kp * (drive.target[link] - state.q[link]) +
                null_kd * (drive.velocity_target[link] - state.qdot[link]) : 0.0f;
        }
        float* const posture = scratch.Values(ControlVector::Posture);
        for (uint32_t r = 0u; r < active; ++r) {
            double value = 0.0;
            for (uint32_t c = 0u; c < active; ++c)
                value += static_cast<double>(mass[r * stride + c]) * rhs[c];
            const uint32_t link = links[r];
            if (!chain[dofs[r]])
                value += drive.stiffness[link] * (drive.target[link] - state.q[link]) +
                         drive.damping[link] * (drive.velocity_target[link] - state.qdot[link]);
            posture[r] = static_cast<float>(value);
        }
        for (uint32_t r = 0u; r < task_rows; ++r) {
            for (uint32_t a = 0u; a < active; ++a) {
                const uint32_t link = links[a];
                task_rhs[r] -= response[r * stride + a] *
                    (bias[a] + state.joint_damping[link] * state.qdot[link] + posture[a]);
            }
        }
        float task_force[kTaskDimension] = {};
        for (uint32_t r = 0u; r < task_rows; ++r)
            for (uint32_t c = 0u; c < task_rows; ++c)
                task_force[r] += inverse_metric[r * kTaskDimension + c] * task_rhs[c];
        for (uint32_t a = 0u; a < active; ++a) {
            double value = bias[a] + posture[a];
            for (uint32_t r = 0u; r < task_rows; ++r)
                value += static_cast<double>(task_map[r * stride + a]) * task_force[r];
            drive.command[links[a]] = static_cast<float>(value);
        }
    }
    for (uint32_t a = 0u; a < active; ++a) {
        if (!isfinite(drive.command[links[a]])) {
            for (uint32_t c = 0u; c < active; ++c) drive.command[links[c]] = 0.0f;
            atomicOr(drive.status + offset / params.links_per_env, kEnvStatusControlFailure);
            return;
        }
    }
}

__global__ void UpdateWorldLinkPosesKernel(ArticulationDeviceState state,
                                           math::Transform* out_world_pose,
                                           const uint32_t* env_ids,
                                           uint32_t articulations_per_env, ArticulationTreeView tree,
                                           uint32_t work_count) {
    using Group = TreeGroup<true>;
    const uint32_t index = Group::Index();
    if (index >= work_count) return;
    const uint32_t articulation = env_ids
        ? env_ids[index / articulations_per_env] * articulations_per_env +
              index % articulations_per_env
        : index;
    if (articulation >= state.articulation_count) {
        return;
    }

    const uint32_t offset = state.articulation_link_offset[articulation];
    const uint32_t count = state.articulation_link_count[articulation];
    // A thread's first link keeps its joint frame through the sweep.
    const math::Transform own = Group::Lane() < count ? RelativeTransform(state, offset + Group::Lane()) : math::Transform{};
    for (uint32_t depth = 0u; depth <= tree.max_depth[articulation]; ++depth) {
        for (uint32_t local = Group::Lane(); local < count; local += Group::Width()) {
            const uint32_t link = offset + local;
            if (tree.depth[link] != depth) continue;
            const math::Transform relative = local == Group::Lane() ? own : RelativeTransform(state, link);
            const uint32_t parent_local = state.parent_link[link];
            if (parent_local == kInvalidLink) {
                if (state.joint_type[link] == ArticulationJointType::FloatingBase) {
                    out_world_pose[link] = state.base_pose[articulation];
                } else {
                    out_world_pose[link] = relative;
                }
            } else {
                out_world_pose[link] =
                    ComposeTransform(out_world_pose[offset + parent_local], relative);
            }
        }
        Group::Sync();
    }
}

// --- op entry points ---------------------------------------------------------

Status LaunchOk(cudaStream_t /*stream*/) {
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::Failed;
}

Status OpApplyDrives(const ModelView& model, const DataView& data,
                     const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const ApplyDrivesParams*>(params);
    if (!p || p->mode > static_cast<uint32_t>(ArticulationControlMode::Actuator))
        return Status::InvalidArgument;
    if (p->total_link_count == 0u) return Status::Ok;
    if (p->links_per_env == 0u) return Status::InvalidArgument;
    const auto state = MakeArticulationDeviceState(model, data, p->total_link_count, p->articulation_count);
    if (p->articulation_count != 0u)
        LaunchCuda(ProjectGravityCompensationKernel, TreeBlocks(p->articulation_count), dim3(kAbaBlockSize),
            0u, stream, state, model, data, MakeArticulationTreeView(model), *p);
    const uint32_t blocks = (p->total_link_count + kAbaBlockSize - 1u) / kAbaBlockSize;
    LaunchCuda(ApplyAffineDriveKernel, dim3(blocks), dim3(kAbaBlockSize), 0u, stream,
               state, MakeDriveControlView(data), p->mode, p->links_per_env,
               p->defer_velocity_damping != 0u, p->dt, data.joint_gravity_force);
    return LaunchOk(stream);
}

Status OpApplyDynamicsDrives(const ModelView& model, const DataView& data,
                             const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const ApplyDynamicsDrivesParams*>(params);
    if (!p ||
        (p->mode != static_cast<uint32_t>(ArticulationControlMode::ComputedTorque) &&
         p->mode != static_cast<uint32_t>(ArticulationControlMode::Osc)))
        return Status::InvalidArgument;
    if (p->articulation_count == 0u || p->total_link_count == 0u || p->max_dof == 0u)
        return Status::Ok;
    if (!data.m_factor || !data.control_mass || !data.control_factor || !data.control_jacobian ||
        !data.control_response || !data.control_task_map || !data.control_scratch || !data.env_status ||
        !model.joint_type || !model.articulation_link_offset || !model.articulation_link_count ||
        p->links_per_env == 0u || p->total_link_count % p->links_per_env != 0u)
        return Status::InvalidArgument;
    try {
        const uint64_t words = CheckedProduct({p->articulation_count, p->max_dof, kControlVectorCount});
        const uint64_t matrix_words = CheckedProduct({p->max_dof, p->max_dof});
        if (words > std::numeric_limits<size_t>::max() / sizeof(uint32_t) ||
            matrix_words > std::numeric_limits<uint32_t>::max() ||
            CheckedProduct({p->max_dof, kTaskDimension}) > std::numeric_limits<uint32_t>::max() ||
            CheckedProduct({p->articulation_count, matrix_words, sizeof(float)}) >
                std::numeric_limits<size_t>::max())
            return Status::InvalidArgument;
    } catch (const std::overflow_error&) {
        return Status::InvalidArgument;
    }
    const auto state = MakeArticulationDeviceState(model, data, p->total_link_count, p->articulation_count);
    LaunchCuda(ApplyDynamicsDriveKernel, dim3(p->articulation_count), dim3(32u), 0u,
               stream, state, MakeDriveControlView(data), *p);
    return LaunchOk(stream);
}

Status OpReadoutDrives(const ModelView& model, const DataView& data,
                       const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const ReadoutDrivesParams*>(params);
    if (!p || p->dt <= 0.0f) return Status::InvalidArgument;
    if (p->total_link_count == 0u) return Status::Ok;
    if (p->links_per_env == 0u || p->first_drive_row + p->links_per_env > p->rows_per_env)
        return Status::InvalidArgument;
    const auto state = MakeArticulationDeviceState(model, data, p->total_link_count, 0u);
    const uint32_t blocks = (p->total_link_count + kAbaBlockSize - 1u) / kAbaBlockSize;
    LaunchCuda(ReadoutDrivesKernel, dim3(blocks), dim3(kAbaBlockSize), 0u, stream,
               state, MakeDriveControlView(data), data.lambda, *p,
               data.actuator_effort_requested, data.actuator_effort, data.actuator_saturated);
    return LaunchOk(stream);
}

Status OpArticulationDynamics(const ModelView& model, const DataView& data,
    const void* params, cudaStream_t stream) {
    if (!params) return Status::Failed;
    auto p = *static_cast<const ArticulationDynamicsParams*>(params);
    // Direct dispatch may omit the largest-tree bound supplied by a planned world.
    if (p.max_links == 0u) p.max_links = p.links_per_env ? p.links_per_env : p.total_link_count;
    if (p.articulation_count == 0u || p.total_link_count == 0u) return Status::Ok;
    const auto state = MakeArticulationDeviceState(model, data, p.total_link_count, p.articulation_count);
    const size_t work_bytes = size_t{p.max_dof} * MassWorkStride(p.max_dof) * sizeof(float);
    const size_t base_bytes = (4u * size_t{p.max_dof} + p.max_links) * sizeof(float);
    const size_t bytes = work_bytes + base_bytes;
    constexpr size_t group_budget = 48u * 1024u / kTreesPerBlock;
    const size_t staged = std::max(work_bytes, size_t{p.max_links} * sizeof(LinkSpatialInertia)) +
        base_bytes + size_t{p.max_links} * sizeof(LinkSpatialTransform);
    const bool packed = p.max_dof <= 32u && bytes <= group_budget;
    const bool stage_links = packed && staged <= group_budget;
    auto kernel = ArticulationDynamicsKernel<64u>;
    if (packed && p.max_dof <= 16u)
        kernel = stage_links ? ArticulationDynamicsKernel<16u, true> : ArticulationDynamicsKernel<16u>;
    else if (packed)
        kernel = stage_links ? ArticulationDynamicsKernel<32u, true> : ArticulationDynamicsKernel<32u>;
    LaunchCuda(kernel, packed ? TreeBlocks(p.articulation_count) : dim3(p.articulation_count),
        dim3(kMassThreads), packed ? (stage_links ? staged : bytes) * kTreesPerBlock : bytes, stream, state, data,
        MakeArticulationTreeView(model), p);
    return LaunchOk(stream);
}

Status OpReferenceWeights(const ModelView& model, const DataView& data,
    const void* params, cudaStream_t stream) {
    const auto& p = *static_cast<const ReferenceWeightsParams*>(params);
    if (p.total_body_count > 0u)
        LaunchCuda(BodyReferenceWeightsKernel, dim3((p.total_body_count + 127u) / 128u), dim3(128u),
            0u, stream, model, data, p.total_body_count);
    if (p.total_link_count > 0u) {
        const auto state = MakeArticulationDeviceState(model, data, p.total_link_count, p.articulation_count);
        const uint32_t links = p.total_link_count * p.articulations_per_env / p.articulation_count;
        LaunchCuda(ArticulationReferenceWeightsKernel, dim3(p.articulation_count), dim3(kMassThreads),
            MassWorkBytes(p.max_dof, 0u, 2u * p.max_dof + links), stream, state, model, data,
            MakeArticulationTreeView(model), p);
    }
    return LaunchOk(stream);
}

Status OpArticulationDamping(const ModelView& model, const DataView& data,
    const void* params, cudaStream_t stream) {
    const auto& p = *static_cast<const ArticulationDampingParams*>(params);
    if (p.articulation_count == 0u || p.total_link_count == 0u) return Status::Ok;
    const auto state = MakeArticulationDeviceState(model, data, p.total_link_count, p.articulation_count);
    LaunchCuda(ArticulationDampingKernel, dim3(p.articulation_count), dim3(kMassThreads),
        MassWorkBytes(p.max_dof, 2u, 2u * p.max_dof), stream, state, data, MakeDriveControlView(data), p);
    return LaunchOk(stream);
}

Status OpIntegrateVelocity(const ModelView& model, const DataView& data,
                           const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const IntegrateVelocityParams*>(params);
    if (p == nullptr) {
        return Status::Failed;
    }
    if (p->dt <= 0.0f) {
        return Status::Ok;
    }
    const math::Vec3 gravity{p->gravity[0], p->gravity[1], p->gravity[2]};
    // Free-body inertia and velocity are updated before the shared contact solve.
    if (p->total_body_count > 0u) {
        const uint32_t blocks =
            (p->total_body_count + kAbaBlockSize - 1u) / kAbaBlockSize;
        LaunchCuda(BodyIntegrateVelocityKernel, dim3(blocks), dim3(kAbaBlockSize), 0u,
                   stream, data.body_linear_velocity, data.body_angular_velocity,
                   data.body_force, data.body_torque,
                   static_cast<const float*>(data.body_inv_mass),
                   static_cast<const float*>(data.body_gravity_compensation),
                   data.body_pose, data.body_inertial_frame, data.body_inv_inertia,
                   data.body_world_inv_inertia,
                   p->total_body_count, gravity, p->dt, p->clear_body_forces);
    }
    return LaunchOk(stream);
}

Status OpFkWorldPoses(const ModelView& model, const DataView& data,
                      const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const FkWorldPosesParams*>(params);
    if (p == nullptr) {
        return Status::Failed;
    }
    if (p->articulation_count == 0u || p->total_link_count == 0u) {
        return Status::Ok;
    }
    if (p->selected_env_count > 0u &&
        (p->articulations_per_env == 0u || data.reset_env_ids == nullptr ||
         p->articulation_count % p->articulations_per_env != 0u ||
         p->selected_env_count > p->articulation_count / p->articulations_per_env))
        return Status::Failed;
    const ArticulationDeviceState state = MakeArticulationDeviceState(
        model, data, p->total_link_count, p->articulation_count);
    const uint32_t count = p->selected_env_count > 0u
        ? p->selected_env_count * p->articulations_per_env : p->articulation_count;
    const uint32_t* env_ids = p->selected_env_count > 0u ? data.reset_env_ids : nullptr;
    LaunchCuda(UpdateWorldLinkPosesKernel, TreeBlocks(count), dim3(kMassThreads),
               0u, stream, state, data.link_pose, env_ids, p->articulations_per_env, MakeArticulationTreeView(model), count);
    return LaunchOk(stream);
}

Status OpFkLinkVelocities(const ModelView& model, const DataView& data,
                           const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const FkLinkVelocitiesParams*>(params);
    if (p == nullptr) return Status::InvalidArgument;
    if (p->articulation_count == 0u || p->total_link_count == 0u) return Status::Ok;
    if (!model.articulation_link_offset || !model.articulation_link_count ||
        !model.parent_link || !model.joint_type || !data.link_velocity || !data.qdot ||
        !data.q || !model.joint_axis || !model.link_local_pose || !model.parent_offset)
        return Status::InvalidArgument;
    const auto state = MakeArticulationDeviceState(model, data, p->total_link_count, p->articulation_count);
    LaunchCuda(FkLinkVelocitiesKernel, TreeBlocks(p->articulation_count), dim3(kMassThreads),
               0u, stream, state, MakeArticulationTreeView(model));
    return LaunchOk(stream);
}

Status OpIntegratePosition(const ModelView& model, const DataView& data,
                           const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const IntegratePositionParams*>(params);
    if (p == nullptr) {
        return Status::Failed;
    }
    if (p->dt <= 0.0f) {
        return Status::Ok;
    }
    // Split-impulse: read the pseudo velocity additively when the position pass is
    // active. A null pseudo pointer makes every integrate kernel byte-identical.
    const bool pos_pass = p->pos_pass != 0u;
    if (p->total_link_count > 0u) {
        const ArticulationDeviceState state = MakeArticulationDeviceState(
            model, data, p->total_link_count, p->articulation_count);
        const uint32_t blocks =
            (p->total_link_count + kAbaBlockSize - 1u) / kAbaBlockSize;
        const float* qdot_pseudo =
            pos_pass ? static_cast<const float*>(data.qdot_pseudo) : nullptr;
        const LinkSpatialVel* link_vel_pseudo =
            pos_pass ? reinterpret_cast<const LinkSpatialVel*>(data.link_velocity_pseudo)
                     : nullptr;
        LaunchCuda(IntegratePositionArticulationKernel, dim3(blocks),
                   dim3(kAbaBlockSize), 0u, stream, state, qdot_pseudo, link_vel_pseudo, p->dt);
        if (p->mimic_couplings != 0u) {
            if (model.mimic_source_link == nullptr || model.mimic_multiplier == nullptr ||
                model.mimic_offset == nullptr)
                return Status::Failed;
            LaunchCuda(SnapMimicJointsKernel, dim3(blocks), dim3(kAbaBlockSize), 0u, stream,
                       state, static_cast<const uint32_t*>(model.mimic_source_link),
                       static_cast<const float*>(model.mimic_multiplier),
                       static_cast<const float*>(model.mimic_offset));
        }
    }
    // Advance free bodies using the velocities from the shared contact solve.
    if (p->total_body_count > 0u) {
        if (p->env_count == 0u || p->total_body_count % p->env_count != 0u)
            return Status::InvalidArgument;
        LaunchCuda(ClearGyroStatusKernel,
                   dim3((p->env_count + kAbaBlockSize - 1u) / kAbaBlockSize),
                   dim3(kAbaBlockSize), 0u, stream, data.env_status, p->env_count);
        const uint32_t blocks =
            (p->total_body_count + kAbaBlockSize - 1u) / kAbaBlockSize;
        const math::Vec3* body_pseudo_lin =
            pos_pass ? static_cast<const math::Vec3*>(data.body_pseudo_linear_velocity)
                     : nullptr;
        const math::Vec3* body_pseudo_ang =
            pos_pass ? static_cast<const math::Vec3*>(data.body_pseudo_angular_velocity)
                     : nullptr;
        LaunchCuda(BodyIntegratePositionKernel, dim3(blocks), dim3(kAbaBlockSize), 0u,
                   stream, data.body_pose, data.body_linear_velocity,
                   data.body_angular_velocity, body_pseudo_lin, body_pseudo_ang,
                   static_cast<const float*>(data.body_inv_mass),
                   data.body_inertial_frame, data.body_inv_inertia,
                   data.body_world_inv_inertia, data.body_gyro_residual,
                   data.body_gyro_iterations, data.body_gyro_status, data.env_status,
                   p->total_body_count / p->env_count,
                   p->total_body_count, p->dt);
    }
    return LaunchOk(stream);
}

} // namespace

void RegisterNkAbaOps() {
    SetCudaOp(NkOp::ApplyDrives, &OpApplyDrives);
    SetCudaOp(NkOp::ApplyDynamicsDrives, &OpApplyDynamicsDrives);
    SetCudaOp(NkOp::ReadoutDrives, &OpReadoutDrives);
    SetCudaOp(NkOp::ArticulationDynamics, &OpArticulationDynamics);
    SetCudaOp(NkOp::ReferenceWeights, &OpReferenceWeights);
    SetCudaOp(NkOp::ArticulationDamping, &OpArticulationDamping);
    SetCudaOp(NkOp::IntegrateVelocity, &OpIntegrateVelocity);
    SetCudaOp(NkOp::FkWorldPoses, &OpFkWorldPoses);
    SetCudaOp(NkOp::FkLinkVelocities, &OpFkLinkVelocities);
    SetCudaOp(NkOp::IntegratePosition, &OpIntegratePosition);
}

void RegisterNkArticulationPipelineOps() {
    RegisterNkAbaOps();
    RegisterNkCrbaOps();
    RegisterNkContactsFootOps();
    RegisterNkSyncBodyPoseOps();     // general contact B2: SyncLinkBodyPose
    RegisterNkNarrowphaseHeightfieldOps();  // general contact H3: heightfield midphase
    RegisterNkNarrowphaseBodyParticleOps(); // body/artic <-> particle narrowphase
    RegisterNkBroadphaseOps();
    RegisterNkNarrowphaseSdfOps();
    RegisterNkAssembleRowsOps();
    RegisterNkBlockDescentOps();
    RegisterNkParticleOps();
    RegisterNkVertexBlockOps();
    RegisterNkOgcDetectOps();
    RegisterNkMpmOps();              // MLS-MPM transfers (inert round-trip scaffold)
    RegisterNkReadoutOps();
    RegisterNkEnergyLedgerOps();
    RegisterNkSensorOps();
}

} // namespace nuka::phi
