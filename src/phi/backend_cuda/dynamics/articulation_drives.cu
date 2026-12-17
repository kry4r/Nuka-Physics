// Articulation affine drives, gravity compensation, CTC/OSC control, and drive readout.

#include "core/checked_size.hpp"
#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/dynamics/articulation_internal.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::dynamics_detail;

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
    const uint32_t env = p.links_per_env > 0u ? offset / p.links_per_env : 0u;
    const math::Vec3 gravity = ResolveEnvGravity(data, env, p.gravity);
    for (uint32_t local = Group::Lane(); local < count; local += Group::Width()) {
        const uint32_t link = offset + local;
        state.link_xup[link] = JointTransform(state, link);
        MotionSubspaceForJoint(state.joint_type[link], state.joint_axis[link],
                               state.joint_motion_subspace[link].s);
        if (!LinkGravityCompensation(state, data, link, p.links_per_env, p.bodies_per_env,
            gravity, state.link_bias_force[link].p))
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
                                          const uint32_t* step_control_block,
                                          const math::Vec3* env_gravity,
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
        const uint32_t env = params.links_per_env > 0u ? offset / params.links_per_env : 0u;
        const math::Vec3 gravity = ResolveEnvGravity(
            step_control_block, env_gravity, env,
            math::Vec3{params.gravity[0], params.gravity[1], params.gravity[2]});
        const auto task_accel = AddVec(RotateByQuat(rotation,
            AddVec(AddVec(linear_accel, Cross3(omega, linear)),
                   AddVec(Cross3(alpha, local_task.position), Cross3(omega, Cross3(omega, local_task.position))))),
            gravity);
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
               stream, state, MakeDriveControlView(data),
               data.step_control_block, data.env_gravity, *p);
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

}  // namespace

void RegisterNkArticulationDrivesOps() {
    SetCudaOp(NkOp::ApplyDrives, &OpApplyDrives);
    SetCudaOp(NkOp::ApplyDynamicsDrives, &OpApplyDynamicsDrives);
    SetCudaOp(NkOp::ReadoutDrives, &OpReadoutDrives);
}

}  // namespace nuka::phi
