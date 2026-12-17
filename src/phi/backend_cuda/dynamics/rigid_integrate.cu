// Free rigid body velocity/position integration and combined position integration op.

#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/dynamics/articulation_internal.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::dynamics_detail;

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
                                      const uint32_t* step_control_block,
                                      const math::Vec3* env_gravity,
                                      uint32_t bodies_per_env,
                                      uint32_t total_body_count,
                                      math::Vec3 fallback_gravity,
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
    const uint32_t env = bodies_per_env > 0u ? body / bodies_per_env : 0u;
    const math::Vec3 gravity =
        ResolveEnvGravity(step_control_block, env_gravity, env, fallback_gravity);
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
                   data.body_world_inv_inertia, data.step_control_block, data.env_gravity,
                   p->bodies_per_env, p->total_body_count, gravity, p->dt, p->clear_body_forces);
    }
    return LaunchOk(stream);
}

Status OpIntegratePosition(const ModelView& model, const DataView& data,
                           const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const IntegratePositionParams*>(params);
    if (p == nullptr) return Status::Failed;
    if (p->dt <= 0.0f) return Status::Ok;
    if (p->total_link_count > 0u) {
        const Status artic = LaunchArticulationIntegratePosition(model, data, *p, stream);
        if (artic != Status::Ok) return artic;
    }
    const bool pos_pass = p->pos_pass != 0u;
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

}  // namespace

void RegisterNkRigidIntegrateOps() {
    SetCudaOp(NkOp::IntegrateVelocity, &OpIntegrateVelocity);
    SetCudaOp(NkOp::IntegratePosition, &OpIntegratePosition);
}

}  // namespace nuka::phi
