// Articulation mass assembly, unconstrained dynamics, reference weights, and damping.

#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/dynamics/articulation_internal.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::dynamics_detail;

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
    PrepareArticulationKinematics(state, data.link_wrench, 0u, tree, state.link_xup + offset,
        state.link_velocity_bias + offset, state.link_bias_force + offset);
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
    static_assert(sizeof(LinkSpatialAccel) == 6u * sizeof(float) &&
                  sizeof(LinkSpatialVel) == 6u * sizeof(float) &&
                  sizeof(LinkBiasForce) == 6u * sizeof(float),
                  "spatial link scratch records must remain 6 floats");
    static_assert(sizeof(LinkSpatialAccel) + sizeof(LinkBiasForce) <= sizeof(LinkSpatialInertia),
                  "staged accel and bias force must fit inside the composite-inertia overlay");
    const uint32_t work_words = stride * MassWorkStride(stride);
    const uint32_t comp_words = StageLinks ? p.max_links * (sizeof(LinkSpatialInertia) / sizeof(float)) : 0u;
    const uint32_t xform_words = StageLinks ? p.max_links * (sizeof(LinkSpatialTransform) / sizeof(float)) : 0u;
    const uint32_t vel_bias_words = StageLinks ? p.max_links * (sizeof(LinkSpatialVel) / sizeof(float)) : 0u;
    const uint32_t overlay_words = StageLinks ? max(work_words, comp_words) : work_words;
    const uint32_t words = overlay_words + 4u * stride + p.max_links + xform_words + vel_bias_words;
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
    const uint32_t env = p.links_per_env > 0u ? offset / p.links_per_env : 0u;
    const math::Vec3 gravity = ResolveEnvGravity(data, env, p.gravity);
    // Transforms and velocity bias stay live; accel and bias force share SMEM with composite/mass factor.
    auto* transforms = StageLinks ? reinterpret_cast<LinkSpatialTransform*>(link_dof + p.max_links) :
                                  state.link_xup + offset;
    auto* vel_bias = StageLinks ? reinterpret_cast<LinkSpatialVel*>(transforms + p.max_links) :
                                state.link_velocity_bias + offset;
    auto* composite = StageLinks ? reinterpret_cast<LinkSpatialInertia*>(work) :
        reinterpret_cast<LinkSpatialInertia*>(data.link_composite_inertia) + offset;
    auto* link_accel = StageLinks ? reinterpret_cast<LinkSpatialAccel*>(work) :
                                  state.link_acceleration + offset;
    auto* link_bias = StageLinks ?
        reinterpret_cast<LinkBiasForce*>(work + size_t{p.max_links} * (sizeof(LinkSpatialAccel) / sizeof(float))) :
        state.link_bias_force + offset;
    PrepareArticulationKinematics<Packed>(state, data.link_wrench, p.apply_link_wrench, tree,
                                          transforms, vel_bias, link_bias);
    for (uint32_t depth = 0u; depth <= tree.max_depth[articulation]; ++depth) {
        for (uint32_t local = lane; local < count; local += Group::Width()) {
            const uint32_t link = offset + local;
            if (tree.depth[link] != depth) continue;
            float a[6];
            const uint32_t parent = state.parent_link[link];
            if (parent != kInvalidLink) {
                TransformMotion(transforms[local], link_accel[parent].a, a);
            } else if (state.joint_type[link] == ArticulationJointType::FloatingBase) {
                const auto g = RotateByQuatInverse(state.base_pose[articulation].rotation, gravity);
                Zero6(a);
                a[3] = -g.x; a[4] = -g.y; a[5] = -g.z;
            } else {
                float world[6];
                GravityAcceleration(gravity, world);
                TransformMotion(transforms[local], world, a);
            }
            Add6InPlace(a, vel_bias[local].v);
            ArrayToAccel(a, &link_accel[local]);
        }
        Group::Sync();
    }
    for (uint32_t local = lane; local < count; local += Group::Width()) {
        const uint32_t link = offset + local;
        float force[6];
        Mat66MulVec6(state.link_inertia[link].I, link_accel[local].a, force);
        Add6InPlace(link_bias[local].p, force);
        if (LinkGravityCompensation(state, data, link, p.links_per_env, p.bodies_per_env, gravity, force)) {
            for (uint32_t c = 0u; c < 6u; ++c) link_bias[local].p[c] -= force[c];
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
                TransformForceTranspose(transforms[child - offset], link_bias[child - offset].p, force);
                Add6InPlace(link_bias[local].p, force);
            }
        }
        Group::Sync();
    }
    for (uint32_t d = lane; d < stride; d += Group::Width()) {
        if (d >= dof) { bias[d] = 0.0f; continue; }
        const uint32_t link = dof_link[d], component = dof_component[d];
        const bool scalar = component == kInvalidLink;
        velocity[d] = DofVelocity(state, link, component);
        bias[d] = scalar ? Dot6(state.joint_motion_subspace[link].s, link_bias[link - offset].p)
                         : link_bias[link - offset].p[component];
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
                    TransformMotion(transforms[local], link_accel[parent].a, a);
                } else {
                    float world[6];
                    GravityAcceleration(gravity, world);
                    TransformMotion(transforms[local], world, a);
                }
                for (uint32_t c = 0u; c < 6u; ++c)
                    a[c] += vel_bias[local].v[c] +
                            state.joint_motion_subspace[link].s[c] * state.qddot[link];
                if (state.joint_type[link] == ArticulationJointType::Spherical)
                    for (uint32_t c = 0u; c < 3u; ++c) a[c] += acceleration[link_dof[local] + c];
            }
            ArrayToAccel(a, &link_accel[local]);
            if constexpr (StageLinks) ArrayToAccel(a, &state.link_acceleration[link]);
        }
        Group::Sync();
    }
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
        base_bytes + size_t{p.max_links} * (sizeof(LinkSpatialTransform) + sizeof(LinkSpatialVel));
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

}  // namespace

void RegisterNkArticulationDynamicsOps() {
    SetCudaOp(NkOp::ArticulationDynamics, &OpArticulationDynamics);
    SetCudaOp(NkOp::ReferenceWeights, &OpReferenceWeights);
    SetCudaOp(NkOp::ArticulationDamping, &OpArticulationDamping);
}

}  // namespace nuka::phi
