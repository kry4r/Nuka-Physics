// Articulation forward kinematics, mimic snapping, and joint position integration.

#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/dynamics/articulation_internal.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::dynamics_detail;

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

__global__ void UpdateWorldLinkPosesKernel(ArticulationDeviceState state,
                                           math::Transform* out_world_pose,
                                           const uint32_t* env_ids,
                                           const uint8_t* env_mask,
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
    if (env_mask != nullptr && env_mask[articulation / articulations_per_env] == 0u) {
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
    if (p->use_env_mask != 0u &&
        (p->articulations_per_env == 0u || data.reset_env_mask == nullptr ||
         p->articulation_count % p->articulations_per_env != 0u))
        return Status::Failed;
    const ArticulationDeviceState state = MakeArticulationDeviceState(
        model, data, p->total_link_count, p->articulation_count);
    const uint32_t count = p->selected_env_count > 0u
        ? p->selected_env_count * p->articulations_per_env : p->articulation_count;
    const uint32_t* env_ids = p->selected_env_count > 0u ? data.reset_env_ids : nullptr;
    const uint8_t* env_mask = p->use_env_mask != 0u ? data.reset_env_mask : nullptr;
    LaunchCuda(UpdateWorldLinkPosesKernel, TreeBlocks(count), dim3(kMassThreads),
               0u, stream, state, data.link_pose, env_ids, env_mask, p->articulations_per_env,
               MakeArticulationTreeView(model), count);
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

}  // namespace

namespace dynamics_detail {

Status LaunchArticulationIntegratePosition(const ModelView& model, const DataView& data,
                                           const IntegratePositionParams& p, cudaStream_t stream) {
    if (p.total_link_count == 0u) return Status::Ok;
    const bool pos_pass = p.pos_pass != 0u;
    const ArticulationDeviceState state = MakeArticulationDeviceState(
        model, data, p.total_link_count, p.articulation_count);
    const uint32_t blocks = (p.total_link_count + kAbaBlockSize - 1u) / kAbaBlockSize;
    const float* qdot_pseudo =
        pos_pass ? static_cast<const float*>(data.qdot_pseudo) : nullptr;
    const LinkSpatialVel* link_vel_pseudo =
        pos_pass ? reinterpret_cast<const LinkSpatialVel*>(data.link_velocity_pseudo)
                 : nullptr;
    LaunchCuda(IntegratePositionArticulationKernel, dim3(blocks),
               dim3(kAbaBlockSize), 0u, stream, state, qdot_pseudo, link_vel_pseudo, p.dt);
    if (p.mimic_couplings != 0u) {
        if (model.mimic_source_link == nullptr || model.mimic_multiplier == nullptr ||
            model.mimic_offset == nullptr)
            return Status::Failed;
        LaunchCuda(SnapMimicJointsKernel, dim3(blocks), dim3(kAbaBlockSize), 0u, stream,
                   state, static_cast<const uint32_t*>(model.mimic_source_link),
                   static_cast<const float*>(model.mimic_multiplier),
                   static_cast<const float*>(model.mimic_offset));
    }
    return LaunchOk(stream);
}

}  // namespace dynamics_detail

void RegisterNkArticulationKinematicsOps() {
    SetCudaOp(NkOp::FkWorldPoses, &OpFkWorldPoses);
    SetCudaOp(NkOp::FkLinkVelocities, &OpFkLinkVelocities);
}

}  // namespace nuka::phi
