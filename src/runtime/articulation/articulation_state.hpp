#pragma once
// Host-cooked articulation state and view helpers.

#include "math/transform.hpp"
#include "math/vec3.hpp"
#include "nk/model/generated/views.hpp"
#include "phi/articulation_contract.hpp"
#include "scene/canonical_types.hpp"
#include "scene/cooked_blob.hpp"

#include <cstdint>
#include <vector>

namespace nuka::runtime::articulation {

using phi::ArticulationJointType;

struct LinkSpatialInertia {
    float I[36] = {};
};

struct LinkSpatialVel {
    float v[6] = {};
};

struct LinkSpatialAccel {
    float a[6] = {};
};

struct LinkSpatialTransform {
    float X[36] = {};
};

struct LinkBiasForce {
    float p[6] = {};
};

struct LinkMotionSubspace {
    float s[6] = {};
};

struct ArticulationDeviceState {
    LinkSpatialInertia* link_inertia = nullptr;
    LinkSpatialVel* link_velocity = nullptr;
    LinkSpatialAccel* link_acceleration = nullptr;
    LinkSpatialTransform* link_xup = nullptr;
    LinkSpatialVel* link_velocity_bias = nullptr;
    LinkBiasForce* link_bias_force = nullptr;
    LinkMotionSubspace* joint_motion_subspace = nullptr;
    math::Transform* link_pose = nullptr;
    math::Transform* link_local_pose = nullptr;
    math::Transform* link_inertial_frame = nullptr;
    // Live per-articulation root world pose for floating-base articulations.
    math::Transform* base_pose = nullptr;
    float* q = nullptr;
    float* qdot = nullptr;
    float* qddot = nullptr;
    float* tau = nullptr;
    float* joint_damping = nullptr;
    float* joint_armature = nullptr;
    math::Vec3* joint_axis = nullptr;
    math::Vec3* parent_offset = nullptr;
    ArticulationJointType* joint_type = nullptr;
    uint32_t* parent_link = nullptr;
    uint32_t* link_body = nullptr;
    uint32_t* link_to_articulation = nullptr;
    uint32_t* articulation_link_count = nullptr;
    uint32_t* articulation_link_offset = nullptr;
    uint32_t total_link_count = 0;
    uint32_t articulation_count = 0;
};

struct ArticulationCookedTopology {
    uint32_t root_body = scene::kInvalidBody;
    std::vector<scene::BodyId> link_bodies;
    std::vector<uint32_t> parent_links;
    std::vector<ArticulationJointType> joint_types;
    std::vector<math::Vec3> joint_axes;
    std::vector<math::Transform> parent_frames;
    std::vector<math::Transform> child_frames;
    std::vector<math::Transform> local_poses;
    std::vector<math::Transform> inertial_frames;
    std::vector<float> initial_positions;
    std::vector<float> joint_dampings;
    std::vector<float> joint_armatures;
    std::vector<float> joint_frictionlosses;
    std::vector<float> joint_stiffnesses;
    std::vector<float> joint_spring_references;
    std::vector<float> masses;
    std::vector<math::Vec3> inertias;
};

struct ArticulationHostState {
    std::vector<ArticulationCookedTopology> articulations;
    std::vector<LinkSpatialInertia> link_inertia;
    std::vector<LinkSpatialVel> link_velocity;
    std::vector<LinkSpatialAccel> link_acceleration;
    std::vector<LinkSpatialTransform> link_xup;
    std::vector<LinkSpatialVel> link_velocity_bias;
    std::vector<LinkBiasForce> link_bias_force;
    std::vector<LinkMotionSubspace> joint_motion_subspace;
    std::vector<math::Transform> link_pose;
    std::vector<math::Transform> link_local_pose;
    std::vector<math::Transform> link_inertial_frame;
    std::vector<math::Transform> base_pose;
    std::vector<float> q;
    std::vector<float> qdot;
    std::vector<float> qddot;
    std::vector<float> tau;
    std::vector<float> joint_damping;
    std::vector<float> joint_armature;
    std::vector<float> joint_frictionloss;
    std::vector<float> joint_stiffness;
    std::vector<float> joint_spring_reference;
    std::vector<math::Vec3> joint_axis;
    std::vector<math::Vec3> parent_offset;
    std::vector<ArticulationJointType> joint_type;
    std::vector<uint32_t> parent_link;
    std::vector<uint32_t> link_body;
    std::vector<uint32_t> link_to_articulation;
    std::vector<uint32_t> articulation_link_count;
    std::vector<uint32_t> articulation_link_offset;

    uint32_t TotalLinkCount() const {
        return static_cast<uint32_t>(link_body.size());
    }

    uint32_t ArticulationCount() const {
        return static_cast<uint32_t>(articulation_link_count.size());
    }
};

LinkSpatialInertia MakeDiagonalSpatialInertia(float mass, math::Vec3 diagonal_inertia);
LinkSpatialInertia MakeSpatialInertia(float mass,
                                      math::Vec3 diagonal_inertia,
                                      const math::Transform& inertial_frame);
ArticulationHostState BuildArticulationHostState(
    const std::vector<ArticulationCookedTopology>& topologies,
    const scene::CookedBodyTable& bodies);
ArticulationDeviceState MakeArticulationDeviceStateFromViews(
    const phi::ModelView& model_view, const phi::DataView& data_view,
    uint32_t total_link_count, uint32_t articulation_count);

} // namespace nuka::runtime::articulation
