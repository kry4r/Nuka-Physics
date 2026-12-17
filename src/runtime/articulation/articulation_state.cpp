// Host-cooked articulation state and view helpers.

#include "runtime/articulation/articulation_state.hpp"

#include <cmath>
#include <stdexcept>

namespace nuka::runtime::articulation {

namespace {

float MassForBody(const scene::CookedBodyTable& bodies,
                  const ArticulationCookedTopology& topology,
                  uint32_t local_link) {
    if (local_link < topology.masses.size() && topology.masses[local_link] > 0.0f) {
        return topology.masses[local_link];
    }
    if (local_link < topology.link_bodies.size()) {
        const scene::BodyId body = topology.link_bodies[local_link];
        if (body < bodies.masses.size()) {
            return bodies.masses[body];
        }
        if (body < bodies.inv_masses.size() && bodies.inv_masses[body] > 0.0f) {
            return 1.0f / bodies.inv_masses[body];
        }
    }
    return 0.0f;
}

math::Vec3 InertiaForBody(const scene::CookedBodyTable& bodies,
                          const ArticulationCookedTopology& topology,
                          uint32_t local_link) {
    if (local_link < topology.inertias.size()) {
        return topology.inertias[local_link];
    }
    if (local_link < topology.link_bodies.size()) {
        const scene::BodyId body = topology.link_bodies[local_link];
        if (body < bodies.inertias.size()) {
            return bodies.inertias[body];
        }
        if (body < bodies.inv_inertias.size()) {
            const math::Vec3 inv = bodies.inv_inertias[body];
            return {
                inv.x > 0.0f ? 1.0f / inv.x : 0.0f,
                inv.y > 0.0f ? 1.0f / inv.y : 0.0f,
                inv.z > 0.0f ? 1.0f / inv.z : 0.0f
            };
        }
    }
    return math::Vec3::Zero();
}

math::Transform PoseForBody(const scene::CookedBodyTable& bodies, scene::BodyId body) {
    if (body < bodies.poses.size()) {
        return bodies.poses[body];
    }
    return math::Transform::Identity();
}

math::Transform LocalPoseForBody(const scene::CookedBodyTable& bodies, scene::BodyId body) {
    if (body < bodies.local_poses.size()) {
        return bodies.local_poses[body];
    }
    return math::Transform::Identity();
}

math::Transform InertialFrameForBody(const scene::CookedBodyTable& bodies,
                                     const ArticulationCookedTopology& topology,
                                     uint32_t local_link) {
    if (local_link < topology.inertial_frames.size()) {
        return topology.inertial_frames[local_link];
    }
    if (local_link < topology.link_bodies.size()) {
        const scene::BodyId body = topology.link_bodies[local_link];
        if (body < bodies.inertial_frames.size()) {
            return bodies.inertial_frames[body];
        }
    }
    return math::Transform::Identity();
}

void SetBlock33(float* matrix,
                uint32_t block_row,
                uint32_t block_col,
                uint32_t row,
                uint32_t col,
                float value) {
    matrix[(block_row + row) * 6u + block_col + col] = value;
}

void AddBlock33(float* matrix,
                uint32_t block_row,
                uint32_t block_col,
                uint32_t row,
                uint32_t col,
                float value) {
    matrix[(block_row + row) * 6u + block_col + col] += value;
}

void RotationMatrixFromQuat(math::Quat q, float* out) {
    q = q.Normalized();
    const float xx = q.x * q.x;
    const float yy = q.y * q.y;
    const float zz = q.z * q.z;
    const float xy = q.x * q.y;
    const float xz = q.x * q.z;
    const float yz = q.y * q.z;
    const float wx = q.w * q.x;
    const float wy = q.w * q.y;
    const float wz = q.w * q.z;

    out[0] = 1.0f - 2.0f * (yy + zz);
    out[1] = 2.0f * (xy - wz);
    out[2] = 2.0f * (xz + wy);
    out[3] = 2.0f * (xy + wz);
    out[4] = 1.0f - 2.0f * (xx + zz);
    out[5] = 2.0f * (yz - wx);
    out[6] = 2.0f * (xz - wy);
    out[7] = 2.0f * (yz + wx);
    out[8] = 1.0f - 2.0f * (xx + yy);
}

void RotateDiagonalInertia(math::Vec3 diagonal, math::Quat rotation, float* out) {
    float r[9];
    RotationMatrixFromQuat(rotation, r);
    const float d[3] = {diagonal.x, diagonal.y, diagonal.z};
    for (uint32_t row = 0u; row < 3u; ++row) {
        for (uint32_t col = 0u; col < 3u; ++col) {
            float value = 0.0f;
            for (uint32_t k = 0u; k < 3u; ++k) {
                value += r[row * 3u + k] * d[k] * r[col * 3u + k];
            }
            out[row * 3u + col] = value;
        }
    }
}

void CrossMatrix(math::Vec3 c, float* out) {
    out[0] = 0.0f;
    out[1] = -c.z;
    out[2] = c.y;
    out[3] = c.z;
    out[4] = 0.0f;
    out[5] = -c.x;
    out[6] = -c.y;
    out[7] = c.x;
    out[8] = 0.0f;
}

} // namespace

LinkSpatialInertia MakeDiagonalSpatialInertia(float mass, math::Vec3 diagonal_inertia) {
    return MakeSpatialInertia(mass, diagonal_inertia, math::Transform::Identity());
}

LinkSpatialInertia MakeSpatialInertia(float mass,
                                      math::Vec3 diagonal_inertia,
                                      const math::Transform& inertial_frame) {
    LinkSpatialInertia inertia;
    if (mass <= 0.0f) {
        return inertia;
    }

    float com_inertia[9];
    RotateDiagonalInertia(diagonal_inertia, inertial_frame.rotation, com_inertia);

    const math::Vec3 c = inertial_frame.position;
    const float c_dot = c.Dot(c);
    const float parallel_axis[9] = {
        c_dot - c.x * c.x, -c.x * c.y, -c.x * c.z,
        -c.y * c.x, c_dot - c.y * c.y, -c.y * c.z,
        -c.z * c.x, -c.z * c.y, c_dot - c.z * c.z
    };
    for (uint32_t row = 0u; row < 3u; ++row) {
        for (uint32_t col = 0u; col < 3u; ++col) {
            SetBlock33(inertia.I, 0u, 0u, row, col,
                       com_inertia[row * 3u + col] +
                           mass * parallel_axis[row * 3u + col]);
        }
    }

    float c_cross[9];
    CrossMatrix(c, c_cross);
    for (uint32_t row = 0u; row < 3u; ++row) {
        for (uint32_t col = 0u; col < 3u; ++col) {
            AddBlock33(inertia.I, 0u, 3u, row, col, mass * c_cross[row * 3u + col]);
            AddBlock33(inertia.I, 3u, 0u, row, col, -mass * c_cross[row * 3u + col]);
            SetBlock33(inertia.I, 3u, 3u, row, col, row == col ? mass : 0.0f);
        }
    }
    return inertia;
}

ArticulationHostState BuildArticulationHostState(
    const std::vector<ArticulationCookedTopology>& topologies,
    const scene::CookedBodyTable& bodies) {
    ArticulationHostState result;
    result.articulations = topologies;
    result.articulation_link_count.reserve(topologies.size());
    result.articulation_link_offset.reserve(topologies.size());

    uint32_t global_offset = 0u;
    for (uint32_t articulation_index = 0u;
         articulation_index < static_cast<uint32_t>(topologies.size());
         ++articulation_index) {
        const auto& topology = topologies[articulation_index];
        const uint32_t link_count = static_cast<uint32_t>(topology.link_bodies.size());
        if (link_count == 0u) {
            continue;
        }
        if (topology.parent_links.size() != link_count ||
            topology.joint_types.size() != link_count ||
            topology.joint_axes.size() != link_count ||
            topology.joint_dampings.size() != link_count ||
            topology.joint_armatures.size() != link_count) {
            throw std::runtime_error("articulation topology arrays must match link count");
        }

        result.articulation_link_offset.push_back(global_offset);
        result.articulation_link_count.push_back(link_count);

        {
            const scene::BodyId root_body = topology.link_bodies.empty()
                ? scene::kInvalidBody
                : topology.link_bodies[0];
            result.base_pose.push_back(root_body == scene::kInvalidBody
                ? math::Transform::Identity()
                : PoseForBody(bodies, root_body));
        }

        for (uint32_t local_link = 0u; local_link < link_count; ++local_link) {
            const float mass = MassForBody(bodies, topology, local_link);
            const math::Vec3 inertia = InertiaForBody(bodies, topology, local_link);
            const math::Transform inertial_frame =
                InertialFrameForBody(bodies, topology, local_link);
            result.link_inertia.push_back(
                MakeSpatialInertia(mass, inertia, inertial_frame));
            result.link_velocity.emplace_back();
            result.link_acceleration.emplace_back();
            result.link_xup.emplace_back();
            result.link_velocity_bias.emplace_back();
            result.link_bias_force.emplace_back();
            result.joint_motion_subspace.emplace_back();
            const scene::BodyId body = topology.link_bodies[local_link];
            const math::Transform parent_frame =
                local_link < topology.parent_frames.size()
                    ? topology.parent_frames[local_link]
                    : math::Transform::Identity();
            const math::Transform local_pose = LocalPoseForBody(bodies, body);
            result.link_pose.push_back(PoseForBody(bodies, body));
            // Parent to child is parent_frame * local_pose * joint(q); FK adds
            // parent_frame.position separately as parent_offset.
            result.link_local_pose.push_back(math::Transform(
                parent_frame.rotation.Rotate(local_pose.position),
                parent_frame.rotation * local_pose.rotation));
            result.link_inertial_frame.push_back(inertial_frame);
            result.q.push_back(local_link < topology.initial_positions.size()
                ? topology.initial_positions[local_link]
                : 0.0f);
            result.qdot.push_back(0.0f);
            result.qddot.push_back(0.0f);
            result.tau.push_back(0.0f);
            result.joint_damping.push_back(topology.joint_dampings[local_link]);
            result.joint_armature.push_back(topology.joint_armatures[local_link]);
            result.joint_frictionloss.push_back(
                local_link < topology.joint_frictionlosses.size()
                    ? topology.joint_frictionlosses[local_link]
                    : 0.0f);
            result.joint_stiffness.push_back(local_link < topology.joint_stiffnesses.size()
                ? topology.joint_stiffnesses[local_link] : 0.0f);
            result.joint_spring_reference.push_back(local_link < topology.joint_spring_references.size()
                ? topology.joint_spring_references[local_link] : 0.0f);
            result.joint_axis.push_back(topology.joint_axes[local_link]);
            result.parent_offset.push_back(parent_frame.position);
            result.joint_type.push_back(topology.joint_types[local_link]);
            result.parent_link.push_back(topology.parent_links[local_link]);
            result.link_body.push_back(topology.link_bodies[local_link]);
            result.link_to_articulation.push_back(articulation_index);
        }
        global_offset += link_count;
    }

    return result;
}

ArticulationDeviceState MakeArticulationDeviceStateFromViews(
    const phi::ModelView& model_view, const phi::DataView& data_view,
    uint32_t total_link_count, uint32_t articulation_count) {
    ArticulationDeviceState s;
    s.link_inertia = reinterpret_cast<LinkSpatialInertia*>(model_view.link_inertia);
    s.link_velocity = reinterpret_cast<LinkSpatialVel*>(data_view.link_velocity);
    s.link_acceleration =
        reinterpret_cast<LinkSpatialAccel*>(data_view.link_acceleration);
    s.link_xup = reinterpret_cast<LinkSpatialTransform*>(data_view.link_xup);
    s.link_velocity_bias =
        reinterpret_cast<LinkSpatialVel*>(data_view.link_velocity_bias);
    s.link_bias_force = reinterpret_cast<LinkBiasForce*>(data_view.link_bias_force);
    s.joint_motion_subspace =
        reinterpret_cast<LinkMotionSubspace*>(data_view.joint_motion_subspace);
    s.link_pose = data_view.link_pose;
    s.link_local_pose = model_view.link_local_pose;
    s.link_inertial_frame = model_view.link_inertial_frame;
    s.base_pose = data_view.base_pose;
    s.q = data_view.q;
    s.qdot = data_view.qdot;
    s.qddot = data_view.qddot;
    s.tau = data_view.tau;
    s.joint_damping = model_view.joint_damping;
    s.joint_armature = model_view.joint_armature;
    s.joint_axis = model_view.joint_axis;
    s.parent_offset = model_view.parent_offset;
    s.joint_type = reinterpret_cast<ArticulationJointType*>(model_view.joint_type);
    s.parent_link = model_view.parent_link;
    s.link_body = model_view.link_body;
    s.link_to_articulation = model_view.link_to_articulation;
    s.articulation_link_count = model_view.articulation_link_count;
    s.articulation_link_offset = model_view.articulation_link_offset;
    s.total_link_count = total_link_count;
    s.articulation_count = articulation_count;
    return s;
}

} // namespace nuka::runtime::articulation
