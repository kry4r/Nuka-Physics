// Validation suite for bilateral closed-loop linkages on the unified PAL-SSN path.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "math/transform.hpp"
#include "math/vec3.hpp"
#include "nk/model/generated/field_ids.hpp"
#include "nk/model/loop_closure.hpp"
#include "nk/model/model.hpp"
#include "nk/pipeline/world.hpp"
#include "nk/readout/energy_ledger.hpp"
#include "nk/solve/nk_row.hpp"
#include "nk/solve/solver_contract.hpp"
#include "phi/backend.hpp"
#include "phi/op_schema.hpp"
#include "scene/canonical_types.hpp"
#include "scene/cook/cook_to_model.hpp"
#include "scene/scene_compose.hpp"
#include "scene/scene_ir.hpp"

namespace {

namespace nk = nuka::nk;
namespace phi = nuka::phi;
namespace scene = nuka::scene;
namespace cook = nuka::scene::cook;
using nuka::math::Quat;
using nuka::math::Transform;
using nuka::math::Vec3;

struct Backend {
    phi::Device* device = nullptr;
    phi::Backend* backend = nullptr;
};

Backend GetBackend() {
    static Backend b = [] {
        Backend r;
        r.device = phi::InitBestDevice();
        if (r.device) r.backend = phi::DeviceInitBackend(r.device, nullptr);
        return r;
    }();
    return b;
}

template <class T>
std::vector<T> ReadField(nk::World& world, nk::FieldId id, size_t count) {
    std::vector<T> out(count);
    EXPECT_TRUE(world.GetData().DownloadField(id, out.data(), count * sizeof(T)));
    return out;
}

Vec3 AnchorWorld(const Transform& body_pose, const Transform& local_frame) {
    return (body_pose * local_frame).position;
}

// Planar 4-bar linkage in X-Z (revolute +Y): ground -> {crank -> coupler, rocker}.
// Closed at world (0.9, 0, 0.6) with zero initial mismatch and 1 net DOF.
struct FourBarIds {
    scene::BodyId ground = scene::kInvalidBody;
    scene::BodyId crank = scene::kInvalidBody;
    scene::BodyId coupler = scene::kInvalidBody;
    scene::BodyId rocker = scene::kInvalidBody;
    Transform coupler_anchor = Transform(Vec3{0.6f, 0.0f, 0.0f}, Quat::Identity());
    Transform rocker_anchor = Transform(Vec3{0.3f, 0.0f, -0.4f}, Quat::Identity());
};

scene::SceneIR BuildFourBarBase(FourBarIds* ids) {
    scene::SceneIR s;

    scene::RigidBodyRecord ground;
    ground.name = "ground";
    ground.is_static = true;
    ground.mass = 0.0f;
    ground.local_transform = Transform(Vec3{0.0f, 0.0f, 1.0f}, Quat::Identity());
    ids->ground = s.AddRigidBody(ground);

    scene::RigidBodyRecord crank;
    crank.name = "crank";
    crank.parent_id = ids->ground;
    crank.mass = 1.0f;
    crank.inertia = {0.02f, 0.05f, 0.05f};
    crank.local_transform = Transform::Identity();
    crank.inertial_transform = Transform(Vec3{0.15f, 0.0f, -0.2f}, Quat::Identity());
    ids->crank = s.AddRigidBody(crank);

    scene::RigidBodyRecord coupler;
    coupler.name = "coupler";
    coupler.parent_id = ids->crank;
    coupler.mass = 1.0f;
    coupler.inertia = {0.02f, 0.05f, 0.05f};
    coupler.local_transform = Transform(Vec3{0.3f, 0.0f, -0.4f}, Quat::Identity());
    coupler.inertial_transform = Transform(Vec3{0.3f, 0.0f, 0.0f}, Quat::Identity());
    ids->coupler = s.AddRigidBody(coupler);

    scene::RigidBodyRecord rocker;
    rocker.name = "rocker";
    rocker.parent_id = ids->ground;
    rocker.mass = 1.0f;
    rocker.inertia = {0.02f, 0.05f, 0.05f};
    rocker.local_transform = Transform(Vec3{0.6f, 0.0f, 0.0f}, Quat::Identity());
    rocker.inertial_transform = Transform(Vec3{0.15f, 0.0f, -0.2f}, Quat::Identity());
    ids->rocker = s.AddRigidBody(rocker);

    auto add_hinge = [&](const char* name, scene::BodyId parent, scene::BodyId child) {
        scene::JointRecord j;
        j.name = name;
        j.parent_body = parent;
        j.child_body = child;
        j.type = scene::JointType::Revolute;
        j.axis = {0.0f, 1.0f, 0.0f};
        j.damping = 0.0f;
        j.armature = 0.0f;
        s.AddJoint(j);
    };
    add_hinge("j_crank", ids->ground, ids->crank);
    add_hinge("j_coupler", ids->crank, ids->coupler);
    add_hinge("j_rocker", ids->ground, ids->rocker);
    return s;
}

nk::Pipeline::SolverConfig LoopConfig(float dt = 1.0f / 240.0f) {
    nk::Pipeline::SolverConfig cfg;
    cfg.dt = dt;
    cfg.gravity[0] = 0.0f;
    cfg.gravity[1] = 0.0f;
    cfg.gravity[2] = -9.81f;
    cfg.vel_iters = 32u;
    cfg.pos_iters = 32u;
    cfg.contact_margin = 0.0f;
    return cfg;
}

}  // namespace

TEST(KaminoClosedLoop, CookSchemaAndDeterministicOrdering) {
    FourBarIds ids{};
    scene::SceneIR s1 = BuildFourBarBase(&ids);

    scene::LoopConstraintRecord loop_a;
    loop_a.name = "closure_connect";
    loop_a.body_a = ids.coupler;
    loop_a.body_b = ids.rocker;
    loop_a.type = scene::LoopConstraintType::Connect;
    loop_a.frame_a = ids.coupler_anchor;
    loop_a.frame_b = ids.rocker_anchor;

    scene::LoopConstraintRecord loop_b;
    loop_b.name = "closure_rod";
    loop_b.body_a = ids.crank;
    loop_b.body_b = ids.rocker;
    loop_b.type = scene::LoopConstraintType::DistanceRod;
    loop_b.frame_a = Transform(Vec3{0.15f, 0.0f, -0.2f}, Quat::Identity());
    loop_b.frame_b = Transform(Vec3{0.15f, 0.0f, -0.2f}, Quat::Identity());
    loop_b.rest_length = -1.0f;

    scene::SceneIR s2 = s1;
    s1.AddLoopConstraint(loop_a);
    s1.AddLoopConstraint(loop_b);
    s2.AddLoopConstraint(loop_b);
    s2.AddLoopConstraint(loop_a);

    cook::CookToModelOptions opt;
    opt.enable_contacts = false;
    auto m1 = cook::CookToModel(s1, 1, opt).model;
    auto m2 = cook::CookToModel(s2, 1, opt).model;

    ASSERT_EQ(m1.capacities.bilateral_loop_count_per_env, 2u);
    ASSERT_EQ(m1.capacities.bilateral_loop_rows_per_env, 4u);
    ASSERT_EQ(m2.capacities.bilateral_loop_count_per_env, 2u);
    ASSERT_EQ(m2.capacities.bilateral_loop_rows_per_env, 4u);
    EXPECT_EQ(m1.ValidateTopology(), phi::Status::Ok);
    EXPECT_EQ(m2.ValidateTopology(), phi::Status::Ok);

    // Canonical sorting makes cooked loop descriptors independent of authoring order.
    ASSERT_EQ(m1.loop_constraints.size(), m2.loop_constraints.size());
    for (size_t i = 0; i < m1.loop_constraints.size(); ++i) {
        EXPECT_EQ(std::memcmp(&m1.loop_constraints[i], &m2.loop_constraints[i],
                              sizeof(nk::LoopConstraintDesc)), 0);
        EXPECT_EQ(m1.loop_constraints[i].lca_local_link, 0u);
    }

    // DistanceRod auto-cooked its rest length to the 0.6 m horizontal midpoint span.
    bool saw_rod = false;
    for (const auto& desc : m1.loop_constraints) {
        if (desc.type == static_cast<uint8_t>(nk::LoopConstraintKind::DistanceRod)) {
            saw_rod = true;
            EXPECT_NEAR(desc.rest_length, 0.6f, 1.0e-5f);
        }
    }
    EXPECT_TRUE(saw_rod);

    // RowBandLayout places BilateralLoop directly after JointDrive.
    nk::RowBandCounts counts{};
    counts.joint_drive = m1.capacities.joint_drive_rows_per_env;
    counts.bilateral_loop = m1.capacities.bilateral_loop_rows_per_env;
    nk::RowBandLayout layout{};
    ASSERT_TRUE(nk::ComputeRowBandLayout(counts, &layout));
    EXPECT_EQ(m1.capacities.max_rows_per_env, layout.total_rows_per_env);
    EXPECT_EQ(layout.Offset(nk::RowFamily::BilateralLoop), counts.joint_drive);
    EXPECT_EQ(layout.Count(nk::RowFamily::BilateralLoop), 4u);

    // Scene composition preserves and remaps loop constraint body references.
    scene::SceneIR composed = scene::Compose(s1, s2, Transform::Identity(), "copy_");
    EXPECT_EQ(composed.LoopConstraintCount(), 4u);
}

TEST(KaminoClosedLoop, PlanarFourBarLinkageDriftEnergyAndDeterminism) {
    Backend b = GetBackend();
    if (b.backend == nullptr) GTEST_SKIP() << "no CUDA backend";

    FourBarIds ids{};
    scene::SceneIR s = BuildFourBarBase(&ids);
    scene::LoopConstraintRecord closure;
    closure.name = "four_bar_connect";
    closure.body_a = ids.coupler;
    closure.body_b = ids.rocker;
    closure.type = scene::LoopConstraintType::Connect;
    closure.frame_a = ids.coupler_anchor;
    closure.frame_b = ids.rocker_anchor;
    s.AddLoopConstraint(closure);

    cook::CookToModelOptions opt;
    opt.enable_contacts = false;
    auto run_once = [&](std::vector<float>* out_q, std::vector<float>* out_qdot,
                        std::vector<Transform>* out_poses, float* max_drift,
                        double* energy_drift, double* max_limit_loss) {
        auto cooked = cook::CookToModel(s, 1, opt);
        const uint32_t link_coupler = cooked.model.body_to_link[ids.coupler];
        const uint32_t link_rocker = cooked.model.body_to_link[ids.rocker];
        const uint32_t link_crank = cooked.model.body_to_link[ids.crank];
        const uint32_t link_count = cooked.model.capacities.links_per_env;

        nk::World world(std::move(cooked.model), 1u, b.device, b.backend, LoopConfig());
        ASSERT_TRUE(world.Ready()) << world.CreationError();
        ASSERT_NE(world.FieldPtr(nk::FieldId::EnergyLedger), nullptr);

        double initial_energy = 0.0;
        double final_energy = 0.0;
        *max_drift = 0.0f;
        *max_limit_loss = 0.0;
        float max_crank_angle = 0.0f;

        constexpr uint32_t kSteps = 240u;
        for (uint32_t step = 0u; step < kSteps; ++step) {
            ASSERT_TRUE(world.Step().AllOk()) << "step " << step;
            const auto status = ReadField<uint32_t>(world, nk::FieldId::EnvStatus, 1u);
            ASSERT_EQ(status[0] & phi::kEnvStatusSolverFailure, 0u) << "step " << step;

            const auto ledger_status =
                ReadField<uint32_t>(world, nk::FieldId::EnergyLedgerStatus, 1u);
            ASSERT_EQ(ledger_status[0] &
                          (nk::energy_status::kUnclassifiedRows | nk::energy_status::kNonfinite),
                      0u)
                << "step " << step;
            const auto ledger = ReadField<float>(world, nk::FieldId::EnergyLedger,
                                                 nk::kEnergyColumnCount);
            const double e_begin =
                double(ledger[static_cast<uint32_t>(nk::EnergyColumn::BeginKinetic)]) +
                double(ledger[static_cast<uint32_t>(nk::EnergyColumn::BeginGravity)]);
            const double e_end =
                double(ledger[static_cast<uint32_t>(nk::EnergyColumn::EndKinetic)]) +
                double(ledger[static_cast<uint32_t>(nk::EnergyColumn::EndGravity)]);
            if (step == 0u) initial_energy = e_begin;
            final_energy = e_end;
            const double step_loss =
                std::abs(double(ledger[static_cast<uint32_t>(nk::EnergyColumn::LimitLoss)]));
            *max_limit_loss = std::max(*max_limit_loss, step_loss);

            const auto poses = ReadField<Transform>(world, nk::FieldId::LinkPose, link_count);
            const Vec3 pa = AnchorWorld(poses[link_coupler], ids.coupler_anchor);
            const Vec3 pb = AnchorWorld(poses[link_rocker], ids.rocker_anchor);
            const float drift = (pa - pb).Length();
            ASSERT_TRUE(std::isfinite(drift));
            *max_drift = std::max(*max_drift, drift);

            const auto q = ReadField<float>(world, nk::FieldId::Q, link_count);
            max_crank_angle = std::max(max_crank_angle, std::abs(q[link_crank]));
        }

        EXPECT_GT(max_crank_angle, 0.15f);
        *energy_drift = std::abs(final_energy - initial_energy);
        *out_q = ReadField<float>(world, nk::FieldId::Q, link_count);
        *out_qdot = ReadField<float>(world, nk::FieldId::Qdot, link_count);
        *out_poses = ReadField<Transform>(world, nk::FieldId::LinkPose, link_count);
    };

    std::vector<float> q1, qd1, q2, qd2;
    std::vector<Transform> p1, p2;
    float max_drift1 = 0.0f, max_drift2 = 0.0f;
    double energy_drift1 = 0.0, energy_drift2 = 0.0;
    double max_loss1 = 0.0, max_loss2 = 0.0;

    run_once(&q1, &qd1, &p1, &max_drift1, &energy_drift1, &max_loss1);
    run_once(&q2, &qd2, &p2, &max_drift2, &energy_drift2, &max_loss2);

    EXPECT_LT(max_drift1, 1.0e-4f);
    EXPECT_LT(max_loss1, 1.0e-3);
    EXPECT_LT(energy_drift1, 0.05);

    // D1 bit-exact determinism across independent runs.
    ASSERT_EQ(q1.size(), q2.size());
    EXPECT_EQ(std::memcmp(q1.data(), q2.data(), q1.size() * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(qd1.data(), qd2.data(), qd1.size() * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(p1.data(), p2.data(), p1.size() * sizeof(Transform)), 0);
}

TEST(KaminoClosedLoop, DistanceRodClosedLoop) {
    Backend b = GetBackend();
    if (b.backend == nullptr) GTEST_SKIP() << "no CUDA backend";

    // Case 1: Articulated dual-pendulum coupled by an intra-articulation DistanceRod.
    {
        scene::SceneIR s;
        scene::RigidBodyRecord ground;
        ground.name = "ground";
        ground.is_static = true;
        ground.mass = 0.0f;
        ground.local_transform = Transform(Vec3{0.0f, 0.0f, 1.0f}, Quat::Identity());
        const scene::BodyId b_ground = s.AddRigidBody(ground);

        scene::RigidBodyRecord left_arm;
        left_arm.name = "left_arm";
        left_arm.parent_id = b_ground;
        left_arm.mass = 1.0f;
        left_arm.inertia = {0.02f, 0.05f, 0.05f};
        left_arm.local_transform = Transform::Identity();
        left_arm.inertial_transform = Transform(Vec3{0.15f, 0.0f, -0.2f}, Quat::Identity());
        const scene::BodyId b_left = s.AddRigidBody(left_arm);

        scene::RigidBodyRecord right_arm;
        right_arm.name = "right_arm";
        right_arm.parent_id = b_ground;
        right_arm.mass = 1.0f;
        right_arm.inertia = {0.02f, 0.05f, 0.05f};
        right_arm.local_transform = Transform(Vec3{0.6f, 0.0f, 0.0f}, Quat::Identity());
        right_arm.inertial_transform = Transform(Vec3{0.0f, 0.0f, -0.25f}, Quat::Identity());
        const scene::BodyId b_right = s.AddRigidBody(right_arm);

        scene::JointRecord j_left;
        j_left.name = "j_left";
        j_left.parent_body = b_ground;
        j_left.child_body = b_left;
        j_left.type = scene::JointType::Revolute;
        j_left.axis = {0.0f, 1.0f, 0.0f};
        s.AddJoint(j_left);

        scene::JointRecord j_right = j_left;
        j_right.name = "j_right";
        j_right.child_body = b_right;
        s.AddJoint(j_right);

        const Transform tip_left(Vec3{0.3f, 0.0f, -0.4f}, Quat::Identity());
        const Transform tip_right(Vec3{0.0f, 0.0f, -0.5f}, Quat::Identity());
        scene::LoopConstraintRecord rod;
        rod.name = "pushrod";
        rod.body_a = b_left;
        rod.body_b = b_right;
        rod.type = scene::LoopConstraintType::DistanceRod;
        rod.frame_a = tip_left;
        rod.frame_b = tip_right;
        rod.rest_length = -1.0f;
        s.AddLoopConstraint(rod);

        cook::CookToModelOptions opt;
        opt.enable_contacts = false;
        auto cooked = cook::CookToModel(s, 1, opt);
        const float rest_len = cooked.model.loop_constraints[0].rest_length;
        ASSERT_GT(rest_len, 0.25f);
        const uint32_t l_left = cooked.model.body_to_link[b_left];
        const uint32_t l_right = cooked.model.body_to_link[b_right];
        const uint32_t L = cooked.model.capacities.links_per_env;

        nk::World world(std::move(cooked.model), 1u, b.device, b.backend, LoopConfig());
        ASSERT_TRUE(world.Ready()) << world.CreationError();

        float max_len_err = 0.0f;
        float max_right_q = 0.0f;
        for (uint32_t step = 0u; step < 240u; ++step) {
            ASSERT_TRUE(world.Step().AllOk()) << step;
            const auto status = ReadField<uint32_t>(world, nk::FieldId::EnvStatus, 1u);
            ASSERT_EQ(status[0] & phi::kEnvStatusSolverFailure, 0u);
            const auto poses = ReadField<Transform>(world, nk::FieldId::LinkPose, L);
            const float dist = (AnchorWorld(poses[l_left], tip_left) -
                                AnchorWorld(poses[l_right], tip_right)).Length();
            max_len_err = std::max(max_len_err, std::abs(dist - rest_len));
            const auto q = ReadField<float>(world, nk::FieldId::Q, L);
            max_right_q = std::max(max_right_q, std::abs(q[l_right]));
        }
        EXPECT_LT(max_len_err, 1.0e-4f);
        EXPECT_GT(max_right_q, 0.05f);
    }

    // Case 2: Pure free rigid body suspended from world anchor via DistanceRod.
    {
        scene::SceneIR s;
        scene::RigidBodyRecord bob;
        bob.name = "bob";
        bob.mass = 1.0f;
        bob.inertia = {0.02f, 0.02f, 0.02f};
        bob.local_transform = Transform(Vec3{0.4f, 0.0f, 0.7f}, Quat::Identity());
        const scene::BodyId b_bob = s.AddRigidBody(bob);

        const Transform world_pivot(Vec3{0.0f, 0.0f, 1.0f}, Quat::Identity());
        scene::LoopConstraintRecord rod;
        rod.name = "world_rod";
        rod.body_a = b_bob;
        rod.body_b = scene::kInvalidBody;
        rod.type = scene::LoopConstraintType::DistanceRod;
        rod.frame_a = Transform::Identity();
        rod.frame_b = world_pivot;
        rod.rest_length = 0.5f;
        s.AddLoopConstraint(rod);

        cook::CookToModelOptions opt;
        opt.enable_contacts = false;
        auto cooked = cook::CookToModel(s, 1, opt);
        nk::World world(std::move(cooked.model), 1u, b.device, b.backend, LoopConfig());
        ASSERT_TRUE(world.Ready()) << world.CreationError();
        ASSERT_NE(world.FieldPtr(nk::FieldId::EnergyLedger), nullptr);

        float max_len_err = 0.0f;
        float min_x = 0.4f;
        for (uint32_t step = 0u; step < 240u; ++step) {
            ASSERT_TRUE(world.Step().AllOk()) << step;
            const auto status = ReadField<uint32_t>(world, nk::FieldId::EnvStatus, 1u);
            ASSERT_EQ(status[0] & phi::kEnvStatusSolverFailure, 0u);
            const auto ledger_status =
                ReadField<uint32_t>(world, nk::FieldId::EnergyLedgerStatus, 1u);
            ASSERT_EQ(ledger_status[0] &
                          (nk::energy_status::kUnclassifiedRows | nk::energy_status::kNonfinite),
                      0u);
            const auto poses = ReadField<Transform>(world, nk::FieldId::BodyPose, 1u);
            const float dist = (poses[0].position - world_pivot.position).Length();
            ASSERT_TRUE(std::isfinite(dist));
            max_len_err = std::max(max_len_err, std::abs(dist - 0.5f));
            min_x = std::min(min_x, poses[0].position.x);
        }
        EXPECT_LT(max_len_err, 1.0e-4f);
        EXPECT_LT(min_x, 0.1f);
    }
}

TEST(KaminoClosedLoop, OverconstrainedRedundantDoubleLoopStability) {
    Backend b = GetBackend();
    if (b.backend == nullptr) GTEST_SKIP() << "no CUDA backend";

    FourBarIds ids{};
    scene::SceneIR s = BuildFourBarBase(&ids);

    // 5-DOF Revolute closure (redundant out-of-plane axes) + duplicate Connect with 1e-5 m offset.
    scene::LoopConstraintRecord rev_cut;
    rev_cut.name = "redundant_revolute";
    rev_cut.body_a = ids.coupler;
    rev_cut.body_b = ids.rocker;
    rev_cut.type = scene::LoopConstraintType::Revolute;
    rev_cut.frame_a = ids.coupler_anchor;
    rev_cut.frame_b = ids.rocker_anchor;
    rev_cut.axis_a = {0.0f, 1.0f, 0.0f};
    rev_cut.axis_b = {0.0f, 1.0f, 0.0f};
    rev_cut.regularization = 1.0e-6f;
    s.AddLoopConstraint(rev_cut);

    scene::LoopConstraintRecord dup_connect;
    dup_connect.name = "redundant_connect";
    dup_connect.body_a = ids.coupler;
    dup_connect.body_b = ids.rocker;
    dup_connect.type = scene::LoopConstraintType::Connect;
    dup_connect.frame_a = Transform(ids.coupler_anchor.position + Vec3{1.0e-5f, 0.0f, 0.0f},
                                    Quat::Identity());
    dup_connect.frame_b = ids.rocker_anchor;
    dup_connect.regularization = 1.0e-6f;
    s.AddLoopConstraint(dup_connect);

    cook::CookToModelOptions opt;
    opt.enable_contacts = false;
    auto cooked = cook::CookToModel(s, 1, opt);
    ASSERT_EQ(cooked.model.capacities.bilateral_loop_rows_per_env, 8u);
    const uint32_t link_coupler = cooked.model.body_to_link[ids.coupler];
    const uint32_t link_rocker = cooked.model.body_to_link[ids.rocker];
    const uint32_t link_crank = cooked.model.body_to_link[ids.crank];
    const uint32_t L = cooked.model.capacities.links_per_env;

    nk::World world(std::move(cooked.model), 1u, b.device, b.backend, LoopConfig());
    ASSERT_TRUE(world.Ready()) << world.CreationError();
    const uint32_t total_rows = world.GetModel().capacities.max_rows_per_env;

    float max_drift = 0.0f;
    float max_lambda = 0.0f;
    float max_crank_angle = 0.0f;

    for (uint32_t step = 0u; step < 240u; ++step) {
        ASSERT_TRUE(world.Step().AllOk()) << step;
        const auto status = ReadField<uint32_t>(world, nk::FieldId::EnvStatus, 1u);
        ASSERT_EQ(status[0] & phi::kEnvStatusSolverFailure, 0u) << step;

        const auto poses = ReadField<Transform>(world, nk::FieldId::LinkPose, L);
        const float drift = (AnchorWorld(poses[link_coupler], ids.coupler_anchor) -
                             AnchorWorld(poses[link_rocker], ids.rocker_anchor)).Length();
        ASSERT_TRUE(std::isfinite(drift));
        max_drift = std::max(max_drift, drift);

        const auto q = ReadField<float>(world, nk::FieldId::Q, L);
        const auto qdot = ReadField<float>(world, nk::FieldId::Qdot, L);
        for (uint32_t l = 0u; l < L; ++l) {
            ASSERT_TRUE(std::isfinite(q[l]));
            ASSERT_TRUE(std::isfinite(qdot[l]));
        }
        max_crank_angle = std::max(max_crank_angle, std::abs(q[link_crank]));

        const auto lambda = ReadField<float>(world, nk::FieldId::Lambda, total_rows);
        for (float v : lambda) {
            ASSERT_TRUE(std::isfinite(v));
            max_lambda = std::max(max_lambda, std::abs(v));
        }
    }

    EXPECT_GT(max_crank_angle, 0.15f);
    EXPECT_LT(max_drift, 2.0e-4f);
    EXPECT_LT(max_lambda, 1.0e4f);
}
