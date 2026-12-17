#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "import/mjcf_importer.hpp"
#include "nk/model/generated/field_ids.hpp"
#include "nk/model/spatial_tendon.hpp"
#include "nk/pipeline/world.hpp"
#include "scene/cook/cook_to_model.hpp"

namespace {
namespace nk = nuka::nk;
namespace phi = nuka::phi;
namespace cook = nuka::scene::cook;

struct Backend {
    phi::Device* device = phi::InitBestDevice();
    phi::Backend* backend = device ? phi::DeviceInitBackend(device, nullptr) : nullptr;
};

Backend& Device() {
    static Backend b;
    return b;
}

// Writes temporary MJCF XML text for LoadMjcf and cleans up on scope exit.
struct ScopedTempXml {
    std::filesystem::path path;
    ScopedTempXml(const std::string& stem, const std::string& xml) {
        path = std::filesystem::temp_directory_path() / ("nuka_tendon_" + stem + ".xml");
        std::ofstream out(path);
        out << xml;
    }
    ~ScopedTempXml() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

// Verifies central finite-difference tendon Jacobian against TendonJacobianA on GPU.
void VerifyTendonJacobianFD(nk::World& world, const std::vector<float>& q0,
                            const std::vector<uint32_t>& dof_to_link,
                            uint32_t tendon_index, float eps, float tol) {
    auto& data = world.GetData();
    const uint32_t num_tendons = world.GetModel().capacities.spatial_tendons_per_env;
    const uint32_t max_dof = world.GetModel().capacities.dofs_per_env;
    ASSERT_LT(tendon_index, num_tendons);

    ASSERT_TRUE(data.UploadField(nk::FieldId::Q, q0.data(), q0.size() * sizeof(float)));
    ASSERT_EQ(world.ForwardKinematics(), phi::Status::Ok);
    ASSERT_EQ(world.Synchronize(), phi::Status::Ok);

    std::vector<float> jac_all(static_cast<size_t>(num_tendons) * max_dof, 0.0f);
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonJacobianA, jac_all.data(),
                                   jac_all.size() * sizeof(float)));

    std::vector<float> lengths_plus(num_tendons, 0.0f);
    std::vector<float> lengths_minus(num_tendons, 0.0f);
    for (uint32_t d = 0u; d < dof_to_link.size(); ++d) {
        const uint32_t link = dof_to_link[d];
        std::vector<float> qp = q0;
        std::vector<float> qm = q0;
        qp[link] += eps;
        qm[link] -= eps;

        ASSERT_TRUE(data.UploadField(nk::FieldId::Q, qp.data(), qp.size() * sizeof(float)));
        ASSERT_EQ(world.ForwardKinematics(), phi::Status::Ok);
        ASSERT_EQ(world.Synchronize(), phi::Status::Ok);
        ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonLength, lengths_plus.data(),
                                       lengths_plus.size() * sizeof(float)));

        ASSERT_TRUE(data.UploadField(nk::FieldId::Q, qm.data(), qm.size() * sizeof(float)));
        ASSERT_EQ(world.ForwardKinematics(), phi::Status::Ok);
        ASSERT_EQ(world.Synchronize(), phi::Status::Ok);
        ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonLength, lengths_minus.data(),
                                       lengths_minus.size() * sizeof(float)));

        const float j_fd = (lengths_plus[tendon_index] - lengths_minus[tendon_index]) / (2.0f * eps);
        const float j_analytic = jac_all[static_cast<size_t>(tendon_index) * max_dof + d];
        EXPECT_NEAR(j_analytic, j_fd, tol) << "DOF " << d << " (link " << link << ")";
    }
}

}  // namespace

TEST(SpatialTendon, AnalyticSphereAndCylinderWrapGeometry) {
    constexpr double kPi = 3.14159265358979323846;
    const nuka::math::Transform identity = nuka::math::Transform::Identity();

    // Sphere wrap: symmetric anchors at (+2, 0, 0) and (-2, 0, 0) around R = 1 sphere.
    const double r = 1.0;
    const double d = 2.0;
    const double leg = std::sqrt(d * d - r * r);
    const double beta = std::acos(r / d);
    const double expected_sphere_len = 2.0 * leg + r * (kPi - 2.0 * beta);

    const nk::SpatialWrapResult sphere_top = nk::EvalSpatialSegment(
        {d, 0.0, 0.0}, {-d, 0.0, 0.0}, true, nk::kTendonWrapSphere, identity, r,
        true, {0.0, 2.0, 0.0});
    EXPECT_TRUE(sphere_top.wrapped);
    EXPECT_NEAR(sphere_top.length, expected_sphere_len, 1.0e-9);
    EXPECT_GT(sphere_top.t0_world.y, 0.0);
    EXPECT_GT(sphere_top.t1_world.y, 0.0);

    const nk::SpatialWrapResult sphere_bot = nk::EvalSpatialSegment(
        {d, 0.0, 0.0}, {-d, 0.0, 0.0}, true, nk::kTendonWrapSphere, identity, r,
        true, {0.0, -2.0, 0.0});
    EXPECT_TRUE(sphere_bot.wrapped);
    EXPECT_NEAR(sphere_bot.length, expected_sphere_len, 1.0e-9);
    EXPECT_LT(sphere_bot.t0_world.y, 0.0);
    EXPECT_LT(sphere_bot.t1_world.y, 0.0);

    // Helical cylinder wrap: non-zero axial rise dz along local +Z.
    const double dz = 1.5;
    const double expected_cyl_len = std::hypot(expected_sphere_len, dz);
    const nk::SpatialWrapResult cyl = nk::EvalSpatialSegment(
        {d, 0.0, 0.0}, {-d, 0.0, dz}, true, nk::kTendonWrapCylinder, identity, r,
        true, {0.0, 2.0, 0.5});
    EXPECT_TRUE(cyl.wrapped);
    EXPECT_NEAR(cyl.length, expected_cyl_len, 1.0e-9);
    EXPECT_NEAR(cyl.u0_world.z, dz / expected_cyl_len, 1.0e-9);
    EXPECT_NEAR(cyl.u1_world.z, dz / expected_cyl_len, 1.0e-9);

    // Unwrapped straight line when segment clears sphere on the sidesite's side.
    const nk::SpatialWrapResult clear_seg = nk::EvalSpatialSegment(
        {1.0, 1.5, 0.0}, {-1.0, 1.5, 0.0}, true, nk::kTendonWrapSphere, identity, 0.5,
        true, {0.0, 2.0, 0.0});
    EXPECT_FALSE(clear_seg.wrapped);
    EXPECT_NEAR(clear_seg.length, 2.0, 1.0e-9);
}

TEST(SpatialTendon, SphereAndCylinderWrapJacobianMatchesFiniteDifference) {
    auto& backend = Device();
    if (!backend.backend) GTEST_SKIP() << "no CUDA backend";

    const std::string xml = R"xml(
<mujoco model="wrap_jacobian">
  <compiler angle="radian"/>
  <worldbody>
    <site name="w_anchor" pos="0.0 0.0 0.12"/>
    <body name="link1" pos="0 0 0">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <inertial pos="0.15 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="wrap_sphere" type="sphere" pos="0.22 0.0 0.06" size="0.05" contype="0" conaffinity="0"/>
      <site name="s_side_sphere" pos="0.22 0.0 0.20"/>
      <geom name="wrap_cyl" type="cylinder" pos="0.24 0.0 -0.05" quat="0.70710678 0.70710678 0 0"
            size="0.045 0.15" contype="0" conaffinity="0"/>
      <site name="s_side_cyl" pos="0.24 0.0 -0.20"/>
      <body name="link2" pos="0.30 0 0">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <inertial pos="0.15 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
        <site name="tip_top" pos="0.22 0.02 0.08"/>
        <site name="tip_bot" pos="0.22 0.08 -0.08"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t_sphere" stiffness="10.0" damping="1.0">
      <site site="w_anchor"/>
      <geom geom="wrap_sphere" sidesite="s_side_sphere"/>
      <site site="tip_top"/>
    </spatial>
    <spatial name="t_cyl" stiffness="10.0" damping="1.0">
      <site site="w_anchor"/>
      <geom geom="wrap_cyl" sidesite="s_side_cyl"/>
      <site site="tip_bot"/>
    </spatial>
  </tendon>
</mujoco>
)xml";

    ScopedTempXml tmp("wrap_jacobian", xml);
    const auto scene = nuka::import::LoadMjcf(tmp.path.string());
    cook::CookToModelOptions opts;
    opts.enable_contacts = false;
    auto model = cook::CookToModel(scene, 1, opts).model;
    ASSERT_EQ(model.capacities.spatial_tendons_per_env, 2u);
    ASSERT_EQ(model.capacities.tendon_wrap_geoms_count, 2u);
    const std::vector<uint32_t> dof_to_link = model.dof_to_link;
    ASSERT_EQ(dof_to_link.size(), 2u);

    nk::Pipeline::SolverConfig cfg;
    cfg.dt = 0.002f;
    cfg.gravity[0] = cfg.gravity[1] = cfg.gravity[2] = 0.0f;
    nk::World world(std::move(model), 1u, backend.device, backend.backend, cfg);
    ASSERT_TRUE(world.Ready()) << world.CreationError();

    std::vector<float> q0(world.GetModel().capacities.links_per_env, 0.0f);
    q0[dof_to_link[0]] = 0.35f;
    q0[dof_to_link[1]] = 0.65f;

    VerifyTendonJacobianFD(world, q0, dof_to_link, 0u, 1.0e-3f, 1.0e-4f);
    VerifyTendonJacobianFD(world, q0, dof_to_link, 1u, 1.0e-3f, 1.0e-4f);
}

TEST(SpatialTendon, PulleyDivisorTwoToOneMechanicalAdvantage) {
    auto& backend = Device();
    if (!backend.backend) GTEST_SKIP() << "no CUDA backend";

    const std::string xml = R"xml(
<mujoco model="pulley_2to1">
  <compiler angle="radian"/>
  <worldbody>
    <site name="wall_a" pos="-1.0 0 0"/>
    <site name="wall_b" pos="2.0 0 0"/>
    <body name="effort" pos="0 0 0">
      <joint name="j_effort" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
      <site name="s_effort" pos="0 0 0"/>
    </body>
    <body name="load" pos="1.0 0 0">
      <joint name="j_load" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
      <site name="s_load" pos="0 0 0"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="pulley_cable">
      <pulley divisor="1"/>
      <site site="wall_a"/>
      <site site="s_effort"/>
      <pulley divisor="2"/>
      <site site="s_load"/>
      <site site="wall_b"/>
    </spatial>
  </tendon>
  <actuator>
    <motor name="cable_pull" tendon="pulley_cable" gear="-1" forcerange="0 100"/>
  </actuator>
</mujoco>
)xml";

    ScopedTempXml tmp("pulley_2to1", xml);
    const auto scene = nuka::import::LoadMjcf(tmp.path.string());
    cook::CookToModelOptions opts;
    opts.enable_contacts = false;
    auto model = cook::CookToModel(scene, 1, opts).model;
    ASSERT_EQ(model.capacities.spatial_tendons_per_env, 1u);
    ASSERT_EQ(model.capacities.tendon_actuators_per_env, 1u);
    ASSERT_TRUE(model.capacities.spatial_tendon_dual_artic);

    nk::Pipeline::SolverConfig cfg;
    cfg.dt = 0.002f;
    cfg.gravity[0] = cfg.gravity[1] = cfg.gravity[2] = 0.0f;
    nk::World world(std::move(model), 1u, backend.device, backend.backend, cfg);
    ASSERT_TRUE(world.Ready()) << world.CreationError();

    auto& data = world.GetData();
    const uint32_t max_dof = world.GetModel().capacities.dofs_per_env;
    std::vector<float> len(1, 0.0f), ja(max_dof, 0.0f), jb(max_dof, 0.0f);
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonLength, len.data(), sizeof(float)));
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonJacobianA, ja.data(), ja.size() * sizeof(float)));
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonJacobianB, jb.data(), jb.size() * sizeof(float)));

    // L = (0 - (-1))/1 + (2 - 1)/2 = 1.5; J_effort = +1.0, J_load = -0.5.
    EXPECT_NEAR(len[0], 1.5f, 1.0e-5f);
    EXPECT_NEAR(ja[0], 1.0f, 1.0e-5f);
    EXPECT_NEAR(jb[0], -0.5f, 1.0e-5f);

    const float tension_cmd = 20.0f;
    ASSERT_TRUE(data.UploadField(nk::FieldId::TendonCtrl, &tension_cmd, sizeof(float)));
    ASSERT_TRUE(world.Step().AllOk());
    ASSERT_EQ(world.Synchronize(), phi::Status::Ok);

    std::vector<float> qdot(world.GetModel().capacities.links_per_env, 0.0f);
    float tension = 0.0f, act_force = 0.0f;
    ASSERT_TRUE(data.DownloadField(nk::FieldId::Qdot, qdot.data(), qdot.size() * sizeof(float)));
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonTension, &tension, sizeof(float)));
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonActForce, &act_force, sizeof(float)));

    // Equal 1 kg masses: dv_effort = -20 * dt, dv_load = +10 * dt (exact 2:1 mechanical ratio).
    const uint32_t link_effort = 1u;
    const uint32_t link_load = 3u;
    EXPECT_NEAR(qdot[link_effort], -20.0f * cfg.dt, 1.0e-4f);
    EXPECT_NEAR(qdot[link_load], 10.0f * cfg.dt, 1.0e-4f);
    EXPECT_NEAR(std::fabs(qdot[link_effort] / qdot[link_load]), 2.0f, 1.0e-3f);
    EXPECT_NEAR(tension, 20.0f, 1.0e-3f);
    EXPECT_NEAR(act_force, 20.0f, 1.0e-3f);
}

TEST(SpatialTendon, MultiJointFingerFlexionAndSlackCableBehavior) {
    auto& backend = Device();
    if (!backend.backend) GTEST_SKIP() << "no CUDA backend";

    const std::string xml = R"xml(
<mujoco model="tendon_finger">
  <compiler angle="radian"/>
  <worldbody>
    <site name="palm_flex" pos="0.0 0.0 -0.025"/>
    <site name="palm_ext" pos="0.0 0.0 0.025"/>
    <body name="proximal" pos="0.05 0 0">
      <joint name="mcp" type="hinge" axis="0 1 0" damping="0.05"/>
      <inertial pos="0.04 0 0" mass="0.2" diaginertia="0.002 0.002 0.002"/>
      <site name="p1_flex" pos="0.04 0.0 -0.022"/>
      <site name="p1_ext" pos="0.04 0.0 0.022"/>
      <body name="middle" pos="0.08 0 0">
        <joint name="pip" type="hinge" axis="0 1 0" damping="0.05"/>
        <inertial pos="0.035 0 0" mass="0.15" diaginertia="0.0015 0.0015 0.0015"/>
        <site name="p2_flex" pos="0.035 0.0 -0.020"/>
        <site name="p2_ext" pos="0.035 0.0 0.020"/>
        <body name="distal" pos="0.07 0 0">
          <joint name="dip" type="hinge" axis="0 1 0" damping="0.05"/>
          <inertial pos="0.03 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/>
          <site name="tip_flex" pos="0.05 0.0 -0.018"/>
          <site name="tip_ext" pos="0.05 0.0 0.018"/>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="flexor">
      <site site="palm_flex"/>
      <site site="p1_flex"/>
      <site site="p2_flex"/>
      <site site="tip_flex"/>
    </spatial>
    <spatial name="extensor" stiffness="25.0" damping="1.0" nuka:unilateral="true">
      <site site="palm_ext"/>
      <site site="p1_ext"/>
      <site site="p2_ext"/>
      <site site="tip_ext"/>
    </spatial>
  </tendon>
  <actuator>
    <position name="flex_servo" tendon="flexor" kp="300.0" kv="15.0" gear="1" forcerange="-80 0"/>
  </actuator>
</mujoco>
)xml";

    ScopedTempXml tmp("tendon_finger", xml);
    const auto scene = nuka::import::LoadMjcf(tmp.path.string());
    cook::CookToModelOptions opts;
    opts.enable_contacts = false;
    auto model = cook::CookToModel(scene, 1, opts).model;
    ASSERT_EQ(model.capacities.spatial_tendons_per_env, 2u);
    ASSERT_EQ(model.capacities.tendon_actuators_per_env, 1u);
    const std::vector<uint32_t> dof_to_link = model.dof_to_link;
    ASSERT_EQ(dof_to_link.size(), 3u);

    nk::Pipeline::SolverConfig cfg;
    cfg.dt = 0.002f;
    cfg.gravity[0] = cfg.gravity[1] = cfg.gravity[2] = 0.0f;
    nk::World world(std::move(model), 1u, backend.device, backend.backend, cfg);
    ASSERT_TRUE(world.Ready()) << world.CreationError();

    auto& data = world.GetData();
    std::vector<float> init_len(2, 0.0f);
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonLength, init_len.data(),
                                   init_len.size() * sizeof(float)));
    const float l_rest_flex = init_len[0];

    // 1) Command a longer target than rest length: pulling-only servo must remain slack (zero force).
    const float slack_cmd = l_rest_flex + 0.05f;
    ASSERT_TRUE(data.UploadField(nk::FieldId::TendonCtrl, &slack_cmd, sizeof(float)));
    for (int s = 0; s < 20; ++s) ASSERT_TRUE(world.Step().AllOk());
    ASSERT_EQ(world.Synchronize(), phi::Status::Ok);

    std::vector<float> q(world.GetModel().capacities.links_per_env, 0.0f);
    float act_force = 0.0f;
    std::vector<float> tensions(2, 0.0f);
    ASSERT_TRUE(data.DownloadField(nk::FieldId::Q, q.data(), q.size() * sizeof(float)));
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonActForce, &act_force, sizeof(float)));
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonTension, tensions.data(),
                                   tensions.size() * sizeof(float)));
    EXPECT_NEAR(act_force, 0.0f, 1.0e-5f);
    EXPECT_NEAR(tensions[1], 0.0f, 1.0e-5f);
    for (uint32_t d = 0u; d < 3u; ++d) EXPECT_NEAR(q[dof_to_link[d]], 0.0f, 1.0e-5f);

    // 2) Command flexion (shorter target length): all three joints flex and dorsal cable tensions.
    const float flex_cmd = l_rest_flex - 0.03f;
    ASSERT_TRUE(data.UploadField(nk::FieldId::TendonCtrl, &flex_cmd, sizeof(float)));
    for (int s = 0; s < 150; ++s) ASSERT_TRUE(world.Step().AllOk());
    ASSERT_EQ(world.Synchronize(), phi::Status::Ok);

    std::vector<float> flex_len(2, 0.0f);
    ASSERT_TRUE(data.DownloadField(nk::FieldId::Q, q.data(), q.size() * sizeof(float)));
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonLength, flex_len.data(),
                                   flex_len.size() * sizeof(float)));
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonActForce, &act_force, sizeof(float)));
    ASSERT_TRUE(data.DownloadField(nk::FieldId::TendonTension, tensions.data(),
                                   tensions.size() * sizeof(float)));

    EXPECT_LT(flex_len[0], l_rest_flex - 0.01f);
    EXPECT_LE(act_force, 1.0e-5f);
    EXPECT_GT(tensions[1], 0.0f);
    for (uint32_t d = 0u; d < 3u; ++d) {
        EXPECT_TRUE(std::isfinite(q[dof_to_link[d]]));
        EXPECT_GT(q[dof_to_link[d]], 0.05f) << "joint " << d << " did not flex";
    }

    // 3) Verify CUDA Graph capture and replay match the eager trajectory.
    const std::vector<float> q_eager = q;
    ASSERT_EQ(world.Reset(), phi::Status::Ok);
    ASSERT_TRUE(data.UploadField(nk::FieldId::TendonCtrl, &flex_cmd, sizeof(float)));
    ASSERT_EQ(world.PrepareGraph(), phi::Status::Ok);
    for (int s = 0; s < 150; ++s) ASSERT_EQ(world.StepPlanned(), phi::Status::Ok);
    ASSERT_EQ(world.Synchronize(), phi::Status::Ok);
    ASSERT_TRUE(data.DownloadField(nk::FieldId::Q, q.data(), q.size() * sizeof(float)));
    for (uint32_t d = 0u; d < 3u; ++d) {
        EXPECT_GT(q[dof_to_link[d]], 0.05f);
        EXPECT_NEAR(q[dof_to_link[d]], q_eager[dof_to_link[d]], 1.0e-6f);
    }
}
