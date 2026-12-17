// Host and GPU validation tests for 2-level sparse narrow-band brick Fine-SDF.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "collision/sdf/fine_sdf_baker.hpp"
#include "collision/sdf/fine_sdf_eval.hpp"
#include "collision/sdf/fine_sdf_types.hpp"
#include "math/transform.hpp"
#include "math/vec3.hpp"
#include "nk/model/model.hpp"
#include "nk/pipeline/pipeline.hpp"
#include "nk/pipeline/world.hpp"
#include "phi/backend.hpp"
#include "scene/cook/cook_to_model.hpp"
#include "scene/scene_ir.hpp"

namespace {

namespace fsdf = ::nuka::collision::sdf;
using ::nuka::math::Vec3;

struct TriMesh {
    std::vector<float> vertices;
    std::vector<uint32_t> indices;

    uint32_t VertexCount() const { return static_cast<uint32_t>(vertices.size() / 3u); }
    uint32_t TriangleCount() const { return static_cast<uint32_t>(indices.size() / 3u); }
};

TriMesh MakeBoxMesh(Vec3 he) {
    TriMesh m;
    m.vertices = {
        -he.x, -he.y, -he.z,  he.x, -he.y, -he.z,
         he.x,  he.y, -he.z, -he.x,  he.y, -he.z,
        -he.x, -he.y,  he.z,  he.x, -he.y,  he.z,
         he.x,  he.y,  he.z, -he.x,  he.y,  he.z,
    };
    m.indices = {
        0, 2, 1, 0, 3, 2,
        4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4,
        1, 2, 6, 1, 6, 5,
        2, 3, 7, 2, 7, 6,
        3, 0, 4, 3, 4, 7,
    };
    return m;
}

TriMesh MakeIcosphereMesh(float radius, int subdivisions) {
    const float t = 0.5f * (1.0f + std::sqrt(5.0f));
    std::vector<Vec3> pts = {
        {-1,  t,  0}, { 1,  t,  0}, {-1, -t,  0}, { 1, -t,  0},
        { 0, -1,  t}, { 0,  1,  t}, { 0, -1, -t}, { 0,  1, -t},
        { t,  0, -1}, { t,  0,  1}, {-t,  0, -1}, {-t,  0,  1},
    };
    for (Vec3& p : pts) p = p.Normalized();
    std::vector<std::array<uint32_t, 3>> tris = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
        {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
        {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
        {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1},
    };
    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> mid_cache;
        auto midpoint = [&](uint32_t a, uint32_t b) -> uint32_t {
            const auto key = a < b ? std::make_pair(a, b) : std::make_pair(b, a);
            const auto it = mid_cache.find(key);
            if (it != mid_cache.end()) return it->second;
            const uint32_t idx = static_cast<uint32_t>(pts.size());
            pts.push_back((pts[a] + pts[b]).Normalized());
            mid_cache.emplace(key, idx);
            return idx;
        };
        std::vector<std::array<uint32_t, 3>> next;
        next.reserve(tris.size() * 4u);
        for (const auto& f : tris) {
            const uint32_t ab = midpoint(f[0], f[1]);
            const uint32_t bc = midpoint(f[1], f[2]);
            const uint32_t ca = midpoint(f[2], f[0]);
            next.push_back({f[0], ab, ca});
            next.push_back({f[1], bc, ab});
            next.push_back({f[2], ca, bc});
            next.push_back({ab, bc, ca});
        }
        tris = std::move(next);
    }
    TriMesh m;
    m.vertices.reserve(pts.size() * 3u);
    for (const Vec3& p : pts) {
        m.vertices.push_back(p.x * radius);
        m.vertices.push_back(p.y * radius);
        m.vertices.push_back(p.z * radius);
    }
    m.indices.reserve(tris.size() * 3u);
    for (const auto& f : tris) {
        m.indices.push_back(f[0]);
        m.indices.push_back(f[1]);
        m.indices.push_back(f[2]);
    }
    return m;
}

TriMesh MakeTorusMesh(float major_r, float minor_r, uint32_t seg_u, uint32_t seg_v) {
    constexpr float kTwoPi = 6.28318530718f;
    TriMesh m;
    m.vertices.reserve(static_cast<size_t>(seg_u) * seg_v * 3u);
    for (uint32_t iu = 0u; iu < seg_u; ++iu) {
        const float u = kTwoPi * static_cast<float>(iu) / static_cast<float>(seg_u);
        const float cu = std::cos(u), su = std::sin(u);
        for (uint32_t iv = 0u; iv < seg_v; ++iv) {
            const float v = kTwoPi * static_cast<float>(iv) / static_cast<float>(seg_v);
            const float cv = std::cos(v), sv = std::sin(v);
            const float r = major_r + minor_r * cv;
            m.vertices.push_back(r * cu);
            m.vertices.push_back(r * su);
            m.vertices.push_back(minor_r * sv);
        }
    }
    m.indices.reserve(static_cast<size_t>(seg_u) * seg_v * 6u);
    for (uint32_t iu = 0u; iu < seg_u; ++iu) {
        const uint32_t iu1 = (iu + 1u) % seg_u;
        for (uint32_t iv = 0u; iv < seg_v; ++iv) {
            const uint32_t iv1 = (iv + 1u) % seg_v;
            const uint32_t a = iu * seg_v + iv;
            const uint32_t b = iu1 * seg_v + iv;
            const uint32_t c = iu1 * seg_v + iv1;
            const uint32_t d = iu * seg_v + iv1;
            m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
            m.indices.push_back(a); m.indices.push_back(c); m.indices.push_back(d);
        }
    }
    return m;
}

float AnalyticSphereSdf(Vec3 p, float radius) {
    return std::sqrt(p.LengthSq()) - radius;
}

float AnalyticBoxSdf(Vec3 p, Vec3 he) {
    const Vec3 q{std::fabs(p.x) - he.x, std::fabs(p.y) - he.y, std::fabs(p.z) - he.z};
    const Vec3 outside{std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)};
    return std::sqrt(outside.LengthSq()) + std::min(std::max({q.x, q.y, q.z}), 0.0f);
}

float AnalyticTorusSdf(Vec3 p, float major_r, float minor_r) {
    const float qx = std::sqrt(p.x * p.x + p.y * p.y) - major_r;
    return std::sqrt(qx * qx + p.z * p.z) - minor_r;
}

}  // namespace

TEST(FineSdfHostTest, SphereBakeAndTricubicAccuracy) {
    constexpr float kRadius = 0.05f;
    const TriMesh mesh = MakeIcosphereMesh(kRadius, 4);
    fsdf::FineSdfParams params;
    params.target_resolution = 128u;
    params.band_voxels = 4u;
    params.guard_voxels = 2u;
    params.prefilter_bspline = true;

    const fsdf::FineSdfData data = fsdf::DefaultFineSdfBakeBackend().Bake(
        mesh.vertices.data(), mesh.VertexCount(),
        mesh.indices.data(), mesh.TriangleCount(), params);
    ASSERT_FALSE(data.Empty());
    EXPECT_NE(data.header.flags & fsdf::kFineSdfFlagClosedMesh, 0u);
    EXPECT_NE(data.header.flags & fsdf::kFineSdfFlagPrefilteredBspline, 0u);

    const fsdf::FineSdfGridView view = data.View();
    float max_phi_err = 0.0f;
    float max_grad_err = 0.0f;
    const Vec3 dirs[] = {
        {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
        {0.5773503f, 0.5773503f, 0.5773503f},
        {-0.7071068f, 0.7071068f, 0.0f},
        {0.35f, -0.60f, 0.7193747f},
    };
    for (const Vec3& d : dirs) {
        const Vec3 dir = d.Normalized();
        for (float offset : {-0.0015f, 0.0f, 0.0015f}) {
            const Vec3 p = dir * (kRadius + offset);
            const auto s = fsdf::FineSdfEvalC2<true>(view, p);
            ASSERT_TRUE(s.valid);
            ASSERT_TRUE(s.in_fine_band);
            const float ref = AnalyticSphereSdf(p, kRadius);
            max_phi_err = std::max(max_phi_err, std::fabs(s.phi - ref));
            const Vec3 n = fsdf::FineSdfResolveNormal(view, p, s.grad);
            max_grad_err = std::max(max_grad_err, std::sqrt((n - dir).LengthSq()));
        }
    }
    EXPECT_LT(max_phi_err, 1.0e-4f);
    EXPECT_LT(max_grad_err, 2.0e-2f);

    // Deep interior center recovers smoothly via Tier-0 coarse grid (no 1e30f cliff).
    const auto center = fsdf::FineSdfEvalC2<false>(view, {0.0f, 0.0f, 0.0f});
    ASSERT_TRUE(center.valid);
    EXPECT_NEAR(center.phi, -kRadius, 8.0f * data.header.voxel_size);
    const Vec3 center_n = fsdf::FineSdfResolveNormal(view, {0.0f, 0.0f, 0.0f}, center.grad);
    EXPECT_NEAR(std::sqrt(center_n.LengthSq()), 1.0f, 1.0e-5f);

    // Exterior beyond padded AABB evaluates continuously via AABB clamp projection.
    const Vec3 far_pt{0.25f, 0.0f, 0.0f};
    const auto far_s = fsdf::FineSdfEvalC2<false>(view, far_pt);
    ASSERT_TRUE(far_s.valid);
    EXPECT_NEAR(far_s.phi, AnalyticSphereSdf(far_pt, kRadius), 0.01f);
    EXPECT_GT(far_s.grad.x, 0.99f);
}

TEST(FineSdfHostTest, BoxExactLinearFacesAndDeepCore) {
    const Vec3 he{0.05f, 0.05f, 0.05f};
    const TriMesh mesh = MakeBoxMesh(he);
    fsdf::FineSdfParams params;
    params.target_resolution = 128u;
    params.band_voxels = 4u;
    params.guard_voxels = 2u;

    const fsdf::FineSdfData data = fsdf::BakeFineSdf(
        mesh.vertices.data(), mesh.VertexCount(),
        mesh.indices.data(), mesh.TriangleCount(), params);
    ASSERT_FALSE(data.Empty());
    const fsdf::FineSdfGridView view = data.View();

    // Flat face queries achieve sub-1e-4 precision and exact unit normal.
    for (float off : {-0.002f, -0.0005f, 0.0f, 0.0005f, 0.002f}) {
        const Vec3 p{0.012f, -0.015f, he.z + off};
        const auto s = fsdf::FineSdfEvalC2<false>(view, p);
        ASSERT_TRUE(s.valid);
        ASSERT_TRUE(s.in_fine_band);
        EXPECT_LT(std::fabs(s.phi - AnalyticBoxSdf(p, he)), 1.0e-4f);
        EXPECT_NEAR(s.grad.x, 0.0f, 1.0e-3f);
        EXPECT_NEAR(s.grad.y, 0.0f, 1.0e-3f);
        EXPECT_NEAR(s.grad.z, 1.0f, 1.0e-3f);
    }

    // Deep interior center recovers accurate negative distance via Tier-0 coarse grid.
    const auto deep = fsdf::FineSdfEvalC2<false>(view, {0.0f, 0.0f, 0.0f});
    ASSERT_TRUE(deep.valid);
    EXPECT_LT(deep.phi, -0.04f);
    EXPECT_GT(deep.phi, -0.06f);
}

TEST(FineSdfHostTest, TorusConcaveSignAndMemory256) {
    constexpr float kMajor = 0.05f;
    constexpr float kMinor = 0.015f;
    const TriMesh mesh = MakeTorusMesh(kMajor, kMinor, 64u, 32u);
    fsdf::FineSdfParams params;
    params.target_resolution = 256u;
    params.band_voxels = 4u;
    params.guard_voxels = 2u;

    const fsdf::FineSdfData data = fsdf::BakeFineSdf(
        mesh.vertices.data(), mesh.VertexCount(),
        mesh.indices.data(), mesh.TriangleCount(), params);
    ASSERT_FALSE(data.Empty());
    EXPECT_LT(data.MemoryBytes(), 5ull * 1024ull * 1024ull);

    const fsdf::FineSdfGridView view = data.View();
    // Concave center hole must be strictly outside (+0.035 m).
    const auto hole = fsdf::FineSdfEvalC2<false>(view, {0.0f, 0.0f, 0.0f});
    ASSERT_TRUE(hole.valid);
    EXPECT_GT(hole.phi, 0.025f);
    EXPECT_NEAR(hole.phi, kMajor - kMinor, 0.005f);

    // Tube core must be strictly inside (-0.015 m).
    const auto core = fsdf::FineSdfEvalC2<false>(view, {kMajor, 0.0f, 0.0f});
    ASSERT_TRUE(core.valid);
    EXPECT_LT(core.phi, -0.010f);

    // Surface narrow-band accuracy vs analytic torus SDF.
    float max_err = 0.0f;
    for (int k = 0; k < 8; ++k) {
        const float angle = 0.78539816f * static_cast<float>(k);
        const Vec3 p{(kMajor + kMinor + 0.0004f) * std::cos(angle),
                     (kMajor + kMinor + 0.0004f) * std::sin(angle), 0.0f};
        const auto s = fsdf::FineSdfEvalC2<false>(view, p);
        ASSERT_TRUE(s.valid);
        max_err = std::max(max_err, std::fabs(s.phi - AnalyticTorusSdf(p, kMajor, kMinor)));
    }
    EXPECT_LT(max_err, 1.0e-4f);
}

TEST(FineSdfHostTest, NonWatertightFastWindingNumberSign) {
    constexpr float kRadius = 0.05f;
    TriMesh mesh = MakeIcosphereMesh(kRadius, 3);
    // Drop two triangles near +Z pole to make the mesh explicitly non-watertight.
    mesh.indices.resize(mesh.indices.size() - 6u);

    fsdf::FineSdfParams params;
    params.target_resolution = 64u;
    params.band_voxels = 4u;
    const fsdf::FineSdfData data = fsdf::BakeFineSdf(
        mesh.vertices.data(), mesh.VertexCount(),
        mesh.indices.data(), mesh.TriangleCount(), params);
    ASSERT_FALSE(data.Empty());
    EXPECT_EQ(data.header.flags & fsdf::kFineSdfFlagClosedMesh, 0u);

    const fsdf::FineSdfGridView view = data.View();
    EXPECT_LT(fsdf::FineSdfEvalC2<false>(view, {0.0f, 0.0f, 0.0f}).phi, -0.03f);
    EXPECT_GT(fsdf::FineSdfEvalC2<false>(view, {0.0f, 0.0f, -0.07f}).phi, 0.015f);
    EXPECT_LT(fsdf::FineSdfEvalC2<false>(view, {0.0f, 0.0f, -0.048f}).phi, 0.0f);
    EXPECT_GT(fsdf::FineSdfEvalC2<false>(view, {0.0f, 0.0f, -0.052f}).phi, 0.0f);
}

TEST(FineSdfHostTest, BrickBoundaryC2SmoothnessAndDerivatives) {
    constexpr float kRadius = 0.05f;
    const TriMesh mesh = MakeIcosphereMesh(kRadius, 4);
    fsdf::FineSdfParams params;
    params.target_resolution = 128u;
    params.band_voxels = 4u;
    params.guard_voxels = 2u;

    const fsdf::FineSdfData data = fsdf::BakeFineSdf(
        mesh.vertices.data(), mesh.VertexCount(),
        mesh.indices.data(), mesh.TriangleCount(), params);
    ASSERT_FALSE(data.Empty());
    const fsdf::FineSdfGridView view = data.View();
    const float h = data.header.voxel_size;
    const float bw = static_cast<float>(fsdf::kFineSdfBrickEdge) * h;

    // Pick a brick X-boundary plane passing through the sphere surface near +X.
    const uint32_t bx_cross = static_cast<uint32_t>(
        std::floor((kRadius - data.header.origin[0]) / bw));
    const float x_boundary = data.header.origin[0] + static_cast<float>(bx_cross) * bw;
    const float y_surf = std::sqrt(std::max(0.0f, kRadius * kRadius - x_boundary * x_boundary));

    const float eps = 0.02f * h;
    float max_dphi_jump = 0.0f;
    float max_dgrad_jump = 0.0f;
    float max_dhess_jump = 0.0f;
    float max_fd_grad_err = 0.0f;
    fsdf::FineSdfSample prev{};
    bool have_prev = false;
    for (int i = -40; i <= 40; ++i) {
        const Vec3 p{x_boundary + static_cast<float>(i) * (0.02f * h), y_surf, 0.0f};
        const auto cur = fsdf::FineSdfEvalC2<true>(view, p);
        ASSERT_TRUE(cur.valid);
        ASSERT_TRUE(cur.in_fine_band);
        // Verify analytic gradient against central finite difference.
        const float pxp = fsdf::FineSdfEvalC2<false>(view, {p.x + eps, p.y, p.z}).phi;
        const float pxm = fsdf::FineSdfEvalC2<false>(view, {p.x - eps, p.y, p.z}).phi;
        const float fd_gx = (pxp - pxm) / (2.0f * eps);
        max_fd_grad_err = std::max(max_fd_grad_err, std::fabs(cur.grad.x - fd_gx));

        if (have_prev) {
            max_dphi_jump = std::max(max_dphi_jump, std::fabs(cur.phi - prev.phi));
            max_dgrad_jump = std::max(max_dgrad_jump,
                                      std::sqrt((cur.grad - prev.grad).LengthSq()));
            const float dh = std::fabs(cur.hessian.xx - prev.hessian.xx) +
                             std::fabs(cur.hessian.xy - prev.hessian.xy) +
                             std::fabs(cur.hessian.yy - prev.hessian.yy);
            max_dhess_jump = std::max(max_dhess_jump, dh);
        }
        prev = cur;
        have_prev = true;
    }
    EXPECT_LT(max_fd_grad_err, 5.0e-4f);
    EXPECT_LT(max_dphi_jump, 0.03f * h);
    EXPECT_LT(max_dgrad_jump, 5.0e-3f);
    EXPECT_LT(max_dhess_jump, 2.0f);
}

TEST(FineSdfHostTest, BinaryCacheRoundtripAndCorruptionReject) {
    const TriMesh mesh = MakeBoxMesh({0.04f, 0.03f, 0.02f});
    fsdf::FineSdfParams params;
    params.target_resolution = 64u;
    const fsdf::FineSdfData orig = fsdf::BakeFineSdf(
        mesh.vertices.data(), mesh.VertexCount(),
        mesh.indices.data(), mesh.TriangleCount(), params);
    ASSERT_FALSE(orig.Empty());

    const auto tmp = std::filesystem::temp_directory_path() / "nuka_fine_sdf_roundtrip.nukafsdf";
    ASSERT_TRUE(fsdf::SaveFineSdfFile(tmp.string(), orig));

    fsdf::FineSdfData loaded{};
    ASSERT_TRUE(fsdf::LoadFineSdfFile(tmp.string(), &loaded));
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    EXPECT_EQ(loaded.header.voxel_size, orig.header.voxel_size);
    EXPECT_EQ(loaded.header.phi_scale, orig.header.phi_scale);
    EXPECT_EQ(loaded.aux.brick_count, orig.aux.brick_count);
    EXPECT_EQ(loaded.coarse_cells, orig.coarse_cells);
    EXPECT_EQ(loaded.coarse_phi, orig.coarse_phi);
    EXPECT_EQ(loaded.occupancy_l1, orig.occupancy_l1);
    EXPECT_EQ(loaded.occupancy_l0, orig.occupancy_l0);
    EXPECT_EQ(loaded.bricks, orig.bricks);

    // Corrupted payload and truncated buffer must fail CRC/size validation cleanly.
    std::vector<uint8_t> encoded = fsdf::EncodeFineSdf(orig);
    ASSERT_GT(encoded.size(), 160u);
    fsdf::FineSdfData bad{};
    EXPECT_FALSE(fsdf::DecodeFineSdf(encoded.data(), encoded.size() - 10u, &bad));
    encoded.back() ^= 0xFFu;
    EXPECT_FALSE(fsdf::DecodeFineSdf(encoded.data(), encoded.size(), &bad));
}

TEST(FineSdfHostTest, SceneCookFineSdfAndBitExactDefault) {
    const TriMesh torus = MakeTorusMesh(0.05f, 0.015f, 32u, 16u);
    nuka::scene::SceneIR scene;
    nuka::scene::RigidBodyRecord b0;
    b0.name = "torus_body";
    b0.is_static = true;
    const auto bid0 = scene.AddRigidBody(b0);

    nuka::scene::CollisionShapeRecord s0;
    s0.body_id = bid0;
    s0.type = nuka::scene::ShapeType::TriMesh;
    s0.decompose_mode = nuka::scene::DecomposeMode::Skip;
    s0.mesh_contact = nuka::scene::CollisionShapeRecord::MeshContact::Sdf;
    s0.mesh_vertices = torus.vertices;
    s0.mesh_indices = torus.indices;
    scene.AddCollisionShape(s0);

    // Default CookToModel leaves Fine-SDF tables empty (bit-exact legacy preservation).
    const auto default_res = nuka::scene::cook::CookToModel(scene, 1);
    EXPECT_EQ(default_res.model.capacities.max_fsdf_grids, 0u);
    EXPECT_TRUE(default_res.model.fsdf_headers.empty());
    ASSERT_FALSE(default_res.model.shape_table_rows.empty());
    EXPECT_EQ(default_res.model.shape_table_rows[0].sdf_grid, ~0u);

    // Opt-in Fine-SDF cook populates fsdf_* tables and binds Fine-SDF handle.
    nuka::scene::cook::CookToModelOptions opts;
    opts.bake_fine_sdf = true;
    opts.fine_sdf_params.target_resolution = 64u;
    const auto fine_res = nuka::scene::cook::CookToModel(scene, 1, opts);
    EXPECT_EQ(fine_res.model.capacities.max_fsdf_grids, 1u);
    EXPECT_GT(fine_res.model.capacities.max_fsdf_bricks, 0u);
    ASSERT_FALSE(fine_res.model.shape_table_rows.empty());
    EXPECT_TRUE(fsdf::FineSdfIsHandle(fine_res.model.shape_table_rows[0].sdf_grid));
    EXPECT_EQ(fsdf::FineSdfUnpackHandle(fine_res.model.shape_table_rows[0].sdf_grid), 0u);

    // Visual-link Fine-SDF baking wires body_fine_sdf_indices onto primitive colliders.
    nuka::scene::SceneIR link_scene;
    nuka::scene::RigidBodyRecord lb;
    lb.name = "link_body";
    lb.mass = 1.0f;
    const auto lbid = link_scene.AddRigidBody(lb);
    nuka::scene::CollisionShapeRecord col_s;
    col_s.body_id = lbid;
    col_s.type = nuka::scene::ShapeType::Box;
    col_s.half_extents = {0.03f, 0.03f, 0.03f};
    link_scene.AddCollisionShape(col_s);
    const TriMesh box_vis = MakeBoxMesh({0.04f, 0.04f, 0.04f});
    nuka::scene::CollisionShapeRecord vis_s;
    vis_s.body_id = lbid;
    vis_s.type = nuka::scene::ShapeType::TriMesh;
    vis_s.contype = 0u;
    vis_s.conaffinity = 0u;
    vis_s.mesh_vertices = box_vis.vertices;
    vis_s.mesh_indices = box_vis.indices;
    link_scene.AddCollisionShape(vis_s);

    nuka::scene::cook::CookToModelOptions link_opts;
    link_opts.bake_fine_sdf = true;
    link_opts.bake_link_sdf = true;
    link_opts.fine_sdf_params.target_resolution = 48u;
    const auto link_res = nuka::scene::cook::CookToModel(link_scene, 1, link_opts);
    EXPECT_EQ(link_res.model.capacities.max_fsdf_grids, 1u);
    ASSERT_FALSE(link_res.model.shape_table_rows.empty());
    EXPECT_TRUE(fsdf::FineSdfIsHandle(link_res.model.shape_table_rows[0].sdf_grid));
}

namespace {

void RunGpuContactTest(nuka::scene::SceneIR& scene, uint32_t min_contacts, float expected_nz) {
    nuka::phi::Device* dev = nuka::phi::InitBestDevice();
    nuka::phi::Backend* backend = nuka::phi::ActiveBackend();
    if (!dev || !backend) GTEST_SKIP() << "CUDA backend unavailable";

    nuka::scene::cook::CookToModelOptions opts;
    opts.bake_fine_sdf = true;
    opts.fine_sdf_params.target_resolution = 64u;
    auto cooked = nuka::scene::cook::CookToModel(scene, 1, opts);
    ASSERT_GT(cooked.model.capacities.max_fsdf_grids, 0u);

    nuka::nk::Pipeline::SolverConfig cfg;
    cfg.dt = 1.0f / 240.0f;
    cfg.gravity[0] = 0.0f; cfg.gravity[1] = 0.0f; cfg.gravity[2] = -9.81f;
    nuka::nk::World world(std::move(cooked.model), 1u, dev, backend, cfg);
    ASSERT_TRUE(world.Ready()) << world.CreationError();

    const auto res = world.Step();
    ASSERT_TRUE(res.AllOk());
    ASSERT_EQ(world.Synchronize(), nuka::phi::Status::Ok);

    const uint32_t slots = world.GetModel().capacities.max_contacts_per_env;
    std::vector<uint32_t> counts(slots, 0u);
    std::vector<Vec3> normals(static_cast<size_t>(slots) * 4u);
    std::vector<float> depths(static_cast<size_t>(slots) * 4u, 0.0f);
    ASSERT_TRUE(world.GetData().DownloadField(
        nuka::nk::FieldId::UcontactCount, counts.data(), counts.size() * sizeof(uint32_t)));
    ASSERT_TRUE(world.GetData().DownloadField(
        nuka::nk::FieldId::UcontactNormal, normals.data(), normals.size() * sizeof(Vec3)));
    ASSERT_TRUE(world.GetData().DownloadField(
        nuka::nk::FieldId::UcontactDepth, depths.data(), depths.size() * sizeof(float)));

    uint32_t total_pts = 0u;
    float max_depth = -1.0f;
    float nz_sum = 0.0f;
    for (uint32_t s = 0u; s < slots; ++s) {
        const uint32_t k = std::min(counts[s], 4u);
        for (uint32_t i = 0u; i < k; ++i) {
            const size_t at = static_cast<size_t>(s) * 4u + i;
            ++total_pts;
            max_depth = std::max(max_depth, depths[at]);
            nz_sum += normals[at].z;
        }
    }
    EXPECT_GE(total_pts, min_contacts);
    EXPECT_GT(max_depth, 0.0f);
    if (total_pts > 0u) {
        EXPECT_GT(std::fabs(nz_sum / static_cast<float>(total_pts)), std::fabs(expected_nz) * 0.7f);
    }
}

}  // namespace

TEST(FineSdfGpuTest, SphereVsFineSdfContactManifold) {
    const TriMesh box = MakeBoxMesh({0.05f, 0.05f, 0.05f});
    nuka::scene::SceneIR scene;
    nuka::scene::RigidBodyRecord b0;
    b0.name = "static_box";
    b0.is_static = true;
    const auto id0 = scene.AddRigidBody(b0);
    nuka::scene::CollisionShapeRecord s0;
    s0.body_id = id0;
    s0.type = nuka::scene::ShapeType::TriMesh;
    s0.decompose_mode = nuka::scene::DecomposeMode::Skip;
    s0.mesh_contact = nuka::scene::CollisionShapeRecord::MeshContact::Sdf;
    s0.mesh_vertices = box.vertices;
    s0.mesh_indices = box.indices;
    scene.AddCollisionShape(s0);

    nuka::scene::RigidBodyRecord b1;
    b1.name = "sphere";
    b1.mass = 1.0f;
    b1.local_transform.position = {0.0f, 0.0f, 0.068f};
    const auto id1 = scene.AddRigidBody(b1);
    nuka::scene::CollisionShapeRecord s1;
    s1.body_id = id1;
    s1.type = nuka::scene::ShapeType::Sphere;
    s1.radius = 0.02f;
    scene.AddCollisionShape(s1);

    RunGpuContactTest(scene, 1u, 1.0f);
}

TEST(FineSdfGpuTest, BoxVsFineSdfContactManifold) {
    const TriMesh box = MakeBoxMesh({0.06f, 0.06f, 0.05f});
    nuka::scene::SceneIR scene;
    nuka::scene::RigidBodyRecord b0;
    b0.name = "static_base";
    b0.is_static = true;
    const auto id0 = scene.AddRigidBody(b0);
    nuka::scene::CollisionShapeRecord s0;
    s0.body_id = id0;
    s0.type = nuka::scene::ShapeType::TriMesh;
    s0.decompose_mode = nuka::scene::DecomposeMode::Skip;
    s0.mesh_contact = nuka::scene::CollisionShapeRecord::MeshContact::Sdf;
    s0.mesh_vertices = box.vertices;
    s0.mesh_indices = box.indices;
    scene.AddCollisionShape(s0);

    nuka::scene::RigidBodyRecord b1;
    b1.name = "dyn_box";
    b1.mass = 1.0f;
    b1.local_transform.position = {0.0f, 0.0f, 0.078f};
    const auto id1 = scene.AddRigidBody(b1);
    nuka::scene::CollisionShapeRecord s1;
    s1.body_id = id1;
    s1.type = nuka::scene::ShapeType::Box;
    s1.half_extents = {0.03f, 0.03f, 0.03f};
    scene.AddCollisionShape(s1);

    RunGpuContactTest(scene, 3u, 1.0f);
}

TEST(FineSdfGpuTest, CapsuleVsFineSdfContactManifold) {
    const TriMesh box = MakeBoxMesh({0.06f, 0.06f, 0.05f});
    nuka::scene::SceneIR scene;
    nuka::scene::RigidBodyRecord b0;
    b0.name = "static_base";
    b0.is_static = true;
    const auto id0 = scene.AddRigidBody(b0);
    nuka::scene::CollisionShapeRecord s0;
    s0.body_id = id0;
    s0.type = nuka::scene::ShapeType::TriMesh;
    s0.decompose_mode = nuka::scene::DecomposeMode::Skip;
    s0.mesh_contact = nuka::scene::CollisionShapeRecord::MeshContact::Sdf;
    s0.mesh_vertices = box.vertices;
    s0.mesh_indices = box.indices;
    scene.AddCollisionShape(s0);

    nuka::scene::RigidBodyRecord b1;
    b1.name = "dyn_capsule";
    b1.mass = 1.0f;
    b1.local_transform.position = {0.0f, 0.0f, 0.078f};
    const auto id1 = scene.AddRigidBody(b1);
    nuka::scene::CollisionShapeRecord s1;
    s1.body_id = id1;
    s1.type = nuka::scene::ShapeType::Capsule;
    s1.radius = 0.015f;
    s1.half_height = 0.015f;
    scene.AddCollisionShape(s1);

    RunGpuContactTest(scene, 1u, 1.0f);
}

TEST(FineSdfGpuTest, FineSdfVsFineSdfContactManifold) {
    const TriMesh box = MakeBoxMesh({0.05f, 0.05f, 0.05f});
    nuka::scene::SceneIR scene;
    nuka::scene::RigidBodyRecord b0;
    b0.name = "fsdf_a";
    b0.is_static = true;
    const auto id0 = scene.AddRigidBody(b0);
    nuka::scene::CollisionShapeRecord s0;
    s0.body_id = id0;
    s0.type = nuka::scene::ShapeType::TriMesh;
    s0.decompose_mode = nuka::scene::DecomposeMode::Skip;
    s0.mesh_contact = nuka::scene::CollisionShapeRecord::MeshContact::Sdf;
    s0.mesh_vertices = box.vertices;
    s0.mesh_indices = box.indices;
    scene.AddCollisionShape(s0);

    nuka::scene::RigidBodyRecord b1;
    b1.name = "fsdf_b";
    b1.mass = 1.0f;
    b1.local_transform.position = {0.0f, 0.0f, 0.098f};
    const auto id1 = scene.AddRigidBody(b1);
    nuka::scene::CollisionShapeRecord s1 = s0;
    s1.body_id = id1;
    scene.AddCollisionShape(s1);

    RunGpuContactTest(scene, 3u, 1.0f);
}
