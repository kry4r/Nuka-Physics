#pragma once
// Deterministic host/device Newton solver minimizing summed SDF phi_a + phi_b.

#include "math/vec3.hpp"
#include "runtime/sdf/sparse_sdf_query.cuh"

#include <cstdint>

#if defined(__CUDACC__)
#define NUKA_SDF_HD __host__ __device__
#else
#define NUKA_SDF_HD
#endif

namespace nuka::collision {

// Rigid world<->local frame stored as orthonormal rotation columns plus translation.
struct SdfBodyFrame {
    math::Vec3 rot_col0{1.0f, 0.0f, 0.0f};
    math::Vec3 rot_col1{0.0f, 1.0f, 0.0f};
    math::Vec3 rot_col2{0.0f, 0.0f, 1.0f};
    math::Vec3 translation{0.0f, 0.0f, 0.0f};

    NUKA_SDF_HD math::Vec3 WorldToLocal(math::Vec3 w) const {
        const math::Vec3 d{w.x - translation.x, w.y - translation.y, w.z - translation.z};
        return {d.x * rot_col0.x + d.y * rot_col0.y + d.z * rot_col0.z,
                d.x * rot_col1.x + d.y * rot_col1.y + d.z * rot_col1.z,
                d.x * rot_col2.x + d.y * rot_col2.y + d.z * rot_col2.z};
    }

    NUKA_SDF_HD math::Vec3 LocalToWorld(math::Vec3 l) const {
        return {rot_col0.x * l.x + rot_col1.x * l.y + rot_col2.x * l.z + translation.x,
                rot_col0.y * l.x + rot_col1.y * l.y + rot_col2.y * l.z + translation.y,
                rot_col0.z * l.x + rot_col1.z * l.y + rot_col2.z * l.z + translation.z};
    }

    // Rotates a body-local direction vector into world space.
    NUKA_SDF_HD math::Vec3 DirLocalToWorld(math::Vec3 l) const {
        return {rot_col0.x * l.x + rot_col1.x * l.y + rot_col2.x * l.z,
                rot_col0.y * l.x + rot_col1.y * l.y + rot_col2.y * l.z,
                rot_col0.z * l.x + rot_col1.z * l.y + rot_col2.z * l.z};
    }
};

struct SdfContactParams {
    uint32_t max_iterations = 32u;
    float grad_tolerance = 1.0e-5f;
    float step_clamp_scale = 1.0f;
};

// Converged SDF contact witness and stationarity state for analytical adjoints.
struct SdfContactResult {
    bool valid = false;
    bool penetrating = false;
    math::Vec3 point{};
    math::Vec3 normal{};
    float penetration = 0.0f;

    float phi_a = 0.0f;
    float phi_b = 0.0f;
    math::Vec3 grad_a_world{};
    math::Vec3 grad_b_world{};
    float residual = 0.0f;
    float step_curvature = 0.0f;
    uint32_t iterations = 0u;
};

// Minimizes phi_a(p) + phi_b(p) via damped step-clamped descent in world space.
inline NUKA_SDF_HD SdfContactResult find_sdf_contact_newton(
    const runtime::sdf::SparseSdfDevice& sdf_a,
    const SdfBodyFrame& frame_a,
    const runtime::sdf::SparseSdfDevice& sdf_b,
    const SdfBodyFrame& frame_b,
    math::Vec3 initial_guess_world,
    const SdfContactParams& params = {}) {
    SdfContactResult out;

    const float voxel_a = sdf_a.voxel_size > 0.0f ? sdf_a.voxel_size : 1.0e30f;
    const float voxel_b = sdf_b.voxel_size > 0.0f ? sdf_b.voxel_size : 1.0e30f;
    const float min_voxel = voxel_a < voxel_b ? voxel_a : voxel_b;
    if (min_voxel >= 1.0e30f) {
        return out;
    }
    const float max_step = params.step_clamp_scale * min_voxel;
    const float kappa = 2.0f / min_voxel;

    math::Vec3 p = initial_guess_world;
    math::Vec3 last_good_p = initial_guess_world;
    math::Vec3 grad_a_w{};
    math::Vec3 grad_b_w{};
    float phi_a = runtime::sdf::SparseSdfDevice::kOutsideBand;
    float phi_b = runtime::sdf::SparseSdfDevice::kOutsideBand;
    float residual = 0.0f;
    bool in_band = false;
    uint32_t iter = 0u;

    for (iter = 0u; iter < params.max_iterations; ++iter) {
        math::Vec3 grad_a_local{};
        math::Vec3 grad_b_local{};
        const float fa = runtime::sdf::sparse_sdf_sample(
            sdf_a, frame_a.WorldToLocal(p), grad_a_local);
        const float fb = runtime::sdf::sparse_sdf_sample(
            sdf_b, frame_b.WorldToLocal(p), grad_b_local);

        const bool a_ok = fa < runtime::sdf::SparseSdfDevice::kOutsideBand * 0.5f;
        const bool b_ok = fb < runtime::sdf::SparseSdfDevice::kOutsideBand * 0.5f;
        if (!a_ok || !b_ok) {
            if (!in_band) {
                return out;
            }
            p = (p + last_good_p) * 0.5f;
            continue;
        }

        phi_a = fa;
        phi_b = fb;
        grad_a_w = frame_a.DirLocalToWorld(grad_a_local);
        grad_b_w = frame_b.DirLocalToWorld(grad_b_local);
        in_band = true;
        last_good_p = p;

        const math::Vec3 r = grad_a_w + grad_b_w;
        residual = sqrtf(r.x * r.x + r.y * r.y + r.z * r.z);
        if (residual <= params.grad_tolerance) {
            ++iter;
            break;
        }

        math::Vec3 step = r * (-1.0f / kappa);
        const float step_len = sqrtf(step.x * step.x + step.y * step.y + step.z * step.z);
        if (step_len > max_step && step_len > 0.0f) {
            step = step * (max_step / step_len);
        }
        p = p + step;
    }

    if (!in_band) {
        return out;
    }

    out.valid = true;
    out.point = p;
    out.phi_a = phi_a;
    out.phi_b = phi_b;
    out.grad_a_world = grad_a_w;
    out.grad_b_world = grad_b_w;
    out.residual = residual;
    out.step_curvature = kappa;
    out.iterations = iter;

    // Separation normal for body A points along grad_b - grad_a, with -grad_a fallback.
    math::Vec3 ndir = grad_b_w - grad_a_w;
    float nlen = sqrtf(ndir.x * ndir.x + ndir.y * ndir.y + ndir.z * ndir.z);
    if (nlen < 1.0e-6f) {
        ndir = grad_a_w * -1.0f;
        nlen = sqrtf(ndir.x * ndir.x + ndir.y * ndir.y + ndir.z * ndir.z);
    }
    if (nlen < 1.0e-12f) {
        out.normal = math::Vec3{0.0f, 1.0f, 0.0f};
    } else {
        out.normal = ndir * (1.0f / nlen);
    }

    const float sum = phi_a + phi_b;
    out.penetrating = sum < 0.0f;
    out.penetration = sum < 0.0f ? -sum : 0.0f;
    return out;
}

// Broadphase candidate pair referencing device SparseSdfDevice views.
struct SdfContactCandidate {
    uint32_t body_a = 0u;
    uint32_t body_b = 0u;
    uint32_t sdf_index_a = 0u;
    uint32_t sdf_index_b = 0u;
    SdfBodyFrame frame_a{};
    SdfBodyFrame frame_b{};
    math::Vec3 initial_guess_world{};
};

#if defined(__CUDACC__)
__global__ void find_sdf_contact_kernel(
    const SdfContactCandidate* __restrict__ candidates,
    const runtime::sdf::SparseSdfDevice* __restrict__ sdf_views,
    SdfContactResult* __restrict__ results,
    SdfContactParams params,
    uint32_t candidate_count);
#endif

}  // namespace nuka::collision
