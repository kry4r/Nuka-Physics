#pragma once

#include "phi/backend_cuda/solver/pal_ssn/system.cuh"

namespace nuka::phi::pal {
__device__ inline void AddOuter(SymmetricMat3& h, Vec3 j, float scale) {
    h.xx += scale * j.x * j.x;
    h.yy += scale * j.y * j.y;
    h.zz += scale * j.z * j.z;
    h.xy += scale * j.x * j.y;
    h.xz += scale * j.x * j.z;
    h.yz += scale * j.y * j.z;
}

// Accumulate symmetric 3x3 (A, C) and general 3x3 B blocks in (xa, xb) coordinates.
__device__ inline void AccumulateStvkBlocks(Vec3 f0, Vec3 f1, Vec3 normal,
                                            const float stress[3], float w, float mu, float lam,
                                            float barrier, SymmetricMat3& A, SymmetricMat3& C, float B[9]) {
    const float w_a = w * (2.0f * mu + lam), w_m = w * mu, w_l = w * lam;
    const float s0 = w * stress[0], s1 = w * stress[1], s2 = w * stress[2];
    A.xx += s0; A.yy += s0; A.zz += s0;
    C.xx += s2; C.yy += s2; C.zz += s2;
    AddOuter(A, f0, w_a); AddOuter(A, f1, w_m);
    AddOuter(C, f1, w_a); AddOuter(C, f0, w_m);
    B[0] += s1 + w_l * f0.x * f1.x + w_m * f1.x * f0.x;
    B[1] +=      w_l * f0.x * f1.y + w_m * f1.x * f0.y;
    B[2] +=      w_l * f0.x * f1.z + w_m * f1.x * f0.z;
    B[3] +=      w_l * f0.y * f1.x + w_m * f1.y * f0.x;
    B[4] += s1 + w_l * f0.y * f1.y + w_m * f1.y * f0.y;
    B[5] +=      w_l * f0.y * f1.z + w_m * f1.y * f0.z;
    B[6] +=      w_l * f0.z * f1.x + w_m * f1.z * f0.x;
    B[7] +=      w_l * f0.z * f1.y + w_m * f1.z * f0.y;
    B[8] += s1 + w_l * f0.z * f1.z + w_m * f1.z * f0.z;
    if (barrier != 0.0f) {
        const float wb = w * barrier;
        const Vec3 va = f1.Cross(normal), vb = normal.Cross(f0);
        AddOuter(A, va, wb);
        AddOuter(C, vb, wb);
        B[0] += wb * va.x * vb.x; B[1] += wb * va.x * vb.y; B[2] += wb * va.x * vb.z;
        B[3] += wb * va.y * vb.x; B[4] += wb * va.y * vb.y; B[5] += wb * va.y * vb.z;
        B[6] += wb * va.z * vb.x; B[7] += wb * va.z * vb.y; B[8] += wb * va.z * vb.z;
    }
}

// Closed-form 3x3 corner Hessian for StVK triangles in factorized form.
__device__ inline SymmetricMat3 TriangleCorner(const nk::VbdElement& e, Vec3 f0, Vec3 f1, Vec3 normal,
                                               const float stress[3], float barrier, uint32_t local, float scale) {
    const float a = local == 0 ? -(e.rest[0] + e.rest[2]) : e.rest[2 * (local - 1)];
    const float b = local == 0 ? -(e.rest[1] + e.rest[3]) : e.rest[2 * (local - 1) + 1];
    const float w = e.rest[4] * scale;
    const float mu = e.rest[5], lam = e.rest[6];
    const float iso = w * (a * a * stress[0] + 2.0f * a * b * stress[1] + b * b * stress[2]);
    SymmetricMat3 d{iso, iso, iso, 0, 0, 0};
    const float w00 = w * ((2.0f * mu + lam) * a * a + mu * b * b);
    const float w11 = w * ((2.0f * mu + lam) * b * b + mu * a * a);
    const float w01 = w * (lam + mu) * a * b;
    AddOuter(d, f0, w00);
    AddOuter(d, f1, w11);
    if (w01 != 0.0f) {
        d.xx += 2.0f * w01 * f0.x * f1.x;
        d.yy += 2.0f * w01 * f0.y * f1.y;
        d.zz += 2.0f * w01 * f0.z * f1.z;
        d.xy += w01 * (f0.x * f1.y + f1.x * f0.y);
        d.xz += w01 * (f0.x * f1.z + f1.x * f0.z);
        d.yz += w01 * (f0.y * f1.z + f1.y * f0.z);
    }
    if (barrier != 0.0f) AddOuter(d, (f1 * a - f0 * b).Cross(normal), w * barrier);
    return d;
}

__device__ inline StvkForm MakeStvkForm(const nk::VbdElement& e, Vec3 f0, Vec3 f1, Vec3 normal,
                                        const float stress[3], float barrier, float scale) {
    StvkForm f{};
    const float w = e.rest[4] * scale;
    f.f0 = f0;
    f.f1 = f1;
    f.normal = normal;
    for (uint32_t k = 0; k < 4; ++k) f.r[k] = e.rest[k];
    for (uint32_t k = 0; k < 3; ++k) f.s[k] = w * stress[k];
    f.mu2 = w * (2.0f * e.rest[5]);
    f.lam = w * e.rest[6];
    f.wbar = w * barrier;
    return f;
}

// Factorized B^T C B action preserves conditioning along soft out-of-plane buckling modes.
__device__ inline void ApplyStvkForm(const StvkForm& f, Vec3 x1, Vec3 x2, Vec3& o1, Vec3& o2) {
    const Vec3 xa = x1 * f.r[0] + x2 * f.r[2];
    const Vec3 xb = x1 * f.r[1] + x2 * f.r[3];
    const float g00 = Dotf(f.f0, xa), g11 = Dotf(f.f1, xb);
    const float g01 = 0.5f * (Dotf(f.f0, xb) + Dotf(f.f1, xa));
    const float trc = f.lam * (g00 + g11);
    const float s0 = fmaf(f.mu2, g00, trc), s1 = fmaf(f.mu2, g11, trc), s2 = f.mu2 * g01;
    Vec3 va = f.f0 * s0 + f.f1 * s2 + xa * f.s[0] + xb * f.s[1];
    Vec3 vb = f.f1 * s1 + f.f0 * s2 + xa * f.s[1] + xb * f.s[2];
    if (f.wbar != 0.0f) {
        const float ws = f.wbar * Dotf(f.normal, xa.Cross(f.f1) + f.f0.Cross(xb));
        va += f.f1.Cross(f.normal) * ws;
        vb += f.normal.Cross(f.f0) * ws;
    }
    o1 = va * f.r[0] + vb * f.r[1];
    o2 = va * f.r[2] + vb * f.r[3];
}

static __device__ __noinline__ SymmetricMat3 CornerFallback(const nk::VbdElement& e, const vbd::ElementCurvature& c,
                                                            uint32_t local, float scale) {
    Vec3 x[4]{}, out[4];
    Vec3 columns[3];
    for (uint32_t k = 0; k < 3; ++k) {
        x[local] = {float(k == 0), float(k == 1), float(k == 2)};
        vbd::ElementHessianAction(e, c, x, out);
        columns[k] = out[local] * scale;
    }
    return {columns[0].x, columns[1].y, columns[2].z, columns[0].y, columns[0].z, columns[1].z};
}

__device__ inline SymmetricMat3 Corner(const nk::VbdElement& e, const vbd::ElementCurvature& c,
                                       uint32_t local, float scale) {
    SymmetricMat3 diagonal{};
    if (e.kind != nk::kVbdTriangle && e.kind != nk::kVbdTet && c.wire.angle) {
        AddOuter(diagonal, c.wire.q[local], scale * c.wire.stiffness);
        return diagonal;
    }
    if (e.kind == nk::kVbdSpring) {
        diagonal.xx = diagonal.yy = diagonal.zz = scale * c.wire.stiffness * c.wire.lateral;
        AddOuter(diagonal, c.wire.normal, scale * c.wire.stiffness * (1 - c.wire.lateral));
        return diagonal;
    }
    return CornerFallback(e, c, local, scale);
}

__device__ inline vbd::ElementGeometry Geometry(const System& a, uint32_t env, const nk::VbdElement& e) {
    vbd::ElementGeometry g{};
    const Vec3 first = a.PointAt(a.vertices.Particle(env, e.vertex[0])).u;
    for (uint32_t j = 0; j < nk::VbdElementVertexCount(e.kind); ++j) {
        const auto particle = a.vertices.Particle(env, e.vertex[j]);
        g.start[j] = a.vertices.start[particle];
        g.delta[j] = (a.PointAt(particle).u - first) * a.p.dt;
    }
    return g;
}

__device__ inline const vbd::MembraneStartState* Membrane(const System& a, uint32_t index) {
    return a.vertices.membrane_start ? a.vertices.membrane_start + index : nullptr;
}

__device__ inline bool Stvk(const nk::VbdElement& e) {
    return e.kind == nk::kVbdTriangle && !vbd::NeoHookean(e) && !e.rest[7];
}

__device__ inline vbd::MembraneDifferential Differential(const System& a, uint32_t env, const nk::VbdElement& e,
                                                           const vbd::ElementGeometry& geometry) {
    Vec3 rate[3], tail[3];
    for (uint32_t j = 0; j < 3; ++j) {
        const auto& x = a.PointAt(a.vertices.Particle(env, e.vertex[j]));
        rate[j] = x.u;
        tail[j] = x.tail;
    }
    return {e, geometry.start, rate, tail, a.p.dt};
}

static __device__ __noinline__ void InitElementDamping(const System& a, uint32_t env, uint32_t i) {
    const auto& e = a.vertices.elements[i];
    const auto index = env * a.vertices.layout.elements + i;
    auto& cache = a.s.elements[index];
    const auto* membrane = Membrane(a, index);
    const uint32_t count = nk::VbdElementVertexCount(e.kind);
    vbd::ElementGeometry start{};
    for (uint32_t j = 0; j < count; ++j)
        start.start[j] = a.vertices.start[a.vertices.Particle(env, e.vertex[j])];
    const float t_eff = ElementEffectiveStep(a.vertices, e, env);
    cache.damping = vbd::RayleighCurvature(e, start, membrane);
    cache.scale = a.p.dt * a.p.dt * e.damping / t_eff;
    cache.damp_grad_factor = t_eff / a.p.dt;
    cache.damp_mode = 0;
    if (Stvk(e) && isfinite(cache.damping.tri.barrier)) {
        const float zero_s[3] = {0.0f, 0.0f, 0.0f};
        const StvkForm df = MakeStvkForm(e, cache.damping.tri.f0, cache.damping.tri.f1,
                                         cache.damping.tri.normal, zero_s, cache.damping.tri.barrier, cache.scale);
        cache.damp_hot.stvk = df;
        cache.damp_mode = 2;
        const float dt2 = a.p.dt * a.p.dt;
        a.s.elem_d0[index] = make_float4(df.f0.x, df.f0.y, df.f0.z, cache.scale / dt2);
        a.s.elem_d1[index] = make_float4(df.f1.x, df.f1.y, df.f1.z, df.wbar);
        if (df.wbar != 0.0f) a.s.elem_d2[index] = make_float4(df.normal.x, df.normal.y, df.normal.z, 0.0f);
        for (uint32_t j = 0; j < 3; ++j)
            cache.damp_diagonal[j] = TriangleCorner(e, cache.damping.tri.f0, cache.damping.tri.f1,
                                                    cache.damping.tri.normal, zero_s, cache.damping.tri.barrier, j, cache.scale);
        return;
    }
    if (e.kind == nk::kVbdHinge) {
        const float sc = (cache.damping.wire.angle && cache.damping.wire.stiffness > 0.0f)
            ? sqrtf(cache.damping.wire.stiffness * cache.scale) : 0.0f;
        for (uint32_t j = 0; j < 3; ++j) cache.damp_hot.wire_d[j] = cache.damping.wire.q[j + 1] * sc;
        cache.damp_mode = 1;
    } else if (e.kind == nk::kVbdSpring) {
        SymmetricMat3 spr{};
        if (cache.damping.wire.stiffness > 0.0f)
            AddOuter(spr, cache.damping.wire.normal, cache.damping.wire.stiffness * cache.scale);
        cache.damp_hot.spr = spr;
        cache.damp_mode = 5;
        cache.damp_diagonal[0] = cache.damp_diagonal[1] = spr;
        return;
    }
    for (uint32_t j = 0; j < count; ++j) cache.damp_diagonal[j] = Corner(e, cache.damping, j, cache.scale);
}

static __device__ __noinline__ void LinearizeElementFallback(const System& a, uint32_t env, uint32_t i, bool first) {
    const auto& e = a.vertices.elements[i];
    const auto index = env * a.vertices.layout.elements + i;
    auto& cache = a.s.elements[index];
    auto& elastic = a.s.element_elastic[index];
    const auto geometry = Geometry(a, env, e);
    const auto* membrane = Membrane(a, index);
    const float dt = a.p.dt;
    const uint32_t count = nk::VbdElementVertexCount(e.kind);
    Vec3 damped[4]{};
    if (e.damping > 0) {
        if (first) InitElementDamping(a, env, i);
        Vec3 rates[4];
        for (uint32_t j = 0; j < count; ++j) {
            const auto v = e.vertex[j];
            rates[j] = VertexPhysicalVelocity(a.vertices, env, v, a.PointAt(a.vertices.Particle(env, v)).u);
        }
        vbd::ElementHessianAction(e, cache.damping, rates, damped);
    }
    elastic = vbd::GaussNewtonCurvature(e, geometry, membrane);
    if (Stvk(e)) {
        const auto form = Differential(a, env, e, geometry);
        for (uint32_t j = 0; j < 3; ++j) form.Gradient(e, j, cache.gradient[j]);
    }
    for (uint32_t j = 0; j < count; ++j) {
        Vec3 grad{};
        if (!Stvk(e)) {
            SymmetricMat3 unused{};
            vbd::ElementBlock(e, j, geometry, &grad, &unused, membrane);
        }
        for (uint32_t axis = 0; axis < 3; ++axis) {
            const double el = Stvk(e) ? cache.gradient[j][axis] : (&grad.x)[axis];
            cache.gradient[j][axis] = (el + double((&damped[j].x)[axis]) * e.damping) * dt;
        }
        auto diagonal = Corner(e, elastic, j, dt * dt);
        if (e.damping > 0) vbd::AddTo(diagonal, cache.damp_diagonal[j]);
        cache.diagonal[j] = diagonal;
    }
    a.s.elem_mode[index] = 3;
}

static __device__ __noinline__ void LinearizeStvk(const System& a, uint32_t env, uint32_t i, bool first) {
    const auto& e = a.vertices.elements[i];
    const auto index = env * a.vertices.layout.elements + i;
    auto& cache = a.s.elements[index];
    if (e.damping > 0 && first) InitElementDamping(a, env, i);
    if (e.damping > 0 && cache.damp_mode != 2) {
        LinearizeElementFallback(a, env, i, false);
        return;
    }
    const float dt = a.p.dt;
    Vec3 start[3], rate[3], tail[3];
    for (uint32_t j = 0; j < 3; ++j) {
        const uint32_t pid = a.vertices.Particle(env, e.vertex[j]);
        const auto& x = a.PointAt(pid);
        start[j] = a.vertices.start[pid];
        rate[j] = x.u;
        tail[j] = x.tail;
    }
    const vbd::MembraneDifferential form(e, start, rate, tail, dt);
    cache.stvk_diff = form;
    form.AllGradients(e, cache.gradient);
    if (e.damping > 0) {
        Vec3 pr[3];
        for (uint32_t j = 0; j < 3; ++j) pr[j] = VertexPhysicalVelocity(a.vertices, env, e.vertex[j], rate[j]);
        Vec3 o1, o2;
        ApplyStvkForm(cache.damp_hot.stvk, pr[1] - pr[0], pr[2] - pr[0], o1, o2);
        const Vec3 d[3] = {-o1 - o2, o1, o2};
        const double df = cache.damp_grad_factor;
        for (uint32_t j = 0; j < 3; ++j) {
            cache.gradient[j][0] = cache.gradient[j][0] * dt + double(d[j].x) * df;
            cache.gradient[j][1] = cache.gradient[j][1] * dt + double(d[j].y) * df;
            cache.gradient[j][2] = cache.gradient[j][2] * dt + double(d[j].z) * df;
        }
    } else {
        for (uint32_t j = 0; j < 3; ++j) {
            cache.gradient[j][0] *= dt;
            cache.gradient[j][1] *= dt;
            cache.gradient[j][2] *= dt;
        }
    }
    const Vec3 f0{float(form.f[0][0]), float(form.f[0][1]), float(form.f[0][2])};
    const Vec3 f1{float(form.f[1][0]), float(form.f[1][1]), float(form.f[1][2])};
    const float mu = e.rest[5], lam = e.rest[6];
    const float g00 = float(form.g00), g11 = float(form.g11), g01 = float(form.g01);
    const float trace = g00 + g11;
    float stress[3];
    vbd::PositiveStress(2.0f * mu * g00 + lam * trace, 2.0f * mu * g01, 2.0f * mu * g11 + lam * trace, stress);
    const Vec3 n = f0.Cross(f1);
    const float len = vbd::Norm(n), J = float(form.jacobian);
    const Vec3 normal = len > 0.0f ? n / len : Vec3{};
    const float barrier = (J < 1.0f && J > 0.0f && len > 0.0f) ? mu / (J * J) : 0.0f;
    SymmetricMat3 A{}, C{};
    float B[9]{};
    AccumulateStvkBlocks(f0, f1, normal, stress, e.rest[4] * dt * dt, mu, lam, barrier, A, C, B);
    if (e.damping > 0) {
        const float zero_s[3] = {0.0f, 0.0f, 0.0f};
        const auto& dt_tri = cache.damping.tri;
        AccumulateStvkBlocks(dt_tri.f0, dt_tri.f1, dt_tri.normal, zero_s,
                             e.rest[4] * cache.scale, mu, lam, dt_tri.barrier, A, C, B);
    }
    const float r0 = e.rest[0], r1 = e.rest[1], r2 = e.rest[2], r3 = e.rest[3];
    const auto sym_combo = [&](float a, float b) -> SymmetricMat3 {
        const float aa = a * a, ab = a * b, bb = b * b;
        return {aa * A.xx + 2.0f * ab * B[0] + bb * C.xx,
                aa * A.yy + 2.0f * ab * B[4] + bb * C.yy,
                aa * A.zz + 2.0f * ab * B[8] + bb * C.zz,
                aa * A.xy + ab * (B[1] + B[3]) + bb * C.xy,
                aa * A.xz + ab * (B[2] + B[6]) + bb * C.xz,
                aa * A.yz + ab * (B[5] + B[7]) + bb * C.yz};
    };
    const SymmetricMat3 k11 = sym_combo(r0, r1);
    const SymmetricMat3 k22 = sym_combo(r2, r3);
    const float a0 = r0 * r2, b0 = r0 * r3, b1 = r1 * r2, c0 = r1 * r3;
    const float k12[9] = {
        a0 * A.xx + (b0 + b1) * B[0] + c0 * C.xx,
        a0 * A.xy + b0 * B[1] + b1 * B[3] + c0 * C.xy,
        a0 * A.xz + b0 * B[2] + b1 * B[6] + c0 * C.xz,
        a0 * A.xy + b0 * B[3] + b1 * B[1] + c0 * C.xy,
        a0 * A.yy + (b0 + b1) * B[4] + c0 * C.yy,
        a0 * A.yz + b0 * B[5] + b1 * B[7] + c0 * C.yz,
        a0 * A.xz + b0 * B[6] + b1 * B[2] + c0 * C.xz,
        a0 * A.yz + b0 * B[7] + b1 * B[5] + c0 * C.yz,
        a0 * A.zz + (b0 + b1) * B[8] + c0 * C.zz};
    cache.diagonal[0] = {k11.xx + k22.xx + 2.0f * k12[0],
                         k11.yy + k22.yy + 2.0f * k12[4],
                         k11.zz + k22.zz + 2.0f * k12[8],
                         k11.xy + k22.xy + k12[1] + k12[3],
                         k11.xz + k22.xz + k12[2] + k12[6],
                         k11.yz + k22.yz + k12[5] + k12[7]};
    cache.diagonal[1] = k11;
    cache.diagonal[2] = k22;
    a.s.elem_v[index] = make_uint2(uint32_t(e.vertex[0]) | (uint32_t(e.vertex[1]) << 16), uint32_t(e.vertex[2]));
    a.s.elem_mode[index] = 2;
    a.s.elem_f0[index] = make_float4(k11.xx, k11.yy, k11.zz, k11.xy);
    a.s.elem_f1[index] = make_float4(k11.xz, k11.yz, k22.xx, k22.yy);
    a.s.elem_f2[index] = make_float4(k22.zz, k22.xy, k22.xz, k22.yz);
    a.s.elem_f3[index] = make_float4(k12[0], k12[1], k12[2], k12[3]);
    a.s.elem_f4[index] = make_float4(k12[4], k12[5], k12[6], k12[7]);
    a.s.elem_d0[index] = make_float4(k12[8], 0.0f, 0.0f, 0.0f);
}

static __device__ __noinline__ void LinearizeHinge(const System& a, uint32_t env, uint32_t i, bool first) {
    const auto& e = a.vertices.elements[i];
    const auto index = env * a.vertices.layout.elements + i;
    auto& cache = a.s.elements[index];
    if (e.damping > 0 && first) InitElementDamping(a, env, i);
    const float dt = a.p.dt;
    Vec3 x[4], u[4];
    const uint32_t p0 = a.vertices.Particle(env, e.vertex[0]);
    const Vec3 s0 = a.vertices.start[p0];
    u[0] = a.PointAt(p0).u;
    x[0] = {};
    for (uint32_t j = 1; j < 4; ++j) {
        const uint32_t pid = a.vertices.Particle(env, e.vertex[j]);
        u[j] = a.PointAt(pid).u;
        x[j] = (a.vertices.start[pid] - s0) + (u[j] - u[0]) * dt;
    }
    Vec3 q[4]{};
    float theta = 0.0f;
    const bool ok = vbd::HingeAngleGradient(x, q, &theta);
    const float k = ok ? 2.0f * e.rest[1] : 0.0f;
    const float torque = ok ? k * (theta - e.rest[0]) * dt : 0.0f;
    const float sc_e = k > 0.0f ? sqrtf(k) * dt : 0.0f;
    const float k_dt2 = k * dt * dt;
    Vec3 d[4]{};
    double df = 0.0;
    if (e.damping > 0) {
        Vec3 pr[4];
        for (uint32_t j = 0; j < 4; ++j) pr[j] = VertexPhysicalVelocity(a.vertices, env, e.vertex[j], u[j]);
        const Vec3* wd = cache.damp_hot.wire_d;
        const float sd = Dotf(wd[0], pr[1] - pr[0]) + Dotf(wd[1], pr[2] - pr[0]) + Dotf(wd[2], pr[3] - pr[0]);
        d[1] = wd[0] * sd; d[2] = wd[1] * sd; d[3] = wd[2] * sd; d[0] = -d[1] - d[2] - d[3];
        df = cache.damp_grad_factor;
    }
    for (uint32_t j = 0; j < 4; ++j) {
        cache.gradient[j][0] = double(q[j].x) * torque + double(d[j].x) * df;
        cache.gradient[j][1] = double(q[j].y) * torque + double(d[j].y) * df;
        cache.gradient[j][2] = double(q[j].z) * torque + double(d[j].z) * df;
        SymmetricMat3 diag{};
        if (k_dt2 > 0.0f) AddOuter(diag, q[j], k_dt2);
        if (e.damping > 0) vbd::AddTo(diag, cache.damp_diagonal[j]);
        cache.diagonal[j] = diag;
    }
    // Cache the scaled hinge frame for fast line-search energy changes.
    HingeDiff hd{};
    const float edge_sq = x[1].LengthSq();
    if (edge_sq > 0.0f && edge_sq <= FLT_MAX) {
        float sc;
        if (edge_sq > 1.e-30f && edge_sq < 1.e30f) {
            sc = rsqrtf(edge_sq);
        } else {
            int exponent = 0;
            frexpf(sqrtf(edge_sq), &exponent);
            sc = ldexpf(1.0f, -exponent);
        }
        const Vec3 he = x[1] * sc, ha = x[2] * sc, hb = x[3] * sc;
        const Vec3 m1 = he.Cross(ha), m2 = hb.Cross(he);
        const Vec3 hp = m1.Cross(m2);
        const float hlen = sqrtf(he.LengthSq());
        const float ht = hp.Dot(he), hc = m1.Dot(m2);
        const bool had = m1.LengthSq() > 0.0f && m2.LengthSq() > 0.0f;
        hd = {he, ha, hb, m1, m2, hp, sc, hlen, ht, hc, had ? atan2f(ht, hc * hlen) : 0.0f, had, true};
    }
    cache.hinge_diff = hd;
    a.s.elem_v[index] = make_uint2(uint32_t(e.vertex[0]) | (uint32_t(e.vertex[1]) << 16),
                                   uint32_t(e.vertex[2]) | (uint32_t(e.vertex[3]) << 16));
    if (e.damping > 0) {
        const Vec3 q1 = q[1] * sc_e, q2 = q[2] * sc_e, q3 = q[3] * sc_e;
        const Vec3 d1 = cache.damp_hot.wire_d[0], d2 = cache.damp_hot.wire_d[1], d3 = cache.damp_hot.wire_d[2];
        a.s.elem_mode[index] = 4;
        a.s.elem_f0[index] = make_float4(q1.x, q1.y, q1.z, q2.x);
        a.s.elem_f1[index] = make_float4(q2.y, q2.z, q3.x, q3.y);
        a.s.elem_f2[index] = make_float4(q3.z, d1.x, d1.y, d1.z);
        a.s.elem_f3[index] = make_float4(d2.x, d2.y, d2.z, d3.x);
        a.s.elem_f4[index] = make_float4(d3.y, d3.z, 0.0f, 0.0f);
    } else if (sc_e > 0.0f) {
        const Vec3 q1 = q[1] * sc_e, q2 = q[2] * sc_e, q3 = q[3] * sc_e;
        a.s.elem_mode[index] = 1;
        a.s.elem_f0[index] = make_float4(q1.x, q1.y, q1.z, q2.x);
        a.s.elem_f1[index] = make_float4(q2.y, q2.z, q3.x, q3.y);
        a.s.elem_f2[index] = make_float4(q3.z, 0.0f, 0.0f, 0.0f);
    } else {
        a.s.elem_mode[index] = 0;
    }
}

static __device__ __noinline__ void LinearizeSpring(const System& a, uint32_t env, uint32_t i, bool first) {
    const auto& e = a.vertices.elements[i];
    const auto index = env * a.vertices.layout.elements + i;
    auto& cache = a.s.elements[index];
    if (e.damping > 0 && first) InitElementDamping(a, env, i);
    const float dt = a.p.dt;
    const uint32_t p0 = a.vertices.Particle(env, e.vertex[0]);
    const uint32_t p1 = a.vertices.Particle(env, e.vertex[1]);
    const Vec3 u0 = a.PointAt(p0).u, u1 = a.PointAt(p1).u;
    const Vec3 d = (a.vertices.start[p1] - a.vertices.start[p0]) + (u1 - u0) * dt;
    const float len = vbd::Norm(d);
    Vec3 g1{};
    SymmetricMat3 k11{};
    if (len > 0.0f) {
        const Vec3 n = d / len;
        const float k = e.rest[1];
        g1 = n * (k * (len - e.rest[0]) * dt);
        const float lat = fmaxf(0.0f, 1.0f - e.rest[0] / len);
        const float kw = k * dt * dt;
        k11 = {kw * lat, kw * lat, kw * lat, 0, 0, 0};
        AddOuter(k11, n, kw * (1.0f - lat));
    }
    Vec3 dg{};
    double df = 0.0;
    if (e.damping > 0) {
        const Vec3 r0 = VertexPhysicalVelocity(a.vertices, env, e.vertex[0], u0);
        const Vec3 r1 = VertexPhysicalVelocity(a.vertices, env, e.vertex[1], u1);
        dg = cache.damp_hot.spr.Multiply(r1 - r0);
        df = cache.damp_grad_factor;
        vbd::AddTo(k11, cache.damp_hot.spr);
    }
    cache.gradient[1][0] = double(g1.x) + double(dg.x) * df;
    cache.gradient[1][1] = double(g1.y) + double(dg.y) * df;
    cache.gradient[1][2] = double(g1.z) + double(dg.z) * df;
    cache.gradient[0][0] = -cache.gradient[1][0];
    cache.gradient[0][1] = -cache.gradient[1][1];
    cache.gradient[0][2] = -cache.gradient[1][2];
    cache.diagonal[0] = cache.diagonal[1] = k11;
    a.s.elem_v[index] = make_uint2(uint32_t(e.vertex[0]) | (uint32_t(e.vertex[1]) << 16), 0u);
    a.s.elem_mode[index] = 5;
    a.s.elem_f0[index] = make_float4(k11.xx, k11.yy, k11.zz, k11.xy);
    a.s.elem_f1[index] = make_float4(k11.xz, k11.yz, 0.0f, 0.0f);
}

__device__ inline void LinearizeElement(const System& a, uint32_t env, uint32_t i, bool first) {
    const auto& e = a.vertices.elements[i];
    if (a.vertices.layout.vertices <= 65535u) {
        if (Stvk(e)) { LinearizeStvk(a, env, i, first); return; }
        if (e.kind == nk::kVbdHinge) { LinearizeHinge(a, env, i, first); return; }
        if (e.kind == nk::kVbdSpring) { LinearizeSpring(a, env, i, first); return; }
    }
    LinearizeElementFallback(a, env, i, first);
}

static __device__ __noinline__ void ElementProductFallback(const System& a, uint32_t env, uint32_t i, bool true_residual) {
    const auto& e = a.vertices.elements[i];
    const uint32_t count = nk::VbdElementVertexCount(e.kind);
    const auto index = env * a.vertices.layout.elements + i;
    Vec3 p[4], out[4];
    for (uint32_t j = 0; j < count; ++j) {
        const auto& x = a.PointAt(a.vertices.Particle(env, e.vertex[j]));
        p[j] = true_residual ? x.step : x.d;
    }
    vbd::ElementHessianAction(e, a.s.element_elastic[index], p, out);
    auto& act = a.ElemActionAt(env, i);
    const float dt2 = a.p.dt * a.p.dt;
    if (e.damping > 0) {
        const auto& cold = a.s.elements[index];
        Vec3 damping[4]{};
        vbd::ElementHessianAction(e, cold.damping, p, damping);
        for (uint32_t j = 0; j < count; ++j) act.v[j] = out[j] * dt2 + damping[j] * cold.scale;
    } else {
        for (uint32_t j = 0; j < count; ++j) act.v[j] = out[j] * dt2;
    }
}

__device__ inline void ElementProduct(const System& a, uint32_t env, uint32_t i, bool true_residual) {
    const auto index = env * a.vertices.layout.elements + i;
    const uint8_t mode = __ldg(a.s.elem_mode + index);
    if (mode == 3) {
        ElementProductFallback(a, env, i, true_residual);
        return;
    }
    auto& act = a.ElemActionAt(env, i);
    if (mode == 0) {
        act.v[0] = act.v[1] = act.v[2] = act.v[3] = {};
        return;
    }
    const uint2 pv = __ldg(a.s.elem_v + index);
    const uint32_t base_p = env * a.vertices.layout.particles_per_env + a.vertices.layout.begin;
    auto vec = [&](uint32_t v) {
        const auto& x = a.PointAt(base_p + v);
        return true_residual ? x.step : x.d;
    };
    const Vec3 p0 = vec(pv.x & 0xFFFFu), p1 = vec(pv.x >> 16);
    if (mode == 5) {
        const float4 f0 = __ldg(a.s.elem_f0 + index);
        const float4 f1 = __ldg(a.s.elem_f1 + index);
        const SymmetricMat3 spr{f0.x, f0.y, f0.z, f0.w, f1.x, f1.y};
        const Vec3 o1 = spr.Multiply(p1 - p0);
        act.v[0] = -o1;
        act.v[1] = o1;
        return;
    }
    const Vec3 p2 = vec(pv.y & 0xFFFFu);
    const Vec3 x1 = p1 - p0, x2 = p2 - p0;
    if (mode == 2) {
        const float4 f0 = __ldg(a.s.elem_f0 + index);
        const float4 f1 = __ldg(a.s.elem_f1 + index);
        const float4 f2 = __ldg(a.s.elem_f2 + index);
        const float4 f3 = __ldg(a.s.elem_f3 + index);
        const float4 f4 = __ldg(a.s.elem_f4 + index);
        const float k22_8 = __ldg(&a.s.elem_d0[index].x);
        const SymmetricMat3 k11{f0.x, f0.y, f0.z, f0.w, f1.x, f1.y};
        const SymmetricMat3 k22{f1.z, f1.w, f2.x, f2.y, f2.z, f2.w};
        const Vec3 o1{
            fmaf(f3.x, x2.x, fmaf(f3.y, x2.y, fmaf(f3.z, x2.z, fmaf(k11.xx, x1.x, fmaf(k11.xy, x1.y, k11.xz * x1.z))))),
            fmaf(f3.w, x2.x, fmaf(f4.x, x2.y, fmaf(f4.y, x2.z, fmaf(k11.xy, x1.x, fmaf(k11.yy, x1.y, k11.yz * x1.z))))),
            fmaf(f4.z, x2.x, fmaf(f4.w, x2.y, fmaf(k22_8, x2.z, fmaf(k11.xz, x1.x, fmaf(k11.yz, x1.y, k11.zz * x1.z)))))};
        const Vec3 o2{
            fmaf(f3.x, x1.x, fmaf(f3.w, x1.y, fmaf(f4.z, x1.z, fmaf(k22.xx, x2.x, fmaf(k22.xy, x2.y, k22.xz * x2.z))))),
            fmaf(f3.y, x1.x, fmaf(f4.x, x1.y, fmaf(f4.w, x1.z, fmaf(k22.xy, x2.x, fmaf(k22.yy, x2.y, k22.yz * x2.z))))),
            fmaf(f3.z, x1.x, fmaf(f4.y, x1.y, fmaf(k22_8, x1.z, fmaf(k22.xz, x2.x, fmaf(k22.yz, x2.y, k22.zz * x2.z)))))};
        act.v[0] = -o1 - o2;
        act.v[1] = o1;
        act.v[2] = o2;
        return;
    }
    const Vec3 x3 = vec(pv.y >> 16) - p0;
    const float4 f0 = __ldg(a.s.elem_f0 + index);
    const float4 f1 = __ldg(a.s.elem_f1 + index);
    const float4 f2 = __ldg(a.s.elem_f2 + index);
    const Vec3 q1{f0.x, f0.y, f0.z}, q2{f0.w, f1.x, f1.y}, q3{f1.z, f1.w, f2.x};
    const float se = Dotf(q1, x1) + Dotf(q2, x2) + Dotf(q3, x3);
    if (mode == 1) {
        const Vec3 a1 = q1 * se, a2 = q2 * se, a3 = q3 * se;
        act.v[0] = -a1 - a2 - a3;
        act.v[1] = a1;
        act.v[2] = a2;
        act.v[3] = a3;
        return;
    }
    const float4 f3 = __ldg(a.s.elem_f3 + index);
    const float4 f4 = __ldg(a.s.elem_f4 + index);
    const Vec3 d1{f2.y, f2.z, f2.w}, d2{f3.x, f3.y, f3.z}, d3{f3.w, f4.x, f4.y};
    const float sd = Dotf(d1, x1) + Dotf(d2, x2) + Dotf(d3, x3);
    const Vec3 a1 = q1 * se + d1 * sd;
    const Vec3 a2 = q2 * se + d2 * sd;
    const Vec3 a3 = q3 * se + d3 * sd;
    act.v[0] = -a1 - a2 - a3;
    act.v[1] = a1;
    act.v[2] = a2;
    act.v[3] = a3;
}

static __device__ __noinline__ double ElementChangeStvk(const System& a, uint32_t env, uint32_t i, float scale) {
    const auto& e = a.vertices.elements[i];
    const uint32_t index = env * a.vertices.layout.elements + i;
    const auto& cache = a.s.elements[index];
    Vec3 step[3];
    for (uint32_t j = 0; j < 3; ++j)
        step[j] = a.PointAt(a.vertices.Particle(env, e.vertex[j])).step;
    double change = cache.stvk_diff.Change(e, step, double(a.p.dt) * scale);
    if (e.damping > 0) {
        const float t = ElementEffectiveStep(a.vertices, e, env);
        Vec3 pr[3];
        for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t pid = a.vertices.Particle(env, e.vertex[j]);
            pr[j] = VertexPhysicalVelocity(a.vertices, env, e.vertex[j], a.PointAt(pid).u) +
                    step[j] * (0.5f * a.p.dt * scale / t);
        }
        if (cache.damp_mode == 2) {
            Vec3 o1, o2;
            ApplyStvkForm(cache.damp_hot.stvk, pr[1] - pr[0], pr[2] - pr[0], o1, o2);
            const double damp = Dot(o1, step[1] - step[0]) + Dot(o2, step[2] - step[0]);
            change += double(scale) * double(cache.damp_grad_factor) * damp;
        } else {
            Vec3 act[4];
            vbd::ElementHessianAction(e, cache.damping, pr, act);
            double damp = 0.0;
            for (uint32_t j = 0; j < 3; ++j) damp += Dot(act[j], step[j]);
            change += double(e.damping) * double(a.p.dt) * double(scale) * damp;
        }
    }
    return change;
}

static __device__ __noinline__ double ElementChangeHinge(const System& a, uint32_t env, uint32_t i, float scale) {
    const auto& e = a.vertices.elements[i];
    const uint32_t index = env * a.vertices.layout.elements + i;
    const auto& cache = a.s.elements[index];
    const auto& hd = cache.hinge_diff;
    Vec3 step[4];
    for (uint32_t j = 0; j < 4; ++j)
        step[j] = a.PointAt(a.vertices.Particle(env, e.vertex[j])).step;
    double change = 0.0;
    if (hd.valid) {
        const float mscale = a.p.dt * scale * hd.scale;
        const Vec3 de = (step[1] - step[0]) * mscale;
        const Vec3 da = (step[2] - step[0]) * mscale;
        const Vec3 db = (step[3] - step[0]) * mscale;
        const Vec3 dm1 = de.Cross(hd.a) + hd.e.Cross(da) + de.Cross(da);
        const Vec3 dm2 = db.Cross(hd.e) + hd.b.Cross(de) + db.Cross(de);
        const Vec3 n1 = hd.m1 + dm1, n2 = hd.m2 + dm2, moved = hd.e + de;
        const float moved_sq = moved.LengthSq();
        const bool has = moved_sq > 0.0f && n1.LengthSq() > 0.0f && n2.LengthSq() > 0.0f;
        float after = 0.0f, turn = 0.0f;
        if (has) {
            const Vec3 dp = dm1.Cross(hd.m2) + hd.m1.Cross(dm2) + dm1.Cross(dm2);
            const float dt_h = dp.Dot(hd.e) + hd.p.Dot(de) + dp.Dot(de);
            const float dc_h = dm1.Dot(hd.m2) + hd.m1.Dot(dm2) + dm1.Dot(dm2);
            const float moved_len = sqrtf(moved_sq);
            if (!hd.had) {
                after = atan2f(hd.t + dt_h, (hd.c + dc_h) * moved_len);
            } else {
                const float dl = (2.0f * hd.e.Dot(de) + de.Dot(de)) / (moved_len + hd.length);
                turn = atan2f(dt_h * (hd.c * hd.length) - hd.t * (dc_h * hd.length + hd.c * dl + dc_h * dl),
                              (hd.c + dc_h) * moved_len * (hd.c * hd.length) + (hd.t + dt_h) * hd.t);
                const float pi = 3.14159265358979323846f, sum = hd.before + turn;
                after = sum > pi ? sum - 2.0f * pi : sum <= -pi ? sum + 2.0f * pi : sum;
            }
        }
        const double k = e.rest[1], rest = e.rest[0];
        if (hd.had && has && after == hd.before + turn)
            change = k * double(turn) * (double(turn) + 2.0 * (double(hd.before) - rest));
        else
            change = (has ? k * (double(after) - rest) * (double(after) - rest) : 0.0) -
                     (hd.had ? k * (double(hd.before) - rest) * (double(hd.before) - rest) : 0.0);
    }
    if (e.damping > 0) {
        const float t = ElementEffectiveStep(a.vertices, e, env);
        Vec3 pr[4];
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t pid = a.vertices.Particle(env, e.vertex[j]);
            pr[j] = VertexPhysicalVelocity(a.vertices, env, e.vertex[j], a.PointAt(pid).u) +
                    step[j] * (0.5f * a.p.dt * scale / t);
        }
        const Vec3* wd = cache.damp_hot.wire_d;
        const float sr = Dotf(wd[0], pr[1] - pr[0]) + Dotf(wd[1], pr[2] - pr[0]) + Dotf(wd[2], pr[3] - pr[0]);
        const float ss = Dotf(wd[0], step[1] - step[0]) + Dotf(wd[1], step[2] - step[0]) + Dotf(wd[2], step[3] - step[0]);
        change += double(scale) * double(cache.damp_grad_factor) * double(sr) * double(ss);
    }
    return change;
}

static __device__ __noinline__ double ElementChangeFallback(const System& a, uint32_t env, uint32_t i, float scale) {
    const auto& e = a.vertices.elements[i];
    const uint32_t index = env * a.vertices.layout.elements + i;
    const auto& cache = a.s.elements[index];
    Vec3 move[4], rates[4], step[4];
    const uint32_t count = nk::VbdElementVertexCount(e.kind);
    const float t = e.damping > 0 ? ElementEffectiveStep(a.vertices, e, env) : a.p.dt;
    for (uint32_t j = 0; j < count; ++j) {
        const auto v = e.vertex[j];
        const auto& x = a.PointAt(a.vertices.Particle(env, v));
        step[j] = x.step;
        move[j] = x.step * (a.p.dt * scale);
        if (e.damping > 0) rates[j] = VertexPhysicalVelocity(a.vertices, env, v, x.u) + move[j] * (0.5f / t);
    }
    const auto geometry = Geometry(a, env, e);
    double change = vbd::ElementMovesEnergyChange(e, geometry, move, Membrane(a, index));
    if (e.damping > 0) {
        if (cache.damp_mode == 5) {
            const Vec3 o1 = cache.damp_hot.spr.Multiply(rates[1] - rates[0]);
            change += double(scale) * double(cache.damp_grad_factor) * Dot(o1, step[1] - step[0]);
        } else {
            Vec3 act[4];
            vbd::ElementHessianAction(e, cache.damping, rates, act);
            double damp = 0.0;
            for (uint32_t j = 0; j < count; ++j) damp += Dot(act[j], step[j]);
            change += double(e.damping) * double(a.p.dt) * double(scale) * damp;
        }
    }
    return change;
}

__device__ inline double ElementChange(const System& a, uint32_t env, uint32_t i, float scale) {
    const auto& e = a.vertices.elements[i];
    if (Stvk(e)) return ElementChangeStvk(a, env, i, scale);
    if (e.kind == nk::kVbdHinge) return ElementChangeHinge(a, env, i, scale);
    return ElementChangeFallback(a, env, i, scale);
}

__device__ inline SymmetricMat3 PointBlock(const System& a, const Term& t, const Head& h, uint32_t axes) {
    SymmetricMat3 result{};
    const auto& c = h.curvature;
    if (axes == 3) {
        const Vec3 x{t.j[0].x, t.j[1].x, t.j[2].x};
        const Vec3 y{t.j[0].y, t.j[1].y, t.j[2].y};
        const Vec3 z{t.j[0].z, t.j[1].z, t.j[2].z};
        const Vec3 cx = c.Multiply(x), cy = c.Multiply(y), cz = c.Multiply(z);
        return {x.Dot(cx), y.Dot(cy), z.Dot(cz), y.Dot(cx), z.Dot(cx), z.Dot(cy)};
    }
    AddOuter(result, t.j[0], c.xx);
    if (axes == kAxes) {
        const auto& st = a.s.stress[h.slot];
        Vec3 radial{};
        for (uint32_t i = 0; i < kDev; ++i) {
            const auto j = StressColumn(t.j[0], i + 1);
            AddOuter(result, j, st.shear);
            radial += j * st.radial[i];
        }
        AddOuter(result, radial, -st.shear);
    }
    return result;
}

static __device__ __noinline__ void PointDiagonal(const System& a, uint32_t env, uint32_t id, bool base) {
    const auto& s = a.s;
    auto& x = a.PointAt(id);
    SymmetricMat3 d{x.mass, x.mass, x.mass, 0, 0, 0};
    const auto vertex = a.Vertex(env, id);
    if (!a.position && vertex != ~0u) {
        const auto& b = a.vertices;
        for (uint32_t i = b.offsets[vertex]; i < b.offsets[vertex + 1]; ++i) {
            const auto packed = b.incidence[i];
            const auto& element = s.elements[env * b.layout.elements + nk::VbdIncidenceElement(packed)];
            vbd::AddTo(d, element.diagonal[nk::VbdIncidenceLocal(packed)]);
        }
    }
    const uint32_t owner = a.OwnerId(id);
    uint32_t end = s.offsets[owner];
    for (uint32_t i = s.offsets[owner]; i < s.offsets[owner + 1]; ++i) {
        if (!base && !(s.live[i] & kCurved)) continue;
        const auto& t = s.terms[s.reverse[i]];
        const auto& h = s.heads[t.head];
        if (!a.Enabled(h) || (!base && !(h.hflags & kHeadCurved))) continue;
        if (!base) s.effective[end++] = s.reverse[i];
        if (!base) vbd::AddTo(d, PointBlock(a, t, h, a.Axes(h)));
        else if (a.Axes(h) == kAxes) {
            for (uint32_t k = 0; k < kAxes; ++k) {
                const float r = a.rows[h.slot + k].compliance_alpha;
                if (r > 0 && r < FLT_MAX) AddOuter(d, StressColumn(t.j[0], k), 1 / r);
            }
        }
    }
    if (!base) s.end[owner] = end;
    if (!vbd::Invert(d, 0, &x.inverse)) a.Fail(env, owner, nk::BlockSolveFailure::Factorization);
}

__device__ inline Vec3 PointGather(const System& a, uint32_t env, uint32_t id, bool gradient, bool truth) {
    const auto& s = a.s;
    const auto& x = a.PointAt(id);
    const uint32_t owner = a.OwnerId(id);
    const auto vertex = a.Vertex(env, id);
    if (!gradient) {
        Vec3 g = (truth ? x.step : x.d) * x.mass;
        const uint32_t begin = __ldg(s.offsets + owner), end = __ldg(s.end + owner);
        for (uint32_t i = begin; i < end; ++i) {
            const auto& t = s.terms[s.effective[i]];
            const auto& h = s.heads[t.head];
            if (!a.Enabled(h)) continue;
            g += PointTransposeHead(a, t, h, false);
        }
        if (!a.position && vertex != ~0u) {
            const auto& b = a.vertices;
            const uint32_t ib = __ldg(b.offsets + vertex), ie = __ldg(b.offsets + vertex + 1);
            for (uint32_t i = ib; i < ie; ++i) {
                const auto packed = __ldg(b.incidence + i);
                g += a.ElemActionAt(env, nk::VbdIncidenceElement(packed)).v[nk::VbdIncidenceLocal(packed)];
            }
        }
        return g;
    }
    double gx = (double(x.free.x) - x.u.x - x.tail.x) * x.mass;
    double gy = (double(x.free.y) - x.u.y - x.tail.y) * x.mass;
    double gz = (double(x.free.z) - x.u.z - x.tail.z) * x.mass;
    const uint32_t end = s.offsets[owner + 1];
    for (uint32_t i = s.offsets[owner]; i < end; ++i) {
        if (!(s.live[i] & kForce)) continue;
        const auto& t = s.terms[s.reverse[i]];
        const auto& h = s.heads[t.head];
        if (!a.Enabled(h)) continue;
        if (a.Axes(h) == 3) {
            for (uint32_t k = 0; k < 3; ++k) {
                gx += double(t.j[k].x) * h.impulse[k];
                gy += double(t.j[k].y) * h.impulse[k];
                gz += double(t.j[k].z) * h.impulse[k];
            }
            continue;
        }
        const auto force = PointTransposeHead(a, t, h, true);
        gx += force.x;
        gy += force.y;
        gz += force.z;
    }
    if (!a.position && vertex != ~0u) {
        const auto& b = a.vertices;
        for (uint32_t i = b.offsets[vertex]; i < b.offsets[vertex + 1]; ++i) {
            const auto packed = b.incidence[i];
            const auto& element = s.elements[env * b.layout.elements + nk::VbdIncidenceElement(packed)];
            const auto j = nk::VbdIncidenceLocal(packed);
            gx -= element.gradient[j][0];
            gy -= element.gradient[j][1];
            gz -= element.gradient[j][2];
        }
    }
    return {float(gx), float(gy), float(gz)};
}
}  // namespace nuka::phi::pal
