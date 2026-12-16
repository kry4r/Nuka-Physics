#pragma once

#include "phi/backend_cuda/ops/pal_ssn_system.cuh"

namespace nuka::phi::pal {
__device__ inline void AddOuter(SymmetricMat3& h, Vec3 j, float scale) {
    h.xx += scale * j.x * j.x;
    h.yy += scale * j.y * j.y;
    h.zz += scale * j.z * j.z;
    h.xy += scale * j.x * j.y;
    h.xz += scale * j.x * j.z;
    h.yz += scale * j.y * j.z;
}

static __device__ __noinline__ SymmetricMat3 Corner(const nk::VbdElement& e, const vbd::ElementCurvature& c,
                                            uint32_t local, float scale) {
    SymmetricMat3 diagonal{};
    if (c.angle) {
        AddOuter(diagonal, c.q[local], scale * c.stiffness);
        return diagonal;
    }
    if (e.kind == nk::kVbdSpring) {
        diagonal.xx = diagonal.yy = diagonal.zz = scale * c.stiffness * c.lateral;
        AddOuter(diagonal, c.normal, scale * c.stiffness * (1 - c.lateral));
        return diagonal;
    }
    Vec3 x[4]{}, out[4];
    Vec3 columns[3];
    for (uint32_t k = 0; k < 3; ++k) {
        x[local] = {float(k == 0), float(k == 1), float(k == 2)};
        vbd::ElementHessianAction(e, c, x, out);
        columns[k] = out[local] * scale;
    }
    return {columns[0].x, columns[1].y, columns[2].z, columns[0].y, columns[0].z, columns[1].z};
}

__device__ inline vbd::ElementGeometry Geometry(const System& a, uint32_t env, const nk::VbdElement& e) {
    vbd::ElementGeometry g{};
    const Vec3 first = a.s.points[a.vertices.Particle(env, e.vertex[0])].u;
    for (uint32_t j = 0; j < nk::VbdElementVertexCount(e.kind); ++j) {
        const auto particle = a.vertices.Particle(env, e.vertex[j]);
        g.start[j] = a.vertices.start[particle];
        g.delta[j] = (a.s.points[particle].u - first) * a.p.dt;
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
        const auto& x = a.s.points[a.vertices.Particle(env, e.vertex[j])];
        rate[j] = x.u;
        tail[j] = x.tail;
    }
    return {e, geometry.start, rate, tail, a.p.dt};
}

static __device__ __noinline__ void LinearizeElement(const System& a, uint32_t env, uint32_t i, bool first) {
    const auto& e = a.vertices.elements[i];
    const auto index = env * a.vertices.layout.elements + i;
    auto& cache = a.s.elements[index];
    const auto geometry = Geometry(a, env, e);
    const auto* membrane = Membrane(a, index);
    const float dt = a.p.dt;
    const uint32_t count = nk::VbdElementVertexCount(e.kind);
    Vec3 damped[4]{};
    if (e.damping > 0) {
        if (first) {
            auto start = geometry;
            for (uint32_t j = 0; j < count; ++j) start.delta[j] = {};
            cache.damping = vbd::RayleighCurvature(e, start, membrane);
            cache.scale = dt * dt * e.damping / ElementEffectiveStep(a.vertices, e, env);
        }
        Vec3 rates[4];
        for (uint32_t j = 0; j < count; ++j) {
            const auto v = e.vertex[j];
            const auto& x = a.s.points[a.vertices.Particle(env, v)];
            rates[j] = VertexPhysicalVelocity(a.vertices, env, v, x.u);
        }
        vbd::ElementHessianAction(e, cache.damping, rates, damped);
    }
    cache.elastic = vbd::GaussNewtonCurvature(e, geometry, membrane);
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
            const double elastic = Stvk(e) ? cache.gradient[j][axis] : (&grad.x)[axis];
            cache.gradient[j][axis] = (elastic + double((&damped[j].x)[axis]) * e.damping) * dt;
        }
        auto diagonal = Corner(e, cache.elastic, j, dt * dt);
        if (e.damping > 0) vbd::AddTo(diagonal, Corner(e, cache.damping, j, cache.scale));
        cache.diagonal[j] = diagonal;
    }
}

static __device__ __noinline__ void ElementProduct(const System& a, uint32_t env, uint32_t i, bool true_residual) {
    const auto& e = a.vertices.elements[i];
    const uint32_t count = nk::VbdElementVertexCount(e.kind);
    auto& cache = a.s.elements[env * a.vertices.layout.elements + i];
    Vec3 p[4], out[4], damping[4]{};
    for (uint32_t j = 0; j < count; ++j) {
        const auto& x = a.s.points[a.vertices.Particle(env, e.vertex[j])];
        p[j] = true_residual ? x.step : x.d;
    }
    vbd::ElementHessianAction(e, cache.elastic, p, out);
    if (e.damping > 0) vbd::ElementHessianAction(e, cache.damping, p, damping);
    for (uint32_t j = 0; j < count; ++j)
        cache.action[j] = out[j] * (a.p.dt * a.p.dt) + damping[j] * (e.damping > 0 ? cache.scale : 0);
}

static __device__ __noinline__ double ElementChange(const System& a, uint32_t env, uint32_t i, float scale) {
    const auto& e = a.vertices.elements[i];
    const uint32_t index = env * a.vertices.layout.elements + i;
    const auto& cache = a.s.elements[index];
    Vec3 move[4], rates[4], step[4];
    const uint32_t count = nk::VbdElementVertexCount(e.kind);
    float t = e.damping > 0 ? ElementEffectiveStep(a.vertices, e, env) : a.p.dt;
    for (uint32_t j = 0; j < count; ++j) {
        const auto v = e.vertex[j];
        const auto& x = a.s.points[a.vertices.Particle(env, v)];
        step[j] = x.step;
        move[j] = x.step * (a.p.dt * scale);
        if (e.damping > 0) rates[j] = VertexPhysicalVelocity(a.vertices, env, v, x.u) + move[j] * (0.5f / t);
    }
    const auto geometry = Geometry(a, env, e);
    double change = Stvk(e) ? Differential(a, env, e, geometry).Change(e, step, double(a.p.dt) * scale)
                            : vbd::ElementMovesEnergyChange(e, geometry, move, Membrane(a, index));
    if (e.damping > 0) change += double(e.damping) * vbd::ElementForm(e, cache.damping,
        vbd::Vary(e, cache.damping, rates), vbd::Vary(e, cache.damping, move));
    return change;
}

__device__ inline SymmetricMat3 PointBlock(const Term& t, const Head& h, uint32_t axes) {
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
        Vec3 radial{};
        for (uint32_t i = 0; i < kDev; ++i) {
            const auto j = StressColumn(t.j[0], i + 1);
            AddOuter(result, j, h.shear);
            radial += j * h.radial[i];
        }
        AddOuter(result, radial, -h.shear);
    }
    return result;
}

static __device__ __noinline__ void PointDiagonal(const System& a, uint32_t env, uint32_t id, bool base) {
    const auto& s = a.s;
    auto& x = s.points[id];
    SymmetricMat3 d{x.mass, x.mass, x.mass, 0, 0, 0};
    const auto vertex = a.Vertex(id);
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
        if (!a.Enabled(h) || (!base && !h.curved)) continue;
        if (!base) s.effective[end++] = s.reverse[i];
        if (!base) vbd::AddTo(d, PointBlock(t, h, a.Axes(h)));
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

static __device__ __noinline__ Vec3 PointGather(const System& a, uint32_t env, uint32_t id, bool gradient, bool truth) {
    const auto& s = a.s;
    const auto& x = s.points[id];
    Vec3 v = gradient ? x.free - x.u : truth ? x.step : x.d;
    double gx = double(v.x) * x.mass, gy = double(v.y) * x.mass, gz = double(v.z) * x.mass;
    if (gradient) {
        gx = (double(x.free.x) - x.u.x - x.tail.x) * x.mass;
        gy = (double(x.free.y) - x.u.y - x.tail.y) * x.mass;
        gz = (double(x.free.z) - x.u.z - x.tail.z) * x.mass;
    }
    const uint32_t owner = a.OwnerId(id);
    const uint32_t end = gradient ? s.offsets[owner + 1] : s.end[owner];
    for (uint32_t i = s.offsets[owner]; i < end; ++i) {
        if (gradient && !(s.live[i] & kForce)) continue;
        const auto& t = s.terms[(gradient ? s.reverse : s.effective)[i]];
        const auto& h = s.heads[t.head];
        if (!a.Enabled(h)) continue;
        if (gradient && a.Axes(h) == 3) {
            for (uint32_t k = 0; k < 3; ++k) {
                gx += double(t.j[k].x) * h.impulse[k];
                gy += double(t.j[k].y) * h.impulse[k];
                gz += double(t.j[k].z) * h.impulse[k];
            }
            continue;
        }
        const auto force = PointTranspose(t, a.Axes(h), gradient ? h.impulse : h.product);
        gx += force.x;
        gy += force.y;
        gz += force.z;
    }
    const auto vertex = a.Vertex(id);
    if (!a.position && vertex != ~0u) {
        const auto& b = a.vertices;
        for (uint32_t i = b.offsets[vertex]; i < b.offsets[vertex + 1]; ++i) {
            const auto packed = b.incidence[i];
            const auto& element = s.elements[env * b.layout.elements + nk::VbdIncidenceElement(packed)];
            const auto j = nk::VbdIncidenceLocal(packed);
            gx += gradient ? -element.gradient[j][0] : element.action[j].x;
            gy += gradient ? -element.gradient[j][1] : element.action[j].y;
            gz += gradient ? -element.gradient[j][2] : element.action[j].z;
        }
    }
    return {float(gx), float(gy), float(gz)};
}
}  // namespace nuka::phi::pal
