#pragma once
// Gauss-Newton bilinear forms of vertex-block elements and their energy change when every vertex moves;
// vertex_block.hpp holds the single-vertex functions.

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "nk/solve/vertex_block.hpp"
#include "math/spectral3.hpp"

#if defined(__CUDACC__)
#define NUKA_VBD_HD __host__ __device__
#else
#define NUKA_VBD_HD
#endif

namespace nuka::nk::vbd {

struct TetCurvature {
    Vec3 u[3], v[3], f[3];
    SymmetricMat3 scaling;
    float spin[3]{}, shear[3]{};
    bool viscous = false;
};

// The scaling block and the three twist/flip pairs form the complete isotropic 9x9 Hessian.
NUKA_VBD_HD inline TetCurvature TetModes(const VbdElement& e, const TetStrain& t) {
    TetCurvature c;
    const TetRest r(e); const auto svd = math::ProperSvd3(t.f);
    const float l = r.lambda + r.mu, stress = l * t.volume_change - r.mu;
    float q[3];
    for (uint32_t i = 0; i < 3; ++i) {
        c.u[i] = svd.u[i]; c.v[i] = svd.v[i];
        q[i] = svd.sigma[(i + 1) % 3] * svd.sigma[(i + 2) % 3];
        const float other = svd.sigma[2 - i];
        c.spin[i] = fmaxf(r.mu * (1.0f - other) + l * t.volume_change * other, 0.0f);
        c.shear[i] = fmaxf(r.mu - stress * other, 0.0f);
    }
    c.scaling = math::PositivePart3({r.mu + l * q[0] * q[0], r.mu + l * q[1] * q[1],
        r.mu + l * q[2] * q[2], l * q[0] * q[1] + stress * svd.sigma[2],
        l * q[0] * q[2] + stress * svd.sigma[1], l * q[1] * q[2] + stress * svd.sigma[0]});
    return c;
}

// Positive semidefinite part of the symmetric 2x2 stress (s00, s01, s11).
NUKA_VBD_HD inline void PositiveStress(float s00, float s01, float s11, float* out) {
    const float mean = 0.5f * (s00 + s11), half = 0.5f * (s00 - s11);
    const float radius = sqrtf(half * half + s01 * s01);
    const float high = mean + radius, low = mean - radius;
    if (!(low < 0.0f)) {
        out[0] = s00;
        out[1] = s01;
        out[2] = s11;
    } else if (!(high > 0.0f)) {
        out[0] = out[1] = out[2] = 0.0f;
    } else {
        const float scale = high / (high - low);
        out[0] = scale * (s00 - low);
        out[1] = scale * s01;
        out[2] = scale * (s11 - low);
    }
}

struct TriangleCurvature {
    Vec3 f0{}, f1{}, normal{};
    float stress[3] = {};
    float barrier = 0.0f;
    MembraneTangent tangent{};
    bool neo_hookean = false, modal = false;
    Vec3 u0{}, u1{};
    float cosine = 1.0f, sine = 0.0f, twist = 0.0f, flip = 0.0f, out[2] = {};
};

struct WireCurvature {
    Vec3 q[4]{};
    Vec3 t1{}, t2{}, normal{};
    float l1 = 0.0f, l2 = 0.0f, sign = 1.0f;
    float lateral = 0.0f, stiffness = 0.0f;
    bool angle = false;
};

// One element's curvature: Gauss-Newton at current geometry or Rayleigh metric at interval start.
struct ElementCurvature {
    union {
        TetCurvature tet;
        TriangleCurvature tri;
        WireCurvature wire;
    };
    NUKA_VBD_HD ElementCurvature() : wire{} {}
};

// First-order change of an element's strain measures under per-vertex displacements.
struct ElementVariation {
    Vec3 a, b, c;
    float g00 = 0.0f, g11 = 0.0f, g01 = 0.0f, s = 0.0f;
};

// The Neo-Hookean membrane Hessian by its analytic eigensystem (Smith et al. 2019), clamped to PSD.
NUKA_VBD_HD inline void NeoHookeanModes(float mu, float lambda, const TriangleStrain& t, TriangleCurvature* c) {
    const Vec3 n = t.f0.Cross(t.f1);
    const float length = Norm(n), J = 1.0f + t.area_change;
    if (!(length > 0.0f && J > 0.0f)) return;
    const float c00 = t.f0.Dot(t.f0), c01 = t.f0.Dot(t.f1), c11 = t.f1.Dot(t.f1);
    const float half = 0.5f * (c00 - c11);
    const float high = 0.5f * (c00 + c11) + sqrtf(half * half + c01 * c01);
    const float s1 = sqrtf(high), s2 = J / s1, s = (lambda + mu) * t.area_change - mu;
    const float angle = 0.5f * atan2f(c01, half);
    c->cosine = cosf(angle);
    c->sine = sinf(angle);
    c->u0 = (t.f0 * c->cosine + t.f1 * c->sine) / s1;
    c->u1 = (t.f1 * c->cosine - t.f0 * c->sine) / s2;
    c->normal = n / length;
    PositiveStress(mu + (lambda + mu) * s2 * s2, (lambda + mu) * J + s, mu + (lambda + mu) * high, c->stress);
    const float growth = (lambda + mu) * t.area_change, gap = mu * s1 * (s1 - s2);
    c->twist = fmaxf(growth, 0.0f);
    c->flip = fmaxf(2.0f * mu - growth, 0.0f);
    c->out[0] = fmaxf((gap + growth * J) / high, 0.0f);
    c->out[1] = fmaxf((growth * high - gap) / J, 0.0f);
    c->modal = true;
}

// Gauss-Newton curvature of ElementBlock with PSD stress; Neo-Hookean triangles use projected Hessian.
NUKA_VBD_HD inline ElementCurvature GaussNewtonCurvature(const VbdElement& e, const ElementGeometry& g,
                                                         const MembraneStartState* start = nullptr) {
    ElementCurvature c;
    if (e.kind == kVbdTet) { c.tet = TetModes(e, TetrahedronStrain(e, g)); return c; }
    if (e.kind == kVbdTriangle) {
        c.tri = {};
        const TriangleStrain t = start != nullptr ? MembraneStrain(e, g, *start) : MembraneStrain(e, g);
        const float mu = e.rest[5], lambda = e.rest[6], trace = t.g00 + t.g11;
        c.tri.f0 = t.f0;
        c.tri.f1 = t.f1;
        if (NeoHookean(e)) {
            c.tri.neo_hookean = true;
            NeoHookeanModes(mu, lambda, t, &c.tri);
            return c;
        }
        if (e.rest[7] > 0.0f) {
            c.tri.tangent = SoftenedTangent(e.rest[7], t.g00, t.g11, t.g01);
            float s[3];
            SoftenedStress(c.tri.tangent, mu, lambda, t.g00, t.g11, t.g01, s);
            PositiveStress(s[0], s[2], s[1], c.tri.stress);
        } else {
            PositiveStress(2.0f * mu * t.g00 + lambda * trace, 2.0f * mu * t.g01,
                           2.0f * mu * t.g11 + lambda * trace, c.tri.stress);
        }
        const Vec3 n = t.f0.Cross(t.f1);
        const float length = Norm(n), J = 1.0f + t.area_change;
        if (length > 0.0f) c.tri.normal = n / length;
        if (t.area_change < 0.0f && J > 0.0f && length > 0.0f) c.tri.barrier = mu * (1.0f - e.rest[7]) / (J * J);
        return c;
    }
    Vec3 x[4];
    for (uint32_t j = 0u; j < VbdElementVertexCount(e.kind); ++j) x[j] = g.Relative(j);
    if (e.kind == kVbdHinge) {
        c.wire.angle = HingeAngleGradient(x, c.wire.q);
        c.wire.stiffness = c.wire.angle ? 2.0f * e.rest[1] : 0.0f;
        return c;
    }
    if (e.kind == kVbdSpring) {
        const Vec3 d = x[1] - x[0];
        const float length = Norm(d);
        if (!(length > 0.0f)) return c;
        const float lateral = 1.0f - e.rest[0] / length;
        c.wire.normal = d / length;
        c.wire.lateral = lateral > 0.0f ? lateral : 0.0f;
        c.wire.stiffness = e.rest[1];
        return c;
    }
    const Vec3 e1 = x[1] - x[0], e2 = x[2] - x[1];
    const float l1 = Norm(e1), l2 = Norm(e2);
    if (!(l1 > 0.0f) || !(l2 > 0.0f)) return c;
    c.wire.t1 = e1 / l1;
    c.wire.t2 = e2 / l2;
    c.wire.l1 = l1;
    c.wire.l2 = l2;
    c.wire.stiffness = e.rest[0];
    return c;
}

// The metric of ElementRayleighBlock at the interval start; a collapsed start membrane is invalid.
NUKA_VBD_HD inline ElementCurvature RayleighCurvature(const VbdElement& e, const ElementGeometry& start,
                                                      const MembraneStartState* cached = nullptr) {
    ElementCurvature c;
    if (e.kind == kVbdTet) {
        c.tet = {};
        const auto t = TetrahedronStrain(e, start);
        for (uint32_t i = 0; i < 3; ++i) c.tet.f[i] = t.f[i];
        c.tet.viscous = true;
        return c;
    }
    if (e.kind == kVbdTriangle) {
        c.tri = {};
        const TriangleStrain t = cached != nullptr ? MembraneStrain(e, start, *cached)
                                                   : MembraneStrain(e, start);
        c.tri.f0 = t.f0;
        c.tri.f1 = t.f1;
        const Vec3 n = t.f0.Cross(t.f1);
        const float length = Norm(n), J = 1.0f + t.area_change;
        if (!(J > 0.0f && length > 0.0f)) {
            c.tri.barrier = NAN;
            return c;
        }
        c.tri.normal = n / length;
        if (e.rest[7] > 0.0f) c.tri.tangent = SoftenedTangent(e.rest[7], t.g00, t.g11, t.g01);
        if (t.area_change < 0.0f && !NeoHookean(e)) c.tri.barrier = e.rest[5] * (1.0f - e.rest[7]) / (J * J);
        return c;
    }
    Vec3 x[4];
    for (uint32_t j = 0u; j < VbdElementVertexCount(e.kind); ++j) x[j] = start.Relative(j);
    if (e.kind == kVbdHinge) {
        c.wire.angle = HingeAngleGradient(x, c.wire.q);
        c.wire.stiffness = c.wire.angle ? 2.0f * e.rest[1] : 0.0f;
        return c;
    }
    if (e.kind == kVbdSpring) {
        const Vec3 d = x[1] - x[0];
        const float length = Norm(d);
        if (!(length > 0.0f)) return c;
        c.wire.normal = d / length;
        c.wire.stiffness = e.rest[1];
        return c;
    }
    const Vec3 e1 = x[1] - x[0], e2 = x[2] - x[1];
    const float l1 = Norm(e1), l2 = Norm(e2);
    if (!(l1 > 0.0f) || !(l2 > 0.0f)) return c;
    c.wire.t1 = e1 / l1;
    c.wire.t2 = e2 / l2;
    c.wire.l1 = l1;
    c.wire.l2 = l2;
    c.wire.stiffness = e.rest[0];
    const Vec3 axis = c.wire.t1.Cross(c.wire.t2);
    const float sine = Norm(axis);
    if (sine > 0.0f) {
        const Vec3 n = axis / sine;
        c.wire.q[0] = n.Cross(c.wire.t1) / l1;
        c.wire.q[2] = n.Cross(c.wire.t2) / l2;
        c.wire.q[1] = -c.wire.q[0] - c.wire.q[2];
        c.wire.angle = true;
    } else {
        c.wire.sign = c.wire.t1.Dot(c.wire.t2) >= 0.0f ? 1.0f : -1.0f;
    }
    return c;
}

// Variations of the displacement field x, taken relative to vertex 0 against a large common motion.
NUKA_VBD_HD inline ElementVariation Vary(const VbdElement& e, const ElementCurvature& c, const Vec3* x) {
    ElementVariation v;
    if (e.kind == kVbdTet) {
        Vec3 f[3]; TetRest(e).Columns(x, f);
        v.a = f[0]; v.b = f[1]; v.c = f[2];
        return v;
    }
    if (e.kind == kVbdTriangle) {
        const Vec3 x1 = x[1] - x[0], x2 = x[2] - x[0];
        v.a = x1 * e.rest[0] + x2 * e.rest[2];
        v.b = x1 * e.rest[1] + x2 * e.rest[3];
        v.g00 = c.tri.f0.Dot(v.a);
        v.g11 = c.tri.f1.Dot(v.b);
        v.g01 = 0.5f * (c.tri.f0.Dot(v.b) + c.tri.f1.Dot(v.a));
        v.s = c.tri.normal.Dot(v.a.Cross(c.tri.f1) + c.tri.f0.Cross(v.b));
        return v;
    }
    if (c.wire.angle) {
        for (uint32_t j = 1u; j < VbdElementVertexCount(e.kind); ++j) v.s += c.wire.q[j].Dot(x[j] - x[0]);
        return v;
    }
    if (e.kind == kVbdSpring) {
        v.a = x[1] - x[0];
        return v;
    }
    if (e.kind == kVbdRodBend && c.wire.l1 > 0.0f && c.wire.l2 > 0.0f) {
        const Vec3 u1 = x[1] - x[0], u2 = x[2] - x[1];
        v.a = (u1 - c.wire.t1 * c.wire.t1.Dot(u1)) / c.wire.l1 -
              (u2 - c.wire.t2 * c.wire.t2.Dot(u2)) * (c.wire.sign / c.wire.l2);
    }
    return v;
}

// A variation's coordinates along the Neo-Hookean modes: the two scalings, twist, flip and out-of-plane.
NUKA_VBD_HD inline void NeoHookeanModeCoordinates(const TriangleCurvature& c, const ElementVariation& x,
                                                  float (&m)[6]) {
    const Vec3 g0 = x.a * c.cosine + x.b * c.sine, g1 = x.b * c.cosine - x.a * c.sine;
    const float w10 = c.u1.Dot(g0), w01 = c.u0.Dot(g1), r = 0.70710678118654752f;
    m[0] = c.u0.Dot(g0);
    m[1] = c.u1.Dot(g1);
    m[2] = (w10 - w01) * r;
    m[3] = (w10 + w01) * r;
    m[4] = c.normal.Dot(g0);
    m[5] = c.normal.Dot(g1);
}

// The element's symmetric bilinear form between two displacement fields given by their variations.
NUKA_VBD_HD inline float ElementForm(const VbdElement& e, const ElementCurvature& c,
                                     const ElementVariation& x, const ElementVariation& y) {
    if (e.kind == kVbdTet) {
        const TetRest r(e); const auto& t = c.tet;
        const Vec3 dx[3] = {x.a, x.b, x.c}, dy[3] = {y.a, y.b, y.c};
        if (t.viscous) {
            float product = 0.0f;
            for (uint32_t i = 0; i < 3; ++i) for (uint32_t j = 0; j < 3; ++j)
                product += (t.f[i].Dot(dx[j]) + dx[i].Dot(t.f[j])) *
                           (t.f[i].Dot(dy[j]) + dy[i].Dot(t.f[j]));
            return 0.5f * r.Volume() * r.mu * product;
        }
        float mx[3][3], my[3][3];
        for (uint32_t j = 0; j < 3; ++j) {
            const Vec3 a = dx[0] * t.v[j].x + dx[1] * t.v[j].y + dx[2] * t.v[j].z;
            const Vec3 b = dy[0] * t.v[j].x + dy[1] * t.v[j].y + dy[2] * t.v[j].z;
            for (uint32_t i = 0; i < 3; ++i) { mx[i][j] = t.u[i].Dot(a); my[i][j] = t.u[i].Dot(b); }
        }
        float product = Vec3{mx[0][0], mx[1][1], mx[2][2]}.Dot(
            t.scaling.Multiply({my[0][0], my[1][1], my[2][2]}));
        uint32_t pair = 0;
        for (uint32_t i = 0; i < 2; ++i) for (uint32_t j = i + 1; j < 3; ++j, ++pair)
            product += 0.5f * (t.spin[pair] * (mx[i][j] - mx[j][i]) * (my[i][j] - my[j][i]) +
                               t.shear[pair] * (mx[i][j] + mx[j][i]) * (my[i][j] + my[j][i]));
        return r.Volume() * product;
    }
    if (e.kind == kVbdTriangle) {
        const auto& tr = c.tri;
        const float mu = e.rest[5], lambda = e.rest[6];
        if (tr.neo_hookean) {
            if (!tr.modal) return e.rest[4] * mu * (x.a.Dot(y.a) + x.b.Dot(y.b));
            float mx[6], my[6];
            NeoHookeanModeCoordinates(tr, x, mx);
            NeoHookeanModeCoordinates(tr, y, my);
            return e.rest[4] * (tr.stress[0] * mx[0] * my[0] + tr.stress[1] * (mx[0] * my[1] + mx[1] * my[0]) +
                                tr.stress[2] * mx[1] * my[1] + tr.twist * mx[2] * my[2] + tr.flip * mx[3] * my[3] +
                                tr.out[0] * mx[4] * my[4] + tr.out[1] * mx[5] * my[5]);
        }
        if (e.rest[7] > 0.0f) {
            float s[3];
            SoftenedStress(tr.tangent, mu, lambda, y.g00, y.g11, y.g01, s);
            return e.rest[4] * (x.g00 * s[0] + x.g11 * s[1] + 2.0f * x.g01 * s[2] + tr.stress[0] * x.a.Dot(y.a) +
                                tr.stress[2] * x.b.Dot(y.b) + tr.stress[1] * (x.a.Dot(y.b) + x.b.Dot(y.a)) +
                                tr.barrier * x.s * y.s);
        }
        return e.rest[4] * (2.0f * mu * (x.g00 * y.g00 + x.g11 * y.g11 + 2.0f * x.g01 * y.g01) +
                            lambda * (x.g00 + x.g11) * (y.g00 + y.g11) + tr.stress[0] * x.a.Dot(y.a) +
                            tr.stress[2] * x.b.Dot(y.b) + tr.stress[1] * (x.a.Dot(y.b) + x.b.Dot(y.a)) +
                            tr.barrier * x.s * y.s);
    }
    if (c.wire.angle) return c.wire.stiffness * x.s * y.s;
    if (e.kind == kVbdSpring)
        return c.wire.stiffness * ((1.0f - c.wire.lateral) * c.wire.normal.Dot(x.a) * c.wire.normal.Dot(y.a) +
                                   c.wire.lateral * x.a.Dot(y.a));
    return c.wire.stiffness * x.a.Dot(y.a);
}

// Apply the strain tangent once and pull it back through the transpose of Vary.
// Form the zeroth corner by balance so a common translation does no work.
NUKA_VBD_HD inline void ElementHessianAction(const VbdElement& e, const ElementCurvature& c,
                                            const Vec3* p, Vec3* out) {
    const ElementVariation x = Vary(e, c, p);
    if (e.kind == kVbdTet) {
        const TetRest r(e);
        const auto& t = c.tet;
        const Vec3 dx[3] = {x.a, x.b, x.c};
        Vec3 df[3]{};
        if (t.viscous) {
            for (uint32_t i = 0; i < 3; ++i)
                for (uint32_t j = 0; j < 3; ++j)
                    df[j] += t.f[i] * (r.mu * (t.f[i].Dot(dx[j]) + dx[i].Dot(t.f[j])));
        } else {
            float modes[3][3];
            for (uint32_t j = 0; j < 3; ++j) {
                const Vec3 a = dx[0] * t.v[j].x + dx[1] * t.v[j].y + dx[2] * t.v[j].z;
                for (uint32_t i = 0; i < 3; ++i) modes[i][j] = t.u[i].Dot(a);
            }
            const Vec3 s = t.scaling.Multiply({modes[0][0], modes[1][1], modes[2][2]});
            modes[0][0] = s.x;
            modes[1][1] = s.y;
            modes[2][2] = s.z;
            uint32_t pair = 0;
            for (uint32_t i = 0; i < 2; ++i) for (uint32_t j = i + 1; j < 3; ++j, ++pair) {
                const float spin = 0.5f * t.spin[pair] * (modes[i][j] - modes[j][i]);
                const float shear = 0.5f * t.shear[pair] * (modes[i][j] + modes[j][i]);
                modes[i][j] = shear + spin;
                modes[j][i] = shear - spin;
            }
            for (uint32_t j = 0; j < 3; ++j) {
                const Vec3 v = t.u[0] * modes[0][j] + t.u[1] * modes[1][j] + t.u[2] * modes[2][j];
                df[0] += v * t.v[j].x;
                df[1] += v * t.v[j].y;
                df[2] += v * t.v[j].z;
            }
        }
        for (uint32_t i = 1; i <= 3; ++i) {
            const Vec3 w = r.Weight(i);
            out[i] = (df[0] * w.x + df[1] * w.y + df[2] * w.z) * r.Volume();
        }
        out[0] = -out[1] - out[2] - out[3];
        return;
    }
    if (e.kind == kVbdTriangle) {
        const auto& tr = c.tri;
        const float mu = e.rest[5], lambda = e.rest[6];
        Vec3 a, b;
        if (tr.neo_hookean && tr.modal) {
            float m[6];
            NeoHookeanModeCoordinates(tr, x, m);
            const float twist = tr.twist * m[2] * 0.70710678118654752f;
            const float flip = tr.flip * m[3] * 0.70710678118654752f;
            const Vec3 g0 = tr.u0 * (tr.stress[0] * m[0] + tr.stress[1] * m[1]) + tr.u1 * (flip + twist) +
                            tr.normal * (tr.out[0] * m[4]);
            const Vec3 g1 = tr.u1 * (tr.stress[1] * m[0] + tr.stress[2] * m[1]) + tr.u0 * (flip - twist) +
                            tr.normal * (tr.out[1] * m[5]);
            a = g0 * tr.cosine - g1 * tr.sine;
            b = g0 * tr.sine + g1 * tr.cosine;
        } else if (tr.neo_hookean) {
            a = x.a * mu;
            b = x.b * mu;
        } else {
            const float trace = lambda * (x.g00 + x.g11);
            float s[3] = {2.0f * mu * x.g00 + trace, 2.0f * mu * x.g11 + trace, 2.0f * mu * x.g01};
            if (e.rest[7] > 0.0f) SoftenedStress(tr.tangent, mu, lambda, x.g00, x.g11, x.g01, s);
            a = tr.f0 * s[0] + tr.f1 * s[2] + x.a * tr.stress[0] + x.b * tr.stress[1] +
                tr.f1.Cross(tr.normal) * (tr.barrier * x.s);
            b = tr.f1 * s[1] + tr.f0 * s[2] + x.a * tr.stress[1] + x.b * tr.stress[2] +
                tr.normal.Cross(tr.f0) * (tr.barrier * x.s);
        }
        out[1] = (a * e.rest[0] + b * e.rest[1]) * e.rest[4];
        out[2] = (a * e.rest[2] + b * e.rest[3]) * e.rest[4];
        out[0] = -out[1] - out[2];
        return;
    }
    if (c.wire.angle) {
        out[0] = {};
        for (uint32_t i = 1; i < VbdElementVertexCount(e.kind); ++i) {
            out[i] = c.wire.q[i] * (c.wire.stiffness * x.s);
            out[0] -= out[i];
        }
    } else if (e.kind == kVbdSpring) {
        out[1] = (c.wire.normal * ((1.0f - c.wire.lateral) * c.wire.normal.Dot(x.a)) +
                  x.a * c.wire.lateral) * c.wire.stiffness;
        out[0] = -out[1];
    } else if (e.kind == kVbdRodBend && c.wire.l1 > 0.0f && c.wire.l2 > 0.0f) {
        out[0] = (c.wire.t1 * c.wire.t1.Dot(x.a) - x.a) * (c.wire.stiffness / c.wire.l1);
        out[2] = (c.wire.t2 * c.wire.t2.Dot(x.a) - x.a) * (c.wire.stiffness * c.wire.sign / c.wire.l2);
        out[1] = -out[0] - out[2];
    } else {
        for (uint32_t i = 0; i < VbdElementVertexCount(e.kind); ++i) out[i] = {};
    }
}

// HingeAngleChange with every vertex moving: the edge and both normal products change by products of
// the moves relative to vertex 0.
NUKA_VBD_HD inline void HingeMovesChange(const Vec3* x, const Vec3* move, bool* had, bool* has,
                                         float* before, float* after, float* turn) {
    const Vec3 edge = x[1] - x[0];
    const float edge_sq = edge.LengthSq();
    *had = *has = false;
    if (!(edge_sq > 0.0f) || !(edge_sq <= FLT_MAX)) return;
    int exponent = 0;
    frexpf(sqrtf(edge_sq), &exponent);
    const float scale = ldexpf(1.0f, -exponent);
    const Vec3 e = edge * scale, a = (x[2] - x[0]) * scale, b = (x[3] - x[0]) * scale;
    const Vec3 de = (move[1] - move[0]) * scale, da = (move[2] - move[0]) * scale;
    const Vec3 db = (move[3] - move[0]) * scale;
    HingeTurn(e, e.Cross(a), b.Cross(e), de, de.Cross(a) + e.Cross(da) + de.Cross(da),
              db.Cross(e) + b.Cross(de) + db.Cross(de), had, has, before, after, turn);
}

// Drop of a bend's cosine as its vertices move, from products of the moves.
NUKA_VBD_HD inline float BendCosineDrop(const Vec3* x, const Vec3* move) {
    const Vec3 e1 = x[1] - x[0], e2 = x[2] - x[1], u1 = move[1] - move[0], u2 = move[2] - move[1];
    const Vec3 f1 = e1 + u1, f2 = e2 + u2;
    const float l1 = Norm(e1), l2 = Norm(e2), k1 = Norm(f1), k2 = Norm(f2);
    if (!(l1 > 0.0f && l2 > 0.0f && k1 > 0.0f && k2 > 0.0f)) {
        const float before = l1 > 0.0f && l2 > 0.0f ? e1.Dot(e2) / (l1 * l2) : 1.0f;
        return before - (k1 > 0.0f && k2 > 0.0f ? f1.Dot(f2) / (k1 * k2) : 1.0f);
    }
    const float d1 = (2.0f * e1.Dot(u1) + u1.Dot(u1)) / (k1 + l1);
    const float d2 = (2.0f * e2.Dot(u2) + u2.Dot(u2)) / (k2 + l2);
    const float turn = e1.Dot(u2) + u1.Dot(e2) + u1.Dot(u2);
    return (e1.Dot(e2) * (d1 * l2 + l1 * d2 + d1 * d2) - turn * (l1 * l2)) / ((l1 * l2) * (k1 * k2));
}

// Thin, stiff membranes can lose the entire force imbalance when opposing stresses round separately.
struct MembraneDifferential {
    double f[2][3]{};
    double g00 = -0.5, g11 = -0.5, g01 = 0, jacobian = 1.0;

    NUKA_VBD_HD MembraneDifferential() = default;
    NUKA_VBD_HD MembraneDifferential(const VbdElement& e, const Vec3* start, const Vec3* rate,
                                     const Vec3* tail, double dt) {
        for (uint32_t axis = 0; axis < 3; ++axis) {
            double d[2];
            for (uint32_t k = 1; k < 3; ++k) {
                const double u = (double((&rate[k].x)[axis]) - (&rate[0].x)[axis]) +
                                 (double((&tail[k].x)[axis]) - (&tail[0].x)[axis]);
                d[k - 1] = (double((&start[k].x)[axis]) - (&start[0].x)[axis]) + dt * u;
            }
            for (uint32_t k = 0; k < 2; ++k)
                f[k][axis] = d[0] * e.rest[k] + d[1] * e.rest[k + 2];
            g00 += 0.5 * f[0][axis] * f[0][axis];
            g11 += 0.5 * f[1][axis] * f[1][axis];
            g01 += 0.5 * f[0][axis] * f[1][axis];
        }
        jacobian = sqrt(fmax(0.0, 1 + 2 * (g00 + g11) + 4 * (g00 * g11 - g01 * g01)));
    }

    NUKA_VBD_HD void Gradient(const VbdElement& e, uint32_t local, double* gradient) const {
        const double mu = e.rest[5], trace = e.rest[6] * (g00 + g11);
        const double barrier = jacobian < 1 && jacobian > 0
            ? mu * (jacobian - 1) / (jacobian * jacobian) : 0;
        const double s00 = 2 * mu * g00 + trace + barrier * (1 + 2 * g11);
        const double s11 = 2 * mu * g11 + trace + barrier * (1 + 2 * g00);
        const double s01 = 2 * (mu - barrier) * g01;
        const double bx = local ? e.rest[2 * (local - 1)] : -double(e.rest[0]) - e.rest[2];
        const double by = local ? e.rest[2 * (local - 1) + 1] : -double(e.rest[1]) - e.rest[3];
        for (uint32_t axis = 0; axis < 3; ++axis)
            gradient[axis] = e.rest[4] * (f[0][axis] * (s00 * bx + s01 * by) +
                                           f[1][axis] * (s01 * bx + s11 * by));
    }

    NUKA_VBD_HD void AllGradients(const VbdElement& e, double (&gradient)[4][3]) const {
        const double mu = e.rest[5], trace = e.rest[6] * (g00 + g11);
        const double barrier = jacobian < 1.0 && jacobian > 0.0
            ? mu * (jacobian - 1.0) / (jacobian * jacobian) : 0.0;
        const double s00 = 2.0 * mu * g00 + trace + barrier * (1.0 + 2.0 * g11);
        const double s11 = 2.0 * mu * g11 + trace + barrier * (1.0 + 2.0 * g00);
        const double s01 = 2.0 * (mu - barrier) * g01;
        const double w = e.rest[4];
        const double a1 = w * (s00 * e.rest[0] + s01 * e.rest[1]);
        const double b1 = w * (s01 * e.rest[0] + s11 * e.rest[1]);
        const double a2 = w * (s00 * e.rest[2] + s01 * e.rest[3]);
        const double b2 = w * (s01 * e.rest[2] + s11 * e.rest[3]);
        for (uint32_t axis = 0; axis < 3; ++axis) {
            const double g1 = f[0][axis] * a1 + f[1][axis] * b1;
            const double g2 = f[0][axis] * a2 + f[1][axis] * b2;
            gradient[1][axis] = g1;
            gradient[2][axis] = g2;
            gradient[0][axis] = -(g1 + g2);
        }
    }

    NUKA_VBD_HD double Change(const VbdElement& e, const Vec3* step, double scale) const {
        double a[3], b[3];
        double c00 = 0.0, c11 = 0.0, c01 = 0.0;
        const double r0 = e.rest[0], r1 = e.rest[1], r2 = e.rest[2], r3 = e.rest[3];
        for (uint32_t axis = 0; axis < 3; ++axis) {
            const double u = scale * (double((&step[1].x)[axis]) - (&step[0].x)[axis]);
            const double v = scale * (double((&step[2].x)[axis]) - (&step[0].x)[axis]);
            a[axis] = u * r0 + v * r2;
            b[axis] = u * r1 + v * r3;
            c00 += a[axis] * (f[0][axis] + 0.5 * a[axis]);
            c11 += b[axis] * (f[1][axis] + 0.5 * b[axis]);
            c01 += 0.5 * (a[axis] * (f[1][axis] + b[axis]) + b[axis] * f[0][axis]);
        }
        double alignment = 0.0;
        for (uint32_t axis = 0; axis < 3; ++axis) {
            const uint32_t j = (axis + 1u) % 3u;
            alignment += (f[0][axis] * f[1][j] - f[1][axis] * f[0][j]) *
                ((f[0][axis] + a[axis]) * (f[1][j] + b[j]) -
                 (f[1][axis] + b[axis]) * (f[0][j] + a[j]));
        }
        const double change = c00 + c11;
        const double growth = 2.0 * change + 4.0 * (g00 * c11 + c00 * (g11 + c11) - c01 * (2.0 * g01 + c01));
        const double moved = jacobian * jacobian + growth;
        if (!(alignment > 0.0 && moved > 0.0)) return DBL_MAX;
        double barrier = 0.0;
        if (jacobian < 1.0 || moved < 1.0) {
            const double delta = growth / (jacobian + sqrt(moved));
            const double from = fmin(0.0, jacobian - 1.0), to = fmin(0.0, jacobian - 1.0 + delta);
            const double d = from < 0.0 && to < 0.0 ? delta : to - from;
            if (d != 0.0) barrier = d - log1p(d / (1.0 + from));
        }
        return e.rest[4] * (e.rest[5] * (c00 * (2.0 * g00 + c00) + c11 * (2.0 * g11 + c11) +
                            2.0 * c01 * (2.0 * g01 + c01) + barrier) +
                            0.5 * e.rest[6] * change * (2.0 * (g00 + g11) + change));
    }
};

// Energy change of an element whose vertices move by `move`, as products of the move so that a small
// move is not lost to cancellation.
NUKA_VBD_HD inline float ElementMovesEnergyChange(const VbdElement& e, const ElementGeometry& g,
                                                  const Vec3* move,
                                                  const MembraneStartState* start = nullptr) {
    if (e.kind == kVbdTet) {
        const auto t = TetrahedronStrain(e, g); Vec3 df[3]; TetRest(e).Columns(move, df);
        const float dj = t.cof[0].Dot(df[0]) + t.cof[1].Dot(df[1]) + t.cof[2].Dot(df[2]) +
            t.f[0].Dot(df[1].Cross(df[2])) + df[0].Dot(t.f[1].Cross(df[2]) + df[1].Cross(t.f[2])) +
            df[0].Dot(df[1].Cross(df[2]));
        return TetEnergyChange(e, t, df, dj);
    }
    if (e.kind == kVbdTriangle) {
        const TriangleStrain t = start != nullptr ? MembraneStrain(e, g, *start) : MembraneStrain(e, g);
        const Vec3 m1 = move[1] - move[0], m2 = move[2] - move[0];
        const Vec3 d0 = m1 * e.rest[0] + m2 * e.rest[2], d1 = m1 * e.rest[1] + m2 * e.rest[3];
        const Vec3 f0 = t.f0 + d0, f1 = t.f1 + d1;
        const float c00 = 0.5f * d0.Dot(t.f0 + f0), c11 = 0.5f * d1.Dot(t.f1 + f1);
        const float c01 = 0.5f * (d0.Dot(f1) + t.f0.Dot(d1));
        const float trace = t.g00 + t.g11, change = c00 + c11;
        // The area normal moves by f0 x d1 + d0 x f1'; a move turning it past 90 degrees collapses it.
        const Vec3 n = t.f0.Cross(t.f1), turn = t.f0.Cross(d1) + d0.Cross(f1);
        if (NeoHookean(e))
            return e.rest[4] * NeoHookeanEnergyChange(e, t, c00, c11, c01);
        const float J = 1.0f + t.area_change, growth = 2.0f * n.Dot(turn) + turn.LengthSq();
        const float moved_sq = J * J + growth;
        const float area_step = n.Dot(n + turn) > 0.0f && moved_sq > 0.0f
            ? growth / (sqrtf(moved_sq) + J) : -1.0f - t.area_change;
        const float barrier = AreaBarrierChange(t.area_change, area_step);
        if (e.rest[7] > 0.0f) return e.rest[4] * SoftenedEnergyChange(e, t, c00, c11, c01, barrier);
        return e.rest[4] * (e.rest[5] * (c00 * (2.0f * t.g00 + c00) + c11 * (2.0f * t.g11 + c11) +
                                         2.0f * c01 * (2.0f * t.g01 + c01) + barrier) +
                            0.5f * e.rest[6] * change * (2.0f * trace + change));
    }
    Vec3 x[4];
    for (uint32_t j = 0u; j < VbdElementVertexCount(e.kind); ++j) x[j] = g.Relative(j);
    if (e.kind == kVbdHinge) {
        bool had = false, has = false;
        float before = 0.0f, after = 0.0f, turn = 0.0f;
        HingeMovesChange(x, move, &had, &has, &before, &after, &turn);
        const float k = e.rest[1], rest = e.rest[0];
        if (had && has && after == before + turn) return k * turn * (turn + 2.0f * (before - rest));
        return (has ? k * (after - rest) * (after - rest) : 0.0f) -
               (had ? k * (before - rest) * (before - rest) : 0.0f);
    }
    if (e.kind == kVbdSpring) {
        const Vec3 a = x[1] - x[0], d = move[1] - move[0];
        const float before = Norm(a), after = Norm(a + d), sum = before + after;
        const float growth = sum > 0.0f ? (2.0f * a.Dot(d) + d.Dot(d)) / sum : 0.0f;
        return 0.5f * e.rest[1] * growth * (sum - 2.0f * e.rest[0]);
    }
    return e.rest[0] * BendCosineDrop(x, move);
}

}  // namespace nuka::nk::vbd

#undef NUKA_VBD_HD
