#pragma once

#include "phi/backend_cuda/solver/pal_ssn/system.cuh"

namespace nuka::phi::pal {

struct Law {
    float lower, upper, mu, secondary;
    Vec3 compliance;
    bool cone, elliptic, contact;
};

__device__ inline Law ReadLaw(const System& a, const Head& h) {
    const auto& row = a.rows[h.slot];
    const bool contact = row.flags & (flags::kContactNormal | flags::kBlockNormal);
    if (a.position) return {0, FLT_MAX, 0, 0, {}, false, false, contact};
    const bool cone = h.axes == 3;
    const bool elliptic = cone && (row.flags & flags::kMuJoCo);
    Vec3 r{row.compliance_alpha, 0, 0};
    if (elliptic) {
        r.y = a.rows[a.Axis(h, 1)].compliance_alpha;
        r.z = a.rows[a.Axis(h, 2)].compliance_alpha;
    }
    return {row.lower, row.upper, row.mu, row.friction_secondary, r, cone, elliptic, contact};
}

__device__ inline Vec3 Dual(const System& a, const Head& h) {
    Vec3 y{a.lambda[h.slot], 0, 0};
    if (a.Axes(h) == 3) {
        y.y = a.lambda[a.Axis(h, 1)];
        y.z = a.lambda[a.Axis(h, 2)];
    }
    return y;
}

constexpr float kInitialPenaltyScale = 8;
constexpr float kMaximumPenaltyScale = 128;

__device__ inline float Penalty(float weight, float compliance, bool elliptic, uint32_t owners) {
    if (elliptic && compliance > 0) return float(fmin(double(FLT_MAX), 1024.0 / compliance));
    if (compliance > 0 && weight <= 128.0 * compliance)
        return float(fmin(double(FLT_MAX), 2.0 / compliance));
    // Limit the total starting penalty across each distributed stencil, before BCL continuation.
    const float initial = fminf(kInitialPenaltyScale, sqrtf(kInitialPenaltyScale * kMaximumPenaltyScale) / max(owners, 1u));
    return weight > 0 ? float(fmin(double(initial) / (weight + compliance), double(FLT_MAX))) : 1.0f;
}

__device__ inline aug::TangentTerm Response(Law law, Vec3 y, float rho, float tangent, Vec3 r) {
    if (law.elliptic)
        return aug::EvaluateEllipticImpulse(y, rho, r, law.compliance, law.mu);
    const auto normal = aug::EvaluateScalarImpulse(y.x, rho, r.x, law.compliance.x,
        law.lower, law.upper, aug::ComputeScalarResponse(rho, law.compliance.x));
    aug::TangentTerm result{};
    if (law.cone) result = aug::EvaluateTangent(y, tangent, r, y.x, law.mu, law.secondary);
    result.impulse.x = normal.impulse;
    result.curvature.xx = normal.curvature;
    return result;
}

__device__ inline double Potential(Law law, Vec3 y, float rho, float tangent, Vec3 r, Vec3 drop) {
    if (law.elliptic)
        return aug::EllipticPotentialChange(y, rho, r, drop, law.compliance, law.mu);
    double change = aug::ScalarPotentialChange(y.x, rho, r.x, drop.x, law.compliance.x, law.lower,
        law.upper, aug::ComputeScalarResponse(rho, law.compliance.x));
    if (law.cone)
        change += aug::TangentPotentialChange(y, tangent, r, drop, y.x, law.mu, law.secondary);
    return change;
}

__device__ inline float Along(float impulse, float velocity) {
    return impulse > 0 ? velocity : impulse < 0 ? -velocity : 0;
}

__device__ inline float2 Defect(Law law, Vec3 f, Vec3 r, float weight, float normal, float tangent) {
    if (!Finite(f) || !Finite(r)) return {FLT_MAX, FLT_MAX};
    const Vec3 v{law.compliance.x * f.x - r.x, law.compliance.y * f.y - r.y, law.compliance.z * f.z - r.z};
    if (law.elliptic) {
        const float rho = 1 / fmaxf(law.compliance.x, weight);
        const auto next = aug::EvaluateEllipticImpulse(f, rho, r, law.compliance, law.mu);
        const Vec3 e = aug::EllipticMultiplierStep(f, next.impulse, rho, law.compliance);
        return {e.x, fmaxf(e.y, e.z)};
    }
    if (law.cone) {
        const SymmetricMat3 metric{normal, tangent, tangent, 0, 0, 0};
        const auto e = constraint::EvaluateCoulombContactResidual(metric, v, f, law.mu, law.secondary);
        if (!e.valid) return {FLT_MAX, FLT_MAX};
        // Form the natural-map difference before rounding nearly equal impulses to storage precision.
        const double mu = fmaxf(law.mu, law.secondary);
        const double scale_y = mu > 0 ? law.mu / mu : 0;
        const double scale_z = mu > 0 ? law.secondary / mu : 0;
        const double y = scale_y > 0 ? f.y / scale_y : 0;
        const double z = scale_z > 0 ? f.z / scale_z : 0;
        const double a = y * tangent - scale_y * v.y, b = z * tangent - scale_z * v.z;
        const double norm = sqrt(a * a + b * b);
        const double radius = mu * f.x * tangent;
        const double factor = norm > radius ? radius / norm : 1;
        const double dy = y * tangent - a * factor, dz = z * tangent - b * factor;
        const float friction = float(sqrt(dy * dy + dz * dz));
        return {fmaxf(e.normal_natural_velocity, Along(f.x, v.x)),
                fmaxf(friction, fmaxf(Along(f.y, v.y), Along(f.z, v.z)))};
    }
    const float width = weight + law.compliance.x;
    const float gap = v.x > 0 ? f.x - law.lower : law.upper - f.x;
    return {width > 0 ? fminf(fabsf(v.x), width * gap) : gap > 0 ? fabsf(v.x) : 0, 0};
}

__device__ inline double Radius(const NkRow& row, float pressure) {
    return row.friction_secondary < FLT_MAX
        ? fmax(double(row.mu) * pressure + row.friction_secondary, 0.0) : DBL_MAX;
}

__device__ inline double ShearPenalty(const Head& h, float compliance) {
    return compliance > 0 && h.weight <= 128.0 * compliance ? 2.0 / compliance : h.penalty;
}

__device__ inline aug::BallTerm<kDev> Deviator(const System& a, const Head& h, float pressure) {
    double y[kDev], r[kDev];
    for (uint32_t i = 0; i < kDev; ++i) {
        y[i] = a.lambda[h.slot + 1 + i];
        r[i] = h.residual[i + 1];
    }
    const float compliance = a.rows[h.slot + 1].compliance_alpha;
    if (compliance == FLT_MAX) return {};
    const double rho = ShearPenalty(h, compliance);
    return aug::EvaluateBall(y, rho, r, double(compliance), Radius(a.rows[h.slot], pressure));
}

__device__ inline void StoreDeviator(const System& a, Head& h, float pressure) {
    const auto ball = Deviator(a, h, pressure);
    double length = 0;
    for (uint32_t k = 0; k < kDev; ++k) {
        h.impulse[k + 1] = ball.impulse[k];
        length += double(ball.impulse[k]) * ball.impulse[k];
    }
    float trace = 0, largest = 0;
    bool sliding = false;
    for (uint32_t k = 0; k < kDev; ++k) {
        sliding |= ball.curvature[k][k] != ball.curvature[0][0];
        for (uint32_t j = 0; j < k; ++j) sliding |= ball.curvature[k][j] != 0;
        trace += ball.curvature[k][k];
        largest = fmaxf(largest, ball.curvature[k][k]);
    }
    sliding &= length > 0;
    h.shear = sliding ? trace / (kDev - 1) : largest;
    const float norm = sliding ? float(1.0 / sqrt(length)) : 0;
    for (uint32_t k = 0; k < kDev; ++k) h.radial[k] = norm * ball.impulse[k];
}

enum class Vector { State, Search, Step };

static __device__ __noinline__ void Forward(const System& a, const Head& h, Vector v, float* out) {
    double values[kAxes]{};
    const uint32_t axes = a.Axes(h);
    for (uint32_t i = h.first; i < h.end; ++i) {
        const auto& t = a.s.terms[i];
        if (a.IsDense(t.owner)) {
            const auto& b = a.s.dense[t.owner - a.p.total_particle_count];
            if (!b.dimension && (a.position || v != Vector::State)) continue;
            const auto span = t.span;
            if (span.single != 0) {
                const auto& x = b.x[span.first];
                const double u = v == Vector::State ? double(x.u) + x.tail : v == Vector::Search ? x.d : x.step;
                values[0] += double(span.single) * u;
                continue;
            }
            for (uint32_t d = span.first; d < span.end; ++d) {
                const auto& x = b.x[d];
                const double u = v == Vector::State ? double(x.u) + x.tail : v == Vector::Search ? x.d : x.step;
                const Vec3 j = a.Column(t, h, x.root);
                values[0] += double(j.x) * u;
                values[1] += double(j.y) * u;
                values[2] += double(j.z) * u;
            }
        } else {
            const auto& x = a.PointAt(a.PointId(t.owner));
            const Vec3 u = v == Vector::State ? x.u : v == Vector::Search ? x.d : x.step;
            values[0] += Dot(t.j[0], u);
            if (v == Vector::State) values[0] += Dot(t.j[0], x.tail);
            if (axes == 3) {
                values[1] += Dot(t.j[1], u);
                values[2] += Dot(t.j[2], u);
                if (v == Vector::State) {
                    values[1] += Dot(t.j[1], x.tail);
                    values[2] += Dot(t.j[2], x.tail);
                }
            } else if (axes == kAxes) {
                for (uint32_t k = 1; k < kAxes; ++k) {
                    const auto j = StressColumn(t.j[0], k);
                    values[k] += Dot(j, u);
                    if (v == Vector::State) values[k] += Dot(j, x.tail);
                }
            }
        }
    }
    for (uint32_t k = 0; k < axes; ++k)
        out[k] = float(v == Vector::State ? double(a.Rhs(h, k)) - values[k] : values[k]);
    if (axes == 1) out[1] = out[2] = 0;
}

// A row owns a unique slot in each incident block, including after signed endpoint folding.
__device__ inline void Mark(const System& a, const Head& h) {
    bool applied = h.impulse[0] || h.impulse[1] || h.impulse[2];
    if (a.Axes(h) == kAxes) applied |= h.impulse[3] || h.impulse[4] || h.impulse[5];
    const uint32_t flags = (applied ? kForce : 0u) | (h.curved ? kCurved : 0u);
    for (uint32_t t = h.first; t < h.end; ++t) a.s.live[a.s.terms[t].reverse] = flags;
}

static __device__ __noinline__ bool Evaluate(const System& a, Head& h, bool moved) {
    if (h.fixed) {
        Store3(h.impulse, {a.rows[h.slot].lower, 0, 0});
        Store3(h.residual, {});
        h.curved = false;
        Mark(a, h);
        return false;
    }
    if (moved) Forward(a, h, Vector::State, h.residual);
    const auto y = Dual(a, h);
    const auto term = Response(ReadLaw(a, h), y, h.penalty, h.tangent_penalty, Load3(h.residual));
    const auto& c = term.curvature;
    const auto& old = h.curvature;
    const bool changed = old.xx != c.xx || old.yy != c.yy || old.zz != c.zz ||
                         old.xy != c.xy || old.xz != c.xz || old.yz != c.yz;
    h.curvature = c;
    Store3(h.impulse, term.impulse);
    if (a.Axes(h) == kAxes) StoreDeviator(a, h, y.x);
    h.curved = c.xx || c.yy || c.zz || (a.Axes(h) == kAxes && h.shear);
    Mark(a, h);
    return changed;
}

__device__ inline void RowProduct(const System& a, Head& h, Vector v) {
    if (!h.curved) return;
    float j[kAxes];
    Forward(a, h, v, j);
    if (a.Axes(h) == kAxes) {
        h.product[0] = h.curvature.xx * j[0];
        float radial = 0;
        for (uint32_t k = 0; k < kDev; ++k) radial += h.radial[k] * j[k + 1];
        for (uint32_t k = 0; k < kDev; ++k)
            h.product[k + 1] = h.shear * (j[k + 1] - radial * h.radial[k]);
    } else Store3(h.product, h.curvature.Multiply(Load3(j)));
}

static __device__ __noinline__ double RowChange(const System& a, Head& h, float scale) {
    if (scale == 1) Forward(a, h, Vector::Step, h.product);
    if (h.fixed) return -double(scale) * h.impulse[0] * h.product[0];
    const Vec3 y = Dual(a, h);
    double value = Potential(ReadLaw(a, h), y, h.penalty, h.tangent_penalty, Load3(h.residual), Load3(h.product) * scale);
    if (a.Axes(h) == kAxes) {
        const float r = a.rows[h.slot + 1].compliance_alpha;
        if (r == FLT_MAX) return value;
        const auto response = aug::ComputeScalarResponse(ShearPenalty(h, r), r);
        double q[kDev], drop[kDev];
        for (uint32_t i = 0; i < kDev; ++i) {
            q[i] = response.dual_scale * a.lambda[h.slot + i + 1] + response.residual_scale * h.residual[i + 1];
            drop[i] = double(scale) * h.product[i + 1];
        }
        value += aug::BallPotentialChange(q, drop, response.residual_scale, Radius(a.rows[h.slot], y.x));
    }
    return value;
}

static __device__ __noinline__ Vec3 CheckLaw(const System& a, const Head& h) {
    const auto law = ReadLaw(a, h);
    const Vec3 f = Load3(h.impulse), r = Load3(h.residual);
    auto error = Defect(law, f, r, h.weight, h.normal, h.tangent);
    if (a.Axes(h) == kAxes) {
        const auto next = Deviator(a, h, f.x);
        double stress = 0;
        for (uint32_t i = 0; i < kDev; ++i) {
            const double delta = double(next.impulse[i]) - h.impulse[i + 1];
            stress += delta * delta;
        }
        float velocity = 0;
        for (uint32_t i = h.first; i < h.end; ++i) {
            const auto& term = a.s.terms[i];
            const auto& x = a.PointAt(a.PointId(term.owner));
            if (x.mass) velocity = fmaxf(velocity, sqrtf(term.j[0].LengthSq()) / x.mass);
        }
        error.x = velocity * float(sqrt(stress) + error.x / fmaxf(h.weight + law.compliance.x, FLT_MIN));
    }
    const float defect = fmaxf(error.x, error.y);
    return law.contact ? Vec3{error.x, error.y, 0} : Vec3{0, 0, defect};
}

// Close the non-associated radius before measuring the physical map and gathering momentum.
static __device__ __noinline__ Vec3 Advance(const System& a, Head& h, bool& projected) {
    const auto law = ReadLaw(a, h);
    const auto y = Dual(a, h);
    Vec3 f = Load3(h.impulse);
    if (law.cone && !law.elliptic && f.x < y.x) {
        const auto t = aug::EvaluateTangent(f, h.penalty, {}, f.x, law.mu, law.secondary);
        projected |= f.y != t.impulse.y || f.z != t.impulse.z;
        h.impulse[1] = f.y = t.impulse.y;
        h.impulse[2] = f.z = t.impulse.z;
    }
    if (a.Axes(h) == kAxes && f.x != y.x && law.mu > 0) {
        StoreDeviator(a, h, f.x);
        projected = true;
    }
    if (projected) Mark(a, h);
    for (uint32_t k = 0; k < a.Axes(h); ++k) a.lambda[a.Axis(h, k)] = h.impulse[k];
    const Vec3 error = CheckLaw(a, h);
    const float defect = MaxAbs(error);
    if (defect > a.p.velocity_tolerance && defect > 0.25f * h.previous && !law.elliptic) {
        if (h.weight > 0 && (!law.cone || error.x > a.p.velocity_tolerance))
            h.penalty = fmaxf(h.penalty, fminf(4 * h.penalty, kMaximumPenaltyScale / h.weight));
        if (h.tangent_weight > 0 && error.y > a.p.velocity_tolerance)
            h.tangent_penalty = fminf(4 * h.tangent_penalty, kMaximumPenaltyScale / h.tangent_weight);
    }
    h.previous = defect;
    if (!a.position) a.s.penalty[h.slot] = h.penalty;
    return error;
}

}  // namespace nuka::phi::pal
