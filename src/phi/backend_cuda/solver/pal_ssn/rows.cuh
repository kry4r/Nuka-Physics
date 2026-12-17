#pragma once

#include "phi/backend_cuda/solver/pal_ssn/system.cuh"

namespace nuka::phi::pal {

struct Law {
    float lower, upper, mu, secondary;
    Vec3 compliance;
    bool cone, elliptic, contact;
};

__device__ inline void CacheLawRow(const System& a, Head& h, const NkRow& row) {
    const uint32_t rf = row.flags;
    const bool contact = (rf & (flags::kContactNormal | flags::kBlockNormal)) != 0;
    const bool cone = h.axes == 3;
    const bool elliptic = cone && (rf & flags::kMuJoCo);
    const uint32_t excluded = flags::kFriction | flags::kBlockTangent | flags::kVelocityOnly |
                              flags::kMuJoCo | flags::kMaterialBlock;
    const bool bilateral = (rf & flags::kBilateralLoop) != 0;
    const bool pos_ok = !(rf & excluded) &&
        (rf & (flags::kContactNormal | flags::kJointLimit | flags::kBilateralLoop | flags::kTendonLimit));
    h.stride = uint16_t(row.group_normal_count);
    if (!cone) {
        h.lower = row.lower;
        h.upper = row.upper;
    }
    h.mu = row.mu;
    h.secondary = row.friction_secondary;
    h.compliance_x = row.compliance_alpha;
    h.rhs = {__fmul_rn(row.rhs, a.p.dt), 0, 0};
    if (cone) {
        const auto& r1 = a.rows[h.slot + h.stride];
        const auto& r2 = a.rows[h.slot + 2u * h.stride];
        h.rhs.y = __fmul_rn(r1.rhs, a.p.dt);
        h.rhs.z = __fmul_rn(r2.rhs, a.p.dt);
        if (elliptic) {
            h.secondary = r1.compliance_alpha;
            h.tangent = r2.compliance_alpha;
        }
    } else if (h.axes == kAxes) {
        h.rhs.y = __fmul_rn(a.rows[h.slot + 1].rhs, a.p.dt);
        h.rhs.z = __fmul_rn(a.rows[h.slot + 2].rhs, a.p.dt);
        a.s.stress[h.slot].compliance = a.rows[h.slot + 1].compliance_alpha;
    }
    const bool fixed = h.axes == 1 && row.lower == row.upper && !contact;
    h.hflags = uint16_t((h.hflags & kHeadPosition) | kHeadCached | (contact ? kHeadContact : 0u) |
               (cone ? kHeadCone : 0u) | (elliptic ? kHeadElliptic : 0u) |
               (fixed ? kHeadFixed : 0u) | (pos_ok ? kHeadPosEligible : 0u) |
               ((rf & flags::kSpeculative) ? kHeadSpeculative : 0u) |
               (bilateral ? kHeadBilateral : 0u));
}

__device__ inline void CacheLaw(const System& a, Head& h) {
    CacheLawRow(a, h, a.rows[h.slot]);
}

__device__ inline Law ReadLaw(const System& a, const Head& h) {
    const bool contact = (h.hflags & kHeadContact) != 0;
    if (a.position) {
        const bool bilateral = (h.hflags & kHeadBilateral) != 0;
        const float pos_comp = (bilateral && h.weight > 0.0f) ? a.p.loop_position_reg * h.weight : 0.0f;
        return {bilateral ? -FLT_MAX : 0.0f, FLT_MAX, 0, 0, {pos_comp, 0, 0}, false, false, contact};
    }
    const bool elliptic = (h.hflags & kHeadElliptic) != 0;
    Vec3 comp{h.compliance_x, 0, 0};
    if (elliptic) {
        comp.y = h.secondary;
        comp.z = h.tangent;
    }
    const bool cone = (h.hflags & kHeadCone) != 0;
    return {cone ? 0.0f : h.lower, cone ? FLT_MAX : h.upper, h.mu, elliptic ? 0.0f : h.secondary, comp,
            cone, elliptic, contact};
}

__device__ inline Vec3 Dual(const System& a, const Head& h) {
    Vec3 y{a.lambda[h.slot], 0, 0};
    if (a.Axes(h) == 3) {
        y.y = a.lambda[a.Axis(h, 1)];
        y.z = a.lambda[a.Axis(h, 2)];
    }
    return y;
}

constexpr float kInitialPenaltyScale = 16;
constexpr float kMaximumPenaltyScale = 256;

__device__ inline float MaxPenaltyScale(uint32_t owners) {
    return fmaxf(128.0f, kMaximumPenaltyScale / fmaxf(1.0f, 0.125f * owners));
}

__device__ inline float Penalty(float weight, float compliance, bool elliptic, uint32_t owners) {
    if (elliptic && compliance > 0.0f) return fminf(1024.0f / compliance, FLT_MAX);
    if (compliance > 0.0f && weight <= 128.0f * compliance)
        return fminf(2.0f / compliance, FLT_MAX);
    // Limit the total starting penalty across each distributed stencil, before BCL continuation.
    const float initial = fminf(kInitialPenaltyScale, 48.0f / max(owners, 1u));
    const float denom = weight + compliance;
    return weight > 0.0f ? fminf(initial / denom, FLT_MAX) : 1.0f;
}

__device__ inline void CachedEllipticResponse(const Head& h, Vec3& k, Vec3& s) {
    s = {h.normal, h.tangent_penalty, h.tangent_penalty};
    const float ky = h.tangent_weight;
    const float kz = (h.secondary == h.tangent || h.tangent <= 0.0f) ? ky : ky * (h.secondary / h.tangent);
    k = {h.penalty * h.normal, ky, kz};
}

__device__ inline aug::TangentTerm EvaluateEllipticFast(Vec3 dual, Vec3 k, Vec3 s, Vec3 residual, float mu_first) {
    const Vec3 x{fmaf(k.x, residual.x, s.x * dual.x), fmaf(k.y, residual.y, s.y * dual.y),
                 fmaf(k.z, residual.z, s.z * dual.z)};
    const float rx = sqrtf(k.x), ry = sqrtf(k.y), rz = (k.z == k.y) ? ry : sqrtf(k.z);
    const float inv_rx = 1.0f / rx, inv_ry = 1.0f / ry, inv_rz = (k.z == k.y) ? inv_ry : 1.0f / rz;
    const float m = mu_first * rx * inv_ry;
    const float p = x.x * inv_rx, q1 = x.y * inv_ry, q2 = x.z * inv_rz;
    const float t = fmaxf(fabsf(q1), fabsf(q2)) > 1.e18f ? hypotf(q1, q2) : sqrtf(fmaf(q1, q1, q2 * q2));
    if (t <= m * p) return {x, {k.x, k.y, k.z, 0.0f, 0.0f, 0.0f}, 0.0};
    if (m * t + p <= 0.0f) return {};
    const float a = 1.0f / fmaf(m, m, 1.0f);
    const float projected = (p + m * t) * a;
    const float inv_t = 1.0f / t;
    const float u1 = q1 * inv_t, u2 = q2 * inv_t;
    const float b = m * projected * inv_t, along = m * m * a;
    return {{projected * rx, m * projected * u1 * ry, m * projected * u2 * rz},
            {k.x * a, k.y * fmaf(along, u1 * u1, b * u2 * u2),
             k.z * fmaf(along, u2 * u2, b * u1 * u1),
             rx * ry * m * a * u1, rx * rz * m * a * u2,
             ry * rz * (along - b) * u1 * u2}, 0.0};
}

__device__ inline double EllipticPotentialFast(Vec3 dual, Vec3 k, Vec3 s, Vec3 r,
                                               double dx, double dy, double dz, float mu_first) {
    const double x0x = double(s.x) * dual.x + double(k.x) * r.x;
    const double x0y = double(s.y) * dual.y + double(k.y) * r.y;
    const double x0z = double(s.z) * dual.z + double(k.z) * r.z;
    const double x1x = x0x - double(k.x) * dx;
    const double x1y = x0y - double(k.y) * dy;
    const double x1z = x0z - double(k.z) * dz;
    const double inv_ky = 1.0 / double(k.y);
    const double inv_kz = (k.z == k.y) ? inv_ky : (1.0 / double(k.z));
    const double mu = double(mu_first);
    const double t0sq = x0y * x0y * inv_ky + x0z * x0z * inv_kz;
    const double t1sq = x1y * x1y * inv_ky + x1z * x1z * inv_kz;
    const double mp0 = mu * x0x, mp1 = mu * x1x;
    if (x0x >= 0.0 && x1x >= 0.0 && t0sq <= mp0 * mp0 * inv_ky && t1sq <= mp1 * mp1 * inv_ky) {
        return -(dx * (x0x - 0.5 * double(k.x) * dx) +
                 dy * (x0y - 0.5 * double(k.y) * dy) +
                 dz * (x0z - 0.5 * double(k.z) * dz));
    }
    const double inv_kx = 1.0 / double(k.x);
    const double m2 = mu * mu * double(k.x) * inv_ky;
    const double p0sq = x0x * x0x * inv_kx, p1sq = x1x * x1x * inv_kx;
    if (x0x <= 0.0 && x1x <= 0.0 && m2 * t0sq <= p0sq && m2 * t1sq <= p1sq) return 0.0;
    const double inv_rx = sqrt(inv_kx);
    const double p0 = x0x * inv_rx, p1 = x1x * inv_rx;
    const double m = mu * sqrt(double(k.x) * inv_ky);
    const double half_inv_m2 = 0.5 / (1.0 + m2);
    auto pot = [&](double p, double tsq) {
        const double t = sqrt(tsq);
        if (t <= m * p) return 0.5 * (p * p + tsq);
        if (m * t + p <= 0.0) return 0.0;
        const double pr = p + m * t;
        return pr * pr * half_inv_m2;
    };
    return pot(p1, t1sq) - pot(p0, t0sq);
}

__device__ inline double ScalarPotentialChangeD(
    float dual, float rho, float residual, double drop, float compliance, float lower, float upper,
    const aug::ScalarResponse& response) {
    if (rho <= 0.0f) return 0.0;
    const double s = response.dual_scale, k = response.residual_scale;
    if (!(isfinite(dual) && isfinite(residual) && isfinite(drop) && k > 0.0 && isfinite(k) && isfinite(s)))
        return NAN;
    const double x = s * dual + k * residual;
    const double y = x - k * drop;
    if (x >= lower && x <= upper && y >= lower && y <= upper) return -drop * (x - 0.5 * k * drop);
    if (x <= lower && y <= lower) return -double(lower) * drop;
    if (x >= upper && y >= upper) return -double(upper) * drop;
    const double a = fmin(x, y), b = fmax(x, y);
    double integral = 0.0;
    if (a < lower) integral += double(lower) * (fmin(b, double(lower)) - a);
    const double low = fmax(a, double(lower)), high = fmin(b, double(upper));
    if (low < high) integral += 0.5 * (high - low) * (high + low);
    if (b > upper) integral += double(upper) * (b - fmax(a, double(upper)));
    return (y >= x ? integral : -integral) / k;
}

// Pure-FP32 error-free dual + rho * residual (48-bit accuracy, zero FP64 ops).
__device__ inline float CompensatedDualAdd(float dual, float rho, float residual) {
    const float p = rho * residual;
    const float p_lo = fmaf(rho, residual, -p);
    const float sum = dual + p;
    const float t = sum - dual;
    const float s_lo = (dual - (sum - t)) + (p - t);
    return sum + (s_lo + p_lo);
}

__device__ inline aug::TangentTerm EvaluateTangentFast(
    Vec3 dual, float rho, Vec3 residual, float normal_impulse, float mu_first, float mu_second) {
    if (rho <= 0.0f) return {};
    const float scale = fmaxf(mu_first, mu_second);
    const float radius = (normal_impulse < 0.0f ? 0.0f : normal_impulse) * fmaxf(scale, 0.0f);
    if (radius == 0.0f) return {};
    const bool iso = mu_first == mu_second && mu_first > 0.0f;
    const float mu_y = iso ? 1.0f : (mu_first <= 0.0f ? 0.0f : mu_first / scale);
    const float mu_z = iso ? 1.0f : (mu_second <= 0.0f ? 0.0f : mu_second / scale);
    const float q_y = mu_y == 0.0f ? 0.0f : (iso ? CompensatedDualAdd(dual.y, rho, residual.y)
                                                 : aug::ConeArgument(dual.y, rho, mu_y, residual.y));
    const float q_z = mu_z == 0.0f ? 0.0f : (iso ? CompensatedDualAdd(dual.z, rho, residual.z)
                                                 : aug::ConeArgument(dual.z, rho, mu_z, residual.z));
    if (!(isfinite(q_y) && isfinite(q_z) && isfinite(radius) && isfinite(rho))) {
        const float invalid = q_y + q_z + radius + rho;
        return {{0.0f, invalid, invalid}, {0.0f, invalid, invalid, 0.0f, 0.0f, invalid}, 0.0};
    }
    const float norm = fmaxf(fabsf(q_y), fabsf(q_z)) > 1.e18f ? hypotf(q_y, q_z) : sqrtf(fmaf(q_y, q_y, q_z * q_z));
    if (norm <= radius) {
        return {{0.0f, mu_y * q_y, mu_z * q_z},
                {0.0f, rho * mu_y * mu_y, rho * mu_z * mu_z, 0.0f, 0.0f, 0.0f}, 0.0};
    }
    const float inv_n = 1.0f / norm;
    const float dy = q_y * inv_n, dz = q_z * inv_n;
    const float cs = rho * radius * inv_n;
    return {{0.0f, mu_y * radius * dy, mu_z * radius * dz},
            {0.0f, cs * mu_y * mu_y * dz * dz, cs * mu_z * mu_z * dy * dy,
             0.0f, 0.0f, -cs * mu_y * mu_z * dy * dz}, 0.0};
}

__device__ inline aug::TangentTerm EvaluateTangentD(
    Vec3 dual, float rho, Vec3 residual, float normal_impulse, float mu_first, float mu_second) {
    if (rho <= 0.0f) return {};
    const double scale = fmaxf(mu_first, mu_second);
    const double radius = (normal_impulse < 0.0f ? 0.0 : double(normal_impulse)) * fmax(scale, 0.0);
    if (radius == 0.0) return {};
    const bool iso = mu_first == mu_second && mu_first > 0.0f;
    const double mu_y = iso ? 1.0 : (mu_first <= 0.0f ? 0.0 : double(mu_first) / scale);
    const double mu_z = iso ? 1.0 : (mu_second <= 0.0f ? 0.0 : double(mu_second) / scale);
    const double q_y = mu_y == 0.0 ? 0.0 : (iso ? double(dual.y) + double(rho) * residual.y
                                                : math::Quotient(double(dual.y), mu_y) + double(rho) * mu_y * residual.y);
    const double q_z = mu_z == 0.0 ? 0.0 : (iso ? double(dual.z) + double(rho) * residual.z
                                                : math::Quotient(double(dual.z), mu_z) + double(rho) * mu_z * residual.z);
    if (!(isfinite(q_y) && isfinite(q_z) && isfinite(radius) && isfinite(double(rho)))) {
        const float invalid = float(q_y + q_z + radius + double(rho));
        return {{0.0f, invalid, invalid}, {0.0f, invalid, invalid, 0.0f, 0.0f, invalid}, 0.0};
    }
    const double norm_sq = q_y * q_y + q_z * q_z;
    if (norm_sq <= radius * radius) {
        return {{0.0f, float(mu_y * q_y), float(mu_z * q_z)},
                {0.0f, float(double(rho) * mu_y * mu_y), float(double(rho) * mu_z * mu_z), 0.0f, 0.0f, 0.0f}, 0.0};
    }
    const double norm = sqrt(norm_sq);
    const double dy = q_y / norm, dz = q_z / norm;
    const double cs = double(rho) * radius / norm;
    return {{0.0f, float(mu_y * radius * dy), float(mu_z * radius * dz)},
            {0.0f, float(cs * mu_y * mu_y * dz * dz), float(cs * mu_z * mu_z * dy * dy),
             0.0f, 0.0f, float(-cs * mu_y * mu_z * dy * dz)}, 0.0};
}

__device__ inline aug::TangentTerm ResponseHead(const System& a, const Head& h, Law law, Vec3 y, Vec3 r) {
    if (law.elliptic) {
        Vec3 k, s;
        CachedEllipticResponse(h, k, s);
        return EvaluateEllipticFast(y, k, s, r, law.mu);
    }
    const bool high_prec = (a.p.total_particle_count | a.p.total_grid_count) != 0u;
    aug::ScalarTerm normal{};
    if (high_prec) {
        const auto resp = aug::ComputeScalarResponse(h.penalty, law.compliance.x);
        const double x = resp.dual_scale * y.x + resp.residual_scale * r.x;
        normal.impulse = float(x < law.lower ? double(law.lower) : (x > law.upper ? double(law.upper) : x));
        normal.curvature = float((x != x) ? x : (law.lower < law.upper && x >= law.lower && x <= law.upper ? resp.residual_scale : 0.0));
    } else if (law.compliance.x == 0.0f && h.penalty > 0.0f) {
        const float x = CompensatedDualAdd(y.x, h.penalty, r.x);
        normal.impulse = x < law.lower ? law.lower : (x > law.upper ? law.upper : x);
        normal.curvature = (x != x) ? x : (law.lower < law.upper && x >= law.lower && x <= law.upper ? h.penalty : 0.0f);
    } else {
        normal = aug::EvaluateScalarImpulse(y.x, h.penalty, r.x, law.compliance.x,
            law.lower, law.upper, aug::ComputeFloatScalarResponse(h.penalty, law.compliance.x));
    }
    aug::TangentTerm result{};
    if (law.cone) {
        result = high_prec
            ? EvaluateTangentD(y, h.tangent_penalty, r, y.x, law.mu, law.secondary)
            : EvaluateTangentFast(y, h.tangent_penalty, r, y.x, law.mu, law.secondary);
    }
    result.impulse.x = normal.impulse;
    result.curvature.xx = normal.curvature;
    return result;
}

__device__ inline double BallPotentialChange2(double q0, double q1, double d0, double d1, double k, double radius) {
    if (k <= 0.0 || radius == 0.0) return 0.0;
    const double a0 = q0 - k * d0, a1 = q1 - k * d1;
    const double start = q0 * q0 + q1 * q1;
    const double end = a0 * a0 + a1 * a1;
    const double stick = -(d0 * (q0 - 0.5 * k * d0) + d1 * (q1 - 0.5 * k * d1));
    if (!(start <= DBL_MAX && end <= DBL_MAX && radius >= 0.0)) return NAN;
    if (radius == DBL_MAX) return stick;
    const double r2 = radius * radius;
    if (start <= r2 && end <= r2) return stick;
    const double before = sqrt(start), after = sqrt(end);
    if (before <= radius && after <= radius) return stick;
    if (before >= radius && after >= radius) return stick * (2.0 * radius / (before + after));
    const double excess = fmax(before, after) - radius;
    const double slip = 0.5 * excess * excess / k;
    return after > before ? stick - slip : stick + slip;
}

__device__ inline double PotentialHead(const Head& h, Law law, Vec3 y, Vec3 r, double dx, double dy, double dz) {
    if (law.elliptic) {
        Vec3 k, s;
        CachedEllipticResponse(h, k, s);
        return EllipticPotentialFast(y, k, s, r, dx, dy, dz, law.mu);
    }
    double change = ScalarPotentialChangeD(y.x, h.penalty, r.x, dx, law.compliance.x, law.lower,
        law.upper, aug::ComputeScalarResponse(h.penalty, law.compliance.x));
    if (law.cone && h.tangent_penalty > 0.0f && y.x > 0.0f) {
        const float scale = fmaxf(law.mu, law.secondary);
        if (scale > 0.0f) {
            const bool iso = law.mu == law.secondary && law.mu > 0.0f;
            const double mu_y = iso ? 1.0 : (law.mu <= 0.0f ? 0.0 : double(law.mu) / scale);
            const double mu_z = iso ? 1.0 : (law.secondary <= 0.0f ? 0.0 : double(law.secondary) / scale);
            const double q0 = mu_y == 0.0 ? 0.0 : (iso ? double(y.y) + double(h.tangent_penalty) * r.y
                                                       : math::Quotient(double(y.y), mu_y) + double(h.tangent_penalty) * mu_y * r.y);
            const double q1 = mu_z == 0.0 ? 0.0 : (iso ? double(y.z) + double(h.tangent_penalty) * r.z
                                                       : math::Quotient(double(y.z), mu_z) + double(h.tangent_penalty) * mu_z * r.z);
            change += BallPotentialChange2(q0, q1, mu_y * dy, mu_z * dz, double(h.tangent_penalty), double(y.x) * scale);
        }
    }
    return change;
}

__device__ inline float Along(float impulse, float velocity) {
    return impulse > 0 ? velocity : impulse < 0 ? -velocity : 0;
}

__device__ inline float2 Defect(Law law, Vec3 f, Vec3 r, float weight, float normal, float tangent) {
    if (!Finite(f) || !Finite(r)) return {FLT_MAX, FLT_MAX};
    const Vec3 v{law.compliance.x * f.x - r.x, law.compliance.y * f.y - r.y, law.compliance.z * f.z - r.z};
    if (law.elliptic) {
        const float rho = 1.0f / fmaxf(law.compliance.x, weight);
        const float tc = fminf(law.compliance.y, law.compliance.z);
        const float sx = 1.0f / fmaf(rho, law.compliance.x, 1.0f);
        const float sy = 1.0f / fmaf(rho, tc, 1.0f);
        const Vec3 k{rho * sx,
                     law.compliance.y == tc ? rho * sy : rho * sy * (tc / law.compliance.y),
                     law.compliance.z == tc ? rho * sy : rho * sy * (tc / law.compliance.z)};
        const Vec3 s{sx, sy, sy};
        const auto next = EvaluateEllipticFast(f, k, s, r, law.mu);
        return {fabsf(next.impulse.x - f.x) / k.x,
                fmaxf(fabsf(next.impulse.y - f.y) / k.y, fabsf(next.impulse.z - f.z) / k.z)};
    }
    if (law.cone) {
        if (!(normal >= 0.0f && normal <= FLT_MAX && tangent >= 0.0f && tangent <= FLT_MAX &&
              law.mu >= 0.0f && law.mu <= FLT_MAX && law.secondary >= 0.0f && law.secondary <= FLT_MAX &&
              Finite(v)))
            return {FLT_MAX, FLT_MAX};
        const float np = constraint::ProjectedContactNormal(normal, -v.x, f.x);
        const float nv = normal > 0.0f ? fabsf(f.x - np) * normal
                                       : (f.x > 0.0f ? fabsf(v.x) : fmaxf(-v.x, 0.0f));
        // Form the natural-map difference before rounding nearly equal impulses to storage precision.
        const bool iso = law.mu == law.secondary && law.mu > 0.0f;
        const double mu = fmaxf(law.mu, law.secondary);
        const double scale_y = iso ? 1.0 : (mu > 0.0 ? law.mu / mu : 0.0);
        const double scale_z = iso ? 1.0 : (mu > 0.0 ? law.secondary / mu : 0.0);
        const double y = iso ? double(f.y) : (scale_y > 0.0 ? f.y / scale_y : 0.0);
        const double z = iso ? double(f.z) : (scale_z > 0.0 ? f.z / scale_z : 0.0);
        const double a = y * tangent - scale_y * v.y, b = z * tangent - scale_z * v.z;
        const double norm_sq = a * a + b * b;
        const double radius = fmax(mu * f.x * tangent, 0.0);
        float friction;
        if (norm_sq <= radius * radius) {
            const float syv = float(scale_y * v.y), szv = float(scale_z * v.z);
            friction = sqrtf(fmaf(syv, syv, szv * szv));
        } else {
            const double norm = sqrt(norm_sq);
            const double factor = norm > 0.0 ? radius / norm : 1.0;
            const double dy = y * tangent - a * factor, dz = z * tangent - b * factor;
            friction = float(sqrt(dy * dy + dz * dz));
        }
        return {fmaxf(nv, Along(f.x, v.x)),
                fmaxf(friction, fmaxf(Along(f.y, v.y), Along(f.z, v.z)))};
    }
    const float width = weight + law.compliance.x;
    const float gap = v.x > 0 ? f.x - law.lower : law.upper - f.x;
    return {width > 0 ? fminf(fabsf(v.x), width * gap) : gap > 0 ? fabsf(v.x) : 0, 0};
}

__device__ inline double Radius(const Head& h, float pressure) {
    return h.secondary < FLT_MAX
        ? fmax(double(h.mu) * pressure + h.secondary, 0.0) : DBL_MAX;
}

__device__ inline double ShearPenalty(const Head& h, float compliance) {
    return compliance > 0 && h.weight <= 128.0 * compliance ? 2.0 / compliance : h.penalty;
}

__device__ inline aug::BallTerm<kDev> Deviator(const System& a, const Head& h, float pressure) {
    const auto& st = a.s.stress[h.slot];
    if (st.compliance == FLT_MAX) return {};
    double y[kDev], r[kDev];
    for (uint32_t i = 0; i < kDev; ++i) {
        y[i] = a.lambda[h.slot + 1 + i];
        r[i] = st.residual[i];
    }
    const double rho = ShearPenalty(h, st.compliance);
    return aug::EvaluateBall(y, rho, r, double(st.compliance), Radius(h, pressure));
}

__device__ inline void StoreDeviator(const System& a, Head& h, float pressure) {
    auto& st = a.s.stress[h.slot];
    if (st.compliance == FLT_MAX) {
        for (uint32_t k = 0; k < kDev; ++k) st.impulse[k] = st.radial[k] = 0.0f;
        st.shear = 0.0f;
        return;
    }
    const float rho = float(ShearPenalty(h, st.compliance));
    const auto resp = aug::ComputeFloatScalarResponse(rho, st.compliance);
    const float radius = h.secondary < FLT_MAX ? fmaxf(fmaf(h.mu, pressure, h.secondary), 0.0f) : FLT_MAX;
    if (radius == 0.0f) {
        for (uint32_t k = 0; k < kDev; ++k) st.impulse[k] = st.radial[k] = 0.0f;
        st.shear = 0.0f;
        return;
    }
    float x[kDev], len_sq = 0.0f;
    for (uint32_t k = 0; k < kDev; ++k) {
        x[k] = fmaf(resp.residual_scale, st.residual[k], resp.dual_scale * a.lambda[h.slot + 1 + k]);
        len_sq = fmaf(x[k], x[k], len_sq);
    }
    const float len = sqrtf(len_sq);
    if (radius == FLT_MAX || len <= radius) {
        for (uint32_t k = 0; k < kDev; ++k) {
            st.impulse[k] = x[k];
            st.radial[k] = 0.0f;
        }
        st.shear = resp.residual_scale;
        return;
    }
    const float inv = 1.0f / len;
    st.shear = resp.residual_scale * (radius * inv);
    for (uint32_t k = 0; k < kDev; ++k) {
        const float dir = x[k] * inv;
        st.radial[k] = dir;
        st.impulse[k] = radius * dir;
    }
}

enum class Vector { State, Search, Step };

__device__ inline float ForwardDeltaScalar(const System& a, const Head& h, bool step) {
    float value = 0.0f;
    for (uint32_t i = h.first; i < h.End(); ++i) {
        const auto& t = a.s.terms[i];
        if (a.IsDense(t.owner)) {
            const auto& b = a.s.dense[t.owner - a.p.total_particle_count];
            if (!b.dimension) continue;
            const auto span = t.span;
            if (span.single != 0) {
                const auto& x = b.x[span.first];
                value = fmaf(span.single, step ? x.step : x.d, value);
                continue;
            }
            for (uint32_t d = span.first; d < span.end; ++d) {
                const auto& x = b.x[d];
                value = fmaf(a.ColumnReduced(t, h, d, x.root).x, step ? x.step : x.d, value);
            }
        } else {
            const auto& x = a.PointAt(a.PointId(t.owner));
            value += Dotf(t.j[0], step ? x.step : x.d);
        }
    }
    return value;
}

__device__ inline float ForwardStateScalar(const System& a, const Head& h) {
    double value = 0.0;
    for (uint32_t i = h.first; i < h.End(); ++i) {
        const auto& t = a.s.terms[i];
        if (a.IsDense(t.owner)) {
            const auto& b = a.s.dense[t.owner - a.p.total_particle_count];
            if (!b.dimension && a.position) continue;
            const auto span = t.span;
            if (span.single != 0) {
                const auto& x = b.x[span.first];
                value += double(span.single) * (double(x.u) + x.tail);
                continue;
            }
            for (uint32_t d = span.first; d < span.end; ++d) {
                const auto& x = b.x[d];
                value += double(a.ColumnReduced(t, h, d, x.root).x) * (double(x.u) + x.tail);
            }
        } else {
            const auto& x = a.PointAt(a.PointId(t.owner));
            value += Dot(t.j[0], x.u) + Dot(t.j[0], x.tail);
        }
    }
    return float(double(h.rhs.x) - value);
}

static __device__ __noinline__ void ForwardDeltaStress(const System& a, const Head& h, bool step, float* out) {
    float values[kAxes]{};
    for (uint32_t i = h.first; i < h.End(); ++i) {
        const auto& t = a.s.terms[i];
        const auto& x = a.PointAt(a.PointId(t.owner));
        const Vec3 u = step ? x.step : x.d;
        values[0] += Dotf(t.j[0], u);
        for (uint32_t k = 1; k < kAxes; ++k) values[k] += Dotf(StressColumn(t.j[0], k), u);
    }
    for (uint32_t k = 0; k < kAxes; ++k) out[k] = values[k];
}

__device__ inline Vec3 ForwardDelta3(const System& a, const Head& h, bool step) {
    Vec3 v{};
    for (uint32_t i = h.first; i < h.End(); ++i) {
        const auto& t = a.s.terms[i];
        if (a.IsDense(t.owner)) {
            const auto& b = a.s.dense[t.owner - a.p.total_particle_count];
            if (!b.dimension) continue;
            const auto span = t.span;
            if (span.single != 0) {
                const auto& x = b.x[span.first];
                v.x = fmaf(span.single, step ? x.step : x.d, v.x);
                continue;
            }
            for (uint32_t d = span.first; d < span.end; ++d) {
                const auto& x = b.x[d];
                const float u = step ? x.step : x.d;
                const Vec3 j = a.ColumnReduced(t, h, d, x.root);
                v.x = fmaf(j.x, u, v.x);
                v.y = fmaf(j.y, u, v.y);
                v.z = fmaf(j.z, u, v.z);
            }
        } else {
            const auto& x = a.PointAt(a.PointId(t.owner));
            const Vec3 u = step ? x.step : x.d;
            v.x += Dotf(t.j[0], u);
            v.y += Dotf(t.j[1], u);
            v.z += Dotf(t.j[2], u);
        }
    }
    return v;
}

__device__ inline void ForwardDelta(const System& a, const Head& h, bool step, float* out) {
    const uint32_t axes = a.Axes(h);
    if (axes == 1) {
        out[0] = ForwardDeltaScalar(a, h, step);
        out[1] = out[2] = 0.0f;
        return;
    }
    if (axes == 3) {
        const Vec3 v = ForwardDelta3(a, h, step);
        out[0] = v.x; out[1] = v.y; out[2] = v.z;
        return;
    }
    ForwardDeltaStress(a, h, step, out);
}

static __device__ __noinline__ void ForwardStateMulti(const System& a, Head& h) {
    const uint32_t axes = a.Axes(h);
    double values[kAxes]{};
    for (uint32_t i = h.first; i < h.End(); ++i) {
        const auto& t = a.s.terms[i];
        if (a.IsDense(t.owner)) {
            const auto& b = a.s.dense[t.owner - a.p.total_particle_count];
            if (!b.dimension && a.position) continue;
            const auto span = t.span;
            if (span.single != 0) {
                const auto& x = b.x[span.first];
                values[0] += double(span.single) * (double(x.u) + x.tail);
                continue;
            }
            for (uint32_t d = span.first; d < span.end; ++d) {
                const auto& x = b.x[d];
                const double u = double(x.u) + x.tail;
                const Vec3 j = a.ColumnReduced(t, h, d, x.root);
                values[0] += double(j.x) * u;
                values[1] += double(j.y) * u;
                values[2] += double(j.z) * u;
            }
        } else {
            const auto& x = a.PointAt(a.PointId(t.owner));
            values[0] += Dot(t.j[0], x.u) + Dot(t.j[0], x.tail);
            if (axes == 3) {
                values[1] += Dot(t.j[1], x.u) + Dot(t.j[1], x.tail);
                values[2] += Dot(t.j[2], x.u) + Dot(t.j[2], x.tail);
            } else if (axes == kAxes) {
                for (uint32_t k = 1; k < kAxes; ++k) {
                    const auto j = StressColumn(t.j[0], k);
                    values[k] += Dot(j, x.u) + Dot(j, x.tail);
                }
            }
        }
    }
    h.residual[0] = float(double(a.Rhs(h, 0)) - values[0]);
    if (axes == 3) {
        h.residual[1] = float(double(a.Rhs(h, 1)) - values[1]);
        h.residual[2] = float(double(a.Rhs(h, 2)) - values[2]);
    } else if (axes == kAxes) {
        h.residual[1] = h.residual[2] = 0.0f;
        auto& st = a.s.stress[h.slot];
        for (uint32_t k = 0; k < kDev; ++k)
            st.residual[k] = float(double(a.Rhs(h, k + 1)) - values[k + 1]);
    }
}

__device__ inline void ForwardStateHead(const System& a, Head& h) {
    if (a.Axes(h) == 1) {
        h.residual[0] = ForwardStateScalar(a, h);
        h.residual[1] = h.residual[2] = 0.0f;
        return;
    }
    ForwardStateMulti(a, h);
}

// A row owns a unique slot in each incident block, including after signed endpoint folding.
__device__ inline void Mark(const System& a, const Head& h) {
    bool applied = h.impulse[0] || h.impulse[1] || h.impulse[2];
    if (a.Axes(h) == kAxes) {
        const auto& st = a.s.stress[h.slot];
        applied |= st.impulse[0] || st.impulse[1] || st.impulse[2] || st.impulse[3] || st.impulse[4];
    }
    const uint32_t flags = (applied ? kForce : 0u) | ((h.hflags & kHeadCurved) ? kCurved : 0u);
    for (uint32_t t = h.first; t < h.End(); ++t) a.s.live[a.s.terms[t].reverse] = flags;
}

static __device__ __noinline__ bool EvaluateMulti(const System& a, Head& h, bool moved) {
    if (moved) ForwardStateMulti(a, h);
    const auto y = Dual(a, h);
    const auto term = ResponseHead(a, h, ReadLaw(a, h), y, Load3(h.residual));
    const auto& c = term.curvature;
    const auto& old = h.curvature;
    const bool changed = old.xx != c.xx || old.yy != c.yy || old.zz != c.zz ||
                         old.xy != c.xy || old.xz != c.xz || old.yz != c.yz;
    h.curvature = c;
    Store3(h.impulse, term.impulse);
    bool curved = c.xx || c.yy || c.zz;
    if (a.Axes(h) == kAxes) {
        StoreDeviator(a, h, y.x);
        curved |= a.s.stress[h.slot].shear != 0.0f;
    }
    if (curved) h.hflags |= kHeadCurved;
    else h.hflags &= ~kHeadCurved;
    Mark(a, h);
    return changed;
}

__device__ inline bool Evaluate(const System& a, Head& h, bool moved) {
    if (!a.position && (h.hflags & kHeadFixed)) {
        h.impulse[0] = h.lower;
        h.residual[0] = 0.0f;
        h.hflags &= ~kHeadCurved;
        const uint32_t flags = h.lower != 0.0f ? kForce : 0u;
        for (uint32_t t = h.first; t < h.End(); ++t) a.s.live[a.s.terms[t].reverse] = flags;
        return false;
    }
    if (a.Axes(h) != 1) return EvaluateMulti(a, h, moved);
    if (moved) h.residual[0] = ForwardStateScalar(a, h);
    const bool bilateral = (h.hflags & kHeadBilateral) != 0;
    if (bilateral && h.weight == 0.0f) {
        const bool changed = h.curvature.xx != 0.0f;
        if (changed) h.curvature.xx = 0.0f;
        h.impulse[0] = 0.0f;
        h.hflags &= ~kHeadCurved;
        for (uint32_t t = h.first; t < h.End(); ++t) a.s.live[a.s.terms[t].reverse] = 0u;
        return changed;
    }
    const float y = a.lambda[h.slot];
    const float comp = a.position
        ? (bilateral ? a.p.loop_position_reg * h.weight : 0.0f) : h.compliance_x;
    const float lo = a.position ? (bilateral ? -FLT_MAX : 0.0f) : h.lower;
    const float hi = a.position ? FLT_MAX : h.upper;
    if (y == 0.0f && comp == 0.0f && lo == 0.0f && h.residual[0] <= 0.0f) {
        const bool changed = h.curvature.xx != 0.0f;
        if (changed) h.curvature.xx = 0.0f;
        h.impulse[0] = 0.0f;
        h.hflags &= ~kHeadCurved;
        for (uint32_t t = h.first; t < h.End(); ++t) a.s.live[a.s.terms[t].reverse] = 0u;
        return changed;
    }
    const auto normal = aug::EvaluateScalarImpulse(y, h.penalty, h.residual[0], comp, lo, hi,
        aug::ComputeFloatScalarResponse(h.penalty, comp));
    const bool changed = h.curvature.xx != normal.curvature;
    if (changed) h.curvature.xx = normal.curvature;
    h.impulse[0] = normal.impulse;
    if (normal.curvature != 0.0f) h.hflags |= kHeadCurved;
    else h.hflags &= ~kHeadCurved;
    const uint32_t flags = (normal.impulse != 0.0f ? kForce : 0u) | (normal.curvature != 0.0f ? kCurved : 0u);
    for (uint32_t t = h.first; t < h.End(); ++t) a.s.live[a.s.terms[t].reverse] = flags;
    return changed;
}

static __device__ __noinline__ void RowProductStress(const System& a, Head& h, bool step) {
    float j[kAxes];
    ForwardDeltaStress(a, h, step, j);
    auto& st = a.s.stress[h.slot];
    h.product[0] = h.curvature.xx * j[0];
    float radial = 0;
    for (uint32_t k = 0; k < kDev; ++k) radial = fmaf(st.radial[k], j[k + 1], radial);
    for (uint32_t k = 0; k < kDev; ++k)
        st.product[k] = st.shear * fmaf(-radial, st.radial[k], j[k + 1]);
}

__device__ inline void RowProduct(const System& a, Head& h, Vector v) {
    if (!(h.hflags & kHeadCurved)) return;
    const uint32_t axes = a.Axes(h);
    const bool step = v == Vector::Step;
    if (axes == 1) {
        h.product[0] = h.curvature.xx * ForwardDeltaScalar(a, h, step);
        h.product[1] = h.product[2] = 0.0f;
        return;
    }
    if (axes == 3) {
        Store3(h.product, h.curvature.Multiply(ForwardDelta3(a, h, step)));
        return;
    }
    RowProductStress(a, h, step);
}

static __device__ inline void ForwardDelta3Double(const System& a, const Head& h, double out[3]) {
    double vx = 0.0, vy = 0.0, vz = 0.0;
    for (uint32_t i = h.first; i < h.End(); ++i) {
        const auto& t = a.s.terms[i];
        if (a.IsDense(t.owner)) {
            const auto& b = a.s.dense[t.owner - a.p.total_particle_count];
            if (!b.dimension) continue;
            const auto span = t.span;
            if (span.single != 0) {
                vx += double(span.single) * double(b.x[span.first].step);
                continue;
            }
            for (uint32_t d = span.first; d < span.end; ++d) {
                const auto& x = b.x[d];
                const double u = double(x.step);
                const Vec3 j = a.ColumnReduced(t, h, d, x.root);
                vx += double(j.x) * u;
                vy += double(j.y) * u;
                vz += double(j.z) * u;
            }
        } else {
            const auto& x = a.PointAt(a.PointId(t.owner));
            vx += Dot(t.j[0], x.step);
            vy += Dot(t.j[1], x.step);
            vz += Dot(t.j[2], x.step);
        }
    }
    out[0] = vx; out[1] = vy; out[2] = vz;
}

static __device__ __noinline__ double RowChangeMulti(const System& a, Head& h, float scale) {
    double d0, d1, d2;
    if (a.vertices.layout.elements && a.Axes(h) == 3) {
        double jd[3];
        ForwardDelta3Double(a, h, jd);
        d0 = jd[0] * double(scale);
        d1 = jd[1] * double(scale);
        d2 = jd[2] * double(scale);
    } else {
        if (scale == 1) {
            float j[kAxes];
            ForwardDelta(a, h, true, j);
            Store3(h.product, Load3(j));
            if (a.Axes(h) == kAxes) {
                auto& st = a.s.stress[h.slot];
                for (uint32_t k = 0; k < kDev; ++k) st.product[k] = j[k + 1];
            }
        }
        d0 = double(h.product[0]) * double(scale);
        d1 = double(h.product[1]) * double(scale);
        d2 = double(h.product[2]) * double(scale);
    }
    if (!a.position && (h.hflags & kHeadFixed)) return -d0 * double(h.impulse[0]);
    const Vec3 y = Dual(a, h);
    double value = PotentialHead(h, ReadLaw(a, h), y, Load3(h.residual), d0, d1, d2);
    if (a.Axes(h) == kAxes) {
        const auto& st = a.s.stress[h.slot];
        const float r = st.compliance;
        if (r == FLT_MAX) return value;
        const auto response = aug::ComputeScalarResponse(ShearPenalty(h, r), r);
        double q[kDev], drop[kDev];
        for (uint32_t i = 0; i < kDev; ++i) {
            q[i] = response.dual_scale * a.lambda[h.slot + i + 1] + response.residual_scale * st.residual[i];
            drop[i] = double(scale) * st.product[i];
        }
        value += aug::BallPotentialChange(q, drop, response.residual_scale, Radius(h, y.x));
    }
    return value;
}

__device__ inline double RowChange(const System& a, Head& h, float scale) {
    if (a.Axes(h) != 1) return RowChangeMulti(a, h, scale);
    double drop;
    if (a.vertices.layout.elements) {
        double v = 0.0;
        for (uint32_t i = h.first; i < h.End(); ++i) {
            const auto& t = a.s.terms[i];
            if (a.IsDense(t.owner)) {
                const auto& b = a.s.dense[t.owner - a.p.total_particle_count];
                if (!b.dimension) continue;
                const auto span = t.span;
                if (span.single != 0) v += double(span.single) * double(b.x[span.first].step);
                else for (uint32_t d = span.first; d < span.end; ++d)
                    v += double(a.ColumnReduced(t, h, d, b.x[d].root).x) * double(b.x[d].step);
            } else {
                v += Dot(t.j[0], a.PointAt(a.PointId(t.owner)).step);
            }
        }
        drop = v * double(scale);
    } else {
        if (scale == 1) h.product[0] = ForwardDeltaScalar(a, h, true);
        drop = double(h.product[0]) * double(scale);
    }
    if (!a.position && (h.hflags & kHeadFixed)) return -drop * double(h.impulse[0]);
    const bool bilateral = (h.hflags & kHeadBilateral) != 0;
    if (bilateral && h.weight == 0.0f) return 0.0;
    const float y = a.lambda[h.slot];
    const float comp = a.position
        ? (bilateral ? a.p.loop_position_reg * h.weight : 0.0f) : h.compliance_x;
    const float lo = a.position ? (bilateral ? -FLT_MAX : 0.0f) : h.lower;
    const float hi = a.position ? FLT_MAX : h.upper;
    if (y == 0.0f && comp == 0.0f && lo == 0.0f && h.residual[0] <= 0.0f && double(h.residual[0]) - drop <= 0.0)
        return 0.0;
    return ScalarPotentialChangeD(y, h.penalty, h.residual[0], drop,
        comp, lo, hi, aug::ComputeScalarResponse(h.penalty, comp));
}

static __device__ __noinline__ Vec3 CheckLawMulti(const System& a, const Head& h) {
    const auto law = ReadLaw(a, h);
    const Vec3 f = Load3(h.impulse), r = Load3(h.residual);
    auto error = Defect(law, f, r, h.weight, h.normal, h.tangent);
    if (a.Axes(h) == kAxes) {
        const auto& st = a.s.stress[h.slot];
        const auto next = Deviator(a, h, f.x);
        double stress = 0;
        for (uint32_t i = 0; i < kDev; ++i) {
            const double delta = double(next.impulse[i]) - st.impulse[i];
            stress += delta * delta;
        }
        float velocity = 0;
        for (uint32_t i = h.first; i < h.End(); ++i) {
            const auto& term = a.s.terms[i];
            const auto& x = a.PointAt(a.PointId(term.owner));
            if (x.mass) velocity = fmaxf(velocity, sqrtf(term.j[0].LengthSq()) / x.mass);
        }
        error.x = velocity * float(sqrt(stress) + error.x / fmaxf(h.weight + law.compliance.x, FLT_MIN));
    }
    const float defect = fmaxf(error.x, error.y);
    return law.contact ? Vec3{error.x, error.y, 0} : Vec3{0, 0, defect};
}

__device__ inline Vec3 CheckLaw(const System& a, const Head& h) {
    if (a.Axes(h) != 1) return CheckLawMulti(a, h);
    const float fx = h.impulse[0], rx = h.residual[0];
    if (!isfinite(fx) || !isfinite(rx)) return (h.hflags & kHeadContact) ? Vec3{FLT_MAX, 0, 0} : Vec3{0, 0, FLT_MAX};
    const bool bilateral = (h.hflags & kHeadBilateral) != 0;
    if (bilateral && h.weight == 0.0f) return {};
    const float comp = a.position
        ? (bilateral ? a.p.loop_position_reg * h.weight : 0.0f) : h.compliance_x;
    const float lo = a.position ? (bilateral ? -FLT_MAX : 0.0f) : h.lower;
    const float hi = a.position ? FLT_MAX : h.upper;
    const float vx = comp * fx - rx;
    const float width = h.weight + comp;
    const float gap = vx > 0 ? fx - lo : hi - fx;
    const float err = bilateral ? fabsf(vx)
        : (width > 0 ? fminf(fabsf(vx), width * gap) : gap > 0 ? fabsf(vx) : 0);
    return (h.hflags & kHeadContact) ? Vec3{err, 0, 0} : Vec3{0, 0, err};
}

static __device__ __noinline__ Vec3 AdvanceMulti(const System& a, Head& h, bool& projected) {
    const auto law = ReadLaw(a, h);
    const auto y = Dual(a, h);
    Vec3 f = Load3(h.impulse);
    const bool need_cone = f.x < y.x ||
        (f.x > y.x && !(law.mu == law.secondary && law.mu > 0.0f &&
                        h.curvature.yy == h.tangent_penalty &&
                        h.curvature.zz == h.tangent_penalty &&
                        h.curvature.yz == 0.0f));
    if (law.cone && !law.elliptic && need_cone) {
        const bool high_prec = (a.p.total_particle_count | a.p.total_grid_count) != 0u;
        const auto t = high_prec
            ? EvaluateTangentD(y, h.tangent_penalty, Load3(h.residual), f.x, law.mu, law.secondary)
            : EvaluateTangentFast(y, h.tangent_penalty, Load3(h.residual), f.x, law.mu, law.secondary);
        projected |= f.y != t.impulse.y || f.z != t.impulse.z;
        h.impulse[1] = f.y = t.impulse.y;
        h.impulse[2] = f.z = t.impulse.z;
    }
    if (a.Axes(h) == kAxes && f.x != y.x && law.mu > 0) {
        StoreDeviator(a, h, f.x);
        projected = true;
    }
    if (projected) Mark(a, h);
    if (a.Axes(h) == kAxes) {
        a.lambda[h.slot] = h.impulse[0];
        const auto& st = a.s.stress[h.slot];
        for (uint32_t k = 0; k < kDev; ++k) a.lambda[h.slot + 1 + k] = st.impulse[k];
    } else {
        h.product[0] = h.impulse[0] - y.x;
        h.product[1] = h.impulse[1] - y.y;
        h.product[2] = h.impulse[2] - y.z;
        for (uint32_t k = 0; k < a.Axes(h); ++k) a.lambda[a.Axis(h, k)] = h.impulse[k];
    }
    const Vec3 error = CheckLawMulti(a, h);
    const float defect = MaxAbs(error);
    const float cap = MaxPenaltyScale(h.count);
    if (defect > a.p.velocity_tolerance && defect > 0.20f * h.previous && !law.elliptic) {
        if (h.weight > 0 && (!law.cone || error.x > a.p.velocity_tolerance))
            h.penalty = fmaxf(h.penalty, fminf(4 * h.penalty, cap / h.weight));
        if (law.cone && h.tangent_weight > 0 && error.y > a.p.velocity_tolerance)
            h.tangent_penalty = fminf(4 * h.tangent_penalty, cap / h.tangent_weight);
    }
    h.previous = defect;
    if (!a.position && a.p.measure_contact_residual) a.s.penalty[h.slot] = h.penalty;
    return error;
}

// Close the non-associated radius before measuring the physical map and gathering momentum.
__device__ inline Vec3 Advance(const System& a, Head& h, bool& projected) {
    if (a.Axes(h) != 1) return AdvanceMulti(a, h, projected);
    if (!a.position && (h.hflags & kHeadFixed)) {
        if (a.lambda[h.slot] != h.lower) a.lambda[h.slot] = h.lower;
        if (a.p.measure_contact_residual) a.s.penalty[h.slot] = h.penalty;
        return {};
    }
    const float y = a.lambda[h.slot];
    const float f = h.impulse[0];
    h.product[0] = f - y;
    if (f != y) a.lambda[h.slot] = f;
    const Vec3 error = CheckLaw(a, h);
    const float defect = fmaxf(error.x, error.z);
    const float cap = MaxPenaltyScale(h.count);
    if (defect > a.p.velocity_tolerance && defect > 0.20f * h.previous && h.weight > 0)
        h.penalty = fmaxf(h.penalty, fminf(4 * h.penalty, cap / h.weight));
    h.previous = defect;
    if (!a.position && a.p.measure_contact_residual) a.s.penalty[h.slot] = h.penalty;
    return error;
}

}  // namespace nuka::phi::pal
