#pragma once
// Backend-independent POD descriptors and analytic wrapping geometry for spatial and fixed tendons.

#include <cmath>
#include <cstdint>

#include "math/quat.hpp"
#include "math/transform.hpp"
#include "math/vec3.hpp"
#include "nk/solve/nk_row.hpp"

#if defined(__CUDACC__)
#define NUKA_TENDON_HD __host__ __device__
#else
#define NUKA_TENDON_HD
#endif

namespace nuka::nk {

inline constexpr uint32_t kTendonKindSpatial = 0u;
inline constexpr uint32_t kTendonKindFixed = 1u;

inline constexpr uint32_t kTendonItemSite = 0u;
inline constexpr uint32_t kTendonItemGeom = 1u;
inline constexpr uint32_t kTendonItemPulley = 2u;
inline constexpr uint32_t kTendonItemJoint = 3u;

inline constexpr uint32_t kTendonWrapSphere = 0u;
inline constexpr uint32_t kTendonWrapCylinder = 1u;

inline constexpr uint32_t kTendonFlagLimited = 1u << 0;
inline constexpr uint32_t kTendonFlagUnilateralSpring = 1u << 1;
inline constexpr uint32_t kTendonFlagHasFriction = 1u << 2;
inline constexpr uint32_t kTendonFlagHasElastic = 1u << 3;
inline constexpr uint32_t kTendonFlagMuJoCoLimit = 1u << 4;
inline constexpr uint32_t kTendonFlagMuJoCoFriction = 1u << 5;

inline constexpr uint32_t kTendonActMotor = 0u;
inline constexpr uint32_t kTendonActPosition = 1u;
inline constexpr uint32_t kTendonActVelocity = 2u;

inline constexpr uint32_t kTendonActHasCtrlRange = 1u << 0;
inline constexpr uint32_t kTendonActHasForceRange = 1u << 1;
inline constexpr uint32_t kTendonActPullOnly = 1u << 2;

inline constexpr uint32_t kInvalidTendonIndex = ~uint32_t(0);

// Site attachment point anchored on a static frame, free rigid body, or articulation link.
struct TendonSiteDesc {
    uint32_t owner_kind = kNkSideStatic;
    uint32_t owner_index = ~uint32_t(0);
    uint32_t link_index = ~uint32_t(0);
    uint32_t pad0 = 0u;
    math::Vec3 local_pos{};
    float pad1 = 0.0f;
};
static_assert(sizeof(TendonSiteDesc) == 32u, "TendonSiteDesc must be 32 bytes");

// Analytic sphere or cylinder wrapping obstacle attached to an owner frame.
struct TendonWrapGeomDesc {
    uint32_t geom_kind = kTendonWrapSphere;
    uint32_t owner_kind = kNkSideStatic;
    uint32_t owner_index = ~uint32_t(0);
    uint32_t link_index = ~uint32_t(0);
    math::Transform local_pose;
    float radius = 0.0f;
    float half_length = 0.0f;
    uint32_t pad[3] = {0u, 0u, 0u};
};
static_assert(sizeof(TendonWrapGeomDesc) == 64u, "TendonWrapGeomDesc must be 64 bytes");

// Flat path entry inside a tendon's routing or fixed-joint table.
struct TendonPathItem {
    uint32_t kind = kTendonItemSite;
    uint32_t index = ~uint32_t(0);
    uint32_t side_site = ~uint32_t(0);
    float coef = 1.0f;
};
static_assert(sizeof(TendonPathItem) == 16u, "TendonPathItem must be 16 bytes");

// Per-tendon routing metadata, dynamic owner pair, compliance, and limit parameters.
struct TendonDesc {
    uint32_t kind = kTendonKindSpatial;
    uint32_t item_offset = 0u;
    uint32_t item_count = 0u;
    uint32_t flags = 0u;
    uint32_t owner_a_kind = kNkSideStatic;
    uint32_t owner_a_index = ~uint32_t(0);
    uint32_t owner_b_kind = kNkSideStatic;
    uint32_t owner_b_index = ~uint32_t(0);
    uint32_t row_offset = 0u;
    uint32_t row_count = 0u;
    float stiffness = 0.0f;
    float damping = 0.0f;
    float spring_length[2] = {0.0f, 0.0f};
    float range[2] = {0.0f, 0.0f};
    float margin = 0.0f;
    float frictionloss = 0.0f;
    float solref_limit[2] = {0.02f, 1.0f};
    float solimp_limit[5] = {0.9f, 0.95f, 0.001f, 0.5f, 2.0f};
    float solref_friction[2] = {0.02f, 1.0f};
    float solimp_friction[5] = {0.9f, 0.95f, 0.001f, 0.5f, 2.0f};
};
static_assert(sizeof(TendonDesc) == 128u, "TendonDesc must be 128 bytes");

// Tendon-space actuator descriptor targeting one cooked tendon.
struct TendonActuatorDesc {
    uint32_t tendon_index = 0u;
    uint32_t mode = kTendonActMotor;
    uint32_t flags = 0u;
    uint32_t row_offset = 0u;
    float gear = 1.0f;
    float kp = 0.0f;
    float kv = 0.0f;
    float bias = 0.0f;
    float force_range[2] = {-1.0e30f, 1.0e30f};
    float ctrl_range[2] = {-1.0e30f, 1.0e30f};
    uint32_t pad[4] = {0u, 0u, 0u, 0u};
};
static_assert(sizeof(TendonActuatorDesc) == 64u, "TendonActuatorDesc must be 64 bytes");

// Deterministic per-tendon row slot offsets inside the [SpatialTendons] row band.
struct TendonRowSlots {
    uint32_t elastic = ~uint32_t(0);
    uint32_t limit_lower = ~uint32_t(0);
    uint32_t limit_upper = ~uint32_t(0);
    uint32_t friction = ~uint32_t(0);
};

NUKA_TENDON_HD inline TendonRowSlots ResolveTendonRowSlots(const TendonDesc& desc) {
    TendonRowSlots slots{};
    uint32_t cursor = desc.row_offset;
    if ((desc.flags & kTendonFlagHasElastic) != 0u) slots.elastic = cursor++;
    if ((desc.flags & kTendonFlagLimited) != 0u) {
        slots.limit_lower = cursor++;
        slots.limit_upper = cursor++;
    }
    if ((desc.flags & kTendonFlagHasFriction) != 0u) slots.friction = cursor++;
    return slots;
}

NUKA_TENDON_HD inline uint32_t CountTendonPassiveRows(uint32_t flags) {
    uint32_t rows = 0u;
    if ((flags & kTendonFlagHasElastic) != 0u) rows += 1u;
    if ((flags & kTendonFlagLimited) != 0u) rows += 2u;
    if ((flags & kTendonFlagHasFriction) != 0u) rows += 1u;
    return rows;
}

struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

NUKA_TENDON_HD inline Vec3d ToVec3d(math::Vec3 v) {
    return {double(v.x), double(v.y), double(v.z)};
}

NUKA_TENDON_HD inline math::Vec3 ToVec3f(Vec3d v) {
    return {float(v.x), float(v.y), float(v.z)};
}

NUKA_TENDON_HD inline Vec3d Sub3d(Vec3d a, Vec3d b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

NUKA_TENDON_HD inline Vec3d Add3d(Vec3d a, Vec3d b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

NUKA_TENDON_HD inline Vec3d Scale3d(Vec3d a, double s) {
    return {a.x * s, a.y * s, a.z * s};
}

NUKA_TENDON_HD inline double Dot3d(Vec3d a, Vec3d b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

NUKA_TENDON_HD inline Vec3d Cross3d(Vec3d a, Vec3d b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

NUKA_TENDON_HD inline double Norm3d(Vec3d a) {
    return sqrt(Dot3d(a, a));
}

NUKA_TENDON_HD inline Vec3d RotateQuat3d(math::Quat q, Vec3d v) {
    double qw = double(q.w), qx = double(q.x), qy = double(q.y), qz = double(q.z);
    const double n2 = qw * qw + qx * qx + qy * qy + qz * qz;
    if (n2 > 1.0e-24) {
        const double inv = 1.0 / sqrt(n2);
        qw *= inv; qx *= inv; qy *= inv; qz *= inv;
    } else {
        qw = 1.0; qx = qy = qz = 0.0;
    }
    const Vec3d qv{qx, qy, qz};
    const Vec3d t = Scale3d(Cross3d(qv, v), 2.0);
    return Add3d(v, Add3d(Scale3d(t, qw), Cross3d(qv, t)));
}

NUKA_TENDON_HD inline Vec3d InvRotateQuat3d(math::Quat q, Vec3d v) {
    double qw = double(q.w), qx = -double(q.x), qy = -double(q.y), qz = -double(q.z);
    const double n2 = qw * qw + qx * qx + qy * qy + qz * qz;
    if (n2 > 1.0e-24) {
        const double inv = 1.0 / sqrt(n2);
        qw *= inv; qx *= inv; qy *= inv; qz *= inv;
    } else {
        qw = 1.0; qx = qy = qz = 0.0;
    }
    const Vec3d qv{qx, qy, qz};
    const Vec3d t = Scale3d(Cross3d(qv, v), 2.0);
    return Add3d(v, Add3d(Scale3d(t, qw), Cross3d(qv, t)));
}

struct Wrap2DResult {
    bool active = false;
    double tx0 = 0.0;
    double ty0 = 0.0;
    double tx1 = 0.0;
    double ty1 = 0.0;
    double len0 = 0.0;
    double arc = 0.0;
    double len1 = 0.0;
    double tan0_x = 0.0;
    double tan0_y = 0.0;
    double tan1_x = 0.0;
    double tan1_y = 0.0;
};

// Exact FP64 2D circle tangent wrapping with optional sidesite branch disambiguation.
NUKA_TENDON_HD inline Wrap2DResult WrapCircle2D(
    double d0x, double d0y, double d1x, double d1y, double R,
    bool has_side, double dsx, double dsy) {
    Wrap2DResult out{};
    const double r0 = hypot(d0x, d0y);
    const double r1 = hypot(d1x, d1y);
    if (!(R > 1.0e-12) || r0 <= R || r1 <= R) return out;

    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double alpha0 = atan2(d0y, d0x);
    const double alpha1 = atan2(d1y, d1x);
    const double c0 = fmax(-1.0, fmin(1.0, R / r0));
    const double c1 = fmax(-1.0, fmin(1.0, R / r1));
    const double beta0 = acos(c0);
    const double beta1 = acos(c1);

    double dalpha_ccw = alpha1 - alpha0;
    while (dalpha_ccw < 0.0) dalpha_ccw += kTwoPi;
    while (dalpha_ccw >= kTwoPi) dalpha_ccw -= kTwoPi;
    const double dalpha_cw = dalpha_ccw > 0.0 ? (kTwoPi - dalpha_ccw) : 0.0;

    const double dtheta_ccw = dalpha_ccw - beta0 - beta1;
    const double dtheta_cw = dalpha_cw - beta0 - beta1;

    bool choose_ccw = true;
    const double side_norm = has_side ? hypot(dsx, dsy) : 0.0;
    if (has_side && side_norm > 1.0e-12) {
        const double mid_ccw = alpha0 + 0.5 * dalpha_ccw;
        const double mx = cos(mid_ccw);
        const double my = sin(mid_ccw);
        choose_ccw = (mx * dsx + my * dsy) >= 0.0;
        const double dtheta = choose_ccw ? dtheta_ccw : dtheta_cw;
        if (dtheta <= 0.0) return out;
    } else {
        if (dtheta_ccw <= 0.0 || dtheta_cw <= 0.0) return out;
        choose_ccw = dtheta_ccw <= dtheta_cw;
    }

    const double sign = choose_ccw ? 1.0 : -1.0;
    const double dtheta = choose_ccw ? dtheta_ccw : dtheta_cw;
    const double theta0 = alpha0 + sign * beta0;
    const double theta1 = alpha1 - sign * beta1;

    out.active = true;
    out.tx0 = R * cos(theta0);
    out.ty0 = R * sin(theta0);
    out.tx1 = R * cos(theta1);
    out.ty1 = R * sin(theta1);
    out.len0 = sqrt(fmax(0.0, r0 * r0 - R * R));
    out.len1 = sqrt(fmax(0.0, r1 * r1 - R * R));
    out.arc = R * dtheta;
    out.tan0_x = -sign * sin(theta0);
    out.tan0_y = sign * cos(theta0);
    out.tan1_x = -sign * sin(theta1);
    out.tan1_y = sign * cos(theta1);
    return out;
}

struct SpatialWrapResult {
    bool wrapped = false;
    double length = 0.0;
    Vec3d t0_world{};
    Vec3d t1_world{};
    Vec3d u0_world{};
    Vec3d u1_world{};
};

// Evaluates shortest tendon path between world anchors a and b over a sphere or cylinder.
NUKA_TENDON_HD inline SpatialWrapResult EvalSpatialSegment(
    Vec3d a, Vec3d b, bool has_geom, uint32_t geom_kind,
    const math::Transform& geom_pose, double radius,
    bool has_side, Vec3d side_world) {
    SpatialWrapResult res{};
    const Vec3d ab = Sub3d(b, a);
    const double straight_len = Norm3d(ab);
    if (!has_geom || !(radius > 1.0e-12)) {
        res.length = straight_len;
        if (straight_len > 1.0e-12) {
            res.u0_world = Scale3d(ab, 1.0 / straight_len);
            res.u1_world = res.u0_world;
        }
        return res;
    }

    const Vec3d gc = ToVec3d(geom_pose.position);
    if (geom_kind == kTendonWrapSphere) {
        const Vec3d da = Sub3d(a, gc);
        const Vec3d db = Sub3d(b, gc);
        const double ra = Norm3d(da);
        const double rb = Norm3d(db);
        if (ra <= radius || rb <= radius) {
            res.length = straight_len;
            if (straight_len > 1.0e-12) {
                res.u0_world = Scale3d(ab, 1.0 / straight_len);
                res.u1_world = res.u0_world;
            }
            return res;
        }
        const Vec3d ex = Scale3d(da, 1.0 / ra);
        const double bx_proj = Dot3d(db, ex);
        Vec3d b_perp = Sub3d(db, Scale3d(ex, bx_proj));
        double b_perp_norm = Norm3d(b_perp);
        Vec3d ey{};
        if (b_perp_norm > 1.0e-12 * rb) {
            ey = Scale3d(b_perp, 1.0 / b_perp_norm);
        } else {
            Vec3d hint{0.0, 0.0, 0.0};
            if (has_side) {
                const Vec3d ds = Sub3d(side_world, gc);
                hint = Sub3d(ds, Scale3d(ex, Dot3d(ds, ex)));
            }
            const double hint_norm = Norm3d(hint);
            if (hint_norm > 1.0e-12) {
                ey = Scale3d(hint, 1.0 / hint_norm);
            } else {
                const Vec3d axis = fabs(ex.x) < 0.9 ? Vec3d{1.0, 0.0, 0.0} : Vec3d{0.0, 1.0, 0.0};
                const Vec3d ortho = Cross3d(ex, axis);
                ey = Scale3d(ortho, 1.0 / Norm3d(ortho));
            }
        }
        double dsx = 0.0, dsy = 0.0;
        if (has_side) {
            const Vec3d ds = Sub3d(side_world, gc);
            dsx = Dot3d(ds, ex);
            dsy = Dot3d(ds, ey);
        }
        const Wrap2DResult w = WrapCircle2D(ra, 0.0, bx_proj, Dot3d(db, ey), radius, has_side, dsx, dsy);
        if (!w.active) {
            res.length = straight_len;
            if (straight_len > 1.0e-12) {
                res.u0_world = Scale3d(ab, 1.0 / straight_len);
                res.u1_world = res.u0_world;
            }
            return res;
        }
        res.wrapped = true;
        res.length = w.len0 + w.arc + w.len1;
        res.t0_world = Add3d(gc, Add3d(Scale3d(ex, w.tx0), Scale3d(ey, w.ty0)));
        res.t1_world = Add3d(gc, Add3d(Scale3d(ex, w.tx1), Scale3d(ey, w.ty1)));
        const Vec3d leg0 = Sub3d(res.t0_world, a);
        const double n0 = Norm3d(leg0);
        res.u0_world = n0 > 1.0e-12 ? Scale3d(leg0, 1.0 / n0)
                                    : Add3d(Scale3d(ex, w.tan0_x), Scale3d(ey, w.tan0_y));
        const Vec3d leg1 = Sub3d(b, res.t1_world);
        const double n1 = Norm3d(leg1);
        res.u1_world = n1 > 1.0e-12 ? Scale3d(leg1, 1.0 / n1)
                                    : Add3d(Scale3d(ex, w.tan1_x), Scale3d(ey, w.tan1_y));
        return res;
    }

    // Cylinder wrapping in the geom local frame (cylinder axis = local +Z).
    const Vec3d a_loc = InvRotateQuat3d(geom_pose.rotation, Sub3d(a, gc));
    const Vec3d b_loc = InvRotateQuat3d(geom_pose.rotation, Sub3d(b, gc));
    Vec3d s_loc{};
    if (has_side) s_loc = InvRotateQuat3d(geom_pose.rotation, Sub3d(side_world, gc));
    const Wrap2DResult w = WrapCircle2D(a_loc.x, a_loc.y, b_loc.x, b_loc.y, radius, has_side, s_loc.x, s_loc.y);
    if (!w.active) {
        res.length = straight_len;
        if (straight_len > 1.0e-12) {
            res.u0_world = Scale3d(ab, 1.0 / straight_len);
            res.u1_world = res.u0_world;
        }
        return res;
    }

    const double len_xy = w.len0 + w.arc + w.len1;
    const double dz = b_loc.z - a_loc.z;
    const double len_3d = hypot(len_xy, dz);
    const double inv_xy = len_xy > 1.0e-12 ? (1.0 / len_xy) : 0.0;
    const double z0 = a_loc.z + dz * (w.len0 * inv_xy);
    const double z1 = a_loc.z + dz * ((w.len0 + w.arc) * inv_xy);
    const Vec3d t0_loc{w.tx0, w.ty0, z0};
    const Vec3d t1_loc{w.tx1, w.ty1, z1};

    res.wrapped = true;
    res.length = len_3d;
    res.t0_world = Add3d(gc, RotateQuat3d(geom_pose.rotation, t0_loc));
    res.t1_world = Add3d(gc, RotateQuat3d(geom_pose.rotation, t1_loc));

    const Vec3d leg0 = Sub3d(res.t0_world, a);
    const double n0 = Norm3d(leg0);
    if (n0 > 1.0e-12) {
        res.u0_world = Scale3d(leg0, 1.0 / n0);
    } else if (len_3d > 1.0e-12) {
        const Vec3d dir_loc{(len_xy / len_3d) * w.tan0_x, (len_xy / len_3d) * w.tan0_y, dz / len_3d};
        res.u0_world = RotateQuat3d(geom_pose.rotation, dir_loc);
    }

    const Vec3d leg1 = Sub3d(b, res.t1_world);
    const double n1 = Norm3d(leg1);
    if (n1 > 1.0e-12) {
        res.u1_world = Scale3d(leg1, 1.0 / n1);
    } else if (len_3d > 1.0e-12) {
        const Vec3d dir_loc{(len_xy / len_3d) * w.tan1_x, (len_xy / len_3d) * w.tan1_y, dz / len_3d};
        res.u1_world = RotateQuat3d(geom_pose.rotation, dir_loc);
    }
    return res;
}

}  // namespace nuka::nk
