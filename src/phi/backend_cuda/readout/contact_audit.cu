// Post-solve contact impulse law and post-commit geometric gap audit operator.

#include "collision/analytical_manifold.hpp"
#include "collision/ogc_geometry.hpp"
#include "phi/backend_cuda/collision/contact_features.cuh"
#include "phi/backend_cuda/collision/surface_query.cuh"
#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/packed_metric.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/readout/energy_ledger_internal.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::readout_detail;

__device__ double3 AuditLinearJacobian(const NkRowSide& side, PointMassView points) {
    if (!PointMassView::IsPointSide(side.kind)) return make_double3(side.jlin.x, side.jlin.y, side.jlin.z);
    double3 total{};
    for (uint32_t i = 0u; i < points.Count(side); ++i) {
        const Vec3 term = points.At(side, i).jacobian;
        total.x += term.x; total.y += term.y; total.z += term.z;
    }
    return total;
}

__device__ double AuditPointDisplacement(const NkRowSide& side, PointMassView points,
    const DataView& d, bool* measured) {
    if (side.kind == nk::kNkSideStatic) return 0.0;
    if (!PointMassView::IsPointSide(side.kind)) { *measured = false; return 0.0; }
    double value = 0.0;
    for (uint32_t k = 0u; k < points.Count(side); ++k) {
        const auto term = points.At(side, k);
        if (term.kind != nk::kNkSideParticle) { *measured = false; continue; }
        value += Dot(term.jacobian, d.particle_pos[term.index] - d.energy_particle_start[term.index]);
    }
    return value;
}

__device__ uint32_t AuditParticleFeature(const NkRowSide& side, PointMassView points,
    const DataView& d, Vec3* positions) {
    if (!PointMassView::IsPointSide(side.kind)) return 0u;
    const uint32_t count = points.Count(side);
    if (count > 3u) return 0u;
    for (uint32_t k = 0u; k < count; ++k) {
        const auto term = points.At(side, k);
        if (term.kind != nk::kNkSideParticle) return 0u;
        positions[k] = d.particle_pos[term.index];
    }
    return count;
}

// Closest-feature gap less the contact radius the detection recorded.
__device__ bool AuditFeatureGap(const Vec3* a, uint32_t na, const Vec3* b, uint32_t nb,
    const DataView& d, size_t at, double* gap) {
    Vec3 point_a{}, point_b{};
    if (na == 1u && nb == 3u) {
        point_a = a[0]; point_b = collision::ClosestTrianglePoint(a[0], b[0], b[1], b[2]).point;
    } else if (na == 3u && nb == 1u) {
        point_a = collision::ClosestTrianglePoint(b[0], a[0], a[1], a[2]).point; point_b = b[0];
    } else if (na == 2u && nb == 2u) {
        const auto pair = collision::OgcClosestSegments(a[0], a[1], b[0], b[1]);
        point_a = pair.a; point_b = pair.b;
    } else return false;
    const Vec3 initial = d.ucontact_witness_a[at] - d.ucontact_witness_b[at];
    const double radius = sqrt(Dot(initial, initial)) + d.ucontact_depth[at];
    const Vec3 difference = point_a - point_b;
    *gap = sqrt(Dot(difference, difference)) - radius;
    return radius >= 0.0 && isfinite(*gap);
}

__device__ bool AuditOgcParticleGap(const NkRow& row, PointMassView points,
    const DataView& d, size_t at, double* gap) {
    Vec3 a[3]{}, b[3]{};
    const uint32_t na = AuditParticleFeature(row.a, points, d, a);
    const uint32_t nb = AuditParticleFeature(row.b, points, d, b);
    return AuditFeatureGap(a, na, b, nb, d, at, gap);
}

// Mixed slots place their retained contact features at the committed poses.
__device__ bool AuditMixedGap(const ModelView& m, const DataView& d, const ReadoutEnergyLedgerParams& p,
    uint32_t env, uint32_t slot, size_t at, double* gap) {
    if (d.dat_pair_kind == nullptr || d.dat_pair_kind[slot] == 0u) return false;
    ContactPointRef ra[3], rb[3];
    uint32_t na = 0u, nb = 0u;
    if (!ContactFeatureRefs(p, m, d, env, slot, ra, &na, rb, &nb)) return false;
    Vec3 a[3]{}, b[3]{};
    for (uint32_t i = 0u; i < na; ++i)
        a[i] = ContactFeaturePoint(m, d, env, p.bodies_per_env, ra[i]);
    for (uint32_t i = 0u; i < nb; ++i)
        b[i] = ContactFeaturePoint(m, d, env, p.bodies_per_env, rb[i]);
    return AuditFeatureGap(a, na, b, nb, d, at, gap);
}

// Rigid pairs query their geometry again at committed poses, without contact margins or position bias.
__device__ bool AuditBodyPairGap(const ModelView& m, const DataView& d, const ReadoutEnergyLedgerParams& p,
    uint32_t env, size_t at, double* gap) {
    if (d.ucontact_a_kind[at] != nk::kUContactSideBody ||
        d.ucontact_b_kind[at] != nk::kUContactSideBody) return false;
    const uint32_t a = d.ucontact_a[at], b = d.ucontact_b[at];
    if (a >= p.bodies_per_env || b >= p.bodies_per_env) return false;
    const auto sa = LoadPrimShape(m.shape_table, a), sb = LoadPrimShape(m.shape_table, b);
    const auto primitive = [&](uint32_t body, const PrimShapeDev& shape) {
        collision::amf::PrimParams out;
        out.frame = collision::amf::BuildPrimFrameDevice(d.body_pose[size_t{env} * p.bodies_per_env + body]);
        out.radius = shape.params[0];
        out.half_height = shape.params[1];
        out.half_extents = {shape.params[0], shape.params[1], shape.params[2]};
        return out;
    };
    constraint::ContactManifold manifold;
    if (!collision::amf::PrimitivePair(sa.kind, primitive(a, sa), sb.kind, primitive(b, sb),
                                      FLT_MAX, &manifold) || manifold.point_count == 0u) return false;
    double penetration = -DBL_MAX;
    for (uint32_t i = 0u; i < manifold.point_count; ++i) {
        if (!isfinite(manifold.points[i].penetration)) return false;
        penetration = fmax(penetration, double(manifold.points[i].penetration));
    }
    *gap = -penetration;
    return isfinite(*gap);
}

// Particle-body slots measure the particle sphere against the body surface at its committed pose.
__device__ bool AuditBodyParticleGap(const ModelView& m, const DataView& d, const ReadoutEnergyLedgerParams& p,
    const SurfaceQueryView& surfaces, uint32_t env, size_t at, double* gap) {
    if (d.ucontact_a_kind[at] != nk::kUContactSideParticle || d.ucontact_b_kind[at] != nk::kUContactSideBody)
        return false;
    const uint32_t particle = d.ucontact_a[at], body = d.ucontact_b[at];
    const uint32_t local = particle - env * p.particles_per_env;
    if (local >= p.particles_per_env || body >= p.bodies_per_env) return false;
    const auto pose = d.body_pose[size_t{env} * p.bodies_per_env + body];
    const auto surface = QueryCollidableSurface(surfaces, body, LoadPrimShape(m.shape_table, body),
        PrimInverseTransformPoint(pose, d.particle_pos[particle]), FLT_MAX);
    *gap = double(surface.distance) -
           (local - p.vbd_begin < p.vbd_vertices ? m.particle_half_thickness[local] : p.particle_radius);
    return surface.valid && isfinite(*gap);
}

// MPM point endpoints retain their physical sample index; grid nodes carry its impulse response.
__device__ bool AuditMpmGap(const NkRow& row, PointMassView points, const ModelView& m, const DataView& d,
    const ReadoutEnergyLedgerParams& p, const SurfaceQueryView& surfaces, uint32_t env, size_t at, double* gap) {
    if (d.ucontact_a_kind[at] != nk::kUContactSidePointEndpoint) return false;
    const uint32_t sample = d.ucontact_a[at] - env * p.point_endpoints_per_env;
    if (sample >= p.mpm_particles_per_env) return false;
    const Vec3 point = d.particle_pos[env * p.particles_per_env + sample];
    const uint32_t kind = d.ucontact_b_kind[at], other = d.ucontact_b[at];
    if (kind == nk::kUContactSideBody) {
        if (other >= p.bodies_per_env) return false;
        const auto pose = d.body_pose[size_t{env} * p.bodies_per_env + other];
        const auto surface = QueryCollidableSurface(surfaces, other, LoadPrimShape(m.shape_table, other),
            PrimInverseTransformPoint(pose, point), FLT_MAX);
        *gap = surface.distance;
        return surface.valid && isfinite(*gap);
    }
    if (kind == nk::kUContactSideBoundary && other == 0u) {
        const Vec3 normal{p.floor_normal[0], p.floor_normal[1], p.floor_normal[2]};
        const double length = sqrt(Dot(normal, normal));
        *gap = (Dot(point, normal) - p.floor_d) / length;
        return length > 0.0 && isfinite(*gap);
    }
    if (kind != nk::kUContactSidePointEndpoint || points.Count(row.b) != 3u) return false;
    Vec3 vertices[3];
    uint32_t indices[3];
    for (uint32_t i = 0u; i < 3u; ++i) {
        const auto term = points.At(row.b, i);
        if (term.kind != nk::kNkSideParticle) return false;
        indices[i] = term.index - env * p.particles_per_env;
        if (indices[i] >= p.particles_per_env) return false;
        vertices[i] = d.particle_pos[term.index];
    }
    uint32_t found = ~0u;
    for (uint32_t surface = 0u; surface < p.surfaces_per_env; ++surface) {
        const auto info = m.particle_surface_info[surface];
        bool contains = true;
        for (uint32_t i = 0u; i < 3u; ++i)
            contains &= indices[i] >= info.vertex_offset && indices[i] - info.vertex_offset < info.vertex_count;
        if (!contains) continue;
        if (found != ~0u) return false;
        found = surface;
    }
    if (found == ~0u) return false;
    const auto info = m.particle_surface_info[found];
    if ((info.flags & collision::kMeshSurfaceClosed) != 0u) return false;
    const auto closest = collision::ClosestTrianglePoint(point, vertices[0], vertices[1], vertices[2]);
    double distance = sqrt(Dot(point - closest.point, point - closest.point));
    if ((info.flags & collision::kMeshSurfaceOriented) != 0u) {
        if (closest.feature < 6u) return false;
        Vec3 normal{};
        bool matched = false;
        for (uint32_t triangle = 0u; triangle < info.triangle_count; ++triangle) {
            const size_t first = size_t{info.triangle_offset + triangle} * 3u;
            uint32_t authored[3];
            bool same = true;
            for (uint32_t i = 0u; i < 3u; ++i) {
                authored[i] = info.vertex_offset + m.particle_surface_triangles[first + i];
                same &= authored[i] == indices[0] || authored[i] == indices[1] || authored[i] == indices[2];
            }
            if (!same) continue;
            if (matched) return false;
            matched = true;
            const size_t base = size_t{env} * p.particles_per_env;
            normal = (d.particle_pos[base + authored[1]] - d.particle_pos[base + authored[0]]).Cross(
                d.particle_pos[base + authored[2]] - d.particle_pos[base + authored[0]]);
        }
        if (!matched || !(normal.LengthSq() > 0.0f)) return false;
        if (Dot(point - closest.point, normal) < 0.0) distance = -distance;
    }
    const double thickness = double(closest.barycentric.x) * m.particle_half_thickness[indices[0]] +
        double(closest.barycentric.y) * m.particle_half_thickness[indices[1]] +
        double(closest.barycentric.z) * m.particle_half_thickness[indices[2]];
    *gap = distance - thickness;
    return isfinite(*gap);
}

// Impulse laws use the solved state; closest-feature gaps use the committed state.
__global__ void ContactAuditKernel(ModelView m, DataView d, ReadoutEnergyLedgerParams p, SurfaceQueryView surfaces) {
    using C = nk::ContactAuditCount;
    using M = nk::ContactAuditMetric;
    const uint32_t env = blockIdx.x;
    const size_t record = size_t{env} * p.substeps + p.slot;
    uint32_t* counts = d.contact_audit_counts + record * nk::kContactAuditCountSize;
    uint64_t* metrics = d.contact_audit_metrics + record * nk::kContactAuditMetricCount;
    if (p.stage == EnergyStage::Solved) {
        for (uint32_t i = threadIdx.x; i < nk::kContactAuditCountSize; i += blockDim.x) counts[i] = 0u;
        for (uint32_t i = threadIdx.x; i < nk::kContactAuditMetricCount; i += blockDim.x) metrics[i] = 0u;
    }
    __syncthreads();
    PointMassView points;
    points.ranges = d.point_endpoint_ranges;
    points.terms = d.point_endpoint_terms;
    const auto* rows = reinterpret_cast<const NkRow*>(d.urows);
    const auto count = [&](C column) { atomicAdd(counts + static_cast<uint32_t>(column), 1u); };
    const auto maximum = [&](M column, float value, uint32_t row) {
        const float magnitude = isfinite(value) ? fmaxf(value, 0.0f) : FLT_MAX;
        AtomicMaxPackedMetric(metrics + static_cast<uint32_t>(column), magnitude, row);
    };
    const uint32_t bound = ContactRowBound(d.contact_row_extent, env, p.contact_rows);
    for (uint32_t local = threadIdx.x; local < bound; local += blockDim.x) {
        const uint32_t slot = env * p.rows_per_env + local;
        const auto normal = rows[slot];
        if (!(normal.flags & nk::nk_row_flags::kActive) ||
            !(normal.flags & nk::nk_row_flags::kContactNormal)) continue;
        if (p.stage == EnergyStage::End) {
            const uint32_t global_contact = nkops::ContactSlotForRow(d.ucontact_row_range,
                env * p.contact_slots_per_env, p.contact_slots_per_env, slot);
            const uint32_t local_contact = global_contact - env * p.contact_slots_per_env;
            const uint32_t point = slot - nkops::ContactRowRangeFor(d.ucontact_row_range, global_contact).first;
            const size_t at = size_t{global_contact} * nk::kPairDrivenPtsPerSlot + point;
            double gap = 0.0;
            const bool ogc = local_contact >= p.rigid_contact_slots &&
                local_contact - p.rigid_contact_slots < p.ogc_contact_slots;
            if (ogc ? AuditOgcParticleGap(normal, points, d, at, &gap) ||
                      AuditMixedGap(m, d, p, env, global_contact, at, &gap)
                    : AuditBodyPairGap(m, d, p, env, at, &gap) ||
                      AuditBodyParticleGap(m, d, p, surfaces, env, at, &gap) ||
                      AuditMpmGap(normal, points, m, d, p, surfaces, env, at, &gap)) {
                if (gap < -p.pos_slop) count(C::GapViolations);
                maximum(M::GapPenetration, float(-gap), slot);
            } else count(C::UnmeasuredGaps);
            bool measured = true;
            const double displacement = AuditPointDisplacement(normal.a, points, d, &measured) +
                                        AuditPointDisplacement(normal.b, points, d, &measured);
            if (measured) maximum(M::FrozenGapPenetration, float(double(d.ucontact_depth[at]) - displacement), slot);
            continue;
        }
        count(C::Contacts);
        const bool pyramidal = (normal.flags & nk::nk_row_flags::kPyramidal) != 0u;
        const uint32_t axes = pyramidal ? 4u : normal.flags & nk::nk_row_flags::kBlockNormal ? 3u : 1u;
        uint32_t stride = normal.group_normal_count;
        if (pyramidal) {
            const uint32_t contact = nkops::ContactSlotForRow(d.ucontact_row_range,
                env * p.contact_slots_per_env, p.contact_slots_per_env, slot);
            stride = nkops::ContactRowRangeFor(d.ucontact_row_range, contact).points;
        }
        const auto resolved = nk::ContactPointImpulse(rows, d.lambda, slot, stride);
        const float normal_impulse = resolved.x;
        if (!isfinite(normal_impulse)) count(C::InvalidRows);
        if (normal_impulse < 0.0f) count(C::NegativeNormalImpulses);
        maximum(M::NegativeNormalImpulse, -normal_impulse, slot);
        double scaled_tangent[2]{};
        bool cone_invalid = false;
        for (uint32_t axis = 0u; axis < axes; ++axis) {
            const uint32_t row = slot + axis * stride;
            if (row >= (env + 1u) * p.rows_per_env) { count(C::InvalidRows); continue; }
            const auto r = rows[row];
            count(C::Rows);
            const double3 a = AuditLinearJacobian(r.a, points);
            const double3 b = AuditLinearJacobian(r.b, points);
            const double impulse = d.lambda[row];
            const double x = a.x + b.x, y = a.y + b.y, z = a.z + b.z;
            const double numerator = sqrt(x*x + y*y + z*z) * fabs(impulse);
            const double denominator = sqrt(a.x*a.x + a.y*a.y + a.z*a.z) * fabs(impulse);
            const double relative = denominator > 0.0 ? numerator / denominator : numerator == 0.0 ? 0.0 : FLT_MAX;
            if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(a.z) ||
                !isfinite(b.x) || !isfinite(b.y) || !isfinite(b.z) || !isfinite(impulse)) count(C::InvalidRows);
            if (relative > 1.0e-6) count(C::LinearClosureViolations);
            maximum(M::RelativeLinearClosure, float(relative), row);
            if (impulse != 0.0)
                maximum(axis == 0u ? M::NormalDisplacementRate : M::TangentDisplacementRate,
                    float(copysign(1.0, impulse) * (SideDisplacementRate(r.a, false, row, d, p) +
                                                    SideDisplacementRate(r.b, true, row, d, p))), row);
            if (axis != 0u && !pyramidal) {
                const float mu = axis == 1u ? normal.mu : normal.friction_secondary;
                if (mu > 0.0f) scaled_tangent[axis - 1u] = impulse / mu;
                else if (impulse != 0.0) cone_invalid = true;
            }
        }
        if (pyramidal) {
            scaled_tangent[0] = resolved.y / normal.mu;
            scaled_tangent[1] = resolved.z / normal.friction_secondary;
        }
        const double tangent = pyramidal ? fabs(scaled_tangent[0]) + fabs(scaled_tangent[1])
                                         : hypot(scaled_tangent[0], scaled_tangent[1]);
        if (cone_invalid || tangent > fmax(double(normal_impulse), 0.0) * 1.001) count(C::ConeViolations);
        maximum(M::ConeImpulseExcess, cone_invalid ? FLT_MAX : float(tangent - normal_impulse), slot);
    }
}

Status OpReadoutContactAudit(const ModelView& m, const DataView& d, const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const ReadoutEnergyLedgerParams*>(params);
    if (!p || p->slot >= p->substeps || !d.contact_audit_counts || !d.contact_audit_metrics)
        return Status::InvalidArgument;
    const auto surfaces = MakeSurfaceQueryView(m, p->bodies_per_env, p->mesh_geometry,
                                               p->sdf_grid_count, p->sdf_cell_total);
    if (p->env_count > 0u)
        LaunchCuda(ContactAuditKernel, dim3(p->env_count), dim3(kThreads), 0u, stream, m, d, *p, surfaces);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace

void RegisterNkContactAuditOps() {
    SetCudaOp(NkOp::ReadoutContactAudit, &OpReadoutContactAudit);
}

}  // namespace nuka::phi
