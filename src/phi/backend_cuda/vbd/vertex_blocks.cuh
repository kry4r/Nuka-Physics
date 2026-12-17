#pragma once
// Vertex blocks descend inertial and elastic energy through the current local curvature.
// Rows use the step's frozen response W; their accumulated impulses stay fixed during each descent.

#include <cstdint>

#include "math/symmetric_mat3.hpp"
#include "math/vec3.hpp"
#include "nk/readout/physics_diagnostics.hpp"
#include "nk/solve/vertex_block.hpp"
#include "phi/backend_cuda/assembly/union_types.cuh"
#include "phi/op_schema.hpp"

namespace nuka::phi::nkops {

struct VertexBlockView {
    const nk::VbdElement* elements = nullptr;
    const nk::vbd::MembraneStartState* membrane_start = nullptr;
    const uint32_t* offsets = nullptr;
    const uint32_t* incidence = nullptr;
    const uint32_t* color_vertices = nullptr;
    const uint32_t* color_segments = nullptr;
    const math::Vec3* start = nullptr;  // interval-start positions
    const math::Vec3* free_rate = nullptr;
    const math::Vec3* free_velocity = nullptr;
    const float* inertia = nullptr;
    const float* effective_step = nullptr;
    const uint32_t* row_first = nullptr;
    float* solver_audit = nullptr;
    uint32_t* env_status = nullptr;
    VertexBlockLayout layout{};
    float dt = 0.0f;

    __device__ uint32_t Particle(uint32_t env, uint32_t vertex) const {
        return env * layout.particles_per_env + layout.begin + vertex;
    }
    __device__ uint32_t Slot(uint32_t env, uint32_t vertex) const {
        return env * layout.vertices + vertex;
    }
};

__device__ inline void RecordVertexDescentAudit(const VertexBlockView& b, uint32_t env,
                                               uint32_t vertex, math::Vec3 force,
                                               math::Vec3 direction, math::Vec3 from,
                                               math::Vec3 next, float scale, float change,
                                               uint32_t halvings, bool accepted, bool descending) {
    if (b.solver_audit == nullptr) return;
    using Column = nk::VbdSolveAuditColumn;
    float* record = b.solver_audit + size_t{b.Slot(env, vertex)} * nk::kVbdSolveAuditColumnCount;
    const auto set = [&](Column column, float value) { record[static_cast<uint32_t>(column)] = value; };
    const auto add = [&](Column column) { record[static_cast<uint32_t>(column)] += 1.0f; };
    set(Column::LastDirectionX, direction.x);
    set(Column::LastDirectionY, direction.y);
    set(Column::LastDirectionZ, direction.z);
    set(Column::LastScale, accepted ? scale : 0.0f);
    set(Column::LastEnergyChange, accepted ? change : 0.0f);
    set(Column::LastHalvings, static_cast<float>(halvings));
    set(Column::LastPrimalForceX, force.x);
    set(Column::LastPrimalForceY, force.y);
    set(Column::LastPrimalForceZ, force.z);
    add(Column::TotalSteps);
    if (accepted) {
        add(Column::AcceptedSteps);
        if (next.x == from.x && next.y == from.y && next.z == from.z) add(Column::RoundedSteps);
    } else if (descending) {
        add(Column::RejectedSteps);
    } else {
        add(Column::ZeroSlopeSteps);
    }
}

__device__ inline void RecordVertexEquationAudit(const VertexBlockView& b, uint32_t env,
                                                uint32_t vertex, math::Vec3 force,
                                                math::Vec3 correction) {
    if (b.solver_audit == nullptr) return;
    using Column = nk::VbdSolveAuditColumn;
    float* record = b.solver_audit + size_t{b.Slot(env, vertex)} * nk::kVbdSolveAuditColumnCount;
    record[static_cast<uint32_t>(Column::ForceX)] = force.x;
    record[static_cast<uint32_t>(Column::ForceY)] = force.y;
    record[static_cast<uint32_t>(Column::ForceZ)] = force.z;
    record[static_cast<uint32_t>(Column::NewtonCorrectionX)] = correction.x;
    record[static_cast<uint32_t>(Column::NewtonCorrectionY)] = correction.y;
    record[static_cast<uint32_t>(Column::NewtonCorrectionZ)] = correction.z;
}

// Whether a point side moves a vertex-block particle.
__device__ inline bool TouchesVertexBlock(const NkRowSide& side, const PointMassView& points,
                                          const VertexBlockLayout& l) {
    if (l.vertices == 0u || !PointMassView::IsPointSide(side.kind)) return false;
    for (uint32_t i = 0u; i < points.Count(side); ++i) {
        const auto term = points.At(side, i);
        if (term.kind != kNkSideParticle) continue;
        const uint32_t local = term.index % l.particles_per_env;
        if (local >= l.begin && local - l.begin < l.vertices) return true;
    }
    return false;
}

// Interval-start positions and relative in-step displacements reach the elements separately.
__device__ inline nk::vbd::ElementGeometry ElementStepGeometry(const VertexBlockView& b,
                                                              const math::Vec3* velocity,
                                                              const nk::VbdElement& element,
                                                              uint32_t env) {
    nk::vbd::ElementGeometry geometry;
    const math::Vec3 rate = velocity[b.Particle(env, element.vertex[0])];
    for (uint32_t j = 0u; j < nk::VbdElementVertexCount(element.kind); ++j) {
        const uint32_t particle = b.Particle(env, element.vertex[j]);
        geometry.start[j] = b.start[particle];
        geometry.delta[j] = (velocity[particle] - rate) * b.dt;
    }
    return geometry;
}

__device__ inline math::Vec3 VertexPhysicalVelocity(const VertexBlockView& b, uint32_t env,
                                                    uint32_t vertex, math::Vec3 rate) {
    const uint32_t slot = b.Slot(env, vertex);
    return nk::vbd::PhysicalVelocity(rate, b.free_rate[slot], b.free_velocity[slot],
                                    b.dt, b.effective_step[slot]);
}

// Dynamic vertices share an integration history; prescribed vertices have no variable in the potential.
__device__ inline float ElementEffectiveStep(const VertexBlockView& b, const nk::VbdElement& element,
                                             uint32_t env) {
    for (uint32_t j = 0u; j < nk::VbdElementVertexCount(element.kind); ++j) {
        const uint32_t slot = b.Slot(env, element.vertex[j]);
        if (b.inertia[slot] > 0.0f) return b.effective_step[slot];
    }
    return b.dt;
}

// Element damping uses physical velocities and a material metric frozen at the interval start.
__device__ inline void VertexElementRayleigh(const VertexBlockView& b, const math::Vec3* velocity,
                                            const nk::VbdElement& element, uint32_t env,
                                            uint32_t local, math::Vec3 own,
                                            math::Vec3& applied, math::SymmetricMat3& diagonal,
                                            const nk::vbd::MembraneStartState* membrane = nullptr) {
    nk::vbd::ElementGeometry start;
    math::Vec3 rates[4];
    for (uint32_t j = 0u; j < nk::VbdElementVertexCount(element.kind); ++j) {
        const uint32_t particle = b.Particle(env, element.vertex[j]);
        start.start[j] = b.start[particle];
        rates[j] = VertexPhysicalVelocity(b, env, element.vertex[j], j == local ? own : velocity[particle]);
    }
    nk::vbd::ElementRayleighBlock(element, local, start, rates, &applied, &diagonal, membrane);
}

// Rayleigh forces and their local curvature come from the same complete element potential.
__device__ inline void VertexElementBlock(const VertexBlockView& b, const math::Vec3* velocity,
                                          uint32_t env, math::Vec3 own, uint32_t packed,
                                          math::Vec3& g, math::SymmetricMat3& h) {
    const uint32_t element_index = nk::VbdIncidenceElement(packed);
    const nk::VbdElement element = b.elements[element_index];
    const auto* start = b.membrane_start != nullptr
        ? b.membrane_start + env * b.layout.elements + element_index : nullptr;
    const nk::vbd::ElementGeometry geometry = ElementStepGeometry(b, velocity, element, env);
    const uint32_t local = nk::VbdIncidenceLocal(packed);
    nk::vbd::ElementBlock(element, local, geometry, &g, &h, start);
    if (element.damping > 0.0f) {
        math::Vec3 damping_force;
        math::SymmetricMat3 damping_diagonal;
        VertexElementRayleigh(b, velocity, element, env, local, own,
                              damping_force, damping_diagonal, start);
        g = g + damping_force * element.damping;
        const float step = b.effective_step[b.Slot(env, element.vertex[local])];
        nk::vbd::AddTo(h, nk::vbd::Scaled(damping_diagonal, element.damping / step));
    }
}

__device__ inline void GatherVertexBlock(const VertexBlockView& b, const math::Vec3* velocity,
                                         uint32_t env, uint32_t vertex, uint32_t lane,
                                          uint32_t width, double3& gradient,
                                          math::SymmetricMat3& hessian) {
    gradient = {};
    hessian = {};
    const math::Vec3 own = velocity[b.Particle(env, vertex)];
    for (uint32_t i = b.offsets[vertex] + lane; i < b.offsets[vertex + 1u]; i += width) {
        math::Vec3 g;
        math::SymmetricMat3 h;
        VertexElementBlock(b, velocity, env, own, b.incidence[i], g, h);
        gradient.x += g.x;
        gradient.y += g.y;
        gradient.z += g.z;
        nk::vbd::AddTo(hessian, h);
    }
}

// Keep cancellation between inertia, elastic forces and row impulses in the reduction's precision.
__device__ inline math::Vec3 VertexAssembledForce(double3 gradient, math::Vec3 inertial,
                                                 math::Vec3 impulse) {
    return {static_cast<float>(double(impulse.x) - inertial.x - gradient.x),
            static_cast<float>(double(impulse.y) - inertial.y - gradient.y),
            static_cast<float>(double(impulse.z) - inertial.z - gradient.z)};
}

// The vertex force with its terms summed in double, one rounding from their exact sum in any order.
__device__ inline math::Vec3 VertexBlockForceDouble(const VertexBlockView& b, const math::Vec3* velocity,
                                                    uint32_t env, uint32_t vertex, math::Vec3 inertial,
                                                    math::Vec3 impulse) {
    const math::Vec3 own = velocity[b.Particle(env, vertex)];
    double force[3] = {double(impulse.x) - inertial.x, double(impulse.y) - inertial.y,
                       double(impulse.z) - inertial.z};
    for (uint32_t i = b.offsets[vertex]; i < b.offsets[vertex + 1u]; ++i) {
        math::Vec3 g;
        math::SymmetricMat3 h;
        VertexElementBlock(b, velocity, env, own, b.incidence[i], g, h);
        force[0] -= g.x;
        force[1] -= g.y;
        force[2] -= g.z;
    }
    return {static_cast<float>(force[0]), static_cast<float>(force[1]), static_cast<float>(force[2])};
}

// Backtracking covers the significand resolution of a single-precision step.
constexpr uint32_t kVertexStepHalvings = 24u;
// Fraction of the first-order decrease a vertex step must realize.
constexpr float kVertexStepDecrease = 1.0e-4f;
// Trial steps start over-relaxed to carry smooth error across stiff membranes in fewer sweeps;
// Armijo backtracking still enforces descent. Row-coupled blocks start at their dominating-metric step.
constexpr float kVertexStepRelaxation = 1.9f;

// One element's elastic change, Rayleigh work factor, and damping coefficient.
// A displacement-rate move changes physical velocity by h / ht times that move.
struct VertexElementChangeTerms {
    float elastic;
    float rayleigh;
    float damping;
};

__device__ inline VertexElementChangeTerms VertexElementChange(
    const VertexBlockView& b, const math::Vec3* velocity, uint32_t env, uint32_t packed,
    math::Vec3 from, math::Vec3 move) {
    const uint32_t element_index = nk::VbdIncidenceElement(packed);
    const nk::VbdElement element = b.elements[element_index];
    const auto* start = b.membrane_start != nullptr
        ? b.membrane_start + env * b.layout.elements + element_index : nullptr;
    const uint32_t local = nk::VbdIncidenceLocal(packed);
    nk::vbd::ElementGeometry geometry = ElementStepGeometry(b, velocity, element, env);
    geometry.delta[local] = (from - velocity[b.Particle(env, element.vertex[0])]) * b.dt;
    VertexElementChangeTerms terms{
        nk::vbd::ElementEnergyChange(element, local, geometry, move * b.dt, start), 0.0f,
        element.damping};
    if (element.damping > 0.0f) {
        math::Vec3 damping_force;
        math::SymmetricMat3 damping_diagonal;
        VertexElementRayleigh(b, velocity, element, env, local, from,
                              damping_force, damping_diagonal, start);
        const float ratio = b.dt / b.effective_step[b.Slot(env, element.vertex[local])];
        terms.rayleigh = move.Dot(damping_force + damping_diagonal.Multiply(move) * (0.5f * ratio));
    }
    return terms;
}

// `size` gathers the summed terms' magnitudes, which bound the sum's rounding.
__device__ inline void AddVertexElementChange(const VertexBlockView& b, const VertexElementChangeTerms& terms,
                                              float& change, float* size = nullptr) {
    change += terms.elastic;
    if (terms.damping > 0.0f) change += terms.damping * b.dt * terms.rayleigh;
    if (size != nullptr) *size += fabsf(terms.elastic) + fabsf(terms.damping * b.dt * terms.rayleigh);
}

__device__ inline float VertexEnergyChange(const VertexBlockView& b, const math::Vec3* velocity,
                                           uint32_t env, uint32_t vertex, math::Vec3 from,
                                           math::Vec3 move, uint32_t lane, uint32_t width,
                                           float* size = nullptr) {
    float change = 0.0f;
    for (uint32_t i = b.offsets[vertex] + lane; i < b.offsets[vertex + 1u]; i += width)
        AddVertexElementChange(b, VertexElementChange(b, velocity, env, b.incidence[i], from, move),
                               change, size);
    return change;
}

__device__ inline bool VertexEnergyStateValid(const VertexBlockView& b, const math::Vec3* velocity,
                                              uint32_t env, uint32_t vertex, math::Vec3 from,
                                              uint32_t lane, uint32_t width) {
    bool valid = true;
    for (uint32_t i = b.offsets[vertex] + lane; i < b.offsets[vertex + 1u]; i += width) {
        const uint32_t packed = b.incidence[i];
        const uint32_t element_index = nk::VbdIncidenceElement(packed);
        const nk::VbdElement element = b.elements[element_index];
        const auto* start = b.membrane_start != nullptr
            ? b.membrane_start + env * b.layout.elements + element_index : nullptr;
        const uint32_t local = nk::VbdIncidenceLocal(packed);
        nk::vbd::ElementGeometry geometry = ElementStepGeometry(b, velocity, element, env);
        geometry.delta[local] = (from - velocity[b.Particle(env, element.vertex[0])]) * b.dt;
        valid &= fabsf(nk::vbd::ElementEnergy(element, geometry)) <= FLT_MAX;
        if (element.kind == nk::kVbdTriangle) {
            const auto strain = start != nullptr ? nk::vbd::MembraneStrain(element, geometry, *start)
                                                  : nk::vbd::MembraneStrain(element, geometry);
            valid &= strain.area_change > -1.0f;
        }
        if (element.damping > 0.0f) {
            nk::vbd::ElementGeometry frozen;
            math::Vec3 rates[4];
            const uint32_t count = nk::VbdElementVertexCount(element.kind);
            for (uint32_t j = 0u; j < count; ++j) {
                const uint32_t particle = b.Particle(env, element.vertex[j]);
                frozen.start[j] = b.start[particle];
                rates[j] = VertexPhysicalVelocity(b, env, element.vertex[j], j == local ? from : velocity[particle]);
            }
            float power = 0.0f;
            for (uint32_t j = 0u; j < count; ++j) {
                math::Vec3 applied;
                math::SymmetricMat3 diagonal;
                nk::vbd::ElementRayleighBlock(element, j, frozen, rates, &applied, &diagonal);
                power += rates[j].Dot(applied);
            }
            valid &= fabsf(0.5f * element.damping * ElementEffectiveStep(b, element, env) * power) <= FLT_MAX;
        }
    }
    return valid;
}

__device__ inline void VertexBlockEquationWarp(const VertexBlockView& b, PointMassView points,
                                               const math::Vec3* particle_error, uint32_t env,
                                               uint32_t vertex, uint32_t lane, math::Vec3& u,
                                               math::Vec3& force, math::SymmetricMat3& hessian) {
    const uint32_t particle = b.Particle(env, vertex);
    double3 gradient;
    GatherVertexBlock(b, points.particle_velocity, env, vertex, lane, warpSize, gradient, hessian);
    // The sums reach every lane, so every lane forms the same step and search.
    gradient = {WarpSum(gradient.x), WarpSum(gradient.y), WarpSum(gradient.z)};
    hessian = {WarpSum(hessian.xx), WarpSum(hessian.yy), WarpSum(hessian.zz),
               WarpSum(hessian.xy), WarpSum(hessian.xz), WarpSum(hessian.yz)};
    const uint32_t slot = b.Slot(env, vertex);
    u = points.particle_velocity[particle];
    if (particle_error != nullptr) u = u - particle_error[particle];
    const math::Vec3 impulse = points.particle_row_impulse[particle];
    const float inertia = b.inertia[slot];
    const float h = b.dt;
    force = VertexAssembledForce(gradient, nk::vbd::InertialGradient(u, b.free_rate[slot], inertia, h),
                                 impulse / h);
    nk::vbd::AddIdentity(hessian, inertia);
}

// The vertex equation's residual after all neighboring row updates: the larger of the Newton correction and
// the momentum defect in m/s. Force accumulation uses the ledger's double-precision term sum.
__device__ inline float VertexBlockStationaryResidualWarp(const VertexBlockView& b, PointMassView points,
                                                          uint32_t env, uint32_t vertex, uint32_t lane) {
    const uint32_t particle = b.Particle(env, vertex);
    if (!(points.particle_inv_mass[particle] > 0.0f)) return 0.0f;
    const uint32_t slot = b.Slot(env, vertex);
    math::Vec3 u, force;
    math::SymmetricMat3 hessian, inverse;
    VertexBlockEquationWarp(b, points, nullptr, env, vertex, lane, u, force, hessian);
    const float inertia = b.inertia[slot];
    if (!(fabsf(force.x) <= FLT_MAX && fabsf(force.y) <= FLT_MAX && fabsf(force.z) <= FLT_MAX)) {
        if (lane == 0u) atomicOr(b.env_status + env, kEnvStatusSolverFailure);
        return FLT_MAX;
    }
    if (!nk::vbd::Invert(hessian, 1.0e-6f * inertia * inertia * inertia, &inverse)) return FLT_MAX;
    const math::Vec3 correction = inverse.Multiply(force) / b.dt;
    const math::Vec3 momentum_error = nk::vbd::MomentumResidualVelocity(
        force, points.particle_inv_mass[particle], b.effective_step[slot]);
    return fmaxf(fmaxf(fabsf(correction.x), fmaxf(fabsf(correction.y), fabsf(correction.z))),
                 fmaxf(fabsf(momentum_error.x), fmaxf(fabsf(momentum_error.y), fabsf(momentum_error.z))));
}

// Descend the incremental potential through local curvature, holding accumulated row impulses fixed.
// Convergence bounds both the Newton correction and the physical momentum-equation defect.
__device__ inline bool SolveVertexBlockWarp(const VertexBlockView& b, PointMassView points,
                                            math::Vec3* particle_error, uint32_t env,
                                            uint32_t vertex, uint32_t lane, float tolerance) {
    const uint32_t particle = b.Particle(env, vertex);
    if (!(points.particle_inv_mass[particle] > 0.0f)) return false;
    math::Vec3 u, force;
    math::SymmetricMat3 hessian;
    VertexBlockEquationWarp(b, points, particle_error, env, vertex, lane, u, force, hessian);
    const uint32_t slot = b.Slot(env, vertex);
    const math::Vec3 impulse = points.particle_row_impulse[particle];
    const float inertia = b.inertia[slot], h = b.dt;
    const math::Vec3 free_rate = b.free_rate[slot];
    if (!(fabsf(force.x) <= FLT_MAX && fabsf(force.y) <= FLT_MAX && fabsf(force.z) <= FLT_MAX)) {
        if (lane == 0u) atomicOr(b.env_status + env, kEnvStatusSolverFailure);
        return true;
    }
    math::SymmetricMat3 inverse;
    const bool invertible = nk::vbd::Invert(hessian, 1.0e-6f * inertia * inertia * inertia, &inverse);
    const math::Vec3 correction = invertible ? inverse.Multiply(force) / h : math::Vec3{};
    const math::Vec3 momentum_error = nk::vbd::MomentumResidualVelocity(
        force, points.particle_inv_mass[particle], b.effective_step[slot]);
    // Row-coupled blocks add the least share of the frozen row metric that makes the search metric
    // dominate this block and the row response; gradient and stationarity correction are unchanged.
    math::SymmetricMat3 search_inverse = inverse;
    bool search_invertible = invertible;
    // Only rows that have pushed this block in the step couple it; an idle speculative row exchanges nothing.
    const bool rows = b.row_first != nullptr && b.row_first[particle] != ~0u &&
                      (impulse.x != 0.0f || impulse.y != 0.0f || impulse.z != 0.0f);
    if (rows) {
        const math::SymmetricMat3 response = points.particle_response[particle];
        math::SymmetricMat3 frozen_metric;
        const bool frozen_invertible = nk::vbd::Invert(response, 0.0f, &frozen_metric);
        if (frozen_invertible) {
            const double ratio =
                nk::vbd::SmallestRelativeEigenvalue(hessian, nk::vbd::Scaled(response, h * h));
            const float share = float(fmin(fmax(1.0 - ratio, 0.0), 1.0));
            nk::vbd::AddTo(hessian, nk::vbd::Scaled(frozen_metric, share / (h * h)));
        }
        search_invertible = frozen_invertible && nk::vbd::Invert(hessian, 0.0f, &search_inverse);
    }
    if (!search_invertible) {
        if (lane == 0u) atomicOr(b.env_status + env, kEnvStatusSolverFailure);
        return true;
    }
    const math::Vec3 step = search_invertible ? search_inverse.Multiply(force) / h : math::Vec3{};
    const float slope = -h * force.Dot(step);
    math::Vec3 next = u;
    float scale = rows ? 1.0f : kVertexStepRelaxation;
    float last_change = 0.0f;
    uint32_t last_halving = 0u;
    bool accepted = false;
    for (uint32_t halving = 0u; halving <= kVertexStepHalvings && slope < 0.0f; ++halving) {
        const math::Vec3 candidate{nk::vbd::TrialValue(u.x, step.x, scale),
                                  nk::vbd::TrialValue(u.y, step.y, scale),
                                  nk::vbd::TrialValue(u.z, step.z, scale)};
        const math::Vec3 move = candidate - u;
        const double trial_slope = -double(h) * (double(force.x) * move.x +
            double(force.y) * move.y + double(force.z) * move.z);
        const float elastic = WarpSum(VertexEnergyChange(b, points.particle_velocity, env, vertex,
                                                         u, move, lane, warpSize));
        const float change = static_cast<float>(double(elastic) - impulse.Dot(move) +
            nk::vbd::InertialEnergyChange(u, free_rate, move, inertia, h));
        last_change = change;
        last_halving = halving;
        if (trial_slope <= 0.0 && double(change) <= double(kVertexStepDecrease) * trial_slope) {
            next = candidate;
            accepted = true;
            break;
        }
        scale *= 0.5f;
    }
    // Every lane has read the vertex state before lane 0 overwrites it.
    __syncwarp();
    if (lane == 0u) {
        RecordVertexDescentAudit(b, env, vertex, force, step, u, next, scale, last_change,
                                 last_halving, accepted, slope < 0.0f);
        points.particle_velocity[particle] = next;
        if (particle_error != nullptr) particle_error[particle] = {};
    }
    if (!invertible || !search_invertible) return force.x != 0.0f || force.y != 0.0f || force.z != 0.0f;
    return tolerance > 0.0f
        ? !(fabsf(correction.x) <= tolerance && fabsf(correction.y) <= tolerance &&
            fabsf(correction.z) <= tolerance && fabsf(momentum_error.x) <= tolerance &&
            fabsf(momentum_error.y) <= tolerance && fabsf(momentum_error.z) <= tolerance)
        : (force.x != 0.0f || force.y != 0.0f || force.z != 0.0f);
}

}  // namespace nuka::phi::nkops
