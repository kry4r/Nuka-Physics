#pragma once
// Shared device helpers for energy ledger, stage momentum metrics, and contact audit.

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <limits>

#include "nk/material/mpm_constitutive.hpp"
#include "nk/material/mpm_energy.hpp"
#include "nk/readout/energy_ledger.hpp"
#include "nk/readout/physics_diagnostics.hpp"
#include "nk/solve/vertex_block.hpp"
#include "phi/backend.hpp"
#include "phi/backend_cuda/assembly/contact_row_layout.cuh"
#include "phi/backend_cuda/assembly/row_coupling.cuh"
#include "phi/backend_cuda/assembly/union_types.cuh"
#include "phi/backend_cuda/common/device_math.cuh"
#include "phi/backend_cuda/common/launch_grid.cuh"
#include "phi/backend_cuda/dynamics/articulation_types.cuh"
#include "phi/backend_cuda/dynamics/kinematics.cuh"
#include "phi/backend_cuda/vbd/vertex_blocks.cuh"

namespace nuka::phi::readout_detail {

using namespace nkops;
using nk::EnergyColumn;
using nk::EnergyStage;
using math::Vec3;
namespace mg = math::gpu;

constexpr uint32_t kThreads = kBlockSize;

__device__ inline double Dot(Vec3 a, Vec3 b) { return DotDouble(a, b); }
__device__ inline Vec3 InverseRotate(math::Quat q, Vec3 value) {
    return mg::RotateByQuatNormalized(mg::MakeQuat(q.w, -q.x, -q.y, -q.z), value);
}
__device__ inline bool Finite(Vec3 v) { return FiniteVec3(v); }
__device__ inline bool Finite(math::Transform pose) { return FiniteTransform(pose); }

__device__ inline bool IsVertex(const ReadoutEnergyLedgerParams& p, uint32_t particle) {
    const uint32_t local = particle % p.particles_per_env;
    return local >= p.vbd_begin && local - p.vbd_begin < p.vbd_vertices;
}
__device__ inline float ParticleStep(const DataView& d, const ReadoutEnergyLedgerParams& p,
                             uint32_t particle) {
    const uint32_t env = particle / p.particles_per_env;
    return IsVertex(p, particle) ? d.vbd_step[env * p.vbd_vertices +
        particle % p.particles_per_env - p.vbd_begin] : p.dt;
}
__device__ inline Vec3 ParticleVelocity(const DataView& d, const ReadoutEnergyLedgerParams& p,
                               uint32_t particle) {
    if (!IsVertex(p, particle) || !(d.particle_inv_mass[particle] > 0.0f) ||
        p.stage == EnergyStage::Begin || p.stage == EnergyStage::End)
        return d.particle_vel[particle];
    const uint32_t slot = (particle / p.particles_per_env) * p.vbd_vertices +
        particle % p.particles_per_env - p.vbd_begin;
    return nk::vbd::PhysicalVelocity(d.particle_vel[particle], d.vbd_free_rate[slot],
                                    d.vbd_free_velocity[slot], p.dt, d.vbd_step[slot]);
}

__device__ inline void MpmEnergyAxes(Vec3 position, const ReadoutEnergyLedgerParams& p,
                             nk::MpmCompactAxis (&axes)[3]) {
    const float inverse_dx = 1.0f / p.grid_dx;
    const float coordinate[3] = {(position.x - p.grid_origin[0]) * inverse_dx,
        (position.y - p.grid_origin[1]) * inverse_dx, (position.z - p.grid_origin[2]) * inverse_dx};
    for (int a = 0; a < 3; ++a) axes[a] = nk::MpmCompactWeights(coordinate[a]);
}


// Skip cleared contact rows while retaining each thread's row order and noncontact assignments.
__device__ inline uint32_t LedgerRow(uint32_t row, uint32_t bound, uint32_t contacts) {
    if (row < contacts && row >= bound)
        row += ((contacts - row - 1u) / blockDim.x + 1u) * blockDim.x;
    return row;
}

struct RowPower {
    double physical = 0.0;
    double rate = 0.0;
    double applied = 0.0;
    double kinematic = 0.0;
    double grid_boundary = 0.0;
};

// Row power at the interval mean velocity, so the gravity integrated before the solve does no row work.
__device__ inline RowPower SidePower(const NkRowSide& side, bool second, uint32_t row,
    const ModelView&, const DataView& d, const ReadoutEnergyLedgerParams& p, uint32_t material_axis = 0u) {
    RowPower out;
    if (side.kind == nk::kNkSideArtic) {
        const float* jacobian = (second ? d.chain_jacobian_b : d.chain_jacobian) +
                                size_t{row} * p.dofs_per_artic;
        const size_t tile = size_t{side.index} * p.dofs_per_artic;
        for (uint32_t k = 0u; k < p.dofs_per_artic; ++k) {
            out.physical += double(jacobian[k]) * 0.5 * (d.step_qdot_flat[tile + k] + d.qdot_flat[tile + k]);
        }
        out.rate = out.applied = out.physical;
    } else if (side.kind == nk::kNkSideRigid) {
        const uint32_t body = side.index;
        out.physical = 0.5 * (Dot(side.jlin, d.step_body_linear_velocity[body] + d.body_linear_velocity[body]) +
            Dot(side.jang, d.step_body_angular_velocity[body] + d.body_angular_velocity[body]));
        out.rate = out.applied = out.physical;
    } else if (PointMassView::IsPointSide(side.kind)) {
        PointMassView points;
        points.ranges = d.point_endpoint_ranges;
        points.terms = d.point_endpoint_terms;
        for (uint32_t k = 0u; k < points.Count(side); ++k) {
            const auto term = points.At(side, k);
            if (term.kind == nk::kNkSideGrid) {
                Vec3 jacobian = term.jacobian;
                if (material_axis > 0u) {
                    float components[3];
                    nk::material::MpmDeviatorGradient(material_axis - 1u,
                        jacobian.x, jacobian.y, jacobian.z, components);
                    jacobian = {components[0], components[1], components[2]};
                }
                const uint32_t node = term.index;
                if (!(d.grid_inv_mass[node] > 0.0f) && d.energy_grid_prescribed[node] == 0u) continue;
                const double mass = d.grid_mass[node];
                const double* entry = d.energy_grid_entry_momentum + size_t{node} * 3u;
                const auto velocity = d.grid_velocity[node];
                const double power = mass > 0.0 ? 0.5 *
                    (jacobian.x * (entry[0] / mass + velocity.x) +
                     jacobian.y * (entry[1] / mass + velocity.y) +
                     jacobian.z * (entry[2] / mass + velocity.z)) : 0.0;
                out.physical += power;
                out.rate += power;
                if (d.grid_inv_mass[node] > 0.0f) out.applied += power;
                else out.grid_boundary += power;
                continue;
            }
            if (term.kind != nk::kNkSideParticle) continue;
            const uint32_t particle = term.index;
            const double physical = 0.5 * Dot(term.jacobian,
                d.step_particle_velocity[particle] + ParticleVelocity(d, p, particle));
            out.physical += physical;
            out.rate += 0.5 * Dot(term.jacobian,
                d.step_particle_velocity[particle] + d.particle_vel[particle]);
            const bool dynamic = d.particle_inv_mass[particle] > 0.0f;
            out.applied += physical * (dynamic ? ParticleStep(d, p, particle) / p.dt : 1.0f);
            if (!dynamic) out.kinematic += physical;
        }
    }
    return out;
}

// Row rate at the solved displacement; contact and friction laws keep it nonpositive along the impulse.
__device__ inline double SideDisplacementRate(const NkRowSide& side, bool second, uint32_t row,
    const DataView& d, const ReadoutEnergyLedgerParams& p) {
    double rate = 0.0;
    if (side.kind == nk::kNkSideArtic) {
        const float* jacobian = (second ? d.chain_jacobian_b : d.chain_jacobian) +
                                size_t{row} * p.dofs_per_artic;
        const size_t tile = size_t{side.index} * p.dofs_per_artic;
        for (uint32_t k = 0u; k < p.dofs_per_artic; ++k) rate += double(jacobian[k]) * d.qdot_flat[tile + k];
    } else if (side.kind == nk::kNkSideRigid) {
        rate = Dot(side.jlin, d.body_linear_velocity[side.index]) +
               Dot(side.jang, d.body_angular_velocity[side.index]);
    } else if (PointMassView::IsPointSide(side.kind)) {
        PointMassView points;
        points.ranges = d.point_endpoint_ranges;
        points.terms = d.point_endpoint_terms;
        for (uint32_t k = 0u; k < points.Count(side); ++k) {
            const auto term = points.At(side, k);
            if (term.kind == nk::kNkSideParticle) rate += Dot(term.jacobian, d.particle_vel[term.index]);
            else if (term.kind == nk::kNkSideGrid) rate += Dot(term.jacobian, d.grid_velocity[term.index]);
        }
    }
    return rate;
}

struct KinematicElasticResponse { Vec3 gradient{}; double work = 0.0; };

__device__ inline KinematicElasticResponse KinematicElasticReaction(const ModelView& m, const DataView& d,
    const ReadoutEnergyLedgerParams& p, uint32_t particle) {
    if (!IsVertex(p, particle)) return {};
    const uint32_t vertex = particle % p.particles_per_env - p.vbd_begin;
    const uint32_t base = (particle / p.particles_per_env) * p.particles_per_env + p.vbd_begin;
    KinematicElasticResponse total;
    for (uint32_t k = m.vbd_incidence_offsets[vertex]; k < m.vbd_incidence_offsets[vertex + 1u]; ++k) {
        const uint32_t incidence = m.vbd_incidence[k];
        const auto element = m.vbd_elements[nk::VbdIncidenceElement(incidence)];
        const uint32_t anchor = base + element.vertex[0];
        nk::vbd::ElementGeometry geometry;
        for (uint32_t j = 0u; j < nk::VbdElementVertexCount(element.kind); ++j) {
            const uint32_t point = base + element.vertex[j];
            geometry.start[j] = d.particle_prev_pos[point];
            geometry.delta[j] = (d.particle_vel[point] - d.particle_vel[anchor]) * p.dt;
        }
        Vec3 gradient;
        math::SymmetricMat3 hessian;
        const uint32_t local = nk::VbdIncidenceLocal(incidence);
        nk::vbd::ElementBlock(element, local, geometry, &gradient, &hessian);
        if (element.damping > 0.0f) {
            nk::vbd::ElementGeometry frozen;
            Vec3 rates[4];
            for (uint32_t j = 0u; j < nk::VbdElementVertexCount(element.kind); ++j) {
                const uint32_t point = base + element.vertex[j];
                frozen.start[j] = d.particle_prev_pos[point];
                rates[j] = ParticleVelocity(d, p, point);
            }
            Vec3 applied;
            nk::vbd::ElementRayleighBlock(element, local, frozen, rates, &applied, &hessian);
            gradient += applied * element.damping;
        }
        total.gradient += gradient;
        total.work += Dot(gradient, d.particle_kinematic_target[particle] - d.energy_particle_start[particle]);
    }
    return total;
}

Status LaunchPhysicsStageMetrics(const ModelView& m, const DataView& d,
                                 const ReadoutEnergyLedgerParams& p, cudaStream_t stream);

}  // namespace nuka::phi::readout_detail
