// Per-stage momentum, finiteness, VBD defect, and passive work metrics kernel.

#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/readout/energy_ledger_internal.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::readout_detail;

// Momentum is measured at the stage's physical velocity and world evaluation pose.
__global__ void PhysicsStageMetricsKernel(ModelView m, DataView d, ReadoutEnergyLedgerParams p) {
    using C = nk::PhysicsStageColumn;
    constexpr uint32_t columns = nk::kPhysicsStageColumnCount;
    const uint32_t env = blockIdx.x;
    const size_t record = size_t{env} * p.substeps + p.slot;
    __shared__ uint32_t history_restart;
    if (threadIdx.x == 0u)
        history_restart = p.vbd_vertices > 0u ? d.vbd_history_ready[env] & nk::kVbdHistoryRestart : 0u;
    __syncthreads();
    if (p.stage == EnergyStage::Begin && p.vbd_vertices > 0u &&
        (d.vbd_history_ready[env] & nk::kVbdHistoryValid) != 0u)
        for (uint32_t vertex = threadIdx.x; vertex < p.vbd_vertices; vertex += blockDim.x)
            if (d.vbd_restart[env * p.vbd_vertices + vertex] != 0u &&
                d.particle_inv_mass[env * p.particles_per_env + p.vbd_begin + vertex] > 0.0f)
                atomicOr(&history_restart, nk::kVbdHistoryRestart);
    __syncthreads();
    double values[columns]{};
    values[static_cast<uint32_t>(C::MinVbdEffectiveDt)] = DBL_MAX;
    const bool restarted_history = p.stage == EnergyStage::Free && history_restart != 0u;
    double begin_discrete[3]{};
    const auto add = [&](C c, double value) { values[static_cast<uint32_t>(c)] += value; };
    const auto maximum = [&](C c, double value) {
        auto& held = values[static_cast<uint32_t>(c)];
        held = isfinite(value) ? fmax(held, value) : double(nanf(""));
    };
    const auto vector = [&](C first, Vec3 v) {
        const uint32_t i = static_cast<uint32_t>(first);
        values[i] += v.x; values[i + 1u] += v.y; values[i + 2u] += v.z;
    };
    const auto momentum = [&](double mass, Vec3 position, Vec3 velocity, Vec3 spin) {
        add(C::DynamicMass, mass);
        const double linear[3] = {mass * velocity.x, mass * velocity.y, mass * velocity.z};
        for (uint32_t k = 0u; k < 3u; ++k)
            values[static_cast<uint32_t>(C::LinearMomentumX) + k] += linear[k];
        add(C::AngularMomentumX, spin.x + double(position.y) * linear[2] - double(position.z) * linear[1]);
        add(C::AngularMomentumY, spin.y + double(position.z) * linear[0] - double(position.x) * linear[2]);
        add(C::AngularMomentumZ, spin.z + double(position.x) * linear[1] - double(position.y) * linear[0]);
    };
    for (uint32_t local = threadIdx.x; local < p.particles_per_env; local += blockDim.x) {
        const uint32_t particle = env * p.particles_per_env + local;
        const Vec3 velocity = ParticleVelocity(d, p, particle);
        const Vec3 position = p.stage == EnergyStage::Free || p.stage == EnergyStage::Solved
            ? d.particle_prev_pos[particle] + d.particle_vel[particle] * p.dt : d.particle_pos[particle];
        const float inverse_mass = d.particle_inv_mass[particle];
        if (!Finite(position) || !Finite(velocity) || !isfinite(inverse_mass)) add(C::NonfiniteParticles, 1.0);
        if (!(inverse_mass > 0.0f)) {
            if (p.stage == EnergyStage::Solved && IsVertex(p, particle))
                vector(C::VbdElasticBoundaryImpulseX, KinematicElasticReaction(m, d, p, particle).gradient * p.dt);
            continue;
        }
        if (local < p.mpm_particles_per_env) {
            if (p.stage == EnergyStage::Free || p.stage == EnergyStage::Solved) continue;
            nk::MpmCompactAxis axes[3];
            MpmEnergyAxes(position, p, axes);
            double spin[3];
            nk::material::MpmAffineAngularMomentum(d.particle_C + size_t{particle} * 9u,
                1.0 / inverse_mass, axes, p.grid_dx, spin);
            for (uint32_t a = 0u; a < 3u; ++a)
                values[static_cast<uint32_t>(C::AngularMomentumX) + a] += spin[a];
        }
        momentum(1.0 / inverse_mass, position, velocity, {});
        if (!IsVertex(p, particle)) continue;
        if (restarted_history) {
            const Vec3 before = d.step_particle_velocity[particle];
            begin_discrete[0] += double(before.x) / inverse_mass;
            begin_discrete[1] += double(before.y) / inverse_mass;
            begin_discrete[2] += double(before.z) / inverse_mass;
        }
        const uint32_t vertex = local - p.vbd_begin;
        const uint32_t slot = env * p.vbd_vertices + vertex;
        const bool second_order = p.stage == EnergyStage::Begin
            ? p.cloth_integrator == 0u && (d.vbd_history_ready[env] & nk::kVbdHistoryValid) != 0u &&
                history_restart == 0u
            : ParticleStep(d, p, particle) < p.dt;
        const Vec3 discrete = second_order ? velocity * 1.5f - d.vbd_history_vel[slot] * 0.5f : velocity;
        vector(C::VbdDiscreteMomentumX, discrete / inverse_mass);
        if (second_order) add(C::VbdBdfParticles, 1.0);
        if (p.stage == EnergyStage::Solved) {
            vector(C::VbdGravityImpulseX, Vec3{p.gravity[0], p.gravity[1], p.gravity[2]} * (p.dt / inverse_mass));
            vector(C::VbdRowImpulseX, d.particle_row_impulse[particle]);
        }
        add(C::VbdDynamicParticles, 1.0);
        if (p.stage == EnergyStage::Begin) continue;
        const float step = ParticleStep(d, p, particle);
        auto& minimum = values[static_cast<uint32_t>(C::MinVbdEffectiveDt)];
        minimum = fmin(minimum, double(step));
        maximum(C::MaxVbdEffectiveDt, step);
        if (p.stage != EnergyStage::Solved) continue;
        VertexBlockView block;
        block.elements = m.vbd_elements;
        block.membrane_start = d.vbd_membrane_start;
        block.offsets = m.vbd_incidence_offsets;
        block.incidence = m.vbd_incidence;
        block.start = d.particle_prev_pos;
        block.free_rate = d.vbd_free_rate;
        block.free_velocity = d.vbd_free_velocity;
        block.inertia = d.vbd_inertia;
        block.effective_step = d.vbd_step;
        block.layout.begin = p.vbd_begin;
        block.layout.vertices = p.vbd_vertices;
        block.layout.elements = p.vbd_elements;
        block.layout.particles_per_env = p.particles_per_env;
        block.layout.env_count = p.env_count;
        block.dt = p.dt;
        const Vec3 displacement = d.particle_vel[particle] * p.dt;
        const Vec3 force = VertexBlockForceDouble(block, d.particle_vel, env, vertex,
            nk::vbd::InertialGradient(d.particle_vel[particle], d.vbd_free_rate[slot], d.vbd_inertia[slot], p.dt),
            d.particle_row_impulse[particle] / p.dt);
        const Vec3 defect = force * p.dt;
        vector(C::VbdMomentumDefectX, defect);
        vector(C::VbdAngularDefectX, position.Cross(defect));
        const Vec3 error = nk::vbd::MomentumResidualVelocity(force, inverse_mass, step);
        maximum(C::MaxVbdMomentumVelocityError, Finite(error)
            ? fmaxf(fabsf(error.x), fmaxf(fabsf(error.y), fabsf(error.z))) : nanf(""));
        maximum(C::MaxVbdForce, Finite(force)
            ? fmaxf(fabsf(force.x), fmaxf(fabsf(force.y), fabsf(force.z))) : nanf(""));
        maximum(C::MaxAbsoluteVertexResidualWork, fabs(Dot(force, displacement)));
    }
    for (uint32_t local = threadIdx.x; local < p.grid_nodes_per_env; local += blockDim.x) {
        if (p.stage != EnergyStage::Free && p.stage != EnergyStage::Solved) break;
        const uint32_t node = env * p.grid_nodes_per_env + local;
        const uint32_t lattice_nodes = p.grid_nodes_per_env / nk::kMpmLattices;
        const uint32_t lattice = local / lattice_nodes, index = local % lattice_nodes;
        const float shift = nk::MpmLatticeOffset(lattice);
        const Vec3 position{p.grid_origin[0] + (index % p.grid_dims[0] + shift) * p.grid_dx,
            p.grid_origin[1] + ((index / p.grid_dims[0]) % p.grid_dims[1] + shift) * p.grid_dx,
            p.grid_origin[2] + (index / (p.grid_dims[0] * p.grid_dims[1]) + shift) * p.grid_dx};
        const Vec3 velocity = d.grid_velocity[node];
        const float mass = d.grid_mass[node];
        if (!Finite(velocity) || !isfinite(mass)) add(C::NonfiniteParticles, 1.0);
        if (mass > 0.0f) momentum(mass, position, velocity, {});
    }
    for (uint32_t local = threadIdx.x; local < p.bodies_per_env; local += blockDim.x) {
        const uint32_t body = env * p.bodies_per_env + local;
        if (m.body_to_link && m.body_to_link[body] != ~0u) continue;
        const auto pose = ComposeFrame(d.body_pose[body], d.body_inertial_frame[body]);
        const Vec3 velocity = d.body_linear_velocity[body];
        const Vec3 angular = InverseRotate(pose.rotation, d.body_angular_velocity[body]);
        const Vec3 inverse = d.body_inv_inertia[body];
        const float inverse_mass = d.body_inv_mass[body];
        if (!Finite(pose) || !Finite(velocity) || !Finite(angular) || !Finite(inverse) ||
            !isfinite(inverse_mass)) add(C::NonfiniteBodies, 1.0);
        if (!(inverse_mass > 0.0f)) continue;
        const Vec3 spin = mg::RotateByQuatNormalized(pose.rotation,
            {inverse.x > 0.0f ? angular.x / inverse.x : 0.0f,
             inverse.y > 0.0f ? angular.y / inverse.y : 0.0f,
             inverse.z > 0.0f ? angular.z / inverse.z : 0.0f});
        momentum(1.0 / inverse_mass, pose.position, velocity, spin);
    }
    for (uint32_t local = threadIdx.x; local < p.links_per_env; local += blockDim.x) {
        const uint32_t link = env * p.links_per_env + local;
        const auto pose = d.energy_link_pose[link];
        const auto world = d.energy_link_velocity[link];
        const Vec3 angular = InverseRotate(pose.rotation, {world.v[0], world.v[1], world.v[2]});
        const Vec3 linear = InverseRotate(pose.rotation, {world.v[3], world.v[4], world.v[5]});
        if (!Finite(pose) || !Finite(angular) || !Finite(linear) || !isfinite(d.q[link]) ||
            !isfinite(d.qdot[link])) add(C::NonfiniteLinks, 1.0);
        const float velocity[6] = {angular.x, angular.y, angular.z, linear.x, linear.y, linear.z};
        double spatial[6]{};
        const auto inertia = m.link_inertia[link];
        for (uint32_t r = 0u; r < 6u; ++r)
            for (uint32_t c = 0u; c < 6u; ++c) spatial[r] += double(inertia.m[r * 6u + c]) * velocity[c];
        const Vec3 force = mg::RotateByQuatNormalized(pose.rotation,
            {float(spatial[3]), float(spatial[4]), float(spatial[5])});
        const Vec3 spin = mg::RotateByQuatNormalized(pose.rotation,
            {float(spatial[0]), float(spatial[1]), float(spatial[2])});
        add(C::DynamicMass, inertia.m[21]);
        vector(C::LinearMomentumX, force);
        vector(C::AngularMomentumX, spin + pose.position.Cross(force));
    }
    if (p.stage == EnergyStage::Solved) {
        if (threadIdx.x == 0u && p.rows_per_env > 0u && d.solver_residual != nullptr) {
            for (uint32_t c = 0u; c < 4u; ++c)
                values[static_cast<uint32_t>(C::SolverContactNormalResidual) + c] = d.solver_residual[env * 4u + c];
            add(C::SolverResidualMeasured, 1.0);
        }
        const auto* rows = reinterpret_cast<const NkRow*>(d.urows);
        const uint32_t first_drive = p.contact_rows + p.limit_rows + p.friction_rows;
        const uint32_t bound = ContactRowBound(d.contact_row_extent, env, p.contact_rows);
        for (uint32_t local = LedgerRow(threadIdx.x, bound, p.contact_rows); local < p.rows_per_env;
             local = LedgerRow(local + blockDim.x, bound, p.contact_rows)) {
            const uint32_t row = env * p.rows_per_env + local;
            const auto r = rows[row];
            if (!(r.flags & nk::nk_row_flags::kActive)) continue;
            add(C::ActiveRows, 1.0);
            if (local >= first_drive && local < first_drive + p.drive_rows) continue;
            if (r.flags & (nk::nk_row_flags::kTendonDrive | nk::nk_row_flags::kTendonElastic)) continue;
            if (r.flags & nk::nk_row_flags::kMaterialBlock) continue;
            const auto a = SidePower(r.a, false, row, m, d, p);
            const auto b = SidePower(r.b, true, row, m, d, p);
            const double work = double(d.lambda[row]) * (a.physical + b.physical);
            if (work > 0.0) {
                add(C::EnergyInjectingPassiveRows, 1.0);
                maximum(C::MaxPassiveRowEnergyGain, work);
            }
        }
    }
    __shared__ double reduction[kThreads];
    float* output = d.physics_stage_metrics +
        (record * nk::kEnergyStageCount + static_cast<uint32_t>(p.stage)) * columns;
    for (uint32_t c = 0u; c < columns; ++c) {
        const bool minimum = c == static_cast<uint32_t>(C::MinVbdEffectiveDt);
        const bool maximum = c == static_cast<uint32_t>(C::MaxVbdMomentumVelocityError) ||
            c == static_cast<uint32_t>(C::MaxVbdForce) || c == static_cast<uint32_t>(C::MaxVbdEffectiveDt) ||
            c == static_cast<uint32_t>(C::MaxPassiveRowEnergyGain) ||
            c == static_cast<uint32_t>(C::MaxAbsoluteVertexResidualWork);
        reduction[threadIdx.x] = values[c];
        __syncthreads();
        for (uint32_t stride = blockDim.x / 2u; stride > 0u; stride /= 2u) {
            if (threadIdx.x < stride) {
                const double other = reduction[threadIdx.x + stride];
                double& held = reduction[threadIdx.x];
                held = !isfinite(held) || !isfinite(other) ? double(nanf("")) :
                    minimum ? fmin(held, other) : maximum ? fmax(held, other) : held + other;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0u) {
            output[c] = c == static_cast<uint32_t>(C::Dt) ? p.dt :
                minimum && reduction[0] == DBL_MAX ? 0.0f : float(reduction[0]);
            if (!isfinite(output[c])) atomicOr(d.energy_ledger_status + record, nk::energy_status::kNonfinite);
        }
        __syncthreads();
    }
    // Contact detection resolves the integration rule after the entry sample.
    // A restarted interval uses physical entry momentum in its discrete balance.
    if (restarted_history) {
        float* begin = d.physics_stage_metrics + record * nk::kEnergyStageCount * columns;
        for (uint32_t axis = 0u; axis < 3u; ++axis) {
            reduction[threadIdx.x] = begin_discrete[axis];
            __syncthreads();
            for (uint32_t stride = blockDim.x / 2u; stride > 0u; stride /= 2u) {
                if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
                __syncthreads();
            }
            if (threadIdx.x == 0u)
                begin[static_cast<uint32_t>(C::VbdDiscreteMomentumX) + axis] = float(reduction[0]);
            __syncthreads();
        }
        if (threadIdx.x == 0u) begin[static_cast<uint32_t>(C::VbdBdfParticles)] = 0.0f;
    }
}

}  // namespace

namespace readout_detail {

Status LaunchPhysicsStageMetrics(const ModelView& m, const DataView& d,
                                 const ReadoutEnergyLedgerParams& p, cudaStream_t stream) {
    if (p.env_count == 0u) return Status::Ok;
    LaunchCuda(PhysicsStageMetricsKernel, dim3(p.env_count), dim3(kThreads), 0u, stream, m, d, p);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace readout_detail

}  // namespace nuka::phi
