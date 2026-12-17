// Energy ledger accounting and interval state snapshot operators.

#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/readout/energy_ledger_internal.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::readout_detail;

constexpr uint32_t kColumns = nk::kEnergyColumnCount;
constexpr uint32_t kForceWorkColumn = kColumns;
constexpr uint32_t kReductionColumns = kColumns + 1u;
static_assert(kColumns == 45u, "energy field record must match its named columns");

__device__ uint32_t Column(EnergyColumn value) { return static_cast<uint32_t>(value); }
__device__ nk::Spatial6 ComTwist(Vec3 angular, Vec3 linear) {
    return {{angular.x, angular.y, angular.z, linear.x, linear.y, linear.z}};
}
// Wrenches contain world force then COM torque; twists contain angular then COM linear velocity.
__device__ double LoadWork(const nk::Spatial6& wrench, const nk::Spatial6& before,
                          const nk::Spatial6& solved, float dt) {
    double work = 0.0;
    for (uint32_t k = 0u; k < 3u; ++k)
        work += double(wrench.v[k]) * (double(before.v[k + 3u]) + solved.v[k + 3u]) +
                double(wrench.v[k + 3u]) * (double(before.v[k]) + solved.v[k]);
    return 0.5 * dt * work;
}

__device__ nk::MpmMaterial EnergyMpmMaterial(const DataView& d, uint32_t particle) {
    return reinterpret_cast<const nk::MpmMaterial*>(d.mpm_material_table)[d.particle_material_id[particle]];
}

__global__ void EnergyGridClearKernel(DataView d, ReadoutEnergyLedgerParams p) {
    const size_t node = size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (node >= size_t{p.env_count} * p.grid_nodes_per_env) return;
    d.energy_grid_entry_mass[node] = 0.0;
    for (uint32_t a = 0u; a < 3u; ++a) {
        d.energy_grid_entry_momentum[3u * node + a] = 0.0;
        d.energy_grid_stress_impulse[3u * node + a] = 0.0;
        d.energy_grid_viscous_impulse[3u * node + a] = 0.0;
    }
    d.energy_grid_free_velocity[node] = d.grid_velocity[node];
    d.energy_grid_prescribed[node] = 0u;
}

// Reconstruct transfer contributions in private double sums without changing the simulation grid.
__global__ void EnergyMpmTransferKernel(DataView d, ReadoutEnergyLedgerParams p) {
    const uint32_t at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= p.env_count * p.mpm_particles_per_env) return;
    const uint32_t env = at / p.mpm_particles_per_env;
    const uint32_t particle = env * p.particles_per_env + at % p.mpm_particles_per_env;
    const size_t record = size_t{env} * p.substeps + p.slot;
    if (d.particle_material_id[particle] >= p.mpm_material_count) {
        atomicOr(d.energy_ledger_status + record, nk::energy_status::kGridMaterial);
        return;
    }
    const auto material = EnergyMpmMaterial(d, particle);
    const Vec3 position = d.particle_pos[particle], velocity = d.particle_vel[particle];
    const double mass = d.particle_inv_mass[particle] > 0.0f ? 1.0 / d.particle_inv_mass[particle] : 0.0;
    const float* affine = d.particle_C + size_t{particle} * 9u;
    const float* stress = d.mpm_particle_stress + size_t{particle} * 9u;
    const float* deformation = d.particle_F + size_t{particle} * 9u;
    const double j_visc = nk::material::detail::Determinant(deformation) * material.viscosity;
    nk::MpmCompactAxis axes[3];
    MpmEnergyAxes(position, p, axes);
    float inverse[6];
    if (!nk::MpmApicInverse(axes, 1.0f / p.grid_dx, inverse)) {
        atomicOr(d.energy_ledger_status + record, nk::energy_status::kGridMaterial);
        return;
    }
    if (p.mpm_implicit_stress && material.viscosity > 0.0f)
        atomicOr(d.energy_ledger_status + record, nk::energy_status::kGridMaterial);
    if (mass == 0.0)
        for (int k = 0; k < 9; ++k)
            if (stress[k] != 0.0f) atomicOr(d.energy_ledger_status + record, nk::energy_status::kGridMaterial);
    for (uint32_t lattice = 0u; lattice < nk::kMpmLattices; ++lattice)
        for (uint32_t z = 0u; z < nk::kMpmStencilWidth; ++z)
            for (uint32_t y = 0u; y < nk::kMpmStencilWidth; ++y)
                for (uint32_t x = 0u; x < nk::kMpmStencilWidth; ++x) {
                    const int64_t node = nk::MpmNodeIndex(env, lattice, axes[0].base[lattice] + x,
                        axes[1].base[lattice] + y, axes[2].base[lattice] + z, p.grid_dims, p.grid_nodes_per_env);
                    if (node < 0) continue;
                    const double weight = double(nk::kMpmLatticeShare) * axes[0].w[lattice][x] *
                        axes[1].w[lattice][y] * axes[2].w[lattice][z];
                    if (mass == 0.0 && float(weight * d.particle_vol0[particle]) > 0.0f)
                        atomicExch(d.energy_grid_prescribed + node, 1u);
                    atomicAdd(d.energy_grid_entry_mass + node, weight * mass);
                    const float shift = nk::MpmLatticeOffset(lattice);
                    const double offset[3] = {
                        p.grid_origin[0] + (float(axes[0].base[lattice] + x) + shift) * p.grid_dx - position.x,
                        p.grid_origin[1] + (float(axes[1].base[lattice] + y) + shift) * p.grid_dx - position.y,
                        p.grid_origin[2] + (float(axes[2].base[lattice] + z) + shift) * p.grid_dx - position.z};
                    const double gradient[3] = {
                        inverse[0] * offset[0] + inverse[3] * offset[1] + inverse[4] * offset[2],
                        inverse[3] * offset[0] + inverse[1] * offset[1] + inverse[5] * offset[2],
                        inverse[4] * offset[0] + inverse[5] * offset[1] + inverse[2] * offset[2]};
                    const float linear[3] = {velocity.x, velocity.y, velocity.z};
                    for (uint32_t a = 0u; a < 3u; ++a) {
                        double momentum = linear[a], impulse = 0.0, viscous = 0.0;
                        for (uint32_t b = 0u; b < 3u; ++b) {
                            momentum += affine[3u * a + b] * offset[b];
                            impulse += stress[3u * a + b] * gradient[b];
                            viscous += j_visc * (affine[3u * a + b] + affine[3u * b + a]) * gradient[b];
                        }
                        atomicAdd(d.energy_grid_entry_momentum + 3u * node + a, weight * mass * momentum);
                        if (!p.mpm_implicit_stress) {
                            const double scale = -double(p.dt) * weight * d.particle_vol0[particle];
                            atomicAdd(d.energy_grid_stress_impulse + 3u * node + a, scale * impulse);
                            atomicAdd(d.energy_grid_viscous_impulse + 3u * node + a, scale * viscous);
                        }
                    }
                }
}

// Transfer loss is the weighted least-squares residual, so subtraction of almost equal energies cannot change its sign.
__device__ double MpmTransferLoss(const DataView& d, const ReadoutEnergyLedgerParams& p,
    uint32_t particle, Vec3 position, Vec3 velocity, const float* affine, bool scatter) {
    const uint32_t env = particle / p.particles_per_env;
    const double mass = 1.0 / d.particle_inv_mass[particle];
    const float linear[3] = {velocity.x, velocity.y, velocity.z};
    nk::MpmCompactAxis axes[3];
    MpmEnergyAxes(position, p, axes);
    double loss = 0.0;
    for (uint32_t lattice = 0u; lattice < nk::kMpmLattices; ++lattice)
        for (uint32_t z = 0u; z < nk::kMpmStencilWidth; ++z)
            for (uint32_t y = 0u; y < nk::kMpmStencilWidth; ++y)
                for (uint32_t x = 0u; x < nk::kMpmStencilWidth; ++x) {
                    const int64_t node = nk::MpmNodeIndex(env, lattice, axes[0].base[lattice] + x,
                        axes[1].base[lattice] + y, axes[2].base[lattice] + z, p.grid_dims, p.grid_nodes_per_env);
                    if (node < 0) continue;
                    const double weight = double(nk::kMpmLatticeShare) * axes[0].w[lattice][x] *
                        axes[1].w[lattice][y] * axes[2].w[lattice][z];
                    const float shift = nk::MpmLatticeOffset(lattice);
                    const double offset[3] = {
                        scatter ? p.grid_origin[0] + (float(axes[0].base[lattice] + x) + shift) * p.grid_dx - position.x
                                : axes[0].offset[lattice][x] * p.grid_dx,
                        scatter ? p.grid_origin[1] + (float(axes[1].base[lattice] + y) + shift) * p.grid_dx - position.y
                                : axes[1].offset[lattice][y] * p.grid_dx,
                        scatter ? p.grid_origin[2] + (float(axes[2].base[lattice] + z) + shift) * p.grid_dx - position.z
                                : axes[2].offset[lattice][z] * p.grid_dx};
                    const Vec3 solved = d.grid_velocity[node];
                    const double grid[3] = {solved.x, solved.y, solved.z};
                    const double entry_mass = d.energy_grid_entry_mass[node];
                    for (uint32_t a = 0u; a < 3u; ++a) {
                        double fitted = linear[a];
                        for (uint32_t b = 0u; b < 3u; ++b) fitted += affine[3u * a + b] * offset[b];
                        const double reference = scatter ?
                            (d.grid_inv_mass[node] > 0.0f && entry_mass > 0.0
                                ? d.energy_grid_entry_momentum[3u * node + a] / entry_mass : 0.0) : grid[a];
                        const double error = fitted - reference;
                        loss += 0.5 * mass * weight * error * error;
                    }
                }
    return loss;
}

struct EnergyMpmArithmetic {
    __device__ static float Sum3(float a, float b, float c) { return __fadd_rn(__fadd_rn(a, b), c); }
};

__device__ bool MpmReturnEnergy(const DataView& d, const ReadoutEnergyLedgerParams& p,
    uint32_t particle, const nk::MpmMaterial& material, double* plastic_loss, double* averaging_work) {
    const size_t base = size_t{particle} * 9u;
    const float* initial = d.energy_mpm_start_F + base;
    const float* affine = d.particle_C + base;
    const float alpha = d.energy_mpm_start_plastic[particle];
    const float* plastic = d.energy_mpm_start_plastic_F ? d.energy_mpm_start_plastic_F + base : nullptr;
    nk::material::MpmMaterialTrial accepted;
    const auto status = nk::material::EvaluateMpmMaterialTrial<EnergyMpmArithmetic>(
        material, {initial, plastic, alpha}, affine, p.dt, accepted);
    if (status != nk::material::ConstitutiveStatus::Ok) return false;
    double accepted_energy = 0.0, actual_energy = 0.0;
    const float next_alpha = accepted.has_plastic_history ? accepted.equivalent_plastic_strain : alpha;
    if (nk::material::EvaluateMpmStoredEnergy(material, accepted.elastic_f, next_alpha, accepted_energy) !=
            nk::material::ConstitutiveStatus::Ok ||
        nk::material::EvaluateMpmStoredEnergy(material, d.particle_F + base,
            d.particle_plastic[particle], actual_energy) != nk::material::ConstitutiveStatus::Ok) return false;
    *averaging_work = d.particle_vol0[particle] * (actual_energy - accepted_energy);
    *plastic_loss = 0.0;
    if (material.model_kind == nk::MpmMaterial::kHenckyJ2 || material.model_kind == 4.0f) {
        float map[9], unreturned[9];
        for (int k = 0; k < 9; ++k) map[k] = p.dt * affine[k] + (k % 4 == 0 ? 1.0f : 0.0f);
        nk::material::mpm_detail::Mat3Mul<EnergyMpmArithmetic>(map, initial, unreturned);
        double trial_energy = 0.0;
        if (nk::material::EvaluateMpmStoredEnergy(material, unreturned, alpha, trial_energy) !=
            nk::material::ConstitutiveStatus::Ok) return false;
        *plastic_loss = d.particle_vol0[particle] * (trial_energy - accepted_energy);
    }
    return true;
}

// Read-only FK uses private poses and world velocities; dynamics scratch stays untouched.
__global__ void EnergyLinkFramesKernel(ModelView m, DataView d, ReadoutEnergyLedgerParams p) {
    const uint32_t art = blockIdx.x;
    if (art >= p.env_count * p.artics_per_env || threadIdx.x != 0u) return;
    const uint32_t offset = m.articulation_link_offset[art];
    const uint32_t count = m.articulation_link_count[art];
    for (uint32_t local = 0u; local < count; ++local) {
        const uint32_t link = offset + local;
        const uint32_t parent = m.parent_link[link];
        const auto type = static_cast<ArticulationJointType>(m.joint_type[link]);
        math::Transform pose{}, unprojected{};
        Vec3 angular{}, linear{}, no_angular{}, no_linear{};
        const bool projected = p.stage == EnergyStage::Projected && p.pos_pass;
        if (p.stage == EnergyStage::Begin) d.energy_link_start_rotation[link] = d.joint_rotation[link];
        if (parent == ~0u && type == ArticulationJointType::FloatingBase) {
            pose = unprojected = d.base_pose[art];
            if (p.stage == EnergyStage::Begin) d.energy_base_start_pose[art] = pose;
            const auto velocity = d.link_velocity[link];
            angular = mg::RotateByQuatNormalized(pose.rotation,
                {velocity.v[0], velocity.v[1], velocity.v[2]});
            linear = mg::RotateByQuatNormalized(pose.rotation,
                {velocity.v[3], velocity.v[4], velocity.v[5]});
            no_angular = angular;
            no_linear = linear;
            if (projected) {
                unprojected = d.energy_base_start_pose[art];
                unprojected.position += linear * p.dt;
                const float h = 0.5f * p.dt;
                unprojected.rotation = mg::QuatNormalizeRsqrt(mg::QuatMul(unprojected.rotation,
                    mg::MakeQuat(1.0f, h * velocity.v[0], h * velocity.v[1], h * velocity.v[2])), 1.0e-12f);
                no_angular = mg::RotateByQuatNormalized(unprojected.rotation,
                    {velocity.v[0], velocity.v[1], velocity.v[2]});
            }
        } else {
            const float coordinate = d.q[link];
            const float no_position = projected ? d.energy_link_start_q[link] + p.dt * d.qdot[link] : coordinate;
            const math::Quat rotation = d.joint_rotation[link];
            math::Quat no_turn = rotation;
            if (type == ArticulationJointType::Spherical && projected) {
                const auto velocity = d.joint_angular_velocity[link];
                const float h = 0.5f * p.dt;
                no_turn = mg::QuatNormalizeRsqrt(
                    mg::QuatMul(d.energy_link_start_rotation[link],
                        mg::MakeQuat(1.0f, h * velocity.x, h * velocity.y, h * velocity.z)), 1.0e-12f);
            }
            pose = JointRelativeFrame(type, m.joint_axis[link], m.link_local_pose[link],
                                       m.parent_offset[link], coordinate, rotation);
            unprojected = JointRelativeFrame(type, m.joint_axis[link], m.link_local_pose[link],
                                              m.parent_offset[link], no_position, no_turn);
            if (parent != ~0u) {
                const uint32_t parent_link = offset + parent;
                const auto pv = d.energy_link_velocity[parent_link];
                const auto npv = d.energy_link_unprojected_velocity[parent_link];
                angular = {pv.v[0], pv.v[1], pv.v[2]};
                no_angular = {npv.v[0], npv.v[1], npv.v[2]};
                pose = ComposeFrame(d.energy_link_pose[parent_link], pose);
                unprojected = ComposeFrame(d.energy_link_unprojected_pose[parent_link], unprojected);
                linear = Vec3{pv.v[3], pv.v[4], pv.v[5]} +
                    angular.Cross(pose.position - d.energy_link_pose[parent_link].position);
                no_linear = Vec3{npv.v[3], npv.v[4], npv.v[5]} + no_angular.Cross(
                    unprojected.position - d.energy_link_unprojected_pose[parent_link].position);
            }
            const Vec3 axis = mg::RotateByQuatNormalized(pose.rotation, JointUnitAxis(m.joint_axis[link]));
            const Vec3 no_axis = mg::RotateByQuatNormalized(unprojected.rotation, JointUnitAxis(m.joint_axis[link]));
            if (type == ArticulationJointType::Revolute) angular += axis * d.qdot[link];
            if (type == ArticulationJointType::Revolute) no_angular += no_axis * d.qdot[link];
            if (type == ArticulationJointType::Prismatic) linear += axis * d.qdot[link];
            if (type == ArticulationJointType::Prismatic) no_linear += no_axis * d.qdot[link];
            if (type == ArticulationJointType::Spherical) {
                angular += mg::RotateByQuatNormalized(pose.rotation, d.joint_angular_velocity[link]);
                no_angular += mg::RotateByQuatNormalized(unprojected.rotation, d.joint_angular_velocity[link]);
            }
        }
        d.energy_link_pose[link] = pose;
        d.energy_link_unprojected_pose[link] = unprojected;
        d.energy_link_velocity[link] = {{angular.x, angular.y, angular.z, linear.x, linear.y, linear.z}};
        d.energy_link_unprojected_velocity[link] = {{no_angular.x, no_angular.y, no_angular.z,
            no_linear.x, no_linear.y, no_linear.z}};
    }
}

struct CompliantShare {
    double force = 0.0;
    double conservative = 0.0;
    double damping = 0.0;
    double response = 0.0;
};

__device__ bool CompliantSpringRow(const NkRow& r, const DataView& d, uint32_t row) {
    constexpr uint32_t excluded = nk::nk_row_flags::kSpeculative | nk::nk_row_flags::kVelocityOnly |
        nk::nk_row_flags::kBlockTangent | nk::nk_row_flags::kMaterialBlock;
    return d.row_compliant_storage != nullptr && (r.flags & nk::nk_row_flags::kMuJoCo) && !(r.flags & excluded) &&
           d.row_compliant_storage[size_t{row} * 4u] > 0.0f;
}

// Negated conservative force at the midpoint of the solved displacement, with the active set
// responding to both damping and the change in spring excitation.
__device__ CompliantShare CompliantStorageForce(const NkRow& r, uint32_t row, double impulse,
                                                const DataView& d, const ReadoutEnergyLedgerParams& p) {
    CompliantShare out;
    if (!CompliantSpringRow(r, d, row) || !(p.dt > 0.0f)) return out;
    const float* stored = d.row_compliant_storage + size_t{row} * 4u;
    const double damping_impulse = stored[2];
    out.response = stored[3];
    const double inverse_mass = out.response + double(r.compliance_alpha);
    const bool valid_impulse = (r.flags & nk::nk_row_flags::kBilateralLoop)
        ? (impulse != 0.0) : (impulse > 0.0);
    if (!valid_impulse || !(inverse_mass > 0.0)) return out;
    out.damping = damping_impulse;
    out.conservative = impulse - damping_impulse;
    out.force = -out.conservative / double(p.dt) + 0.5 * stored[1];
    return out;
}

// Rows of an env's damping split: solved rows strictly inside their bounds and friction cones.
__device__ bool DampingSplitMember(const NkRow* rows, const float* lambda, uint32_t row) {
    const NkRow& r = rows[row];
    if (!(r.flags & nk::nk_row_flags::kActive) || (r.flags & nk::nk_row_flags::kMaterialBlock)) return false;
    const float impulse = lambda[row];
    const float tolerance = 1e-6f * fmaxf(1.0f, fabsf(impulse));
    if (impulse == 0.0f || !(impulse > r.lower + tolerance) || !(impulse < r.upper - tolerance)) return false;
    if (!(r.flags & nk::nk_row_flags::kBlockTangent)) return true;
    const uint32_t count = r.group_normal_count;
    const float primary = r.mu, secondary = r.friction_secondary > 0.0f ? r.friction_secondary : r.mu;
    if (count == 0u || !(primary > 0.0f) || !(secondary > 0.0f)) return false;
    const uint32_t normal = r.group_first + (row - r.group_first) % count;
    return hypotf(lambda[normal + count] / primary, lambda[normal + 2u * count] / secondary) <
           (1.0f - 1e-4f) * lambda[normal];
}

__device__ RowForward StoredForward(const NkRow& r, const float* base, uint32_t dofs) {
    RowForward forward;
    if (r.a.kind == nk::kNkSideArtic) forward.side[0] = base;
    if (r.b.kind == nk::kNkSideArtic) forward.side[1] = base + dofs;
    return forward;
}


// Independent response components share a factor buffer; each factor splits damping and spring excitation.
// Dependent rows carry zero force in the semidefinite solve.
__global__ void EnergyDampingSplitKernel(DataView d, ReadoutEnergyLedgerParams p) {
    constexpr uint32_t capacity = nk::kEnergySplitCapacity;
    constexpr size_t double_words = sizeof(double) / sizeof(uint32_t);
    __shared__ uint32_t members[capacity], small_members[capacity];
    __shared__ double rhs[capacity], original[capacity];
    __shared__ uint32_t dropped[capacity], warp_counts[kThreads / 32u];
    __shared__ uint32_t total, component_count, selected;
    const uint32_t env = blockIdx.x;
    if (env >= p.env_count) return;
    const auto* rows = reinterpret_cast<const NkRow*>(d.urows);
    float* const storage = d.row_compliant_storage;
    const uint32_t first = env * p.rows_per_env, dofs = p.dofs_per_artic;
    const uint32_t bound = ContactRowBound(d.contact_row_extent, env, p.contact_rows);
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    // A larger arena holds the active list at its tail, beyond a capacity-squared matrix prefix.
    uint32_t* const active = p.rows_per_env > capacity
        ? reinterpret_cast<uint32_t*>(d.energy_split_matrix + size_t{first} * capacity) +
              size_t{p.rows_per_env} * (double_words * capacity - 1u)
        : small_members;
    if (threadIdx.x == 0u) total = 0u;
    __syncthreads();
    bool spring = false;
    for (uint32_t base = 0u; base < p.rows_per_env; base += blockDim.x) {
        const uint32_t local = base + threadIdx.x, row = first + local;
        const bool scanned = local < p.rows_per_env && (local >= p.contact_rows || local < bound);
        const bool member = scanned && DampingSplitMember(rows, d.lambda, row);
        if (scanned && !member) {
            storage[size_t{row} * 4u + 1u] = 0.0f;
            storage[size_t{row} * 4u + 2u] = 0.0f;
        }
        const bool signed_spring = (rows[row].flags & nk::nk_row_flags::kBilateralLoop)
            ? (d.lambda[row] != 0.0f) : (d.lambda[row] > 0.0f);
        spring |= member && CompliantSpringRow(rows[row], d, row) && signed_spring;
        const uint32_t ballot = __ballot_sync(0xffffffffu, member);
        if (lane == 0u) warp_counts[warp] = __popc(ballot);
        __syncthreads();
        uint32_t offset = total + __popc(ballot & ((1u << lane) - 1u));
        for (uint32_t w = 0u; w < warp; ++w) offset += warp_counts[w];
        if (member) active[offset] = row;
        __syncthreads();
        if (threadIdx.x == 0u)
            for (uint32_t w = 0u; w < blockDim.x / 32u; ++w) total += warp_counts[w];
        __syncthreads();
    }
    if (!__syncthreads_or(spring)) return;
    const auto* mass_factor = static_cast<const float*>(d.m_factor);
    const auto* inv_mass = static_cast<const float*>(d.body_inv_mass);
    const auto* inv_inertia = static_cast<const math::SymmetricMat3*>(d.body_world_inv_inertia);
    const auto points = PointMasses(d);
    for (uint32_t k = threadIdx.x; k < total; k += blockDim.x) {
        const uint32_t row = active[k];
        if (dofs > 0u)
            ForwardRowSides(rows[row], row, d.chain_jacobian, d.chain_jacobian_b, mass_factor, dofs,
                            d.energy_split_forward + size_t{row} * 2u * dofs);
    }
    __syncthreads();
    for (uint32_t seed = 0u; seed < total; ++seed) {
        if (threadIdx.x == 0u) selected = active[seed];
        __syncthreads();
        if (selected == ~0u) continue;
        if (threadIdx.x == 0u) {
            members[0] = selected;
            active[seed] = ~0u;
            component_count = 1u;
        }
        __syncthreads();
        for (uint32_t front = 0u; front < component_count; ++front) {
            const uint32_t ri = members[front];
            const RowForward fi = StoredForward(rows[ri], d.energy_split_forward + size_t{ri} * 2u * dofs, dofs);
            bool finite = true;
            for (uint32_t at = threadIdx.x; at < total; at += blockDim.x) {
                const uint32_t rj = active[at];
                if (rj == ~0u) continue;
                const RowForward fj = StoredForward(rows[rj], d.energy_split_forward + size_t{rj} * 2u * dofs, dofs);
                const double coupling = ri >= rj
                    ? PairDrivenRowCoupling(rows[ri], fi, rows[rj], fj, mass_factor, inv_mass, inv_inertia, points, dofs)
                    : PairDrivenRowCoupling(rows[rj], fj, rows[ri], fi, mass_factor, inv_mass, inv_inertia, points, dofs);
                finite &= isfinite(coupling);
                if (coupling == 0.0) continue;
                const uint32_t index = atomicAdd(&component_count, 1u);
                if (index < capacity) members[index] = rj;
                active[at] = ~0u;
            }
            const bool invalid = __syncthreads_or(!finite) != 0;
            if (component_count > capacity || invalid) {
                for (uint32_t local = threadIdx.x; local < p.rows_per_env; local += blockDim.x)
                    storage[size_t{first + local} * 4u] = 0.0f;
                if (threadIdx.x == 0u)
                    atomicOr(d.energy_ledger_status + size_t{env} * p.substeps + p.slot,
                        invalid ? nk::energy_status::kNonfinite : nk::energy_status::kStorageCapacity);
                return;
            }
        }
        const uint32_t n = component_count;
        // Slot order makes the factor independent of the discovery order across threads.
        if (threadIdx.x == 0u)
            for (uint32_t i = 1u; i < n; ++i) {
                const uint32_t value = members[i];
                uint32_t j = i;
                for (; j > 0u && members[j - 1u] > value; --j) members[j] = members[j - 1u];
                members[j] = value;
            }
        __syncthreads();
        for (uint32_t k = threadIdx.x; k < n; k += blockDim.x) {
            const uint32_t row = members[k];
            rhs[k] = 0.0;
            if (rows[row].flags & nk::nk_row_flags::kMuJoCo) {
                const auto a = SidePower(rows[row].a, false, row, {}, d, p);
                const auto b = SidePower(rows[row].b, true, row, {}, d, p);
                rhs[k] = -double(storage[size_t{row} * 4u + 2u]) * (a.physical + b.physical);
            }
        }
        __syncthreads();
        // Each connected response block uses the environment's matrix prefix.
        double* const a = d.energy_split_matrix + size_t{first} * capacity;
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t ri = members[i];
            const RowForward fi = StoredForward(rows[ri], d.energy_split_forward + size_t{ri} * 2u * dofs, dofs);
            for (uint32_t j = 0u; j <= i; ++j) {
                const uint32_t rj = members[j];
                const RowForward fj = StoredForward(rows[rj], d.energy_split_forward + size_t{rj} * 2u * dofs, dofs);
                double coupling = PairDrivenRowCoupling(rows[ri], fi, rows[rj], fj, mass_factor, inv_mass, inv_inertia,
                                                        points, dofs);
                if (i == j) {
                    const double scale = (rows[ri].flags & nk::nk_row_flags::kMuJoCo)
                        ? 1.0 + 0.5 * double(p.dt) * storage[size_t{ri} * 4u + 2u] : 1.0;
                    coupling += double(rows[ri].compliance_alpha) * scale;
                }
                a[size_t{i} * n + j] = coupling;
            }
            original[i] = a[size_t{i} * n + i];
        }
        __syncthreads();
        for (uint32_t k = 0u; k < n; ++k) {
            if (threadIdx.x == 0u) {
                const double pivot = a[size_t{k} * n + k];
                dropped[k] = pivot > 1e-9 * original[k] && pivot > 0.0 ? 0u : 1u;
                a[size_t{k} * n + k] = dropped[k] ? 1.0 : sqrt(pivot);
            }
            __syncthreads();
            const double diagonal = a[size_t{k} * n + k];
            for (uint32_t i = k + 1u + threadIdx.x; i < n; i += blockDim.x)
                a[size_t{i} * n + k] = dropped[k] ? 0.0 : a[size_t{i} * n + k] / diagonal;
            __syncthreads();
            for (uint32_t i = k + 1u + threadIdx.x; i < n; i += blockDim.x) {
                const double lik = a[size_t{i} * n + k];
                for (uint32_t j = k + 1u; j <= i; ++j) a[size_t{i} * n + j] -= lik * a[size_t{j} * n + k];
            }
            __syncthreads();
        }
        // The pivot reference diagonals are no longer needed after factorization.
        double* const spring_change = original;
        for (uint32_t k = threadIdx.x; k < n; k += blockDim.x) {
            const uint32_t row = members[k];
            const double displacement = double(p.dt) * (SideDisplacementRate(rows[row].a, false, row, d, p) +
                SideDisplacementRate(rows[row].b, true, row, d, p));
            spring_change[k] = CompliantSpringRow(rows[row], d, row) ? storage[size_t{row} * 4u] * displacement : 0.0;
        }
        __syncthreads();
        for (uint32_t k = 0u; k < n; ++k) {
            if (threadIdx.x == 0u) {
                rhs[k] = dropped[k] ? 0.0 : rhs[k] / a[size_t{k} * n + k];
                spring_change[k] = dropped[k] ? 0.0 : spring_change[k] / a[size_t{k} * n + k];
            }
            __syncthreads();
            for (uint32_t i = k + 1u + threadIdx.x; i < n; i += blockDim.x) {
                rhs[i] -= a[size_t{i} * n + k] * rhs[k];
                spring_change[i] -= a[size_t{i} * n + k] * spring_change[k];
            }
            __syncthreads();
        }
        for (uint32_t k = n; k > 0u; --k) {
            const uint32_t c = k - 1u;
            if (threadIdx.x == 0u) {
                rhs[c] = dropped[c] ? 0.0 : rhs[c] / a[size_t{c} * n + c];
                spring_change[c] = dropped[c] ? 0.0 : spring_change[c] / a[size_t{c} * n + c];
            }
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < c; i += blockDim.x) {
                rhs[i] -= a[size_t{c} * n + i] * rhs[c];
                spring_change[i] -= a[size_t{c} * n + i] * spring_change[c];
            }
            __syncthreads();
        }
        for (uint32_t k = threadIdx.x; k < n; k += blockDim.x) {
            storage[size_t{members[k]} * 4u + 1u] = float(spring_change[k]);
            storage[size_t{members[k]} * 4u + 2u] = float(rhs[k] * double(p.dt));
        }
        __syncthreads();
    }
}

// Writes one row's solved-stage ledger terms when the per-row readout is allocated.
__device__ void RecordRowTerms(const DataView& d, uint32_t row, nk::EnergyRowKind kind, double impulse,
                               double work, double storage, double rate, const CompliantShare& share,
                               float compliance) {
    if (d.energy_row_terms == nullptr) return;
    float* terms = d.energy_row_terms + size_t{row} * nk::kEnergyRowTermCount;
    const float values[nk::kEnergyRowTermCount] = {float(static_cast<uint32_t>(kind)), float(impulse),
        float(work), float(storage), float(rate), float(share.conservative), float(share.response), compliance};
    for (uint32_t k = 0u; k < nk::kEnergyRowTermCount; ++k) terms[k] = values[k];
}

__device__ Vec3 ElementPosition(const DataView& d, const ReadoutEnergyLedgerParams& p,
    uint32_t particle, bool no_position) {
    if (p.stage == EnergyStage::Solved)
        return d.particle_prev_pos[particle] + d.particle_vel[particle] * p.dt;
    return d.particle_pos[particle] -
        (no_position && p.pos_pass ? d.particle_pseudo_vel[particle] * p.dt : Vec3{});
}

// Contact reactions on prescribed particles are accumulated independently of solver impulses.
__global__ void EnergyKinematicImpulseKernel(DataView d, ReadoutEnergyLedgerParams p) {
    const size_t index = size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= size_t{p.env_count} * p.rows_per_env) return;
    const auto row = reinterpret_cast<const NkRow*>(d.urows)[index];
    if (!(row.flags & nk::nk_row_flags::kActive) || d.lambda[index] == 0.0f) return;
    PointMassView points;
    points.ranges = d.point_endpoint_ranges;
    points.terms = d.point_endpoint_terms;
    const NkRowSide sides[2] = {row.a, row.b};
    for (const auto& side : sides) {
        if (!PointMassView::IsPointSide(side.kind)) continue;
        for (uint32_t k = 0u; k < points.Count(side); ++k) {
            const auto term = points.At(side, k);
            if (term.kind != nk::kNkSideParticle || d.particle_inv_mass[term.index] > 0.0f) continue;
            const Vec3 impulse = term.jacobian * d.lambda[index];
            Vec3* output = d.energy_kinematic_contact_impulse + term.index;
            atomicAdd(&output->x, impulse.x);
            atomicAdd(&output->y, impulse.y);
            atomicAdd(&output->z, impulse.z);
        }
    }
}

__device__ double KinematicElasticWork(const ModelView& m, const DataView& d,
    const ReadoutEnergyLedgerParams& p, uint32_t particle) {
    return KinematicElasticReaction(m, d, p, particle).work;
}

__global__ void EnergyLedgerKernel(ModelView m, DataView d, ReadoutEnergyLedgerParams p) {
    const uint32_t env = blockIdx.x;
    if (env >= p.env_count) return;
    const size_t record = size_t{env} * p.substeps + p.slot;
    float* output = d.energy_ledger + record * kColumns;
    double* sum = d.energy_ledger_sum + record * kColumns;
    uint32_t* coverage = d.energy_ledger_status + record;
    if (p.stage == EnergyStage::Begin) {
        if (threadIdx.x == 0u) {
            *coverage = p.coverage_status;
            d.vbd_force_residual_work[record] = 0.0f;
        }
        for (uint32_t c = threadIdx.x; c < kColumns; c += blockDim.x) {
            output[c] = 0.0f;
            sum[c] = 0.0;
        }
    }
    __syncthreads();
    double values[kReductionColumns]{};
    const auto add = [&](EnergyColumn column, double value) {
        const uint32_t c = Column(column);
        values[c] += value;
        if (c >= Column(EnergyColumn::DriveWork) && c <= Column(EnergyColumn::ExternalWork))
            values[Column(EnergyColumn::Throughput)] += fabs(value);
        if (c >= Column(EnergyColumn::FrictionLoss) && c <= Column(EnergyColumn::RayleighLoss))
            values[Column(EnergyColumn::Throughput)] += fabs(value);
    };
    double kinetic = 0.0, gravity = 0.0, elastic = 0.0, position = 0.0, position_kinetic = 0.0;
    const Vec3 g = ResolveEnvGravity(d, env, p.gravity);
    const float g_comp[3] = {g.x, g.y, g.z};
    for (uint32_t local = threadIdx.x; local < p.particles_per_env; local += blockDim.x) {
        const uint32_t particle = env * p.particles_per_env + local;
        if (p.stage == EnergyStage::Begin) d.energy_particle_start[particle] = d.particle_pos[particle];
        const bool grid_particle = local < p.mpm_particles_per_env;
        if (grid_particle && p.stage == EnergyStage::Begin) {
            for (uint32_t k = 0u; k < 9u; ++k) {
                d.energy_mpm_start_F[size_t{particle} * 9u + k] = d.particle_F[size_t{particle} * 9u + k];
                if (d.energy_mpm_start_plastic_F)
                    d.energy_mpm_start_plastic_F[size_t{particle} * 9u + k] = d.particle_plastic_F[size_t{particle} * 9u + k];
            }
            d.energy_mpm_start_plastic[particle] = d.particle_plastic[particle];
        }
        const Vec3 velocity = ParticleVelocity(d, p, particle);
        if (p.stage == EnergyStage::Free) {
            d.energy_kinematic_contact_impulse[particle] = {};
            Vec3 impulse{};
            if (p.has_aero && d.particle_inv_mass[particle] > 0.0f)
                for (uint32_t k = 0u; k < m.aero_particle_count[particle]; ++k)
                    impulse += d.aero_tri_impulse[m.aero_incident_tri[m.aero_particle_offset[particle] + k]];
            d.energy_aero_impulse[particle] = impulse;
        }
        const float inverse_mass = d.particle_inv_mass[particle];
        if (!(inverse_mass > 0.0f)) {
            if (p.stage == EnergyStage::Solved) {
                const double elastic_work = KinematicElasticWork(m, d, p, particle);
                const double contact_work = -0.5 * Dot(d.energy_kinematic_contact_impulse[particle],
                    d.step_particle_velocity[particle] + velocity);
                add(EnergyColumn::KinematicElasticWork, elastic_work);
                add(EnergyColumn::KinematicContactWork, contact_work);
                add(EnergyColumn::Throughput, fabs(elastic_work + contact_work));
            }
            continue;
        }
        const double mass = 1.0 / inverse_mass;
        if (grid_particle) {
            if (p.stage == EnergyStage::Free) {
                add(EnergyColumn::MpmP2gLoss, MpmTransferLoss(d, p, particle,
                    d.particle_pos[particle], velocity, d.particle_C + size_t{particle} * 9u, true));
                continue;
            }
            if (p.stage == EnergyStage::Solved) continue;
            if (d.particle_material_id[particle] >= p.mpm_material_count) {
                atomicOr(coverage, nk::energy_status::kGridMaterial);
                continue;
            }
            const auto material = EnergyMpmMaterial(d, particle);
            double stored = 0.0;
            if (nk::material::EvaluateMpmStoredEnergy(material, d.particle_F + size_t{particle} * 9u,
                d.particle_plastic[particle], stored) != nk::material::ConstitutiveStatus::Ok)
                atomicOr(coverage, nk::energy_status::kGridMaterial);
            else elastic += d.particle_vol0[particle] * stored;
            nk::MpmCompactAxis axes[3];
            MpmEnergyAxes(d.particle_pos[particle], p, axes);
            const float* affine = d.particle_C + size_t{particle} * 9u;
            const double affine_kinetic = nk::material::MpmAffineKinetic(affine, mass, axes, p.grid_dx);
            kinetic += affine_kinetic;
            if (p.stage == EnergyStage::Begin) {
                add(EnergyColumn::MpmBeginAffineKinetic, affine_kinetic);
            } else if (p.stage == EnergyStage::End) add(EnergyColumn::MpmEndAffineKinetic, affine_kinetic);
            else if (p.stage == EnergyStage::Projected) {
                MpmEnergyAxes(d.energy_particle_start[particle], p, axes);
                const double gathered_affine = nk::material::MpmAffineKinetic(affine, mass, axes, p.grid_dx);
                add(EnergyColumn::MpmG2pLoss, MpmTransferLoss(d, p, particle,
                    d.energy_particle_start[particle], velocity, affine, false));
                add(EnergyColumn::MpmAffineTransport, affine_kinetic - gathered_affine);
                double plastic_loss = 0.0, averaging_work = 0.0;
                if (!MpmReturnEnergy(d, p, particle, material, &plastic_loss, &averaging_work))
                    atomicOr(coverage, nk::energy_status::kGridMaterial);
                else {
                    add(EnergyColumn::MpmPlasticLoss, plastic_loss);
                    add(EnergyColumn::MpmVolumeAverageWork, averaging_work);
                }
            }
        }
        if (p.stage == EnergyStage::Solved && IsVertex(p, particle)) {
            const uint32_t vertex = local - p.vbd_begin;
            const uint32_t slot = env * p.vbd_vertices + vertex;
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
            values[kForceWorkColumn] -= Dot(force, displacement);
        }
        kinetic += 0.5 * mass * Dot(velocity, velocity);
        gravity -= mass * Dot(g, d.particle_pos[particle]);
        if (p.stage == EnergyStage::Projected && p.pos_pass) {
            const Vec3 correction = grid_particle
                ? d.particle_pos[particle] - d.energy_particle_start[particle] - velocity * p.dt
                : d.particle_pseudo_vel[particle] * p.dt;
            position -= mass * Dot(g, correction);
        }
        if (p.stage == EnergyStage::End && p.has_aero)
            add(EnergyColumn::AeroWork, Dot(d.energy_aero_impulse[particle],
                d.particle_pos[particle] - d.energy_particle_start[particle]) / p.dt);
    }
    for (uint32_t local = threadIdx.x; local < p.grid_nodes_per_env; local += blockDim.x) {
        if (p.stage != EnergyStage::Free && p.stage != EnergyStage::Solved) break;
        const uint32_t node = env * p.grid_nodes_per_env + local;
        const double mass = d.grid_mass[node];
        if (!(mass > 0.0)) continue;
        if (!(d.grid_inv_mass[node] > 0.0f) && d.energy_grid_prescribed[node] == 0u) continue;
        const Vec3 velocity = d.grid_velocity[node];
        kinetic += 0.5 * mass * Dot(velocity, velocity);
        const double* initial = d.energy_grid_entry_momentum + size_t{node} * 3u;
        const double before[3] = {initial[0] / mass, initial[1] / mass, initial[2] / mass};
        if (p.stage == EnergyStage::Free) {
            const double entry_kinetic = 0.5 * mass *
                (before[0] * before[0] + before[1] * before[1] + before[2] * before[2]);
            add(EnergyColumn::MpmGridBeginKinetic, entry_kinetic);
            continue;
        }
        const double solved_kinetic = 0.5 * mass * Dot(velocity, velocity);
        add(EnergyColumn::MpmGridSolvedKinetic, solved_kinetic);
        const Vec3 free = d.energy_grid_free_velocity[node];
        const float solved[3] = {velocity.x, velocity.y, velocity.z};
        const float predicted[3] = {free.x, free.y, free.z};
        double stress_work = 0.0, viscous_work = 0.0, boundary_work = 0.0;
        for (uint32_t a = 0u; a < 3u; ++a) {
            const size_t at = size_t{node} * 3u + a;
            const double mean = 0.5 * (before[a] + solved[a]);
            stress_work += d.energy_grid_stress_impulse[at] * mean;
            viscous_work += d.energy_grid_viscous_impulse[at] * mean;
            const double boundary = mass * (predicted[a] - before[a] - double(g_comp[a]) * p.dt) -
                d.energy_grid_stress_impulse[at];
            if (d.energy_grid_prescribed[node] != 0u) boundary_work += boundary * mean;
        }
        add(EnergyColumn::MpmStressWork, stress_work - viscous_work);
        add(EnergyColumn::MpmViscousLoss, -viscous_work);
        add(EnergyColumn::MpmBoundaryWork, boundary_work);
    }
    for (uint32_t local = threadIdx.x; local < p.bodies_per_env; local += blockDim.x) {
        const uint32_t body = env * p.bodies_per_env + local;
        if (m.body_to_link && m.body_to_link[body] != ~0u) continue;
        const float inverse_mass = d.body_inv_mass[body];
        if (!(inverse_mass > 0.0f)) continue;
        const auto twist = ComTwist(d.body_angular_velocity[body], d.body_linear_velocity[body]);
        if (p.stage == EnergyStage::Begin) {
            const Vec3 force = d.body_force[body] - g * (d.body_gravity_compensation[body] / inverse_mass);
            const Vec3 torque = d.body_torque[body];
            d.energy_body_wrench[body] = {{force.x, force.y, force.z, torque.x, torque.y, torque.z}};
            d.energy_body_start_velocity[body] = twist;
        } else if (p.stage == EnergyStage::Solved) {
            add(EnergyColumn::ExternalWork, LoadWork(d.energy_body_wrench[body],
                d.energy_body_start_velocity[body], twist, p.dt));
        }
        const auto principal = ComposeFrame(d.body_pose[body], d.body_inertial_frame[body]);
        const Vec3 angular = InverseRotate(principal.rotation, d.body_angular_velocity[body]);
        const Vec3 inverse_inertia = d.body_inv_inertia[body];
        const double mass = 1.0 / inverse_mass;
        kinetic += 0.5 * mass * Dot(d.body_linear_velocity[body], d.body_linear_velocity[body]);
        if (inverse_inertia.x > 0.0f) kinetic += 0.5 * double(angular.x) * angular.x / inverse_inertia.x;
        if (inverse_inertia.y > 0.0f) kinetic += 0.5 * double(angular.y) * angular.y / inverse_inertia.y;
        if (inverse_inertia.z > 0.0f) kinetic += 0.5 * double(angular.z) * angular.z / inverse_inertia.z;
        gravity -= mass * Dot(g, principal.position);
        if (p.stage == EnergyStage::Projected && p.pos_pass) {
            position -= mass * Dot(g, d.body_pseudo_linear_velocity[body]) * p.dt;
            const Vec3 pseudo = d.body_pseudo_angular_velocity[body];
            if (pseudo.LengthSq() != 0.0f) {
                const float h = -0.5f * p.dt;
                const auto no_rotation = mg::QuatNormalizeRsqrt(mg::QuatMul(
                    mg::MakeQuat(1.0f, h * pseudo.x, h * pseudo.y, h * pseudo.z),
                    d.body_pose[body].rotation), 1.0e-12f);
                const auto no_principal = mg::QuatNormalizeRsqrt(mg::QuatMul(no_rotation,
                    d.body_inertial_frame[body].rotation), 1.0e-12f);
                const Vec3 momentum = mg::RotateByQuatNormalized(principal.rotation,
                    {inverse_inertia.x > 0.0f ? angular.x / inverse_inertia.x : 0.0f,
                     inverse_inertia.y > 0.0f ? angular.y / inverse_inertia.y : 0.0f,
                     inverse_inertia.z > 0.0f ? angular.z / inverse_inertia.z : 0.0f});
                const Vec3 local = InverseRotate(no_principal, momentum);
                const double before = 0.5 * (double(local.x) * local.x * inverse_inertia.x +
                    double(local.y) * local.y * inverse_inertia.y + double(local.z) * local.z * inverse_inertia.z);
                double after = 0.0;
                if (inverse_inertia.x > 0.0f) after += 0.5 * double(angular.x) * angular.x / inverse_inertia.x;
                if (inverse_inertia.y > 0.0f) after += 0.5 * double(angular.y) * angular.y / inverse_inertia.y;
                if (inverse_inertia.z > 0.0f) after += 0.5 * double(angular.z) * angular.z / inverse_inertia.z;
                position_kinetic += after - before;
            }
        }
    }
    for (uint32_t local = threadIdx.x; local < p.links_per_env; local += blockDim.x) {
        const uint32_t link = env * p.links_per_env + local;
        if (p.stage == EnergyStage::Begin) {
            d.energy_link_start_q[link] = d.q[link];
            d.energy_link_start_qdot[link] = d.qdot[link];
            d.energy_joint_start_angular_velocity[link] = d.joint_angular_velocity[link];
            d.energy_link_wrench[link] = d.link_wrench[link];
            if (m.link_body[link] < p.bodies_per_env) {
                const uint32_t body = env * p.bodies_per_env + m.link_body[link];
                const float scale = d.body_gravity_compensation[body] * m.link_inertia[link].m[21];
                d.energy_link_wrench[link].v[0] -= scale * g.x;
                d.energy_link_wrench[link].v[1] -= scale * g.y;
                d.energy_link_wrench[link].v[2] -= scale * g.z;
            }
        }
        const auto pose = d.energy_link_pose[link];
        const auto world = d.energy_link_velocity[link];
        const Vec3 world_angular{world.v[0], world.v[1], world.v[2]};
        const Vec3 offset = mg::RotateByQuatNormalized(pose.rotation, m.link_inertial_frame[link].position);
        const auto twist = ComTwist(world_angular,
            Vec3{world.v[3], world.v[4], world.v[5]} + world_angular.Cross(offset));
        if (p.stage == EnergyStage::Begin) d.energy_link_start_velocity[link] = twist;
        else if (p.stage == EnergyStage::Solved)
            add(EnergyColumn::ExternalWork, LoadWork(d.energy_link_wrench[link],
                d.energy_link_start_velocity[link], twist, p.dt));
        const Vec3 angular = InverseRotate(pose.rotation, {world.v[0], world.v[1], world.v[2]});
        const Vec3 linear = InverseRotate(pose.rotation, {world.v[3], world.v[4], world.v[5]});
        const float velocity[6] = {angular.x, angular.y, angular.z, linear.x, linear.y, linear.z};
        const auto inertia = m.link_inertia[link];
        for (uint32_t r = 0u; r < 6u; ++r)
            for (uint32_t c = 0u; c < 6u; ++c)
                kinetic += 0.5 * double(velocity[r]) * inertia.m[r * 6u + c] * velocity[c];
        const double mass = inertia.m[21];
        const auto com = ComposeFrame(pose, m.link_inertial_frame[link]);
        gravity -= mass * Dot(g, com.position);
        const auto joint_type = static_cast<ArticulationJointType>(m.joint_type[link]);
        if (JointDofCountDevice(joint_type) == 1u) {
            if (p.stage == EnergyStage::Solved)
                add(EnergyColumn::ExternalWork, -0.5 * double(p.dt) * d.joint_gravity_force[link] *
                    (double(d.energy_link_start_qdot[link]) + d.qdot[link]));
            kinetic += 0.5 * double(m.joint_armature[link]) * d.qdot[link] * d.qdot[link];
            const double stretch = double(d.q[link]) - m.joint_spring_reference[link];
            const double stiffness = m.joint_stiffness[link];
            elastic += 0.5 * stiffness * stretch * stretch;
            if (p.stage == EnergyStage::Projected && p.pos_pass) {
                const float coordinate = d.energy_link_start_q[link] + p.dt * d.qdot[link];
                const double unprojected = double(coordinate) - m.joint_spring_reference[link];
                position += 0.5 * stiffness * (stretch * stretch - unprojected * unprojected);
            }
        }
        if (joint_type == ArticulationJointType::Spherical)
            kinetic += 0.5 * double(m.joint_armature[link]) *
                Dot(d.joint_angular_velocity[link], d.joint_angular_velocity[link]);
        if (joint_type == ArticulationJointType::FloatingBase && m.joint_armature[link] != 0.0f)
            atomicOr(coverage, nk::energy_status::kArmatureEnergy);
        if (p.stage == EnergyStage::Projected && p.pos_pass) {
            const auto no_pose = d.energy_link_unprojected_pose[link];
            const auto no_position = ComposeFrame(no_pose, m.link_inertial_frame[link]);
            position -= mass * Dot(g, com.position - no_position.position);
            const auto no_world = d.energy_link_unprojected_velocity[link];
            const Vec3 no_angular = InverseRotate(no_pose.rotation, {no_world.v[0], no_world.v[1], no_world.v[2]});
            const Vec3 no_linear = InverseRotate(no_pose.rotation, {no_world.v[3], no_world.v[4], no_world.v[5]});
            const float no_velocity[6] = {no_angular.x, no_angular.y, no_angular.z,
                no_linear.x, no_linear.y, no_linear.z};
            for (uint32_t r = 0u; r < 6u; ++r)
                for (uint32_t c = 0u; c < 6u; ++c)
                    position_kinetic += 0.5 * (double(velocity[r]) * inertia.m[r * 6u + c] * velocity[c] -
                        double(no_velocity[r]) * inertia.m[r * 6u + c] * no_velocity[c]);
        }
        if (p.stage == EnergyStage::End && joint_type == ArticulationJointType::Spherical) {
            const Vec3 velocity = d.joint_angular_velocity[link];
            const Vec3 damping_velocity = p.implicit_passive_damping
                ? velocity : d.energy_joint_start_angular_velocity[link];
            add(EnergyColumn::PassiveLoss, double(m.joint_damping[link]) * p.dt * Dot(damping_velocity, velocity));
        }
        if (p.stage == EnergyStage::End && JointDofCountDevice(joint_type) == 1u) {
            const double displacement = double(d.q[link]) - d.energy_link_start_q[link] -
                (p.pos_pass ? double(p.dt) * d.qdot_pseudo[link] : 0.0);
            const double effort = p.drive_rows ? d.actuator_effort[link] : 0.0;
            add(EnergyColumn::DriveWork, effort * displacement);
            add(EnergyColumn::ExternalWork, (double(d.tau[link]) - effort) * displacement);
            add(EnergyColumn::PassiveLoss, double(m.joint_damping[link]) *
                (p.implicit_passive_damping ? d.qdot[link] : d.energy_link_start_qdot[link]) * displacement);
        }
    }
    for (uint32_t i = threadIdx.x; i < p.vbd_elements; i += blockDim.x) {
        const auto element = m.vbd_elements[i];
        const uint32_t count = nk::VbdElementVertexCount(element.kind);
        nk::vbd::ElementGeometry x, unprojected, frozen;
        Vec3 rates[4];
        const uint32_t anchor = env * p.particles_per_env + p.vbd_begin + element.vertex[0];
        for (uint32_t j = 0u; j < count; ++j) {
            const uint32_t particle = env * p.particles_per_env + p.vbd_begin + element.vertex[j];
            if (p.stage == EnergyStage::Solved) {
                x.start[j] = d.particle_prev_pos[particle];
                x.delta[j] = (d.particle_vel[particle] - d.particle_vel[anchor]) * p.dt;
                frozen.start[j] = d.particle_prev_pos[particle];
                rates[j] = ParticleVelocity(d, p, particle);
            } else {
                x.start[j] = d.particle_pos[particle];
            }
            if (p.stage == EnergyStage::Projected)
                unprojected.start[j] = ElementPosition(d, p, particle, true);
        }
        elastic += nk::vbd::ElementEnergy(element, x);
        if (p.stage == EnergyStage::Projected)
            position += double(nk::vbd::ElementEnergy(element, x)) - nk::vbd::ElementEnergy(element, unprojected);
        if (p.stage != EnergyStage::Solved) continue;
        for (uint32_t j = 0u; j < count; ++j) {
            const uint32_t particle = env * p.particles_per_env + p.vbd_begin + element.vertex[j];
            if (!(element.damping > 0.0f)) continue;
            Vec3 applied;
            math::SymmetricMat3 hessian;
            nk::vbd::ElementRayleighBlock(element, j, frozen, rates, &applied, &hessian);
            const Vec3 average = (d.step_particle_velocity[particle] + ParticleVelocity(d, p, particle)) * 0.5f;
            add(EnergyColumn::RayleighLoss, double(element.damping) * ParticleStep(d, p, particle) *
                Dot(applied, average));
        }
    }
    if (p.stage == EnergyStage::Solved) {
        const uint32_t first_friction = p.contact_rows + p.limit_rows;
        const uint32_t first_drive = first_friction + p.friction_rows;
        const auto* rows = reinterpret_cast<const NkRow*>(d.urows);
        const uint32_t bound = ContactRowBound(d.contact_row_extent, env, p.contact_rows);
        for (uint32_t local = LedgerRow(threadIdx.x, bound, p.contact_rows); local < p.rows_per_env;
             local = LedgerRow(local + blockDim.x, bound, p.contact_rows)) {
            const uint32_t row = env * p.rows_per_env + local;
            const auto r = rows[row];
            if (!(r.flags & nk::nk_row_flags::kActive)) continue;
            if (r.flags & nk::nk_row_flags::kMaterialBlock) {
                for (uint32_t axis = 0u; axis < nk::kMpmStressRowsPerCell; ++axis) {
                    const double impulse = d.lambda[row + axis];
                    if (impulse == 0.0) continue;
                    const auto power = SidePower(r.a, false, row, m, d, p, axis);
                    add(EnergyColumn::MpmStressWork, impulse * power.physical);
                    add(EnergyColumn::RowRateWork, impulse * power.rate);
                    add(EnergyColumn::RowPhysicalImpulseWork, impulse * power.applied);
                    add(EnergyColumn::MpmBoundaryWork, -impulse * power.grid_boundary);
                }
                RecordRowTerms(d, row, nk::EnergyRowKind::Material, d.lambda[row], 0.0, 0.0, 0.0, {}, 0.0f);
                continue;
            }
            const double impulse = d.lambda[row];
            if (impulse == 0.0) continue;
            const auto a = SidePower(r.a, false, row, m, d, p);
            const auto b = SidePower(r.b, true, row, m, d, p);
            const double work = impulse * (a.physical + b.physical);
            add(EnergyColumn::RowRateWork, impulse * (a.rate + b.rate));
            add(EnergyColumn::RowPhysicalImpulseWork, impulse * (a.applied + b.applied));
            add(EnergyColumn::MpmBoundaryWork, -impulse * (a.grid_boundary + b.grid_boundary));
            const auto record = [&](nk::EnergyRowKind kind, double storage, const CompliantShare& share) {
                RecordRowTerms(d, row, kind, impulse, work, storage, a.rate + b.rate, share, r.compliance_alpha);
            };
            if (local >= first_drive && local < first_drive + p.drive_rows) {
                record(nk::EnergyRowKind::Drive, 0.0, {});
                continue;
            }
            // Storage follows the row's own displacement; a pyramid edge splits it into normal and friction parts.
            const auto store = [&](nk::EnergyRowKind kind, double normal_rate, EnergyColumn loss,
                                   EnergyColumn tangent_loss) {
                const double displacement = double(p.dt) * (SideDisplacementRate(r.a, false, row, d, p) +
                    SideDisplacementRate(r.b, true, row, d, p));
                const auto share = CompliantStorageForce(r, row, impulse, d, p);
                const double normal = share.conservative * normal_rate;
                values[Column(loss)] += normal;
                values[Column(tangent_loss)] += share.conservative * (a.physical + b.physical) - normal;
                values[Column(EnergyColumn::ConstraintStorage)] += share.force * displacement;
                record(kind, share.force * displacement, share);
            };
            if (r.flags & nk::nk_row_flags::kPyramidal) {
                const uint32_t contact = nkops::ContactSlotForRow(d.ucontact_row_range,
                    env * p.contact_slots_per_env, p.contact_slots_per_env, row);
                const auto range = nkops::ContactRowRangeFor(d.ucontact_row_range, contact);
                const uint32_t first = range.first + (row - range.first) % range.points;
                const uint32_t second = first + range.points;
                const auto n0a = SidePower(rows[first].a, false, first, m, d, p);
                const auto n0b = SidePower(rows[first].b, true, first, m, d, p);
                const auto n1a = SidePower(rows[second].a, false, second, m, d, p);
                const auto n1b = SidePower(rows[second].b, true, second, m, d, p);
                const double normal_work = impulse * 0.5 * (n0a.physical + n0b.physical + n1a.physical + n1b.physical);
                add(EnergyColumn::NormalLoss, -normal_work);
                add(EnergyColumn::FrictionLoss, normal_work - work);
                store(nk::EnergyRowKind::PyramidEdge, 0.5 * (n0a.physical + n0b.physical + n1a.physical + n1b.physical),
                      EnergyColumn::NormalLoss, EnergyColumn::FrictionLoss);
            } else if ((r.flags & nk::nk_row_flags::kBlockTangent) ||
                (local >= first_friction && local < first_drive)) {
                add(EnergyColumn::FrictionLoss, -work);
                record(nk::EnergyRowKind::Friction, 0.0, {});
            } else if (r.flags & (nk::nk_row_flags::kContactNormal | nk::nk_row_flags::kBlockNormal)) {
                add(EnergyColumn::NormalLoss, -work);
                store(nk::EnergyRowKind::Normal, a.physical + b.physical, EnergyColumn::NormalLoss,
                      EnergyColumn::NormalLoss);
            } else if (r.flags & nk::nk_row_flags::kJointLimit) {
                add(EnergyColumn::LimitLoss, -work);
                store(nk::EnergyRowKind::Limit, a.physical + b.physical, EnergyColumn::LimitLoss,
                      EnergyColumn::LimitLoss);
            } else if (r.flags & nk::nk_row_flags::kBilateralLoop) {
                add(EnergyColumn::LimitLoss, -work);
                if (r.flags & nk::nk_row_flags::kMuJoCo) {
                    store(nk::EnergyRowKind::Bilateral, a.physical + b.physical, EnergyColumn::LimitLoss,
                          EnergyColumn::LimitLoss);
                } else {
                    record(nk::EnergyRowKind::Bilateral, 0.0, {});
                }
            } else if (r.flags & nk::nk_row_flags::kTendonDrive) {
                add(EnergyColumn::DriveWork, work);
                record(nk::EnergyRowKind::TendonDrive, 0.0, {});
            } else if (r.flags & nk::nk_row_flags::kTendonElastic) {
                add(EnergyColumn::PassiveLoss, -work);
                record(nk::EnergyRowKind::TendonElastic, 0.0, {});
            } else if (r.flags & nk::nk_row_flags::kTendonFriction) {
                add(EnergyColumn::FrictionLoss, -work);
                record(nk::EnergyRowKind::TendonFriction, 0.0, {});
            } else if (r.flags & nk::nk_row_flags::kTendonLimit) {
                add(EnergyColumn::LimitLoss, -work);
                store(nk::EnergyRowKind::TendonLimit, a.physical + b.physical, EnergyColumn::LimitLoss,
                      EnergyColumn::LimitLoss);
            } else {
                add(EnergyColumn::UnclassifiedRowWork, work);
                atomicOr(coverage, nk::energy_status::kUnclassifiedRows);
                record(nk::EnergyRowKind::Other, 0.0, {});
            }
        }
        add(EnergyColumn::SolvedKinetic, kinetic);
    } else if (p.stage == EnergyStage::Begin) {
        if (d.energy_row_terms != nullptr)
            for (uint32_t local = threadIdx.x; local < p.rows_per_env * nk::kEnergyRowTermCount; local += blockDim.x)
                d.energy_row_terms[size_t{env} * p.rows_per_env * nk::kEnergyRowTermCount + local] = 0.0f;
        add(EnergyColumn::BeginKinetic, kinetic);
        add(EnergyColumn::BeginGravity, gravity);
        add(EnergyColumn::BeginElastic, elastic);
    } else if (p.stage == EnergyStage::Free) add(EnergyColumn::FreeKinetic, kinetic);
    else if (p.stage == EnergyStage::Projected) {
        add(EnergyColumn::BeforeDatKinetic, kinetic);
        add(EnergyColumn::BeforeDatGravity, gravity);
        add(EnergyColumn::BeforeDatElastic, elastic);
        add(EnergyColumn::PositionPotential, position);
        add(EnergyColumn::PositionKineticWork, position_kinetic);
    } else {
        add(EnergyColumn::EndKinetic, kinetic);
        add(EnergyColumn::EndGravity, gravity);
        add(EnergyColumn::EndElastic, elastic);
    }
    __shared__ double reduction[kThreads];
    for (uint32_t c = 0u; c < kReductionColumns; ++c) {
        reduction[threadIdx.x] = values[c];
        __syncthreads();
        for (uint32_t stride = blockDim.x / 2u; stride > 0u; stride /= 2u) {
            if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0u) {
            if (!isfinite(reduction[0])) atomicOr(coverage, nk::energy_status::kNonfinite);
            if (c == kForceWorkColumn) d.vbd_force_residual_work[record] += float(reduction[0]);
            else output[c] = float(sum[c] += reduction[0]);
        }
        __syncthreads();
    }
    if (p.stage != EnergyStage::End || threadIdx.x != 0u) return;
    const auto get = [&](EnergyColumn column) { return sum[Column(column)]; };
    const auto set = [&](EnergyColumn column, double value) {
        output[Column(column)] = float(sum[Column(column)] = value);
    };
    // Reserved DAT columns stay zero in the discrete contact pipeline.
    set(EnergyColumn::DatKineticLoss, 0.0);
    set(EnergyColumn::DatPotential, 0.0);
    const double change = get(EnergyColumn::EndKinetic) + get(EnergyColumn::EndGravity) + get(EnergyColumn::EndElastic) -
        get(EnergyColumn::BeginKinetic) - get(EnergyColumn::BeginGravity) - get(EnergyColumn::BeginElastic);
    double work = 0.0, losses = 0.0;
    for (uint32_t c = Column(EnergyColumn::DriveWork); c <= Column(EnergyColumn::KinematicContactWork); ++c) {
        work += sum[c];
    }
    for (uint32_t c = Column(EnergyColumn::FrictionLoss); c <= Column(EnergyColumn::RayleighLoss); ++c) {
        losses += sum[c];
    }
    for (EnergyColumn column : {EnergyColumn::MpmP2gLoss, EnergyColumn::MpmG2pLoss,
                              EnergyColumn::MpmPlasticLoss, EnergyColumn::MpmViscousLoss})
        losses += get(column);
    work += get(EnergyColumn::MpmBoundaryWork);
    set(EnergyColumn::Throughput, get(EnergyColumn::Throughput) + fabs(get(EnergyColumn::MpmBoundaryWork)) +
        fabs(get(EnergyColumn::MpmP2gLoss)) + fabs(get(EnergyColumn::MpmG2pLoss)) +
        fabs(get(EnergyColumn::MpmPlasticLoss)) + fabs(get(EnergyColumn::MpmViscousLoss)));
    const double residual = change + get(EnergyColumn::ConstraintStorage) - work + losses +
        get(EnergyColumn::DatKineticLoss) -
        get(EnergyColumn::PositionPotential) - get(EnergyColumn::MpmAffineTransport) -
        get(EnergyColumn::MpmVolumeAverageWork) - get(EnergyColumn::PositionKineticWork);
    output[Column(EnergyColumn::Dt)] = p.dt;
    output[Column(EnergyColumn::Valid)] = 1.0f;
    if (d.env_status[env] != 0u) atomicOr(coverage, nk::energy_status::kPhysicsFailure);
    if (!isfinite(residual)) atomicOr(coverage, nk::energy_status::kNonfinite);
    output[Column(EnergyColumn::Residual)] = *coverage == 0u ? float(residual) : nanf("");
    if (*coverage != 0u) output[Column(EnergyColumn::Throughput)] = nanf("");
}

__global__ void IntervalStateKernel(DataView d, ReadoutEnergyLedgerParams p) {
    const uint32_t env = blockIdx.x;
    const size_t record = size_t{env} * p.substeps + p.slot;
    for (uint32_t local = threadIdx.x; local < p.particles_per_env; local += blockDim.x) {
        const size_t source = size_t{env} * p.particles_per_env + local;
        const size_t target = record * p.particles_per_env + local;
        const bool mpm = local < p.mpm_particles_per_env;
        d.interval_particle_pos[target] = d.particle_pos[source];
        d.interval_particle_vel[target] = d.particle_vel[source];
        d.interval_particle_plastic[target] = mpm && d.particle_plastic ? d.particle_plastic[source] : 0.0f;
        for (uint32_t k = 0u; k < 9u; ++k) {
            const float identity = k % 4u == 0u ? 1.0f : 0.0f;
            d.interval_particle_F[target * 9u + k] = mpm && d.particle_F
                ? d.particle_F[source * 9u + k] : identity;
            d.interval_particle_C[target * 9u + k] = mpm && d.particle_C
                ? d.particle_C[source * 9u + k] : 0.0f;
            d.interval_particle_plastic_F[target * 9u + k] = mpm && d.particle_plastic_F
                ? d.particle_plastic_F[source * 9u + k] : identity;
        }
    }
    for (uint32_t local = threadIdx.x; local < p.bodies_per_env; local += blockDim.x) {
        const size_t source = size_t{env} * p.bodies_per_env + local;
        const size_t target = record * p.bodies_per_env + local;
        d.interval_body_pose[target] = d.body_pose[source];
        d.interval_body_linear_velocity[target] = d.body_linear_velocity[source];
        d.interval_body_angular_velocity[target] = d.body_angular_velocity[source];
    }
    for (uint32_t local = threadIdx.x; local < p.links_per_env; local += blockDim.x) {
        const size_t source = size_t{env} * p.links_per_env + local;
        const size_t target = record * p.links_per_env + local;
        d.interval_q[target] = d.q[source];
        d.interval_qdot[target] = d.qdot[source];
        d.interval_joint_rotation[target] = d.joint_rotation[source];
        d.interval_joint_angular_velocity[target] = d.joint_angular_velocity[source];
        d.interval_link_velocity[target] = d.link_velocity[source];
    }
    for (uint32_t local = threadIdx.x; local < p.artics_per_env; local += blockDim.x)
        d.interval_base_pose[record * p.artics_per_env + local] =
            d.base_pose[size_t{env} * p.artics_per_env + local];
    __syncthreads();
    if (threadIdx.x == 0u) d.interval_state_dt[record] = p.dt;
}

Status OpReadoutIntervalState(const ModelView&, const DataView& d, const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const ReadoutEnergyLedgerParams*>(params);
    if (!p || !(p->dt > 0.0f) || !std::isfinite(p->dt) || p->slot >= p->substeps ||
        p->stage != EnergyStage::End || !d.interval_state_dt) return Status::InvalidArgument;
    if (p->particles_per_env > 0u && (!d.interval_particle_pos || !d.interval_particle_vel ||
        !d.interval_particle_F || !d.interval_particle_C || !d.interval_particle_plastic_F ||
        !d.interval_particle_plastic)) return Status::InvalidArgument;
    if (p->bodies_per_env > 0u && (!d.interval_body_pose || !d.interval_body_linear_velocity ||
        !d.interval_body_angular_velocity)) return Status::InvalidArgument;
    if (p->links_per_env > 0u && (!d.interval_q || !d.interval_qdot || !d.interval_joint_rotation ||
        !d.interval_joint_angular_velocity || !d.interval_link_velocity)) return Status::InvalidArgument;
    if (p->artics_per_env > 0u && !d.interval_base_pose) return Status::InvalidArgument;
    if (p->env_count > 0u)
        LaunchCuda(IntervalStateKernel, dim3(p->env_count), dim3(kThreads), 0u, stream, d, *p);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

Status OpReadoutEnergyLedger(const ModelView& m, const DataView& d, const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const ReadoutEnergyLedgerParams*>(params);
    if (!p || !(p->dt > 0.0f) || !std::isfinite(p->dt) || p->slot >= p->substeps ||
        static_cast<uint32_t>(p->stage) >= nk::kEnergyStageCount || !d.energy_ledger || !d.energy_ledger_status ||
        (p->physics_diagnostics && !d.physics_stage_metrics) ||
        (p->bodies_per_env > 0u && (!d.energy_body_wrench || !d.energy_body_start_velocity)) ||
        (p->links_per_env > 0u && (!d.energy_link_wrench || !d.energy_link_start_velocity)))
        return Status::InvalidArgument;
    if (p->env_count == 0u) return Status::Ok;
    if (p->mpm_particles_per_env > 0u) {
        if (!(p->grid_dx > 0.0f) || !d.energy_mpm_start_F || !d.energy_mpm_start_plastic ||
            !d.energy_grid_entry_momentum || !d.energy_grid_entry_mass || !d.energy_grid_stress_impulse ||
            !d.energy_grid_viscous_impulse || !d.energy_grid_free_velocity || !d.energy_grid_prescribed)
            return Status::InvalidArgument;
        if (p->stage == EnergyStage::Free) {
            const uint64_t nodes = uint64_t{p->env_count} * p->grid_nodes_per_env;
            const uint64_t particles = uint64_t{p->env_count} * p->mpm_particles_per_env;
            LaunchCuda(EnergyGridClearKernel, dim3((nodes + kThreads - 1u) / kThreads), dim3(kThreads),
                0u, stream, d, *p);
            LaunchCuda(EnergyMpmTransferKernel, dim3((particles + kThreads - 1u) / kThreads), dim3(kThreads),
                0u, stream, d, *p);
        }
    }
    if (p->artics_per_env > 0u)
        LaunchCuda(EnergyLinkFramesKernel, dim3(p->env_count * p->artics_per_env), dim3(32u), 0u, stream, m, d, *p);
    if (p->stage == EnergyStage::Solved && p->rows_per_env > 0u) {
        const uint64_t rows = uint64_t{p->env_count} * p->rows_per_env;
        const uint64_t blocks = (rows + kThreads - 1u) / kThreads;
        if (blocks > std::numeric_limits<uint32_t>::max()) return Status::InvalidArgument;
        LaunchCuda(EnergyKinematicImpulseKernel, dim3(static_cast<uint32_t>(blocks)), dim3(kThreads), 0u, stream, d, *p);
    }
    if (p->stage == EnergyStage::Solved && p->rows_per_env > 0u && d.row_compliant_storage &&
        d.energy_split_matrix && (p->dofs_per_artic == 0u || d.energy_split_forward))
        LaunchCuda(EnergyDampingSplitKernel, dim3(p->env_count), dim3(kThreads), 0u, stream, d, *p);
    if (p->physics_diagnostics && LaunchPhysicsStageMetrics(m, d, *p, stream) != Status::Ok)
        return Status::Failed;
    LaunchCuda(EnergyLedgerKernel, dim3(p->env_count), dim3(kThreads), 0u, stream, m, d, *p);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace

void RegisterNkEnergyLedgerOps() {
    SetCudaOp(NkOp::ReadoutIntervalState, &OpReadoutIntervalState);
    SetCudaOp(NkOp::ReadoutEnergyLedger, &OpReadoutEnergyLedger);
}

}  // namespace nuka::phi
