#pragma once
// Backend-independent solver contract types and canonical row-band layout.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "core/checked_size.hpp"
#include "math/symmetric_mat3.hpp"
#include "math/vec3.hpp"
#include "nk/material/mpm_material.hpp"
#include "nk/solve/nk_row.hpp"
#include "phi/op_schema.hpp"

namespace nuka::nk {

enum class RowFamily : uint8_t {
    ContactRigid = 0,
    ContactParticle = 1,
    JointLimit = 2,
    JointFriction = 3,
    JointDrive = 4,
    BilateralLoop = 5,
    SpatialTendon = 6,
    MaterialStress = 7,
    Count
};

struct RowBand {
    uint32_t offset = 0u;
    uint32_t count = 0u;
};

struct RowBandCounts {
    uint32_t contact_rigid = 0u;
    uint32_t contact_particle = 0u;
    uint32_t joint_limit = 0u;
    uint32_t joint_friction = 0u;
    uint32_t joint_drive = 0u;
    uint32_t bilateral_loop = 0u;
    uint32_t spatial_tendon = 0u;
    uint32_t material_stress = 0u;
};

struct RowBandLayout {
    RowBand bands[static_cast<size_t>(RowFamily::Count)]{};
    uint32_t total_rows_per_env = 0u;

    constexpr uint32_t Offset(RowFamily family) const {
        return bands[static_cast<size_t>(family)].offset;
    }

    constexpr uint32_t Count(RowFamily family) const {
        return bands[static_cast<size_t>(family)].count;
    }

    constexpr uint32_t ContactRowsPerEnv() const {
        return Count(RowFamily::ContactRigid) + Count(RowFamily::ContactParticle);
    }
};

// Assigns contiguous row-band offsets in canonical per-environment order.
constexpr bool ComputeRowBandLayout(const RowBandCounts& counts, RowBandLayout* out) {
    if (out == nullptr) return false;
    const uint32_t ordered[static_cast<size_t>(RowFamily::Count)] = {
        counts.contact_rigid,
        counts.contact_particle,
        counts.joint_limit,
        counts.joint_friction,
        counts.joint_drive,
        counts.bilateral_loop,
        counts.spatial_tendon,
        counts.material_stress,
    };
    RowBandLayout layout{};
    uint64_t cursor = 0u;
    for (size_t i = 0u; i < static_cast<size_t>(RowFamily::Count); ++i) {
        if (ordered[i] > std::numeric_limits<uint32_t>::max() - cursor) return false;
        layout.bands[i] = RowBand{static_cast<uint32_t>(cursor), ordered[i]};
        cursor += ordered[i];
    }
    layout.total_rows_per_env = static_cast<uint32_t>(cursor);
    *out = layout;
    return true;
}

inline RowBandLayout ComputeRowBandLayout(const RowBandCounts& counts) {
    RowBandLayout layout{};
    if (!ComputeRowBandLayout(counts, &layout)) {
        throw std::overflow_error("ComputeRowBandLayout: per-environment row capacity overflows u32");
    }
    return layout;
}

template <class Capacities>
inline bool ComputeRowBandLayout(const Capacities& cap, uint64_t contact_particle_rows,
                                 RowBandLayout* out, uint32_t bilateral_loop_rows = 0u,
                                 uint32_t spatial_tendon_rows = 0u) {
    const uint64_t material_rows =
        uint64_t{cap.mpm_stress_cells_per_env} * uint64_t{kMpmStressRowsPerCell};
    if (contact_particle_rows > std::numeric_limits<uint32_t>::max() ||
        material_rows > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    RowBandCounts counts{};
    counts.contact_rigid = cap.rigid_contact_rows_per_env;
    counts.contact_particle = static_cast<uint32_t>(contact_particle_rows);
    counts.joint_limit = cap.joint_limit_rows_per_env;
    counts.joint_friction = cap.joint_friction_rows_per_env;
    counts.joint_drive = cap.joint_drive_rows_per_env;
    counts.bilateral_loop = bilateral_loop_rows;
    counts.spatial_tendon = spatial_tendon_rows;
    counts.material_stress = static_cast<uint32_t>(material_rows);
    return ComputeRowBandLayout(counts, out);
}

template <class Capacities>
inline RowBandLayout ComputeRowBandLayout(const Capacities& cap,
                                          uint64_t contact_particle_rows = 0u,
                                          uint32_t bilateral_loop_rows = 0u,
                                          uint32_t spatial_tendon_rows = 0u) {
    RowBandLayout layout{};
    if (!ComputeRowBandLayout(cap, contact_particle_rows, &layout, bilateral_loop_rows,
                              spatial_tendon_rows)) {
        throw std::overflow_error("ComputeRowBandLayout: per-environment row capacity overflows u32");
    }
    return layout;
}

enum class NkSolverId : uint16_t {
    PalSsnPcg = 0,
    Padmm = 1,
    Custom0 = 100,
};

enum class SolverScheduleHint : uint8_t {
    Auto = 0,
    ResidentWarp = 1,
    ResidentBlock = 2,
    CooperativeGrid = 3,
};

// Per-environment solver summary stored in the solver-agnostic scratch prefix.
struct alignas(32) SolverEnvSummary {
    uint32_t active_heads = 0u;
    uint32_t pushes = 0u;
    uint32_t position_steps = 0u;
    uint32_t reserved0 = 0u;
    float position_error = 0.0f;
    float stress_error = 0.0f;
    uint32_t reserved1[2] = {};
};

static_assert(sizeof(SolverEnvSummary) == 32u, "SolverEnvSummary must be 32 bytes");
static_assert(std::is_trivially_copyable_v<SolverEnvSummary>,
              "SolverEnvSummary must be trivially copyable");

struct SolverProblemDimensions {
    float dt = 0.0f;
    uint32_t env_count = 0u;
    uint32_t total_body_count = 0u;
    uint32_t articulation_count = 0u;
    uint32_t base_link_count = 0u;
    uint32_t max_dof = 0u;
    uint32_t max_independent_dof = 0u;
    uint32_t mimic_couplings = 0u;
    uint32_t total_particle_count = 0u;
    uint32_t total_grid_count = 0u;
    uint32_t grid_particles_per_env = 0u;
    uint32_t grid_dims[3]{};
    uint32_t contact_slots_per_env = 0u;
    uint32_t distinct_owner_rows_per_env = 0u;
    uint64_t incidence_per_env = 0u;
    RowBandLayout row_bands{};
    phi::VertexBlockLayout vertex_blocks{};
};

// Non-owning view of the unified constraint problem consumed by backend solvers.
struct SolverProblemView {
    SolverProblemDimensions dim{};

    // Constraint row inputs.
    const NkRow* rows = nullptr;
    const uint32_t* contact_row_extent = nullptr;
    const float* chain_jacobian = nullptr;
    const float* chain_jacobian_b = nullptr;
    const float* row_penetration = nullptr;
    const uint32_t* ucontact_row_range = nullptr;
    const float* ucontact_depth = nullptr;

    // Rigid body inertia and velocities.
    const float* body_inv_mass = nullptr;
    const math::SymmetricMat3* body_world_inv_inertia = nullptr;
    math::Vec3* body_linear_velocity = nullptr;
    math::Vec3* body_angular_velocity = nullptr;
    math::Vec3* body_pseudo_linear_velocity = nullptr;
    math::Vec3* body_pseudo_angular_velocity = nullptr;

    // Articulation inertia, mimic projection, and velocities.
    const float* m = nullptr;
    const float* m_factor = nullptr;
    const float* m_reduced = nullptr;
    const uint32_t* mimic_root_dof = nullptr;
    const float* mimic_root_scale = nullptr;
    float* qdot_flat = nullptr;
    float* qdot_pseudo_flat = nullptr;
    float* qdot = nullptr;
    float* qdot_pseudo = nullptr;
    void* link_velocity = nullptr;
    void* link_velocity_pseudo = nullptr;

    // Particles, VBD vertex blocks, and MPM grid nodes.
    const float* particle_inv_mass = nullptr;
    math::Vec3* particle_vel = nullptr;
    math::Vec3* particle_pseudo_vel = nullptr;
    math::Vec3* particle_row_impulse = nullptr;
    const float* grid_inv_mass = nullptr;
    math::Vec3* grid_velocity = nullptr;
    math::Vec3* grid_pseudo_vel = nullptr;
    const void* point_endpoint_ranges = nullptr;
    const void* point_endpoint_terms = nullptr;

    // Dual impulse outputs.
    float* lambda = nullptr;
    float* row_pseudo_lambda = nullptr;
    float* joint_limit_impulse = nullptr;

    // Status and telemetry outputs.
    uint32_t* env_status = nullptr;
    float* solver_residual = nullptr;
    uint32_t* sweep_count = nullptr;
    float* sweep_trace = nullptr;
    uint32_t* work_trace = nullptr;
};

}  // namespace nuka::nk
