// World owns model, state, and the common physics operator sequence.

#include "nk/pipeline/world.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <utility>

#include "core/checked_size.hpp"
#include "phi/articulation_contract.hpp"
#include "nk/model/contact_capacity.hpp"
#include "nk/readout/physics_diagnostics.hpp"
#include "nk/readout/interval_state.hpp"
#include "nk/solve/nk_row.hpp"
#include "nk/solve/solver_contract.hpp"

namespace nuka::nk {

namespace {

phi::Status DispatchChecked(phi::Backend* backend, const phi::ModelView& model,
                            const phi::DataView& data, const phi::OpCall& call,
                            phi::ExecutionError* error) {
    phi::Status status;
    try {
        status = phi::BackendDispatch(backend, model, data, call);
        if (status == phi::Status::Ok) return status;
        std::snprintf(error->message, sizeof(error->message),
                      "operator %u failed during eager execution", static_cast<unsigned>(call.op));
    } catch (const std::bad_alloc& exception) {
        status = phi::Status::OutOfMemory;
        std::snprintf(error->message, sizeof(error->message), "%s", exception.what());
    } catch (const std::exception& exception) {
        status = phi::Status::Failed;
        std::snprintf(error->message, sizeof(error->message), "%s", exception.what());
    } catch (...) {
        status = phi::Status::Failed;
        std::snprintf(error->message, sizeof(error->message), "unknown operator exception");
    }
    error->status = status;
    error->failed_op = call.op;
    return status;
}

}  // namespace

World::World(Model model, uint32_t env_count, phi::Device* device,
             phi::Backend* backend, const Pipeline::SolverConfig& cfg)
    : model_(std::move(model)), cfg_(cfg), device_(device), backend_(backend) {
    if (device == nullptr || backend == nullptr) {
        creation_error_ = "a live device and backend are required";
        return;
    }
    if (env_count > 0) {
        model_.capacities.env_count = env_count;
    }
    auto& control_cap = model_.capacities;
    const uint32_t drive_rows = control_cap.dofs_per_env > 0u ? control_cap.links_per_env : 0u;
    const uint32_t grid_particles = model_.MpmParticlesPerEnv();
    if (grid_particles > control_cap.particles_per_env) {
        creation_status_ = phi::Status::InvalidArgument;
        creation_error_ = "grid particle count exceeds the particle capacity";
        return;
    }
    const uint64_t point_slots = control_cap.ogc_contacts_per_env +
        control_cap.mpm_contact_capacity_per_env +
        (control_cap.max_contacts_per_env > 0u
             ? control_cap.ParticleContactReserve(grid_particles) : 0u);
    if (point_slots > control_cap.max_contacts_per_env) {
        creation_status_ = phi::Status::InvalidArgument;
        creation_error_ = "compact contact reserve exceeds the contact capacity";
        return;
    }
    const uint64_t rigid_rows =
        ComputeRigidContactCapacity(model_).RowsForSlots(control_cap.max_contacts_per_env - point_slots);
    const uint64_t particle_contact_rows = point_slots * kPairDrivenParticleRowsPerSlot;
    const uint64_t material_rows = uint64_t{control_cap.mpm_stress_cells_per_env} * kMpmStressRowsPerCell;
    if (rigid_rows > std::numeric_limits<uint32_t>::max() ||
        particle_contact_rows > std::numeric_limits<uint32_t>::max() ||
        material_rows > std::numeric_limits<uint32_t>::max()) {
        creation_status_ = phi::Status::InvalidArgument;
        creation_error_ = "row band capacity exceeds u32";
        return;
    }
    RowBandCounts row_counts{};
    row_counts.contact_rigid = static_cast<uint32_t>(rigid_rows);
    row_counts.contact_particle = static_cast<uint32_t>(particle_contact_rows);
    row_counts.joint_limit = control_cap.joint_limit_rows_per_env;
    row_counts.joint_friction = control_cap.joint_friction_rows_per_env;
    row_counts.joint_drive = drive_rows;
    row_counts.bilateral_loop = control_cap.bilateral_loop_rows_per_env;
    row_counts.spatial_tendon = control_cap.spatial_tendon_rows_per_env;
    row_counts.material_stress = static_cast<uint32_t>(material_rows);
    RowBandLayout row_layout{};
    if (!ComputeRowBandLayout(row_counts, &row_layout)) {
        creation_status_ = phi::Status::InvalidArgument;
        creation_error_ = "actuator row capacity is invalid";
        return;
    }
    const uint64_t row_count = row_layout.total_rows_per_env;
    control_cap.rigid_contact_rows_per_env = static_cast<uint32_t>(rigid_rows);
    const RigidContactCapacity distinct = DistinctOwnerContactCapacity(model_);
    const bool multiple_owners = control_cap.particles_per_env > 0u || distinct.CandidateCount() > 0u;
    uint64_t distinct_loop_rows = 0u;
    bool needs_chain_b_loop = false;
    for (const LoopConstraintDesc& lc : model_.loop_constraints) {
        const bool same_artic = lc.side_a_kind == kNkSideArtic && lc.side_b_kind == kNkSideArtic &&
                                lc.side_a_artic == lc.side_b_artic;
        if (lc.side_a_kind != kNkSideStatic && lc.side_b_kind != kNkSideStatic && !same_artic)
            distinct_loop_rows += lc.row_count;
        if (lc.side_b_kind == kNkSideArtic && !same_artic)
            needs_chain_b_loop = true;
    }
    control_cap.distinct_owner_rows_per_env = static_cast<uint32_t>(
        distinct.RowsForSlots(std::min(control_cap.max_contacts_per_env - point_slots, distinct.CandidateCount())) +
        (multiple_owners ? particle_contact_rows : 0u) + distinct_loop_rows +
        ((control_cap.spatial_tendon_dual_artic || control_cap.spatial_tendon_has_rigid)
             ? control_cap.spatial_tendon_rows_per_env : 0u));
    control_cap.max_rows_per_env = std::max(control_cap.max_rows_per_env, static_cast<uint32_t>(row_count));
    control_cap.joint_drive_rows_per_env = drive_rows;
    control_cap.inverse_dynamics_controls =
        model_.drive_mode == static_cast<uint32_t>(phi::ArticulationControlMode::ComputedTorque) ||
        model_.drive_mode == static_cast<uint32_t>(phi::ArticulationControlMode::Osc);
    control_cap.articulated_contact_pairs =
        ArticulatedContactPairs(model_) || needs_chain_b_loop || control_cap.spatial_tendon_dual_artic;
    if (control_cap.mpm_grid_nodes_per_env > 0u || control_cap.ogc_contacts_per_env > 0u) {
        const uint32_t surfaces = control_cap.particle_surfaces_per_env > 0u
            ? control_cap.mpm_contact_capacity_per_env : 0u;
        const bool grid = control_cap.mpm_grid_nodes_per_env > 0u;
        const uint64_t endpoints = uint64_t{control_cap.OgcPointSlotCapacity()} * 2u +
            (grid ? MpmPointEndpointCount(control_cap.particles_per_env, surfaces,
                                          control_cap.mpm_stress_cells_per_env) : 0u);
        const uint64_t terms = uint64_t{control_cap.OgcPointSlotCapacity()} * 6u +
            (grid ? MpmPointEndpointTermCount(control_cap.particles_per_env, surfaces,
                                              control_cap.mpm_stress_cells_per_env) : 0u);
        if (endpoints > std::numeric_limits<uint32_t>::max() || terms > std::numeric_limits<uint32_t>::max()) {
            creation_status_ = phi::Status::InvalidArgument;
            creation_error_ = "point endpoint term capacity exceeds device indexing";
            return;
        }
        control_cap.point_endpoints_per_env = static_cast<uint32_t>(endpoints);
        control_cap.point_endpoint_terms_per_env = static_cast<uint32_t>(terms);
    }
    model_.capacities.mpm_plastic_state = std::any_of(
        model_.mpm_materials.begin(), model_.mpm_materials.end(),
        [](const MpmMaterial& material) { return material.model_kind == MpmMaterial::kHenckyJ2; });
    creation_status_ = model_.ValidateTopology(&creation_error_);
    if (creation_status_ != phi::Status::Ok) return;
    if (!(cfg_.dt > 0.0f) || !std::isfinite(cfg_.dt) ||
        !std::isfinite(cfg_.gravity[0]) || !std::isfinite(cfg_.gravity[1]) ||
        !std::isfinite(cfg_.gravity[2])) {
        creation_status_ = phi::Status::InvalidArgument;
        creation_error_ = "timestep and gravity must be finite with positive timestep";
        return;
    }
    model_.capacities.integration_substeps = Pipeline::SubstepCount(model_, cfg_);
    const double interval = cfg_.dt / static_cast<float>(model_.capacities.integration_substeps);
    state_sensors_.Initialize(backend_, EnvCount(), interval * model_.capacities.integration_substeps,
        interval, model_.capacities.links_per_env, model_.capacities.bodies_per_env,
        model_.capacities.articulations_per_env);
    state_sensors_.SetGravity(Gravity());
    creation_status_ = pipeline_->Build(model_, cfg_, device_, readout_demand_);
    for (phi::NkOp op : pipeline_->MissingOps())
        creation_error_ += "missing required op " + std::to_string(static_cast<uint32_t>(op)) + "; ";
    std::vector<phi::NkOp> state_ops{
        phi::NkOp::SnapshotState, phi::NkOp::RestoreState, phi::NkOp::ResetEnvs};
    if (model_.capacities.links_per_env > 0u) state_ops.push_back(phi::NkOp::FkWorldPoses);
    if (model_.capacities.bodies_per_env > 0u) state_ops.push_back(phi::NkOp::SyncLinkBodyPose);
    if (model_.capacities.spatial_tendons_per_env > 0u) state_ops.push_back(phi::NkOp::EvaluateSpatialTendons);
    for (phi::NkOp op : state_ops) {
        if (!phi::DeviceSupportsOp(device_, op)) {
            creation_status_ = phi::Status::Unsupported;
            creation_error_ += "missing state op " + std::to_string(static_cast<uint32_t>(op)) + "; ";
        }
    }
    if (creation_status_ != phi::Status::Ok) return;
    creation_status_ = phi::Status::Failed;

    try {
    // Particle transfers and grid indexing retain their own workspace capacities.
    const uint32_t mpm_per_env = model_.MpmParticlesPerEnv();
    const uint64_t mpm_particle_sort_count =
        static_cast<uint64_t>(mpm_per_env) * model_.capacities.env_count;
    // Active-node compaction and body-reaction grouping cover the full private grids.
    const uint64_t mpm_node_sort_count = mpm_per_env > 0u
        ? static_cast<uint64_t>(model_.capacities.mpm_grid_nodes_per_env) *
              model_.capacities.env_count
        : 0u;
    const uint64_t mpm_sort_count =
        mpm_particle_sort_count > mpm_node_sort_count
            ? mpm_particle_sort_count : mpm_node_sort_count;
    model_.capacities.mpm_grid_sort_scratch_bytes =
        mpm_sort_count <= static_cast<uint64_t>(std::numeric_limits<int>::max())
            ? phi::MpmSortScratchBytes(static_cast<uint32_t>(mpm_particle_sort_count),
                                        static_cast<uint32_t>(mpm_node_sort_count),
                                        uint64_t{model_.capacities.bodies_per_env} +
                                            model_.capacities.particle_surfaces_per_env,
                                        uint64_t{model_.capacities.mpm_contact_capacity_per_env} *
                                            model_.capacities.env_count,
                                        (uint64_t{model_.capacities.bodies_per_env} + kMpmBoundaryCount) *
                                            model_.capacities.env_count,
                                        uint64_t{model_.capacities.mpm_stress_cells_per_env} *
                                            model_.capacities.env_count)
            : 0u;

    // Size the broadphase pair-stream canonicalization scratch (LbvhQueryPairs)
    // over the rigid candidate-slot capacity; 0 for a non-PairDriven world (the
    // op early-exits there, so the segment stays zero-byte / byte-inert).
    const bool runs_pair_driven =
        model_.contact_family == ContactFamily::PairDriven;
    const uint64_t contact_slots =
        runs_pair_driven ? static_cast<uint64_t>(
            model_.capacities.max_contacts_per_env) * model_.capacities.env_count : 0u;
    uint64_t pair_sort_slots = 0u;
    for (const auto& call : pipeline_->Calls()) {
        if (call.op == phi::NkOp::LbvhQueryPairs) {
            const auto* query = static_cast<const phi::LbvhQueryPairsParams*>(call.params);
            pair_sort_slots = uint64_t{query->env_count} * query->rigid_slot_cap;
        }
        if (call.op == phi::NkOp::NarrowphaseSdf) {
            const auto* sdf = static_cast<const phi::NarrowphaseSdfParams*>(call.params);
            model_.capacities.pair_sample_chunk_words = phi::PairSampleChunkWords(*sdf);
            if (sdf->fsdf_grid_count > 0u) {
                const uint32_t pair_slots =
                    std::min(sdf->max_contacts_per_env, sdf->rigid_slot_cap);
                model_.capacities.max_sdf_active_pairs = sdf->env_count * pair_slots;
                model_.capacities.sdf_pair_scan_scratch_bytes =
                    phi::SdfPairScanScratchBytes(sdf->env_count);
            }
        }
        if (call.op == phi::NkOp::BlockDescentSolve) {
            const auto* solve = static_cast<const phi::BlockDescentSolveParams*>(call.params);
            model_.capacities.block_descent_scratch_words = std::max(model_.capacities.block_descent_scratch_words,
                phi::BlockDescentScratchWords(*solve));
            model_.capacities.contact_response |= solve->measure_contact_residual != 0u;
        }
    }
    model_.capacities.pair_sort_scratch_bytes =
        (pair_sort_slots > 0u &&
         pair_sort_slots <= static_cast<uint64_t>(std::numeric_limits<int>::max()))
            ? phi::PairSortScratchBytes(static_cast<uint32_t>(pair_sort_slots),
                                        model_.capacities.env_count)
            : 0u;  // CUB sort/scan expose an int num_items contract.

    model_.capacities.lbvh_sort_scratch_bytes = runs_pair_driven
        ? phi::LbvhSortScratchBytes(model_.capacities.env_count, model_.capacities.bodies_per_env) : 0u;
    model_.capacities.contact_cache_scratch_bytes = runs_pair_driven
        ? phi::ContactCacheScratchBytes(static_cast<uint32_t>(contact_slots * kPairDrivenPtsPerSlot),
                                        model_.capacities.env_count) : 0u;
    const auto& cap = model_.capacities;
    // OGC slot ordering uses the same scratch earlier in the step.
    if (cap.ogc_contacts_per_env > 0u &&
        (cap.particle_surfaces_per_env > 0u || cap.mesh_vertex_source_count > 0u))
        model_.capacities.contact_cache_scratch_bytes = std::max(cap.contact_cache_scratch_bytes,
            phi::OgcOrderScratchBytes(cap.ogc_contacts_per_env, cap.env_count));
    model_.capacities.contact_index_scratch_bytes = cap.links_per_env > 0u && cap.max_rows_per_env > 0u
        ? phi::ContactIndexScratchBytes(cap.max_rows_per_env * cap.env_count, cap.env_count) : 0u;
    } catch (const std::exception& error) {
        creation_status_ = phi::Status::Failed;
        creation_error_ = error.what();
        return;
    }
    creation_status_ = model_.capacities.Validate(&creation_error_);
    if (creation_status_ != phi::Status::Ok) return;
    creation_status_ = phi::BackendReserveThreadStack(
        backend, phi::ArticulationThreadStackBytes(model_.capacities.dofs_per_env));
    if (creation_status_ != phi::Status::Ok) {
        creation_error_ = "thread stack reservation failed";
        return;
    }

    // Model uploads, state transfers and physics share the backend execution queue.
    phi::BufferType* bt = phi::BackendDeviceBufferType(backend);
    if (bt == nullptr) {
        creation_status_ = phi::Status::Failed;
        creation_error_ = "device has no buffer type";
        return;
    }

    // Upload model tables and finalize the operator schedule before scratch arena planning.
    creation_status_ = model_.UploadTo(bt, &model_view_);
    if (creation_status_ != phi::Status::Ok) {
        creation_error_ = "model upload failed";
        return;
    }

    creation_status_ = pipeline_->Build(model_, cfg_, device, readout_demand_);
    if (creation_status_ != phi::Status::Ok) return;

    const auto& calls = pipeline_->Calls();
    creation_status_ = data_.Allocate(bt, model_.capacities, calls.data(),
                                      static_cast<int>(calls.size()), true, &data_view_);
    if (creation_status_ != phi::Status::Ok) {
        creation_error_ = "state arena allocation failed";
        return;
    }

    ready_ = true;

    // 4. Seed the initial state (q / poses / drives) + take the device snapshot
    // that backs Reset. Failure leaves the World unbuilt (honest).
    if (!SeedInitialState()) {
        ready_ = false;
        creation_status_ = phi::Status::Failed;
        creation_error_ = "initial state or snapshot dispatch failed";
        return;
    }
    for (const auto& desc : model_.state_sensors) {
        uint32_t id;
        creation_status_ = state_sensors_.Add(model_, desc, &id);
        if (creation_status_ != phi::Status::Ok) {
            ready_ = false;
            creation_error_ = "invalid state sensor configuration or allocation failure";
            return;
        }
    }
    if (!model_.state_sensors.empty()) {
        creation_status_ = RebuildPipeline();
        if (creation_status_ != phi::Status::Ok) { ready_ = false; creation_error_ = "state sensor pipeline build failed"; }
    }
}

bool World::SeedInitialState() {
    const ModelCapacities& cap = model_.capacities;
    const uint32_t L = cap.links_per_env;
    const uint32_t E = cap.env_count;

    // Snapshot/restore carry total counts; masked reset carries environment strides.
    const uint32_t total_body_count = cap.bodies_per_env * E;
    const uint32_t total_particle_count = cap.particles_per_env * E;
    snapshot_params_.total_link_count = L * E;
    snapshot_params_.env_count = E;
    snapshot_params_.articulation_count = cap.articulations_per_env * E;
    snapshot_params_.total_body_count = total_body_count;
    snapshot_params_.total_particle_count = total_particle_count;
    restore_params_.total_link_count = L * E;
    restore_params_.energy_substeps = cap.integration_substeps;
    restore_params_.env_count = E;
    restore_params_.articulation_count = cap.articulations_per_env * E;
    restore_params_.dofs_per_articulation = cap.dofs_per_env;
    restore_params_.row_slot_count = cap.max_rows_per_env * E;
    restore_params_.contact_slot_count = cap.max_contacts_per_env * E;
    restore_params_.total_body_count = total_body_count;
    restore_params_.total_particle_count = total_particle_count;
    reset_params_.count = 0;
    reset_params_.energy_substeps = cap.integration_substeps;
    reset_params_.env_count = E;
    reset_params_.base_link_count = L;
    reset_params_.lambda_stride = cap.max_rows_per_env;
    reset_params_.contact_slot_count = cap.max_contacts_per_env;
    // Each state category uses its own environment stride.
    reset_params_.articulation_count = cap.articulations_per_env * E;
    reset_params_.articulations_per_env = cap.articulations_per_env;
    reset_params_.dofs_per_articulation = cap.dofs_per_env;
    reset_params_.use_env_ids = 1u;
    reset_params_.body_count = cap.bodies_per_env;
    // Restored joint state immediately refreshes the selected FK poses.
    fk_params_.articulation_count = cap.articulations_per_env * E;
    fk_params_.total_link_count = L * E;
    fk_params_.articulations_per_env = cap.articulations_per_env;
    reset_params_.particle_count = cap.particles_per_env;
    reset_params_.point_endpoints_per_env = cap.point_endpoints_per_env;
    reset_params_.point_endpoint_terms_per_env = cap.point_endpoint_terms_per_env;
    restore_params_.point_endpoints_per_env = cap.point_endpoints_per_env;
    restore_params_.point_endpoint_terms_per_env = cap.point_endpoint_terms_per_env;

    control_block_ = StepControlBlock{};
    control_block_.dt = cfg_.dt;
    control_block_.gravity[0] = cfg_.gravity[0];
    control_block_.gravity[1] = cfg_.gravity[1];
    control_block_.gravity[2] = cfg_.gravity[2];
    control_block_.vel_iters = static_cast<uint32_t>(VelocityIterations());
    control_block_.pos_iters = cfg_.pos_iters;
    control_block_.flags = 0u;
    if (!data_.UploadField(FieldId::StepControlBlock, &control_block_, sizeof(StepControlBlock)))
        return false;
    {
        std::vector<math::Vec3> env_gravity(E, Gravity());
        if (!data_.UploadField(FieldId::EnvGravity, env_gravity.data(),
                               env_gravity.size() * sizeof(math::Vec3))) {
            return false;
        }
    }

    // -- M4: movable rigid-body template seeding (env-major replication) -----
    const uint32_t B = cap.bodies_per_env;
    if (B > 0u && !model_.body_gravity_compensation.empty()) {
        std::vector<float> compensation(size_t{B} * E, 0.0f);
        for (uint32_t e = 0u; e < E; ++e)
            for (uint32_t b = 0u; b < B && b < model_.body_gravity_compensation.size(); ++b)
                compensation[size_t{e} * B + b] = model_.body_gravity_compensation[b];
        if (!data_.UploadField(FieldId::BodyGravityCompensation, compensation.data(),
                               compensation.size() * sizeof(float))) return false;
    }
    if (B > 0 && !model_.body_init.empty()) {
        std::vector<math::Transform> poses(static_cast<size_t>(B) * E);
        std::vector<math::Vec3> lin(static_cast<size_t>(B) * E);
        std::vector<math::Vec3> ang(static_cast<size_t>(B) * E);
        std::vector<float> inv_mass(static_cast<size_t>(B) * E, 0.0f);
        std::vector<math::Vec3> inv_inertia(static_cast<size_t>(B) * E);
        std::vector<math::Transform> inertial_frame(static_cast<size_t>(B) * E);
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t b = 0; b < B; ++b) {
                const Model::BodyInit& src =
                    b < model_.body_init.size() ? model_.body_init[b]
                                                : Model::BodyInit{};
                const size_t at = static_cast<size_t>(e) * B + b;
                poses[at] = src.pose;
                lin[at] = src.linear_velocity;
                ang[at] = src.angular_velocity;
                inv_mass[at] = src.inv_mass;
                inv_inertia[at] = src.inv_inertia;
                inertial_frame[at] = src.inertial_frame;
            }
        }
        if (!data_.UploadField(FieldId::BodyPose, poses.data(),
                               poses.size() * sizeof(math::Transform)) ||
            !data_.UploadField(FieldId::BodyLinearVelocity, lin.data(),
                               lin.size() * sizeof(math::Vec3)) ||
            !data_.UploadField(FieldId::BodyAngularVelocity, ang.data(),
                               ang.size() * sizeof(math::Vec3)) ||
            !data_.UploadField(FieldId::BodyInvMass, inv_mass.data(),
                               inv_mass.size() * sizeof(float)) ||
            !data_.UploadField(FieldId::BodyInvInertia, inv_inertia.data(),
                               inv_inertia.size() * sizeof(math::Vec3)) ||
            !data_.UploadField(FieldId::BodyInertialFrame, inertial_frame.data(),
                               inertial_frame.size() * sizeof(math::Transform))) {
            return false;
        }
    }

    // L1-c: the M4 union per-env live table toggle (FieldId::TableEnabled) seed
    // was DELETED here — both the field and table_enabled_default are gone.

    // -- The per-env terrain TYPE field, seeded 0 (flat) for EVERY env. The general
    // path's terrain is the cook-time baked heightfield collidable, so this per-env
    // type is informational; a harness may set it post-construction via
    // World::GetData().UploadField(FieldId::EnvTerrainType, ...). Persistent so it
    // round-trips Reset (the construction-time snapshot).
    {
        std::vector<uint32_t> terrain_type(E, 0u);
        if (!data_.UploadField(FieldId::EnvTerrainType, terrain_type.data(),
                               terrain_type.size() * sizeof(uint32_t))) {
            return false;
        }
    }

    // -- Go2-on-stairs Phase 2a: the per-env procedural-terrain DIFFICULTY scale.
    // Seeded 1.0 (the unscaled terrain) for EVERY env. (Historically the FUSED foot
    // kernel multiplied the terrain step_height + grid_height_max by this scale
    // before sampling per env; L1-b deletes that runtime, so the field is now
    // model-level / informational alongside the cook-time baked heightfield.)
    // The DEFAULT (1.0) keeps the unscaled terrain,
    // and for the type-0 (Flat) seed SampleTerrainHeight ignores step/grid so the
    // multiply is computed-but-unused => byte-identical to the legacy flat path
    // (D1). A training harness sets it post-construction via
    // World::GetData().UploadField(FieldId::EnvTerrainDifficulty, ...). Persistent
    // so it round-trips Reset (the construction-time snapshot).
    {
        std::vector<float> terrain_difficulty(E, 1.0f);  // 1.0 == unscaled
        if (!data_.UploadField(FieldId::EnvTerrainDifficulty,
                               terrain_difficulty.data(),
                               terrain_difficulty.size() * sizeof(float))) {
            return false;
        }
    }

    // -- M6: particle (VBD / MLS-MPM) initial state seeding (env-major
    // replication of the single-env template). particle_prev_pos is seeded == pos
    // (the legacy soft-upload "prev seeded = p" / fluid-upload "predicted
    // seeded = p"). Particle scratch stays at the
    // arena's zero init (matching the legacy zero-seed).
    if (cap.particles_per_env > 0 &&
        model_.particles.mode != Model::ParticleMode::None) {
        const Model::ModelParticles& mp = model_.particles;
        const uint32_t P = cap.particles_per_env;
        std::vector<math::Vec3> pos(static_cast<size_t>(P) * E);
        std::vector<math::Vec3> vel(static_cast<size_t>(P) * E);
        std::vector<float> inv_mass(static_cast<size_t>(P) * E, 0.0f);
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t i = 0; i < P; ++i) {
                const size_t at = static_cast<size_t>(e) * P + i;
                pos[at] = i < mp.initial_pos.size() ? mp.initial_pos[i]
                                                    : math::Vec3::Zero();
                vel[at] = i < mp.initial_vel.size() ? mp.initial_vel[i]
                                                    : math::Vec3::Zero();
                inv_mass[at] = i < mp.inv_mass.size() ? mp.inv_mass[i] : 0.0f;
            }
        }
        if (!data_.UploadField(FieldId::ParticlePos, pos.data(),
                               pos.size() * sizeof(math::Vec3)) ||
            !data_.UploadField(FieldId::ParticlePrevPos, pos.data(),
                               pos.size() * sizeof(math::Vec3)) ||
            !data_.UploadField(FieldId::ParticleVel, vel.data(),
                               vel.size() * sizeof(math::Vec3)) ||
            !data_.UploadField(FieldId::ParticleKinematicTarget, pos.data(),
                               pos.size() * sizeof(math::Vec3)) ||
            !data_.UploadField(FieldId::ParticleInvMass, inv_mass.data(),
                               inv_mass.size() * sizeof(float))) {
            return false;
        }
        // Continuum streams cover the MPM slice; the unused VBD slice takes identity deformation and zero rate.
        if (mp.mode == Model::ParticleMode::Mpm ||
            mp.mode == Model::ParticleMode::MpmVbd) {
            std::vector<float> F(static_cast<size_t>(P) * E * 9u, 0.0f);
            std::vector<float> vol0(static_cast<size_t>(P) * E, 0.0f);
            std::vector<uint32_t> mat(static_cast<size_t>(P) * E, 0u);
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t i = 0; i < P; ++i) {
                    const size_t at = static_cast<size_t>(e) * P + i;
                    float* f = F.data() + at * 9u;
                    if ((static_cast<size_t>(i) + 1u) * 9u <= mp.initial_F.size()) {
                        for (uint32_t k = 0; k < 9u; ++k) f[k] = mp.initial_F[i * 9u + k];
                    } else {
                        f[0] = 1.0f; f[4] = 1.0f; f[8] = 1.0f;  // identity fallback.
                    }
                    vol0[at] = i < mp.initial_vol0.size() ? mp.initial_vol0[i] : 0.0f;
                    mat[at] = i < mp.initial_material_id.size()
                                  ? mp.initial_material_id[i] : 0u;
                }
            }
            if (!data_.UploadField(FieldId::ParticleF, F.data(),
                                   F.size() * sizeof(float)) ||
                !data_.UploadField(FieldId::ParticleVol0, vol0.data(),
                                   vol0.size() * sizeof(float)) ||
                !data_.UploadField(FieldId::ParticleMaterialId, mat.data(),
                                   mat.size() * sizeof(uint32_t))) {
                return false;
            }
            if (!mp.initial_C.empty()) {
                std::vector<float> C(F.size(), 0.0f);
                for (uint32_t e = 0; e < E; ++e)
                    std::copy(mp.initial_C.begin(), mp.initial_C.end(), C.begin() + size_t{e}*P*9u);
                if (!data_.UploadField(FieldId::ParticleC, C.data(), C.size()*sizeof(float))) return false;
            }
            if (!mp.initial_equivalent_plastic_strain.empty()) {
                std::vector<float> strain(size_t{P}*E, 0.0f);
                for (uint32_t e = 0; e < E; ++e)
                    std::copy(mp.initial_equivalent_plastic_strain.begin(), mp.initial_equivalent_plastic_strain.end(),
                              strain.begin() + size_t{e}*P);
                if (!data_.UploadField(FieldId::ParticlePlastic, strain.data(), strain.size()*sizeof(float))) return false;
            }
            if (cap.mpm_plastic_state) {
                std::vector<float> plastic(F.size(), 0.0f);
                for (size_t i = 0u; i < plastic.size(); i += 9u)
                    plastic[i] = plastic[i + 4u] = plastic[i + 8u] = 1.0f;
                if (!mp.initial_plastic_F.empty())
                    for (uint32_t e = 0; e < E; ++e)
                        std::copy(mp.initial_plastic_F.begin(), mp.initial_plastic_F.end(), plastic.begin() + size_t{e}*P*9u);
                if (!data_.UploadField(FieldId::ParticlePlasticF, plastic.data(),
                                      plastic.size() * sizeof(float))) return false;
            }
        }
    }

    // Material records retain their named, backend-independent representation on upload.
    if (cap.mpm_material_count > 0 && !model_.mpm_materials.empty()) {
        if (cap.mpm_material_count != model_.mpm_materials.size() ||
            !data_.UploadField(FieldId::MpmMaterialTable, model_.mpm_materials.data(),
                               model_.mpm_materials.size() * sizeof(MpmMaterial))) {
            return false;
        }
    }

    // Each environment starts with the cooked shape profiles and owns subsequent parameter writes.
    if (cap.num_material_buckets > 0 && !model_.material_buckets.empty()) {
        const uint32_t stride = ModelMaterialBucket::kValueCount;
        std::vector<float> host(static_cast<size_t>(cap.num_material_buckets) * stride * E,
                                0.0f);
        for (uint32_t b = 0; b < cap.num_material_buckets &&
                             b < model_.material_buckets.size(); ++b) {
            ModelMaterialBucket canonical;
            if (!CanonicalizeContactProfileForUpload(model_.material_buckets[b], &canonical))
                return false;
            for (uint32_t env = 0u; env < E; ++env)
                for (uint32_t k = 0u; k < stride; ++k)
                    host[(static_cast<size_t>(env) * cap.num_material_buckets + b) * stride + k] =
                        canonical.values[k];
        }
        if (!data_.UploadField(FieldId::MatBuckets, host.data(),
                               host.size() * sizeof(float))) {
            return false;
        }
    }
    // Per-body material bucket index (data-owned param field; the cooked
    // Model::body_material_bucket template replicated env-major). (Review fix:
    // the cook fills body_material_bucket and the mat_index field is declared,
    // bound, and dlpack-visible, but NOTHING ever uploaded the cooked values —
    // the M5-binding-bug class. No op consumes it yet; seeding closes the hole
    // before the first consumer lands.)
    if (B > 0 && !model_.body_material_bucket.empty()) {
        std::vector<uint32_t> host(static_cast<size_t>(B) * E, 0u);
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t b = 0; b < B; ++b) {
                host[static_cast<size_t>(e) * B + b] =
                    b < model_.body_material_bucket.size()
                        ? model_.body_material_bucket[b] : 0u;
            }
        }
        if (!data_.UploadField(FieldId::MatIndex, host.data(),
                               host.size() * sizeof(uint32_t))) {
            return false;
        }
    }

    if (cap.tendon_actuators_per_env > 0u) {
        const uint32_t A = cap.tendon_actuators_per_env;
        std::vector<float> ctrl(static_cast<size_t>(A) * E, 0.0f);
        for (uint32_t e = 0u; e < E; ++e) {
            for (uint32_t a = 0u; a < A && a < model_.initial_tendon_ctrl.size(); ++a) {
                ctrl[static_cast<size_t>(e) * A + a] = model_.initial_tendon_ctrl[a];
            }
        }
        if (!data_.UploadField(FieldId::TendonCtrl, ctrl.data(), ctrl.size() * sizeof(float))) {
            return false;
        }
    }

    // Creation and reset expose the same FK and collision proxy poses and the reference weights at them.
    const auto finish = [&]() {
        if (RefreshPoses(0u) != phi::Status::Ok) return false;
        const phi::ReferenceWeightsParams weights{cap.dofs_per_env, cap.articulations_per_env * E,
            L * E, cap.articulations_per_env, cap.bodies_per_env, total_body_count,
            E, cap.spatial_tendons_per_env};
        if (DispatchOp(phi::NkOp::ReferenceWeights, &weights) != phi::Status::Ok) return false;
        return DispatchOp(phi::NkOp::SnapshotState, &snapshot_params_) == phi::Status::Ok;
    };
    if (L == 0) return finish();

    const ModelArticulation& a = model_.articulation;
    // env-major replication of the per-link template arrays (the EXACT layout
    // ReplicateArticulationHostState tiles; link_velocity / qdot / qddot / tau
    // stay at the arena's zero init, matching the host-state build).
    auto replicate_f32 = [&](FieldId id, const std::vector<float>& tpl) {
        std::vector<float> host(static_cast<size_t>(L) * E, 0.0f);
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t l = 0; l < L && l < tpl.size(); ++l) {
                host[static_cast<size_t>(e) * L + l] = tpl[l];
            }
        }
        return data_.UploadField(id, host.data(), host.size() * sizeof(float));
    };
    if (!replicate_f32(FieldId::Q, a.initial_q) ||
        !replicate_f32(FieldId::DriveTarget,
            model_.drive_mode == static_cast<uint32_t>(phi::ArticulationControlMode::Torque) ||
            model_.drive_mode == static_cast<uint32_t>(phi::ArticulationControlMode::Actuator)
                ? std::vector<float>{} : model_.hold_drives.targets) ||
        !replicate_f32(FieldId::DriveStiffness, model_.hold_drives.stiffness) ||
        !replicate_f32(FieldId::DriveDamping, model_.hold_drives.damping) ||
        !replicate_f32(FieldId::DriveForceLimit, model_.hold_drives.force_limits) ||
        !replicate_f32(FieldId::DriveJointForceLimit, model_.hold_drives.joint_force_limits)) {
        return false;
    }
    const size_t task_count = static_cast<size_t>(E) * model_.capacities.articulations_per_env;
    const std::vector<float> null_stiffness(task_count, 10.0f);
    const std::vector<float> null_damping(task_count, 2.0f * std::sqrt(10.0f));
    if (!data_.UploadField(FieldId::TaskNullspaceStiffness, null_stiffness.data(), task_count * sizeof(float)) ||
        !data_.UploadField(FieldId::TaskNullspaceDamping, null_damping.data(), task_count * sizeof(float)))
        return false;
    // M4 (union family): the SETTLED initial velocity state (the legacy
    // factory's pre-roll product). Empty templates keep the zero-velocity
    // arena init (the M3 path, byte-unchanged).
    if (!a.initial_qdot.empty() && !replicate_f32(FieldId::Qdot, a.initial_qdot)) {
        return false;
    }
    if (!a.initial_link_velocity.empty()) {
        // Spatial-vector element count, derived from the Spatial6 layout so the
        // per-link stride cannot drift from the field type.
        constexpr size_t kSpatialDim = sizeof(Spatial6) / sizeof(float);
        std::vector<float> host(static_cast<size_t>(L) * E * kSpatialDim, 0.0f);
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t l = 0; l < L; ++l) {
                for (size_t k = 0; k < kSpatialDim; ++k) {
                    const size_t src = static_cast<size_t>(l) * kSpatialDim + k;
                    if (src < a.initial_link_velocity.size()) {
                        host[(static_cast<size_t>(e) * L + l) * kSpatialDim + k] =
                            a.initial_link_velocity[src];
                    }
                }
            }
        }
        if (!data_.UploadField(FieldId::LinkVelocity, host.data(),
                               host.size() * sizeof(float))) {
            return false;
        }
    }
    {
        std::vector<math::Transform> host(static_cast<size_t>(L) * E);
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t l = 0; l < L; ++l) {
                host[static_cast<size_t>(e) * L + l] =
                    l < a.initial_link_pose.size() ? a.initial_link_pose[l]
                                                   : math::Transform::Identity();
            }
        }
        if (!data_.UploadField(FieldId::LinkPose, host.data(),
                               host.size() * sizeof(math::Transform))) {
            return false;
        }
        const std::vector<math::Quat> rotation(static_cast<size_t>(L) * E, math::Quat::Identity());
        if (!data_.UploadField(FieldId::JointRotation, rotation.data(), rotation.size() * sizeof(math::Quat)))
            return false;
    }
    {
        // Each environment stores K roots at e*K+k, matching FK indexing.
        const uint32_t K = cap.articulations_per_env;
        std::vector<math::Transform> host(static_cast<size_t>(K) * E);
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t k = 0; k < K; ++k) {
                host[static_cast<size_t>(e) * K + k] =
                    k < a.base_poses.size() ? a.base_poses[k] : a.base_pose;
            }
        }
        if (!data_.UploadField(FieldId::BasePose, host.data(),
                               host.size() * sizeof(math::Transform))) {
            return false;
        }
    }
    return finish();
}

World::~World() {
    if (plan_ != nullptr && backend_ != nullptr) {
        phi::BackendPlanFree(backend_, plan_);
        plan_ = nullptr;
    }
}

StepResult World::Step() {
    StepResult out;
    execution_error_ = {};
    if (!ready_ || backend_ == nullptr) {
        execution_error_.status = last_status_ = phi::Status::Failed;
        std::snprintf(execution_error_.message, sizeof(execution_error_.message), "world is not ready");
        return out;
    }
    const std::vector<phi::OpCall>& calls = pipeline_->Calls();
    out.result = phi::Status::Ok;
    out.status.reserve(calls.size());
    for (const phi::OpCall& call : calls) {
        const phi::Status s = DispatchChecked(backend_, model_view_, data_view_, call, &execution_error_);
        out.status.push_back(s);
        if (s != phi::Status::Ok) {
            out.result = s;
            out.failed_op = call.op;
            break;
        }
    }
    last_status_ = out.result;
    if (out.result == phi::Status::Ok) state_sensors_.StepCompleted();
    return out;
}

phi::Status World::PrepareGraph() {
    if (!ready_ || !backend_) return last_status_ = phi::Status::Failed;
    if (plan_ != nullptr) return phi::Status::Ok;
    if (!plan_attempted_) {
        plan_attempted_ = true;
        ++capture_attempts_;
        const auto& calls = pipeline_->Calls();
        plan_ = phi::BackendPlanCreate(backend_, model_view_, data_view_, calls.data(),
                                       static_cast<int>(calls.size()), &graph_error_);
        if (!plan_ && graph_error_.status == phi::Status::Ok) {
            graph_error_.status = phi::Status::Failed;
            std::snprintf(graph_error_.message, sizeof(graph_error_.message),
                          "backend returned no graph");
        }
    }
    execution_error_ = graph_error_;
    return last_status_ = graph_error_.status;
}

phi::Status World::StepPlanned() {
    const auto status = PrepareGraph();
    if (status != phi::Status::Ok) return status;
    last_status_ = phi::BackendPlanExecute(backend_, plan_, &execution_error_);
    if (last_status_ == phi::Status::Ok) { ++graph_replays_; state_sensors_.StepCompleted(); }
    return last_status_;
}

phi::Status World::SetExecutionMode(ExecutionMode mode) {
    if (mode != ExecutionMode::Eager && mode != ExecutionMode::Graph)
        return last_status_ = phi::Status::InvalidArgument;
    if (mode == ExecutionMode::Graph) {
        const auto status = PrepareGraph();
        if (status != phi::Status::Ok) return status;
    }
    execution_mode_ = mode;
    return last_status_ = phi::Status::Ok;
}

phi::Status World::StepConfigured() {
    return execution_mode_ == ExecutionMode::Graph ? StepPlanned() : Step().result;
}

phi::Status World::StepConfigured(uint32_t count, uint32_t* submitted) {
    if (submitted == nullptr) return last_status_ = phi::Status::InvalidArgument;
    *submitted = 0u;
    if (count == 0u) return last_status_ = phi::Status::Ok;
    if (execution_mode_ != ExecutionMode::Graph) {
        for (; *submitted < count; ++*submitted) {
            const auto status = Step().result;
            if (status != phi::Status::Ok) return status;
        }
        return last_status_;
    }
    const auto status = PrepareGraph();
    if (status != phi::Status::Ok) return status;
    last_status_ = phi::BackendPlanExecuteRepeated(backend_, plan_, count, submitted, &execution_error_);
    graph_replays_ += *submitted;
    state_sensors_.StepCompleted(*submitted);
    return last_status_;
}

phi::Status World::Synchronize() {
    if (!ready_ || !backend_) return last_status_ = phi::Status::Failed;
    return last_status_ = phi::BackendSynchronize(backend_, &execution_error_);
}

phi::Status World::Reset(const std::vector<uint32_t>& env_ids) {
    if (!ready_ || backend_ == nullptr) return phi::Status::Failed;
    const uint32_t env_count = model_.capacities.env_count;
    for (uint32_t id : env_ids) {
        if (id >= env_count) return phi::Status::Failed;
    }
    std::vector<uint32_t> selected(env_ids);
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    if (!selected.empty() &&
        !data_.UploadField(FieldId::ResetEnvIds, selected.data(),
                           selected.size() * sizeof(uint32_t))) {
        return phi::Status::Failed;
    }
    ++reset_params_.ic_episode;
    reset_params_.count = static_cast<uint32_t>(selected.size());
    reset_params_.use_env_ids = 1u;
    reset_params_.use_env_mask = 0u;
    reset_params_.external_mask = nullptr;
    reset_params_.mask_dtype = 0u;
    phi::Status status = selected.empty()
        ? DispatchOp(phi::NkOp::RestoreState, &restore_params_)
        : DispatchOp(phi::NkOp::ResetEnvs, &reset_params_);
    if (status != phi::Status::Ok) return status;
    status = RefreshPoses(reset_params_.count, false);
    return status == phi::Status::Ok ? state_sensors_.Reset(selected) : status;
}

phi::Status World::DispatchDomainRandomizationCore(
    const phi::ApplyDomainRandomizationParams& params) {
    if (!ready_ || backend_ == nullptr) return last_status_ = phi::Status::Failed;
    if (!phi::DeviceSupportsOp(device_, phi::NkOp::ApplyDomainRandomization)) {
        return last_status_ = phi::Status::Unsupported;
    }
    const auto& cap = model_.capacities;
    phi::ApplyDomainRandomizationParams p = params;
    p.env_count = cap.env_count;
    p.links_per_env = cap.links_per_env;
    p.bodies_per_env = cap.bodies_per_env;
    p.num_material_buckets = cap.num_material_buckets;
    if (!std::isfinite(p.nominal_gravity[0]) || !std::isfinite(p.nominal_gravity[1]) ||
        !std::isfinite(p.nominal_gravity[2])) {
        p.nominal_gravity[0] = cfg_.gravity[0];
        p.nominal_gravity[1] = cfg_.gravity[1];
        p.nominal_gravity[2] = cfg_.gravity[2];
    }
    phi::Status status = DispatchOp(phi::NkOp::ApplyDomainRandomization, &p);
    if (status != phi::Status::Ok) return status;
    if ((p.param_mask & phi::kDrEnvGravity) != 0u && p.enable_per_env_gravity != 0u) {
        control_block_.flags |= kStepControlFlagPerEnvGravity;
    }
    const uint32_t inertia_bits = phi::kDrLinkMass | phi::kDrJointArmature | phi::kDrRigidBodyMass;
    if ((p.param_mask & inertia_bits) != 0u) {
        const phi::ReferenceWeightsParams weights{
            cap.dofs_per_env, cap.articulations_per_env * cap.env_count,
            cap.links_per_env * cap.env_count, cap.articulations_per_env,
            cap.bodies_per_env, cap.bodies_per_env * cap.env_count};
        status = DispatchOp(phi::NkOp::ReferenceWeights, &weights);
        if (status != phi::Status::Ok) return status;
    }
    return last_status_ = phi::Status::Ok;
}

phi::Status World::ApplyDomainRandomization(const phi::ApplyDomainRandomizationParams& params,
                                            void* external_stream) {
    if (!ready_ || backend_ == nullptr) return last_status_ = phi::Status::Failed;
    if (external_stream != nullptr) {
        last_status_ = phi::BackendWaitExternalStream(backend_, external_stream);
        if (last_status_ != phi::Status::Ok) return last_status_;
    }
    phi::Status status = DispatchDomainRandomizationCore(params);
    if (status != phi::Status::Ok) return status;
    if (external_stream != nullptr) {
        last_status_ = phi::BackendSignalExternalStream(backend_, external_stream);
        if (last_status_ != phi::Status::Ok) return last_status_;
    }
    return last_status_ = phi::Status::Ok;
}

phi::Status World::ResetDeviceMask(const void* device_mask_ptr, uint32_t env_count,
                                   uint32_t mask_dtype, uint32_t flags,
                                   const phi::ApplyDomainRandomizationParams* dr_params,
                                   void* external_stream) {
    if (!ready_ || backend_ == nullptr) return last_status_ = phi::Status::Failed;
    if (env_count != model_.capacities.env_count || mask_dtype > 1u) {
        return last_status_ = phi::Status::InvalidArgument;
    }
    if ((flags & kResetFlagResetSensors) != 0u && device_mask_ptr != nullptr &&
        state_sensors_.Count() > 0u) {
        return last_status_ = phi::Status::Unsupported;
    }
    if (external_stream != nullptr) {
        last_status_ = phi::BackendWaitExternalStream(backend_, external_stream);
        if (last_status_ != phi::Status::Ok) return last_status_;
    }

    phi::Status status = phi::Status::Ok;
    if (device_mask_ptr == nullptr) {
        status = DispatchOp(phi::NkOp::RestoreState, &restore_params_);
    } else {
        ++reset_params_.ic_episode;
        reset_params_.count = env_count;
        reset_params_.use_env_ids = 0u;
        reset_params_.use_env_mask = 1u;
        reset_params_.external_mask = device_mask_ptr;
        reset_params_.mask_dtype = mask_dtype;
        status = DispatchOp(phi::NkOp::ResetEnvs, &reset_params_);
        reset_params_.use_env_mask = 0u;
        reset_params_.external_mask = nullptr;
        reset_params_.use_env_ids = 1u;
    }
    if (status != phi::Status::Ok) return status;

    if ((flags & kResetFlagApplyDr) != 0u && dr_params != nullptr) {
        phi::ApplyDomainRandomizationParams p = *dr_params;
        if (device_mask_ptr != nullptr) {
            p.selection_mode = static_cast<uint32_t>(phi::EnvSelectionMode::DeviceMask);
            p.external_mask = nullptr;
        } else {
            p.selection_mode = static_cast<uint32_t>(phi::EnvSelectionMode::All);
            p.external_mask = nullptr;
        }
        status = DispatchDomainRandomizationCore(p);
        if (status != phi::Status::Ok) return status;
    }

    if ((flags & kResetFlagRefreshPoses) != 0u) {
        status = RefreshPoses(0u, device_mask_ptr != nullptr);
        if (status != phi::Status::Ok) return status;
    }
    if ((flags & kResetFlagResetSensors) != 0u && device_mask_ptr == nullptr) {
        status = state_sensors_.Reset({});
        if (status != phi::Status::Ok) return status;
    }

    if (external_stream != nullptr) {
        last_status_ = phi::BackendSignalExternalStream(backend_, external_stream);
        if (last_status_ != phi::Status::Ok) return last_status_;
    }
    return last_status_ = phi::Status::Ok;
}

phi::Status World::RefreshPoses(uint32_t selected_env_count, bool use_env_mask) {
    fk_params_.selected_env_count = selected_env_count;
    fk_params_.use_env_mask = use_env_mask ? 1u : 0u;
    if (fk_params_.total_link_count > 0u) {
        const auto status = DispatchOp(phi::NkOp::FkWorldPoses, &fk_params_);
        fk_params_.use_env_mask = 0u;
        if (status != phi::Status::Ok) return status;
    }
    fk_params_.use_env_mask = 0u;
    const auto& capacity = model_.capacities;
    if (capacity.bodies_per_env > 0u) {
        phi::SyncLinkBodyPoseParams params{};
        params.family = phi::kContactFamilyPairDriven;
        params.env_count = capacity.env_count;
        params.links_per_env = capacity.links_per_env;
        params.bodies_per_env = capacity.bodies_per_env;
        params.selected_env_count = selected_env_count;
        params.use_env_mask = use_env_mask ? 1u : 0u;
        const auto status = DispatchOp(phi::NkOp::SyncLinkBodyPose, &params);
        if (status != phi::Status::Ok) return status;
    }
    if (capacity.spatial_tendons_per_env > 0u) {
        phi::EvaluateSpatialTendonsParams tparams{};
        tparams.dt = cfg_.dt;
        tparams.phase = 0u;
        tparams.env_count = capacity.env_count;
        tparams.spatial_tendons_per_env = capacity.spatial_tendons_per_env;
        tparams.tendon_actuators_per_env = capacity.tendon_actuators_per_env;
        tparams.max_dof = capacity.dofs_per_env;
        tparams.articulations_per_env = capacity.articulations_per_env == 0u ? 1u : capacity.articulations_per_env;
        tparams.base_link_count = capacity.links_per_env;
        tparams.bodies_per_env = capacity.bodies_per_env;
        tparams.rows_per_env = capacity.max_rows_per_env;
        return DispatchOp(phi::NkOp::EvaluateSpatialTendons, &tparams);
    }
    return phi::Status::Ok;
}

phi::Status World::DispatchOp(phi::NkOp op, const void* params) {
    if (!ready_ || backend_ == nullptr) {
        return phi::Status::Failed;
    }
    const phi::OpCall call{op, params};
    execution_error_ = {};
    return last_status_ = DispatchChecked(backend_, model_view_, data_view_, call, &execution_error_);
}

phi::Status World::SetGravity(const math::Vec3& gravity) {
    if (!ready_ || !std::isfinite(gravity.x) || !std::isfinite(gravity.y) ||
        !std::isfinite(gravity.z)) return last_status_ = phi::Status::InvalidArgument;
    if (gravity.x == cfg_.gravity[0] && gravity.y == cfg_.gravity[1] &&
        gravity.z == cfg_.gravity[2] &&
        (control_block_.flags & kStepControlFlagPerEnvGravity) == 0u) {
        return last_status_ = phi::Status::Ok;
    }
    StepControlBlock next = control_block_;
    next.gravity[0] = gravity.x;
    next.gravity[1] = gravity.y;
    next.gravity[2] = gravity.z;
    next.flags = (next.flags & ~kStepControlFlagPerEnvGravity) | kStepControlFlagUniformGravity;
    last_status_ = data_.UploadFieldStatus(FieldId::StepControlBlock, &next, sizeof(next));
    if (last_status_ != phi::Status::Ok) return last_status_;
    control_block_ = next;
    cfg_.gravity[0] = gravity.x;
    cfg_.gravity[1] = gravity.y;
    cfg_.gravity[2] = gravity.z;
    state_sensors_.SetGravity(gravity);
    return last_status_ = phi::Status::Ok;
}

phi::Status World::SetVelocityIterations(uint32_t iterations) {
    if (!ready_ || iterations == 0u || iterations > UINT16_MAX)
        return last_status_ = phi::Status::InvalidArgument;
    if (iterations == VelocityIterations()) return last_status_ = phi::Status::Ok;
    StepControlBlock next = control_block_;
    next.vel_iters = iterations;
    next.flags |= kStepControlFlagVelIters;
    const bool widen_trace =
        (telemetry_mask_ & kTelemetrySweeps) != 0u &&
        iterations > model_.capacities.solver_trace_sweeps;
    if (!widen_trace) {
        last_status_ = data_.UploadFieldStatus(FieldId::StepControlBlock, &next, sizeof(next));
        if (last_status_ != phi::Status::Ok) return last_status_;
        control_block_ = next;
        cfg_.vel_iters = static_cast<uint16_t>(iterations);
        cfg_.velocity_iterations_override = true;
        return last_status_ = phi::Status::Ok;
    }
    auto config = cfg_;
    config.vel_iters = static_cast<uint16_t>(iterations);
    config.velocity_iterations_override = true;
    auto saved_cfg = cfg_;
    cfg_ = config;
    std::unique_ptr<Pipeline> candidate;
    last_status_ = Synchronize();
    if (last_status_ != phi::Status::Ok) {
        cfg_ = saved_cfg;
        return last_status_;
    }
    last_status_ = BuildDemanded(Demand(telemetry_mask_), &candidate);
    if (last_status_ != phi::Status::Ok) {
        cfg_ = saved_cfg;
        return last_status_;
    }
    last_status_ = data_.UploadFieldStatus(FieldId::StepControlBlock, &next, sizeof(next));
    if (last_status_ != phi::Status::Ok) {
        cfg_ = saved_cfg;
        return last_status_;
    }
    InstallPipeline(std::move(candidate));
    control_block_ = next;
    return last_status_ = phi::Status::Ok;
}

std::vector<float>* World::LinkParamTemplate(FieldId id) {
    switch (id) {
        case FieldId::LinkInertia: return &model_.articulation.link_inertia_spatial;
        case FieldId::JointDamping: return &model_.articulation.joint_damping;
        case FieldId::JointArmature: return &model_.articulation.joint_armature;
        case FieldId::JointFrictionloss: return &model_.articulation.joint_frictionloss;
        case FieldId::DriveStiffness: return &model_.hold_drives.stiffness;
        case FieldId::DriveDamping: return &model_.hold_drives.damping;
        case FieldId::DriveForceLimit: return &model_.hold_drives.force_limits;
        case FieldId::DriveJointForceLimit: return &model_.hold_drives.joint_force_limits;
        default: return nullptr;
    }
}

phi::Status World::SetLinkParam(FieldId id, uint32_t link_index, const float* value, uint32_t width) {
    const uint32_t links = model_.capacities.links_per_env;
    std::vector<float>* tpl = LinkParamTemplate(id);
    if (!ready_ || tpl == nullptr || value == nullptr || width == 0u || width > 36u ||
        link_index >= links || (size_t(link_index) + 1u) * width > tpl->size())
        return last_status_ = phi::Status::InvalidArgument;
    for (uint32_t k = 0u; k < width; ++k)
        if (!std::isfinite(value[k])) return last_status_ = phi::Status::InvalidArgument;
    if (phi::DeviceSupportsOp(device_, phi::NkOp::BroadcastLinkParam)) {
        phi::BroadcastLinkParamParams bp{};
        bp.field_id = static_cast<uint32_t>(id);
        bp.env_count = EnvCount();
        bp.links_per_env = links;
        bp.link_index = link_index;
        bp.width = width;
        for (uint32_t k = 0u; k < width; ++k) bp.values[k] = value[k];
        last_status_ = DispatchOp(phi::NkOp::BroadcastLinkParam, &bp);
        if (last_status_ != phi::Status::Ok) return last_status_;
        std::copy(value, value + width, tpl->begin() + std::ptrdiff_t(size_t(link_index) * width));
        return last_status_ = phi::Status::Ok;
    }
    const size_t bytes = size_t(width) * sizeof(float);
    size_t base = 0u;
    const bool model_owned = LayoutOf(id).owner == FieldOwner::Model;
    if (model_owned) {
        uint64_t total_bytes = 0u;
        const auto segments = model_.ComputeModelSegments(&total_bytes);
        const auto segment = std::find_if(segments.begin(), segments.end(),
            [id](const Model::Segment& s) { return s.field == id; });
        if (segment == segments.end()) return last_status_ = phi::Status::Unsupported;
        base = segment->offset;
    }
    last_status_ = Synchronize();
    if (last_status_ != phi::Status::Ok) return last_status_;
    for (uint32_t env = 0u; env < EnvCount(); ++env) {
        const size_t offset = (size_t(env) * links + link_index) * bytes;
        last_status_ = model_owned ? phi::BufferUpload(model_.DeviceBuffer(), value, base + offset, bytes)
                                   : data_.UploadFieldStatus(id, value, bytes, offset);
        if (last_status_ != phi::Status::Ok) {
            const auto failure = last_status_;
            Synchronize();
            return last_status_ = failure;
        }
    }
    last_status_ = Synchronize();
    if (last_status_ != phi::Status::Ok) return last_status_;
    std::copy(value, value + width, tpl->begin() + std::ptrdiff_t(size_t(link_index) * width));
    return last_status_ = phi::Status::Ok;
}

phi::Status World::DemandReadout(FieldId id) {
    uint32_t bit = 0u;
    if (IsIntervalStateField(id)) bit = Pipeline::kReadoutIntervalState;
    if (id == FieldId::VbdSolveAudit)
        bit = Pipeline::kReadoutVbdSolveAudit;
    if (id == FieldId::PhysicsStageMetrics)
        bit = Pipeline::kReadoutEnergyLedger | Pipeline::kReadoutPhysicsDiagnostics;
    if (id == FieldId::ContactAuditCounts || id == FieldId::ContactAuditMetrics)
        bit = Pipeline::kReadoutEnergyLedger | Pipeline::kReadoutContactAudit;
    if (id == FieldId::EnergyLedger || id == FieldId::EnergyLedgerStatus ||
        id == FieldId::VbdForceResidualWork || id == FieldId::VbdStep)
        bit = Pipeline::kReadoutEnergyLedger;
    // Every field OpReadoutContactWrench produces (geometry + {Fn,Ft1,Ft2} +
    // owning link + per-link wrench) shares the one readout bit.
    if (id == FieldId::LinkContactWrench || id == FieldId::ContactForce ||
        id == FieldId::ContactPoint || id == FieldId::ContactNormal || id == FieldId::UcontactImpulse ||
        id == FieldId::ContactLink || id == FieldId::ContactSideAKind ||
        id == FieldId::ContactSideBKind || id == FieldId::ContactSideAIndex ||
        id == FieldId::ContactSideBIndex || id == FieldId::ActiveRowIds ||
        id == FieldId::ActiveRowCount || id == FieldId::ContactEndpointKeys ||
        id == FieldId::ContactEndpointCount || id == FieldId::LinkContactBegin ||
        id == FieldId::LinkContactEnd || id == FieldId::ContactIndexScratch) {
        bit = Pipeline::kReadoutContactWrench;
    }
    if (bit == 0u || (readout_demand_ & bit) == bit) {
        return last_status_ = phi::Status::Ok;
    }
    last_status_ = Synchronize();
    if (last_status_ != phi::Status::Ok) return last_status_;
    phi::BufferType* bt = phi::BackendDeviceBufferType(backend_);
    auto& cap = model_.capacities;
    if ((bit & Pipeline::kReadoutIntervalState) != 0u && !cap.interval_state_readout) {
        ModelCapacities demanded = cap;
        demanded.interval_state_readout = true;
        for (uint32_t field = 0u; field < kFieldCount; ++field) {
            const FieldId output = static_cast<FieldId>(field);
            if (!IsIntervalStateField(output) || demanded.ElementCount(output) == 0u) continue;
            last_status_ = data_.AllocateField(bt, output,
                CheckedProduct({demanded.ElementCount(output), uint64_t{LayoutOf(output).elem_size}}));
            if (last_status_ != phi::Status::Ok) return last_status_;
        }
        cap.interval_state_readout = true;
    }
    if ((bit & Pipeline::kReadoutContactWrench) != 0u && !cap.contact_readout) {
        ModelCapacities demanded = cap;
        demanded.contact_readout = true;
        for (FieldId field : {FieldId::ActiveRowIds, FieldId::ActiveRowCount, FieldId::ContactEndpointKeys,
                              FieldId::ContactEndpointCount, FieldId::LinkContactBegin,
                              FieldId::LinkContactEnd, FieldId::ContactIndexScratch, FieldId::UcontactImpulse}) {
            if (demanded.ElementCount(field) == 0u) continue;
            last_status_ = data_.AllocateField(bt, field,
                CheckedProduct({demanded.ElementCount(field), uint64_t{LayoutOf(field).elem_size}}));
            if (last_status_ != phi::Status::Ok) return last_status_;
        }
        cap.contact_readout = true;
    }
    std::unique_ptr<Pipeline> candidate;
    last_status_ = BuildDemanded(Demand(telemetry_mask_) | bit, &candidate);
    if (last_status_ != phi::Status::Ok) return last_status_;
    for (const phi::OpCall& call : candidate->Calls()) {
        if (call.op == phi::NkOp::ReadoutContactWrench) {
            execution_error_ = {};
            last_status_ = DispatchChecked(backend_, model_view_, data_view_, call, &execution_error_);
            if (last_status_ != phi::Status::Ok) return last_status_;
            break;
        }
    }
    InstallPipeline(std::move(candidate));
    readout_demand_ |= bit;
    return last_status_ = phi::Status::Ok;
}

phi::Status World::RebuildPipeline() {
    auto candidate = std::make_unique<Pipeline>();
    auto status = candidate->Build(model_, cfg_, device_, Demand(telemetry_mask_), &state_sensors_);
    if (status != phi::Status::Ok) return last_status_ = status;
    InstallPipeline(std::move(candidate));
    return last_status_ = phi::Status::Ok;
}

uint32_t World::Demand(uint32_t telemetry_mask) const {
    if (telemetry_mask == 0u) return readout_demand_;
    uint32_t demand = readout_demand_ | Pipeline::kReadoutTelemetry;
    if ((telemetry_mask & kTelemetrySweeps) != 0u) demand |= Pipeline::kReadoutTelemetrySweeps;
    if ((telemetry_mask & kTelemetryEnergy) != 0u) demand |= Pipeline::kReadoutEnergyLedger;
    if ((telemetry_mask & kTelemetryVertices) != 0u) demand |= Pipeline::kReadoutVbdSolveAudit;
    return demand;
}

phi::Status World::BuildDemanded(uint32_t demand, std::unique_ptr<Pipeline>* out) {
    phi::BufferType* bt = phi::BackendDeviceBufferType(backend_);
    auto& cap = model_.capacities;
    if ((demand & Pipeline::kReadoutEnergyLedger) != 0u && !cap.energy_readout) {
        ModelCapacities demanded = cap;
        demanded.energy_readout = true;
        const auto allocate = [&](FieldId field) {
            const uint64_t count = demanded.ElementCount(field);
            return count == 0u ? phi::Status::Ok : data_.AllocateField(bt, field,
                CheckedProduct({count, uint64_t{LayoutOf(field).elem_size}}));
        };
        for (FieldId field : kEnergyMpmParticleFields) {
            const auto status = allocate(field);
            if (status != phi::Status::Ok) return status;
        }
        for (FieldId field : kEnergyMpmGridFields) {
            const auto status = allocate(field);
            if (status != phi::Status::Ok) return status;
        }
        for (FieldId field : kEnergyArticulationFields) {
            const auto status = allocate(field);
            if (status != phi::Status::Ok) return status;
        }
        for (FieldId field : kEnergyLoadFields) {
            const auto status = allocate(field);
            if (status != phi::Status::Ok) return status;
        }
        for (FieldId field : kEnergyRowFields) {
            const auto status = allocate(field);
            if (status != phi::Status::Ok) return status;
        }
        cap.energy_readout = true;
    }
    auto candidate = std::make_unique<Pipeline>();
    auto status = candidate->Build(model_, cfg_, device_, demand, &state_sensors_);
    if (status != phi::Status::Ok) return status;
    // Solve measurements demanded later widen the solver scratch.
    uint64_t solve_words = 0u;
    uint32_t trace_sweeps = 0u;
    bool measure_response = false;
    for (const phi::OpCall& call : candidate->Calls())
        if (call.op == phi::NkOp::BlockDescentSolve) {
            const auto* solve = static_cast<const phi::BlockDescentSolveParams*>(call.params);
            solve_words = std::max(solve_words, phi::BlockDescentScratchWords(*solve));
            measure_response |= solve->measure_contact_residual != 0u;
            if ((solve->telemetry & kTelemetrySweeps) != 0u) trace_sweeps = std::max(trace_sweeps, solve->iterations);
        }
    if (measure_response && !cap.contact_response) {
        ModelCapacities demanded = cap;
        demanded.contact_response = true;
        status = data_.AllocateField(bt, FieldId::RowContactResponse,
            CheckedProduct({demanded.ElementCount(FieldId::RowContactResponse),
                            uint64_t{LayoutOf(FieldId::RowContactResponse).elem_size}}));
        if (status != phi::Status::Ok) return status;
        cap.contact_response = true;
    }
    // Widened scratch or sweep trace changes the solve parameters, so the pipeline builds again.
    const bool widen_trace = trace_sweeps > cap.solver_trace_sweeps;
    const bool widen_scratch = solve_words > cap.block_descent_scratch_words;
    if (widen_trace) {
        ModelCapacities demanded = cap;
        demanded.solver_trace_sweeps = trace_sweeps;
        for (const FieldId field : {FieldId::SolverSweepTrace, FieldId::SolverWorkTrace, FieldId::SolverDenseMotionTrace}) {
            status = data_.AllocateField(bt, field,
                CheckedProduct({demanded.ElementCount(field), uint64_t{LayoutOf(field).elem_size}}));
            if (status != phi::Status::Ok) return status;
        }
        cap.solver_trace_sweeps = trace_sweeps;
    }
    if (widen_scratch) {
        status = data_.AllocateField(bt, FieldId::BlockDescentScratch, solve_words * sizeof(uint32_t));
        if (status != phi::Status::Ok) return status;
        cap.block_descent_scratch_words = solve_words;
    }
    if (widen_trace || widen_scratch) {
        status = candidate->Build(model_, cfg_, device_, demand, &state_sensors_);
        if (status != phi::Status::Ok) return status;
    }
    data_.FillView(&data_view_);
    *out = std::move(candidate);
    return phi::Status::Ok;
}

void World::InstallPipeline(std::unique_ptr<Pipeline> candidate) {
    if (plan_ != nullptr && backend_ != nullptr) {
        phi::BackendPlanFree(backend_, plan_);
        plan_ = nullptr;
    }
    plan_attempted_ = false;
    graph_error_ = {};
    pipeline_ = std::move(candidate);
}

phi::Status World::SetTelemetry(uint32_t mask, float alert_velocity) {
    if (!ready_ || !(alert_velocity >= 0.0f)) return last_status_ = phi::Status::InvalidArgument;
    last_status_ = Synchronize();
    if (last_status_ != phi::Status::Ok) return last_status_;
    if (mask != 0u) {
        const uint64_t words = kTelemetryHeaderWords + uint64_t{kTelemetryRecords} * kTelemetryRecordWords;
        last_status_ = data_.AllocateField(phi::BackendDeviceBufferType(backend_), FieldId::Telemetry,
                                           words * sizeof(uint32_t));
        if (last_status_ != phi::Status::Ok) return last_status_;
        TelemetryHeader header{};
        header.capacity = kTelemetryRecords;
        header.alert_velocity = alert_velocity;
        last_status_ = data_.UploadFieldStatus(FieldId::Telemetry, &header, sizeof(header), 0u);
        if (last_status_ != phi::Status::Ok) return last_status_;
        telemetry_read_ = 0u;
    }
    std::unique_ptr<Pipeline> candidate;
    last_status_ = BuildDemanded(Demand(mask), &candidate);
    if (last_status_ != phi::Status::Ok) return last_status_;
    InstallPipeline(std::move(candidate));
    telemetry_mask_ = mask;
    return last_status_;
}

phi::Status World::ReadTelemetry(std::vector<TelemetryRecord>* out, uint32_t capacity, uint32_t* dropped) {
    out->clear();
    *dropped = 0u;
    if (data_view_.telemetry == nullptr) return last_status_ = phi::Status::Unsupported;
    last_status_ = Synchronize();
    if (last_status_ != phi::Status::Ok) return last_status_;
    TelemetryHeader header{};
    last_status_ = data_.DownloadFieldStatus(FieldId::Telemetry, &header, sizeof(header), 0u);
    if (last_status_ != phi::Status::Ok) return last_status_;
    uint32_t first = telemetry_read_;
    if (header.head - first > header.capacity) {
        *dropped = header.head - first - header.capacity;
        first = header.head - header.capacity;
    }
    out->resize(std::min(header.head - first, capacity));
    for (uint32_t done = 0u; done < out->size();) {
        const uint32_t slot = (first + done) % header.capacity;
        const uint32_t run = std::min(static_cast<uint32_t>(out->size()) - done, header.capacity - slot);
        last_status_ = data_.DownloadFieldStatus(FieldId::Telemetry, out->data() + done,
            uint64_t{run} * sizeof(TelemetryRecord), sizeof(TelemetryHeader) + uint64_t{slot} * sizeof(TelemetryRecord));
        if (last_status_ != phi::Status::Ok) return last_status_;
        done += run;
    }
    telemetry_read_ = first + static_cast<uint32_t>(out->size());
    return last_status_;
}

phi::Status World::ReadTelemetryVertices(std::vector<float>* out) {
    if ((telemetry_mask_ & kTelemetryVertices) == 0u) return last_status_ = phi::Status::Unsupported;
    const auto& cap = model_.capacities;
    const uint64_t slots = cap.ElementCount(FieldId::VbdSolveAudit);
    std::vector<float> audit(slots * kVbdSolveAuditColumnCount);
    last_status_ = Synchronize();
    if (last_status_ != phi::Status::Ok) return last_status_;
    last_status_ = data_.DownloadFieldStatus(FieldId::VbdSolveAudit, audit.data(), audit.size() * sizeof(float), 0u);
    if (last_status_ != phi::Status::Ok) return last_status_;
    out->assign(slots == 0u ? 0u : slots / cap.vbd_vertices_per_env * cap.particles_per_env, 0.0f);
    const auto x = static_cast<uint32_t>(VbdSolveAuditColumn::NewtonCorrectionX);
    for (uint64_t slot = 0u; slot < slots; ++slot) {
        const float* correction = audit.data() + slot * kVbdSolveAuditColumnCount + x;
        const uint64_t env = slot / cap.vbd_vertices_per_env;
        const uint64_t particle = env * cap.particles_per_env + cap.vbd_particle_begin + slot % cap.vbd_vertices_per_env;
        (*out)[particle] = std::max({std::fabs(correction[0]), std::fabs(correction[1]), std::fabs(correction[2])});
    }
    return last_status_;
}

phi::Status World::AttachStateSensor(const sensor::StateSensorDesc& desc, uint32_t* id) {
    if (!ready_ || !id) return phi::Status::InvalidArgument;
    for (const auto op : {phi::NkOp::ReadoutMotion, phi::NkOp::SampleStateSensor, phi::NkOp::AdvanceSensorTime})
        if (!phi::DeviceSupportsOp(device_, op)) return phi::Status::Unsupported;
    if ((desc.kind == sensor::StateSensorKind::ContactWrench || desc.kind == sensor::StateSensorKind::ForceTorque) &&
        !phi::DeviceSupportsOp(device_, phi::NkOp::ReadoutSensorWrenches)) return phi::Status::Unsupported;
    if (sensor::IsContactRegionSensor(desc.kind) && !phi::DeviceSupportsOp(device_, phi::NkOp::ReadoutContactRegion))
        return phi::Status::Unsupported;
    auto status = Synchronize();
    if (status != phi::Status::Ok) return status;
    uint32_t added = ~0u;
    status = state_sensors_.Add(model_, desc, &added);
    if (status != phi::Status::Ok) return status;
    try { status = RebuildPipeline();
    } catch (...) { state_sensors_.RemoveLast(added); throw; }
    if (status == phi::Status::Ok) *id = added;
    else state_sensors_.RemoveLast(added);
    return status;
}

phi::Status World::ConfigureStateSensorError(uint32_t id, uint32_t channel, const sensor::ObservationConfig& config) {
    auto status = Synchronize();
    if (status != phi::Status::Ok) return status;
    status = state_sensors_.ConfigureError(id, channel, config);
    return status == phi::Status::Ok ? RebuildPipeline() : status;
}

phi::Status World::RestoreStateSensors(const sensor::StateSensorBankSnapshot& snapshot) {
    auto status = state_sensors_.Restore(snapshot);
    return status == phi::Status::Ok ? RebuildPipeline() : status;
}

void* World::FieldPtr(FieldId id) const {
    if (!ready_) {
        return nullptr;
    }
    // Readout outputs are produced on demand: the first request turns the op on.
    if (const_cast<World*>(this)->DemandReadout(id) != phi::Status::Ok) return nullptr;
    const FieldLayout& lay = LayoutOf(id);
    if (lay.owner == FieldOwner::Model) {
        // Resolve from the model device buffer via its segment table.
        uint64_t total = 0;
        const std::vector<Model::Segment> segs = model_.ComputeModelSegments(&total);
        phi::Buffer* buf = model_.DeviceBuffer();
        if (buf == nullptr) {
            return nullptr;
        }
        for (const Model::Segment& s : segs) {
            if (s.field == id) {
                return static_cast<uint8_t*>(phi::BufferBase(buf)) + s.offset;
            }
        }
        return nullptr;
    }
    return data_.Ptr(id);
}

} // namespace nuka::nk
