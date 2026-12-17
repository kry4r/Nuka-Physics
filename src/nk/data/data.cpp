// ---------------------------------------------------------------------------
// nk::Data implementation (plan §3.3).
// ---------------------------------------------------------------------------

#include "nk/data/data.hpp"

#include "nk/model/model.hpp"   // ModelCapacities

#include <algorithm>

namespace nuka::nk {

namespace {

// Bind one data-owned field's device pointer into the DataView by FieldId. The
// switch is exhaustive over the data-owned fields; a model-owned id falls to the
// default (those are ModelView members, not here).
void BindDataPointer(phi::DataView& v, FieldId id, void* p) {
    switch (id) {
        case FieldId::IntervalStateDt: v.interval_state_dt = static_cast<float*>(p); break;
        case FieldId::IntervalParticlePos: v.interval_particle_pos = static_cast<math::Vec3*>(p); break;
        case FieldId::IntervalParticleVel: v.interval_particle_vel = static_cast<math::Vec3*>(p); break;
        case FieldId::IntervalParticleF: v.interval_particle_F = static_cast<float*>(p); break;
        case FieldId::IntervalParticleC: v.interval_particle_C = static_cast<float*>(p); break;
        case FieldId::IntervalParticlePlasticF: v.interval_particle_plastic_F = static_cast<float*>(p); break;
        case FieldId::IntervalParticlePlastic: v.interval_particle_plastic = static_cast<float*>(p); break;
        case FieldId::IntervalBodyPose: v.interval_body_pose = static_cast<math::Transform*>(p); break;
        case FieldId::IntervalBodyLinearVelocity: v.interval_body_linear_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::IntervalBodyAngularVelocity: v.interval_body_angular_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::IntervalQ: v.interval_q = static_cast<float*>(p); break;
        case FieldId::IntervalQdot: v.interval_qdot = static_cast<float*>(p); break;
        case FieldId::IntervalJointRotation: v.interval_joint_rotation = static_cast<math::Quat*>(p); break;
        case FieldId::IntervalJointAngularVelocity: v.interval_joint_angular_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::IntervalLinkVelocity: v.interval_link_velocity = static_cast<Spatial6*>(p); break;
        case FieldId::IntervalBasePose: v.interval_base_pose = static_cast<math::Transform*>(p); break;
        case FieldId::EnergyLedger: v.energy_ledger = static_cast<float*>(p); break;
        case FieldId::EnergyLedgerSum: v.energy_ledger_sum = static_cast<double*>(p); break;
        case FieldId::EnergyLedgerStatus: v.energy_ledger_status = static_cast<uint32_t*>(p); break;
        case FieldId::PhysicsStageMetrics: v.physics_stage_metrics = static_cast<float*>(p); break;
        case FieldId::ContactAuditCounts: v.contact_audit_counts = static_cast<uint32_t*>(p); break;
        case FieldId::ContactAuditMetrics: v.contact_audit_metrics = static_cast<uint64_t*>(p); break;
        case FieldId::VbdForceResidualWork: v.vbd_force_residual_work = static_cast<float*>(p); break;
        case FieldId::EnergyParticleStart: v.energy_particle_start = static_cast<math::Vec3*>(p); break;
        case FieldId::EnergyAeroImpulse: v.energy_aero_impulse = static_cast<math::Vec3*>(p); break;
        case FieldId::EnergyKinematicContactImpulse: v.energy_kinematic_contact_impulse = static_cast<math::Vec3*>(p); break;
        case FieldId::EnergyLinkStartQ: v.energy_link_start_q = static_cast<float*>(p); break;
        case FieldId::EnergyLinkStartQdot: v.energy_link_start_qdot = static_cast<float*>(p); break;
        case FieldId::EnergyJointStartAngularVelocity: v.energy_joint_start_angular_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::EnergyLinkPose: v.energy_link_pose = static_cast<math::Transform*>(p); break;
        case FieldId::EnergyLinkUnprojectedPose: v.energy_link_unprojected_pose = static_cast<math::Transform*>(p); break;
        case FieldId::EnergyLinkVelocity: v.energy_link_velocity = static_cast<Spatial6*>(p); break;
        case FieldId::EnergyBodyWrench: v.energy_body_wrench = static_cast<Spatial6*>(p); break;
        case FieldId::EnergyBodyStartVelocity: v.energy_body_start_velocity = static_cast<Spatial6*>(p); break;
        case FieldId::EnergyLinkWrench: v.energy_link_wrench = static_cast<Spatial6*>(p); break;
        case FieldId::EnergyLinkStartVelocity: v.energy_link_start_velocity = static_cast<Spatial6*>(p); break;
        case FieldId::EnergyMpmStartF: v.energy_mpm_start_F = static_cast<float*>(p); break;
        case FieldId::EnergyMpmStartPlasticF: v.energy_mpm_start_plastic_F = static_cast<float*>(p); break;
        case FieldId::EnergyMpmStartPlastic: v.energy_mpm_start_plastic = static_cast<float*>(p); break;
        case FieldId::EnergyGridEntryMomentum: v.energy_grid_entry_momentum = static_cast<double*>(p); break;
        case FieldId::EnergyGridEntryMass: v.energy_grid_entry_mass = static_cast<double*>(p); break;
        case FieldId::EnergyGridStressImpulse: v.energy_grid_stress_impulse = static_cast<double*>(p); break;
        case FieldId::EnergyGridViscousImpulse: v.energy_grid_viscous_impulse = static_cast<double*>(p); break;
        case FieldId::EnergyGridFreeVelocity: v.energy_grid_free_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::EnergyGridPrescribed: v.energy_grid_prescribed = static_cast<uint32_t*>(p); break;
        case FieldId::EnergyBaseStartPose: v.energy_base_start_pose = static_cast<math::Transform*>(p); break;
        case FieldId::EnergyLinkStartRotation: v.energy_link_start_rotation = static_cast<math::Quat*>(p); break;
        case FieldId::EnergyLinkUnprojectedVelocity: v.energy_link_unprojected_velocity = static_cast<Spatial6*>(p); break;
        case FieldId::ParticleSurfaceNodes: v.particle_surface_nodes = static_cast<collision::MeshBvhNode*>(p); break;
        case FieldId::ParticleSurfaceEdgeNodes: v.particle_surface_edge_nodes = static_cast<collision::MeshBvhNode*>(p); break;
        case FieldId::ParticleSurfaceMaxSpeed: v.particle_surface_max_speed = static_cast<float*>(p); break;
        case FieldId::DatSurfaceMotion: v.dat_surface_motion = static_cast<float*>(p); break;
        case FieldId::PointEndpointRanges: v.point_endpoint_ranges = static_cast<PointEndpointRange*>(p); break;
        case FieldId::PointEndpointTerms: v.point_endpoint_terms = static_cast<PointEndpointTerm*>(p); break;
        case FieldId::Q:                   v.q = static_cast<float*>(p); break;
        case FieldId::Qdot:                v.qdot = static_cast<float*>(p); break;
        case FieldId::LinkPose:            v.link_pose = static_cast<math::Transform*>(p); break;
        case FieldId::BasePose:            v.base_pose = static_cast<math::Transform*>(p); break;
        case FieldId::BodyPose:            v.body_pose = static_cast<math::Transform*>(p); break;
        case FieldId::BodyInvMass:         v.body_inv_mass = static_cast<float*>(p); break;
        case FieldId::ContactCount:        v.contact_count = static_cast<uint32_t*>(p); break;
        case FieldId::Lambda:              v.lambda = static_cast<float*>(p); break;
        case FieldId::ArticulationBias: v.articulation_bias = static_cast<float*>(p); break;
        case FieldId::MFactor:                v.m_factor = static_cast<float*>(p); break;
        case FieldId::MReduced:            v.m_reduced = static_cast<float*>(p); break;
        case FieldId::MimicRootDof:        v.mimic_root_dof = static_cast<uint32_t*>(p); break;
        case FieldId::MimicRootScale:      v.mimic_root_scale = static_cast<float*>(p); break;
        case FieldId::ParticlePos:         v.particle_pos = static_cast<math::Vec3*>(p); break;
        case FieldId::MatBuckets:          v.mat_buckets = static_cast<float*>(p); break;
        case FieldId::MatIndex:            v.mat_index = static_cast<uint32_t*>(p); break;
        case FieldId::LinkContactWrench:   v.link_contact_wrench = static_cast<Spatial6*>(p); break;
        case FieldId::Qddot:               v.qddot = static_cast<float*>(p); break;
        case FieldId::Tau:                 v.tau = static_cast<float*>(p); break;
        case FieldId::LinkVelocity:        v.link_velocity = static_cast<Spatial6*>(p); break;
        case FieldId::JointRotation:       v.joint_rotation = static_cast<math::Quat*>(p); break;
        case FieldId::JointAngularVelocity: v.joint_angular_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::LinkAcceleration:    v.link_acceleration = static_cast<Spatial6*>(p); break;
        case FieldId::LinkVelocityBias:    v.link_velocity_bias = static_cast<Spatial6*>(p); break;
        case FieldId::LinkXup:             v.link_xup = static_cast<Mat36*>(p); break;
        case FieldId::LinkBiasForce:       v.link_bias_force = static_cast<Spatial6*>(p); break;
        case FieldId::JointMotionSubspace: v.joint_motion_subspace = static_cast<Spatial6*>(p); break;
        case FieldId::VelocityTarget: v.velocity_target = static_cast<float*>(p); break;
        case FieldId::AccelerationTarget: v.acceleration_target = static_cast<float*>(p); break;
        case FieldId::ActuatorNoloadSpeed: v.actuator_noload_speed = static_cast<float*>(p); break;
        case FieldId::TaskNullspaceStiffness: v.task_nullspace_stiffness = static_cast<float*>(p); break;
        case FieldId::TaskNullspaceDamping: v.task_nullspace_damping = static_cast<float*>(p); break;
        case FieldId::DriveCommand: v.drive_command = static_cast<float*>(p); break;
        case FieldId::DriveDissipation: v.drive_dissipation = static_cast<float*>(p); break;
        case FieldId::DriveLower: v.drive_lower = static_cast<float*>(p); break;
        case FieldId::DriveUpper: v.drive_upper = static_cast<float*>(p); break;
        case FieldId::ControlMass: v.control_mass = static_cast<float*>(p); break;
        case FieldId::ControlFactor: v.control_factor = static_cast<float*>(p); break;
        case FieldId::ControlJacobian: v.control_jacobian = static_cast<float*>(p); break;
        case FieldId::ControlResponse: v.control_response = static_cast<float*>(p); break;
        case FieldId::ControlTaskMap: v.control_task_map = static_cast<float*>(p); break;
        case FieldId::DriveTarget:         v.drive_target = static_cast<float*>(p); break;
        case FieldId::DriveStiffness:      v.drive_stiffness = static_cast<float*>(p); break;
        case FieldId::DriveDamping:        v.drive_damping = static_cast<float*>(p); break;
        case FieldId::DriveForceLimit:     v.drive_force_limit = static_cast<float*>(p); break;
        case FieldId::DriveJointForceLimit: v.drive_joint_force_limit = static_cast<float*>(p); break;
        case FieldId::BodyGravityCompensation: v.body_gravity_compensation = static_cast<float*>(p); break;
        case FieldId::JointGravityForce: v.joint_gravity_force = static_cast<float*>(p); break;
        case FieldId::SnapshotQ:           v.snapshot_q = static_cast<float*>(p); break;
        case FieldId::SnapshotQdot:        v.snapshot_qdot = static_cast<float*>(p); break;
        case FieldId::SnapshotLinkVelocity:v.snapshot_link_velocity = static_cast<Spatial6*>(p); break;
        case FieldId::SnapshotJointRotation: v.snapshot_joint_rotation = static_cast<math::Quat*>(p); break;
        case FieldId::SnapshotJointAngularVelocity: v.snapshot_joint_angular_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::SnapshotBasePose:    v.snapshot_base_pose = static_cast<math::Transform*>(p); break;
        case FieldId::SnapshotBodyPose:    v.snapshot_body_pose = static_cast<math::Transform*>(p); break;
        case FieldId::SnapshotBodyLinearVelocity:  v.snapshot_body_linear_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::SnapshotBodyAngularVelocity: v.snapshot_body_angular_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::ResetEnvIds:         v.reset_env_ids = static_cast<uint32_t*>(p); break;
        case FieldId::BodyLinearVelocity:  v.body_linear_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::BodyAngularVelocity: v.body_angular_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::BodyForce:           v.body_force = static_cast<math::Vec3*>(p); break;
        case FieldId::BodyTorque:          v.body_torque = static_cast<math::Vec3*>(p); break;
        case FieldId::LinkWrench:          v.link_wrench = static_cast<Spatial6*>(p); break;
        case FieldId::BodyGyroResidual:    v.body_gyro_residual = static_cast<float*>(p); break;
        case FieldId::BodyGyroIterations:  v.body_gyro_iterations = static_cast<uint32_t*>(p); break;
        case FieldId::BodyGyroStatus:      v.body_gyro_status = static_cast<uint32_t*>(p); break;
        case FieldId::AeroTriImpulse:      v.aero_tri_impulse = static_cast<math::Vec3*>(p); break;
        case FieldId::BodyInvInertia:      v.body_inv_inertia = static_cast<math::Vec3*>(p); break;
        case FieldId::BodyInertialFrame:   v.body_inertial_frame = static_cast<math::Transform*>(p); break;
        case FieldId::BodyWorldInvInertia: v.body_world_inv_inertia = static_cast<math::SymmetricMat3*>(p); break;
        case FieldId::BodyAabbLo:          v.body_aabb_lo = static_cast<math::Vec3*>(p); break;
        case FieldId::BodyAabbHi:          v.body_aabb_hi = static_cast<math::Vec3*>(p); break;
        case FieldId::PairCount:           v.pair_count = static_cast<uint32_t*>(p); break;
        case FieldId::CandidatePairs:      v.candidate_pairs = static_cast<uint32_t*>(p); break;
        // M5 LBVH broadphase scratch (review fix: these were MISSING — the
        // LbvhBuild/LbvhQueryPairs ops read them from the DataView and would
        // have dereferenced null device pointers on the pair-driven path).
        case FieldId::LbvhNodes:           v.lbvh_nodes = static_cast<float*>(p); break;
        case FieldId::LbvhMorton:          v.lbvh_morton = static_cast<uint32_t*>(p); break;
        case FieldId::LbvhIndex:           v.lbvh_index = static_cast<uint32_t*>(p); break;
        case FieldId::LbvhVisit:           v.lbvh_visit = static_cast<uint32_t*>(p); break;
        case FieldId::LbvhSortkey:         v.lbvh_sortkey = static_cast<uint64_t*>(p); break;
        case FieldId::ContactLink:         v.contact_link = static_cast<uint32_t*>(p); break;
        case FieldId::ContactPoint:        v.contact_point = static_cast<math::Vec3*>(p); break;
        case FieldId::ContactNormal:       v.contact_normal = static_cast<math::Vec3*>(p); break;
        case FieldId::ContactDepth:        v.contact_depth = static_cast<float*>(p); break;
        case FieldId::ContactTangent1:     v.contact_tangent1 = static_cast<math::Vec3*>(p); break;
        case FieldId::ContactTangent2:     v.contact_tangent2 = static_cast<math::Vec3*>(p); break;
        case FieldId::ContactMaterial:     v.contact_material = static_cast<uint64_t*>(p); break;
        case FieldId::ContactForce:        v.contact_force = static_cast<float*>(p); break;
        case FieldId::ContactSideAKind:    v.contact_side_a_kind = static_cast<uint32_t*>(p); break;
        case FieldId::ContactSideBKind:    v.contact_side_b_kind = static_cast<uint32_t*>(p); break;
        case FieldId::ContactSideAIndex:   v.contact_side_a_index = static_cast<uint32_t*>(p); break;
        case FieldId::ContactSideBIndex:   v.contact_side_b_index = static_cast<uint32_t*>(p); break;
        case FieldId::UcontactRowRange:    v.ucontact_row_range = static_cast<uint32_t*>(p); break;
        case FieldId::UcontactCount:       v.ucontact_count = static_cast<uint32_t*>(p); break;
        case FieldId::UcontactPoint:       v.ucontact_point = static_cast<math::Vec3*>(p); break;
        case FieldId::UcontactImpulse:     v.ucontact_impulse = static_cast<math::Vec3*>(p); break;
        case FieldId::UcontactWitnessA:    v.ucontact_witness_a = static_cast<math::Vec3*>(p); break;
        case FieldId::UcontactWitnessB:    v.ucontact_witness_b = static_cast<math::Vec3*>(p); break;
        case FieldId::UcontactNormal:      v.ucontact_normal = static_cast<math::Vec3*>(p); break;
        case FieldId::UcontactDepth:       v.ucontact_depth = static_cast<float*>(p); break;
        // C1 (general contact pipeline Phase 0): per-slot collidable-id + gen
        // fields on the unified contact buffer (INERT in Phase 0; stamped by C2).
        case FieldId::UcontactA:           v.ucontact_a = static_cast<uint32_t*>(p); break;
        case FieldId::UcontactB:           v.ucontact_b = static_cast<uint32_t*>(p); break;
        case FieldId::UcontactGen:         v.ucontact_gen = static_cast<uint32_t*>(p); break;
        case FieldId::UcontactIdPair:      v.ucontact_id_pair = static_cast<uint64_t*>(p); break;
        case FieldId::UcontactIdFeature:   v.ucontact_id_feature = static_cast<uint64_t*>(p); break;
        case FieldId::ContactCachePair:    v.contact_cache_pair = static_cast<uint64_t*>(p); break;
        case FieldId::ContactCacheFeature: v.contact_cache_feature = static_cast<uint64_t*>(p); break;
        case FieldId::ContactCacheLambda: v.contact_cache_lambda = static_cast<float*>(p); break;
        case FieldId::ContactCacheNormal: v.contact_cache_normal = static_cast<math::Vec3*>(p); break;
        case FieldId::ContactCacheMaterial: v.contact_cache_material = static_cast<uint64_t*>(p); break;
        case FieldId::ContactCacheAge:     v.contact_cache_age = static_cast<uint32_t*>(p); break;
        case FieldId::ContactCacheSnapshotPair: v.contact_cache_snapshot_pair = static_cast<uint64_t*>(p); break;
        case FieldId::ContactCacheSnapshotFeature: v.contact_cache_snapshot_feature = static_cast<uint64_t*>(p); break;
        case FieldId::ContactCacheSnapshotLambda: v.contact_cache_snapshot_lambda = static_cast<float*>(p); break;
        case FieldId::ContactCacheSnapshotNormal: v.contact_cache_snapshot_normal = static_cast<math::Vec3*>(p); break;
        case FieldId::ContactCacheSnapshotMaterial: v.contact_cache_snapshot_material = static_cast<uint64_t*>(p); break;
        case FieldId::ContactCacheSnapshotAge: v.contact_cache_snapshot_age = static_cast<uint32_t*>(p); break;
        case FieldId::ContactCacheCurrentOwner: v.contact_cache_current_owner = static_cast<uint32_t*>(p); break;
        case FieldId::ContactCacheOldKeep: v.contact_cache_old_keep = static_cast<uint32_t*>(p); break;
        // Per-slot side-kind tag for each ucontact_a/ucontact_b index (a body-local
        // collidable row vs a global particle id); the assembly resolves the side
        // by this tag before the shape_table body-row lookup.
        case FieldId::UcontactAKind:       v.ucontact_a_kind = static_cast<uint32_t*>(p); break;
        case FieldId::UcontactBKind:       v.ucontact_b_kind = static_cast<uint32_t*>(p); break;
        case FieldId::RowCount:            v.row_count = static_cast<uint32_t*>(p); break;
        case FieldId::Urows:               v.urows = static_cast<float*>(p); break;
        case FieldId::RowContactResponse:  v.row_contact_response = static_cast<math::SymmetricMat3*>(p); break;
        case FieldId::ChainJacobian:       v.chain_jacobian = static_cast<float*>(p); break;
        case FieldId::RowReferenceVelocityGain: v.row_reference_velocity_gain = static_cast<float*>(p); break;
        case FieldId::RowInvweight:        v.row_invweight = static_cast<float*>(p); break;
        case FieldId::RowCompliantStorage: v.row_compliant_storage = static_cast<float*>(p); break;
        case FieldId::EnergyRowTerms: v.energy_row_terms = static_cast<float*>(p); break;
        case FieldId::EnergySplitForward: v.energy_split_forward = static_cast<float*>(p); break;
        case FieldId::EnergySplitMatrix: v.energy_split_matrix = static_cast<double*>(p); break;
        case FieldId::RowCjLink:           v.row_cj_link = static_cast<uint32_t*>(p); break;
        case FieldId::RowCjPoint:          v.row_cj_point = static_cast<math::Vec3*>(p); break;
        // S2 (general contact pipeline Phase 1B): the second per-side arm fields.
        case FieldId::ChainJacobianB:      v.chain_jacobian_b = static_cast<float*>(p); break;
        case FieldId::RowCjLinkB:          v.row_cj_link_b = static_cast<uint32_t*>(p); break;
        case FieldId::RowCjPointB:         v.row_cj_point_b = static_cast<math::Vec3*>(p); break;
        // PairDriven block-island GLOBAL order/segment scratch (3 u32 per row slot:
        // rows_per_env order + 2*rows_per_env segments per env, disjoint per env).
        case FieldId::QdotFlat:            v.qdot_flat = static_cast<float*>(p); break;
        case FieldId::StepQdotFlat:        v.step_qdot_flat = static_cast<float*>(p); break;
        case FieldId::StepBodyLinearVelocity: v.step_body_linear_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::StepBodyAngularVelocity: v.step_body_angular_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::StepParticleVelocity: v.step_particle_velocity = static_cast<math::Vec3*>(p); break;
        // Split-impulse position pass: SEPARATE pseudo-velocity accumulators (never
        // the persisted velocity). Written by the gated position sweep, read by
        // IntegratePosition as (real+pseudo)*dt. Zero on the pos_iters==0 path.
        case FieldId::RowPenetration:      v.row_penetration = static_cast<float*>(p); break;
        case FieldId::QdotPseudo:          v.qdot_pseudo = static_cast<float*>(p); break;
        case FieldId::LinkVelocityPseudo:  v.link_velocity_pseudo = static_cast<Spatial6*>(p); break;
        case FieldId::QdotPseudoFlat:      v.qdot_pseudo_flat = static_cast<float*>(p); break;
        case FieldId::BodyPseudoLinearVelocity:  v.body_pseudo_linear_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::BodyPseudoAngularVelocity: v.body_pseudo_angular_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::ParticlePseudoVel:   v.particle_pseudo_vel = static_cast<math::Vec3*>(p); break;
        case FieldId::RowPseudoLambda:     v.row_pseudo_lambda = static_cast<float*>(p); break;
        // L1-c: FieldId::TableEnabled (v.table_enabled) was DELETED with the field.
        case FieldId::M:                   v.m = static_cast<float*>(p); break;
        case FieldId::LinkCompositeInertia:v.link_composite_inertia = static_cast<Mat36*>(p); break;
        case FieldId::ParticlePrevPos:     v.particle_prev_pos = static_cast<math::Vec3*>(p); break;
        case FieldId::ParticleVel:         v.particle_vel = static_cast<math::Vec3*>(p); break;
        case FieldId::ParticleInvMass:     v.particle_inv_mass = static_cast<float*>(p); break;
        case FieldId::ParticleKinematicTarget: v.particle_kinematic_target = static_cast<math::Vec3*>(p); break;
        case FieldId::OgcContactCount: v.ogc_contact_count = static_cast<uint32_t*>(p); break;
        case FieldId::MeshOgcPairCount: v.mesh_ogc_pair_count = static_cast<uint32_t*>(p); break;
        case FieldId::MeshSdfPairCount: v.mesh_sdf_pair_count = static_cast<uint32_t*>(p); break;
        case FieldId::OgcSourceOffsets: v.ogc_source_offsets = static_cast<uint64_t*>(p); break;
        case FieldId::DatParticleBeta: v.dat_particle_beta = static_cast<float*>(p); break;
        case FieldId::DatBodyBeta: v.dat_body_beta = static_cast<uint32_t*>(p); break;
        case FieldId::DatArticBeta: v.dat_artic_beta = static_cast<uint32_t*>(p); break;
        case FieldId::DatParticleParent: v.dat_particle_parent = static_cast<uint32_t*>(p); break;
        case FieldId::DatBodyParent: v.dat_body_parent = static_cast<uint32_t*>(p); break;
        case FieldId::DatArticParent: v.dat_artic_parent = static_cast<uint32_t*>(p); break;
        case FieldId::DatArticWitness: v.dat_artic_witness = static_cast<uint64_t*>(p); break;
        case FieldId::DatPrevQ: v.dat_prev_q = static_cast<float*>(p); break;
        case FieldId::DatPrevJointRotation: v.dat_prev_joint_rotation = static_cast<math::Quat*>(p); break;
        case FieldId::DatPrevBasePose: v.dat_prev_base_pose = static_cast<math::Transform*>(p); break;
        case FieldId::DatPrevBodyPose: v.dat_prev_body_pose = static_cast<math::Transform*>(p); break;
        case FieldId::DatBodySpeed: v.dat_body_speed = static_cast<float*>(p); break;
        case FieldId::DatBodyQueryRadius: v.dat_body_query_radius = static_cast<float*>(p); break;
        case FieldId::DatBodyMotion: v.dat_body_motion = static_cast<float*>(p); break;
        case FieldId::DatJointMotion: v.dat_joint_motion = static_cast<float*>(p); break;
        case FieldId::DatJointRate: v.dat_joint_rate = static_cast<float*>(p); break;
        case FieldId::DatPairKind: v.dat_pair_kind = static_cast<uint32_t*>(p); break;
        case FieldId::DatPairOwnerA: v.dat_pair_owner_a = static_cast<uint32_t*>(p); break;
        case FieldId::DatPairOwnerB: v.dat_pair_owner_b = static_cast<uint32_t*>(p); break;
        case FieldId::DatPairFeatureA: v.dat_pair_feature_a = static_cast<uint32_t*>(p); break;
        case FieldId::DatPairFeatureB: v.dat_pair_feature_b = static_cast<uint32_t*>(p); break;
        case FieldId::DatTruncationCount: v.dat_truncation_count = static_cast<uint32_t*>(p); break;
        case FieldId::DatTruncationEnergy: v.dat_truncation_energy = static_cast<float*>(p); break;
        case FieldId::DatParticleTruncationCount: v.dat_particle_truncation_count = static_cast<uint32_t*>(p); break;
        case FieldId::DatParticleTruncationEnergy: v.dat_particle_truncation_energy = static_cast<float*>(p); break;
        case FieldId::DatParticleTruncationMomentum: v.dat_particle_truncation_momentum = static_cast<math::Vec3*>(p); break;
        case FieldId::DatJointTruncationCount: v.dat_joint_truncation_count = static_cast<uint32_t*>(p); break;
        case FieldId::DatJointTruncationEnergy: v.dat_joint_truncation_energy = static_cast<float*>(p); break;
        case FieldId::DatBodyTruncationCount: v.dat_body_truncation_count = static_cast<uint32_t*>(p); break;
        case FieldId::DatBodyTruncationEnergy: v.dat_body_truncation_energy = static_cast<float*>(p); break;
        case FieldId::DatFailureCount: v.dat_failure_count = static_cast<uint32_t*>(p); break;
        case FieldId::DatQueryLimitCount: v.dat_query_limit_count = static_cast<uint32_t*>(p); break;
        case FieldId::DatFailureWitness: v.dat_failure_witness = static_cast<uint64_t*>(p); break;
        case FieldId::VbdVelocitySweepCount: v.vbd_velocity_sweep_count = static_cast<uint32_t*>(p); break;
        case FieldId::SolverResidual: v.solver_residual = static_cast<float*>(p); break;
        case FieldId::SolverSweepTrace: v.solver_sweep_trace = static_cast<float*>(p); break;
        case FieldId::SolverWorkTrace: v.solver_work_trace = static_cast<uint32_t*>(p); break;
        case FieldId::SolverDenseMotionTrace: v.solver_dense_motion_trace = static_cast<float*>(p); break;
        case FieldId::BodyMomentumResidual: v.body_momentum_residual = static_cast<float*>(p); break;
        case FieldId::ArticulationMomentumResidual: v.articulation_momentum_residual = static_cast<float*>(p); break;
        case FieldId::VbdSolveMetrics: v.vbd_solve_metrics = static_cast<uint64_t*>(p); break;
        case FieldId::VbdSolveAudit: v.vbd_solve_audit = static_cast<float*>(p); break;
        case FieldId::SolverColorCounts: v.solver_color_counts = static_cast<uint32_t*>(p); break;
        case FieldId::SolverPhaseTime: v.solver_phase_time = static_cast<uint64_t*>(p); break;
        case FieldId::ContactWarmStartCounts: v.contact_warm_start_counts = static_cast<uint32_t*>(p); break;
        case FieldId::VbdStep: v.vbd_step = static_cast<float*>(p); break;
        case FieldId::VbdRestart: v.vbd_restart = static_cast<uint32_t*>(p); break;
        // Particle snapshot fields (restore source for a coupled-world Reset). Bound
        // here so OpSnapshotState/OpRestoreState/OpResetEnvs see live arena pointers
        // (an unbound field stays null and the snapshot/restore copy would fail).
        case FieldId::SnapshotParticlePos:     v.snapshot_particle_pos = static_cast<math::Vec3*>(p); break;
        case FieldId::SnapshotParticlePrevPos: v.snapshot_particle_prev_pos = static_cast<math::Vec3*>(p); break;
        case FieldId::SnapshotParticleVel:     v.snapshot_particle_vel = static_cast<math::Vec3*>(p); break;
        // MLS-MPM env-private background grid + per-particle continuum state +
        // snapshot triple + P2G gather scratch + material table (all data-owned;
        // an unbound field stays null and the MPM op would deref nullptr).
        case FieldId::GridMass:            v.grid_mass = static_cast<float*>(p); break;
        case FieldId::GridMomentum:        v.grid_momentum = static_cast<math::Vec3*>(p); break;
        case FieldId::GridVelocity:        v.grid_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::GridPseudoVel:       v.grid_pseudo_vel = static_cast<math::Vec3*>(p); break;
        case FieldId::GridForce:           v.grid_force = static_cast<math::Vec3*>(p); break;
        case FieldId::ParticleF:           v.particle_F = static_cast<float*>(p); break;
        case FieldId::ParticleC:           v.particle_C = static_cast<float*>(p); break;
        case FieldId::ParticleVol0:        v.particle_vol0 = static_cast<float*>(p); break;
        case FieldId::ParticlePlastic:     v.particle_plastic = static_cast<float*>(p); break;
        case FieldId::ParticlePlasticF:    v.particle_plastic_F = static_cast<float*>(p); break;
        case FieldId::ParticleMaterialId:  v.particle_material_id = static_cast<uint32_t*>(p); break;
        case FieldId::SnapshotParticleF:       v.snapshot_particle_F = static_cast<float*>(p); break;
        case FieldId::SnapshotParticleC:       v.snapshot_particle_C = static_cast<float*>(p); break;
        case FieldId::SnapshotParticlePlastic: v.snapshot_particle_plastic = static_cast<float*>(p); break;
        case FieldId::SnapshotParticlePlasticF: v.snapshot_particle_plastic_F = static_cast<float*>(p); break;
        case FieldId::MpmGridCellKey:      v.mpm_grid_cell_key = static_cast<uint32_t*>(p); break;
        case FieldId::MpmGridPartIdx:      v.mpm_grid_part_idx = static_cast<uint32_t*>(p); break;
        case FieldId::MpmSortScratch:      v.mpm_sort_scratch = static_cast<uint8_t*>(p); break;
        case FieldId::MpmParticleStress:   v.mpm_particle_stress = static_cast<float*>(p); break;
        case FieldId::MpmMaterialTable:    v.mpm_material_table = static_cast<float*>(p); break;
        case FieldId::GridBodyDp:          v.grid_body_dp = static_cast<math::Vec3*>(p); break;
        case FieldId::GridInvMass:         v.grid_inv_mass = static_cast<float*>(p); break;
        case FieldId::GridContactCount:    v.grid_contact_count = static_cast<uint64_t*>(p); break;
        case FieldId::GridContactOffset:   v.grid_contact_offset = static_cast<uint64_t*>(p); break;
        case FieldId::UcontactLaw:         v.ucontact_law = static_cast<uint32_t*>(p); break;
        case FieldId::UcontactFriction:    v.ucontact_friction = static_cast<float*>(p); break;
        case FieldId::GridContactAttempted: v.grid_contact_attempted = static_cast<uint64_t*>(p); break;
        case FieldId::GridContactRetained: v.grid_contact_retained = static_cast<uint32_t*>(p); break;
        case FieldId::GridContactPeak:     v.grid_contact_peak = static_cast<uint64_t*>(p); break;
        case FieldId::GridContactOverflow: v.grid_contact_overflow = static_cast<uint64_t*>(p); break;
        case FieldId::MpmBoundaryImpulse:  v.mpm_boundary_impulse = static_cast<math::Vec3*>(p); break;
        case FieldId::MpmBoundaryMoment:   v.mpm_boundary_moment = static_cast<math::Vec3*>(p); break;
        case FieldId::StepMpmBoundaryImpulse: v.step_mpm_boundary_impulse = static_cast<math::Vec3*>(p); break;
        case FieldId::StepMpmBoundaryMoment: v.step_mpm_boundary_moment = static_cast<math::Vec3*>(p); break;
        case FieldId::GridBodyOwner:       v.grid_body_owner = static_cast<uint32_t*>(p); break;
        case FieldId::MpmBodyReaction:     v.mpm_body_reaction = static_cast<math::Vec3*>(p); break;
        case FieldId::MpmBodyAngReaction:  v.mpm_body_ang_reaction = static_cast<math::Vec3*>(p); break;
        case FieldId::StepEnvStatus:       v.step_env_status = static_cast<uint32_t*>(p); break;
        case FieldId::StepMpmBodyImpulse:  v.step_mpm_body_impulse = static_cast<math::Vec3*>(p); break;
        case FieldId::StepMpmBodyMoment:   v.step_mpm_body_moment = static_cast<math::Vec3*>(p); break;
        case FieldId::StepLinkImpulse:     v.step_link_impulse = static_cast<math::Vec3*>(p); break;
        case FieldId::StepLinkMoment:      v.step_link_moment = static_cast<math::Vec3*>(p); break;
        case FieldId::StepJointLimitImpulse: v.step_joint_limit_impulse = static_cast<float*>(p); break;
        case FieldId::PbfPredictedPos:     v.pbf_predicted_pos = static_cast<math::Vec3*>(p); break;
        case FieldId::ParticleProjectionDelta: v.particle_projection_delta = static_cast<math::Vec3*>(p); break;
        case FieldId::ParticleResponse: v.particle_response = static_cast<math::SymmetricMat3*>(p); break;
        case FieldId::VbdFreeRate: v.vbd_free_rate = static_cast<math::Vec3*>(p); break;
        case FieldId::VbdFreeVelocity: v.vbd_free_velocity = static_cast<math::Vec3*>(p); break;
        case FieldId::ContactRowExtent: v.contact_row_extent = static_cast<uint32_t*>(p); break;
        case FieldId::ContactCacheExtent: v.contact_cache_extent = static_cast<uint32_t*>(p); break;
        case FieldId::VbdMembraneStart: v.vbd_membrane_start = static_cast<vbd::MembraneStartState*>(p); break;
        case FieldId::VbdOffset: v.vbd_offset = static_cast<math::Vec3*>(p); break;
        case FieldId::VbdInertia: v.vbd_inertia = static_cast<float*>(p); break;
        case FieldId::ParticleRowImpulse: v.particle_row_impulse = static_cast<math::Vec3*>(p); break;
        case FieldId::VbdHistoryVel: v.vbd_history_vel = static_cast<math::Vec3*>(p); break;
        case FieldId::VbdHistoryReady: v.vbd_history_ready = static_cast<uint32_t*>(p); break;
        // M6 coupled v_pre scratch + the M5 particle uniform-grid CSR fields (the
        // grid build op's neighbor structure — bound here so the ported thrust /
        // CSR kernels see live arena pointers instead of null).
        case FieldId::ParticleVPre:        v.particle_v_pre = static_cast<math::Vec3*>(p); break;
        case FieldId::LbvhSortScratch: v.lbvh_sort_scratch = static_cast<uint8_t*>(p); break;
        case FieldId::ContactCacheScratch: v.contact_cache_scratch = static_cast<uint8_t*>(p); break;
        case FieldId::ActiveRowIds: v.active_row_ids = static_cast<uint32_t*>(p); break;
        case FieldId::ActiveRowCount: v.active_row_count = static_cast<uint32_t*>(p); break;
        case FieldId::ContactEndpointKeys: v.contact_endpoint_keys = static_cast<uint64_t*>(p); break;
        case FieldId::ContactEndpointCount: v.contact_endpoint_count = static_cast<uint32_t*>(p); break;
        case FieldId::LinkContactBegin: v.link_contact_begin = static_cast<uint32_t*>(p); break;
        case FieldId::LinkContactEnd: v.link_contact_end = static_cast<uint32_t*>(p); break;
        case FieldId::ContactIndexScratch: v.contact_index_scratch = static_cast<uint8_t*>(p); break;
        case FieldId::PairSampleChunks: v.pair_sample_chunks = static_cast<uint32_t*>(p); break;
        case FieldId::SdfActivePairs: v.sdf_active_pairs = static_cast<uint32_t*>(p); break;
        case FieldId::SdfPairOffsets: v.sdf_pair_offsets = static_cast<uint32_t*>(p); break;
        case FieldId::SdfPairScanScratch: v.sdf_pair_scan_scratch = static_cast<uint8_t*>(p); break;
        case FieldId::CrbaScratch: v.crba_scratch = static_cast<uint32_t*>(p); break;
        case FieldId::ControlScratch: v.control_scratch = static_cast<uint32_t*>(p); break;
        case FieldId::BlockDescentScratch: v.block_descent_scratch = static_cast<uint32_t*>(p); break;
        case FieldId::ContactSolveMetrics: v.contact_solve_metrics = static_cast<uint64_t*>(p); break;
        case FieldId::ContactSolveWorstTerms: v.contact_solve_worst_terms = static_cast<float*>(p); break;
        case FieldId::ContactSolveCounts: v.contact_solve_counts = static_cast<uint32_t*>(p); break;
        case FieldId::Telemetry: v.telemetry = static_cast<uint32_t*>(p); break;
        case FieldId::PairSortScratch:     v.pair_sort_scratch = static_cast<uint8_t*>(p); break;
        case FieldId::RngState:            v.rng_state = static_cast<uint64_t*>(p); break;
        case FieldId::EnvStatus:           v.env_status = static_cast<uint32_t*>(p); break;
        case FieldId::ObsBuffer:           v.obs_buffer = static_cast<float*>(p); break;
        case FieldId::EnvTerrainType:      v.env_terrain_type = static_cast<uint32_t*>(p); break;
        case FieldId::EnvTerrainDifficulty: v.env_terrain_difficulty = static_cast<float*>(p); break;
        case FieldId::JointF:              v.joint_f = static_cast<float*>(p); break;
        case FieldId::JointLimitImpulse:   v.joint_limit_impulse = static_cast<float*>(p); break;
        case FieldId::ActuatorEffortRequested: v.actuator_effort_requested = static_cast<float*>(p); break;
        case FieldId::ActuatorEffort:      v.actuator_effort = static_cast<float*>(p); break;
        case FieldId::ActuatorSaturated:   v.actuator_saturated = static_cast<float*>(p); break;
        case FieldId::TaskTarget:          v.task_target = static_cast<math::Vec3*>(p); break;
        case FieldId::TaskRotationTarget:  v.task_rotation_target = static_cast<math::Quat*>(p); break;
        case FieldId::TaskLocalPose:       v.task_local_pose = static_cast<math::Transform*>(p); break;
        case FieldId::TendonInvweight0:    v.tendon_invweight0 = static_cast<float*>(p); break;
        case FieldId::TendonCtrl:          v.tendon_ctrl = static_cast<float*>(p); break;
        case FieldId::TendonLength:        v.tendon_length = static_cast<float*>(p); break;
        case FieldId::TendonVelocity:      v.tendon_velocity = static_cast<float*>(p); break;
        case FieldId::TendonTension:       v.tendon_tension = static_cast<float*>(p); break;
        case FieldId::TendonActForce:      v.tendon_act_force = static_cast<float*>(p); break;
        case FieldId::TendonJacobianA:     v.tendon_jacobian_a = static_cast<float*>(p); break;
        case FieldId::TendonJacobianB:     v.tendon_jacobian_b = static_cast<float*>(p); break;
        case FieldId::TendonRigidJ:        v.tendon_rigid_j = static_cast<float*>(p); break;
        case FieldId::ResetEnvMask:        v.reset_env_mask = static_cast<uint8_t*>(p); break;
        case FieldId::StepControlBlock:    v.step_control_block = static_cast<uint32_t*>(p); break;
        case FieldId::EnvGravity:          v.env_gravity = static_cast<math::Vec3*>(p); break;
        case FieldId::DrEnvEpisode:        v.dr_env_episode = static_cast<uint32_t*>(p); break;
        default: break;  // model-owned field id: not a DataView member.
    }
}

}  // namespace

phi::Status Data::Allocate(phi::BufferType* bt, const ModelCapacities& caps,
                           phi::DataView* out_view) {
    return Allocate(bt, caps, nullptr, 0, false, out_view);
}

phi::Status Data::Allocate(phi::BufferType* bt, const ModelCapacities& caps,
                           const phi::OpCall* calls, int call_count,
                           bool allow_aliasing, phi::DataView* out_view) {
    const phi::Status s = arena_.Allocate(bt, caps, calls, call_count, allow_aliasing);
    if (s != phi::Status::Ok) {
        return s;
    }
    if (out_view != nullptr) {
        FillView(out_view);
    }
    return phi::Status::Ok;
}

void Data::FillView(phi::DataView* out_view) const {
    if (out_view == nullptr) {
        return;
    }
    *out_view = phi::DataView{};
    for (const Arena::Segment& seg : arena_.Segments()) {
        BindDataPointer(*out_view, seg.field, seg.bytes == 0u ? nullptr : arena_.Ptr(seg.field));
    }
    for (const FieldBuffer& own : own_) BindDataPointer(*out_view, own.field, phi::BufferBase(own.buffer.get()));
    // Each row then has at most one articulated side, whose gather and Jacobian share side A's storage.
    if (out_view->chain_jacobian_b == nullptr) out_view->chain_jacobian_b = out_view->chain_jacobian;
    if (out_view->row_cj_point_b == nullptr) out_view->row_cj_point_b = out_view->row_cj_point;
}

phi::Status Data::AllocateField(phi::BufferType* bt, FieldId id, uint64_t bytes) {
    phi::Status status = phi::Status::Ok;
    std::unique_ptr<phi::Buffer, BufferRelease> buffer(phi::BufferAlloc(bt, bytes, &status));
    if (buffer == nullptr) return status;
    status = phi::BufferMemset(buffer.get(), 0, 0, bytes);
    if (status != phi::Status::Ok) return status;
    own_.erase(std::remove_if(own_.begin(), own_.end(),
        [id](const FieldBuffer& own) { return own.field == id; }), own_.end());
    own_.push_back(FieldBuffer{id, bytes, std::move(buffer)});
    return phi::Status::Ok;
}

const Data::FieldBuffer* Data::OwnBuffer(FieldId id) const {
    for (const FieldBuffer& own : own_)
        if (own.field == id) return &own;
    return nullptr;
}

uint64_t Data::AllocatedBytes(FieldArena arena) const {
    uint64_t bytes = arena_.AllocatedBytes(arena);
    for (const auto& own : own_)
        if (LayoutOf(own.field).arena == arena) bytes += own.bytes;
    return bytes;
}

void* Data::Ptr(FieldId id) const {
    const FieldBuffer* own = OwnBuffer(id);
    return own != nullptr ? phi::BufferBase(own->buffer.get()) : arena_.Ptr(id);
}

phi::Status Data::UploadFieldStatus(FieldId id, const void* src, uint64_t bytes, uint64_t byte_offset) const {
    const FieldBuffer* own = OwnBuffer(id);
    if (own == nullptr) return arena_.UploadFieldStatus(id, src, bytes, byte_offset);
    if (byte_offset > own->bytes || bytes > own->bytes - byte_offset) return phi::Status::InvalidArgument;
    return phi::BufferUpload(own->buffer.get(), src, byte_offset, bytes);
}

phi::Status Data::DownloadFieldStatus(FieldId id, void* dst, uint64_t bytes, uint64_t byte_offset) const {
    const FieldBuffer* own = OwnBuffer(id);
    if (own == nullptr) return arena_.DownloadFieldStatus(id, dst, bytes, byte_offset);
    if (byte_offset > own->bytes || bytes > own->bytes - byte_offset) return phi::Status::InvalidArgument;
    return phi::BufferDownload(own->buffer.get(), dst, byte_offset, bytes);
}

uint64_t Data::PersistentByteSize() const {
    uint64_t span = 0;
    for (const Arena::Segment& segment : arena_.Segments()) {
        if (segment.arena == 0u) {
            span = std::max(span, segment.offset + segment.bytes);
        }
    }
    return span == 0u ? 256u : span;
}

uint64_t Data::PersistentLayoutHash() const {
    uint64_t hash = 14695981039346656037ull;
    const auto mix = [&hash](uint64_t value) {
        for (int byte = 0; byte < 8; ++byte, value >>= 8u) hash = (hash ^ (value & 0xFFu)) * 1099511628211ull;
    };
    for (const Arena::Segment& segment : arena_.Segments()) {
        if (segment.arena != 0u) continue;
        mix(static_cast<uint64_t>(segment.field));
        mix(segment.offset);
        mix(segment.bytes);
    }
    return hash;
}

bool Data::DownloadPersistent(std::vector<uint8_t>* out) const {
    phi::Buffer* buffer = arena_.PersistentBuffer();
    if (buffer == nullptr || out == nullptr) {
        return false;
    }
    out->assign(PersistentByteSize(), 0u);
    return phi::BufferDownload(buffer, out->data(), 0, out->size()) == phi::Status::Ok;
}

bool Data::UploadPersistent(const std::vector<uint8_t>& bytes) const {
    phi::Buffer* buffer = arena_.PersistentBuffer();
    if (buffer == nullptr || bytes.size() != PersistentByteSize()) {
        return false;
    }
    if (phi::BufferUpload(buffer, bytes.data(), 0, bytes.size()) != phi::Status::Ok) return false;
    for (const auto& segment : arena_.Segments()) {
        if (segment.arena != 1u) continue;
        if (segment.field != FieldId::ContactSolveMetrics && segment.field != FieldId::ContactSolveCounts &&
            segment.field != FieldId::ContactSolveWorstTerms && segment.field != FieldId::Urows)
            continue;
        if (phi::BufferMemset(arena_.ScratchBuffer(), 0, segment.offset, segment.bytes) != phi::Status::Ok)
            return false;
    }
    return true;
}

bool Data::Snapshot() {
    return DownloadPersistent(&snapshot_persistent_);
}

bool Data::Restore() {
    return UploadPersistent(snapshot_persistent_);
}

} // namespace nuka::nk
