// GENERATED — do not edit; regen via tools/codegen/regen.py
// Source of truth: src/nk/model/fields.yaml

#pragma once

#include <cstdint>

namespace nuka::nk {

// One stable enumerator per field (yaml order). FieldId is the key into
// the arena segment table and the View member binding.
enum class FieldId : uint16_t {
    Q,  // q (per:link arena:persistent owner:data)
    Qdot,  // qdot (per:link arena:persistent owner:data)
    LinkPose,  // link_pose (per:link arena:persistent owner:data)
    BasePose,  // base_pose (per:articulation arena:persistent owner:data)
    BodyPose,  // body_pose (per:body arena:persistent owner:data)
    BodyInvMass,  // body_inv_mass (per:body arena:persistent owner:data flags:[param])
    ContactCount,  // contact_count (per:env arena:scratch owner:data)
    Lambda,  // lambda (per:row_slot arena:persistent owner:data)
    ArticulationBias,  // articulation_bias (per:articulation_dof arena:scratch owner:data)
    MFactor,  // m_factor (per:articulation_dof2 arena:scratch owner:data)
    ParticlePos,  // particle_pos (per:particle arena:persistent owner:data)
    MatBuckets,  // mat_buckets (per:scalar arena:persistent owner:data count:num_buckets*22*env_count flags:[param])
    MatIndex,  // mat_index (per:body arena:persistent owner:data flags:[param])
    LinkContactWrench,  // link_contact_wrench (per:link arena:scratch owner:data flags:[readout])
    Qddot,  // qddot (per:link arena:persistent owner:data)
    Tau,  // tau (per:link arena:persistent owner:data)
    LinkVelocity,  // link_velocity (per:link arena:persistent owner:data)
    JointRotation,  // joint_rotation (per:link arena:persistent owner:data)
    JointAngularVelocity,  // joint_angular_velocity (per:link arena:persistent owner:data)
    LinkAcceleration,  // link_acceleration (per:link arena:scratch owner:data)
    LinkVelocityBias,  // link_velocity_bias (per:link arena:scratch owner:data)
    LinkXup,  // link_xup (per:link arena:scratch owner:data)
    LinkBiasForce,  // link_bias_force (per:link arena:scratch owner:data)
    JointMotionSubspace,  // joint_motion_subspace (per:link arena:scratch owner:data)
    DriveTarget,  // drive_target (per:link arena:persistent owner:data flags:[param])
    DriveStiffness,  // drive_stiffness (per:link arena:persistent owner:data flags:[param])
    DriveDamping,  // drive_damping (per:link arena:persistent owner:data flags:[param])
    DriveForceLimit,  // drive_force_limit (per:link arena:persistent owner:data flags:[param])
    DriveJointForceLimit,  // drive_joint_force_limit (per:link arena:persistent owner:data flags:[param])
    SnapshotQ,  // snapshot_q (per:link arena:persistent owner:data)
    SnapshotQdot,  // snapshot_qdot (per:link arena:persistent owner:data)
    SnapshotLinkVelocity,  // snapshot_link_velocity (per:link arena:persistent owner:data)
    SnapshotJointRotation,  // snapshot_joint_rotation (per:link arena:persistent owner:data)
    SnapshotJointAngularVelocity,  // snapshot_joint_angular_velocity (per:link arena:persistent owner:data)
    SnapshotBasePose,  // snapshot_base_pose (per:articulation arena:persistent owner:data)
    SnapshotBodyPose,  // snapshot_body_pose (per:body arena:persistent owner:data)
    SnapshotBodyLinearVelocity,  // snapshot_body_linear_velocity (per:body arena:persistent owner:data)
    SnapshotBodyAngularVelocity,  // snapshot_body_angular_velocity (per:body arena:persistent owner:data)
    ResetEnvIds,  // reset_env_ids (per:env arena:scratch owner:data)
    LinkInertia,  // link_inertia (per:link arena:persistent owner:model)
    LinkLocalPose,  // link_local_pose (per:link arena:persistent owner:model)
    LinkInertialFrame,  // link_inertial_frame (per:link arena:persistent owner:model)
    JointAxis,  // joint_axis (per:link arena:persistent owner:model)
    ParentOffset,  // parent_offset (per:link arena:persistent owner:model)
    JointType,  // joint_type (per:link arena:persistent owner:model)
    ParentLink,  // parent_link (per:link arena:persistent owner:model)
    LinkBody,  // link_body (per:link arena:persistent owner:model)
    LinkToArticulation,  // link_to_articulation (per:link arena:persistent owner:model)
    JointDamping,  // joint_damping (per:link arena:persistent owner:model flags:[param])
    JointArmature,  // joint_armature (per:link arena:persistent owner:model flags:[param])
    ArticulationLinkCount,  // articulation_link_count (per:articulation arena:persistent owner:model)
    ArticulationLinkOffset,  // articulation_link_offset (per:articulation arena:persistent owner:model)
    FootShape,  // foot_shape (per:scalar arena:persistent owner:model count:foot_shape_count*5)
    BodyLinearVelocity,  // body_linear_velocity (per:body arena:persistent owner:data)
    BodyAngularVelocity,  // body_angular_velocity (per:body arena:persistent owner:data)
    BodyForce,  // body_force (per:body arena:scratch owner:data)
    BodyTorque,  // body_torque (per:body arena:scratch owner:data)
    BodyInvInertia,  // body_inv_inertia (per:body arena:persistent owner:data flags:[param])
    BodyAabbLo,  // body_aabb_lo (per:body arena:scratch owner:data)
    BodyAabbHi,  // body_aabb_hi (per:body arena:scratch owner:data)
    PairCount,  // pair_count (per:env arena:scratch owner:data)
    CandidatePairs,  // candidate_pairs (per:contact_slot arena:scratch owner:data elem:2)
    LbvhNodes,  // lbvh_nodes (per:scalar arena:scratch owner:data count:lbvh_node_count)
    LbvhMorton,  // lbvh_morton (per:body arena:scratch owner:data)
    LbvhIndex,  // lbvh_index (per:body arena:scratch owner:data)
    LbvhVisit,  // lbvh_visit (per:body arena:scratch owner:data)
    LbvhSortkey,  // lbvh_sortkey (per:body arena:scratch owner:data)
    ContactLink,  // contact_link (per:contact_slot arena:scratch owner:data)
    ContactPoint,  // contact_point (per:contact_slot arena:scratch owner:data)
    ContactNormal,  // contact_normal (per:contact_slot arena:scratch owner:data)
    ContactDepth,  // contact_depth (per:contact_slot arena:scratch owner:data)
    ContactTangent1,  // contact_tangent1 (per:contact_slot arena:scratch owner:data)
    ContactTangent2,  // contact_tangent2 (per:contact_slot arena:scratch owner:data)
    ContactMaterial,  // contact_material (per:contact_slot arena:scratch owner:data)
    ContactForce,  // contact_force (per:contact_slot arena:scratch owner:data elem:3 flags:[readout])
    UcontactCount,  // ucontact_count (per:contact_slot arena:scratch owner:data)
    UcontactPoint,  // ucontact_point (per:contact_slot arena:scratch owner:data elem:4)
    UcontactWitnessA,  // ucontact_witness_a (per:contact_slot arena:scratch owner:data elem:4)
    UcontactWitnessB,  // ucontact_witness_b (per:contact_slot arena:scratch owner:data elem:4)
    UcontactNormal,  // ucontact_normal (per:contact_slot arena:scratch owner:data elem:4)
    UcontactDepth,  // ucontact_depth (per:contact_slot arena:scratch owner:data elem:4)
    RowCount,  // row_count (per:env arena:scratch owner:data)
    Urows,  // urows (per:row_slot arena:scratch owner:data elem:26)
    RowContactResponse,  // row_contact_response (per:row_slot arena:scratch owner:data)
    ChainJacobian,  // chain_jacobian (per:row_dof arena:scratch owner:data)
    RowReferenceVelocityGain,  // row_reference_velocity_gain (per:row_slot arena:scratch owner:data)
    RowInvweight,  // row_invweight (per:row_slot arena:scratch owner:data)
    RowCompliantStorage,  // row_compliant_storage (per:row_slot arena:scratch owner:data elem:4)
    EnergySplitForward,  // energy_split_forward (per:row_dof arena:scratch owner:data elem:2)
    EnergySplitMatrix,  // energy_split_matrix (per:row_slot arena:scratch owner:data elem:128)
    EnergyRowTerms,  // energy_row_terms (per:row_slot arena:scratch owner:data elem:8 flags:[readout])
    RowCjLink,  // row_cj_link (per:row_slot arena:scratch owner:data)
    RowCjPoint,  // row_cj_point (per:row_slot arena:scratch owner:data)
    QdotFlat,  // qdot_flat (per:articulation_dof arena:scratch owner:data)
    M,  // m (per:articulation_dof2 arena:scratch owner:data)
    LinkCompositeInertia,  // link_composite_inertia (per:link arena:scratch owner:data)
    HullVerts,  // hull_verts (per:scalar arena:persistent owner:model count:max_hull_verts*3)
    DofToLink,  // dof_to_link (per:dof arena:persistent owner:model)
    DofToComponent,  // dof_to_component (per:dof arena:persistent owner:model)
    ShapeTable,  // shape_table (per:scalar arena:persistent owner:model count:max_bodies_total*13)
    ExcludedPairs,  // excluded_pairs (per:scalar arena:persistent owner:model count:max_excluded_pairs)
    ContactPairKeys,  // contact_pair_keys (per:scalar arena:persistent owner:model count:max_contact_pairs)
    ContactPairProfiles,  // contact_pair_profiles (per:scalar arena:persistent owner:model count:max_contact_pairs)
    SampPoints,  // samp_points (per:scalar arena:persistent owner:model count:max_samp_points*3)
    SampRanges,  // samp_ranges (per:scalar arena:persistent owner:model count:max_bodies_total*2)
    SdfHeaders,  // sdf_headers (per:scalar arena:persistent owner:model count:max_sdf_grids*8)
    SdfCellCount,  // sdf_cell_count (per:scalar arena:persistent owner:model count:max_sdf_grids)
    SdfCellKeys,  // sdf_cell_keys (per:scalar arena:persistent owner:model count:max_sdf_cells)
    SdfCellValues,  // sdf_cell_values (per:scalar arena:persistent owner:model count:max_sdf_cells)
    SdfCellGradients,  // sdf_cell_gradients (per:scalar arena:persistent owner:model count:max_sdf_cells)
    ParticlePrevPos,  // particle_prev_pos (per:particle arena:persistent owner:data)
    ParticleVel,  // particle_vel (per:particle arena:persistent owner:data)
    ParticleInvMass,  // particle_inv_mass (per:particle arena:persistent owner:data flags:[param])
    ParticleVPre,  // particle_v_pre (per:particle arena:scratch owner:data)
    AeroTriVerts,  // aero_tri_verts (per:aero_tri arena:persistent owner:model elem:3)
    AeroTriArea,  // aero_tri_area (per:aero_tri arena:persistent owner:model)
    PbfPredictedPos,  // pbf_predicted_pos (per:particle arena:scratch owner:data)
    RngState,  // rng_state (per:env arena:persistent owner:data flags:[param])
    EnvStatus,  // env_status (per:env arena:scratch owner:data flags:[readout])
    ObsBuffer,  // obs_buffer (per:scalar arena:scratch owner:data count:obs_width*env_count flags:[readout])
    EnvTerrainType,  // env_terrain_type (per:env arena:persistent owner:data)
    EnvTerrainDifficulty,  // env_terrain_difficulty (per:env arena:persistent owner:data)
    JointF,  // joint_f (per:link arena:persistent owner:data flags:[param])
    LinkGeomKind,  // link_geom_kind (per:link arena:persistent owner:model)
    LinkGeomParams,  // link_geom_params (per:link arena:persistent owner:model elem:4)
    LinkGeomLocal,  // link_geom_local (per:link arena:persistent owner:model)
    BodyToLink,  // body_to_link (per:body arena:persistent owner:model)
    BodyToArticulation,  // body_to_articulation (per:body arena:persistent owner:model)
    UcontactA,  // ucontact_a (per:contact_slot arena:scratch owner:data elem:4)
    UcontactB,  // ucontact_b (per:contact_slot arena:scratch owner:data elem:4)
    UcontactGen,  // ucontact_gen (per:contact_slot arena:scratch owner:data elem:4)
    Heights,  // heights (per:scalar arena:persistent owner:model count:max_heightfield_cells)
    ChainJacobianB,  // chain_jacobian_b (per:row_dof arena:scratch owner:data)
    RowCjLinkB,  // row_cj_link_b (per:row_slot arena:scratch owner:data)
    RowCjPointB,  // row_cj_point_b (per:row_slot arena:scratch owner:data)
    RowPenetration,  // row_penetration (per:row_slot arena:scratch owner:data)
    QdotPseudo,  // qdot_pseudo (per:link arena:scratch owner:data)
    LinkVelocityPseudo,  // link_velocity_pseudo (per:link arena:scratch owner:data)
    QdotPseudoFlat,  // qdot_pseudo_flat (per:articulation_dof arena:scratch owner:data)
    BodyPseudoLinearVelocity,  // body_pseudo_linear_velocity (per:body arena:scratch owner:data)
    BodyPseudoAngularVelocity,  // body_pseudo_angular_velocity (per:body arena:scratch owner:data)
    ParticlePseudoVel,  // particle_pseudo_vel (per:particle arena:scratch owner:data)
    RowPseudoLambda,  // row_pseudo_lambda (per:row_slot arena:scratch owner:data)
    UcontactAKind,  // ucontact_a_kind (per:contact_slot arena:scratch owner:data elem:4)
    UcontactBKind,  // ucontact_b_kind (per:contact_slot arena:scratch owner:data elem:4)
    SnapshotParticlePos,  // snapshot_particle_pos (per:particle arena:persistent owner:data)
    SnapshotParticlePrevPos,  // snapshot_particle_prev_pos (per:particle arena:persistent owner:data)
    SnapshotParticleVel,  // snapshot_particle_vel (per:particle arena:persistent owner:data)
    GridMass,  // grid_mass (per:scalar arena:scratch owner:data count:mpm_grid_nodes_per_env*env_count)
    GridMomentum,  // grid_momentum (per:scalar arena:scratch owner:data count:mpm_grid_nodes_per_env*env_count)
    GridVelocity,  // grid_velocity (per:scalar arena:scratch owner:data count:mpm_grid_nodes_per_env*env_count)
    GridForce,  // grid_force (per:scalar arena:scratch owner:data count:mpm_grid_nodes_per_env*env_count)
    ParticleF,  // particle_F (per:particle arena:persistent owner:data elem:9)
    ParticleC,  // particle_C (per:particle arena:persistent owner:data elem:9)
    ParticleVol0,  // particle_vol0 (per:particle arena:persistent owner:data)
    ParticlePlastic,  // particle_plastic (per:particle arena:persistent owner:data)
    ParticleMaterialId,  // particle_material_id (per:particle arena:persistent owner:data)
    SnapshotParticleF,  // snapshot_particle_F (per:particle arena:persistent owner:data elem:9)
    SnapshotParticleC,  // snapshot_particle_C (per:particle arena:persistent owner:data elem:9)
    SnapshotParticlePlastic,  // snapshot_particle_plastic (per:particle arena:persistent owner:data)
    MpmGridCellKey,  // mpm_grid_cell_key (per:particle arena:scratch owner:data)
    MpmGridPartIdx,  // mpm_grid_part_idx (per:particle arena:scratch owner:data)
    MpmSortScratch,  // mpm_sort_scratch (per:scalar arena:scratch owner:data count:mpm_grid_sort_scratch_bytes)
    MpmParticleStress,  // mpm_particle_stress (per:particle arena:scratch owner:data elem:9)
    MpmMaterialTable,  // mpm_material_table (per:scalar arena:persistent owner:data count:mpm_material_count*11)
    GridBodyDp,  // grid_body_dp (per:scalar arena:scratch owner:data count:mpm_grid_nodes_per_env*env_count)
    GridBodyOwner,  // grid_body_owner (per:scalar arena:scratch owner:data count:mpm_grid_nodes_per_env*env_count)
    MpmBodyReaction,  // mpm_body_reaction (per:body arena:scratch owner:data flags:[readout])
    MpmBodyAngReaction,  // mpm_body_ang_reaction (per:body arena:scratch owner:data flags:[readout])
    JointFrictionloss,  // joint_frictionloss (per:link arena:persistent owner:model flags:[param])
    JointStiffness,  // joint_stiffness (per:link arena:persistent owner:model)
    JointSpringReference,  // joint_spring_reference (per:link arena:persistent owner:model)
    BodyCollidableLink,  // body_collidable_link (per:body arena:persistent owner:model)
    BodyCollidableLocal,  // body_collidable_local (per:body arena:persistent owner:model)
    BodyCollidableBody,  // body_collidable_body (per:body arena:persistent owner:model)
    UcontactIdPair,  // ucontact_id_pair (per:contact_slot arena:scratch owner:data elem:4)
    UcontactIdFeature,  // ucontact_id_feature (per:contact_slot arena:scratch owner:data elem:4)
    ContactCachePair,  // contact_cache_pair (per:contact_slot arena:persistent owner:data elem:4)
    ContactCacheFeature,  // contact_cache_feature (per:contact_slot arena:persistent owner:data elem:4)
    ContactCacheLambda,  // contact_cache_lambda (per:contact_slot arena:persistent owner:data elem:16)
    ContactCacheNormal,  // contact_cache_normal (per:contact_slot arena:persistent owner:data elem:4)
    ContactCacheMaterial,  // contact_cache_material (per:contact_slot arena:persistent owner:data elem:4)
    ContactCacheAge,  // contact_cache_age (per:contact_slot arena:persistent owner:data elem:4)
    ContactCacheSnapshotPair,  // contact_cache_snapshot_pair (per:contact_slot arena:scratch owner:data elem:4)
    ContactCacheSnapshotFeature,  // contact_cache_snapshot_feature (per:contact_slot arena:scratch owner:data elem:4)
    ContactCacheSnapshotLambda,  // contact_cache_snapshot_lambda (per:contact_slot arena:scratch owner:data elem:16)
    ContactCacheSnapshotNormal,  // contact_cache_snapshot_normal (per:contact_slot arena:scratch owner:data elem:4)
    ContactCacheSnapshotMaterial,  // contact_cache_snapshot_material (per:contact_slot arena:scratch owner:data elem:4)
    ContactCacheSnapshotAge,  // contact_cache_snapshot_age (per:contact_slot arena:scratch owner:data elem:4)
    ContactCacheCurrentOwner,  // contact_cache_current_owner (per:contact_slot arena:scratch owner:data elem:4)
    ContactCacheOldKeep,  // contact_cache_old_keep (per:contact_slot arena:scratch owner:data elem:4)
    JointLimitLower,  // joint_limit_lower (per:link arena:persistent owner:model flags:[param])
    JointLimitUpper,  // joint_limit_upper (per:link arena:persistent owner:model flags:[param])
    JointLimitFlags,  // joint_limit_flags (per:link arena:persistent owner:model flags:[param])
    MimicSourceLink,  // mimic_source_link (per:link arena:persistent owner:model)
    MimicMultiplier,  // mimic_multiplier (per:link arena:persistent owner:model)
    MimicOffset,  // mimic_offset (per:link arena:persistent owner:model)
    JointLimitImpulse,  // joint_limit_impulse (per:link arena:scratch owner:data elem:2 flags:[readout])
    ActuatorEffortRequested,  // actuator_effort_requested (per:link arena:scratch owner:data flags:[readout])
    ActuatorEffort,  // actuator_effort (per:link arena:scratch owner:data flags:[readout])
    ActuatorSaturated,  // actuator_saturated (per:link arena:scratch owner:data flags:[readout])
    PairSortScratch,  // pair_sort_scratch (per:scalar arena:scratch owner:data count:pair_sort_scratch_bytes)
    TaskTarget,  // task_target (per:articulation arena:persistent owner:data flags:[param])
    TaskRotationTarget,  // task_rotation_target (per:articulation arena:persistent owner:data flags:[param])
    TaskLocalPose,  // task_local_pose (per:articulation arena:persistent owner:data flags:[param])
    BodyInertialFrame,  // body_inertial_frame (per:body arena:persistent owner:data flags:[param])
    BodyWorldInvInertia,  // body_world_inv_inertia (per:body arena:persistent owner:data)
    StepQdotFlat,  // step_qdot_flat (per:articulation_dof arena:scratch owner:data)
    StepBodyLinearVelocity,  // step_body_linear_velocity (per:body arena:scratch owner:data)
    StepBodyAngularVelocity,  // step_body_angular_velocity (per:body arena:scratch owner:data)
    StepParticleVelocity,  // step_particle_velocity (per:particle arena:scratch owner:data)
    ContactSideAKind,  // contact_side_a_kind (per:contact_slot arena:scratch owner:data flags:[readout])
    ContactSideBKind,  // contact_side_b_kind (per:contact_slot arena:scratch owner:data flags:[readout])
    ContactSideAIndex,  // contact_side_a_index (per:contact_slot arena:scratch owner:data flags:[readout])
    ContactSideBIndex,  // contact_side_b_index (per:contact_slot arena:scratch owner:data flags:[readout])
    AeroParticleOffset,  // aero_particle_offset (per:particle arena:persistent owner:model)
    AeroParticleCount,  // aero_particle_count (per:particle arena:persistent owner:model)
    AeroIncidentTri,  // aero_incident_tri (per:aero_tri arena:persistent owner:model elem:3)
    AeroTriImpulse,  // aero_tri_impulse (per:aero_tri arena:scratch owner:data)
    BodyGyroResidual,  // body_gyro_residual (per:body arena:scratch owner:data flags:[readout])
    BodyGyroIterations,  // body_gyro_iterations (per:body arena:scratch owner:data flags:[readout])
    BodyGyroStatus,  // body_gyro_status (per:body arena:scratch owner:data flags:[readout])
    LbvhSortScratch,  // lbvh_sort_scratch (per:scalar arena:scratch owner:data count:lbvh_sort_scratch_bytes)
    ContactCacheScratch,  // contact_cache_scratch (per:scalar arena:scratch owner:data count:contact_cache_scratch_bytes)
    ActiveRowIds,  // active_row_ids (per:row_slot arena:scratch owner:data)
    ActiveRowCount,  // active_row_count (per:env arena:scratch owner:data)
    ContactEndpointKeys,  // contact_endpoint_keys (per:row_slot arena:scratch owner:data elem:2)
    ContactEndpointCount,  // contact_endpoint_count (per:env arena:scratch owner:data)
    LinkContactBegin,  // link_contact_begin (per:link arena:scratch owner:data)
    LinkContactEnd,  // link_contact_end (per:link arena:scratch owner:data)
    ContactIndexScratch,  // contact_index_scratch (per:scalar arena:scratch owner:data count:contact_index_scratch_bytes)
    MeshSurfaceInfo,  // mesh_surface_info (per:scalar arena:persistent owner:model count:mesh_surface_info_count)
    MeshTriangles,  // mesh_triangles (per:scalar arena:persistent owner:model count:max_mesh_triangles*3)
    MeshBvhNodes,  // mesh_bvh_nodes (per:scalar arena:persistent owner:model count:max_mesh_bvh_nodes)
    MeshEdgeInfo,  // mesh_edge_info (per:scalar arena:persistent owner:model count:mesh_surface_info_count)
    MeshEdges,  // mesh_edges (per:scalar arena:persistent owner:model count:max_mesh_edges)
    MeshEdgeNodes,  // mesh_edge_nodes (per:scalar arena:persistent owner:model count:max_mesh_edge_nodes)
    MeshTriangleEdges,  // mesh_triangle_edges (per:scalar arena:persistent owner:model count:max_mesh_triangles*3)
    MeshTriangleVertexOwner,  // mesh_triangle_vertex_owner (per:scalar arena:persistent owner:model count:max_mesh_triangles*3)
    MeshVertexEdgeOffsets,  // mesh_vertex_edge_offsets (per:scalar arena:persistent owner:model count:max_hull_verts+1)
    MeshVertexEdges,  // mesh_vertex_edges (per:scalar arena:persistent owner:model count:max_mesh_edges*2)
    MeshVertexTriangleOffsets,  // mesh_vertex_triangle_offsets (per:scalar arena:persistent owner:model count:max_hull_verts+1)
    MeshVertexTriangles,  // mesh_vertex_triangles (per:scalar arena:persistent owner:model count:max_mesh_triangles*3)
    MeshVertexSources,  // mesh_vertex_sources (per:scalar arena:persistent owner:model count:mesh_vertex_source_count)
    MeshEdgeSources,  // mesh_edge_sources (per:scalar arena:persistent owner:model count:mesh_edge_source_count)
    MeshContactMode,  // mesh_contact_mode (per:scalar arena:persistent owner:model count:max_bodies_total)
    MeshVertexReach,  // mesh_vertex_reach (per:scalar arena:persistent owner:model count:mesh_surface_info_count)
    StepEnvStatus,  // step_env_status (per:env arena:scratch owner:data)
    StepMpmBodyImpulse,  // step_mpm_body_impulse (per:body arena:scratch owner:data)
    StepMpmBodyMoment,  // step_mpm_body_moment (per:body arena:scratch owner:data)
    StepLinkImpulse,  // step_link_impulse (per:link arena:scratch owner:data)
    StepLinkMoment,  // step_link_moment (per:link arena:scratch owner:data)
    StepJointLimitImpulse,  // step_joint_limit_impulse (per:link arena:scratch owner:data elem:2)
    ParticlePlasticF,  // particle_plastic_F (per:particle arena:persistent owner:data elem:9)
    SnapshotParticlePlasticF,  // snapshot_particle_plastic_F (per:particle arena:persistent owner:data elem:9)
    GridInvMass,  // grid_inv_mass (per:scalar arena:scratch owner:data count:mpm_grid_nodes_per_env*env_count)
    GridContactCount,  // grid_contact_count (per:scalar arena:scratch owner:data count:particles_per_env*env_count)
    GridContactOffset,  // grid_contact_offset (per:scalar arena:scratch owner:data count:particles_per_env*env_count)
    UcontactLaw,  // ucontact_law (per:contact_slot arena:scratch owner:data)
    UcontactFriction,  // ucontact_friction (per:contact_slot arena:scratch owner:data)
    GridContactAttempted,  // grid_contact_attempted (per:env arena:scratch owner:data flags:[readout])
    GridContactRetained,  // grid_contact_retained (per:env arena:scratch owner:data flags:[readout])
    GridContactPeak,  // grid_contact_peak (per:env arena:persistent owner:data flags:[readout])
    GridContactOverflow,  // grid_contact_overflow (per:env arena:scratch owner:data flags:[readout])
    MpmBoundaryImpulse,  // mpm_boundary_impulse (per:scalar arena:scratch owner:data count:mpm_boundary_count*env_count flags:[readout])
    MpmBoundaryMoment,  // mpm_boundary_moment (per:scalar arena:scratch owner:data count:mpm_boundary_count*env_count flags:[readout])
    StepMpmBoundaryImpulse,  // step_mpm_boundary_impulse (per:scalar arena:scratch owner:data count:mpm_boundary_count*env_count)
    StepMpmBoundaryMoment,  // step_mpm_boundary_moment (per:scalar arena:scratch owner:data count:mpm_boundary_count*env_count)
    VelocityTarget,  // velocity_target (per:link arena:persistent owner:data flags:[param])
    AccelerationTarget,  // acceleration_target (per:link arena:persistent owner:data flags:[param])
    ActuatorNoloadSpeed,  // actuator_noload_speed (per:link arena:persistent owner:data flags:[param])
    TaskNullspaceStiffness,  // task_nullspace_stiffness (per:articulation arena:persistent owner:data flags:[param])
    TaskNullspaceDamping,  // task_nullspace_damping (per:articulation arena:persistent owner:data flags:[param])
    DriveCommand,  // drive_command (per:link arena:scratch owner:data)
    DriveDissipation,  // drive_dissipation (per:link arena:scratch owner:data)
    DriveLower,  // drive_lower (per:link arena:scratch owner:data)
    DriveUpper,  // drive_upper (per:link arena:scratch owner:data)
    ControlMass,  // control_mass (per:articulation_dof2 arena:scratch owner:data)
    ControlFactor,  // control_factor (per:articulation_dof2 arena:scratch owner:data)
    ControlJacobian,  // control_jacobian (per:articulation_dof arena:scratch owner:data elem:6)
    ControlResponse,  // control_response (per:articulation_dof arena:scratch owner:data elem:6)
    ControlTaskMap,  // control_task_map (per:articulation_dof arena:scratch owner:data elem:6)
    ParticleSurfaceInfo,  // particle_surface_info (per:scalar arena:persistent owner:model count:particle_surfaces_per_env)
    ParticleSurfaceTriangles,  // particle_surface_triangles (per:scalar arena:persistent owner:model count:particle_surface_triangles*3)
    ParticleSurfaceTree,  // particle_surface_tree (per:scalar arena:persistent owner:model count:particle_surface_nodes_per_env)
    ParticleSurfaceEdgeInfo,  // particle_surface_edge_info (per:scalar arena:persistent owner:model count:particle_surfaces_per_env)
    ParticleSurfaceEdges,  // particle_surface_edges (per:scalar arena:persistent owner:model count:particle_surface_edges_per_env)
    ParticleSurfaceEdgeTree,  // particle_surface_edge_tree (per:scalar arena:persistent owner:model count:particle_surface_edge_nodes_per_env)
    ParticleSurfaceTriangleEdges,  // particle_surface_triangle_edges (per:scalar arena:persistent owner:model count:particle_surface_triangles*3)
    ParticleSurfaceTriangleVertexOwner,  // particle_surface_triangle_vertex_owner (per:scalar arena:persistent owner:model count:particle_surface_triangles*3)
    ParticleSurfaceVertexEdgeOffsets,  // particle_surface_vertex_edge_offsets (per:scalar arena:persistent owner:model count:particles_per_env+1)
    ParticleSurfaceVertexEdges,  // particle_surface_vertex_edges (per:scalar arena:persistent owner:model count:particle_surface_edges_per_env*2)
    ParticleSurfaceVertexTriangleOffsets,  // particle_surface_vertex_triangle_offsets (per:scalar arena:persistent owner:model count:particles_per_env+1)
    ParticleSurfaceVertexTriangles,  // particle_surface_vertex_triangles (per:scalar arena:persistent owner:model count:particle_surface_triangles*3)
    ParticleSurfaceThickness,  // particle_surface_thickness (per:scalar arena:persistent owner:model count:particle_surfaces_per_env)
    ParticleSurfaceSelfThickness,  // particle_surface_self_thickness (per:scalar arena:persistent owner:model count:particle_surfaces_per_env)
    ParticleSurfaceSelfContact,  // particle_surface_self_contact (per:scalar arena:persistent owner:model count:particle_surfaces_per_env)
    ParticleHalfThickness,  // particle_half_thickness (per:scalar arena:persistent owner:model count:particles_per_env)
    ParticleSelfHalfThickness,  // particle_self_half_thickness (per:scalar arena:persistent owner:model count:particles_per_env)
    ParticleFriction,  // particle_friction (per:scalar arena:persistent owner:model count:particles_per_env)
    ParticleRestPos,  // particle_rest_pos (per:scalar arena:persistent owner:model count:particles_per_env)
    ParticleSurfaceNodes,  // particle_surface_nodes (per:scalar arena:scratch owner:data count:particle_surface_nodes_per_env*env_count)
    ParticleSurfaceEdgeNodes,  // particle_surface_edge_nodes (per:scalar arena:scratch owner:data count:particle_surface_edge_nodes_per_env*env_count)
    PointEndpointRanges,  // point_endpoint_ranges (per:scalar arena:scratch owner:data count:point_endpoints_per_env*env_count flags:[readout])
    PointEndpointTerms,  // point_endpoint_terms (per:scalar arena:scratch owner:data count:point_endpoint_terms_per_env*env_count flags:[readout])
    ParticleProjectionDelta,  // particle_projection_delta (per:particle arena:scratch owner:data)
    ParticleSurfaceMaxSpeed,  // particle_surface_max_speed (per:scalar arena:scratch owner:data count:particle_surfaces_per_env*env_count)
    GridPseudoVel,  // grid_pseudo_vel (per:scalar arena:scratch owner:data count:mpm_grid_nodes_per_env*env_count)
    ContactSolveMetrics,  // contact_solve_metrics (per:env arena:scratch owner:data elem:8 flags:[readout])
    VbdSolveMetrics,  // vbd_solve_metrics (per:env arena:scratch owner:data elem:2 flags:[readout])
    ContactSolveCounts,  // contact_solve_counts (per:env arena:scratch owner:data elem:2 flags:[readout])
    ContactSolveWorstTerms,  // contact_solve_worst_terms (per:env arena:scratch owner:data elem:160 flags:[readout])
    PairSampleChunks,  // pair_sample_chunks (per:scalar arena:scratch owner:data count:pair_sample_chunk_words)
    BlockDescentScratch,  // block_descent_scratch (per:scalar arena:scratch owner:data count:block_descent_scratch_words)
    VbdElements,  // vbd_elements (per:scalar arena:persistent owner:model count:vbd_elements_per_env)
    VbdIncidenceOffsets,  // vbd_incidence_offsets (per:scalar arena:persistent owner:model count:vbd_vertices_per_env+1)
    VbdIncidence,  // vbd_incidence (per:scalar arena:persistent owner:model count:vbd_incidence_per_env)
    VbdColorVertices,  // vbd_color_vertices (per:scalar arena:persistent owner:model count:vbd_dynamic_vertices_per_env)
    VbdColorSegments,  // vbd_color_segments (per:scalar arena:persistent owner:model count:vbd_colors*2)
    VbdCoarseLevelNodes,  // vbd_coarse_level_nodes (per:scalar arena:persistent owner:model count:vbd_coarse_levels+1)
    VbdCoarseParents,  // vbd_coarse_parents (per:scalar arena:persistent owner:model count:vbd_coarse_levels*vbd_vertices_per_env*3)
    VbdCoarseWeights,  // vbd_coarse_weights (per:scalar arena:persistent owner:model count:vbd_coarse_levels*vbd_vertices_per_env*3)
    VbdCoarseChildOffsets,  // vbd_coarse_child_offsets (per:scalar arena:persistent owner:model count:vbd_coarse_nodes+1)
    VbdCoarseChildren,  // vbd_coarse_children (per:scalar arena:persistent owner:model count:vbd_coarse_children)
    VbdCoarseChildWeights,  // vbd_coarse_child_weights (per:scalar arena:persistent owner:model count:vbd_coarse_children)
    ParticleResponse,  // particle_response (per:particle arena:scratch owner:data)
    ParticleRowImpulse,  // particle_row_impulse (per:particle arena:scratch owner:data)
    VbdFreeRate,  // vbd_free_rate (per:scalar arena:scratch owner:data count:vbd_vertices_per_env*env_count)
    VbdOffset,  // vbd_offset (per:scalar arena:scratch owner:data count:vbd_vertices_per_env*env_count)
    VbdInertia,  // vbd_inertia (per:scalar arena:scratch owner:data count:vbd_vertices_per_env*env_count)
    VbdHistoryVel,  // vbd_history_vel (per:scalar arena:persistent owner:data count:vbd_vertices_per_env*env_count)
    VbdHistoryReady,  // vbd_history_ready (per:env arena:persistent owner:data)
    ParticleKinematicTarget,  // particle_kinematic_target (per:particle arena:persistent owner:data flags:[param])
    OgcContactCount,  // ogc_contact_count (per:env arena:scratch owner:data)
    DatParticleBeta,  // dat_particle_beta (per:particle arena:scratch owner:data flags:[readout])
    DatBodyBeta,  // dat_body_beta (per:body arena:scratch owner:data)
    DatArticBeta,  // dat_artic_beta (per:articulation arena:scratch owner:data)
    DatArticWitness,  // dat_artic_witness (per:articulation arena:scratch owner:data elem:4)
    DatPrevQ,  // dat_prev_q (per:link arena:scratch owner:data)
    DatPrevJointRotation,  // dat_prev_joint_rotation (per:link arena:scratch owner:data)
    DatPrevBasePose,  // dat_prev_base_pose (per:articulation arena:scratch owner:data)
    DatPrevBodyPose,  // dat_prev_body_pose (per:body arena:scratch owner:data)
    DatBodySpeed,  // dat_body_speed (per:body arena:scratch owner:data)
    DatBodyQueryRadius,  // dat_body_query_radius (per:body arena:scratch owner:data)
    DatBodyMotion,  // dat_body_motion (per:body arena:persistent owner:data)
    DatJointMotion,  // dat_joint_motion (per:link arena:persistent owner:data)
    DatJointRate,  // dat_joint_rate (per:link arena:scratch owner:data)
    DatPairKind,  // dat_pair_kind (per:contact_slot arena:scratch owner:data)
    DatPairOwnerA,  // dat_pair_owner_a (per:contact_slot arena:scratch owner:data)
    DatPairOwnerB,  // dat_pair_owner_b (per:contact_slot arena:scratch owner:data)
    DatPairFeatureA,  // dat_pair_feature_a (per:contact_slot arena:scratch owner:data)
    DatPairFeatureB,  // dat_pair_feature_b (per:contact_slot arena:scratch owner:data)
    DatTruncationCount,  // dat_truncation_count (per:env arena:scratch owner:data)
    OgcSourceOffsets,  // ogc_source_offsets (per:scalar arena:scratch owner:data count:ogc_source_count*env_count)
    DatTruncationEnergy,  // dat_truncation_energy (per:env arena:scratch owner:data)
    DatParticleTruncationCount,  // dat_particle_truncation_count (per:env arena:scratch owner:data)
    DatParticleTruncationEnergy,  // dat_particle_truncation_energy (per:env arena:scratch owner:data)
    DatParticleTruncationMomentum,  // dat_particle_truncation_momentum (per:env arena:scratch owner:data)
    DatJointTruncationCount,  // dat_joint_truncation_count (per:env arena:scratch owner:data)
    DatJointTruncationEnergy,  // dat_joint_truncation_energy (per:env arena:scratch owner:data)
    DatBodyTruncationCount,  // dat_body_truncation_count (per:env arena:scratch owner:data)
    DatBodyTruncationEnergy,  // dat_body_truncation_energy (per:env arena:scratch owner:data)
    VbdStep,  // vbd_step (per:scalar arena:scratch owner:data count:vbd_vertices_per_env*env_count)
    VbdRestart,  // vbd_restart (per:scalar arena:persistent owner:data count:vbd_vertices_per_env*env_count)
    DatFailureCount,  // dat_failure_count (per:env arena:scratch owner:data)
    DatQueryLimitCount,  // dat_query_limit_count (per:env arena:scratch owner:data)
    DatFailureWitness,  // dat_failure_witness (per:env arena:scratch owner:data elem:389)
    ContactWarmStartCounts,  // contact_warm_start_counts (per:env arena:scratch owner:data elem:2)
    MeshOgcPairCount,  // mesh_ogc_pair_count (per:env arena:scratch owner:data)
    MeshSdfPairCount,  // mesh_sdf_pair_count (per:env arena:scratch owner:data)
    VbdVelocitySweepCount,  // vbd_velocity_sweep_count (per:env arena:scratch owner:data flags:[readout])
    SolverResidual,  // solver_residual (per:env arena:scratch owner:data elem:4 flags:[readout])
    SolverSweepTrace,  // solver_sweep_trace (per:scalar arena:scratch owner:data elem:4 count:solver_trace_sweeps*env_count flags:[readout])
    SolverWorkTrace,  // solver_work_trace (per:scalar arena:scratch owner:data elem:3 count:solver_trace_sweeps*env_count flags:[readout])
    SolverDenseMotionTrace,  // solver_dense_motion_trace (per:scalar arena:scratch owner:data count:solver_trace_sweeps*env_count flags:[readout])
    BodyMomentumResidual,  // body_momentum_residual (per:body arena:scratch owner:data elem:8 flags:[readout])
    ArticulationMomentumResidual,  // articulation_momentum_residual (per:articulation arena:scratch owner:data elem:8 flags:[readout])
    SolverColorCounts,  // solver_color_counts (per:env arena:scratch owner:data elem:6)
    SolverPhaseTime,  // solver_phase_time (per:env arena:scratch owner:data elem:13)
    DatSurfaceMotion,  // dat_surface_motion (per:scalar arena:scratch owner:data count:particle_surfaces_per_env*env_count)
    EnergyLedger,  // energy_ledger (per:scalar arena:scratch owner:data elem:45 count:integration_substeps*env_count flags:[readout])
    EnergyLedgerSum,  // energy_ledger_sum (per:scalar arena:scratch owner:data elem:45 count:integration_substeps*env_count)
    EnergyLedgerStatus,  // energy_ledger_status (per:scalar arena:scratch owner:data count:integration_substeps*env_count flags:[readout])
    PhysicsStageMetrics,  // physics_stage_metrics (per:scalar arena:scratch owner:data elem:220 count:integration_substeps*env_count flags:[readout])
    ContactAuditCounts,  // contact_audit_counts (per:scalar arena:scratch owner:data elem:8 count:integration_substeps*env_count flags:[readout])
    ContactAuditMetrics,  // contact_audit_metrics (per:scalar arena:scratch owner:data elem:7 count:integration_substeps*env_count flags:[readout])
    EnergyParticleStart,  // energy_particle_start (per:particle arena:scratch owner:data)
    EnergyAeroImpulse,  // energy_aero_impulse (per:particle arena:scratch owner:data)
    EnergyKinematicContactImpulse,  // energy_kinematic_contact_impulse (per:particle arena:scratch owner:data)
    EnergyLinkStartQ,  // energy_link_start_q (per:link arena:scratch owner:data)
    EnergyLinkStartQdot,  // energy_link_start_qdot (per:link arena:scratch owner:data)
    EnergyLinkPose,  // energy_link_pose (per:link arena:scratch owner:data)
    EnergyLinkUnprojectedPose,  // energy_link_unprojected_pose (per:link arena:scratch owner:data)
    EnergyLinkVelocity,  // energy_link_velocity (per:link arena:scratch owner:data)
    VbdForceResidualWork,  // vbd_force_residual_work (per:scalar arena:scratch owner:data count:integration_substeps*env_count flags:[readout])
    MReduced,  // m_reduced (per:articulation_dof2 arena:scratch owner:data)
    MimicRootDof,  // mimic_root_dof (per:articulation_dof arena:scratch owner:data)
    MimicRootScale,  // mimic_root_scale (per:articulation_dof arena:scratch owner:data)
    VbdMembraneStart,  // vbd_membrane_start (per:scalar arena:scratch owner:data count:vbd_elements_per_env*env_count)
    CrbaScratch,  // crba_scratch (per:scalar arena:scratch owner:data count:articulations_per_env*env_count*dofs_per_env*(dofs_per_env+12))
    VbdSolveAudit,  // vbd_solve_audit (per:scalar arena:scratch owner:data elem:20 count:vbd_vertices_per_env*env_count flags:[readout])
    ControlScratch,  // control_scratch (per:articulation_dof arena:scratch owner:data elem:8)
    VbdFreeVelocity,  // vbd_free_velocity (per:scalar arena:scratch owner:data count:vbd_vertices_per_env*env_count)
    ContactRowExtent,  // contact_row_extent (per:env arena:persistent owner:data elem:2)
    ContactCacheExtent,  // contact_cache_extent (per:env arena:persistent owner:data elem:2)
    LinkTreeDepth,  // link_tree_depth (per:link arena:persistent owner:model)
    ArticulationTreeDepth,  // articulation_tree_depth (per:articulation arena:persistent owner:model)
    LinkChildRange,  // link_child_range (per:link arena:persistent owner:model elem:2)
    LinkChildren,  // link_children (per:link arena:persistent owner:model)
    UcontactRowRange,  // ucontact_row_range (per:contact_slot arena:scratch owner:data elem:2 flags:[readout])
    LinkWrench,  // link_wrench (per:link arena:scratch owner:data)
    DatParticleParent,  // dat_particle_parent (per:particle arena:scratch owner:data)
    DatBodyParent,  // dat_body_parent (per:body arena:scratch owner:data)
    DatArticParent,  // dat_artic_parent (per:articulation arena:scratch owner:data)
    Telemetry,  // telemetry (per:scalar arena:scratch owner:data count:telemetry_words flags:[readout])
    JointLawSource,  // joint_law_source (per:link arena:persistent owner:model flags:[param])
    JointLimitReference,  // joint_limit_reference (per:link arena:persistent owner:model elem:7 flags:[param])
    JointFrictionReference,  // joint_friction_reference (per:link arena:persistent owner:model elem:7 flags:[param])
    JointLimitMargin,  // joint_limit_margin (per:link arena:persistent owner:model flags:[param])
    BodyInvweight0,  // body_invweight0 (per:body arena:persistent owner:model elem:2 flags:[param])
    DofInvweight0,  // dof_invweight0 (per:articulation_dof arena:persistent owner:model flags:[param])
    ParticleSurfaceNeighbourOffsets,  // particle_surface_neighbour_offsets (per:scalar arena:persistent owner:model count:particles_per_env+1)
    ParticleSurfaceNeighbours,  // particle_surface_neighbours (per:scalar arena:persistent owner:model count:particle_surface_neighbours_per_env)
    UcontactImpulse,  // ucontact_impulse (per:contact_slot arena:scratch owner:data elem:4 flags:[readout])
    IntervalStateDt,  // interval_state_dt (per:scalar arena:scratch owner:data count:integration_substeps*env_count flags:[readout])
    IntervalParticlePos,  // interval_particle_pos (per:scalar arena:scratch owner:data count:integration_substeps*env_count*particles_per_env flags:[readout])
    IntervalParticleVel,  // interval_particle_vel (per:scalar arena:scratch owner:data count:integration_substeps*env_count*particles_per_env flags:[readout])
    IntervalParticleF,  // interval_particle_F (per:scalar arena:scratch owner:data elem:9 count:integration_substeps*env_count*particles_per_env flags:[readout])
    IntervalParticleC,  // interval_particle_C (per:scalar arena:scratch owner:data elem:9 count:integration_substeps*env_count*particles_per_env flags:[readout])
    IntervalParticlePlasticF,  // interval_particle_plastic_F (per:scalar arena:scratch owner:data elem:9 count:integration_substeps*env_count*particles_per_env flags:[readout])
    IntervalParticlePlastic,  // interval_particle_plastic (per:scalar arena:scratch owner:data count:integration_substeps*env_count*particles_per_env flags:[readout])
    IntervalBodyPose,  // interval_body_pose (per:scalar arena:scratch owner:data count:integration_substeps*env_count*bodies_per_env flags:[readout])
    IntervalBodyLinearVelocity,  // interval_body_linear_velocity (per:scalar arena:scratch owner:data count:integration_substeps*env_count*bodies_per_env flags:[readout])
    IntervalBodyAngularVelocity,  // interval_body_angular_velocity (per:scalar arena:scratch owner:data count:integration_substeps*env_count*bodies_per_env flags:[readout])
    EnergyMpmStartF,  // energy_mpm_start_F (per:scalar arena:scratch owner:data elem:9 count:particles_per_env*env_count)
    EnergyMpmStartPlasticF,  // energy_mpm_start_plastic_F (per:scalar arena:scratch owner:data elem:9 count:particles_per_env*env_count)
    EnergyMpmStartPlastic,  // energy_mpm_start_plastic (per:scalar arena:scratch owner:data count:particles_per_env*env_count)
    EnergyGridEntryMomentum,  // energy_grid_entry_momentum (per:scalar arena:scratch owner:data elem:3 count:mpm_grid_nodes_per_env*env_count)
    EnergyGridStressImpulse,  // energy_grid_stress_impulse (per:scalar arena:scratch owner:data elem:3 count:mpm_grid_nodes_per_env*env_count)
    EnergyGridViscousImpulse,  // energy_grid_viscous_impulse (per:scalar arena:scratch owner:data elem:3 count:mpm_grid_nodes_per_env*env_count)
    EnergyGridFreeVelocity,  // energy_grid_free_velocity (per:scalar arena:scratch owner:data count:mpm_grid_nodes_per_env*env_count)
    EnergyGridPrescribed,  // energy_grid_prescribed (per:scalar arena:scratch owner:data count:mpm_grid_nodes_per_env*env_count)
    EnergyBaseStartPose,  // energy_base_start_pose (per:articulation arena:scratch owner:data)
    EnergyLinkStartRotation,  // energy_link_start_rotation (per:link arena:scratch owner:data)
    EnergyLinkUnprojectedVelocity,  // energy_link_unprojected_velocity (per:link arena:scratch owner:data)
    IntervalQ,  // interval_q (per:scalar arena:scratch owner:data count:integration_substeps*env_count*links_per_env flags:[readout])
    IntervalQdot,  // interval_qdot (per:scalar arena:scratch owner:data count:integration_substeps*env_count*links_per_env flags:[readout])
    IntervalJointRotation,  // interval_joint_rotation (per:scalar arena:scratch owner:data count:integration_substeps*env_count*links_per_env flags:[readout])
    IntervalJointAngularVelocity,  // interval_joint_angular_velocity (per:scalar arena:scratch owner:data count:integration_substeps*env_count*links_per_env flags:[readout])
    IntervalLinkVelocity,  // interval_link_velocity (per:scalar arena:scratch owner:data count:integration_substeps*env_count*links_per_env flags:[readout])
    IntervalBasePose,  // interval_base_pose (per:scalar arena:scratch owner:data count:integration_substeps*env_count*articulations_per_env flags:[readout])
    EnergyGridEntryMass,  // energy_grid_entry_mass (per:scalar arena:scratch owner:data count:mpm_grid_nodes_per_env*env_count)
    EnergyBodyWrench,  // energy_body_wrench (per:body arena:scratch owner:data)
    EnergyBodyStartVelocity,  // energy_body_start_velocity (per:body arena:scratch owner:data)
    EnergyLinkWrench,  // energy_link_wrench (per:link arena:scratch owner:data)
    EnergyLinkStartVelocity,  // energy_link_start_velocity (per:link arena:scratch owner:data)
    BodyGravityCompensation,  // body_gravity_compensation (per:body arena:persistent owner:data flags:[param])
    JointActuatorGravityCompensation,  // joint_actuator_gravity_compensation (per:link arena:persistent owner:model)
    JointGravityForce,  // joint_gravity_force (per:link arena:scratch owner:data flags:[readout])
    EnergyJointStartAngularVelocity,  // energy_joint_start_angular_velocity (per:link arena:scratch owner:data)
    LoopConstraints,  // loop_constraints (per:scalar arena:persistent owner:model elem:40 count:bilateral_loop_count_per_env)
    TendonSites,  // tendon_sites (per:scalar arena:persistent owner:model count:tendon_sites_count)
    TendonWrapGeoms,  // tendon_wrap_geoms (per:scalar arena:persistent owner:model count:tendon_wrap_geoms_count)
    TendonPathItems,  // tendon_path_items (per:scalar arena:persistent owner:model count:tendon_path_items_count)
    TendonDescs,  // tendon_descs (per:scalar arena:persistent owner:model count:spatial_tendons_per_env)
    TendonActuators,  // tendon_actuators (per:scalar arena:persistent owner:model count:tendon_actuators_per_env)
    TendonInvweight0,  // tendon_invweight0 (per:scalar arena:persistent owner:data count:spatial_tendons_per_env*env_count flags:[param])
    TendonCtrl,  // tendon_ctrl (per:scalar arena:persistent owner:data count:tendon_actuators_per_env*env_count flags:[param])
    TendonLength,  // tendon_length (per:scalar arena:scratch owner:data count:spatial_tendons_per_env*env_count flags:[readout])
    TendonVelocity,  // tendon_velocity (per:scalar arena:scratch owner:data count:spatial_tendons_per_env*env_count flags:[readout])
    TendonTension,  // tendon_tension (per:scalar arena:scratch owner:data count:spatial_tendons_per_env*env_count flags:[readout])
    TendonActForce,  // tendon_act_force (per:scalar arena:scratch owner:data count:tendon_actuators_per_env*env_count flags:[readout])
    TendonJacobianA,  // tendon_jacobian_a (per:scalar arena:scratch owner:data count:spatial_tendons_per_env*env_count*dofs_per_env)
    TendonJacobianB,  // tendon_jacobian_b (per:scalar arena:scratch owner:data count:spatial_tendons_per_env*env_count*dofs_per_env)
    TendonRigidJ,  // tendon_rigid_j (per:scalar arena:scratch owner:data count:spatial_tendons_per_env*env_count*12)
    FsdfHeaders,  // fsdf_headers (per:scalar arena:persistent owner:model count:max_fsdf_grids*16)
    FsdfAuxHeaders,  // fsdf_aux_headers (per:scalar arena:persistent owner:model count:max_fsdf_grids*12)
    FsdfCoarseCells,  // fsdf_coarse_cells (per:scalar arena:persistent owner:model count:max_fsdf_coarse_cells)
    FsdfCoarsePhi,  // fsdf_coarse_phi (per:scalar arena:persistent owner:model count:max_fsdf_coarse_phi)
    FsdfBrickBounds,  // fsdf_brick_bounds (per:scalar arena:persistent owner:model count:max_fsdf_bricks)
    FsdfOccupancyL1,  // fsdf_occupancy_l1 (per:scalar arena:persistent owner:model count:max_fsdf_occ_l1_words)
    FsdfOccupancyL0,  // fsdf_occupancy_l0 (per:scalar arena:persistent owner:model count:max_fsdf_occ_l0_words)
    FsdfBricks,  // fsdf_bricks (per:scalar arena:persistent owner:model count:max_fsdf_bricks*512)
    SdfActivePairs,  // sdf_active_pairs (per:scalar arena:scratch owner:data count:max_sdf_active_pairs)
    SdfPairOffsets,  // sdf_pair_offsets (per:scalar arena:scratch owner:data count:env_count_plus_one)
    SdfPairScanScratch,  // sdf_pair_scan_scratch (per:scalar arena:scratch owner:data count:sdf_pair_scan_scratch_bytes)
    NominalLinkInertia,  // nominal_link_inertia (per:scalar arena:persistent owner:model count:links_per_env)
    NominalJointArmature,  // nominal_joint_armature (per:scalar arena:persistent owner:model count:links_per_env)
    NominalJointDamping,  // nominal_joint_damping (per:scalar arena:persistent owner:model count:links_per_env)
    NominalJointFrictionloss,  // nominal_joint_frictionloss (per:scalar arena:persistent owner:model count:links_per_env)
    NominalDriveStiffness,  // nominal_drive_stiffness (per:scalar arena:persistent owner:model count:links_per_env)
    NominalDriveDamping,  // nominal_drive_damping (per:scalar arena:persistent owner:model count:links_per_env)
    NominalDriveForceLimit,  // nominal_drive_force_limit (per:scalar arena:persistent owner:model count:links_per_env)
    NominalMatBuckets,  // nominal_mat_buckets (per:scalar arena:persistent owner:model count:num_material_buckets*22)
    NominalBodyInvMass,  // nominal_body_inv_mass (per:scalar arena:persistent owner:model count:bodies_per_env)
    NominalBodyInvInertia,  // nominal_body_inv_inertia (per:scalar arena:persistent owner:model count:bodies_per_env)
    ResetEnvMask,  // reset_env_mask (per:env arena:scratch owner:data)
    StepControlBlock,  // step_control_block (per:scalar arena:persistent owner:data count:16)
    EnvGravity,  // env_gravity (per:env arena:persistent owner:data flags:[param])
    DrEnvEpisode,  // dr_env_episode (per:env arena:persistent owner:data)
    Count
};

inline constexpr int kFieldCount = static_cast<int>(FieldId::Count);
inline constexpr const char* kFieldNames[kFieldCount] = {
    "q",
    "qdot",
    "link_pose",
    "base_pose",
    "body_pose",
    "body_inv_mass",
    "contact_count",
    "lambda",
    "articulation_bias",
    "m_factor",
    "particle_pos",
    "mat_buckets",
    "mat_index",
    "link_contact_wrench",
    "qddot",
    "tau",
    "link_velocity",
    "joint_rotation",
    "joint_angular_velocity",
    "link_acceleration",
    "link_velocity_bias",
    "link_xup",
    "link_bias_force",
    "joint_motion_subspace",
    "drive_target",
    "drive_stiffness",
    "drive_damping",
    "drive_force_limit",
    "drive_joint_force_limit",
    "snapshot_q",
    "snapshot_qdot",
    "snapshot_link_velocity",
    "snapshot_joint_rotation",
    "snapshot_joint_angular_velocity",
    "snapshot_base_pose",
    "snapshot_body_pose",
    "snapshot_body_linear_velocity",
    "snapshot_body_angular_velocity",
    "reset_env_ids",
    "link_inertia",
    "link_local_pose",
    "link_inertial_frame",
    "joint_axis",
    "parent_offset",
    "joint_type",
    "parent_link",
    "link_body",
    "link_to_articulation",
    "joint_damping",
    "joint_armature",
    "articulation_link_count",
    "articulation_link_offset",
    "foot_shape",
    "body_linear_velocity",
    "body_angular_velocity",
    "body_force",
    "body_torque",
    "body_inv_inertia",
    "body_aabb_lo",
    "body_aabb_hi",
    "pair_count",
    "candidate_pairs",
    "lbvh_nodes",
    "lbvh_morton",
    "lbvh_index",
    "lbvh_visit",
    "lbvh_sortkey",
    "contact_link",
    "contact_point",
    "contact_normal",
    "contact_depth",
    "contact_tangent1",
    "contact_tangent2",
    "contact_material",
    "contact_force",
    "ucontact_count",
    "ucontact_point",
    "ucontact_witness_a",
    "ucontact_witness_b",
    "ucontact_normal",
    "ucontact_depth",
    "row_count",
    "urows",
    "row_contact_response",
    "chain_jacobian",
    "row_reference_velocity_gain",
    "row_invweight",
    "row_compliant_storage",
    "energy_split_forward",
    "energy_split_matrix",
    "energy_row_terms",
    "row_cj_link",
    "row_cj_point",
    "qdot_flat",
    "m",
    "link_composite_inertia",
    "hull_verts",
    "dof_to_link",
    "dof_to_component",
    "shape_table",
    "excluded_pairs",
    "contact_pair_keys",
    "contact_pair_profiles",
    "samp_points",
    "samp_ranges",
    "sdf_headers",
    "sdf_cell_count",
    "sdf_cell_keys",
    "sdf_cell_values",
    "sdf_cell_gradients",
    "particle_prev_pos",
    "particle_vel",
    "particle_inv_mass",
    "particle_v_pre",
    "aero_tri_verts",
    "aero_tri_area",
    "pbf_predicted_pos",
    "rng_state",
    "env_status",
    "obs_buffer",
    "env_terrain_type",
    "env_terrain_difficulty",
    "joint_f",
    "link_geom_kind",
    "link_geom_params",
    "link_geom_local",
    "body_to_link",
    "body_to_articulation",
    "ucontact_a",
    "ucontact_b",
    "ucontact_gen",
    "heights",
    "chain_jacobian_b",
    "row_cj_link_b",
    "row_cj_point_b",
    "row_penetration",
    "qdot_pseudo",
    "link_velocity_pseudo",
    "qdot_pseudo_flat",
    "body_pseudo_linear_velocity",
    "body_pseudo_angular_velocity",
    "particle_pseudo_vel",
    "row_pseudo_lambda",
    "ucontact_a_kind",
    "ucontact_b_kind",
    "snapshot_particle_pos",
    "snapshot_particle_prev_pos",
    "snapshot_particle_vel",
    "grid_mass",
    "grid_momentum",
    "grid_velocity",
    "grid_force",
    "particle_F",
    "particle_C",
    "particle_vol0",
    "particle_plastic",
    "particle_material_id",
    "snapshot_particle_F",
    "snapshot_particle_C",
    "snapshot_particle_plastic",
    "mpm_grid_cell_key",
    "mpm_grid_part_idx",
    "mpm_sort_scratch",
    "mpm_particle_stress",
    "mpm_material_table",
    "grid_body_dp",
    "grid_body_owner",
    "mpm_body_reaction",
    "mpm_body_ang_reaction",
    "joint_frictionloss",
    "joint_stiffness",
    "joint_spring_reference",
    "body_collidable_link",
    "body_collidable_local",
    "body_collidable_body",
    "ucontact_id_pair",
    "ucontact_id_feature",
    "contact_cache_pair",
    "contact_cache_feature",
    "contact_cache_lambda",
    "contact_cache_normal",
    "contact_cache_material",
    "contact_cache_age",
    "contact_cache_snapshot_pair",
    "contact_cache_snapshot_feature",
    "contact_cache_snapshot_lambda",
    "contact_cache_snapshot_normal",
    "contact_cache_snapshot_material",
    "contact_cache_snapshot_age",
    "contact_cache_current_owner",
    "contact_cache_old_keep",
    "joint_limit_lower",
    "joint_limit_upper",
    "joint_limit_flags",
    "mimic_source_link",
    "mimic_multiplier",
    "mimic_offset",
    "joint_limit_impulse",
    "actuator_effort_requested",
    "actuator_effort",
    "actuator_saturated",
    "pair_sort_scratch",
    "task_target",
    "task_rotation_target",
    "task_local_pose",
    "body_inertial_frame",
    "body_world_inv_inertia",
    "step_qdot_flat",
    "step_body_linear_velocity",
    "step_body_angular_velocity",
    "step_particle_velocity",
    "contact_side_a_kind",
    "contact_side_b_kind",
    "contact_side_a_index",
    "contact_side_b_index",
    "aero_particle_offset",
    "aero_particle_count",
    "aero_incident_tri",
    "aero_tri_impulse",
    "body_gyro_residual",
    "body_gyro_iterations",
    "body_gyro_status",
    "lbvh_sort_scratch",
    "contact_cache_scratch",
    "active_row_ids",
    "active_row_count",
    "contact_endpoint_keys",
    "contact_endpoint_count",
    "link_contact_begin",
    "link_contact_end",
    "contact_index_scratch",
    "mesh_surface_info",
    "mesh_triangles",
    "mesh_bvh_nodes",
    "mesh_edge_info",
    "mesh_edges",
    "mesh_edge_nodes",
    "mesh_triangle_edges",
    "mesh_triangle_vertex_owner",
    "mesh_vertex_edge_offsets",
    "mesh_vertex_edges",
    "mesh_vertex_triangle_offsets",
    "mesh_vertex_triangles",
    "mesh_vertex_sources",
    "mesh_edge_sources",
    "mesh_contact_mode",
    "mesh_vertex_reach",
    "step_env_status",
    "step_mpm_body_impulse",
    "step_mpm_body_moment",
    "step_link_impulse",
    "step_link_moment",
    "step_joint_limit_impulse",
    "particle_plastic_F",
    "snapshot_particle_plastic_F",
    "grid_inv_mass",
    "grid_contact_count",
    "grid_contact_offset",
    "ucontact_law",
    "ucontact_friction",
    "grid_contact_attempted",
    "grid_contact_retained",
    "grid_contact_peak",
    "grid_contact_overflow",
    "mpm_boundary_impulse",
    "mpm_boundary_moment",
    "step_mpm_boundary_impulse",
    "step_mpm_boundary_moment",
    "velocity_target",
    "acceleration_target",
    "actuator_noload_speed",
    "task_nullspace_stiffness",
    "task_nullspace_damping",
    "drive_command",
    "drive_dissipation",
    "drive_lower",
    "drive_upper",
    "control_mass",
    "control_factor",
    "control_jacobian",
    "control_response",
    "control_task_map",
    "particle_surface_info",
    "particle_surface_triangles",
    "particle_surface_tree",
    "particle_surface_edge_info",
    "particle_surface_edges",
    "particle_surface_edge_tree",
    "particle_surface_triangle_edges",
    "particle_surface_triangle_vertex_owner",
    "particle_surface_vertex_edge_offsets",
    "particle_surface_vertex_edges",
    "particle_surface_vertex_triangle_offsets",
    "particle_surface_vertex_triangles",
    "particle_surface_thickness",
    "particle_surface_self_thickness",
    "particle_surface_self_contact",
    "particle_half_thickness",
    "particle_self_half_thickness",
    "particle_friction",
    "particle_rest_pos",
    "particle_surface_nodes",
    "particle_surface_edge_nodes",
    "point_endpoint_ranges",
    "point_endpoint_terms",
    "particle_projection_delta",
    "particle_surface_max_speed",
    "grid_pseudo_vel",
    "contact_solve_metrics",
    "vbd_solve_metrics",
    "contact_solve_counts",
    "contact_solve_worst_terms",
    "pair_sample_chunks",
    "block_descent_scratch",
    "vbd_elements",
    "vbd_incidence_offsets",
    "vbd_incidence",
    "vbd_color_vertices",
    "vbd_color_segments",
    "vbd_coarse_level_nodes",
    "vbd_coarse_parents",
    "vbd_coarse_weights",
    "vbd_coarse_child_offsets",
    "vbd_coarse_children",
    "vbd_coarse_child_weights",
    "particle_response",
    "particle_row_impulse",
    "vbd_free_rate",
    "vbd_offset",
    "vbd_inertia",
    "vbd_history_vel",
    "vbd_history_ready",
    "particle_kinematic_target",
    "ogc_contact_count",
    "dat_particle_beta",
    "dat_body_beta",
    "dat_artic_beta",
    "dat_artic_witness",
    "dat_prev_q",
    "dat_prev_joint_rotation",
    "dat_prev_base_pose",
    "dat_prev_body_pose",
    "dat_body_speed",
    "dat_body_query_radius",
    "dat_body_motion",
    "dat_joint_motion",
    "dat_joint_rate",
    "dat_pair_kind",
    "dat_pair_owner_a",
    "dat_pair_owner_b",
    "dat_pair_feature_a",
    "dat_pair_feature_b",
    "dat_truncation_count",
    "ogc_source_offsets",
    "dat_truncation_energy",
    "dat_particle_truncation_count",
    "dat_particle_truncation_energy",
    "dat_particle_truncation_momentum",
    "dat_joint_truncation_count",
    "dat_joint_truncation_energy",
    "dat_body_truncation_count",
    "dat_body_truncation_energy",
    "vbd_step",
    "vbd_restart",
    "dat_failure_count",
    "dat_query_limit_count",
    "dat_failure_witness",
    "contact_warm_start_counts",
    "mesh_ogc_pair_count",
    "mesh_sdf_pair_count",
    "vbd_velocity_sweep_count",
    "solver_residual",
    "solver_sweep_trace",
    "solver_work_trace",
    "solver_dense_motion_trace",
    "body_momentum_residual",
    "articulation_momentum_residual",
    "solver_color_counts",
    "solver_phase_time",
    "dat_surface_motion",
    "energy_ledger",
    "energy_ledger_sum",
    "energy_ledger_status",
    "physics_stage_metrics",
    "contact_audit_counts",
    "contact_audit_metrics",
    "energy_particle_start",
    "energy_aero_impulse",
    "energy_kinematic_contact_impulse",
    "energy_link_start_q",
    "energy_link_start_qdot",
    "energy_link_pose",
    "energy_link_unprojected_pose",
    "energy_link_velocity",
    "vbd_force_residual_work",
    "m_reduced",
    "mimic_root_dof",
    "mimic_root_scale",
    "vbd_membrane_start",
    "crba_scratch",
    "vbd_solve_audit",
    "control_scratch",
    "vbd_free_velocity",
    "contact_row_extent",
    "contact_cache_extent",
    "link_tree_depth",
    "articulation_tree_depth",
    "link_child_range",
    "link_children",
    "ucontact_row_range",
    "link_wrench",
    "dat_particle_parent",
    "dat_body_parent",
    "dat_artic_parent",
    "telemetry",
    "joint_law_source",
    "joint_limit_reference",
    "joint_friction_reference",
    "joint_limit_margin",
    "body_invweight0",
    "dof_invweight0",
    "particle_surface_neighbour_offsets",
    "particle_surface_neighbours",
    "ucontact_impulse",
    "interval_state_dt",
    "interval_particle_pos",
    "interval_particle_vel",
    "interval_particle_F",
    "interval_particle_C",
    "interval_particle_plastic_F",
    "interval_particle_plastic",
    "interval_body_pose",
    "interval_body_linear_velocity",
    "interval_body_angular_velocity",
    "energy_mpm_start_F",
    "energy_mpm_start_plastic_F",
    "energy_mpm_start_plastic",
    "energy_grid_entry_momentum",
    "energy_grid_stress_impulse",
    "energy_grid_viscous_impulse",
    "energy_grid_free_velocity",
    "energy_grid_prescribed",
    "energy_base_start_pose",
    "energy_link_start_rotation",
    "energy_link_unprojected_velocity",
    "interval_q",
    "interval_qdot",
    "interval_joint_rotation",
    "interval_joint_angular_velocity",
    "interval_link_velocity",
    "interval_base_pose",
    "energy_grid_entry_mass",
    "energy_body_wrench",
    "energy_body_start_velocity",
    "energy_link_wrench",
    "energy_link_start_velocity",
    "body_gravity_compensation",
    "joint_actuator_gravity_compensation",
    "joint_gravity_force",
    "energy_joint_start_angular_velocity",
    "loop_constraints",
    "tendon_sites",
    "tendon_wrap_geoms",
    "tendon_path_items",
    "tendon_descs",
    "tendon_actuators",
    "tendon_invweight0",
    "tendon_ctrl",
    "tendon_length",
    "tendon_velocity",
    "tendon_tension",
    "tendon_act_force",
    "tendon_jacobian_a",
    "tendon_jacobian_b",
    "tendon_rigid_j",
    "fsdf_headers",
    "fsdf_aux_headers",
    "fsdf_coarse_cells",
    "fsdf_coarse_phi",
    "fsdf_brick_bounds",
    "fsdf_occupancy_l1",
    "fsdf_occupancy_l0",
    "fsdf_bricks",
    "sdf_active_pairs",
    "sdf_pair_offsets",
    "sdf_pair_scan_scratch",
    "nominal_link_inertia",
    "nominal_joint_armature",
    "nominal_joint_damping",
    "nominal_joint_frictionloss",
    "nominal_drive_stiffness",
    "nominal_drive_damping",
    "nominal_drive_force_limit",
    "nominal_mat_buckets",
    "nominal_body_inv_mass",
    "nominal_body_inv_inertia",
    "reset_env_mask",
    "step_control_block",
    "env_gravity",
    "dr_env_episode",
};
inline constexpr const char* FieldName(FieldId id) {
    return static_cast<int>(id) < kFieldCount ? kFieldNames[static_cast<int>(id)] : "unknown";
}

} // namespace nuka::nk
