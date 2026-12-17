// ---------------------------------------------------------------------------
// nk::Model implementation (plan §3.3).
// ---------------------------------------------------------------------------

#include "nk/model/model.hpp"
#include "nk/model/articulation_tree.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "core/checked_size.hpp"
#include "collision/contact_capacity.hpp"
#include "collision/mesh_surface.hpp"
#include "nk/solve/nk_row.hpp"
#include "nk/solve/vertex_block_hierarchy.hpp"
#include "nk/contact/contact_identity.hpp"
#include "nk/material/hencky_j2.hpp"
#include "nk/readout/interval_state.hpp"
#include "nk/readout/energy_ledger.hpp"
#include "phi/op_schema.hpp"  // phi::kShapeTableRowStride / kSdfHeaderStride (host-safe)
#include "phi/articulation_contract.hpp"

namespace nuka::nk {

phi::Status Model::DownloadFieldStatus(FieldId id, void* destination, uint64_t bytes,
                                      uint64_t byte_offset) const {
    if (device_buffer_ == nullptr || LayoutOf(id).owner != FieldOwner::Model ||
        (destination == nullptr && bytes != 0u)) return phi::Status::InvalidArgument;
    uint64_t total = 0u;
    for (const Segment& segment : ComputeModelSegments(&total)) {
        if (segment.field != id) continue;
        if (byte_offset > segment.bytes || bytes > segment.bytes - byte_offset)
            return phi::Status::InvalidArgument;
        return phi::BufferDownload(device_buffer_, destination, segment.offset + byte_offset, bytes);
    }
    return phi::Status::InvalidArgument;
}

namespace {

constexpr uint64_t kAlign = 256;  // CUDA buffer-type alignment (BufferTypeAlignment).

uint64_t AlignUp(uint64_t v) { return CheckedAlignUp(v, kAlign); }

float CanonicalZero(float value) { return value == 0.0f ? 0.0f : value; }

// Spatial inertia is a 6x6 matrix; derive its float/byte extent from Mat36 so the
// staging loop cannot drift from the device record (replaces bare 36/144).
constexpr size_t kSpatialInertiaFloats = sizeof(Mat36) / sizeof(float);
constexpr size_t kSpatialInertiaBytes  = sizeof(Mat36);

}  // namespace

bool CanonicalizeContactProfileForUpload(const ModelMaterialBucket& source,
                                         ModelMaterialBucket* canonical) {
    if (canonical == nullptr) return false;
    ContactProfileV1 p = source.Profile();
    if (p.schema_version != kContactProfileSchemaVersion ||
        (p.flags & ~kContactProfileSupportedFlags) != 0u ||
        (p.condim != 1u && p.condim != 3u)) return false;
    float* values[] = {&p.mu1, &p.mu2, &p.solref[0], &p.solref[1],
                       &p.solimp[0], &p.solimp[1], &p.solimp[2],
                       &p.solimp[3], &p.solimp[4], &p.solmix,
                       &p.margin, &p.gap, &p.friction_stiffness,
                       &p.solreffriction[0], &p.solreffriction[1]};
    for (float* value : values) {
        if (!std::isfinite(*value)) return false;
        *value = CanonicalZero(*value);
    }
    if (p.mu1 < 0.0f || p.mu2 < 0.0f || p.margin < 0.0f || p.gap < 0.0f)
        return false;
    *canonical = ModelMaterialBucket(p);
    return true;
}

uint64_t ModelCapacities::PerEnvCount(FieldPer per) const {
    switch (per) {
        case FieldPer::Env:            return 1u;
        case FieldPer::Dof:            return dofs_per_env;
        case FieldPer::Link:           return links_per_env;
        case FieldPer::Body:           return bodies_per_env;
        case FieldPer::ContactSlot:    return max_contacts_per_env;
        case FieldPer::RowSlot:        return max_rows_per_env;
        case FieldPer::SlotDof:        return CheckedProduct({max_contacts_per_env, dofs_per_env});
        case FieldPer::RowDof:         return CheckedProduct({max_rows_per_env, dofs_per_env});
        case FieldPer::Particle:       return particles_per_env;
        case FieldPer::EnvDof2:        return CheckedProduct({dofs_per_env, dofs_per_env});
        // Multi-articulation co-residence: per-artic count == articulations_per_env;
        // the per-artic M-tile == articulations_per_env * max_dof^2. At
        // articulations_per_env == 1 these equal PerEnvCount(Env) / PerEnvCount(EnvDof2)
        // EXACTLY (same element count + ordering => the K==1 byte-identity invariant).
        case FieldPer::Articulation:     return articulations_per_env;
        case FieldPer::ArticulationDof2: return CheckedProduct({articulations_per_env, dofs_per_env, dofs_per_env});
        // Per-articulation flat-DOF tile (S3 qdot_flat). At articulations_per_env
        // == 1 this equals dofs_per_env == PerEnvCount(Dof) EXACTLY (same element
        // count + ordering => the K==1 byte-identity invariant for qdot_flat).
        case FieldPer::ArticulationDof:  return CheckedProduct({articulations_per_env, dofs_per_env});
        case FieldPer::AeroTri:          return aero_tris_per_env;
        case FieldPer::Scalar:         return 0u;  // resolved by ElementCount
    }
    return 0u;
}

uint64_t ModelCapacities::ParticleContactReserve(uint32_t grid_particles) const {
    if (bodies_per_env == 0u || grid_particles >= particles_per_env) return 0u;
    return uint64_t{particles_per_env - grid_particles} *
           collision::kBodyParticleContactSlotsPerParticle;
}

uint64_t ModelCapacities::ElementCount(FieldId id) const {
    const FieldLayout& lay = LayoutOf(id);
    for (FieldId field : kEnergyMpmParticleFields)
        if (id == field) return energy_readout && mpm_grid_nodes_per_env > 0u &&
            (field != FieldId::EnergyMpmStartPlasticF || mpm_plastic_state)
            ? CheckedProduct({particles_per_env, env_count}) : 0u;
    for (FieldId field : kEnergyMpmGridFields)
        if (id == field) return energy_readout
            ? CheckedProduct({mpm_grid_nodes_per_env, env_count}) : 0u;
    for (FieldId field : kEnergyArticulationFields)
        if (id == field && !energy_readout) return 0u;
    for (FieldId field : kEnergyLoadFields)
        if (id == field && !energy_readout) return 0u;
    for (FieldId field : kEnergyRowFields)
        if (id == field && !energy_readout) return 0u;
    if (id == FieldId::IntervalStateDt)
        return interval_state_readout ? CheckedProduct({integration_substeps, env_count}) : 0u;
    for (FieldId field : kIntervalParticleFields)
        if (id == field) return interval_state_readout
            ? CheckedProduct({integration_substeps, env_count, particles_per_env}) : 0u;
    for (FieldId field : kIntervalBodyFields)
        if (id == field) return interval_state_readout
            ? CheckedProduct({integration_substeps, env_count, bodies_per_env}) : 0u;
    for (FieldId field : kIntervalLinkFields)
        if (id == field) return interval_state_readout
            ? CheckedProduct({integration_substeps, env_count, links_per_env}) : 0u;
    if (id == FieldId::IntervalBasePose) return interval_state_readout
        ? CheckedProduct({integration_substeps, env_count, articulations_per_env}) : 0u;
    if (!inverse_dynamics_controls &&
        (id == FieldId::ControlMass || id == FieldId::ControlFactor ||
         id == FieldId::ControlJacobian || id == FieldId::ControlResponse ||
         id == FieldId::ControlTaskMap || id == FieldId::ControlScratch)) return 0u;
    if (!articulated_contact_pairs &&
        (id == FieldId::ChainJacobianB || id == FieldId::RowCjPointB)) return 0u;
    // Reserved DAT fields have no storage; scalar compatibility counters remain zero.
    if (id == FieldId::DatParticleBeta || id == FieldId::DatBodyBeta || id == FieldId::DatArticBeta ||
        id == FieldId::DatParticleParent || id == FieldId::DatBodyParent || id == FieldId::DatArticParent ||
        id == FieldId::DatArticWitness || id == FieldId::DatPrevQ || id == FieldId::DatPrevJointRotation ||
        id == FieldId::DatPrevBasePose || id == FieldId::DatPrevBodyPose || id == FieldId::DatBodyMotion ||
        id == FieldId::DatJointMotion || id == FieldId::DatSurfaceMotion || id == FieldId::DatFailureWitness ||
        id == FieldId::DatBodyQueryRadius)
        return 0u;
    if (ogc_contacts_per_env == 0u &&
        (id == FieldId::UcontactWitnessA || id == FieldId::UcontactWitnessB ||
         id == FieldId::DatBodySpeed || id == FieldId::DatJointRate ||
         id == FieldId::DatPairKind || id == FieldId::DatPairOwnerA || id == FieldId::DatPairOwnerB ||
         id == FieldId::DatPairFeatureA || id == FieldId::DatPairFeatureB)) return 0u;
    if (mimic_couplings_per_env == 0u && id == FieldId::MReduced) return 0u;
    if (mpm_grid_nodes_per_env == 0u &&
        (id == FieldId::GridContactAttempted || id == FieldId::GridContactRetained ||
         id == FieldId::GridContactPeak || id == FieldId::GridContactOverflow)) return 0u;
    if (!mpm_plastic_state &&
        (id == FieldId::ParticlePlasticF || id == FieldId::SnapshotParticlePlasticF)) return 0u;
    const bool mpm_reaction = mpm_grid_nodes_per_env != 0u && bodies_per_env != 0u;
    if (integration_substeps <= 1u &&
        (id == FieldId::StepLinkImpulse || id == FieldId::StepLinkMoment ||
         id == FieldId::StepJointLimitImpulse || (id == FieldId::StepEnvStatus && mpm_grid_nodes_per_env == 0u)))
        return 0u;
    if (!mpm_reaction &&
        (id == FieldId::StepMpmBodyImpulse || id == FieldId::StepMpmBodyMoment)) return 0u;
    if (joint_limit_rows_per_env == 0u && id == FieldId::StepJointLimitImpulse) return 0u;
    if (!contact_readout && id == FieldId::UcontactImpulse) return 0u;
    if ((contact_index_scratch_bytes == 0u || !contact_readout) &&
        (id == FieldId::ActiveRowIds || id == FieldId::ActiveRowCount ||
         id == FieldId::ContactEndpointKeys || id == FieldId::ContactEndpointCount ||
         id == FieldId::LinkContactBegin || id == FieldId::LinkContactEnd ||
         id == FieldId::ContactIndexScratch)) return 0u;
    if (!contact_response && id == FieldId::RowContactResponse) return 0u;
    if (aero_tris_per_env == 0u &&
        (id == FieldId::AeroParticleOffset || id == FieldId::AeroParticleCount))
        return 0u;
    // MPM transfer scratch is absent from vertex-block-only worlds. The MPM op is not
    // emitted there, so these per-particle buffers must stay byte-inert just like
    // the scalar CUB workspace that owns their lifetime.
    if (mpm_grid_sort_scratch_bytes == 0u &&
        (id == FieldId::MpmGridCellKey || id == FieldId::MpmGridPartIdx ||
         id == FieldId::MpmParticleStress)) {
        return 0u;
    }
    if (vbd_vertices_per_env == 0u &&
        (id == FieldId::ParticleResponse || id == FieldId::ParticleRowImpulse ||
         id == FieldId::VbdHistoryReady)) return 0u;
    if (lay.per == FieldPer::Scalar) {
        if (id == FieldId::EnergyLedger || id == FieldId::EnergyLedgerSum || id == FieldId::EnergyLedgerStatus ||
            id == FieldId::VbdForceResidualWork || id == FieldId::PhysicsStageMetrics ||
            id == FieldId::ContactAuditCounts || id == FieldId::ContactAuditMetrics)
            return CheckedProduct({integration_substeps, env_count});
        if (id == FieldId::SolverSweepTrace || id == FieldId::SolverWorkTrace || id == FieldId::SolverDenseMotionTrace)
            return CheckedProduct({solver_trace_sweeps, env_count});
        if (id == FieldId::OgcSourceOffsets)
            return ogc_contacts_per_env > 0u
                ? CheckedProduct({uint64_t{particles_per_env} + particle_surface_edges_per_env +
                    ((mesh_vertex_source_count > 0u || mesh_edge_source_count > 0u)
                        ? uint64_t{particles_per_env} + particle_surface_edges_per_env +
                          mesh_vertex_source_count + mesh_edge_source_count : 0u), env_count}) : 0u;
        if (id == FieldId::VbdElements) return vbd_elements_per_env;
        if (id == FieldId::VbdIncidenceOffsets)
            return vbd_vertices_per_env > 0u ? uint64_t{vbd_vertices_per_env} + 1u : 0u;
        if (id == FieldId::VbdIncidence) return vbd_incidence_per_env;
        if (id == FieldId::VbdColorVertices) return vbd_dynamic_vertices_per_env;
        if (id == FieldId::VbdColorSegments) return uint64_t{vbd_colors} * 2u;
        if (id == FieldId::VbdCoarseLevelNodes)
            return vbd_coarse_levels > 0u ? uint64_t{vbd_coarse_levels} + 1u : 0u;
        if (id == FieldId::VbdCoarseParents || id == FieldId::VbdCoarseWeights)
            return CheckedProduct({vbd_coarse_levels, vbd_vertices_per_env, kVbdCoarseParents});
        if (id == FieldId::VbdCoarseChildOffsets)
            return vbd_coarse_nodes > 0u ? uint64_t{vbd_coarse_nodes} + 1u : 0u;
        if (id == FieldId::VbdCoarseChildren || id == FieldId::VbdCoarseChildWeights)
            return vbd_coarse_children;
        if (id == FieldId::VbdFreeRate || id == FieldId::VbdFreeVelocity ||
            id == FieldId::VbdOffset || id == FieldId::VbdInertia ||
            id == FieldId::VbdHistoryVel ||
            id == FieldId::VbdStep || id == FieldId::VbdRestart || id == FieldId::VbdSolveAudit)
            return CheckedProduct({vbd_vertices_per_env, env_count});
        if (id == FieldId::ParticleSurfaceInfo || id == FieldId::ParticleSurfaceEdgeInfo ||
            id == FieldId::ParticleSurfaceThickness || id == FieldId::ParticleSurfaceSelfThickness ||
            id == FieldId::ParticleSurfaceSelfContact) return particle_surfaces_per_env;
        if (id == FieldId::ParticleHalfThickness || id == FieldId::ParticleSelfHalfThickness ||
            id == FieldId::ParticleFriction ||
            id == FieldId::ParticleRestPos) return particles_per_env;
        if (id == FieldId::ParticleSurfaceTriangles ||
            id == FieldId::ParticleSurfaceTriangleEdges ||
            id == FieldId::ParticleSurfaceTriangleVertexOwner ||
            id == FieldId::ParticleSurfaceVertexTriangles)
            return uint64_t{particle_surface_triangles} * 3u;
        if (id == FieldId::ParticleSurfaceVertexEdges)
            return uint64_t{particle_surface_edges_per_env} * 2u;
        if (id == FieldId::ParticleSurfaceVertexEdgeOffsets)
            return particle_surface_edges_per_env > 0u ? uint64_t{particles_per_env} + 1u : 0u;
        if (id == FieldId::ParticleSurfaceVertexTriangleOffsets)
            return particle_surface_triangles > 0u ? uint64_t{particles_per_env} + 1u : 0u;
        if (id == FieldId::ParticleSurfaceNeighbourOffsets)
            return particle_surfaces_per_env > 0u ? uint64_t{particles_per_env} + 1u : 0u;
        if (id == FieldId::ParticleSurfaceNeighbours) return particle_surface_neighbours_per_env;
        if (id == FieldId::ParticleSurfaceTree) return particle_surface_nodes_per_env;
        if (id == FieldId::ParticleSurfaceEdges) return particle_surface_edges_per_env;
        if (id == FieldId::ParticleSurfaceEdgeTree) return particle_surface_edge_nodes_per_env;
        if (id == FieldId::ParticleSurfaceNodes)
            return point_endpoints_per_env > 0u || vbd_vertices_per_env > 0u
                ? CheckedProduct({particle_surface_nodes_per_env, env_count}) : 0u;
        if (id == FieldId::ParticleSurfaceEdgeNodes)
            return CheckedProduct({particle_surface_edge_nodes_per_env, env_count});
        if (id == FieldId::ParticleSurfaceMaxSpeed)
            return point_endpoints_per_env > 0u || vbd_vertices_per_env > 0u
                ? CheckedProduct({particle_surfaces_per_env, env_count}) : 0u;
        if (id == FieldId::PointEndpointRanges) return CheckedProduct({point_endpoints_per_env, env_count});
        if (id == FieldId::PointEndpointTerms) return CheckedProduct({point_endpoint_terms_per_env, env_count});
        if (id == FieldId::VbdMembraneStart) return CheckedProduct({vbd_elements_per_env, env_count});
        if (id == FieldId::CrbaScratch)
            return CheckedProduct({articulations_per_env, env_count, dofs_per_env, uint64_t{dofs_per_env} + 12u});
        // Symbolic scalar counts require an explicit field-specific extent.
        // Unresolved fields are rejected instead of allocating a smaller buffer.
        if (id == FieldId::MatBuckets) {
            return static_cast<uint64_t>(num_material_buckets) *
                   ModelMaterialBucket::kValueCount * env_count;
        }
        if (id == FieldId::NominalLinkInertia || id == FieldId::NominalJointArmature ||
            id == FieldId::NominalJointDamping || id == FieldId::NominalJointFrictionloss ||
            id == FieldId::NominalDriveStiffness || id == FieldId::NominalDriveDamping ||
            id == FieldId::NominalDriveForceLimit) {
            return links_per_env;
        }
        if (id == FieldId::NominalMatBuckets) {
            return static_cast<uint64_t>(num_material_buckets) * ModelMaterialBucket::kValueCount;
        }
        if (id == FieldId::NominalBodyInvMass || id == FieldId::NominalBodyInvInertia) {
            return bodies_per_env;
        }
        if (id == FieldId::StepControlBlock) {
            return 16u;
        }
        if (id == FieldId::FootShape) return uint64_t{foot_shape_count} * 5u;
        // L1-c: FieldId::UnionSlots staging size was DELETED with the field.
        if (id == FieldId::HullVerts) {
            // GLOBAL convex-hull vertex pool, xyz packed.
            return static_cast<uint64_t>(max_hull_verts) * 3ull;
        }
        if (id == FieldId::MeshSurfaceInfo || id == FieldId::MeshEdgeInfo ||
            id == FieldId::MeshVertexReach)
            return max_mesh_triangles > 0u ? max_bodies_total : 0u;
        if (id == FieldId::MeshTriangles || id == FieldId::MeshTriangleEdges ||
            id == FieldId::MeshTriangleVertexOwner || id == FieldId::MeshVertexTriangles)
            return static_cast<uint64_t>(max_mesh_triangles) * 3u;
        if (id == FieldId::MeshVertexEdges) return static_cast<uint64_t>(max_mesh_edges) * 2u;
        if (id == FieldId::MeshVertexEdgeOffsets)
            return max_mesh_edges > 0u ? uint64_t{max_hull_verts} + 1u : 0u;
        if (id == FieldId::MeshVertexTriangleOffsets)
            return max_mesh_triangles > 0u ? uint64_t{max_hull_verts} + 1u : 0u;
        if (id == FieldId::MeshBvhNodes) return max_mesh_bvh_nodes;
        if (id == FieldId::MeshEdges) return max_mesh_edges;
        if (id == FieldId::MeshEdgeNodes) return max_mesh_edge_nodes;
        if (id == FieldId::MeshVertexSources) return mesh_vertex_source_count;
        if (id == FieldId::MeshEdgeSources) return mesh_edge_source_count;
        if (id == FieldId::MeshContactMode) return max_bodies_total;
        // M5 pair-driven / SDF GLOBAL tables (per-env template, base-relative).
        // R1: the shape_table record GREW 8 -> 10 f32/row (appended body_id +
        // group). L-RECON-D: it GREW 10 -> 12 f32/row (appended the per-shape
        // hull slice hull_vert_offset/hull_vert_count); the unpack of lanes
        // 0..9 stays byte-identical (the new lanes default 0 for hull-free rows).
        if (id == FieldId::ShapeTable) {
            return static_cast<uint64_t>(max_bodies_total) * phi::kShapeTableRowStride;
        }
        if (id == FieldId::ExcludedPairs) {
            return static_cast<uint64_t>(max_excluded_pairs);
        }
        if (id == FieldId::ContactPairKeys || id == FieldId::ContactPairProfiles) {
            return static_cast<uint64_t>(max_contact_pairs);
        }
        if (id == FieldId::SampPoints) {
            return static_cast<uint64_t>(max_samp_points) * 3ull;
        }
        if (id == FieldId::SampRanges) {
            return static_cast<uint64_t>(max_bodies_total) * 2ull;
        }
        if (id == FieldId::SdfHeaders) {
            return static_cast<uint64_t>(max_sdf_grids) * phi::kSdfHeaderStride;
        }
        if (id == FieldId::SdfCellCount) {
            return static_cast<uint64_t>(max_sdf_grids);
        }
        if (id == FieldId::SdfCellKeys || id == FieldId::SdfCellValues ||
            id == FieldId::SdfCellGradients) {
            return static_cast<uint64_t>(max_sdf_cells);
        }
        if (id == FieldId::FsdfHeaders) {
            return static_cast<uint64_t>(max_fsdf_grids) * collision::sdf::kFineSdfHeaderWords;
        }
        if (id == FieldId::FsdfAuxHeaders) {
            return static_cast<uint64_t>(max_fsdf_grids) * collision::sdf::kFineSdfAuxHeaderWords;
        }
        if (id == FieldId::FsdfCoarseCells) return static_cast<uint64_t>(max_fsdf_coarse_cells);
        if (id == FieldId::FsdfCoarsePhi) return static_cast<uint64_t>(max_fsdf_coarse_phi);
        if (id == FieldId::FsdfBrickBounds) return static_cast<uint64_t>(max_fsdf_bricks);
        if (id == FieldId::FsdfOccupancyL1) return static_cast<uint64_t>(max_fsdf_occ_l1_words);
        if (id == FieldId::FsdfOccupancyL0) return static_cast<uint64_t>(max_fsdf_occ_l0_words);
        if (id == FieldId::FsdfBricks) {
            return static_cast<uint64_t>(max_fsdf_bricks) * collision::sdf::kFineSdfBrickVoxels;
        }
        if (id == FieldId::SdfActivePairs) return static_cast<uint64_t>(max_sdf_active_pairs);
        if (id == FieldId::SdfPairOffsets) {
            return max_sdf_active_pairs > 0u ? static_cast<uint64_t>(env_count) + 1u : 0u;
        }
        if (id == FieldId::SdfPairScanScratch) return sdf_pair_scan_scratch_bytes;
        if (id == FieldId::PairSortScratch) {
            return pair_sort_scratch_bytes;
        }
        if (id == FieldId::LbvhSortScratch) return lbvh_sort_scratch_bytes;
        if (id == FieldId::ContactCacheScratch) return contact_cache_scratch_bytes;
        if (id == FieldId::ContactIndexScratch) return contact_index_scratch_bytes;
        if (id == FieldId::PairSampleChunks) return pair_sample_chunk_words;
        if (id == FieldId::BlockDescentScratch) return block_descent_scratch_words;
        if (id == FieldId::Telemetry) return 0u;  // owned by the world while a mask is set
        // MLS-MPM background grid node fields: per-env nodes x env_count (the keys
        // are env-offset, so each env owns a private node span). 0 for a non-MPM world.
        // grid_body_dp/grid_body_owner share the per-node extent (the body-BC handoff).
        if (id == FieldId::GridForce || id == FieldId::GridBodyDp || id == FieldId::GridBodyOwner) {
            return 0u;  // Force and single-owner projection buffers have no consumers.
        }
        if (id == FieldId::GridMass || id == FieldId::GridMomentum ||
            id == FieldId::GridVelocity || id == FieldId::GridPseudoVel ||
            id == FieldId::GridInvMass) {
            return static_cast<uint64_t>(mpm_grid_nodes_per_env) *
                   static_cast<uint64_t>(env_count);
        }
        if (id == FieldId::GridContactCount || id == FieldId::GridContactOffset)
            return mpm_grid_nodes_per_env > 0u ? CheckedProduct({particles_per_env, env_count}) : 0u;
        // MLS-MPM P2G deterministic-gather scratch (u8 bytes): sized by World
        // construct; 0 for a non-MPM world.
        if (id == FieldId::MpmSortScratch) {
            return mpm_grid_sort_scratch_bytes;
        }
        if (id == FieldId::MpmBoundaryImpulse || id == FieldId::MpmBoundaryMoment ||
            id == FieldId::StepMpmBoundaryImpulse || id == FieldId::StepMpmBoundaryMoment)
            return mpm_grid_nodes_per_env > 0u ? uint64_t{kMpmBoundaryCount} * env_count : 0u;
        // MLS-MPM material table (flat f32 pool, like mat_buckets): rows x stride
        // via the named constant (never a magic literal). 0 for a non-MPM world.
        if (id == FieldId::MpmMaterialTable) {
            return static_cast<uint64_t>(mpm_material_count) * MpmMaterial::kValueCount;
        }
        // obs_buffer: the cook-derived per-env observation width x env_count (the
        // symbolic fields.yaml count "obs_width*env_count"). 0 obs_width is a flat
        // per-env row so the readout has a defined (empty) destination.
        if (id == FieldId::ObsBuffer) {
            return static_cast<uint64_t>(obs_width) *
                   static_cast<uint64_t>(env_count);
        }
        // H1 (general contact pipeline Phase 0): the GLOBAL heightfield grid pool
        // (shared by every env; the heightfield is a static collidable). 0 cells
        // for every current scene (no cook fills it yet) -> a zero-byte segment.
        if (id == FieldId::Heights) {
            return static_cast<uint64_t>(max_heightfield_cells);
        }
        if (id == FieldId::LoopConstraints) {
            return static_cast<uint64_t>(bilateral_loop_count_per_env);
        }
        // LBVH per-env Karras tree: (2N-1) nodes/env (N = bodies_per_env), 9 f32
        // lanes/node, env_count envs. The kernel strides by env*(2N-1) so the
        // array MUST be env_count*(2N-1) nodes (the prior per:body N-node sizing
        // undersized it by N-1 nodes/env). N<2 -> no tree -> 0 nodes (the build
        // early-exits for N<2). 9 f32/node packs the LbvhNode {3 i32 + 6 f32}.
        if (id == FieldId::LbvhNodes) {
            const uint32_t n = max_bodies_total;
            const uint64_t nodes_per_env = (n >= 2u) ? (2ull * n - 1ull) : 0ull;
            return CheckedProduct({nodes_per_env, 9u, env_count});
        }
        if (id == FieldId::TendonSites) return tendon_sites_count;
        if (id == FieldId::TendonWrapGeoms) return tendon_wrap_geoms_count;
        if (id == FieldId::TendonPathItems) return tendon_path_items_count;
        if (id == FieldId::TendonDescs) return spatial_tendons_per_env;
        if (id == FieldId::TendonActuators) return tendon_actuators_per_env;
        if (id == FieldId::TendonInvweight0 || id == FieldId::TendonLength ||
            id == FieldId::TendonVelocity || id == FieldId::TendonTension) {
            return CheckedProduct({spatial_tendons_per_env, env_count});
        }
        if (id == FieldId::TendonCtrl || id == FieldId::TendonActForce) {
            return CheckedProduct({tendon_actuators_per_env, env_count});
        }
        if (id == FieldId::TendonJacobianA) {
            return CheckedProduct({spatial_tendons_per_env, env_count, dofs_per_env});
        }
        if (id == FieldId::TendonJacobianB) {
            return spatial_tendon_dual_artic
                ? CheckedProduct({spatial_tendons_per_env, env_count, dofs_per_env}) : 0u;
        }
        if (id == FieldId::TendonRigidJ) {
            return spatial_tendon_has_rigid
                ? CheckedProduct({spatial_tendons_per_env, env_count, 12u}) : 0u;
        }
        throw std::logic_error("ModelCapacities::ElementCount: unresolved scalar field");
    }
    const uint64_t per_env = PerEnvCount(lay.per);
    return CheckedProduct({per_env, env_count});
}

std::vector<Model::Segment> Model::ComputeModelSegments(uint64_t* total_bytes) const {
    std::vector<Segment> segs;
    uint64_t offset = 0;
    for (int i = 0; i < kFieldCount; ++i) {
        const FieldId id = static_cast<FieldId>(i);
        const FieldLayout& lay = LayoutOf(id);
        if (lay.owner != FieldOwner::Model) {
            continue;
        }
        const uint64_t count = capacities.ElementCount(id);
        const uint64_t bytes = CheckedProduct({count, lay.elem_size});
        const uint64_t aligned_off = AlignUp(offset);
        segs.push_back(Segment{id, aligned_off, bytes});
        offset = CheckedAdd(aligned_off, bytes);
    }
    if (total_bytes != nullptr) {
        *total_bytes = AlignUp(offset);
    }
    return segs;
}

namespace {

// memcpy one element repeatedly: dst[i] = src for i in [0, n). Used to stamp a
// per-link template value across replicas (env-major tiling, the EXACT layout
// ReplicateArticulationHostState's TileConcat produces).
template <typename T>
void StampPerLink(uint8_t* dst, const std::vector<T>& tpl, uint32_t links,
                  uint32_t envs, size_t elem_size) {
    for (uint32_t e = 0; e < envs; ++e) {
        for (uint32_t l = 0; l < links && l < tpl.size(); ++l) {
            std::memcpy(dst + (static_cast<size_t>(e) * links + l) * elem_size,
                        &tpl[l], elem_size);
        }
    }
}

// Stages the offsets or entries of a vertex-major incidence over element ranges
// {vertex offset, first element, count}; ranges sharing a first element are cooked once.
template <typename VertexOf>
void StageVertexIncidence(uint8_t* dst, uint64_t bytes, bool offsets, uint64_t vertices,
                          const std::vector<std::array<uint32_t, 3>>& ranges, uint32_t slots,
                          uint32_t shift, const VertexOf& vertex_of) {
    std::vector<uint32_t> start(vertices + 1u, 0u), entries;
    std::vector<std::array<uint32_t, 3>> unique;
    for (const auto& range : ranges)
        if (range[2] > 0u && std::none_of(unique.begin(), unique.end(),
                [&](const auto& seen) { return seen[1] == range[1]; })) unique.push_back(range);
    std::sort(unique.begin(), unique.end(),
              [](const auto& a, const auto& b) { return a[1] < b[1]; });
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            for (uint64_t v = 0u; v < vertices; ++v) start[v + 1u] += start[v];
            entries.resize(start[vertices]);
        }
        std::vector<uint32_t> cursor(start.begin(), start.end() - 1);
        for (const auto& range : unique)
            for (uint32_t element = range[1]; element < range[1] + range[2]; ++element)
                for (uint32_t slot = 0u; slot < slots; ++slot) {
                    const uint64_t vertex = uint64_t{range[0]} + vertex_of(element, slot);
                    if (vertex >= vertices) continue;
                    if (pass == 0) ++start[vertex + 1u];
                    else entries[cursor[vertex]++] = element << shift | slot;
                }
    }
    const auto& source = offsets ? start : entries;
    std::memcpy(dst, source.data(), std::min<uint64_t>(bytes, source.size() * sizeof(uint32_t)));
}

}  // namespace

void Model::StageModelField(FieldId id, const Segment& seg,
                            std::vector<uint8_t>& host) const {
    // M3b: the REAL transcription of the cook-constant tables into the packed
    // section. Per-link tables tile env-major (replica e at [e*L, (e+1)*L)) —
    // value-identical to ReplicateArticulationHostState's TileConcat; the two
    // index tables (link_to_articulation, articulation_link_offset) get the
    // per-replica offset exactly as TileConcatOffset does. Sections this model
    // does not populate stay zero.
    uint8_t* dst = host.data() + seg.offset;
    const ModelArticulation& a = articulation;
    const uint32_t L = capacities.links_per_env;
    const uint32_t E = capacities.env_count;
    if (seg.bytes == 0) {
        return;
    }
    switch (id) {
        case FieldId::LinkInertia: {
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t l = 0; l < L; ++l) {
                    if ((static_cast<size_t>(l) + 1) * kSpatialInertiaFloats <=
                        a.link_inertia_spatial.size()) {
                        std::memcpy(
                            dst + (static_cast<size_t>(e) * L + l) * kSpatialInertiaBytes,
                            a.link_inertia_spatial.data() +
                                static_cast<size_t>(l) * kSpatialInertiaFloats,
                            kSpatialInertiaBytes);
                    }
                }
            }
            break;
        }
        case FieldId::LinkLocalPose:
            StampPerLink(dst, a.link_local_pose, L, E, sizeof(math::Transform));
            break;
        case FieldId::LinkInertialFrame:
            StampPerLink(dst, a.link_inertial_frame, L, E, sizeof(math::Transform));
            break;
        case FieldId::JointAxis:
            StampPerLink(dst, a.joint_axis, L, E, sizeof(math::Vec3));
            break;
        case FieldId::ParentOffset:
            StampPerLink(dst, a.parent_offset, L, E, sizeof(math::Vec3));
            break;
        case FieldId::JointType:
            StampPerLink(dst, a.joint_type, L, E, sizeof(uint8_t));
            break;
        case FieldId::ParentLink:
            // articulation-LOCAL parent indices (the ~0u root sentinel included)
            // tile unchanged — the kernels compute global = offset + parent.
            StampPerLink(dst, a.parent_link, L, E, sizeof(uint32_t));
            break;
        case FieldId::LinkTreeDepth:
        case FieldId::ArticulationTreeDepth:
        case FieldId::LinkChildRange:
        case FieldId::LinkChildren: {
            const auto tree = BuildArticulationTree(a.parent_link);
            if (id == FieldId::LinkTreeDepth) {
                StampPerLink(dst, tree.depth, L, E, sizeof(uint32_t));
            } else if (id == FieldId::ArticulationTreeDepth) {
                StampPerLink(dst, tree.max_depth, capacities.articulations_per_env, E, sizeof(uint32_t));
            } else {
                auto* p = reinterpret_cast<uint32_t*>(dst);
                for (uint32_t env = 0u; env < E; ++env) {
                    for (uint32_t link = 0u; link < L; ++link) {
                        const uint32_t global = env * L + link;
                        if (id == FieldId::LinkChildren) {
                            p[global] = env * L + tree.children[link];
                        } else {
                            p[2u * global] = env * L + tree.child_range[link][0];
                            p[2u * global + 1u] = env * L + tree.child_range[link][1];
                        }
                    }
                }
            }
            break;
        }
        case FieldId::LinkBody:
            StampPerLink(dst, a.link_body, L, E, sizeof(uint32_t));
            break;
        case FieldId::LinkToArticulation: {
            // Multi-articulation co-residence: link l of replica e belongs to GLOBAL
            // articulation (e * K + local_artic_of_link[l]), where K ==
            // articulations_per_env. The template-local link->artic map is
            // a.link_to_articulation (built by BuildArticulationHostState over ALL
            // co-resident topologies). The +e*K term is the per-replica articulation
            // offset (the TileConcatOffset stride). At K==1 local_artic is always 0,
            // so this reduces EXACTLY to p[e*L+l] = e (the prior 1-artic byte layout).
            auto* p = reinterpret_cast<uint32_t*>(dst);
            const uint32_t K = capacities.articulations_per_env;
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t l = 0; l < L; ++l) {
                    const uint32_t local_artic =
                        l < a.link_to_articulation.size() ? a.link_to_articulation[l] : 0u;
                    p[static_cast<size_t>(e) * L + l] = e * K + local_artic;
                }
            }
            break;
        }
        case FieldId::JointDamping:
            StampPerLink(dst, a.joint_damping, L, E, sizeof(float));
            break;
        case FieldId::JointArmature:
            StampPerLink(dst, a.joint_armature, L, E, sizeof(float));
            break;
        case FieldId::JointActuatorGravityCompensation:
            StampPerLink(dst, a.joint_actuator_gravity_compensation, L, E, sizeof(uint32_t));
            break;
        case FieldId::JointFrictionloss:
            StampPerLink(dst, a.joint_frictionloss, L, E, sizeof(float));
            break;
        case FieldId::JointStiffness:
            StampPerLink(dst, a.joint_stiffness, L, E, sizeof(float));
            break;
        case FieldId::JointSpringReference:
            StampPerLink(dst, a.joint_spring_reference, L, E, sizeof(float));
            break;
        case FieldId::JointLawSource:
            StampPerLink(dst, a.joint_law_source, L, E, sizeof(uint32_t));
            break;
        case FieldId::JointLimitReference:
            StampPerLink(dst, a.joint_limit_reference, L, E, sizeof(constraint::SolverReference));
            break;
        case FieldId::JointFrictionReference:
            StampPerLink(dst, a.joint_friction_reference, L, E, sizeof(constraint::SolverReference));
            break;
        case FieldId::JointLimitMargin:
            StampPerLink(dst, a.joint_limit_margin, L, E, sizeof(float));
            break;
        case FieldId::JointLimitLower:
            StampPerLink(dst, a.joint_limit_lower, L, E, sizeof(float));
            break;
        case FieldId::JointLimitUpper:
            StampPerLink(dst, a.joint_limit_upper, L, E, sizeof(float));
            break;
        case FieldId::JointLimitFlags:
            StampPerLink(dst, a.joint_limit_flags, L, E, sizeof(uint8_t));
            break;
        case FieldId::MimicSourceLink: {
            auto* p = reinterpret_cast<uint32_t*>(dst);
            for (uint32_t e = 0u; e < E; ++e) {
                for (uint32_t l = 0u; l < L; ++l) {
                    const uint32_t source = l < a.mimic_source_link.size()
                        ? a.mimic_source_link[l] : ~0u;
                    p[static_cast<size_t>(e) * L + l] = source < L ? e * L + source : ~0u;
                }
            }
            break;
        }
        case FieldId::MimicMultiplier:
            StampPerLink(dst, a.mimic_multiplier, L, E, sizeof(float));
            break;
        case FieldId::MimicOffset:
            StampPerLink(dst, a.mimic_offset, L, E, sizeof(float));
            break;
        case FieldId::ArticulationLinkCount: {
            // K entries per replica (one per co-resident articulation). The per-dog
            // link counts come from a.articulation_link_count; the per-replica term
            // is none (a count is replica-invariant). At K==1 a.articulation_link_count
            // == { L }, so this reduces to p[e] = L (the prior per:env byte layout).
            auto* p = reinterpret_cast<uint32_t*>(dst);
            const uint32_t K = capacities.articulations_per_env;
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t k = 0; k < K; ++k) {
                    p[static_cast<size_t>(e) * K + k] =
                        k < a.articulation_link_count.size() ? a.articulation_link_count[k]
                                                             : (K == 1u ? L : 0u);
                }
            }
            break;
        }
        case FieldId::ArticulationLinkOffset: {
            // K entries per replica. Each dog's flat link offset is its template-local
            // offset (a.articulation_link_offset[k]) PLUS the per-replica e*L shift
            // (the device link arrays are env-major at stride L == total links/env --
            // the documented TileConcatOffset pattern, stride = total link count). At
            // K==1 a.articulation_link_offset == { 0 }, so this reduces to p[e] = e*L
            // (the prior per:env byte layout).
            auto* p = reinterpret_cast<uint32_t*>(dst);
            const uint32_t K = capacities.articulations_per_env;
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t local_off =
                        k < a.articulation_link_offset.size() ? a.articulation_link_offset[k]
                                                              : 0u;
                    p[static_cast<size_t>(e) * K + k] = e * L + local_off;
                }
            }
            break;
        }
        case FieldId::FootShape: {
            // GLOBAL table: 5 packed scalars per slot {link bits, off.xyz, radius}.
            auto* p = reinterpret_cast<float*>(dst);
            for (uint32_t f = 0; f < feet.size(); ++f) {
                uint32_t link_bits = feet[f].calf_local_link;
                std::memcpy(&p[static_cast<size_t>(f) * 5 + 0], &link_bits, 4);
                p[static_cast<size_t>(f) * 5 + 1] = feet[f].local_offset.x;
                p[static_cast<size_t>(f) * 5 + 2] = feet[f].local_offset.y;
                p[static_cast<size_t>(f) * 5 + 3] = feet[f].local_offset.z;
                p[static_cast<size_t>(f) * 5 + 4] = feet[f].radius;
            }
            break;
        }
        // L1-c: FieldId::UnionSlots staging was DELETED (the union_slots MODEL
        // field is gone). The ONE general path carries no slot template.
        case FieldId::HullVerts: {
            if (!hull_verts.empty()) {
                const size_t n = hull_verts.size() < static_cast<size_t>(
                                     capacities.max_hull_verts) * 3u
                                     ? hull_verts.size()
                                     : static_cast<size_t>(capacities.max_hull_verts) * 3u;
                std::memcpy(dst, hull_verts.data(), n * sizeof(float));
            }
            break;
        }
        case FieldId::ParticleSurfaceInfo:
            if (!particles.surface_info.empty()) std::memcpy(dst, particles.surface_info.data(),
                particles.surface_info.size() * sizeof(collision::MeshSurfaceInfo));
            break;
        case FieldId::ParticleSurfaceTriangles:
            if (!particles.surface_triangles.empty()) std::memcpy(dst, particles.surface_triangles.data(),
                particles.surface_triangles.size() * sizeof(uint32_t));
            break;
        case FieldId::ParticleSurfaceTree:
            if (!particles.surface_tree.empty()) std::memcpy(dst, particles.surface_tree.data(),
                particles.surface_tree.size() * sizeof(collision::MeshBvhNode));
            break;
        case FieldId::ParticleSurfaceEdgeInfo:
            if (!particles.surface_edge_info.empty()) std::memcpy(dst, particles.surface_edge_info.data(),
                particles.surface_edge_info.size() * sizeof(collision::MeshEdgeInfo));
            break;
        case FieldId::ParticleSurfaceEdges:
            if (!particles.surface_edges.empty()) std::memcpy(dst, particles.surface_edges.data(),
                particles.surface_edges.size() * sizeof(collision::MeshEdge));
            break;
        case FieldId::ParticleSurfaceEdgeTree:
            if (!particles.surface_edge_tree.empty()) std::memcpy(dst, particles.surface_edge_tree.data(),
                particles.surface_edge_tree.size() * sizeof(collision::MeshBvhNode));
            break;
        case FieldId::ParticleSurfaceTriangleEdges:
            if (!particles.surface_triangle_edges.empty()) std::memcpy(dst, particles.surface_triangle_edges.data(),
                particles.surface_triangle_edges.size() * sizeof(uint32_t));
            break;
        case FieldId::ParticleSurfaceTriangleVertexOwner:
            if (!particles.surface_triangle_vertex_owner.empty()) std::memcpy(dst,
                particles.surface_triangle_vertex_owner.data(),
                particles.surface_triangle_vertex_owner.size() * sizeof(uint32_t));
            break;
        case FieldId::ParticleSurfaceVertexEdgeOffsets:
        case FieldId::ParticleSurfaceVertexEdges: {
            std::vector<std::array<uint32_t, 3>> ranges;
            for (const auto& info : particles.surface_edge_info)
                ranges.push_back({info.vertex_offset, info.edge_offset, info.edge_count});
            StageVertexIncidence(dst, seg.bytes, id == FieldId::ParticleSurfaceVertexEdgeOffsets,
                capacities.particles_per_env, ranges, 2u, 1u, [&](uint32_t edge, uint32_t side) {
                    const auto& e = particles.surface_edges[edge];
                    return side == 0u ? e.vertex0 : e.vertex1;
                });
            break;
        }
        case FieldId::ParticleSurfaceVertexTriangleOffsets:
        case FieldId::ParticleSurfaceVertexTriangles: {
            std::vector<std::array<uint32_t, 3>> ranges;
            for (const auto& info : particles.surface_info)
                ranges.push_back({info.vertex_offset, info.triangle_offset, info.triangle_count});
            StageVertexIncidence(dst, seg.bytes, id == FieldId::ParticleSurfaceVertexTriangleOffsets,
                capacities.particles_per_env, ranges, 3u, 2u, [&](uint32_t triangle, uint32_t corner) {
                    return particles.surface_triangles[size_t{triangle} * 3u + corner];
                });
            break;
        }
        case FieldId::ParticleSurfaceNeighbourOffsets:
            if (!particles.surface_neighbour_offsets.empty()) std::memcpy(dst,
                particles.surface_neighbour_offsets.data(), particles.surface_neighbour_offsets.size() * sizeof(uint32_t));
            break;
        case FieldId::ParticleSurfaceNeighbours:
            if (!particles.surface_neighbours.empty()) std::memcpy(dst, particles.surface_neighbours.data(),
                particles.surface_neighbours.size() * sizeof(uint32_t));
            break;
        case FieldId::ParticleSurfaceThickness:
            if (!particles.surface_thickness.empty()) std::memcpy(dst, particles.surface_thickness.data(),
                particles.surface_thickness.size() * sizeof(float));
            break;
        case FieldId::ParticleSurfaceSelfThickness:
            if (!particles.surface_self_thickness.empty()) std::memcpy(dst, particles.surface_self_thickness.data(),
                particles.surface_self_thickness.size() * sizeof(float));
            break;
        case FieldId::ParticleSurfaceSelfContact:
            if (!particles.surface_self_contact.empty()) std::memcpy(dst, particles.surface_self_contact.data(),
                particles.surface_self_contact.size() * sizeof(uint32_t));
            break;
        case FieldId::ParticleHalfThickness:
            if (!particles.half_thickness.empty()) std::memcpy(dst, particles.half_thickness.data(),
                particles.half_thickness.size() * sizeof(float));
            break;
        case FieldId::ParticleSelfHalfThickness:
            if (!particles.self_half_thickness.empty()) std::memcpy(dst, particles.self_half_thickness.data(),
                particles.self_half_thickness.size() * sizeof(float));
            break;
        case FieldId::ParticleFriction:
            if (!particles.friction.empty()) std::memcpy(dst, particles.friction.data(),
                particles.friction.size() * sizeof(float));
            break;
        case FieldId::ParticleRestPos:
            if (!particles.initial_pos.empty()) std::memcpy(dst, particles.initial_pos.data(),
                particles.initial_pos.size() * sizeof(math::Vec3));
            break;
        case FieldId::MeshSurfaceInfo:
            if (!mesh_surface_info.empty()) std::memcpy(dst, mesh_surface_info.data(),
                mesh_surface_info.size() * sizeof(collision::MeshSurfaceInfo));
            break;
        case FieldId::MeshTriangles:
            if (!mesh_triangles.empty()) std::memcpy(dst, mesh_triangles.data(),
                mesh_triangles.size() * sizeof(uint32_t));
            break;
        case FieldId::MeshBvhNodes:
            if (!mesh_bvh_nodes.empty()) std::memcpy(dst, mesh_bvh_nodes.data(),
                mesh_bvh_nodes.size() * sizeof(collision::MeshBvhNode));
            break;
        case FieldId::MeshEdgeInfo:
            if (!mesh_edge_info.empty()) std::memcpy(dst, mesh_edge_info.data(),
                mesh_edge_info.size() * sizeof(collision::MeshEdgeInfo));
            break;
        case FieldId::MeshEdges:
            if (!mesh_edges.empty()) std::memcpy(dst, mesh_edges.data(),
                mesh_edges.size() * sizeof(collision::MeshEdge));
            break;
        case FieldId::MeshEdgeNodes:
            if (!mesh_edge_nodes.empty()) std::memcpy(dst, mesh_edge_nodes.data(),
                mesh_edge_nodes.size() * sizeof(collision::MeshBvhNode));
            break;
        case FieldId::MeshVertexSources:
            if (!mesh_vertex_sources.empty()) std::memcpy(dst, mesh_vertex_sources.data(),
                mesh_vertex_sources.size() * sizeof(uint64_t));
            break;
        case FieldId::MeshEdgeSources:
            if (!mesh_edge_sources.empty()) std::memcpy(dst, mesh_edge_sources.data(),
                mesh_edge_sources.size() * sizeof(uint64_t));
            break;
        case FieldId::MeshTriangleEdges:
            if (!mesh_triangle_edges.empty()) std::memcpy(dst, mesh_triangle_edges.data(),
                mesh_triangle_edges.size() * sizeof(uint32_t));
            break;
        case FieldId::MeshTriangleVertexOwner:
            if (!mesh_triangle_vertex_owner.empty()) std::memcpy(dst,
                mesh_triangle_vertex_owner.data(),
                mesh_triangle_vertex_owner.size() * sizeof(uint32_t));
            break;
        case FieldId::MeshVertexEdgeOffsets:
        case FieldId::MeshVertexEdges: {
            std::vector<std::array<uint32_t, 3>> ranges;
            for (const auto& info : mesh_edge_info)
                ranges.push_back({info.vertex_offset, info.edge_offset, info.edge_count});
            StageVertexIncidence(dst, seg.bytes, id == FieldId::MeshVertexEdgeOffsets,
                capacities.max_hull_verts, ranges, 2u, 1u, [&](uint32_t edge, uint32_t side) {
                    const auto& e = mesh_edges[edge];
                    return side == 0u ? e.vertex0 : e.vertex1;
                });
            break;
        }
        case FieldId::MeshVertexTriangleOffsets:
        case FieldId::MeshVertexTriangles: {
            std::vector<std::array<uint32_t, 3>> ranges;
            for (const auto& info : mesh_surface_info)
                ranges.push_back({info.vertex_offset, info.triangle_offset, info.triangle_count});
            StageVertexIncidence(dst, seg.bytes, id == FieldId::MeshVertexTriangleOffsets,
                capacities.max_hull_verts, ranges, 3u, 2u, [&](uint32_t triangle, uint32_t corner) {
                    return mesh_triangles[size_t{triangle} * 3u + corner];
                });
            break;
        }
        case FieldId::MeshContactMode: {
            auto* modes = static_cast<uint8_t*>(dst);
            for (size_t body = 0u; body < shape_table_rows.size(); ++body)
                modes[body] = shape_table_rows[body].mesh_contact_mode;
            break;
        }
        case FieldId::MeshVertexReach: {
            auto* reach = reinterpret_cast<float*>(dst);
            const size_t vertices = hull_verts.size() / 3u;
            const size_t count = std::min(mesh_surface_info.size(),
                                          static_cast<size_t>(seg.bytes / sizeof(float)));
            for (size_t body = 0u; body < count; ++body) {
                const auto& info = mesh_surface_info[body];
                const size_t last = std::min(vertices, size_t{info.vertex_offset} + info.vertex_count);
                float distance = 0.0f;
                for (size_t vertex = info.vertex_offset; vertex < last; ++vertex) {
                    const float* point = hull_verts.data() + vertex * 3u;
                    distance = std::max(distance, std::sqrt(point[0] * point[0] +
                        point[1] * point[1] + point[2] * point[2]));
                }
                reach[body] = distance;
            }
            break;
        }
        case FieldId::ShapeTable: {
            // GLOBAL pair-driven shape table: R1 GREW it 8 -> 10 packed f32 per
            // body row {kind(u32 bits), p0..p3, contype(u32), conaffinity(u32),
            //  sdf_grid(u32), body_id(int32 bits; -1==static), group(u32 bits)}.
            // L-RECON-D GREW it 10 -> 12, appending the per-shape hull slice
            // {hull_vert_offset(u32), hull_vert_count(u32)} into lanes 10/11.
            // Lanes 0..9 are byte-identical to the prior layout; lanes 10/11 are
            // 0 for a hull-free row (NO-OP for go2). Empty for the union family.
            auto* p = reinterpret_cast<float*>(dst);
            auto put_u32 = [&](size_t at, uint32_t v) { std::memcpy(&p[at], &v, 4); };
            auto put_i32 = [&](size_t at, int32_t v) { std::memcpy(&p[at], &v, 4); };
            const uint32_t rows = capacities.max_bodies_total;
            for (uint32_t s = 0; s < shape_table_rows.size() && s < rows; ++s) {
                const PairDrivenShape& sh = shape_table_rows[s];
                const size_t b = static_cast<size_t>(s) * phi::kShapeTableRowStride;
                put_u32(b + 0, sh.kind);
                p[b + 1] = sh.params[0]; p[b + 2] = sh.params[1];
                p[b + 3] = sh.params[2]; p[b + 4] = sh.params[3];
                put_u32(b + 5, sh.contype);
                put_u32(b + 6, sh.conaffinity);
                put_u32(b + 7, sh.sdf_grid);
                put_i32(b + 8, sh.body_id);
                put_u32(b + 9, sh.group);
                put_u32(b + 10, sh.hull_vert_offset);
                put_u32(b + 11, sh.hull_vert_count);
                put_u32(b + 12, sh.contact_profile_index);
            }
            break;
        }
        case FieldId::ExcludedPairs: {
            if (!excluded_pairs.empty()) {
                const size_t n = std::min(excluded_pairs.size(),
                                          static_cast<size_t>(capacities.max_excluded_pairs));
                std::memcpy(dst, excluded_pairs.data(), n * sizeof(uint64_t));
            }
            break;
        }
        case FieldId::ContactPairKeys: {
            if (!contact_pair_keys.empty())
                std::memcpy(dst, contact_pair_keys.data(), contact_pair_keys.size() * sizeof(uint64_t));
            break;
        }
        case FieldId::ContactPairProfiles: {
            if (!contact_pair_profiles.empty())
                std::memcpy(dst, contact_pair_profiles.data(), contact_pair_profiles.size() * sizeof(uint32_t));
            break;
        }
        case FieldId::SampPoints: {
            if (!samp_points.empty()) {
                const size_t n = std::min(samp_points.size(),
                                          static_cast<size_t>(capacities.max_samp_points) * 3u);
                std::memcpy(dst, samp_points.data(), n * sizeof(float));
            }
            break;
        }
        case FieldId::SampRanges: {
            if (!samp_ranges.empty()) {
                const size_t n = std::min(samp_ranges.size(),
                                          static_cast<size_t>(capacities.max_bodies_total) * 2u);
                std::memcpy(dst, samp_ranges.data(), n * sizeof(uint32_t));
            }
            break;
        }
        case FieldId::SdfHeaders: {
            // Per-grid record: origin.xyz, voxel_size, dims.xyz (u32 bits),
            // cell_offset (u32 bits) — 8 f32 each.
            auto* p = reinterpret_cast<float*>(dst);
            auto put_u32 = [&](size_t at, uint32_t v) { std::memcpy(&p[at], &v, 4); };
            const uint32_t grids = capacities.max_sdf_grids;
            for (uint32_t g = 0; g < sdf_grids.size() && g < grids; ++g) {
                const SdfGrid& s = sdf_grids[g];
                const size_t b = static_cast<size_t>(g) * phi::kSdfHeaderStride;
                p[b + 0] = s.origin.x; p[b + 1] = s.origin.y; p[b + 2] = s.origin.z;
                p[b + 3] = s.voxel_size;
                put_u32(b + 4, s.dims[0]); put_u32(b + 5, s.dims[1]);
                put_u32(b + 6, s.dims[2]); put_u32(b + 7, s.cell_offset);
            }
            break;
        }
        case FieldId::SdfCellCount: {
            auto* p = reinterpret_cast<uint32_t*>(dst);
            const uint32_t grids = capacities.max_sdf_grids;
            for (uint32_t g = 0; g < sdf_grids.size() && g < grids; ++g) {
                p[g] = sdf_grids[g].cell_count;
            }
            break;
        }
        case FieldId::SdfCellKeys: {
            if (!sdf_cell_keys.empty()) {
                const size_t n = std::min(sdf_cell_keys.size(),
                                          static_cast<size_t>(capacities.max_sdf_cells));
                std::memcpy(dst, sdf_cell_keys.data(), n * sizeof(uint64_t));
            }
            break;
        }
        case FieldId::SdfCellValues: {
            if (!sdf_cell_values.empty()) {
                const size_t n = std::min(sdf_cell_values.size(),
                                          static_cast<size_t>(capacities.max_sdf_cells));
                std::memcpy(dst, sdf_cell_values.data(), n * sizeof(float));
            }
            break;
        }
        case FieldId::SdfCellGradients: {
            if (!sdf_cell_gradients.empty()) {
                const size_t n = std::min(sdf_cell_gradients.size(),
                                          static_cast<size_t>(capacities.max_sdf_cells));
                std::memcpy(dst, sdf_cell_gradients.data(), n * sizeof(math::Vec3));
            }
            break;
        }
        case FieldId::FsdfHeaders: {
            if (!fsdf_headers.empty()) {
                const size_t n = std::min(fsdf_headers.size(),
                                          static_cast<size_t>(capacities.max_fsdf_grids));
                std::memcpy(dst, fsdf_headers.data(), n * sizeof(collision::sdf::FineSdfHeader));
            }
            break;
        }
        case FieldId::FsdfAuxHeaders: {
            if (!fsdf_aux_headers.empty()) {
                const size_t n = std::min(fsdf_aux_headers.size(),
                                          static_cast<size_t>(capacities.max_fsdf_grids));
                std::memcpy(dst, fsdf_aux_headers.data(), n * sizeof(collision::sdf::FineSdfAuxHeader));
            }
            break;
        }
        case FieldId::FsdfCoarseCells: {
            if (!fsdf_coarse_cells.empty()) {
                const size_t n = std::min(fsdf_coarse_cells.size(),
                                          static_cast<size_t>(capacities.max_fsdf_coarse_cells));
                std::memcpy(dst, fsdf_coarse_cells.data(), n * sizeof(uint32_t));
            }
            break;
        }
        case FieldId::FsdfCoarsePhi: {
            if (!fsdf_coarse_phi.empty()) {
                const size_t n = std::min(fsdf_coarse_phi.size(),
                                          static_cast<size_t>(capacities.max_fsdf_coarse_phi));
                std::memcpy(dst, fsdf_coarse_phi.data(), n * sizeof(int16_t));
            }
            break;
        }
        case FieldId::FsdfBrickBounds: {
            if (!fsdf_brick_bounds.empty()) {
                const size_t n = std::min(fsdf_brick_bounds.size(),
                                          static_cast<size_t>(capacities.max_fsdf_bricks));
                std::memcpy(dst, fsdf_brick_bounds.data(),
                            n * sizeof(collision::sdf::FineSdfBrickBounds));
            }
            break;
        }
        case FieldId::FsdfOccupancyL1: {
            if (!fsdf_occupancy_l1.empty()) {
                const size_t n = std::min(fsdf_occupancy_l1.size(),
                                          static_cast<size_t>(capacities.max_fsdf_occ_l1_words));
                std::memcpy(dst, fsdf_occupancy_l1.data(), n * sizeof(uint64_t));
            }
            break;
        }
        case FieldId::FsdfOccupancyL0: {
            if (!fsdf_occupancy_l0.empty()) {
                const size_t n = std::min(fsdf_occupancy_l0.size(),
                                          static_cast<size_t>(capacities.max_fsdf_occ_l0_words));
                std::memcpy(dst, fsdf_occupancy_l0.data(), n * sizeof(uint64_t));
            }
            break;
        }
        case FieldId::FsdfBricks: {
            if (!fsdf_bricks.empty()) {
                const size_t n = std::min(
                    fsdf_bricks.size(),
                    static_cast<size_t>(capacities.max_fsdf_bricks) *
                        collision::sdf::kFineSdfBrickVoxels);
                std::memcpy(dst, fsdf_bricks.data(), n * sizeof(int16_t));
            }
            break;
        }
        case FieldId::DofToLink:
            StampPerLink(dst, dof_to_link, capacities.dofs_per_env, E, sizeof(uint32_t));
            break;
        case FieldId::DofToComponent:
            StampPerLink(dst, dof_to_component, capacities.dofs_per_env, E,
                         sizeof(uint32_t));
            break;
        case FieldId::VbdElements:
            std::memcpy(dst, particles.vbd_elements.data(), seg.bytes);
            break;
        case FieldId::VbdIncidenceOffsets:
            std::memcpy(dst, particles.vbd_incidence_offsets.data(), seg.bytes);
            break;
        case FieldId::VbdIncidence:
            std::memcpy(dst, particles.vbd_incidence.data(), seg.bytes);
            break;
        case FieldId::VbdColorVertices:
            std::memcpy(dst, particles.vbd_color_vertices.data(), seg.bytes);
            break;
        case FieldId::VbdColorSegments:
            std::memcpy(dst, particles.vbd_color_segments.data(), seg.bytes);
            break;
        case FieldId::VbdCoarseLevelNodes:
            std::memcpy(dst, particles.vbd_coarse_level_nodes.data(), seg.bytes);
            break;
        case FieldId::VbdCoarseParents:
            std::memcpy(dst, particles.vbd_coarse_parents.data(), seg.bytes);
            break;
        case FieldId::VbdCoarseWeights:
            std::memcpy(dst, particles.vbd_coarse_weights.data(), seg.bytes);
            break;
        case FieldId::VbdCoarseChildOffsets:
            std::memcpy(dst, particles.vbd_coarse_child_offsets.data(), seg.bytes);
            break;
        case FieldId::VbdCoarseChildren:
            std::memcpy(dst, particles.vbd_coarse_children.data(), seg.bytes);
            break;
        case FieldId::VbdCoarseChildWeights:
            std::memcpy(dst, particles.vbd_coarse_child_weights.data(), seg.bytes);
            break;
        // Cloth aero-drag templates (owner:model). The single-env triangle list is
        // replicated env-major; each triangle's 3 particle indices are shifted by
        // e*particles_per_env (the device particle arrays are env-major).
        case FieldId::AeroTriVerts: {
            auto* p = reinterpret_cast<uint32_t*>(dst);
            const uint32_t tn = capacities.aero_tris_per_env;
            const uint32_t pn = capacities.particles_per_env;
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t c = 0; c < tn; ++c) {
                    for (uint32_t j = 0; j < 3u; ++j) {
                        const size_t si = static_cast<size_t>(c) * 3u + j;
                        if (si >= particles.aero_tri_verts.size()) continue;
                        p[(static_cast<size_t>(e) * tn + c) * 3u + j] =
                            particles.aero_tri_verts[si] + e * pn;
                    }
                }
            }
            break;
        }
        case FieldId::AeroTriArea:
            StampPerLink(dst, particles.aero_tri_area,
                         capacities.aero_tris_per_env, E, sizeof(float));
            break;
        case FieldId::AeroParticleOffset: {
            auto* p = reinterpret_cast<uint32_t*>(dst);
            const uint32_t n = capacities.particles_per_env;
            for (uint32_t e = 0; e < E; ++e)
                for (uint32_t i = 0; i < particles.aero_particle_offset.size(); ++i)
                    p[e * n + i] = particles.aero_particle_offset[i] +
                                   e * capacities.aero_tris_per_env * 3u;
            break;
        }
        case FieldId::AeroParticleCount:
            StampPerLink(dst, particles.aero_particle_count,
                         capacities.particles_per_env, E, sizeof(uint32_t));
            break;
        case FieldId::AeroIncidentTri: {
            auto* p = reinterpret_cast<uint32_t*>(dst);
            const uint32_t n = capacities.aero_tris_per_env * 3u;
            for (uint32_t e = 0; e < E; ++e)
                for (uint32_t i = 0; i < n; ++i)
                    p[e * n + i] = particles.aero_incident_tri[i] +
                                   e * capacities.aero_tris_per_env;
            break;
        }
        case FieldId::LinkGeomKind:
            // WP5/WP6: per-link collision primitive kind. Empty for non-dog-dog
            // cooks -> StampPerLink leaves the section zero (inactive sentinel),
            // so K==1 stays byte-identical.
            StampPerLink(dst, a.link_geom_kind, L, E, sizeof(uint32_t));
            break;
        case FieldId::LinkGeomParams: {
            // 4 packed f32 per link, env-major tile (same pattern as StampPerLink
            // with a 4-wide element).
            auto* p = reinterpret_cast<float*>(dst);
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t l = 0; l < L; ++l) {
                    for (uint32_t c = 0; c < 4u; ++c) {
                        const size_t si = static_cast<size_t>(l) * 4u + c;
                        p[(static_cast<size_t>(e) * L + l) * 4u + c] =
                            si < a.link_geom_params.size() ? a.link_geom_params[si] : 0.0f;
                    }
                }
            }
            break;
        }
        case FieldId::LinkGeomLocal:
            StampPerLink(dst, a.link_geom_local, L, E, sizeof(math::Transform));
            break;
        case FieldId::BodyToLink:
        case FieldId::BodyToArticulation: {
            // R3 (general contact pipeline Phase 0): the shape->body inverse
            // tables. TEMPLATE-local per-body values tiled env-major (like
            // link_body). A body row not covered by the cooked table (free rigid /
            // static / an unpopulated cook) defaults to ~0u so the runtime resolves
            // it as a free-rigid/static side. INERT in Phase 0 (no op reads them).
            const std::vector<uint32_t>& tpl =
                (id == FieldId::BodyToLink) ? body_to_link : body_to_articulation;
            const uint32_t B = capacities.bodies_per_env;
            auto* p = reinterpret_cast<uint32_t*>(dst);
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t b = 0; b < B; ++b) {
                    p[static_cast<size_t>(e) * B + b] =
                        (b < tpl.size()) ? tpl[b] : ~uint32_t(0);
                }
            }
            break;
        }
        case FieldId::BodyCollidableLink: {
            // Multi-geom collidable proxy source link (template-local, tiled
            // env-major). Default ~0u == "not a proxy" (link 0 is a valid root, so
            // an unpopulated row must NOT read as link 0). Empty template -> all
            // ~0u -> the proxy pose pass is a no-op (single-geom scenes unchanged).
            const uint32_t B = capacities.bodies_per_env;
            auto* p = reinterpret_cast<uint32_t*>(dst);
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t b = 0; b < B; ++b) {
                    p[static_cast<size_t>(e) * B + b] =
                        (b < body_collidable_link.size()) ? body_collidable_link[b]
                                                          : ~uint32_t(0);
                }
            }
            break;
        }
        case FieldId::BodyCollidableLocal: {
            // Proxy geom owner-local offset (tiled env-major). Only read when the
            // paired body_collidable_link/body != ~0u, so an unpopulated row's bytes
            // are never used; a short/empty template leaves the trailing rows zero.
            const uint32_t B = capacities.bodies_per_env;
            auto* p = reinterpret_cast<math::Transform*>(dst);
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t b = 0; b < B; ++b) {
                    if (b < body_collidable_local.size()) {
                        p[static_cast<size_t>(e) * B + b] = body_collidable_local[b];
                    }
                }
            }
            break;
        }
        case FieldId::BodyCollidableBody: {
            // Multi-collidable proxy source BODY row (template-local, tiled
            // env-major). Default ~0u == "not a body-owned proxy" (body row 0 is
            // valid, so an unpopulated row must NOT read as body 0). Empty template
            // -> all ~0u -> the body-proxy pose pass is a no-op.
            const uint32_t B = capacities.bodies_per_env;
            auto* p = reinterpret_cast<uint32_t*>(dst);
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t b = 0; b < B; ++b) {
                    p[static_cast<size_t>(e) * B + b] =
                        (b < body_collidable_body.size()) ? body_collidable_body[b]
                                                          : ~uint32_t(0);
                }
            }
            break;
        }
        case FieldId::Heights: {
            // H1 (general contact pipeline Phase 0): the GLOBAL flat heightfield
            // grid pool. EMPTY for every current scene (the cook fill is H2, Phase
            // 2) -> seg.bytes == 0 already short-circuits above; the copy is a
            // forward-compatible no-op until H2 sizes max_heightfield_cells > 0.
            if (!heightfield_heights.empty()) {
                const size_t n = std::min(
                    heightfield_heights.size(),
                    static_cast<size_t>(capacities.max_heightfield_cells));
                std::memcpy(dst, heightfield_heights.data(), n * sizeof(float));
            }
            break;
        }
        case FieldId::LoopConstraints: {
            if (!loop_constraints.empty()) {
                const size_t n = std::min(
                    loop_constraints.size(),
                    static_cast<size_t>(capacities.bilateral_loop_count_per_env));
                std::memcpy(dst, loop_constraints.data(), n * sizeof(LoopConstraintDesc));
            }
            break;
        }
        case FieldId::TendonSites:
            if (!tendon_sites.empty())
                std::memcpy(dst, tendon_sites.data(), tendon_sites.size() * sizeof(TendonSiteDesc));
            break;
        case FieldId::TendonWrapGeoms:
            if (!tendon_wrap_geoms.empty())
                std::memcpy(dst, tendon_wrap_geoms.data(), tendon_wrap_geoms.size() * sizeof(TendonWrapGeomDesc));
            break;
        case FieldId::TendonPathItems:
            if (!tendon_path_items.empty())
                std::memcpy(dst, tendon_path_items.data(), tendon_path_items.size() * sizeof(TendonPathItem));
            break;
        case FieldId::TendonDescs:
            if (!tendon_descs.empty())
                std::memcpy(dst, tendon_descs.data(), tendon_descs.size() * sizeof(TendonDesc));
            break;
        case FieldId::TendonActuators:
            if (!tendon_actuators.empty())
                std::memcpy(dst, tendon_actuators.data(), tendon_actuators.size() * sizeof(TendonActuatorDesc));
            break;
        case FieldId::NominalLinkInertia: {
            for (uint32_t l = 0u; l < L; ++l) {
                if ((static_cast<size_t>(l) + 1u) * kSpatialInertiaFloats <=
                    a.link_inertia_spatial.size()) {
                    std::memcpy(dst + static_cast<size_t>(l) * kSpatialInertiaBytes,
                                a.link_inertia_spatial.data() +
                                    static_cast<size_t>(l) * kSpatialInertiaFloats,
                                kSpatialInertiaBytes);
                }
            }
            break;
        }
        case FieldId::NominalJointArmature:
            StampPerLink(dst, a.joint_armature, L, 1u, sizeof(float));
            break;
        case FieldId::NominalJointDamping:
            StampPerLink(dst, a.joint_damping, L, 1u, sizeof(float));
            break;
        case FieldId::NominalJointFrictionloss:
            StampPerLink(dst, a.joint_frictionloss, L, 1u, sizeof(float));
            break;
        case FieldId::NominalDriveStiffness:
            StampPerLink(dst, hold_drives.stiffness, L, 1u, sizeof(float));
            break;
        case FieldId::NominalDriveDamping:
            StampPerLink(dst, hold_drives.damping, L, 1u, sizeof(float));
            break;
        case FieldId::NominalDriveForceLimit:
            StampPerLink(dst, hold_drives.force_limits, L, 1u, sizeof(float));
            break;
        case FieldId::NominalMatBuckets: {
            auto* out = reinterpret_cast<float*>(dst);
            const uint32_t stride = ModelMaterialBucket::kValueCount;
            for (uint32_t b = 0u; b < capacities.num_material_buckets && b < material_buckets.size(); ++b) {
                ModelMaterialBucket canonical = material_buckets[b];
                (void)CanonicalizeContactProfileForUpload(material_buckets[b], &canonical);
                std::memcpy(out + static_cast<size_t>(b) * stride, canonical.values,
                            stride * sizeof(float));
            }
            break;
        }
        case FieldId::NominalBodyInvMass: {
            auto* out = reinterpret_cast<float*>(dst);
            for (uint32_t b = 0u; b < capacities.bodies_per_env && b < body_init.size(); ++b) {
                out[b] = body_init[b].inv_mass;
            }
            break;
        }
        case FieldId::NominalBodyInvInertia: {
            auto* out = reinterpret_cast<math::Vec3*>(dst);
            for (uint32_t b = 0u; b < capacities.bodies_per_env && b < body_init.size(); ++b) {
                out[b] = body_init[b].inv_inertia;
            }
            break;
        }
        default:
            // Unpopulated model sections: deterministic 0.
            break;
    }
}

namespace {

// Bind one segment's device pointer into the ModelView by FieldId. Centralized
// so the generated field list and the view members stay in lockstep (a missing
// case is a compile-time gap surfaced when a new model-owned field is added).
void BindModelPointer(phi::ModelView& v, FieldId id, void* p) {
    switch (id) {
        case FieldId::LinkInertia:           v.link_inertia = static_cast<Mat36*>(p); break;
        case FieldId::LinkLocalPose:         v.link_local_pose = static_cast<math::Transform*>(p); break;
        case FieldId::LinkInertialFrame:     v.link_inertial_frame = static_cast<math::Transform*>(p); break;
        case FieldId::JointAxis:             v.joint_axis = static_cast<math::Vec3*>(p); break;
        case FieldId::ParentOffset:          v.parent_offset = static_cast<math::Vec3*>(p); break;
        case FieldId::JointType:             v.joint_type = static_cast<uint8_t*>(p); break;
        case FieldId::ParentLink:            v.parent_link = static_cast<uint32_t*>(p); break;
        case FieldId::LinkTreeDepth:         v.link_tree_depth = static_cast<uint32_t*>(p); break;
        case FieldId::ArticulationTreeDepth: v.articulation_tree_depth = static_cast<uint32_t*>(p); break;
        case FieldId::LinkChildRange:        v.link_child_range = static_cast<uint32_t*>(p); break;
        case FieldId::LinkChildren:          v.link_children = static_cast<uint32_t*>(p); break;
        case FieldId::LinkBody:              v.link_body = static_cast<uint32_t*>(p); break;
        case FieldId::LinkToArticulation:    v.link_to_articulation = static_cast<uint32_t*>(p); break;
        case FieldId::LinkGeomKind:          v.link_geom_kind = static_cast<uint32_t*>(p); break;
        case FieldId::LinkGeomParams:        v.link_geom_params = static_cast<float*>(p); break;
        case FieldId::LinkGeomLocal:         v.link_geom_local = static_cast<math::Transform*>(p); break;
        // General contact pipeline Phase 0 (R3 inverse tables + H1 height grid).
        case FieldId::BodyToLink:            v.body_to_link = static_cast<uint32_t*>(p); break;
        case FieldId::BodyToArticulation:    v.body_to_articulation = static_cast<uint32_t*>(p); break;
        case FieldId::BodyCollidableLink:    v.body_collidable_link = static_cast<uint32_t*>(p); break;
        case FieldId::BodyCollidableLocal:   v.body_collidable_local = static_cast<math::Transform*>(p); break;
        case FieldId::BodyCollidableBody:    v.body_collidable_body = static_cast<uint32_t*>(p); break;
        case FieldId::Heights:               v.heights = static_cast<float*>(p); break;
        case FieldId::JointDamping:          v.joint_damping = static_cast<float*>(p); break;
        case FieldId::JointArmature:         v.joint_armature = static_cast<float*>(p); break;
        case FieldId::JointActuatorGravityCompensation: v.joint_actuator_gravity_compensation = static_cast<uint32_t*>(p); break;
        case FieldId::JointFrictionloss:     v.joint_frictionloss = static_cast<float*>(p); break;
        case FieldId::JointStiffness:        v.joint_stiffness = static_cast<float*>(p); break;
        case FieldId::JointSpringReference:  v.joint_spring_reference = static_cast<float*>(p); break;
        case FieldId::JointLawSource:       v.joint_law_source = static_cast<uint32_t*>(p); break;
        case FieldId::JointLimitReference:  v.joint_limit_reference = static_cast<float*>(p); break;
        case FieldId::JointFrictionReference: v.joint_friction_reference = static_cast<float*>(p); break;
        case FieldId::JointLimitMargin:     v.joint_limit_margin = static_cast<float*>(p); break;
        case FieldId::BodyInvweight0:       v.body_invweight0 = static_cast<float*>(p); break;
        case FieldId::DofInvweight0:        v.dof_invweight0 = static_cast<float*>(p); break;
        case FieldId::JointLimitLower:       v.joint_limit_lower = static_cast<float*>(p); break;
        case FieldId::JointLimitUpper:       v.joint_limit_upper = static_cast<float*>(p); break;
        case FieldId::JointLimitFlags:       v.joint_limit_flags = static_cast<uint8_t*>(p); break;
        case FieldId::MimicSourceLink:        v.mimic_source_link = static_cast<uint32_t*>(p); break;
        case FieldId::MimicMultiplier:        v.mimic_multiplier = static_cast<float*>(p); break;
        case FieldId::MimicOffset:            v.mimic_offset = static_cast<float*>(p); break;
        case FieldId::ArticulationLinkCount: v.articulation_link_count = static_cast<uint32_t*>(p); break;
        case FieldId::ArticulationLinkOffset:v.articulation_link_offset = static_cast<uint32_t*>(p); break;
        case FieldId::FootShape:             v.foot_shape = static_cast<float*>(p); break;
        // L1-c: FieldId::UnionSlots (v.union_slots) was DELETED with the field.
        case FieldId::HullVerts:             v.hull_verts = static_cast<float*>(p); break;
        case FieldId::MeshSurfaceInfo: v.mesh_surface_info = static_cast<collision::MeshSurfaceInfo*>(p); break;
        case FieldId::ParticleSurfaceInfo: v.particle_surface_info = static_cast<collision::MeshSurfaceInfo*>(p); break;
        case FieldId::ParticleSurfaceTriangles: v.particle_surface_triangles = static_cast<uint32_t*>(p); break;
        case FieldId::ParticleSurfaceTree: v.particle_surface_tree = static_cast<collision::MeshBvhNode*>(p); break;
        case FieldId::ParticleSurfaceEdgeInfo: v.particle_surface_edge_info = static_cast<collision::MeshEdgeInfo*>(p); break;
        case FieldId::ParticleSurfaceEdges: v.particle_surface_edges = static_cast<collision::MeshEdge*>(p); break;
        case FieldId::ParticleSurfaceEdgeTree: v.particle_surface_edge_tree = static_cast<collision::MeshBvhNode*>(p); break;
        case FieldId::ParticleSurfaceTriangleEdges: v.particle_surface_triangle_edges = static_cast<uint32_t*>(p); break;
        case FieldId::ParticleSurfaceTriangleVertexOwner: v.particle_surface_triangle_vertex_owner = static_cast<uint32_t*>(p); break;
        case FieldId::ParticleSurfaceVertexEdgeOffsets: v.particle_surface_vertex_edge_offsets = static_cast<uint32_t*>(p); break;
        case FieldId::ParticleSurfaceVertexEdges: v.particle_surface_vertex_edges = static_cast<uint32_t*>(p); break;
        case FieldId::ParticleSurfaceVertexTriangleOffsets: v.particle_surface_vertex_triangle_offsets = static_cast<uint32_t*>(p); break;
        case FieldId::ParticleSurfaceVertexTriangles: v.particle_surface_vertex_triangles = static_cast<uint32_t*>(p); break;
        case FieldId::ParticleSurfaceNeighbourOffsets:
            v.particle_surface_neighbour_offsets = static_cast<uint32_t*>(p); break;
        case FieldId::ParticleSurfaceNeighbours: v.particle_surface_neighbours = static_cast<uint32_t*>(p); break;
        case FieldId::ParticleSurfaceThickness: v.particle_surface_thickness = static_cast<float*>(p); break;
        case FieldId::ParticleHalfThickness: v.particle_half_thickness = static_cast<float*>(p); break;
        case FieldId::ParticleSelfHalfThickness: v.particle_self_half_thickness = static_cast<float*>(p); break;
        case FieldId::ParticleSurfaceSelfThickness:
            v.particle_surface_self_thickness = static_cast<float*>(p); break;
        case FieldId::ParticleSurfaceSelfContact:
            v.particle_surface_self_contact = static_cast<uint32_t*>(p); break;
        case FieldId::ParticleFriction: v.particle_friction = static_cast<float*>(p); break;
        case FieldId::ParticleRestPos: v.particle_rest_pos = static_cast<math::Vec3*>(p); break;
        case FieldId::MeshTriangles: v.mesh_triangles = static_cast<uint32_t*>(p); break;
        case FieldId::MeshBvhNodes: v.mesh_bvh_nodes = static_cast<collision::MeshBvhNode*>(p); break;
        case FieldId::MeshEdgeInfo: v.mesh_edge_info = static_cast<collision::MeshEdgeInfo*>(p); break;
        case FieldId::MeshEdges: v.mesh_edges = static_cast<collision::MeshEdge*>(p); break;
        case FieldId::MeshEdgeNodes: v.mesh_edge_nodes = static_cast<collision::MeshBvhNode*>(p); break;
        case FieldId::MeshVertexSources: v.mesh_vertex_sources = static_cast<uint64_t*>(p); break;
        case FieldId::MeshEdgeSources: v.mesh_edge_sources = static_cast<uint64_t*>(p); break;
        case FieldId::MeshTriangleEdges: v.mesh_triangle_edges = static_cast<uint32_t*>(p); break;
        case FieldId::MeshTriangleVertexOwner: v.mesh_triangle_vertex_owner = static_cast<uint32_t*>(p); break;
        case FieldId::MeshVertexEdgeOffsets: v.mesh_vertex_edge_offsets = static_cast<uint32_t*>(p); break;
        case FieldId::MeshVertexEdges: v.mesh_vertex_edges = static_cast<uint32_t*>(p); break;
        case FieldId::MeshVertexTriangleOffsets: v.mesh_vertex_triangle_offsets = static_cast<uint32_t*>(p); break;
        case FieldId::MeshVertexTriangles: v.mesh_vertex_triangles = static_cast<uint32_t*>(p); break;
        case FieldId::MeshContactMode: v.mesh_contact_mode = static_cast<uint8_t*>(p); break;
        case FieldId::MeshVertexReach: v.mesh_vertex_reach = static_cast<float*>(p); break;
        case FieldId::ShapeTable:            v.shape_table = static_cast<float*>(p); break;
        case FieldId::ExcludedPairs:         v.excluded_pairs = static_cast<uint64_t*>(p); break;
        case FieldId::ContactPairKeys:       v.contact_pair_keys = static_cast<uint64_t*>(p); break;
        case FieldId::ContactPairProfiles:   v.contact_pair_profiles = static_cast<uint32_t*>(p); break;
        case FieldId::SampPoints:            v.samp_points = static_cast<float*>(p); break;
        case FieldId::SampRanges:            v.samp_ranges = static_cast<uint32_t*>(p); break;
        case FieldId::SdfHeaders:            v.sdf_headers = static_cast<float*>(p); break;
        case FieldId::SdfCellCount:          v.sdf_cell_count = static_cast<uint32_t*>(p); break;
        case FieldId::SdfCellKeys:           v.sdf_cell_keys = static_cast<uint64_t*>(p); break;
        case FieldId::SdfCellValues:         v.sdf_cell_values = static_cast<float*>(p); break;
        case FieldId::SdfCellGradients:      v.sdf_cell_gradients = static_cast<math::Vec3*>(p); break;
        case FieldId::FsdfHeaders:           v.fsdf_headers = static_cast<uint32_t*>(p); break;
        case FieldId::FsdfAuxHeaders:        v.fsdf_aux_headers = static_cast<uint32_t*>(p); break;
        case FieldId::FsdfCoarseCells:       v.fsdf_coarse_cells = static_cast<uint32_t*>(p); break;
        case FieldId::FsdfCoarsePhi:         v.fsdf_coarse_phi = static_cast<int16_t*>(p); break;
        case FieldId::FsdfBrickBounds:       v.fsdf_brick_bounds = static_cast<uint32_t*>(p); break;
        case FieldId::FsdfOccupancyL1:       v.fsdf_occupancy_l1 = static_cast<uint64_t*>(p); break;
        case FieldId::FsdfOccupancyL0:       v.fsdf_occupancy_l0 = static_cast<uint64_t*>(p); break;
        case FieldId::FsdfBricks:            v.fsdf_bricks = static_cast<int16_t*>(p); break;
        case FieldId::DofToLink:             v.dof_to_link = static_cast<uint32_t*>(p); break;
        case FieldId::DofToComponent:        v.dof_to_component = static_cast<uint32_t*>(p); break;
        case FieldId::AeroTriVerts:          v.aero_tri_verts = static_cast<uint32_t*>(p); break;
        case FieldId::AeroTriArea:           v.aero_tri_area = static_cast<float*>(p); break;
        case FieldId::AeroParticleOffset:    v.aero_particle_offset = static_cast<uint32_t*>(p); break;
        case FieldId::AeroParticleCount:     v.aero_particle_count = static_cast<uint32_t*>(p); break;
        case FieldId::AeroIncidentTri:       v.aero_incident_tri = static_cast<uint32_t*>(p); break;
        case FieldId::VbdElements:           v.vbd_elements = static_cast<VbdElement*>(p); break;
        case FieldId::VbdIncidenceOffsets:   v.vbd_incidence_offsets = static_cast<uint32_t*>(p); break;
        case FieldId::VbdIncidence:          v.vbd_incidence = static_cast<uint32_t*>(p); break;
        case FieldId::VbdColorVertices:      v.vbd_color_vertices = static_cast<uint32_t*>(p); break;
        case FieldId::VbdColorSegments:      v.vbd_color_segments = static_cast<uint32_t*>(p); break;
        case FieldId::VbdCoarseLevelNodes:   v.vbd_coarse_level_nodes = static_cast<uint32_t*>(p); break;
        case FieldId::VbdCoarseParents:      v.vbd_coarse_parents = static_cast<uint32_t*>(p); break;
        case FieldId::VbdCoarseWeights:      v.vbd_coarse_weights = static_cast<float*>(p); break;
        case FieldId::VbdCoarseChildOffsets: v.vbd_coarse_child_offsets = static_cast<uint32_t*>(p); break;
        case FieldId::VbdCoarseChildren:     v.vbd_coarse_children = static_cast<uint32_t*>(p); break;
        case FieldId::VbdCoarseChildWeights: v.vbd_coarse_child_weights = static_cast<float*>(p); break;
        case FieldId::LoopConstraints:          v.loop_constraints = static_cast<uint32_t*>(p); break;
        case FieldId::TendonSites:              v.tendon_sites = static_cast<TendonSiteDesc*>(p); break;
        case FieldId::TendonWrapGeoms:          v.tendon_wrap_geoms = static_cast<TendonWrapGeomDesc*>(p); break;
        case FieldId::TendonPathItems:          v.tendon_path_items = static_cast<TendonPathItem*>(p); break;
        case FieldId::TendonDescs:              v.tendon_descs = static_cast<TendonDesc*>(p); break;
        case FieldId::TendonActuators:          v.tendon_actuators = static_cast<TendonActuatorDesc*>(p); break;
        case FieldId::NominalLinkInertia:       v.nominal_link_inertia = static_cast<Mat36*>(p); break;
        case FieldId::NominalJointArmature:     v.nominal_joint_armature = static_cast<float*>(p); break;
        case FieldId::NominalJointDamping:      v.nominal_joint_damping = static_cast<float*>(p); break;
        case FieldId::NominalJointFrictionloss: v.nominal_joint_frictionloss = static_cast<float*>(p); break;
        case FieldId::NominalDriveStiffness:    v.nominal_drive_stiffness = static_cast<float*>(p); break;
        case FieldId::NominalDriveDamping:      v.nominal_drive_damping = static_cast<float*>(p); break;
        case FieldId::NominalDriveForceLimit:   v.nominal_drive_force_limit = static_cast<float*>(p); break;
        case FieldId::NominalMatBuckets:        v.nominal_mat_buckets = static_cast<float*>(p); break;
        case FieldId::NominalBodyInvMass:       v.nominal_body_inv_mass = static_cast<float*>(p); break;
        case FieldId::NominalBodyInvInertia:    v.nominal_body_inv_inertia = static_cast<math::Vec3*>(p); break;
        default: break;  // a data-owned field id: not a ModelView member.
    }
}

}  // namespace

phi::Status ModelCapacities::Validate(std::string* reason) const {
    try {
        if (env_count == 0u) throw std::invalid_argument("environment count must be positive");
        if (mpm_grid_nodes_per_env > 0u && mpm_contact_capacity_per_env == 0u)
            throw std::invalid_argument("MPM grid requires a nonempty contact pool");
        if (mpm_contact_capacity_per_env > max_contacts_per_env)
            throw std::invalid_argument("grid contact pool exceeds contact capacity");
        if (ogc_contacts_per_env > max_contacts_per_env - mpm_contact_capacity_per_env)
            throw std::invalid_argument("mesh contact pool exceeds contact capacity");
        if (mpm_grid_nodes_per_env > 0u &&
            (CheckedProduct({particles_per_env, env_count}) > nk::kContactHandleMask ||
             CheckedProduct({env_count, kMpmBoundaryCount}) > nk::kContactHandleMask ||
             CheckedProduct({particle_surfaces_per_env, env_count}) > nk::kContactHandleMask))
            throw std::invalid_argument("grid contact identity exceeds handle range");
        const uint32_t surface_contacts = particle_surfaces_per_env > 0u ? mpm_contact_capacity_per_env : 0u;
        const bool grid_endpoints = mpm_grid_nodes_per_env > 0u;
        const uint64_t required_endpoints = uint64_t{OgcPointSlotCapacity()} * 2u +
            (grid_endpoints ? MpmPointEndpointCount(
                particles_per_env, surface_contacts, mpm_stress_cells_per_env) : 0u);
        const uint64_t required_terms = uint64_t{OgcPointSlotCapacity()} * 6u +
            (grid_endpoints ? MpmPointEndpointTermCount(
                particles_per_env, surface_contacts, mpm_stress_cells_per_env) : 0u);
        if (point_endpoints_per_env < required_endpoints ||
            point_endpoint_terms_per_env < required_terms)
            throw std::invalid_argument("contact endpoints exceed point endpoint capacity");
        const auto int_limit = static_cast<uint64_t>(std::numeric_limits<int>::max());
        if (links_per_env != 0u && CheckedProduct({max_rows_per_env, env_count, 2u}) > int_limit)
            throw std::invalid_argument("contact endpoints exceed device sort index range");
        for (auto count : {CheckedProduct({max_rows_per_env, env_count}),
                           CheckedProduct({max_contacts_per_env, env_count, kPairDrivenPtsPerSlot, 2u}),
                           CheckedProduct({particles_per_env, env_count}),
                           CheckedProduct({mpm_grid_nodes_per_env, env_count})}) {
            if (count > int_limit) throw std::invalid_argument("capacity exceeds device sort index range");
        }
        uint64_t total = 0u;
        for (int i = 0; i < kFieldCount; ++i) {
            const auto id = static_cast<FieldId>(i);
            const auto& layout = LayoutOf(id);
            const auto count = ElementCount(id);
            if (layout.per != FieldPer::Scalar && count > std::numeric_limits<uint32_t>::max())
                throw std::invalid_argument("field exceeds device index range");
            total = CheckedAdd(CheckedAlignUp(total, kAlign), CheckedProduct({count, layout.elem_size}));
        }
        if (CheckedAlignUp(total, kAlign) > std::numeric_limits<size_t>::max())
            throw std::invalid_argument("capacity exceeds host address range");
        return phi::Status::Ok;
    } catch (const std::exception& error) {
        if (reason) *reason = error.what();
        return phi::Status::InvalidArgument;
    }
}

uint32_t Model::MpmParticlesPerEnv() const {
    if (particles.mode == ParticleMode::Mpm) return capacities.particles_per_env;
    if (particles.mode == ParticleMode::MpmVbd) return particles.n_mpm_particles;
    return 0u;
}

phi::Status Model::ValidateTopology(std::string* reason) const {
    if (reason) reason->clear();
    auto reject = [&](phi::Status status, const std::string& message) {
        if (reason) *reason = message;
        return status;
    };
    using phi::Status;
    using Joint = phi::ArticulationJointType;
    const auto& cap = capacities;
    if (cap.Validate(reason) != phi::Status::Ok) return phi::Status::InvalidArgument;
    const auto& a = articulation;
    const uint32_t n = cap.links_per_env, k = cap.articulations_per_env;
    constexpr uint64_t limit = std::numeric_limits<uint32_t>::max();
    if (cap.env_count == 0u)
        return reject(Status::InvalidArgument, "environment count must be positive");
    if (MpmParticlesPerEnv() > cap.particles_per_env)
        return reject(Status::InvalidArgument, "MPM particle slice exceeds its environment");
    if (particles.surface_info.size() != cap.particle_surfaces_per_env ||
        particles.surface_edge_info.size() != particles.surface_info.size() ||
        particles.surface_edges.size() != cap.particle_surface_edges_per_env ||
        particles.surface_edge_tree.size() != cap.particle_surface_edge_nodes_per_env ||
        particles.surface_triangle_edges.size() != uint64_t{cap.particle_surface_triangles} * 3u ||
        particles.surface_triangle_vertex_owner.size() != uint64_t{cap.particle_surface_triangles} * 3u ||
        particles.surface_thickness.size() != particles.surface_info.size() ||
        particles.surface_self_thickness.size() != particles.surface_info.size() ||
        particles.surface_self_contact.size() != particles.surface_info.size() ||
        particles.surface_triangles.size() != uint64_t{cap.particle_surface_triangles} * 3u ||
        particles.surface_tree.size() != cap.particle_surface_nodes_per_env)
        return reject(Status::InvalidArgument, "particle surface topology counts disagree");
    const auto& neighbour_offsets = particles.surface_neighbour_offsets;
    if (cap.particle_surfaces_per_env == 0u
            ? !neighbour_offsets.empty() || !particles.surface_neighbours.empty() ||
              cap.particle_surface_neighbours_per_env != 0u
            : neighbour_offsets.size() != uint64_t{cap.particles_per_env} + 1u || neighbour_offsets.front() != 0u ||
              neighbour_offsets.back() != particles.surface_neighbours.size() ||
              particles.surface_neighbours.size() != cap.particle_surface_neighbours_per_env ||
              !std::is_sorted(neighbour_offsets.begin(), neighbour_offsets.end()) ||
              std::any_of(particles.surface_neighbours.begin(), particles.surface_neighbours.end(),
                          [&](uint32_t particle) { return particle >= cap.particles_per_env; }))
        return reject(Status::InvalidArgument, "particle surface neighbours disagree with the particle count");
    if (cap.particle_surfaces_per_env > 0u)
        for (uint32_t particle = 0u; particle < cap.particles_per_env; ++particle)
            if (!std::is_sorted(particles.surface_neighbours.begin() + neighbour_offsets[particle],
                                particles.surface_neighbours.begin() + neighbour_offsets[particle + 1u]))
                return reject(Status::InvalidArgument, "particle surface neighbours must be sorted per particle");
    if (particles.half_thickness.size() != cap.particles_per_env ||
        particles.self_half_thickness.size() != cap.particles_per_env ||
        particles.friction.size() != cap.particles_per_env)
        return reject(Status::InvalidArgument, "particle contact materials disagree with the particle count");
    for (uint32_t particle = 0u; particle < cap.particles_per_env; ++particle)
        if (!std::isfinite(particles.half_thickness[particle]) || particles.half_thickness[particle] < 0.0f ||
            !std::isfinite(particles.self_half_thickness[particle]) || particles.self_half_thickness[particle] < 0.0f ||
            !std::isfinite(particles.friction[particle]) || particles.friction[particle] < 0.0f)
            return reject(Status::InvalidArgument, "invalid particle contact material");
    const collision::MeshSurfaceView particle_mesh{
        reinterpret_cast<const float*>(particles.initial_pos.data()), particles.surface_triangles.data(),
        particles.surface_tree.data(), {cap.particles_per_env, cap.particle_surface_triangles,
                                       cap.particle_surface_nodes_per_env}};
    for (uint32_t surface = 0u; surface < cap.particle_surfaces_per_env; ++surface) {
        const auto& info = particles.surface_info[surface];
        const auto& edge_info = particles.surface_edge_info[surface];
        const bool triangle_surface = info.triangle_count > 0u;
        const bool geometry_valid = triangle_surface
            ? collision::MeshSurfaceRangeValid(particle_mesh, info)
            : info.node_count == 0u && info.vertex_count > 0u &&
              info.vertex_offset <= cap.particles_per_env &&
              info.vertex_count <= cap.particles_per_env - info.vertex_offset;
        if (!geometry_valid ||
            edge_info.vertex_offset != info.vertex_offset ||
            edge_info.edge_offset > particles.surface_edges.size() ||
            edge_info.edge_count > particles.surface_edges.size() - edge_info.edge_offset ||
            edge_info.node_offset > particles.surface_edge_tree.size() ||
            edge_info.node_count > particles.surface_edge_tree.size() - edge_info.node_offset ||
            edge_info.edge_count == 0u ||
            edge_info.node_count != 2u * edge_info.edge_count - 1u ||
            particles.initial_pos.size() != cap.particles_per_env ||
            !std::isfinite(particles.surface_thickness[surface]) || particles.surface_thickness[surface] < 0.0f ||
            !std::isfinite(particles.surface_self_thickness[surface]) ||
            particles.surface_self_thickness[surface] < 0.0f || particles.surface_self_contact[surface] > 1u ||
            (triangle_surface && info.node_count != uint64_t{info.triangle_count} * 2u - 1u))
            return reject(Status::InvalidArgument, "invalid particle surface");
        for (uint32_t vertex = 0u; vertex < info.vertex_count; ++vertex)
            if (particles.half_thickness[info.vertex_offset + vertex] > particles.surface_thickness[surface] ||
                particles.self_half_thickness[info.vertex_offset + vertex] > particles.surface_self_thickness[surface])
                return reject(Status::InvalidArgument, "particle surface does not bound its vertex thickness");
        for (uint32_t triangle = 0u; triangle < info.triangle_count; ++triangle)
            for (uint32_t side = 0u; side < 3u; ++side) {
                const uint32_t owner = particles.surface_triangle_vertex_owner[
                    static_cast<size_t>(info.triangle_offset + triangle) * 3u + side];
                if (owner > triangle) return reject(Status::InvalidArgument,
                    "particle surface vertex owner is invalid");
                const uint32_t edge_id = particles.surface_triangle_edges[
                    static_cast<size_t>(info.triangle_offset + triangle) * 3u + side];
                if (edge_id == ~0u) {
                    math::Vec3 v0, v1, v2;
                    if (!collision::MeshSurfaceTriangle(particle_mesh, info, triangle, v0, v1, v2) ||
                        (v1 - v0).Cross(v2 - v0).LengthSq() > 0.0f)
                        return reject(Status::InvalidArgument, "particle surface has a missing edge");
                    continue;
                }
                if (edge_id >= edge_info.edge_count) return reject(Status::InvalidArgument,
                    "particle triangle has an invalid edge");
                const auto& edge = particles.surface_edges[edge_info.edge_offset + edge_id];
                if (edge.triangle0 != triangle && edge.triangle1 != triangle)
                    return reject(Status::InvalidArgument, "particle triangle edge is not incident");
            }
        std::vector<uint8_t> seen(info.triangle_count, 0u);
        for (uint32_t node = 0u; node < info.node_count; ++node) {
            const auto& entry = particles.surface_tree[info.node_offset + node];
            if (entry.escape <= node || entry.escape > info.node_count)
                return reject(Status::InvalidArgument, "invalid particle surface tree escape");
            if (entry.triangle == ~0u) {
                if (node + 1u >= info.node_count)
                    return reject(Status::InvalidArgument, "particle surface tree has no children");
                const auto& left = particles.surface_tree[info.node_offset + node + 1u];
                if (left.escape <= node + 1u || left.escape >= entry.escape ||
                    particles.surface_tree[info.node_offset + left.escape].escape != entry.escape)
                    return reject(Status::InvalidArgument, "invalid particle surface tree children");
            } else {
                if (entry.triangle >= info.triangle_count || entry.escape != node + 1u || seen[entry.triangle]++)
                    return reject(Status::InvalidArgument, "invalid particle surface tree leaf");
                const size_t at = size_t{info.triangle_offset + entry.triangle} * 3u;
                for (uint32_t j = 0u; j < 3u; ++j) {
                    const uint32_t vertex = particles.surface_triangles[at + j];
                    if (vertex >= info.vertex_count || info.vertex_offset + vertex < MpmParticlesPerEnv())
                        return reject(Status::InvalidArgument, "particle surface must reference row-coupled particles");
                }
            }
        }
        if ((triangle_surface && particles.surface_tree[info.node_offset].escape != info.node_count) ||
            std::find(seen.begin(), seen.end(), 0u) != seen.end())
            return reject(Status::InvalidArgument, "particle surface tree omits geometry");
        for (uint32_t edge_id = 0u; edge_id < edge_info.edge_count; ++edge_id) {
            const auto& edge = particles.surface_edges[edge_info.edge_offset + edge_id];
            if (edge.vertex0 >= info.vertex_count || edge.vertex1 >= info.vertex_count ||
                info.vertex_offset + edge.vertex0 < MpmParticlesPerEnv() ||
                info.vertex_offset + edge.vertex1 < MpmParticlesPerEnv())
                return reject(Status::InvalidArgument, "particle surface edge has an invalid vertex");
        }
    }
    if (mpm_materials.size() != cap.mpm_material_count)
        return reject(Status::InvalidArgument, "MPM material table count disagrees with capacity");
    for (const MpmMaterial& m : mpm_materials)
        if (!material::ValidMpmMaterial(m))
            return reject(Status::InvalidArgument, "unknown or invalid MPM material");
    for (uint32_t id : particles.initial_material_id)
        if (id >= cap.mpm_material_count)
            return reject(Status::InvalidArgument, "MPM particle material index is out of range");
    const size_t mpm_count = MpmParticlesPerEnv();
    if (mpm_count > 0) {
        if (particles.initial_pos.size() < mpm_count || particles.inv_mass.size() < mpm_count ||
            particles.initial_vel.size() < mpm_count || particles.initial_vol0.size() != mpm_count ||
            (!particles.initial_material_id.empty() && particles.initial_material_id.size() != mpm_count))
            return reject(Status::InvalidArgument, "incomplete MPM initial particle state");
        for (const auto* stream : {&particles.initial_F, &particles.initial_C, &particles.initial_plastic_F}) {
            if (!stream->empty() && stream->size() != 9u*mpm_count)
                return reject(Status::InvalidArgument, "MPM initial matrix stream length differs from its particle range");
            for (float value : *stream) if (!std::isfinite(value))
                return reject(Status::InvalidArgument, "MPM initial matrices must be finite");
        }
        if (!particles.initial_equivalent_plastic_strain.empty() &&
            particles.initial_equivalent_plastic_strain.size() != mpm_count)
            return reject(Status::InvalidArgument, "MPM initial plastic strain length differs from its particle range");
        for (size_t i = 0; i < mpm_count; ++i) {
            const auto p = particles.initial_pos[i], v = particles.initial_vel[i];
            const float inverse = particles.inv_mass[i], volume = particles.initial_vol0[i];
            if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) && std::isfinite(v.x) &&
                  std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(inverse) && inverse >= 0 &&
                  std::isfinite(volume) && volume > 0))
                return reject(Status::InvalidArgument, "invalid MPM initial position, velocity, mass or rest volume");
            for (const auto* stream : {&particles.initial_F, &particles.initial_plastic_F}) if (!stream->empty()) {
                const float* matrix = stream->data() + 9u*i;
                const double determinant = double(matrix[0])*(double(matrix[4])*matrix[8] - double(matrix[5])*matrix[7]) +
                    double(matrix[1])*(double(matrix[5])*matrix[6] - double(matrix[3])*matrix[8]) +
                    double(matrix[2])*(double(matrix[3])*matrix[7] - double(matrix[4])*matrix[6]);
                if (!(determinant > 0 && std::isfinite(determinant)))
                    return reject(Status::InvalidArgument, "MPM initial deformation gradients require positive determinants");
            }
            const uint32_t id = particles.initial_material_id.empty() ? 0u : particles.initial_material_id[i];
            const bool plastic = id < mpm_materials.size() && mpm_materials[id].model_kind == MpmMaterial::kHenckyJ2;
            if (!particles.initial_equivalent_plastic_strain.empty()) {
                const float strain = particles.initial_equivalent_plastic_strain[i];
                if (!(std::isfinite(strain) && strain >= 0 && (plastic || strain == 0)))
                    return reject(Status::InvalidArgument, "initial equivalent plastic strain requires Hencky J2");
            }
            if (!plastic && !particles.initial_plastic_F.empty())
                for (size_t component = 0; component < 9; ++component)
                    if (particles.initial_plastic_F[9u*i+component] != (component % 4 == 0 ? 1.0f : 0.0f))
                        return reject(Status::InvalidArgument, "initial plastic deformation requires Hencky J2");
        }
    }
    for (uint64_t count : {uint64_t(n), uint64_t(k), uint64_t(cap.bodies_per_env),
                           uint64_t(cap.particles_per_env), uint64_t(cap.aero_tris_per_env) * 3u,
                           uint64_t(cap.particle_surface_nodes_per_env), uint64_t(cap.point_endpoints_per_env),
                           uint64_t(cap.point_endpoint_terms_per_env)}) {
        if (count * cap.env_count > limit)
            return reject(Status::InvalidArgument, "topology exceeds 32-bit device indexing");
    }
    if (cap.dofs_per_env > phi::kMaxArticulationDof)
        return reject(Status::Unsupported, "articulation DOF exceeds the solver capacity");
    if (drive_mode > static_cast<uint32_t>(phi::ArticulationControlMode::Actuator))
        return reject(Status::InvalidArgument, "unknown articulation control mode");
    if (n == 0u && cap.dofs_per_env != 0u)
        return reject(Status::InvalidArgument, "DOFs require articulation links");
    if (n != 0u) {
        if (k == 0u || a.link_count != n || a.articulation_count != k ||
            a.joint_type.size() != n || a.parent_link.size() != n)
            return reject(Status::InvalidArgument, "articulation topology counts disagree");
        const bool implicit_span = k == 1u && a.articulation_link_count.empty() &&
                                   a.articulation_link_offset.empty();
        if (!implicit_span && (a.articulation_link_count.size() != k ||
                               a.articulation_link_offset.size() != k))
            return reject(Status::InvalidArgument, "articulation spans are incomplete");
        if ((!a.base_poses.empty() && a.base_poses.size() != k) ||
            (k > 1u && a.base_poses.size() != k) ||
            (!a.link_to_articulation.empty() && a.link_to_articulation.size() != n))
            return reject(Status::InvalidArgument, "articulation ownership tables are incomplete");
        uint32_t covered = 0u, widest = 0u;
        std::vector<uint32_t> expected_links, expected_components;
        for (uint32_t tree = 0u; tree < k; ++tree) {
            const uint32_t offset = implicit_span ? 0u : a.articulation_link_offset[tree];
            const uint32_t count = implicit_span ? n : a.articulation_link_count[tree];
            if (count == 0u || offset != covered || uint64_t(offset) + count > n)
                return reject(Status::InvalidArgument, "articulation spans must cover links without gaps or overlap");
            if (drive_mode == static_cast<uint32_t>(phi::ArticulationControlMode::Osc) &&
                osc_task_link >= count)
                return reject(Status::InvalidArgument, "OSC task link is outside its articulation");
            uint32_t dofs = 0u;
            for (uint32_t local = 0u; local < count; ++local) {
                const uint32_t link = offset + local;
                const uint32_t parent = a.parent_link[link];
                const auto type = static_cast<Joint>(a.joint_type[link]);
                if ((local == 0u && parent != ~0u) || (local != 0u && parent >= local))
                    return reject(Status::InvalidArgument, "parent must precede its child inside the same articulation");
                if (!a.link_to_articulation.empty() && a.link_to_articulation[link] != tree)
                    return reject(Status::InvalidArgument, "link owner disagrees with its articulation span");
                uint32_t width = 0u;
                switch (type) {
                    case Joint::Fixed: break;
                    case Joint::Revolute: case Joint::Prismatic: width = 1u; break;
                    case Joint::Spherical: width = 3u; break;
                    case Joint::FloatingBase:
                        if (local != 0u)
                            return reject(Status::InvalidArgument, "floating joint must be an articulation root");
                        width = 6u;
                        break;
                    default: return reject(Status::Unsupported, "joint type is not supported by the articulation solver");
                }
                dofs += width;
                if (tree == 0u) {
                    for (uint32_t component = 0u; component < width; ++component) {
                        expected_links.push_back(link);
                        expected_components.push_back(width > 1u ? component : ~0u);
                    }
                }
            }
            // Each articulation builds its own DOF map inside the shared per-articulation stride.
            if (dofs > cap.dofs_per_env)
                return reject(Status::Unsupported, "actual articulation DOFs exceed the shared DOF stride");
            widest = std::max(widest, dofs);
            covered += count;
        }
        if (covered != n)
            return reject(Status::InvalidArgument, "articulation spans leave uncovered links");
        if (widest != cap.dofs_per_env || widest != a.dof_count)
            return reject(Status::Unsupported, "widest articulation disagrees with the shared DOF stride");
        if ((!dof_to_link.empty() || !dof_to_component.empty()) &&
            (dof_to_link != expected_links || dof_to_component != expected_components))
            return reject(Status::InvalidArgument, "DOF map does not match the articulation joint layout");
    }
    if (body_init.size() > cap.bodies_per_env)
        return reject(Status::InvalidArgument, "body state exceeds the declared topology");
    if (body_gravity_compensation.size() > cap.bodies_per_env)
        return reject(Status::InvalidArgument, "gravity compensation exceeds the body topology");
    for (float compensation : body_gravity_compensation)
        if (!std::isfinite(compensation))
            return reject(Status::InvalidArgument, "body gravity compensation must be finite");
    for (const auto& body : body_init) {
        if (!std::isfinite(body.inv_mass) || body.inv_mass < 0.0f)
            return reject(Status::InvalidArgument, "body inverse mass must be finite and nonnegative");
        if (body.inv_mass > 0.0f) {
            for (float value : {body.inv_inertia.x, body.inv_inertia.y, body.inv_inertia.z}) {
                if (!(value > 0.0f) || !std::isfinite(value) || !std::isfinite(1.0f / value))
                    return reject(Status::InvalidArgument, "dynamic principal inertia must be finite and positive");
            }
        }
    }
    const auto& p = particles;
    const uint64_t incidences = p.aero_tri_verts.size();
    if (p.aero_tri_area.size() > limit)
        return reject(Status::InvalidArgument, "particle structural elements exceed device indexing");
    if (incidences > limit)
        return reject(Status::InvalidArgument, "particle structural incidence exceeds device indexing");
    if (incidences > 0u) {
        if (p.initial_pos.size() != cap.particles_per_env)
            return reject(Status::InvalidArgument, "particle topology requires complete rest positions");
        for (const auto& position : p.initial_pos)
            if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z))
                return reject(Status::InvalidArgument, "particle rest positions must be finite");
    }
    for (float value : {p.aero_drag_normal, p.aero_drag_tangent, p.aero_drag_max_dv})
        if (!std::isfinite(value) || value < 0.0f)
            return reject(Status::InvalidArgument, "aerodynamic coefficients must be finite and nonnegative");
    if (p.aero_tri_area.size() != cap.aero_tris_per_env ||
        p.aero_tri_verts.size() != uint64_t(cap.aero_tris_per_env) * 3u)
        return reject(Status::InvalidArgument, "aerodynamic triangle counts disagree");
    for (uint32_t t = 0; t < cap.aero_tris_per_env; ++t) {
        const auto* v = p.aero_tri_verts.data() + t * 3u;
        if (v[0] >= cap.particles_per_env || v[1] >= cap.particles_per_env ||
            v[2] >= cap.particles_per_env || v[0] == v[1] || v[0] == v[2] || v[1] == v[2] ||
            !std::isfinite(p.aero_tri_area[t]) || p.aero_tri_area[t] < 0.0f)
            return reject(Status::InvalidArgument, "invalid aerodynamic triangle indices or area");
    }
    if (!std::isfinite(loop_position_beta) || loop_position_beta < 0.0f ||
        !std::isfinite(loop_position_slop) || loop_position_slop < 0.0f ||
        !std::isfinite(loop_position_reg) || loop_position_reg < 0.0f)
        return reject(Status::InvalidArgument, "loop position parameters must be finite and nonnegative");
    if (loop_constraints.size() != cap.bilateral_loop_count_per_env)
        return reject(Status::InvalidArgument, "loop constraint count disagrees with capacity");
    if (cap.bilateral_loop_count_per_env == 0u && cap.bilateral_loop_rows_per_env != 0u)
        return reject(Status::InvalidArgument, "loop row capacity set without loop constraints");
    auto finite_vec3 = [](const math::Vec3& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    auto finite_xform = [&](const math::Transform& tf) {
        return finite_vec3(tf.position) && std::isfinite(tf.rotation.w) &&
               std::isfinite(tf.rotation.x) && std::isfinite(tf.rotation.y) &&
               std::isfinite(tf.rotation.z);
    };
    for (const LoopConstraintDesc& d : loop_constraints) {
        const auto kind = static_cast<LoopConstraintKind>(d.type);
        const uint32_t expected_rows = LoopConstraintRowCount(kind);
        if (expected_rows == 0u || d.row_count != expected_rows ||
            uint64_t{d.row_offset} + d.row_count > cap.bilateral_loop_rows_per_env)
            return reject(Status::InvalidArgument, "invalid loop constraint type or row span");
        if (d.law_source > static_cast<uint8_t>(constraint::LawSource::MuJoCo))
            return reject(Status::InvalidArgument, "invalid loop constraint law source");
        if (!finite_xform(d.frame_a) || !finite_xform(d.frame_b) ||
            !finite_vec3(d.axis_a) || !finite_vec3(d.axis_b) ||
            !std::isfinite(d.rest_length) || d.rest_length < 0.0f ||
            !std::isfinite(d.torquescale) || !(d.torquescale > 0.0f) ||
            !std::isfinite(d.regularization) || d.regularization < 0.0f ||
            !std::isfinite(d.solref[0]) || !std::isfinite(d.solref[1]))
            return reject(Status::InvalidArgument, "loop constraint parameters must be finite and valid");
        for (float v : d.solimp)
            if (!std::isfinite(v))
                return reject(Status::InvalidArgument, "loop constraint solimp must be finite");
        auto check_side = [&](uint32_t side_kind, uint32_t idx, uint32_t art) {
            if (side_kind == kNkSideStatic) return idx == ~0u;
            if (side_kind == kNkSideRigid) return idx < cap.bodies_per_env;
            if (side_kind == kNkSideArtic) return idx < cap.links_per_env && art < cap.articulations_per_env;
            return false;
        };
        if (!check_side(d.side_a_kind, d.side_a_index, d.side_a_artic) ||
            !check_side(d.side_b_kind, d.side_b_index, d.side_b_artic))
            return reject(Status::InvalidArgument, "invalid loop constraint endpoint");
        if ((d.flags & loop_flags::kActive) != 0u) {
            if (d.side_a_kind == kNkSideStatic && d.side_b_kind == kNkSideStatic)
                return reject(Status::InvalidArgument, "active loop constraint cannot join two static sides");
            if (d.side_a_kind == d.side_b_kind && d.side_a_index == d.side_b_index &&
                (d.side_a_kind != kNkSideArtic || d.side_a_artic == d.side_b_artic))
                return reject(Status::InvalidArgument, "active loop constraint cannot self-attach");
        }
        if (d.side_a_kind == kNkSideArtic && d.side_b_kind == kNkSideArtic &&
            d.side_a_artic == d.side_b_artic) {
            const uint32_t art_links = d.side_a_artic < a.articulation_link_count.size()
                ? a.articulation_link_count[d.side_a_artic] : cap.links_per_env;
            if (d.lca_local_link >= art_links)
                return reject(Status::InvalidArgument, "invalid intra-articulation loop LCA link");
        }
    }
    if (tendon_sites.size() != cap.tendon_sites_count ||
        tendon_wrap_geoms.size() != cap.tendon_wrap_geoms_count ||
        tendon_path_items.size() != cap.tendon_path_items_count ||
        tendon_descs.size() != cap.spatial_tendons_per_env ||
        tendon_actuators.size() != cap.tendon_actuators_per_env)
        return reject(Status::InvalidArgument, "spatial tendon table counts disagree with capacities");
    for (const TendonSiteDesc& s : tendon_sites) {
        if (s.owner_kind == kNkSideArtic &&
            (s.owner_index >= cap.articulations_per_env || s.link_index >= cap.links_per_env))
            return reject(Status::InvalidArgument, "tendon site references invalid articulation link");
        if (s.owner_kind == kNkSideRigid && s.owner_index >= cap.bodies_per_env)
            return reject(Status::InvalidArgument, "tendon site references invalid rigid body");
    }
    for (const TendonWrapGeomDesc& g : tendon_wrap_geoms) {
        if (g.geom_kind > kTendonWrapCylinder || !std::isfinite(g.radius) || !(g.radius > 0.0f))
            return reject(Status::InvalidArgument, "tendon wrap geom has invalid kind or radius");
        if (g.owner_kind == kNkSideArtic &&
            (g.owner_index >= cap.articulations_per_env || g.link_index >= cap.links_per_env))
            return reject(Status::InvalidArgument, "tendon wrap geom references invalid articulation link");
        if (g.owner_kind == kNkSideRigid && g.owner_index >= cap.bodies_per_env)
            return reject(Status::InvalidArgument, "tendon wrap geom references invalid rigid body");
    }
    for (const TendonDesc& td : tendon_descs) {
        if (td.kind > kTendonKindFixed || td.item_offset > tendon_path_items.size() ||
            td.item_count > tendon_path_items.size() - td.item_offset)
            return reject(Status::InvalidArgument, "tendon descriptor has invalid item range");
        if (!std::isfinite(td.stiffness) || td.stiffness < 0.0f ||
            !std::isfinite(td.damping) || td.damping < 0.0f ||
            !std::isfinite(td.frictionloss) || td.frictionloss < 0.0f)
            return reject(Status::InvalidArgument, "tendon descriptor has invalid compliance parameters");
        if (td.row_offset > cap.spatial_tendon_rows_per_env ||
            td.row_count > cap.spatial_tendon_rows_per_env - td.row_offset)
            return reject(Status::InvalidArgument, "tendon descriptor row range exceeds band capacity");
        for (uint32_t i = 0u; i < td.item_count; ++i) {
            const TendonPathItem& item = tendon_path_items[td.item_offset + i];
            if (item.kind == kTendonItemSite && item.index >= tendon_sites.size())
                return reject(Status::InvalidArgument, "tendon site item out of range");
            if (item.kind == kTendonItemGeom &&
                (item.index >= tendon_wrap_geoms.size() ||
                 (item.side_site != kInvalidTendonIndex && item.side_site >= tendon_sites.size())))
                return reject(Status::InvalidArgument, "tendon wrap geom item out of range");
            if (item.kind == kTendonItemPulley && (!std::isfinite(item.coef) || !(item.coef > 0.0f)))
                return reject(Status::InvalidArgument, "tendon pulley divisor must be positive");
            if (item.kind == kTendonItemJoint && (item.index >= cap.links_per_env || !std::isfinite(item.coef)))
                return reject(Status::InvalidArgument, "fixed tendon joint item out of range");
        }
    }
    for (const TendonActuatorDesc& act : tendon_actuators) {
        if (act.tendon_index >= tendon_descs.size() || act.mode > kTendonActVelocity ||
            act.row_offset >= cap.spatial_tendon_rows_per_env || !std::isfinite(act.gear))
            return reject(Status::InvalidArgument, "tendon actuator descriptor is invalid");
    }
    return ValidateVertexBlocks(reason);
}

phi::Status Model::ValidateVertexBlocks(std::string* reason) const {
    auto reject = [&](phi::Status status, const std::string& message) {
        if (reason) *reason = message;
        return status;
    };
    using phi::Status;
    const auto& cap = capacities;
    const auto& p = particles;
    const uint32_t vertices = cap.vbd_vertices_per_env;
    if (vertices == 0u) {
        if (!p.vbd_elements.empty() || !p.vbd_incidence.empty() || !p.vbd_color_vertices.empty() ||
            cap.vbd_colors != 0u || cap.vbd_elements_per_env != 0u || cap.vbd_coarse_levels != 0u ||
            cap.vbd_coarse_nodes != 0u || cap.vbd_coarse_children != 0u || !p.vbd_coarse_parents.empty())
            return reject(Status::InvalidArgument, "vertex-block tables without vertex-block particles");
        return Status::Ok;
    }
    if (uint64_t{cap.vbd_particle_begin} + vertices > cap.particles_per_env ||
        cap.vbd_particle_begin < p.n_mpm_particles || p.inv_mass.size() != cap.particles_per_env)
        return reject(Status::InvalidArgument, "vertex-block range exceeds its row-coupled particles");
    if (p.vbd_elements.size() != cap.vbd_elements_per_env ||
        p.vbd_incidence_offsets.size() != uint64_t{vertices} + 1u ||
        p.vbd_incidence.size() != cap.vbd_incidence_per_env ||
        p.vbd_color_vertices.size() != cap.vbd_dynamic_vertices_per_env ||
        p.vbd_color_segments.size() != uint64_t{cap.vbd_colors} * 2u ||
        p.vbd_incidence_offsets.front() != 0u || p.vbd_incidence_offsets.back() != p.vbd_incidence.size())
        return reject(Status::InvalidArgument, "incomplete vertex-block tables");
    if (uint64_t{p.vbd_elements.size()} * 4u > std::numeric_limits<uint32_t>::max())
        return reject(Status::InvalidArgument, "vertex-block elements exceed incidence packing");
    for (const VbdElement& element : p.vbd_elements) {
        if (element.kind > kVbdTet || !std::isfinite(element.damping) || element.damping < 0.0f)
            return reject(Status::InvalidArgument, "invalid vertex-block element");
        for (uint32_t j = 0u; j < VbdElementVertexCount(element.kind); ++j)
            if (element.vertex[j] >= vertices)
                return reject(Status::InvalidArgument, "vertex-block element index exceeds its range");
        for (float value : element.rest)
            if (!std::isfinite(value))
                return reject(Status::InvalidArgument, "vertex-block rest data must be finite");
        if (element.kind == kVbdTet) {
            const vbd::TetRest r(element);
            if (!(r.xx > 0.0f && r.yy > 0.0f && r.zz != 0.0f && r.mu > 0.0f &&
                  r.lambda + r.mu > 0.0f && std::isfinite(r.Volume()) && r.Volume() > 0.0f))
                return reject(Status::InvalidArgument, "invalid tetrahedron rest metric or elastic moduli");
        }
    }
    for (uint32_t v = 0u; v < vertices; ++v) {
        if (p.vbd_incidence_offsets[v] > p.vbd_incidence_offsets[v + 1u])
            return reject(Status::InvalidArgument, "vertex-block incidence offsets must not decrease");
        for (uint32_t i = p.vbd_incidence_offsets[v]; i < p.vbd_incidence_offsets[v + 1u]; ++i) {
            const uint32_t element = VbdIncidenceElement(p.vbd_incidence[i]);
            const uint32_t local = VbdIncidenceLocal(p.vbd_incidence[i]);
            if (element >= p.vbd_elements.size() ||
                local >= VbdElementVertexCount(p.vbd_elements[element].kind) ||
                p.vbd_elements[element].vertex[local] != v)
                return reject(Status::InvalidArgument, "vertex-block incidence disagrees with its element");
        }
    }
    std::vector<uint8_t> listed(vertices, 0u);
    uint32_t next = 0u;
    for (uint32_t color = 0u; color < cap.vbd_colors; ++color) {
        if (p.vbd_color_segments[2u * color] != next)
            return reject(Status::InvalidArgument, "vertex-block colors must tile their vertex list");
        next += p.vbd_color_segments[2u * color + 1u];
    }
    if (next != p.vbd_color_vertices.size())
        return reject(Status::InvalidArgument, "vertex-block colors must tile their vertex list");
    for (uint32_t v : p.vbd_color_vertices) {
        if (v >= vertices || listed[v] != 0u || !(p.inv_mass[cap.vbd_particle_begin + v] > 0.0f))
            return reject(Status::InvalidArgument, "vertex-block colors must list each dynamic vertex once");
        listed[v] = 1u;
    }
    for (uint32_t v = 0u; v < vertices; ++v)
        if (listed[v] == 0u && p.inv_mass[cap.vbd_particle_begin + v] > 0.0f)
            return reject(Status::InvalidArgument, "vertex-block colors must list each dynamic vertex once");
    // One color's vertices share no element, so its blocks step in parallel.
    std::vector<uint32_t> color_of(vertices, kVbdNoColor);
    for (uint32_t color = 0u; color < cap.vbd_colors; ++color)
        for (uint32_t i = 0u; i < p.vbd_color_segments[2u * color + 1u]; ++i)
            color_of[p.vbd_color_vertices[p.vbd_color_segments[2u * color] + i]] = color;
    for (const VbdElement& element : p.vbd_elements) {
        const uint32_t count = VbdElementVertexCount(element.kind);
        for (uint32_t j = 0u; j < count; ++j)
            for (uint32_t k = j + 1u; k < count; ++k)
                if (element.vertex[j] == element.vertex[k] ||
                    (color_of[element.vertex[j]] != kVbdNoColor &&
                     color_of[element.vertex[j]] == color_of[element.vertex[k]]))
                    return reject(Status::InvalidArgument, "vertex-block element joins one color twice");
    }
    return ValidateVertexBlockLevels(reason);
}

phi::Status Model::ValidateVertexBlockLevels(std::string* reason) const {
    auto reject = [&](const std::string& message) {
        if (reason) *reason = message;
        return phi::Status::InvalidArgument;
    };
    const auto& cap = capacities;
    const auto& p = particles;
    const uint32_t vertices = cap.vbd_vertices_per_env;
    const uint32_t levels = cap.vbd_coarse_levels;
    const uint64_t slots = uint64_t{levels} * vertices * kVbdCoarseParents;
    if (p.vbd_coarse_level_nodes.size() != (levels > 0u ? uint64_t{levels} + 1u : 0u) ||
        p.vbd_coarse_parents.size() != slots || p.vbd_coarse_weights.size() != slots ||
        p.vbd_coarse_child_offsets.size() !=
            (cap.vbd_coarse_nodes > 0u ? uint64_t{cap.vbd_coarse_nodes} + 1u : 0u) ||
        p.vbd_coarse_children.size() != cap.vbd_coarse_children ||
        p.vbd_coarse_child_weights.size() != cap.vbd_coarse_children ||
        (levels == 0u) != (cap.vbd_coarse_nodes == 0u))
        return reject("incomplete vertex-block coarse levels");
    if (levels == 0u) return cap.vbd_coarse_dense_nodes == 0u ? phi::Status::Ok
                                                               : reject("dense level without coarse levels");
    if (p.vbd_coarse_level_nodes.front() != 0u || p.vbd_coarse_level_nodes.back() != cap.vbd_coarse_nodes ||
        p.vbd_coarse_child_offsets.front() != 0u ||
        p.vbd_coarse_child_offsets.back() != cap.vbd_coarse_children)
        return reject("vertex-block coarse tables must tile their nodes");
    const uint32_t last = cap.vbd_coarse_nodes - p.vbd_coarse_level_nodes[levels - 1u];
    if (cap.vbd_coarse_dense_nodes != (last <= kVbdCoarseDenseNodes ? last : 0u))
        return reject("vertex-block dense level disagrees with the last level");
    // Every vertex's parents lie in its level with positive weights summing to one; children mirror them.
    std::vector<uint32_t> children(cap.vbd_coarse_nodes, 0u);
    for (uint32_t level = 0u; level < levels; ++level) {
        const uint32_t first = p.vbd_coarse_level_nodes[level], end = p.vbd_coarse_level_nodes[level + 1u];
        if (end <= first) return reject("vertex-block coarse levels must hold nodes");
        for (uint32_t v = 0u; v < vertices; ++v) {
            double sum = 0.0;
            for (uint32_t j = 0u; j < kVbdCoarseParents; ++j) {
                const uint64_t slot = (uint64_t{level} * vertices + v) * kVbdCoarseParents + j;
                const uint32_t node = p.vbd_coarse_parents[slot];
                const float weight = p.vbd_coarse_weights[slot];
                if (node == ~0u) {
                    if (weight != 0.0f) return reject("unused vertex-block coarse parent with weight");
                    continue;
                }
                if (node < first || node >= end || !(weight > 0.0f) || !std::isfinite(weight))
                    return reject("invalid vertex-block coarse parent");
                sum += weight;
                ++children[node];
            }
            if (sum != 0.0 && std::abs(sum - 1.0) > 1e-5)
                return reject("vertex-block coarse weights must sum to one");
        }
        for (uint32_t node = first; node < end; ++node) {
            const uint32_t begin = p.vbd_coarse_child_offsets[node];
            if (p.vbd_coarse_child_offsets[node + 1u] < begin ||
                p.vbd_coarse_child_offsets[node + 1u] - begin != children[node])
                return reject("vertex-block coarse children disagree with their parents");
            for (uint32_t i = begin; i < p.vbd_coarse_child_offsets[node + 1u]; ++i) {
                const uint32_t v = p.vbd_coarse_children[i];
                bool listed = false;
                for (uint32_t j = 0u; v < vertices && j < kVbdCoarseParents; ++j) {
                    const uint64_t slot = (uint64_t{level} * vertices + v) * kVbdCoarseParents + j;
                    listed = listed || (p.vbd_coarse_parents[slot] == node &&
                                        p.vbd_coarse_weights[slot] == p.vbd_coarse_child_weights[i]);
                }
                if (!listed) return reject("vertex-block coarse children disagree with their parents");
            }
        }
    }
    return phi::Status::Ok;
}

void Model::BuildAeroAdjacency() {
    auto& p = particles;
    p.aero_particle_offset.clear();
    p.aero_particle_count.clear();
    p.aero_incident_tri.clear();
    if (capacities.aero_tris_per_env == 0u) return;
    p.aero_particle_count.assign(capacities.particles_per_env, 0u);
    p.aero_particle_offset.resize(capacities.particles_per_env);
    for (uint32_t vertex : p.aero_tri_verts) ++p.aero_particle_count[vertex];
    uint32_t offset = 0u;
    for (uint32_t i = 0u; i < capacities.particles_per_env; ++i) {
        p.aero_particle_offset[i] = offset;
        offset += p.aero_particle_count[i];
    }
    p.aero_incident_tri.resize(p.aero_tri_verts.size());
    auto cursor = p.aero_particle_offset;
    for (uint32_t t = 0u; t < capacities.aero_tris_per_env; ++t)
        for (uint32_t j = 0u; j < 3u; ++j)
            p.aero_incident_tri[cursor[p.aero_tri_verts[t * 3u + j]]++] = t;
}

phi::Status Model::UploadTo(phi::BufferType* bt, phi::ModelView* out_view) {
    if (bt == nullptr || out_view == nullptr) {
        return phi::Status::Failed;
    }
    const auto topology_status = ValidateTopology();
    if (topology_status != phi::Status::Ok) return topology_status;
    BuildAeroAdjacency();
    capacities.foot_shape_count = static_cast<uint32_t>(feet.size());
    // Capacity contracts (loud-failure discipline): the cooked host tables MUST
    // fit their advertised capacities, else staging would SILENTLY drop the tail
    // (a truncated device model that simulates wrong with no diagnostic). The
    // counts are data-driven (cooked from the scene geometry); the capacities are
    // the compile-time MAX. Fail LOUDLY in ALL builds (not just a debug assert that
    // NDEBUG strips) when a data-driven count overflows its capacity -- never a
    // silent truncate.
    const bool capacities_ok =
        shape_table_rows.size() <= capacities.max_bodies_total &&
        hull_verts.size() <= static_cast<size_t>(capacities.max_hull_verts) * 3u &&
        mesh_surface_info.size() <= capacities.ElementCount(FieldId::MeshSurfaceInfo) &&
        mesh_edge_info.size() <= capacities.ElementCount(FieldId::MeshEdgeInfo) &&
        mesh_triangles.size() <= static_cast<size_t>(capacities.max_mesh_triangles) * 3u &&
        mesh_bvh_nodes.size() <= capacities.max_mesh_bvh_nodes &&
        mesh_edges.size() <= capacities.max_mesh_edges &&
        mesh_edge_nodes.size() <= capacities.max_mesh_edge_nodes &&
        mesh_vertex_sources.size() == capacities.mesh_vertex_source_count &&
        mesh_edge_sources.size() == capacities.mesh_edge_source_count &&
        mesh_triangle_edges.size() <= static_cast<size_t>(capacities.max_mesh_triangles) * 3u &&
        mesh_triangle_vertex_owner.size() <= static_cast<size_t>(capacities.max_mesh_triangles) * 3u;
    assert(capacities_ok && "cooked table exceeds its capacity -> would truncate");
    if (!capacities_ok) {
        return phi::Status::Failed;
    }
    const collision::MeshSurfaceView mesh_view{hull_verts.data(), mesh_triangles.data(),
        mesh_bvh_nodes.data(), {static_cast<uint32_t>(hull_verts.size() / 3u),
            static_cast<uint32_t>(mesh_triangles.size() / 3u),
            static_cast<uint32_t>(mesh_bvh_nodes.size())}};
    if (mesh_triangles.size() % 3u != 0u) return phi::Status::InvalidArgument;
    if (mesh_triangle_edges.size() != mesh_triangles.size()) return phi::Status::InvalidArgument;
    if (mesh_triangle_vertex_owner.size() != mesh_triangles.size()) return phi::Status::InvalidArgument;
    if (mesh_edge_info.size() != mesh_surface_info.size()) return phi::Status::InvalidArgument;
    for (const uint64_t source : mesh_vertex_sources) {
        const uint32_t body = static_cast<uint32_t>(source >> 32u);
        const uint32_t vertex = static_cast<uint32_t>(source);
        if (body >= mesh_surface_info.size() ||
            vertex >= mesh_surface_info[body].vertex_count)
            return phi::Status::InvalidArgument;
    }
    for (const uint64_t source : mesh_edge_sources) {
        const uint32_t body = static_cast<uint32_t>(source >> 32u);
        const uint32_t edge = static_cast<uint32_t>(source);
        if (body >= mesh_edge_info.size() || edge >= mesh_edge_info[body].edge_count)
            return phi::Status::InvalidArgument;
    }
    for (size_t shape = 0u; shape < mesh_edge_info.size(); ++shape) {
        const auto& edge_info = mesh_edge_info[shape];
        const auto& surface = mesh_surface_info[shape];
        if (surface.triangle_count == 0u && edge_info.edge_count == 0u) continue;
        if (edge_info.edge_count == 0u || edge_info.vertex_offset != surface.vertex_offset ||
            edge_info.edge_offset > mesh_edges.size() ||
            edge_info.edge_count > mesh_edges.size() - edge_info.edge_offset ||
            edge_info.node_offset > mesh_edge_nodes.size() ||
            edge_info.node_count > mesh_edge_nodes.size() - edge_info.node_offset ||
            edge_info.node_count != 2u * edge_info.edge_count - 1u)
            return phi::Status::InvalidArgument;
        for (uint32_t i = 0u; i < edge_info.edge_count; ++i) {
            const auto& edge = mesh_edges[edge_info.edge_offset + i];
            if (edge.vertex0 >= surface.vertex_count || edge.vertex1 >= surface.vertex_count ||
                edge.opposite0 >= surface.vertex_count || edge.triangle0 >= surface.triangle_count ||
                (edge.triangle1 != ~0u &&
                 (edge.opposite1 >= surface.vertex_count || edge.triangle1 >= surface.triangle_count)))
                return phi::Status::InvalidArgument;
        }
        for (uint32_t triangle = 0u; triangle < surface.triangle_count; ++triangle)
            for (uint32_t side = 0u; side < 3u; ++side) {
                const uint32_t owner = mesh_triangle_vertex_owner[
                    static_cast<size_t>(surface.triangle_offset + triangle) * 3u + side];
                if (owner > triangle) return phi::Status::InvalidArgument;
                const uint32_t edge_id = mesh_triangle_edges[
                    static_cast<size_t>(surface.triangle_offset + triangle) * 3u + side];
                if (edge_id == ~0u) {
                    math::Vec3 v0, v1, v2;
                    if (!collision::MeshSurfaceTriangle(mesh_view, surface, triangle, v0, v1, v2) ||
                        (v1 - v0).Cross(v2 - v0).LengthSq() > 0.0f)
                        return phi::Status::InvalidArgument;
                    continue;
                }
                if (edge_id >= edge_info.edge_count) return phi::Status::InvalidArgument;
                const auto& edge = mesh_edges[edge_info.edge_offset + edge_id];
                if (edge.triangle0 != triangle && edge.triangle1 != triangle)
                    return phi::Status::InvalidArgument;
            }
    }
    for (const auto& info : mesh_surface_info) {
        if (info.triangle_count == 0u && info.node_count == 0u) continue;
        if (!collision::MeshSurfaceRangeValid(mesh_view, info)) return phi::Status::InvalidArgument;
        std::vector<uint8_t> seen(info.triangle_count, 0u);
        uint32_t leaves = 0u;
        const auto contains = [](const collision::MeshBvhNode& node, math::Vec3 p) {
            return p.x >= node.lower.x && p.x <= node.upper.x &&
                   p.y >= node.lower.y && p.y <= node.upper.y &&
                   p.z >= node.lower.z && p.z <= node.upper.z;
        };
        for (uint32_t n = 0u; n < info.node_count; ++n) {
            const auto& node = mesh_bvh_nodes[info.node_offset + n];
            if (node.escape <= n || node.escape > info.node_count ||
                !contains(node, node.lower) || !contains(node, node.upper))
                return phi::Status::InvalidArgument;
            if (node.triangle == ~0u) {
                if (n + 1u >= info.node_count) return phi::Status::InvalidArgument;
                const auto& left = mesh_bvh_nodes[info.node_offset + n + 1u];
                if (left.escape >= info.node_count || left.escape <= n + 1u)
                    return phi::Status::InvalidArgument;
                const auto& right = mesh_bvh_nodes[info.node_offset + left.escape];
                if (right.escape != node.escape || !contains(node, left.lower) ||
                    !contains(node, left.upper) || !contains(node, right.lower) ||
                    !contains(node, right.upper)) return phi::Status::InvalidArgument;
            } else {
                math::Vec3 a, b, c;
                if (node.escape != n + 1u ||
                    !collision::MeshSurfaceTriangle(mesh_view, info, node.triangle, a, b, c) ||
                    seen[node.triangle] || !contains(node, a) || !contains(node, b) || !contains(node, c))
                    return phi::Status::InvalidArgument;
                seen[node.triangle] = 1u;
                ++leaves;
            }
        }
        if (leaves != info.triangle_count) return phi::Status::InvalidArgument;
    }
    // Enforce the excluded-pairs contract AT THE STAGING BOUNDARY: the device
    // pair-query binary-searches this list, so it MUST be ascending + unique.
    // No cook fills it yet (M5 leaves it empty); normalizing here makes the
    // documented invariant structural instead of trusting future callers.
    // (Sorting an already-sorted list is the identity — zero behavior change.)
    if (!std::is_sorted(excluded_pairs.begin(), excluded_pairs.end())) {
        std::sort(excluded_pairs.begin(), excluded_pairs.end());
    }
    excluded_pairs.erase(
        std::unique(excluded_pairs.begin(), excluded_pairs.end()),
        excluded_pairs.end());
    uint64_t total = 0;
    const std::vector<Segment> segs = ComputeModelSegments(&total);

    std::vector<uint8_t> host(total, 0u);
    for (const Segment& seg : segs) StageModelField(seg.field, seg, host);
    phi::Status transfer_status = phi::Status::Ok;
    phi::Buffer* buf = phi::BufferAlloc(bt, total == 0u ? kAlign : total, &transfer_status);
    if (buf == nullptr) return transfer_status;
    transfer_status = total > 0u ? phi::BufferUpload(buf, host.data(), 0u, total)
                                 : phi::BufferMemset(buf, 0u, 0u, kAlign);
    if (transfer_status != phi::Status::Ok) { phi::BufferFree(buf); return transfer_status; }

    // Fill the view: each pointer = buffer base + section offset.
    auto* base = static_cast<uint8_t*>(phi::BufferBase(buf));
    *out_view = phi::ModelView{};
    for (const Segment& seg : segs) {
        BindModelPointer(*out_view, seg.field, base + seg.offset);
    }

    if (device_buffer_ != nullptr) {
        phi::BufferFree(device_buffer_);
    }
    device_buffer_ = buf;
    return phi::Status::Ok;
}

Model::~Model() {
    if (device_buffer_ != nullptr) {
        phi::BufferFree(device_buffer_);
        device_buffer_ = nullptr;
    }
}

namespace {

// Member-wise move of every host table + scalar (the union/M4 additions
// included). Centralized so the move ctor and move assignment cannot drift.
void MoveModelMembers(Model& dst, Model&& src) {
    dst.capacities = std::move(src.capacities);
    dst.solver_options = src.solver_options;
    dst.articulation = std::move(src.articulation);
    dst.state_sensors = std::move(src.state_sensors);
    dst.shapes = std::move(src.shapes);
    dst.material_buckets = std::move(src.material_buckets);
    dst.contact_profile_shapes = std::move(src.contact_profile_shapes);
    dst.body_material_bucket = std::move(src.body_material_bucket);
    dst.feet = std::move(src.feet);
    dst.hold_drives = std::move(src.hold_drives);
    dst.ground_height = src.ground_height;
    dst.friction_coefficient = src.friction_coefficient;
    dst.baumgarte_max_velocity = src.baumgarte_max_velocity;
    dst.overlap_recovery_velocity = src.overlap_recovery_velocity;
    dst.filter_cross_env = src.filter_cross_env;
    dst.contact_family = src.contact_family;
    dst.drive_mode = src.drive_mode;
    dst.osc_task_link = src.osc_task_link;
    dst.particles = std::move(src.particles);  // M6 particle cook product.
    dst.hull_verts = std::move(src.hull_verts);
    dst.mesh_surface_info = std::move(src.mesh_surface_info);
    dst.mesh_triangles = std::move(src.mesh_triangles);
    dst.mesh_bvh_nodes = std::move(src.mesh_bvh_nodes);
    dst.mesh_edge_info = std::move(src.mesh_edge_info);
    dst.mesh_edges = std::move(src.mesh_edges);
    dst.mesh_edge_nodes = std::move(src.mesh_edge_nodes);
    dst.mesh_vertex_sources = std::move(src.mesh_vertex_sources);
    dst.mesh_edge_sources = std::move(src.mesh_edge_sources);
    dst.mesh_triangle_edges = std::move(src.mesh_triangle_edges);
    dst.mesh_triangle_vertex_owner = std::move(src.mesh_triangle_vertex_owner);
    // L1-c: union_slots / table_enabled_default copies were removed; union_solref/
    // union_solimp renamed to the general path's contact_solref/contact_solimp.
    for (int k = 0; k < 2; ++k) dst.contact_solref[k] = src.contact_solref[k];
    for (int k = 0; k < 5; ++k) dst.contact_solimp[k] = src.contact_solimp[k];
    dst.body_init = std::move(src.body_init);
    dst.body_gravity_compensation = std::move(src.body_gravity_compensation);
    dst.dof_to_link = std::move(src.dof_to_link);
    dst.dof_to_component = std::move(src.dof_to_component);
    // M5 pair-driven / SDF tables (review fix: these were MISSING — a moved
    // Model silently dropped every pair-driven collision table, staging zeros).
    dst.excluded_pairs = std::move(src.excluded_pairs);
    dst.contact_pair_keys = std::move(src.contact_pair_keys);
    dst.contact_pair_profiles = std::move(src.contact_pair_profiles);
    dst.shape_table_rows = std::move(src.shape_table_rows);
    dst.collidable_names = std::move(src.collidable_names);
    dst.samp_points = std::move(src.samp_points);
    dst.samp_ranges = std::move(src.samp_ranges);
    dst.sdf_grids = std::move(src.sdf_grids);
    dst.sdf_cell_keys = std::move(src.sdf_cell_keys);
    dst.sdf_cell_values = std::move(src.sdf_cell_values);
    dst.sdf_cell_gradients = std::move(src.sdf_cell_gradients);
    dst.fsdf_headers = std::move(src.fsdf_headers);
    dst.fsdf_aux_headers = std::move(src.fsdf_aux_headers);
    dst.fsdf_coarse_cells = std::move(src.fsdf_coarse_cells);
    dst.fsdf_coarse_phi = std::move(src.fsdf_coarse_phi);
    dst.fsdf_brick_bounds = std::move(src.fsdf_brick_bounds);
    dst.fsdf_occupancy_l1 = std::move(src.fsdf_occupancy_l1);
    dst.fsdf_occupancy_l0 = std::move(src.fsdf_occupancy_l0);
    dst.fsdf_bricks = std::move(src.fsdf_bricks);
    // General contact pipeline Phase 0/1B: the shape->body inverse tables (R3) +
    // the heightfield grid (H1). These were appended to the Model struct but were
    // MISSING from this manual move list -> they were silently DROPPED on every
    // move (return-by-value cook -> World), leaving body_to_link empty so the
    // PairDriven assembly resolved every collidable as free-rigid (no artic
    // reaction). Moved here so the PairDriven cook's registry survives into World.
    dst.body_to_link = std::move(src.body_to_link);
    dst.body_to_articulation = std::move(src.body_to_articulation);
    dst.body_collidable_link = std::move(src.body_collidable_link);
    dst.body_collidable_local = std::move(src.body_collidable_local);
    dst.body_collidable_body = std::move(src.body_collidable_body);
    dst.heightfields = std::move(src.heightfields);
    dst.heightfield_heights = std::move(src.heightfield_heights);
    dst.loop_constraints = std::move(src.loop_constraints);
    dst.loop_position_beta = src.loop_position_beta;
    dst.loop_position_slop = src.loop_position_slop;
    dst.loop_position_reg = src.loop_position_reg;
    // MLS-MPM material table: MISSING here dropped it on every move, so the World
    // seed guard saw an empty table and skipped staging it (device table all-zero).
    dst.mpm_materials = std::move(src.mpm_materials);
    dst.tendon_sites = std::move(src.tendon_sites);
    dst.tendon_wrap_geoms = std::move(src.tendon_wrap_geoms);
    dst.tendon_path_items = std::move(src.tendon_path_items);
    dst.tendon_descs = std::move(src.tendon_descs);
    dst.tendon_actuators = std::move(src.tendon_actuators);
    dst.initial_tendon_ctrl = std::move(src.initial_tendon_ctrl);
}

}  // namespace

Model::Model(Model&& other) noexcept : device_buffer_(other.device_buffer_) {
    MoveModelMembers(*this, std::move(other));
    other.device_buffer_ = nullptr;
}

Model& Model::operator=(Model&& other) noexcept {
    if (this != &other) {
        if (device_buffer_ != nullptr) {
            phi::BufferFree(device_buffer_);
        }
        MoveModelMembers(*this, std::move(other));
        device_buffer_ = other.device_buffer_;
        other.device_buffer_ = nullptr;
    }
    return *this;
}

} // namespace nuka::nk
