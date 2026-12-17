"""Canonical pipeline stage taxonomy for Nuka-Physics kernels and NkOps."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

STAGE_CONTROL = "Control & Drives"
STAGE_KINEMATICS = "Kinematics & Dynamics"
STAGE_BROADPHASE = "Broadphase"
STAGE_NARROWPHASE = "Narrowphase & OGC"
STAGE_ROW_ASSEMBLY = "Row Assembly"
STAGE_MPM = "MPM Transfers & Grid"
STAGE_VBD = "VBD / Cloth Prep"
STAGE_SOLVER_PREPARE = "Unified Solver — Prepare"
STAGE_SOLVER_SOLVE = "Unified Solver — Solve (Vel & Pos)"
STAGE_SOLVER_COMMIT = "Unified Solver — Commit & Readout"
STAGE_INTEGRATION = "Integration"
STAGE_DIAGNOSTICS = "Diagnostics / Ledger / Sensors"
STAGE_UNCLASSIFIED = "Other / Unclassified"

CANONICAL_STAGES: Tuple[str, ...] = (
    STAGE_CONTROL,
    STAGE_KINEMATICS,
    STAGE_BROADPHASE,
    STAGE_NARROWPHASE,
    STAGE_ROW_ASSEMBLY,
    STAGE_MPM,
    STAGE_VBD,
    STAGE_SOLVER_PREPARE,
    STAGE_SOLVER_SOLVE,
    STAGE_SOLVER_COMMIT,
    STAGE_INTEGRATION,
    STAGE_DIAGNOSTICS,
    STAGE_UNCLASSIFIED,
)

# Exact NkOp name -> canonical stage (matches src/phi/op_catalog.inc).
NK_OP_TO_STAGE: Dict[str, str] = {
    "ApplyDrives": STAGE_CONTROL,
    "ApplyDynamicsDrives": STAGE_CONTROL,
    "ReadoutDrives": STAGE_CONTROL,
    "FkWorldPoses": STAGE_KINEMATICS,
    "FkLinkVelocities": STAGE_KINEMATICS,
    "ArticulationDynamics": STAGE_KINEMATICS,
    "ArticulationDamping": STAGE_KINEMATICS,
    "IntegrateVelocity": STAGE_KINEMATICS,
    "SyncLinkBodyPose": STAGE_KINEMATICS,
    "MimicReduce": STAGE_KINEMATICS,
    "ReferenceWeights": STAGE_KINEMATICS,
    "SnapshotStepVelocity": STAGE_KINEMATICS,
    "EvaluateSpatialTendons": STAGE_KINEMATICS,
    "BuildAabbs": STAGE_BROADPHASE,
    "LbvhBuild": STAGE_BROADPHASE,
    "LbvhQueryPairs": STAGE_BROADPHASE,
    "NarrowphasePrimitives": STAGE_NARROWPHASE,
    "NarrowphaseSdf": STAGE_NARROWPHASE,
    "NarrowphaseHeightfield": STAGE_NARROWPHASE,
    "NarrowphaseBodyParticle": STAGE_NARROWPHASE,
    "OgcDetect": STAGE_NARROWPHASE,
    "RefitParticleSurfaces": STAGE_NARROWPHASE,
    "ContactWarmStart": STAGE_NARROWPHASE,
    "ContactRefresh": STAGE_NARROWPHASE,
    "AssembleRows": STAGE_ROW_ASSEMBLY,
    "MpmPredict": STAGE_MPM,
    "MpmExchange": STAGE_MPM,
    "MpmCommit": STAGE_MPM,
    "ClothPredict": STAGE_VBD,
    "ClothContactRestart": STAGE_VBD,
    "ClothFinalize": STAGE_VBD,
    "ParticleAeroDrag": STAGE_VBD,
    "ParticlePredict": STAGE_VBD,
    "ParticleProjectionVelocity": STAGE_VBD,
    "ParticleContactDelta": STAGE_VBD,
    "BlockDescentSolve": STAGE_SOLVER_SOLVE,
    "RecordTelemetry": STAGE_SOLVER_COMMIT,
    "IntegratePosition": STAGE_INTEGRATION,
    "ParticleFinalize": STAGE_INTEGRATION,
    "ReadoutContactWrench": STAGE_DIAGNOSTICS,
    "ReadoutEnergyLedger": STAGE_DIAGNOSTICS,
    "ReadoutContactAudit": STAGE_DIAGNOSTICS,
    "ReadoutMotion": STAGE_DIAGNOSTICS,
    "ReadoutSensorWrenches": STAGE_DIAGNOSTICS,
    "ReadoutContactRegion": STAGE_DIAGNOSTICS,
    "ReadoutIntervalState": STAGE_DIAGNOSTICS,
    "ExportObs": STAGE_DIAGNOSTICS,
    "SampleObservation": STAGE_DIAGNOSTICS,
    "ResetObservation": STAGE_DIAGNOSTICS,
    "SampleStateSensor": STAGE_DIAGNOSTICS,
    "AdvanceSensorTime": STAGE_DIAGNOSTICS,
    "AccumulateStep": STAGE_DIAGNOSTICS,
    "ResetEnvs": STAGE_DIAGNOSTICS,
    "SnapshotState": STAGE_DIAGNOSTICS,
    "RestoreState": STAGE_DIAGNOSTICS,
    "RandomizeMaterialBuckets": STAGE_DIAGNOSTICS,
    "RandomizeBodyParams": STAGE_DIAGNOSTICS,
    "ApplyDomainRandomization": STAGE_DIAGNOSTICS,
    "BroadcastLinkParam": STAGE_DIAGNOSTICS,
}

# Exact CUDA kernel shortName -> canonical stage.
EXACT_KERNEL_TO_STAGE: Dict[str, str] = {
    # Control & Drives
    "ApplyAffineDriveKernel": STAGE_CONTROL,
    "ApplyDynamicsDriveKernel": STAGE_CONTROL,
    "ProjectGravityCompensationKernel": STAGE_CONTROL,
    "ReadoutDrivesKernel": STAGE_CONTROL,
    "Go2DriveWriteKernel": STAGE_CONTROL,
    "Go2GainsKernel": STAGE_CONTROL,
    # Kinematics & Dynamics
    "UpdateWorldLinkPosesKernel": STAGE_KINEMATICS,
    "FkLinkVelocitiesKernel": STAGE_KINEMATICS,
    "ArticulationDynamicsKernel": STAGE_KINEMATICS,
    "ArticulationDampingKernel": STAGE_KINEMATICS,
    "ArticulationReferenceWeightsKernel": STAGE_KINEMATICS,
    "BodyReferenceWeightsKernel": STAGE_KINEMATICS,
    "BodyIntegrateVelocityKernel": STAGE_KINEMATICS,
    "SyncLinkBodyPoseKernel": STAGE_KINEMATICS,
    "SyncProxyCollidablePoseKernel": STAGE_KINEMATICS,
    "MimicReduceKernel": STAGE_KINEMATICS,
    "SnapMimicJointsKernel": STAGE_KINEMATICS,
    "FoldMimicJacobianKernel": STAGE_KINEMATICS,
    "ComputeRigidBodyInvariantKernel": STAGE_KINEMATICS,
    "EvaluateSpatialTendonsKernel": STAGE_KINEMATICS,
    "TendonReferenceWeightsKernel": STAGE_KINEMATICS,
    "ReadoutTendonTensionsKernel": STAGE_DIAGNOSTICS,
    "ReadoutTendonActuatorForcesKernel": STAGE_DIAGNOSTICS,
    # Broadphase
    "BuildAabbsKernel": STAGE_BROADPHASE,
    "EnvAllPairsKernel": STAGE_BROADPHASE,
    "BeginPairQueryKernel": STAGE_BROADPHASE,
    "EnvMortonKernel": STAGE_BROADPHASE,
    "EnvInitNodesKernel": STAGE_BROADPHASE,
    "EnvBuildInternalKernel": STAGE_BROADPHASE,
    "EnvPropagateKernel": STAGE_BROADPHASE,
    "EnvQueryPairsKernel": STAGE_BROADPHASE,
    "EnvRefitLeavesKernel": STAGE_BROADPHASE,
    "LbvhPairQueryKernel": STAGE_BROADPHASE,
    "ComputeMortonKernel": STAGE_BROADPHASE,
    "InitNodesKernel": STAGE_BROADPHASE,
    "BuildInternalNodesKernel": STAGE_BROADPHASE,
    "PropagateAabbsKernel": STAGE_BROADPHASE,
    "RefitLeavesKernel": STAGE_BROADPHASE,
    "RefitPropagateKernel": STAGE_BROADPHASE,
    "ReduceCenterBoundsKernel": STAGE_BROADPHASE,
    "PairSortFillKernel": STAGE_BROADPHASE,
    "PairSortScatterKernel": STAGE_BROADPHASE,
    "PairClampCountsKernel": STAGE_BROADPHASE,
    "GeneratePairSlotsKernel": STAGE_BROADPHASE,
    "FlagPairSampleChunksKernel": STAGE_BROADPHASE,
    # Narrowphase & OGC
    "ZeroEnvKernel": STAGE_NARROWPHASE,
    "PairDrivenNarrowphaseKernel": STAGE_NARROWPHASE,
    "PairDrivenSdfKernel": STAGE_NARROWPHASE,
    "PairDrivenFineSdfKernel": STAGE_NARROWPHASE,
    "CountFineSdfPairsKernel": STAGE_NARROWPHASE,
    "CompactFineSdfPairsKernel": STAGE_NARROWPHASE,
    "AccumulateFineSdfContactCountsKernel": STAGE_NARROWPHASE,
    "NarrowphaseSdfKernel": STAGE_NARROWPHASE,
    "NarrowphaseHeightfieldKernel": STAGE_NARROWPHASE,
    "NarrowphaseBodyParticleKernel": STAGE_NARROWPHASE,
    "RefitParticleSurfacesKernel": STAGE_NARROWPHASE,
    "GatherParticleSurfaceKernel": STAGE_NARROWPHASE,
    "LoadParticleSurfaceKernel": STAGE_NARROWPHASE,
    "NormalParticleSurfaceKernel": STAGE_NARROWPHASE,
    "PublishParticleSurfaceKernel": STAGE_NARROWPHASE,
    "SmoothParticleSurfaceKernel": STAGE_NARROWPHASE,
    "PublishReconstructedSurfaceKernel": STAGE_NARROWPHASE,
    "RebuildContactCacheKernel": STAGE_NARROWPHASE,
    "SnapshotContactCacheKernel": STAGE_NARROWPHASE,
    "LocalContactWarmStartKernel": STAGE_NARROWPHASE,
    "PrepareContactWarmStartKernel": STAGE_NARROWPHASE,
    "ContactRefreshKernel": STAGE_NARROWPHASE,
    "ClearOgcSlotsKernel": STAGE_NARROWPHASE,
    "FinalizeOgcCountKernel": STAGE_NARROWPHASE,
    "OgcBodySpeedKernel": STAGE_NARROWPHASE,
    "OgcJointRateKernel": STAGE_NARROWPHASE,
    "OgcParticleVertexFaceKernel": STAGE_NARROWPHASE,
    "OgcParticleEdgeEdgeKernel": STAGE_NARROWPHASE,
    "OgcSphereFaceKernel": STAGE_NARROWPHASE,
    "OgcMixedVertexFaceKernel": STAGE_NARROWPHASE,
    "OgcMixedEdgeEdgeKernel": STAGE_NARROWPHASE,
    "ReframeParticleParticleKernel": STAGE_NARROWPHASE,
    "ReframeParticleRigidKernel": STAGE_NARROWPHASE,
    "ClearTableKernel": STAGE_NARROWPHASE,
    "CompactSourcesKernel": STAGE_NARROWPHASE,
    "InsertEntriesKernel": STAGE_NARROWPHASE,
    "ResolveEntriesKernel": STAGE_NARROWPHASE,
    "RetainedSourcesKernel": STAGE_NARROWPHASE,
    "CacheExtentKernel": STAGE_NARROWPHASE,
    "find_sdf_contact_kernel": STAGE_NARROWPHASE,
    # Row Assembly
    "ClearPairDrivenRowsKernel": STAGE_ROW_ASSEMBLY,
    "InitializeWarpRangesKernel": STAGE_ROW_ASSEMBLY,
    "InitializePairDrivenRangesKernel": STAGE_ROW_ASSEMBLY,
    "EmitPairDrivenRowsKernel": STAGE_ROW_ASSEMBLY,
    "EmitJointRowsKernel": STAGE_ROW_ASSEMBLY,
    "EmitLoopRowsKernel": STAGE_ROW_ASSEMBLY,
    "EmitSpatialTendonRowsKernel": STAGE_ROW_ASSEMBLY,
    "EmitTendonActuatorRowsKernel": STAGE_ROW_ASSEMBLY,
    "ComputeContactChainJacobianKernel": STAGE_ROW_ASSEMBLY,
    "MergeSharedArticulationJacobianKernel": STAGE_ROW_ASSEMBLY,
    "PrepareContactRowsKernel": STAGE_ROW_ASSEMBLY,
    "PackQdotFlatMultiKernel": STAGE_ROW_ASSEMBLY,
    # MPM Transfers & Grid
    "MpmCellKeysKernel": STAGE_MPM,
    "MpmBuildCellRangesKernel": STAGE_MPM,
    "MpmClearBodyReactionKernel": STAGE_MPM,
    "MpmClearStatusBitsKernel": STAGE_MPM,
    "MpmClearStressRowsKernel": STAGE_MPM,
    "MpmEmitStressRowsKernel": STAGE_MPM,
    "MpmG2PGatherKernel": STAGE_MPM,
    "MpmGridFinalizeKernel": STAGE_MPM,
    "MpmGridPrepareKernel": STAGE_MPM,
    "MpmP2GCellsKernel": STAGE_MPM,
    "MpmPrepareTransferInputKernel": STAGE_MPM,
    "MpmUpdateFKernel": STAGE_MPM,
    "ClearSlots": STAGE_MPM,
    "ClassifyReactions": STAGE_MPM,
    "IndexReactions": STAGE_MPM,
    "CountContacts": STAGE_MPM,
    "CountDiagnostics": STAGE_MPM,
    "EmitContacts": STAGE_MPM,
    "EmitBodyContacts": STAGE_MPM,
    "PrepareSamples": STAGE_MPM,
    "QueryBodies": STAGE_MPM,
    "QueryMeshPoints": STAGE_MPM,
    "ReadReactions": STAGE_MPM,
    "ComputeCellKeysKernel": STAGE_MPM,
    "BuildCellRangesKernel": STAGE_MPM,
    "PackKeysKernel": STAGE_MPM,
    "CountCandidatesKernel": STAGE_MPM,
    "FillCandidatesKernel": STAGE_MPM,
    "CountNeighborsKernel": STAGE_MPM,
    "FillNeighborsKernel": STAGE_MPM,
    # VBD / Cloth Prep
    "ClothResponseKernel": STAGE_VBD,
    "ClothPredictKernel": STAGE_VBD,
    "ClothFinalizeKernel": STAGE_VBD,
    "ClothHistoryKernel": STAGE_VBD,
    "ClothAeroGatherKernel": STAGE_VBD,
    "ClothAeroImpulseKernel": STAGE_VBD,
    "CacheMembraneStartKernel": STAGE_VBD,
    "MarkContactRestartKernel": STAGE_VBD,
    "MarkHistoryRestartKernel": STAGE_VBD,
    "RestartContactPredictKernel": STAGE_VBD,
    "ParticlePredictKernel": STAGE_VBD,
    "ParticleProjectionVelocityKernel": STAGE_VBD,
    "ParticleContactDeltaKernel": STAGE_VBD,
    # Unified Solver — Prepare
    "CountTerms": STAGE_SOLVER_PREPARE,
    "FillTerms": STAGE_SOLVER_PREPARE,
    "Canonicalize": STAGE_SOLVER_PREPARE,
    "InitializePoints": STAGE_SOLVER_PREPARE,
    "InitializeDense": STAGE_SOLVER_PREPARE,
    "CompactOwners": STAGE_SOLVER_PREPARE,
    "WordSpansKernel": STAGE_SOLVER_PREPARE,
    "CountIncidenceKernel": STAGE_SOLVER_PREPARE,
    "FillIncidenceKernel": STAGE_SOLVER_PREPARE,
    "SortSmallIncidenceKernel": STAGE_SOLVER_PREPARE,
    "PrepareCacheBucketsKernel": STAGE_SOLVER_PREPARE,
    "FillCacheBucketsKernel": STAGE_SOLVER_PREPARE,
    "CacheDenseIncidenceBoundsKernel": STAGE_SOLVER_PREPARE,
    "CachePointIncidenceJacobiansKernel": STAGE_SOLVER_PREPARE,
    "CacheAugmentedRowsKernel": STAGE_SOLVER_PREPARE,
    "CacheGridRowsKernel": STAGE_SOLVER_PREPARE,
    "CacheMaterialRowsKernel": STAGE_SOLVER_PREPARE,
    "OrderTilesKernel": STAGE_SOLVER_PREPARE,
    "InitializeArticulationBlocksKernel": STAGE_SOLVER_PREPARE,
    "InitializeRigidBlocksKernel": STAGE_SOLVER_PREPARE,
    "InitializeGridBlocksKernel": STAGE_SOLVER_PREPARE,
    "InitializeGridColorScheduleKernel": STAGE_SOLVER_PREPARE,
    "InitializeOwnerCacheColorsKernel": STAGE_SOLVER_PREPARE,
    "InitializeVertexCacheColorsKernel": STAGE_SOLVER_PREPARE,
    "InitializePositionRowsKernel": STAGE_SOLVER_PREPARE,
    "PackBlockRigidSnapshotKernel": STAGE_SOLVER_PREPARE,
    "PackBlockArticulationVelocityKernel": STAGE_SOLVER_PREPARE,
    "StartDualMomentumKernel": STAGE_SOLVER_PREPARE,
    "RestoreDualBaseKernel": STAGE_SOLVER_PREPARE,
    # Unified Solver — Solve (Vel & Pos)
    "NewtonResident": STAGE_SOLVER_SOLVE,
    "NewtonPCG": STAGE_SOLVER_SOLVE,
    "PositionHeads": STAGE_SOLVER_SOLVE,
    "DescendDenseTilesKernel": STAGE_SOLVER_SOLVE,
    "DescendArticulationsKernel": STAGE_SOLVER_SOLVE,
    "DescendRigidBlocksKernel": STAGE_SOLVER_SOLVE,
    "DescendParticlesKernel": STAGE_SOLVER_SOLVE,
    "DescendGridBlocksKernel": STAGE_SOLVER_SOLVE,
    "DualUpdateKernel": STAGE_SOLVER_SOLVE,
    "ExtrapolateDualKernel": STAGE_SOLVER_SOLVE,
    "AdvanceDualMomentumKernel": STAGE_SOLVER_SOLVE,
    "FinishSweepKernel": STAGE_SOLVER_SOLVE,
    "FinishPositionArticulationsKernel": STAGE_SOLVER_SOLVE,
    "GatherImpulseKernel": STAGE_SOLVER_SOLVE,
    "ContactResidualsKernel": STAGE_SOLVER_SOLVE,
    "VertexResidualsKernel": STAGE_SOLVER_SOLVE,
    # Unified Solver — Commit & Readout
    "CommitPoints": STAGE_SOLVER_COMMIT,
    "CommitDense": STAGE_SOLVER_COMMIT,
    "ReadoutOffsets": STAGE_SOLVER_COMMIT,
    "ReadoutRows": STAGE_SOLVER_COMMIT,
    "MeasureRowsKernel": STAGE_SOLVER_COMMIT,
    "MeasureWorstRowsKernel": STAGE_SOLVER_COMMIT,
    "MeasureVerticesKernel": STAGE_SOLVER_COMMIT,
    "MeasureDensePrimalsKernel": STAGE_SOLVER_COMMIT,
    "MeasureGridPrimalsKernel": STAGE_SOLVER_COMMIT,
    "WriteBlockJointLimitImpulsesKernel": STAGE_SOLVER_COMMIT,
    "MapRowContactsKernel": STAGE_SOLVER_COMMIT,
    "OpenTelemetryKernel": STAGE_SOLVER_COMMIT,
    "RecordTelemetryKernel": STAGE_SOLVER_COMMIT,
    "TelemetrySolveKernel": STAGE_SOLVER_COMMIT,
    "RecordSolveKernel": STAGE_SOLVER_COMMIT,
    # Integration
    "IntegratePositionArticulationKernel": STAGE_INTEGRATION,
    "BodyIntegratePositionKernel": STAGE_INTEGRATION,
    "ClearGyroStatusKernel": STAGE_INTEGRATION,
    "ParticleFinalizeKernel": STAGE_INTEGRATION,
    # Diagnostics / Ledger / Sensors
    "EnergyLedgerKernel": STAGE_DIAGNOSTICS,
    "EnergyLinkFramesKernel": STAGE_DIAGNOSTICS,
    "EnergyDampingSplitKernel": STAGE_DIAGNOSTICS,
    "EnergyKinematicImpulseKernel": STAGE_DIAGNOSTICS,
    "EnergyGridClearKernel": STAGE_DIAGNOSTICS,
    "EnergyMpmTransferKernel": STAGE_DIAGNOSTICS,
    "PhysicsStageMetricsKernel": STAGE_DIAGNOSTICS,
    "ContactAuditKernel": STAGE_DIAGNOSTICS,
    "ContactForceKernel": STAGE_DIAGNOSTICS,
    "ContactLinkKernel": STAGE_DIAGNOSTICS,
    "LinkContactWrenchKernel": STAGE_DIAGNOSTICS,
    "LinkSpansKernel": STAGE_DIAGNOSTICS,
    "LegacyContactGeometryKernel": STAGE_DIAGNOSTICS,
    "IntervalStateKernel": STAGE_DIAGNOSTICS,
    "AccumulateStepKernel": STAGE_DIAGNOSTICS,
    "ResetEnvsKernel": STAGE_DIAGNOSTICS,
    "NormalizeDrMaskI32Kernel": STAGE_DIAGNOSTICS,
    "ApplyDomainRandomizationKernel": STAGE_DIAGNOSTICS,
    "BroadcastLinkParamKernel": STAGE_DIAGNOSTICS,
    "ReadoutBodyMotionKernel": STAGE_DIAGNOSTICS,
    "ReadoutLinkMotionKernel": STAGE_DIAGNOSTICS,
    "ReadoutContactImpulseKernel": STAGE_DIAGNOSTICS,
    "ReadoutContactRegionKernel": STAGE_DIAGNOSTICS,
    "ReadoutTransmittedImpulseKernel": STAGE_DIAGNOSTICS,
    "SampleObservationKernel": STAGE_DIAGNOSTICS,
    "ResetObservationKernel": STAGE_DIAGNOSTICS,
    "AdvanceObservationKernel": STAGE_DIAGNOSTICS,
    "ExportObsKernel": STAGE_DIAGNOSTICS,
    "SampleStateSensorKernel": STAGE_DIAGNOSTICS,
    "AdvanceSensorTimeKernel": STAGE_DIAGNOSTICS,
    "Go2HeightScanKernel": STAGE_DIAGNOSTICS,
    "Go2ProprioKernel": STAGE_DIAGNOSTICS,
    "MlpLayerKernel": STAGE_DIAGNOSTICS,
    "GaussianNoiseKernel": STAGE_DIAGNOSTICS,
    "PoissonNoiseKernel": STAGE_DIAGNOSTICS,
    "BatchedLidarTraceKernel": STAGE_DIAGNOSTICS,
    "BatchedSensorPrimaryHitKernel": STAGE_DIAGNOSTICS,
    "BatchedSensorTraceKernel": STAGE_DIAGNOSTICS,
    "RenderDepthKernel": STAGE_DIAGNOSTICS,
    "RenderFrameKernel": STAGE_DIAGNOSTICS,
    "RenderSceneKernel": STAGE_DIAGNOSTICS,
    "FillEnvLightsKernel": STAGE_DIAGNOSTICS,
    "FillEnvMaterialsKernel": STAGE_DIAGNOSTICS,
    "ScatterEnvCamerasKernel": STAGE_DIAGNOSTICS,
    "ScatterEnvInstancesKernel": STAGE_DIAGNOSTICS,
    "ScatterEnvLidarsKernel": STAGE_DIAGNOSTICS,
    "RebaseInstanceIdsKernel": STAGE_DIAGNOSTICS,
    "ReplicateSensorBlasRefsKernel": STAGE_DIAGNOSTICS,
    "AdvanceImagingCounters": STAGE_DIAGNOSTICS,
    "PrepareImagingKeys": STAGE_DIAGNOSTICS,
    "KeepFlagKernel": STAGE_DIAGNOSTICS,
    "NormalizeKernel": STAGE_DIAGNOSTICS,
    "ScatterKernel": STAGE_DIAGNOSTICS,
}

# Prefix and regex fallbacks for families of kernels.
PATTERN_RULES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(Apply.*Drive|ProjectGravityCompensation|ReadoutDrives)"), STAGE_CONTROL),
    (re.compile(r"^(Fk|UpdateWorldLinkPoses|Articulation|BodyIntegrateVelocity|SyncLinkBody|SyncProxyCollidable|Mimic)"), STAGE_KINEMATICS),
    (re.compile(r"^(BuildAabbs|Env(AllPairs|Morton|InitNodes|BuildInternal|Propagate|QueryPairs|Refit)|Lbvh|BeginPairQuery|PairSort|PairClamp)"), STAGE_BROADPHASE),
    (re.compile(r"^(PairDriven(Narrowphase|Sdf)|Narrowphase|Ogc|RefitParticleSurfaces|RebuildContactCache|SnapshotContactCache|LocalContactWarmStart|PrepareContactWarmStart|ContactRefresh)"), STAGE_NARROWPHASE),
    (re.compile(r"^(ClearPairDrivenRows|Initialize(Warp|PairDriven)Ranges|Emit(PairDriven|Joint)Rows|ComputeContactChainJacobian|MergeSharedArticulationJacobian|PrepareContactRows|PackQdotFlat)"), STAGE_ROW_ASSEMBLY),
    (re.compile(r"^Mpm", re.IGNORECASE), STAGE_MPM),
    (re.compile(r"^(Cloth|VertexBlock|Mark(Contact|History)Restart|RestartContactPredict|Particle(Predict|ProjectionVelocity|ContactDelta))"), STAGE_VBD),
    (re.compile(r"^(Multilevel|Coarse|Descend|Newton(Resident|PCG)|PositionHeads)"), STAGE_SOLVER_SOLVE),
    (re.compile(r"^(Commit(Points|Dense)|Readout(Offsets|Rows)|Measure(Rows|WorstRows|Vertices|DensePrimals|GridPrimals)|Telemetry|RecordSolve)"), STAGE_SOLVER_COMMIT),
    (re.compile(r"^(IntegratePosition|BodyIntegratePosition|ClearGyroStatus|ParticleFinalize)"), STAGE_INTEGRATION),
    (re.compile(r"^(Energy|PhysicsStageMetrics|ContactAudit|Sensor|Sample(StateSensor|Observation)|Readout|Render|Batched(Lidar|Sensor))"), STAGE_DIAGNOSTICS),
)

_NEWTON_PCG_RE = re.compile(
    r"NewtonPCG<\s*\([^)]*\)\s*(\d+)\s*,\s*\([^)]*\)\s*(\d+)\s*,\s*\([^)]*\)\s*([01]|true|false)\s*>"
)
_GENERIC_CUB_KERNELS = frozenset({
    "DeviceScanInitKernel",
    "DeviceScanKernel",
    "DeviceCompactInitKernel",
    "DeviceSelectSweepKernel",
    "DeviceRadixSortSingleTileKernel",
    "DeviceRadixSortOnesweepKernel",
    "DeviceRadixSortHistogramKernel",
    "DeviceRadixSortExclusiveSumKernel",
    "DeviceSegmentedRadixSortKernel",
})


def classify_op(op_name: str) -> str:
    """Map an NkOp name from op_catalog.inc or NUKA_STEP_TIMING to a canonical stage."""
    if op_name in NK_OP_TO_STAGE:
        return NK_OP_TO_STAGE[op_name]
    return classify_kernel(op_name, "")


def _classify_by_demangled(short_name: str, demangled_name: str) -> Optional[str]:
    """Use C++ namespace and functor templates from demangledName to disambiguate shared kernels."""
    if not demangled_name:
        return None
    if "nuka::phi::ogc_order::" in demangled_name:
        return STAGE_NARROWPHASE
    if "nuka::phi::contact_cache::" in demangled_name:
        return STAGE_NARROWPHASE
    if "nuka::phi::contact_index::" in demangled_name:
        return STAGE_DIAGNOSTICS
    if "nuka::phi::mpm_contact::" in demangled_name:
        return STAGE_MPM
    if "nuka::collision::gpu::lbvh" in demangled_name:
        return STAGE_BROADPHASE
    if "LargeIncidenceBound" in demangled_name:
        return STAGE_SOLVER_PREPARE
    if "nuka::phi::pal::" in demangled_name:
        if short_name in ("NewtonResident", "NewtonPCG", "PositionHeads"):
            return STAGE_SOLVER_SOLVE
        if short_name in (
            "CommitPoints",
            "CommitDense",
            "ReadoutOffsets",
            "ReadoutRows",
            "WriteBlockJointLimitImpulsesKernel",
            "MapRowContactsKernel",
            "MeasureRowsKernel",
            "MeasureWorstRowsKernel",
            "MeasureVerticesKernel",
        ):
            return STAGE_SOLVER_COMMIT
        return STAGE_SOLVER_PREPARE
    return None


def classify_kernel(short_name: str, demangled_name: str = "") -> str:
    """Classify a CUDA kernel into one of the canonical pipeline stages."""
    ns_stage = _classify_by_demangled(short_name, demangled_name)
    if ns_stage is not None:
        return ns_stage

    if short_name in EXACT_KERNEL_TO_STAGE:
        return EXACT_KERNEL_TO_STAGE[short_name]

    # Default stages for CUB primitives without an explicit Nuka functor namespace.
    if short_name.startswith("DeviceRadixSort") or short_name == "DeviceSegmentedRadixSortKernel":
        return STAGE_BROADPHASE
    if short_name in ("DeviceScanKernel", "DeviceScanInitKernel", "DeviceSelectSweepKernel", "DeviceCompactInitKernel"):
        return STAGE_SOLVER_PREPARE

    for pattern, stage in PATTERN_RULES:
        if pattern.search(short_name):
            return stage

    return STAGE_UNCLASSIFIED


def is_generic_cub_kernel(short_name: str, demangled_name: str = "") -> bool:
    """True when a CUB launch has no explicit Nuka namespace tag in demangledName."""
    if short_name not in _GENERIC_CUB_KERNELS:
        return False
    return _classify_by_demangled(short_name, demangled_name) is None


def format_kernel_label(
    short_name: str,
    demangled_name: str = "",
    pass_tag: Optional[str] = None,
    stage: Optional[str] = None,
) -> str:
    """Return a concise, informative kernel label (splitting NewtonPCG template/pass & CUB callers)."""
    if short_name == "NewtonPCG":
        match = _NEWTON_PCG_RE.search(demangled_name or "")
        if match:
            nt, min_blocks, coop_raw = match.groups()
            mode = "coop" if coop_raw in ("1", "true") else "local"
            label = f"NewtonPCG<{nt},{min_blocks},{mode}>"
        else:
            label = "NewtonPCG"
        return f"{label} [{pass_tag}]" if pass_tag else label

    if short_name in _GENERIC_CUB_KERNELS:
        ctx = _extract_cub_context(demangled_name)
        if ctx:
            return f"{short_name} [{ctx}]"
        if stage and stage != STAGE_UNCLASSIFIED:
            short_stage = _STAGE_SHORT_TAG.get(stage)
            if short_stage:
                return f"{short_name} [{short_stage}]"
    return short_name


_STAGE_SHORT_TAG: Dict[str, str] = {
    STAGE_BROADPHASE: "broadphase",
    STAGE_NARROWPHASE: "narrowphase",
    STAGE_MPM: "mpm",
    STAGE_SOLVER_PREPARE: "solver_prep",
    STAGE_DIAGNOSTICS: "readout",
}


def _extract_cub_context(demangled_name: str) -> Optional[str]:
    """Extract a short Nuka subsystem tag from a CUB kernel's demangled signature."""
    if not demangled_name:
        return None
    for marker, tag in (
        ("nuka::phi::ogc_order::", "ogc_order"),
        ("nuka::phi::contact_cache::", "contact_cache"),
        ("nuka::phi::contact_index::", "contact_index"),
        ("nuka::phi::pal::", "pal"),
        ("LargeIncidenceBound", "incidence"),
        ("nuka::phi::mpm_contact::", "mpm_contact"),
    ):
        if marker in demangled_name:
            return tag
    return None


def refine_step_event_stages(events: Sequence[Dict[str, object]]) -> None:
    """Refine generic CUB helper stages and vel/pos pass tags within one step's ordered events."""
    seen_position_heads = False
    n = len(events)

    # First pass: tag NewtonPCG velocity vs position passes within the step.
    for ev in events:
        short = str(ev["short_name"])
        if short in ("PositionHeads", "InitializePositionRowsKernel"):
            seen_position_heads = True
        elif short == "NewtonPCG":
            ev["pass_tag"] = "pos" if seen_position_heads else "vel"

    # Second pass: resolve generic CUB data kernels using adjacent same-stream launches.
    for i, ev in enumerate(events):
        short = str(ev["short_name"])
        demangled = str(ev.get("demangled_name", ""))
        if not is_generic_cub_kernel(short, demangled):
            continue
        stream_id = ev.get("stream_id")

        if short == "DeviceSegmentedRadixSortKernel":
            prv = _prev_on_stream(events, i, stream_id)
            nxt = _next_on_stream(events, i, stream_id)
            if (prv is not None and prv["short_name"] == "CompactKernel") or (
                nxt is not None and nxt["short_name"] == "LinkSpansKernel"
            ):
                ev["stage"] = STAGE_DIAGNOSTICS
                continue

        if short == "DeviceRadixSortSingleTileKernel":
            prv = _prev_on_stream(events, i, stream_id)
            nxt = _next_on_stream(events, i, stream_id)
            if (prv is not None and prv["short_name"] == "MpmCellKeysKernel") or (
                nxt is not None and nxt["short_name"] == "MpmBuildCellRangesKernel"
            ):
                ev["stage"] = STAGE_MPM
                continue

        if short == "DeviceScanKernel":
            prv = _prev_on_stream(events, i, stream_id)
            nxt = _next_on_stream(events, i, stream_id)
            if prv is not None and prv["short_name"] == "DeviceScanInitKernel":
                prv = _prev_on_stream(events, i - 1, stream_id)
            if (prv is not None and prv["stage"] == STAGE_NARROWPHASE) and (
                nxt is not None and nxt["stage"] == STAGE_NARROWPHASE
            ):
                ev["stage"] = STAGE_NARROWPHASE
            elif (prv is not None and prv["stage"] == STAGE_MPM) and (
                nxt is not None and nxt["stage"] == STAGE_MPM
            ):
                ev["stage"] = STAGE_MPM

    # Third pass: pair CUB init kernels with the immediately following scan/select kernel.
    for i, ev in enumerate(events):
        short = str(ev["short_name"])
        demangled = str(ev.get("demangled_name", ""))
        if not is_generic_cub_kernel(short, demangled):
            continue
        stream_id = ev.get("stream_id")
        if short == "DeviceScanInitKernel":
            nxt = _next_on_stream(events, i, stream_id)
            if nxt is not None and nxt["short_name"] == "DeviceScanKernel":
                ev["stage"] = nxt["stage"]
        elif short == "DeviceCompactInitKernel":
            nxt = _next_on_stream(events, i, stream_id)
            if nxt is not None and nxt["short_name"] == "DeviceSelectSweepKernel":
                ev["stage"] = nxt["stage"]

    # Final pass: build display labels using refined stage and pass_tag.
    for ev in events:
        ev["kernel_label"] = format_kernel_label(
            str(ev["short_name"]),
            str(ev.get("demangled_name", "")),
            pass_tag=ev.get("pass_tag"),  # type: ignore[arg-type]
            stage=str(ev["stage"]),
        )


def _prev_on_stream(
    events: Sequence[Dict[str, object]], idx: int, stream_id: object
) -> Optional[Dict[str, object]]:
    for j in range(idx - 1, -1, -1):
        if events[j].get("stream_id") == stream_id:
            return events[j]
    return None


def _next_on_stream(
    events: Sequence[Dict[str, object]], idx: int, stream_id: object
) -> Optional[Dict[str, object]]:
    for j in range(idx + 1, len(events)):
        if events[j].get("stream_id") == stream_id:
            return events[j]
    return None
