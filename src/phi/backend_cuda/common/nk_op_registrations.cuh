#pragma once

namespace nuka::phi {

void RegisterNkArticulationPipelineOps();

// Domain operator registrars.
void RegisterNkArticulationKinematicsOps();
void RegisterNkArticulationDynamicsOps();
void RegisterNkArticulationDrivesOps();
void RegisterNkRigidIntegrateOps();
void RegisterNkCrbaOps();
void RegisterNkSyncBodyPoseOps();
void RegisterNkSpatialTendonOps();
void RegisterNkNarrowphasePrimsOps();
void RegisterNkNarrowphaseHeightfieldOps();
void RegisterNkNarrowphaseBodyParticleOps();
void RegisterNkBroadphaseOps();
void RegisterNkNarrowphaseSdfOps();
void RegisterNkAssembleContactsOps();
void RegisterNkAssembleJointsOps();
void RegisterNkAssembleWarmstartOps();
void RegisterNkBlockDescentOps();
void RegisterNkSolverTelemetryOps();
void RegisterNkContactRefreshOps();
void RegisterNkParticleOps();
void RegisterNkVertexBlockOps();
void RegisterNkOgcDetectOps();
void RegisterNkMpmOps();
void RegisterNkReadoutOps();
void RegisterNkEnergyLedgerOps();
void RegisterNkContactAuditOps();
void RegisterNkSensorOps();
void RegisterNkDomainRandomizationOps();

}  // namespace nuka::phi
