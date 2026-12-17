// CUDA backend operator table and domain pipeline registration entry point.

#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"

namespace nuka::phi {

OpFn g_ops[static_cast<int>(NkOp::Count)] = {};

OpFn GetCudaOp(NkOp op) {
    const int idx = static_cast<int>(op);
    if (idx < 0 || idx >= static_cast<int>(NkOp::Count)) {
        return nullptr;
    }
    return g_ops[idx];
}

OpFn SetCudaOp(NkOp op, OpFn fn) {
    const int idx = static_cast<int>(op);
    if (idx < 0 || idx >= static_cast<int>(NkOp::Count)) {
        return nullptr;
    }
    OpFn prev = g_ops[idx];
    g_ops[idx] = fn;
    return prev;
}

void RegisterNkArticulationPipelineOps() {
    RegisterNkArticulationKinematicsOps();
    RegisterNkArticulationDynamicsOps();
    RegisterNkArticulationDrivesOps();
    RegisterNkRigidIntegrateOps();
    RegisterNkCrbaOps();
    RegisterNkSyncBodyPoseOps();
    RegisterNkSpatialTendonOps();
    RegisterNkNarrowphasePrimsOps();
    RegisterNkNarrowphaseHeightfieldOps();
    RegisterNkNarrowphaseBodyParticleOps();
    RegisterNkBroadphaseOps();
    RegisterNkNarrowphaseSdfOps();
    RegisterNkAssembleContactsOps();
    RegisterNkAssembleJointsOps();
    RegisterNkAssembleWarmstartOps();
    RegisterNkBlockDescentOps();
    RegisterNkSolverTelemetryOps();
    RegisterNkContactRefreshOps();
    RegisterNkParticleOps();
    RegisterNkVertexBlockOps();
    RegisterNkOgcDetectOps();
    RegisterNkMpmOps();
    RegisterNkReadoutOps();
    RegisterNkEnergyLedgerOps();
    RegisterNkContactAuditOps();
    RegisterNkSensorOps();
    RegisterNkDomainRandomizationOps();
}

}  // namespace nuka::phi
