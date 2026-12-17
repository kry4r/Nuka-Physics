#pragma once

#include <array>
#include <cstdint>

#include "nk/model/generated/field_ids.hpp"

namespace nuka::nk {

enum class EnergyStage : uint32_t { Begin, Free, Solved, Projected, End, Count };

enum class EnergyColumn : uint32_t {
    BeginKinetic, BeginGravity, BeginElastic, FreeKinetic, SolvedKinetic,
    BeforeDatKinetic, BeforeDatGravity, BeforeDatElastic,
    EndKinetic, EndGravity, EndElastic,
    DriveWork, AeroWork, ExternalWork, KinematicElasticWork, KinematicContactWork,
    FrictionLoss, NormalLoss, LimitLoss, PassiveLoss, RayleighLoss,
    PositionPotential, DatKineticLoss, DatPotential, Residual, Throughput, Dt,
    RowRateWork, RowPhysicalImpulseWork, UnclassifiedRowWork, Valid,
    MpmBeginAffineKinetic, MpmEndAffineKinetic, MpmP2gLoss, MpmG2pLoss,
    MpmAffineTransport, MpmPlasticLoss, MpmVolumeAverageWork, MpmStressWork,
    MpmBoundaryWork, MpmViscousLoss, MpmGridBeginKinetic, MpmGridSolvedKinetic,
    PositionKineticWork, ConstraintStorage, Count
};

// Per-row ledger terms of the solved stage, one record per row slot.
enum class EnergyRowTerm : uint32_t { Kind, Impulse, Work, Storage, Rate, Conservative, Response, Compliance, Count };
enum class EnergyRowKind : uint32_t {
    None, Limit, Normal, PyramidEdge, Friction, Drive, Material, Bilateral, Other,
    TendonElastic, TendonLimit, TendonFriction, TendonDrive
};

inline constexpr uint32_t kEnergyColumnCount = static_cast<uint32_t>(EnergyColumn::Count);
inline constexpr uint32_t kEnergyRowTermCount = static_cast<uint32_t>(EnergyRowTerm::Count);
inline constexpr uint32_t kEnergyStageCount = static_cast<uint32_t>(EnergyStage::Count);

inline constexpr std::array<FieldId, 3> kEnergyMpmParticleFields = {
    FieldId::EnergyMpmStartF, FieldId::EnergyMpmStartPlasticF, FieldId::EnergyMpmStartPlastic};
inline constexpr std::array<FieldId, 6> kEnergyMpmGridFields = {
    FieldId::EnergyGridEntryMomentum, FieldId::EnergyGridStressImpulse,
    FieldId::EnergyGridViscousImpulse, FieldId::EnergyGridFreeVelocity, FieldId::EnergyGridPrescribed,
    FieldId::EnergyGridEntryMass};
inline constexpr std::array<FieldId, 4> kEnergyArticulationFields = {
    FieldId::EnergyBaseStartPose, FieldId::EnergyLinkStartRotation, FieldId::EnergyLinkUnprojectedVelocity,
    FieldId::EnergyJointStartAngularVelocity};
inline constexpr std::array<FieldId, 4> kEnergyLoadFields = {
    FieldId::EnergyBodyWrench, FieldId::EnergyBodyStartVelocity,
    FieldId::EnergyLinkWrench, FieldId::EnergyLinkStartVelocity};
inline constexpr std::array<FieldId, 4> kEnergyRowFields = {FieldId::RowCompliantStorage, FieldId::EnergyRowTerms,
    FieldId::EnergySplitForward, FieldId::EnergySplitMatrix};
// Rows an env's damping split solves densely; a larger active set leaves storage unbooked.
inline constexpr uint32_t kEnergySplitCapacity = 128u;

namespace energy_status {
inline constexpr uint32_t kNonfinite = 1u << 0;
inline constexpr uint32_t kUnclassifiedRows = 1u << 1;
inline constexpr uint32_t kOtherParticleMaterial = 1u << 2;
inline constexpr uint32_t kGridMaterial = 1u << 3;
inline constexpr uint32_t kExternalBodyLoad = 1u << 4;
inline constexpr uint32_t kFloatingPositionWork = 1u << 5;
inline constexpr uint32_t kRigidAngularPositionWork = 1u << 6;
inline constexpr uint32_t kArmatureEnergy = 1u << 7;
inline constexpr uint32_t kPhysicsFailure = 1u << 8;
inline constexpr uint32_t kStorageCapacity = 1u << 9;
}

}  // namespace nuka::nk
