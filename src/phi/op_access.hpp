#pragma once

#include "phi/backend.hpp"

#include <algorithm>
#include <array>
#include <vector>

namespace nuka::phi {

enum class OpResource : uint8_t {
    Coordinates,
    ArticulationVelocity,
    ArticulationFrames,
    ArticulationDynamics,
    MassResponse,
    BodyPose,
    RigidDynamics,
    Parameters,
    Drives,
    VbdPredict,
    MpmParticles,
    MpmGrid,
    Broadphase,
    ContactSlots,
    ContactWorkspace,
    SolverRows,
    Surfaces,
    GeometryHistory,
    VelocityReference,
    Readout,
    ArticulationStatus,
    MpmStatus,
    VbdStatus,
    PairStatus,
    GeometryStatus,
    Status,
    Sensors,
    Observation,
    StepAccumulator,
    CapturedState,
    Count
};

struct OpAccess {
    uint64_t read;
    uint64_t write;
};

namespace op_access_detail {
inline constexpr uint64_t Mask(OpResource resource) {
    return uint64_t{1} << static_cast<uint8_t>(resource);
}

inline constexpr uint64_t Coordinates = Mask(OpResource::Coordinates);
inline constexpr uint64_t ArticulationVelocity = Mask(OpResource::ArticulationVelocity);
inline constexpr uint64_t ArticulationFrames = Mask(OpResource::ArticulationFrames);
inline constexpr uint64_t ArticulationDynamics = Mask(OpResource::ArticulationDynamics);
inline constexpr uint64_t MassResponse = Mask(OpResource::MassResponse);
inline constexpr uint64_t BodyPose = Mask(OpResource::BodyPose);
inline constexpr uint64_t RigidDynamics = Mask(OpResource::RigidDynamics);
inline constexpr uint64_t Parameters = Mask(OpResource::Parameters);
inline constexpr uint64_t Drives = Mask(OpResource::Drives);
inline constexpr uint64_t VbdPredict = Mask(OpResource::VbdPredict);
inline constexpr uint64_t MpmParticles = Mask(OpResource::MpmParticles);
inline constexpr uint64_t MpmGrid = Mask(OpResource::MpmGrid);
inline constexpr uint64_t Broadphase = Mask(OpResource::Broadphase);
inline constexpr uint64_t ContactSlots = Mask(OpResource::ContactSlots);
inline constexpr uint64_t ContactWorkspace = Mask(OpResource::ContactWorkspace);
inline constexpr uint64_t SolverRows = Mask(OpResource::SolverRows);
inline constexpr uint64_t Surfaces = Mask(OpResource::Surfaces);
inline constexpr uint64_t GeometryHistory = Mask(OpResource::GeometryHistory);
inline constexpr uint64_t VelocityReference = Mask(OpResource::VelocityReference);
inline constexpr uint64_t Readout = Mask(OpResource::Readout);
inline constexpr uint64_t ArticulationStatus = Mask(OpResource::ArticulationStatus);
inline constexpr uint64_t MpmStatus = Mask(OpResource::MpmStatus);
inline constexpr uint64_t VbdStatus = Mask(OpResource::VbdStatus);
inline constexpr uint64_t PairStatus = Mask(OpResource::PairStatus);
inline constexpr uint64_t GeometryStatus = Mask(OpResource::GeometryStatus);
inline constexpr uint64_t Sensors = Mask(OpResource::Sensors);
inline constexpr uint64_t Observation = Mask(OpResource::Observation);
inline constexpr uint64_t StepAccumulator = Mask(OpResource::StepAccumulator);
inline constexpr uint64_t CapturedState = Mask(OpResource::CapturedState);
// Catalog-wide accesses cover all subdomains, including each independently merged status bit set.
inline constexpr uint64_t Particles = VbdPredict | MpmParticles;
inline constexpr uint64_t MaterialGrid = MpmGrid;
inline constexpr uint64_t Collision = Broadphase;
inline constexpr uint64_t Contacts = ContactSlots;
inline constexpr uint64_t Rows = SolverRows;
inline constexpr uint64_t BodyDynamics = RigidDynamics;
inline constexpr uint64_t Status = Mask(OpResource::Status) | ArticulationStatus | MpmStatus |
                                   VbdStatus | PairStatus | GeometryStatus;
static_assert(static_cast<uint8_t>(OpResource::Count) < 64u);
inline constexpr uint64_t World = (uint64_t{1} << static_cast<uint8_t>(OpResource::Count)) - 1u;
inline constexpr uint64_t Physical = World & ~(Sensors | Observation | CapturedState);
inline constexpr std::array<OpAccess, static_cast<size_t>(NkOp::Count)> kCatalogAccess{{
#define NUKA_OP(name, read, write) OpAccess{read, write},
#include "phi/op_catalog.inc"
#undef NUKA_OP
}};

// Prediction uses disjoint particle ranges. The whole physical state remains a barrier for solves and snapshots.
inline constexpr auto kAccess = [] {
    auto access = kCatalogAccess;
    const auto set = [&](NkOp op, uint64_t read, uint64_t write) {
        access[static_cast<size_t>(op)] = {read, write};
    };
    const auto extend = [&](NkOp op, uint64_t read, uint64_t write) {
        auto& item = access[static_cast<size_t>(op)];
        item.read |= read;
        item.write |= write;
    };
    set(NkOp::ApplyDrives, Coordinates | ArticulationFrames | ArticulationVelocity | Parameters | Drives,
        ArticulationDynamics | Drives | ArticulationStatus);
    set(NkOp::ArticulationDynamics, Coordinates | ArticulationFrames | ArticulationVelocity |
        ArticulationDynamics | MassResponse | Parameters | Drives,
        ArticulationVelocity | ArticulationDynamics | MassResponse | ArticulationStatus);
    set(NkOp::IntegrateVelocity, BodyPose | RigidDynamics | Parameters, RigidDynamics);
    set(NkOp::FkLinkVelocities, Coordinates | ArticulationVelocity | Parameters, ArticulationVelocity);
    set(NkOp::SyncLinkBodyPose, ArticulationFrames | BodyPose | Parameters, BodyPose);
    set(NkOp::ParticlePredict, VbdPredict | Parameters, VbdPredict);
    set(NkOp::ClothPredict, VbdPredict | Parameters, VbdPredict | VbdStatus);
    set(NkOp::MpmPredict, MpmParticles | Parameters | MpmGrid, MpmGrid | MpmStatus);
    set(NkOp::LbvhQueryPairs, Broadphase | Parameters, Broadphase | PairStatus);
    set(NkOp::NarrowphasePrimitives, Broadphase | BodyPose | RigidDynamics | Parameters, ContactSlots | SolverRows);
    set(NkOp::RefitParticleSurfaces, Particles | Parameters, Surfaces | GeometryStatus);
    extend(NkOp::NarrowphaseBodyParticle, Surfaces | RigidDynamics | ArticulationVelocity | ArticulationFrames, 0u);
    extend(NkOp::NarrowphaseSdf, RigidDynamics, 0u);
    extend(NkOp::NarrowphaseHeightfield, RigidDynamics, 0u);
    extend(NkOp::ContactWarmStart, ContactWorkspace, 0u);
    extend(NkOp::ArticulationDamping, MassResponse, ArticulationStatus);
    extend(NkOp::ReferenceWeights, ArticulationVelocity, ArticulationVelocity | ArticulationStatus);
    extend(NkOp::ReadoutIntervalState, Coordinates | ArticulationVelocity, 0u);
    extend(NkOp::ReadoutSensorWrenches, ArticulationVelocity, 0u);
    extend(NkOp::ReadoutContactRegion, ArticulationVelocity, 0u);
    extend(NkOp::ReadoutContactWrench, ArticulationVelocity, ContactWorkspace);
    extend(NkOp::AccumulateStep, ArticulationDynamics | ArticulationVelocity, 0u);
    extend(NkOp::ContactRefresh, ContactWorkspace, ContactWorkspace | GeometryStatus);
    return access;
}();
} // namespace op_access_detail

struct OpScheduleEntry {
    std::vector<int> dependencies;
    uint32_t lane = 0;
};

inline std::vector<OpScheduleEntry> BuildOpSchedule(const OpCall* calls, int count,
                                                   uint32_t lanes) {
    constexpr size_t resources = static_cast<size_t>(OpResource::Count);
    std::array<int, resources> writer;
    writer.fill(-1);
    std::array<std::vector<int>, resources> readers;
    std::vector<OpScheduleEntry> schedule(count);
    std::vector<uint32_t> finish(count);
    std::vector<uint32_t> available(lanes, 0u);
    for (int i = 0; i < count; ++i) {
        auto& entry = schedule[i];
        const auto access = op_access_detail::kAccess[static_cast<size_t>(calls[i].op)];
        for (size_t resource = 0; resource < resources; ++resource) {
            const uint64_t bit = uint64_t{1} << resource;
            if ((access.read | access.write) & bit) {
                if (writer[resource] != -1) entry.dependencies.push_back(writer[resource]);
                if (access.write & bit)
                    entry.dependencies.insert(entry.dependencies.end(),
                                              readers[resource].begin(), readers[resource].end());
            }
        }
        auto& dependencies = entry.dependencies;
        std::sort(dependencies.begin(), dependencies.end());
        dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
        uint32_t ready = 0u;
        for (const int dependency : dependencies) ready = std::max(ready, finish[dependency]);
        for (uint32_t lane = 1u; lane < lanes; ++lane)
            if (std::max(available[lane], ready) < std::max(available[entry.lane], ready))
                entry.lane = lane;
        finish[i] = std::max(available[entry.lane], ready) + 1u;
        available[entry.lane] = finish[i];
        for (size_t resource = 0; resource < resources; ++resource) {
            const uint64_t bit = uint64_t{1} << resource;
            if (access.write & bit) {
                writer[resource] = i;
                readers[resource].clear();
            } else if (access.read & bit) {
                readers[resource].push_back(i);
            }
        }
    }
    return schedule;
}

} // namespace nuka::phi
