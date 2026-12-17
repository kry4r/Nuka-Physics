#pragma once
// Backend-independent DAG liveness and 256-byte scratch arena bin-packing planner.

#include <cstdint>
#include <vector>

#include "nk/data/arena.hpp"

namespace nuka::nk {

enum class ScratchLifetimeClass : uint8_t {
    ExternalPinned = 0,
    CrossStepPersistent = 1,
    MultiSubstepTransient = 2,
    StepTransient = 3,
};

struct ScratchAliasGroup {
    FieldId field = FieldId::Q;
    uint64_t offset = 0u;
    uint64_t bytes = 0u;
    bool pinned = false;
};

struct ScratchPlanStats {
    uint64_t unaliased_bytes = 0u;
    uint64_t aliased_bytes = 0u;
    uint64_t pinned_bytes = 0u;
    uint32_t aliased_field_count = 0u;
};

ScratchLifetimeClass ClassifyScratchField(FieldId field);

// Plans deterministic 256B-aligned segments using schedule DAG liveness when aliasing is enabled.
std::vector<Arena::Segment> PlanScratchSegments(
    const ModelCapacities& caps,
    const phi::OpCall* calls,
    int call_count,
    bool allow_aliasing,
    uint64_t arena_bytes[Arena::kArenaCount],
    ScratchPlanStats* out_stats = nullptr);

}  // namespace nuka::nk
