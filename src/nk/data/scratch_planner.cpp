// Deterministic DAG-safe transient scratch arena bin-packing planner.

#include "nk/data/scratch_planner.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "core/checked_size.hpp"
#include "nk/model/generated/dlpack_table.hpp"
#include "nk/model/model.hpp"
#include "nk/readout/energy_ledger.hpp"
#include "phi/op_access.hpp"

namespace nuka::nk {

namespace {

constexpr uint64_t kAlign = 256u;
constexpr uint32_t kCaptureLanes = 4u;

uint64_t AlignUp(uint64_t value) { return CheckedAlignUp(value, kAlign); }

bool AliasingDisabledByEnv() {
    const char* value = std::getenv("NUKA_DISABLE_SCRATCH_ALIASING");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

bool IsCrossStepScratch(FieldId field) {
    switch (field) {
        case FieldId::ContactRowExtent:
        case FieldId::ContactCacheExtent:
        case FieldId::BodyWorldInvInertia:
            return true;
        default:
            return false;
    }
}

bool IsMultiSubstepScratch(FieldId field) {
    switch (field) {
        case FieldId::StepEnvStatus:
        case FieldId::StepMpmBodyImpulse:
        case FieldId::StepMpmBodyMoment:
        case FieldId::StepLinkImpulse:
        case FieldId::StepLinkMoment:
        case FieldId::StepJointLimitImpulse:
        case FieldId::StepMpmBoundaryImpulse:
        case FieldId::StepMpmBoundaryMoment:
            return true;
        default:
            return false;
    }
}

// Self-initializing internal scratch workspaces with proven single-substep liveness.
bool IsAliasableTransientScratch(FieldId field) {
    switch (field) {
        case FieldId::CrbaScratch:
        case FieldId::LinkXup:
        case FieldId::LinkCompositeInertia:
        case FieldId::LinkAcceleration:
        case FieldId::LinkVelocityBias:
        case FieldId::LinkBiasForce:
        case FieldId::JointMotionSubspace:
        case FieldId::ControlMass:
        case FieldId::ControlFactor:
        case FieldId::ControlJacobian:
        case FieldId::ControlResponse:
        case FieldId::ControlTaskMap:
        case FieldId::ControlScratch:
        case FieldId::ArticulationBias:
        case FieldId::BodyAabbLo:
        case FieldId::BodyAabbHi:
        case FieldId::PairCount:
        case FieldId::CandidatePairs:
        case FieldId::LbvhNodes:
        case FieldId::LbvhMorton:
        case FieldId::LbvhIndex:
        case FieldId::LbvhVisit:
        case FieldId::LbvhSortkey:
        case FieldId::LbvhSortScratch:
        case FieldId::PairSortScratch:
        case FieldId::PairSampleChunks:
        case FieldId::ParticleSurfaceNodes:
        case FieldId::ParticleSurfaceEdgeNodes:
        case FieldId::ParticleSurfaceMaxSpeed:
        case FieldId::OgcSourceOffsets:
        case FieldId::ContactCacheScratch:
        case FieldId::ContactCacheSnapshotPair:
        case FieldId::ContactCacheSnapshotFeature:
        case FieldId::ContactCacheSnapshotLambda:
        case FieldId::ContactCacheSnapshotNormal:
        case FieldId::ContactCacheSnapshotMaterial:
        case FieldId::ContactCacheSnapshotAge:
        case FieldId::ContactCacheCurrentOwner:
        case FieldId::ContactCacheOldKeep:
        case FieldId::BlockDescentScratch:
        case FieldId::MpmSortScratch:
        case FieldId::MpmGridCellKey:
        case FieldId::MpmGridPartIdx:
        case FieldId::MpmParticleStress:
        case FieldId::ContactIndexScratch:
        case FieldId::ActiveRowIds:
        case FieldId::ActiveRowCount:
        case FieldId::ContactEndpointKeys:
        case FieldId::ContactEndpointCount:
        case FieldId::LinkContactBegin:
        case FieldId::LinkContactEnd:
        case FieldId::EnergySplitMatrix:
        case FieldId::EnergySplitForward:
            return true;
        default:
            return false;
    }
}

struct FieldEpisode {
    int writer = -1;
    std::vector<int> readers;
};

struct OpFieldTouch {
    bool writes = false;
    bool reads = false;
};

// Returns read/write touch flags for one self-initializing transient field at one op call.
OpFieldTouch TouchOfOp(FieldId field, const phi::OpCall& call) {
    const phi::NkOp op = call.op;
    switch (field) {
        case FieldId::CrbaScratch:
            if (op == phi::NkOp::MimicReduce || op == phi::NkOp::ReferenceWeights) return {true, true};
            return {};
        case FieldId::LinkXup:
        case FieldId::LinkBiasForce:
        case FieldId::JointMotionSubspace:
            if (op == phi::NkOp::ApplyDrives || op == phi::NkOp::ArticulationDynamics ||
                op == phi::NkOp::ReferenceWeights)
                return {true, true};
            return {};
        case FieldId::LinkCompositeInertia:
        case FieldId::LinkVelocityBias:
            if (op == phi::NkOp::ArticulationDynamics || op == phi::NkOp::ReferenceWeights)
                return {true, true};
            return {};
        case FieldId::LinkAcceleration:
        case FieldId::ArticulationBias:
            if (op == phi::NkOp::ArticulationDynamics) return {true, true};
            if (op == phi::NkOp::ApplyDynamicsDrives) return {false, true};
            return {};
        case FieldId::ControlMass:
        case FieldId::ControlFactor:
        case FieldId::ControlJacobian:
        case FieldId::ControlResponse:
        case FieldId::ControlTaskMap:
        case FieldId::ControlScratch:
            if (op == phi::NkOp::ApplyDynamicsDrives) return {true, true};
            return {};
        case FieldId::BodyAabbLo:
        case FieldId::BodyAabbHi:
            if (op == phi::NkOp::BuildAabbs) return {true, true};
            if (op == phi::NkOp::LbvhBuild || op == phi::NkOp::LbvhQueryPairs ||
                op == phi::NkOp::NarrowphasePrimitives || op == phi::NkOp::NarrowphaseBodyParticle ||
                op == phi::NkOp::OgcDetect)
                return {false, true};
            return {};
        case FieldId::PairCount:
        case FieldId::CandidatePairs:
            if (op == phi::NkOp::LbvhQueryPairs) return {true, true};
            if (op == phi::NkOp::NarrowphasePrimitives || op == phi::NkOp::NarrowphaseHeightfield ||
                op == phi::NkOp::NarrowphaseSdf || op == phi::NkOp::NarrowphaseBodyParticle ||
                op == phi::NkOp::OgcDetect)
                return {false, true};
            return {};
        case FieldId::LbvhNodes:
        case FieldId::LbvhMorton:
        case FieldId::LbvhIndex:
        case FieldId::LbvhVisit:
        case FieldId::LbvhSortkey:
            if (op == phi::NkOp::LbvhBuild) return {true, true};
            if (op == phi::NkOp::LbvhQueryPairs || op == phi::NkOp::NarrowphaseBodyParticle)
                return {false, true};
            return {};
        case FieldId::LbvhSortScratch:
            if (op == phi::NkOp::LbvhBuild) return {true, true};
            return {};
        case FieldId::PairSortScratch:
            if (op == phi::NkOp::LbvhQueryPairs) return {true, true};
            return {};
        case FieldId::PairSampleChunks:
            if (op == phi::NkOp::NarrowphaseSdf) return {true, true};
            return {};
        case FieldId::ParticleSurfaceNodes:
        case FieldId::ParticleSurfaceEdgeNodes:
        case FieldId::ParticleSurfaceMaxSpeed:
            if (op == phi::NkOp::RefitParticleSurfaces) return {true, true};
            if (op == phi::NkOp::NarrowphaseBodyParticle || op == phi::NkOp::OgcDetect ||
                op == phi::NkOp::MpmExchange)
                return {false, true};
            return {};
        case FieldId::OgcSourceOffsets:
            if (op == phi::NkOp::OgcDetect) return {true, true};
            return {};
        case FieldId::ContactCacheScratch:
            if (op == phi::NkOp::OgcDetect || op == phi::NkOp::ContactWarmStart)
                return {true, true};
            return {};
        case FieldId::ContactCacheSnapshotPair:
        case FieldId::ContactCacheSnapshotFeature:
        case FieldId::ContactCacheSnapshotLambda:
        case FieldId::ContactCacheSnapshotNormal:
        case FieldId::ContactCacheSnapshotMaterial:
        case FieldId::ContactCacheSnapshotAge:
            if (op == phi::NkOp::ContactWarmStart) {
                const auto* ws = static_cast<const phi::ContactWarmStartParams*>(call.params);
                if (ws != nullptr && ws->phase == 0u) return {};
                return {true, true};
            }
            return {};
        case FieldId::ContactCacheCurrentOwner:
        case FieldId::ContactCacheOldKeep:
            if (op == phi::NkOp::ContactWarmStart) {
                const auto* ws = static_cast<const phi::ContactWarmStartParams*>(call.params);
                if (ws == nullptr) return {false, true};
                return ws->phase == 0u ? OpFieldTouch{true, true} : OpFieldTouch{false, true};
            }
            return {};
        case FieldId::BlockDescentScratch:
            if (op == phi::NkOp::BlockDescentSolve) return {true, true};
            if (op == phi::NkOp::RecordTelemetry) return {false, true};
            return {};
        case FieldId::MpmSortScratch:
            if (op == phi::NkOp::MpmPredict || op == phi::NkOp::MpmCommit) return {true, true};
            if (op == phi::NkOp::MpmExchange) return {false, true};
            return {};
        case FieldId::MpmGridCellKey:
        case FieldId::MpmGridPartIdx:
            if (op == phi::NkOp::MpmPredict) return {true, true};
            return {};
        case FieldId::MpmParticleStress:
            if (op == phi::NkOp::MpmPredict) return {true, true};
            if (op == phi::NkOp::MpmExchange || op == phi::NkOp::AssembleRows)
                return {false, true};
            if (op == phi::NkOp::ContactWarmStart) {
                const auto* ws = static_cast<const phi::ContactWarmStartParams*>(call.params);
                return (ws == nullptr || ws->phase == 0u) ? OpFieldTouch{false, true} : OpFieldTouch{};
            }
            if (op == phi::NkOp::ReadoutEnergyLedger) {
                const auto* e = static_cast<const phi::ReadoutEnergyLedgerParams*>(call.params);
                return (e == nullptr || e->stage == EnergyStage::Free)
                    ? OpFieldTouch{false, true} : OpFieldTouch{};
            }
            return {};
        case FieldId::ContactIndexScratch:
        case FieldId::ActiveRowIds:
        case FieldId::ActiveRowCount:
        case FieldId::ContactEndpointKeys:
        case FieldId::ContactEndpointCount:
        case FieldId::LinkContactBegin:
        case FieldId::LinkContactEnd:
            if (op == phi::NkOp::ReadoutContactWrench) return {true, true};
            if (op == phi::NkOp::ReadoutSensorWrenches || op == phi::NkOp::ReadoutContactRegion)
                return {false, true};
            return {};
        case FieldId::EnergySplitMatrix:
        case FieldId::EnergySplitForward:
            if (op == phi::NkOp::ReadoutEnergyLedger) return {true, true};
            return {};
        default:
            return {};
    }
}

struct ReachabilityMatrix {
    size_t n = 0u;
    size_t words_per_row = 0u;
    std::vector<uint64_t> bits;

    bool Reaches(int src, int dst) const {
        if (src < 0 || dst < 0) return false;
        const size_t s = static_cast<size_t>(src);
        const size_t d = static_cast<size_t>(dst);
        if (s >= n || d >= n) return false;
        return (bits[s * words_per_row + (d >> 6u)] & (uint64_t{1u} << (d & 63u))) != 0u;
    }
};

// Computes irreflexive transitive closure over the multi-lane op schedule DAG.
ReachabilityMatrix BuildReachability(const phi::OpCall* calls, int call_count) {
    ReachabilityMatrix matrix;
    if (calls == nullptr || call_count <= 0) return matrix;
    const auto schedule = phi::BuildOpSchedule(calls, call_count, kCaptureLanes);
    matrix.n = static_cast<size_t>(call_count);
    matrix.words_per_row = (matrix.n + 63u) / 64u;
    matrix.bits.assign(matrix.n * matrix.words_per_row, 0u);

    std::vector<std::vector<size_t>> children(matrix.n);
    for (size_t i = 0u; i < matrix.n; ++i) {
        for (int dep : schedule[i].dependencies) {
            if (dep >= 0 && static_cast<size_t>(dep) < i) {
                children[static_cast<size_t>(dep)].push_back(i);
            }
        }
    }
    for (size_t i = matrix.n; i-- > 0u;) {
        uint64_t* row = matrix.bits.data() + i * matrix.words_per_row;
        for (size_t child : children[i]) {
            row[child >> 6u] |= (uint64_t{1u} << (child & 63u));
            const uint64_t* child_row = matrix.bits.data() + child * matrix.words_per_row;
            for (size_t w = 0u; w < matrix.words_per_row; ++w) {
                row[w] |= child_row[w];
            }
        }
    }
    return matrix;
}

std::vector<FieldEpisode> ExtractEpisodes(FieldId field, const phi::OpCall* calls,
                                          int call_count, bool* well_formed) {
    std::vector<FieldEpisode> episodes;
    *well_formed = true;
    // Multi-substep contact anchors live inside block_descent_scratch across detection intervals.
    if (field == FieldId::BlockDescentScratch) {
        for (int i = 0; i < call_count; ++i) {
            if (calls[i].op == phi::NkOp::ContactRefresh) {
                *well_formed = false;
                return {};
            }
        }
    }
    for (int i = 0; i < call_count; ++i) {
        const OpFieldTouch touch = TouchOfOp(field, calls[i]);
        if (!touch.writes && !touch.reads) continue;
        if (touch.writes) {
            FieldEpisode ep;
            ep.writer = i;
            if (touch.reads) ep.readers.push_back(i);
            episodes.push_back(std::move(ep));
        } else {
            if (episodes.empty()) {
                *well_formed = false;
                return {};
            }
            episodes.back().readers.push_back(i);
        }
    }
    if (episodes.empty()) {
        *well_formed = false;
        return {};
    }
    for (auto& ep : episodes) {
        if (ep.readers.empty()) ep.readers.push_back(ep.writer);
    }
    return episodes;
}

bool EpisodePrecedes(const FieldEpisode& first, const FieldEpisode& second,
                     const ReachabilityMatrix& reach) {
    if (first.readers.empty() || second.writer < 0) return false;
    for (int reader : first.readers) {
        if (!reach.Reaches(reader, second.writer)) return false;
    }
    return true;
}

bool FieldsInterfere(const std::vector<FieldEpisode>& a, bool a_valid,
                     const std::vector<FieldEpisode>& b, bool b_valid,
                     const ReachabilityMatrix& reach) {
    if (!a_valid || !b_valid) return true;
    for (const auto& ea : a) {
        for (const auto& eb : b) {
            if (!EpisodePrecedes(ea, eb, reach) && !EpisodePrecedes(eb, ea, reach)) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace

ScratchLifetimeClass ClassifyScratchField(FieldId field) {
    const size_t idx = static_cast<size_t>(field);
    if (idx >= static_cast<size_t>(kFieldCount)) return ScratchLifetimeClass::ExternalPinned;
    if (kDlpackTable[idx].readout) return ScratchLifetimeClass::ExternalPinned;
    if (IsCrossStepScratch(field)) return ScratchLifetimeClass::CrossStepPersistent;
    if (IsMultiSubstepScratch(field)) return ScratchLifetimeClass::MultiSubstepTransient;
    if (IsAliasableTransientScratch(field)) return ScratchLifetimeClass::StepTransient;
    return ScratchLifetimeClass::ExternalPinned;
}

std::vector<Arena::Segment> PlanScratchSegments(
    const ModelCapacities& caps,
    const phi::OpCall* calls,
    int call_count,
    bool allow_aliasing,
    uint64_t arena_bytes[Arena::kArenaCount],
    ScratchPlanStats* out_stats) {
    const bool use_aliasing =
        allow_aliasing && !AliasingDisabledByEnv() && calls != nullptr && call_count > 0;
    if (!use_aliasing) {
        auto segs = Arena::ComputeSegments(caps, arena_bytes);
        if (out_stats != nullptr) {
            out_stats->unaliased_bytes = arena_bytes[1];
            out_stats->aliased_bytes = arena_bytes[1];
            out_stats->pinned_bytes = arena_bytes[1];
            out_stats->aliased_field_count = 0u;
        }
        return segs;
    }

    struct AliasCandidate {
        size_t segment_index = 0u;
        FieldId field = FieldId::Q;
        uint64_t aligned_bytes = 0u;
        std::vector<FieldEpisode> episodes;
        bool episodes_valid = false;
        uint64_t placed_offset = 0u;
        bool placed = false;
    };

    uint64_t persistent_cursor = 0u;
    uint64_t pinned_cursor = 0u;
    uint64_t unaliased_cursor = 0u;
    std::vector<Arena::Segment> segments;
    std::vector<AliasCandidate> candidates;

    for (int i = 0; i < kFieldCount; ++i) {
        const FieldId id = static_cast<FieldId>(i);
        const FieldLayout& layout = LayoutOf(id);
        if (layout.owner != FieldOwner::Data) continue;

        const uint64_t count = caps.ElementCount(id);
        const uint64_t bytes = CheckedProduct({count, layout.elem_size});
        if (layout.arena == FieldArena::Persistent) {
            const uint64_t offset = AlignUp(persistent_cursor);
            segments.push_back(Arena::Segment{id, 0u, offset, bytes});
            persistent_cursor = CheckedAdd(offset, bytes);
            continue;
        }

        const uint64_t linear_off = AlignUp(unaliased_cursor);
        unaliased_cursor = CheckedAdd(linear_off, bytes);

        const ScratchLifetimeClass cls = ClassifyScratchField(id);
        if (cls != ScratchLifetimeClass::StepTransient || bytes == 0u) {
            const uint64_t offset = AlignUp(pinned_cursor);
            segments.push_back(Arena::Segment{id, 1u, offset, bytes});
            pinned_cursor = CheckedAdd(offset, bytes);
            continue;
        }

        const size_t seg_idx = segments.size();
        segments.push_back(Arena::Segment{id, 1u, 0u, bytes});
        AliasCandidate cand;
        cand.segment_index = seg_idx;
        cand.field = id;
        cand.aligned_bytes = AlignUp(bytes);
        cand.episodes = ExtractEpisodes(id, calls, call_count, &cand.episodes_valid);
        candidates.push_back(std::move(cand));
    }

    const ReachabilityMatrix reach = BuildReachability(calls, call_count);
    const size_t n_cand = candidates.size();
    std::vector<uint8_t> interferes(n_cand * n_cand, 1u);
    for (size_t a = 0u; a < n_cand; ++a) {
        for (size_t b = a + 1u; b < n_cand; ++b) {
            const uint8_t edge = FieldsInterfere(candidates[a].episodes, candidates[a].episodes_valid,
                                                 candidates[b].episodes, candidates[b].episodes_valid,
                                                 reach)
                                     ? 1u
                                     : 0u;
            interferes[a * n_cand + b] = edge;
            interferes[b * n_cand + a] = edge;
        }
    }

    std::vector<size_t> order(n_cand);
    for (size_t i = 0u; i < n_cand; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (candidates[a].aligned_bytes != candidates[b].aligned_bytes) {
            return candidates[a].aligned_bytes > candidates[b].aligned_bytes;
        }
        return static_cast<uint32_t>(candidates[a].field) <
               static_cast<uint32_t>(candidates[b].field);
    });

    const uint64_t pinned_end = AlignUp(pinned_cursor);
    uint64_t high_water = pinned_end;
    std::vector<std::pair<uint64_t, uint64_t>> busy;
    busy.reserve(n_cand);

    for (size_t idx : order) {
        auto& cand = candidates[idx];
        busy.clear();
        for (size_t other = 0u; other < n_cand; ++other) {
            if (!candidates[other].placed) continue;
            if (interferes[idx * n_cand + other] == 0u) continue;
            const uint64_t lo = candidates[other].placed_offset;
            const uint64_t hi = CheckedAdd(lo, candidates[other].aligned_bytes);
            busy.emplace_back(lo, hi);
        }
        std::sort(busy.begin(), busy.end());

        uint64_t offset = pinned_end;
        for (const auto& [lo, hi] : busy) {
            if (CheckedAdd(offset, cand.aligned_bytes) <= lo) break;
            if (hi > offset) offset = AlignUp(hi);
        }
        cand.placed_offset = offset;
        cand.placed = true;
        segments[cand.segment_index].offset = offset;
        high_water = std::max(high_water, CheckedAdd(offset, cand.aligned_bytes));
    }

    arena_bytes[0] = AlignUp(persistent_cursor);
    arena_bytes[1] = AlignUp(high_water);
    if (out_stats != nullptr) {
        out_stats->unaliased_bytes = AlignUp(unaliased_cursor);
        out_stats->aliased_bytes = arena_bytes[1];
        out_stats->pinned_bytes = pinned_end;
        out_stats->aliased_field_count = static_cast<uint32_t>(n_cand);
    }
    return segments;
}

}  // namespace nuka::nk
