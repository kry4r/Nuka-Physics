// Pure-CPU verification of DAG-safe transient scratch arena aliasing.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "nk/data/arena.hpp"
#include "nk/data/scratch_planner.hpp"
#include "nk/model/generated/dlpack_table.hpp"
#include "nk/model/model.hpp"
#include "nk/readout/energy_ledger.hpp"
#include "phi/op_access.hpp"
#include "phi/op_schema.hpp"

namespace nuka::nk {
namespace {

constexpr uint64_t kAlign = 256u;
constexpr uint32_t kLanes = 4u;

struct EnvVarGuard {
    std::string name;
    bool had_old = false;
    std::string old_value;

    explicit EnvVarGuard(const char* var_name) : name(var_name) {
        if (const char* cur = std::getenv(var_name)) {
            had_old = true;
            old_value = cur;
        }
    }
    void Set(const char* value) const { setenv(name.c_str(), value, 1); }
    void Unset() const { unsetenv(name.c_str()); }
    ~EnvVarGuard() {
        if (had_old) {
            setenv(name.c_str(), old_value.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

struct ReachMatrix {
    int n = 0;
    std::vector<uint8_t> reach;

    bool Reaches(int a, int b) const {
        return a >= 0 && b >= 0 && a < n && b < n &&
               reach[static_cast<size_t>(a) * static_cast<size_t>(n) + static_cast<size_t>(b)] != 0u;
    }
};

ReachMatrix BuildReachability(const std::vector<phi::OpCall>& calls,
                              std::vector<phi::OpScheduleEntry>* out_sched) {
    const auto sched = phi::BuildOpSchedule(calls.data(), static_cast<int>(calls.size()), kLanes);
    if (out_sched != nullptr) *out_sched = sched;
    const int n = static_cast<int>(calls.size());
    ReachMatrix m;
    m.n = n;
    m.reach.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0u);
    std::vector<int> lane_prev(kLanes, -1);
    for (int i = 0; i < n; ++i) {
        const auto& entry = sched[static_cast<size_t>(i)];
        if (lane_prev[entry.lane] >= 0) {
            m.reach[static_cast<size_t>(lane_prev[entry.lane]) * static_cast<size_t>(n) + static_cast<size_t>(i)] = 1u;
        }
        lane_prev[entry.lane] = i;
        for (int dep : entry.dependencies) {
            m.reach[static_cast<size_t>(dep) * static_cast<size_t>(n) + static_cast<size_t>(i)] = 1u;
        }
    }
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            if (!m.Reaches(i, k)) continue;
            for (int j = 0; j < n; ++j) {
                if (m.Reaches(k, j)) {
                    m.reach[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] = 1u;
                }
            }
        }
    }
    return m;
}

bool RangesOverlap(const Arena::Segment& a, const Arena::Segment& b) {
    if (a.bytes == 0u || b.bytes == 0u || a.arena != b.arena) return false;
    return a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes;
}

const Arena::Segment* FindSegment(const std::vector<Arena::Segment>& segs, FieldId id) {
    for (const auto& s : segs) {
        if (s.field == id) return &s;
    }
    return nullptr;
}

struct SyntheticPipeline {
    phi::ContactWarmStartParams ws_prepare{};
    phi::ContactWarmStartParams ws_commit{};
    phi::ReadoutEnergyLedgerParams energy_begin{};
    phi::ReadoutEnergyLedgerParams energy_free{};
    phi::ReadoutEnergyLedgerParams energy_solved{};
    phi::ReadoutEnergyLedgerParams energy_projected{};
    phi::ReadoutEnergyLedgerParams energy_end{};
    std::vector<phi::OpCall> calls;

    void InitParams() {
        ws_prepare.phase = 0u;
        ws_commit.phase = 1u;
        energy_begin.stage = EnergyStage::Begin;
        energy_free.stage = EnergyStage::Free;
        energy_solved.stage = EnergyStage::Solved;
        energy_projected.stage = EnergyStage::Projected;
        energy_end.stage = EnergyStage::End;
    }

    void BuildRcfPipeline(bool with_energy, bool with_contact_refresh) {
        InitParams();
        calls.clear();
        auto add = [&](phi::NkOp op, const void* p = nullptr) { calls.push_back({op, p}); };
        if (with_energy) add(phi::NkOp::ReadoutEnergyLedger, &energy_begin);
        add(phi::NkOp::SnapshotStepVelocity);
        add(phi::NkOp::FkWorldPoses);
        add(phi::NkOp::ApplyDrives);
        add(phi::NkOp::ArticulationDynamics);
        add(phi::NkOp::IntegrateVelocity);
        add(phi::NkOp::FkLinkVelocities);
        add(phi::NkOp::ClothPredict);
        add(phi::NkOp::ParticlePredict);
        add(phi::NkOp::MpmPredict);
        add(phi::NkOp::SyncLinkBodyPose);
        add(phi::NkOp::LbvhBuild);
        add(phi::NkOp::RefitParticleSurfaces);
        add(phi::NkOp::LbvhQueryPairs);
        add(phi::NkOp::NarrowphaseSdf);
        add(phi::NkOp::NarrowphaseBodyParticle);
        add(phi::NkOp::MpmExchange);
        add(phi::NkOp::OgcDetect);
        if (with_contact_refresh) add(phi::NkOp::ContactRefresh);
        add(phi::NkOp::AssembleRows);
        add(phi::NkOp::ContactWarmStart, &ws_prepare);
        if (with_energy) add(phi::NkOp::ReadoutEnergyLedger, &energy_free);
        add(phi::NkOp::BlockDescentSolve);
        add(phi::NkOp::ContactWarmStart, &ws_commit);
        if (with_energy) add(phi::NkOp::ReadoutEnergyLedger, &energy_solved);
        add(phi::NkOp::MpmCommit);
        add(phi::NkOp::IntegratePosition);
        add(phi::NkOp::ParticleFinalize);
        if (with_energy) add(phi::NkOp::ReadoutEnergyLedger, &energy_projected);
        add(phi::NkOp::SyncLinkBodyPose);
        if (with_energy) add(phi::NkOp::ReadoutEnergyLedger, &energy_end);
        add(phi::NkOp::ReadoutContactWrench);
    }

    void BuildGo2Pipeline() {
        InitParams();
        calls.clear();
        auto add = [&](phi::NkOp op, const void* p = nullptr) { calls.push_back({op, p}); };
        add(phi::NkOp::SnapshotStepVelocity);
        add(phi::NkOp::FkWorldPoses);
        add(phi::NkOp::ApplyDrives);
        add(phi::NkOp::ArticulationDynamics);
        add(phi::NkOp::IntegrateVelocity);
        add(phi::NkOp::SyncLinkBodyPose);
        add(phi::NkOp::LbvhBuild);
        add(phi::NkOp::LbvhQueryPairs);
        add(phi::NkOp::NarrowphaseSdf);
        add(phi::NkOp::AssembleRows);
        add(phi::NkOp::ContactWarmStart, &ws_prepare);
        add(phi::NkOp::BlockDescentSolve);
        add(phi::NkOp::ContactWarmStart, &ws_commit);
        add(phi::NkOp::IntegratePosition);
        add(phi::NkOp::SyncLinkBodyPose);
    }
};

ModelCapacities MakeRcfE256Caps() {
    ModelCapacities c{};
    c.env_count = 256u;
    c.links_per_env = 24u;
    c.dofs_per_env = 24u;
    c.articulations_per_env = 1u;
    c.bodies_per_env = 40u;
    c.max_contacts_per_env = 384u;
    c.max_rows_per_env = 1536u;
    c.rigid_contact_rows_per_env = 768u;
    c.particles_per_env = 3072u;
    c.mpm_grid_nodes_per_env = 4096u;
    c.vbd_vertices_per_env = 1024u;
    c.vbd_dynamic_vertices_per_env = 1024u;
    c.vbd_elements_per_env = 2048u;
    c.particle_surfaces_per_env = 2u;
    c.particle_surface_nodes_per_env = 2048u;
    c.particle_surface_edge_nodes_per_env = 1024u;
    c.ogc_contacts_per_env = 128u;
    c.mpm_contact_capacity_per_env = 128u;
    c.point_endpoints_per_env = 1024u;
    c.point_endpoint_terms_per_env = 4096u;
    c.num_material_buckets = 8u;
    c.lbvh_sort_scratch_bytes = 8ull * 1024u * 1024u;
    c.pair_sort_scratch_bytes = 16ull * 1024u * 1024u;
    c.pair_sample_chunk_words = 4ull * 1024u * 1024u;
    c.contact_cache_scratch_bytes = 32ull * 1024u * 1024u;
    c.mpm_grid_sort_scratch_bytes = 64ull * 1024u * 1024u;
    c.block_descent_scratch_words = 20ull * 1024u * 1024u;
    c.contact_index_scratch_bytes = 8ull * 1024u * 1024u;
    c.contact_readout = true;
    return c;
}

ModelCapacities MakeGo2E4096Caps() {
    ModelCapacities c{};
    c.env_count = 4096u;
    c.links_per_env = 17u;
    c.dofs_per_env = 18u;
    c.articulations_per_env = 1u;
    c.bodies_per_env = 24u;
    c.max_contacts_per_env = 32u;
    c.max_rows_per_env = 160u;
    c.rigid_contact_rows_per_env = 128u;
    c.num_material_buckets = 4u;
    c.lbvh_sort_scratch_bytes = 12ull * 1024u * 1024u;
    c.pair_sort_scratch_bytes = 24ull * 1024u * 1024u;
    c.pair_sample_chunk_words = 8ull * 1024u * 1024u;
    c.contact_cache_scratch_bytes = 40ull * 1024u * 1024u;
    c.block_descent_scratch_words = 24ull * 1024u * 1024u;
    return c;
}

void VerifySegmentBoundsAndAlignment(const std::vector<Arena::Segment>& segs,
                                     const uint64_t arena_bytes[Arena::kArenaCount]) {
    for (const auto& s : segs) {
        ASSERT_LT(s.arena, Arena::kArenaCount);
        EXPECT_EQ(s.offset % kAlign, 0u) << "unaligned field " << FieldName(s.field);
        EXPECT_LE(s.offset + s.bytes, arena_bytes[s.arena])
            << "out-of-bounds field " << FieldName(s.field);
    }
    for (size_t i = 0; i < segs.size(); ++i) {
        if (segs[i].arena != 0u || segs[i].bytes == 0u) continue;
        for (size_t j = i + 1; j < segs.size(); ++j) {
            if (segs[j].arena != 0u || segs[j].bytes == 0u) continue;
            EXPECT_FALSE(RangesOverlap(segs[i], segs[j]))
                << "persistent overlap between " << FieldName(segs[i].field)
                << " and " << FieldName(segs[j].field);
        }
    }
    for (size_t i = 0; i < segs.size(); ++i) {
        if (segs[i].arena != 1u || segs[i].bytes == 0u) continue;
        const auto cls = ClassifyScratchField(segs[i].field);
        if (cls != ScratchLifetimeClass::ExternalPinned &&
            cls != ScratchLifetimeClass::CrossStepPersistent) {
            continue;
        }
        for (size_t j = 0; j < segs.size(); ++j) {
            if (i == j || segs[j].arena != 1u || segs[j].bytes == 0u) continue;
            EXPECT_FALSE(RangesOverlap(segs[i], segs[j]))
                << "pinned field " << FieldName(segs[i].field)
                << " overlapped " << FieldName(segs[j].field);
        }
    }
}

TEST(ScratchPlannerTest, CrossStepAndControlFieldsArePersistent) {
    const FieldId expected_persistent[] = {
        FieldId::BodyWorldInvInertia,
        FieldId::ContactRowExtent,
        FieldId::ContactCacheExtent,
        FieldId::StepControlBlock,
        FieldId::EnvGravity,
        FieldId::DrEnvEpisode,
    };
    for (FieldId id : expected_persistent) {
        EXPECT_EQ(LayoutOf(id).owner, FieldOwner::Data) << FieldName(id);
        EXPECT_EQ(LayoutOf(id).arena, FieldArena::Persistent) << FieldName(id);
    }
    EXPECT_EQ(LayoutOf(FieldId::ResetEnvMask).owner, FieldOwner::Data);
    EXPECT_EQ(LayoutOf(FieldId::ResetEnvMask).arena, FieldArena::Scratch);
    EXPECT_EQ(ClassifyScratchField(FieldId::ResetEnvMask), ScratchLifetimeClass::ExternalPinned);

    const ModelCapacities caps = MakeGo2E4096Caps();
    uint64_t arena_bytes[Arena::kArenaCount]{};
    const auto segs = Arena::ComputeSegments(caps, arena_bytes);
    for (FieldId id : expected_persistent) {
        const auto* seg = FindSegment(segs, id);
        ASSERT_NE(seg, nullptr) << FieldName(id);
        EXPECT_EQ(seg->arena, 0u) << FieldName(id);
        EXPECT_GT(seg->bytes, 0u) << FieldName(id);
    }
    const auto* mask_seg = FindSegment(segs, FieldId::ResetEnvMask);
    ASSERT_NE(mask_seg, nullptr);
    EXPECT_EQ(mask_seg->arena, 1u);
    EXPECT_GT(mask_seg->bytes, 0u);
}

TEST(ScratchPlannerTest, PersistentArenaIdenticalWithAliasing) {
    EnvVarGuard env("NUKA_DISABLE_SCRATCH_ALIASING");
    env.Unset();

    const ModelCapacities caps = MakeRcfE256Caps();
    SyntheticPipeline pipe;
    pipe.BuildRcfPipeline(true, false);

    uint64_t linear_bytes[Arena::kArenaCount]{};
    uint64_t aliased_bytes[Arena::kArenaCount]{};
    const auto linear = Arena::ComputeSegments(caps, linear_bytes);
    const auto aliased = Arena::ComputeSegments(
        caps, pipe.calls.data(), static_cast<int>(pipe.calls.size()), true, aliased_bytes);

    EXPECT_EQ(linear_bytes[0], aliased_bytes[0]);
    ASSERT_EQ(linear.size(), aliased.size());
    for (size_t i = 0; i < linear.size(); ++i) {
        EXPECT_EQ(linear[i].field, aliased[i].field);
        EXPECT_EQ(linear[i].arena, aliased[i].arena);
        EXPECT_EQ(linear[i].bytes, aliased[i].bytes);
        if (linear[i].arena == 0u) {
            EXPECT_EQ(linear[i].offset, aliased[i].offset) << FieldName(linear[i].field);
        }
    }
}

TEST(ScratchPlannerTest, ParallelCaptureLanesNeverOverlap) {
    EnvVarGuard env("NUKA_DISABLE_SCRATCH_ALIASING");
    env.Unset();

    const ModelCapacities caps = MakeRcfE256Caps();
    SyntheticPipeline pipe;
    pipe.BuildRcfPipeline(false, false);

    std::vector<phi::OpScheduleEntry> sched;
    const ReachMatrix reach = BuildReachability(pipe.calls, &sched);

    int dyn_idx = -1, mpm_pred_idx = -1, lbvh_idx = -1, refit_idx = -1;
    for (int i = 0; i < static_cast<int>(pipe.calls.size()); ++i) {
        if (pipe.calls[i].op == phi::NkOp::ArticulationDynamics) dyn_idx = i;
        if (pipe.calls[i].op == phi::NkOp::MpmPredict) mpm_pred_idx = i;
        if (pipe.calls[i].op == phi::NkOp::LbvhBuild) lbvh_idx = i;
        if (pipe.calls[i].op == phi::NkOp::RefitParticleSurfaces) refit_idx = i;
    }
    ASSERT_GE(dyn_idx, 0);
    ASSERT_GE(mpm_pred_idx, 0);
    ASSERT_GE(lbvh_idx, 0);
    ASSERT_GE(refit_idx, 0);

    // Verify independent branches run concurrently in the 4-lane capture DAG.
    EXPECT_FALSE(reach.Reaches(dyn_idx, mpm_pred_idx));
    EXPECT_FALSE(reach.Reaches(mpm_pred_idx, dyn_idx));
    EXPECT_FALSE(reach.Reaches(lbvh_idx, refit_idx));
    EXPECT_FALSE(reach.Reaches(refit_idx, lbvh_idx));

    uint64_t arena_bytes[Arena::kArenaCount]{};
    const auto segs = PlanScratchSegments(
        caps, pipe.calls.data(), static_cast<int>(pipe.calls.size()), true, arena_bytes);
    VerifySegmentBoundsAndAlignment(segs, arena_bytes);

    const FieldId artic_scratch[] = {
        FieldId::LinkXup, FieldId::LinkVelocityBias, FieldId::LinkBiasForce,
        FieldId::LinkCompositeInertia, FieldId::LinkAcceleration, FieldId::ArticulationBias,
    };
    const FieldId mpm_scratch[] = {
        FieldId::MpmSortScratch, FieldId::MpmGridCellKey,
        FieldId::MpmGridPartIdx, FieldId::MpmParticleStress,
    };
    for (FieldId a : artic_scratch) {
        const auto* sa = FindSegment(segs, a);
        ASSERT_NE(sa, nullptr);
        for (FieldId b : mpm_scratch) {
            const auto* sb = FindSegment(segs, b);
            ASSERT_NE(sb, nullptr);
            EXPECT_FALSE(RangesOverlap(*sa, *sb))
                << "parallel-lane overlap: " << FieldName(a) << " vs " << FieldName(b);
        }
    }

    const FieldId lbvh_scratch[] = {FieldId::LbvhNodes, FieldId::LbvhSortScratch};
    const FieldId surf_scratch[] = {
        FieldId::ParticleSurfaceNodes, FieldId::ParticleSurfaceEdgeNodes,
        FieldId::ParticleSurfaceMaxSpeed,
    };
    for (FieldId a : lbvh_scratch) {
        const auto* sa = FindSegment(segs, a);
        ASSERT_NE(sa, nullptr);
        for (FieldId b : surf_scratch) {
            const auto* sb = FindSegment(segs, b);
            ASSERT_NE(sb, nullptr);
            EXPECT_FALSE(RangesOverlap(*sa, *sb))
                << "parallel-lane overlap: " << FieldName(a) << " vs " << FieldName(b);
        }
    }

    // MPM dirty-list scratch and audited post-step readouts stay pinned without aliasing.
    EXPECT_EQ(ClassifyScratchField(FieldId::MpmSortScratch), ScratchLifetimeClass::CrossStepPersistent);
    EXPECT_EQ(ClassifyScratchField(FieldId::MpmGridCellKey), ScratchLifetimeClass::ExternalPinned);
    EXPECT_EQ(ClassifyScratchField(FieldId::MpmGridPartIdx), ScratchLifetimeClass::ExternalPinned);
    EXPECT_EQ(ClassifyScratchField(FieldId::MpmParticleStress), ScratchLifetimeClass::ExternalPinned);
    EXPECT_EQ(ClassifyScratchField(FieldId::LinkAcceleration), ScratchLifetimeClass::ExternalPinned);
    const auto* mpm_sort_seg = FindSegment(segs, FieldId::MpmSortScratch);
    ASSERT_NE(mpm_sort_seg, nullptr);
    ASSERT_GT(mpm_sort_seg->bytes, 0u);
    for (const auto& other : segs) {
        if (other.field == FieldId::MpmSortScratch || other.arena != 1u || other.bytes == 0u) continue;
        EXPECT_FALSE(RangesOverlap(*mpm_sort_seg, other))
            << "MpmSortScratch overlapped " << FieldName(other.field);
    }

    // Warm-start owner/keep and post-solve snapshot never overlap BlockDescentScratch.
    const auto* solve_seg = FindSegment(segs, FieldId::BlockDescentScratch);
    const auto* owner_seg = FindSegment(segs, FieldId::ContactCacheCurrentOwner);
    const auto* keep_seg = FindSegment(segs, FieldId::ContactCacheOldKeep);
    const auto* snap_seg = FindSegment(segs, FieldId::ContactCacheSnapshotLambda);
    ASSERT_NE(solve_seg, nullptr);
    ASSERT_NE(owner_seg, nullptr);
    ASSERT_NE(keep_seg, nullptr);
    ASSERT_NE(snap_seg, nullptr);
    EXPECT_FALSE(RangesOverlap(*solve_seg, *owner_seg));
    EXPECT_FALSE(RangesOverlap(*solve_seg, *keep_seg));
    EXPECT_FALSE(RangesOverlap(*solve_seg, *snap_seg));
}

TEST(ScratchPlannerTest, ContactRefreshPinsBlockDescentScratch) {
    EnvVarGuard env("NUKA_DISABLE_SCRATCH_ALIASING");
    env.Unset();

    const ModelCapacities caps = MakeRcfE256Caps();
    SyntheticPipeline pipe;
    pipe.BuildRcfPipeline(false, true);

    uint64_t arena_bytes[Arena::kArenaCount]{};
    const auto segs = PlanScratchSegments(
        caps, pipe.calls.data(), static_cast<int>(pipe.calls.size()), true, arena_bytes);
    VerifySegmentBoundsAndAlignment(segs, arena_bytes);

    const auto* solve_seg = FindSegment(segs, FieldId::BlockDescentScratch);
    ASSERT_NE(solve_seg, nullptr);
    ASSERT_GT(solve_seg->bytes, 0u);
    for (const auto& other : segs) {
        if (other.field == FieldId::BlockDescentScratch || other.arena != 1u || other.bytes == 0u) {
            continue;
        }
        EXPECT_FALSE(RangesOverlap(*solve_seg, other))
            << "BlockDescentScratch overlapped " << FieldName(other.field)
            << " despite ContactRefresh";
    }
}

TEST(ScratchPlannerTest, DisableEnvVarAndDeterminism) {
    const ModelCapacities caps = MakeGo2E4096Caps();
    SyntheticPipeline pipe;
    pipe.BuildGo2Pipeline();

    uint64_t linear_bytes[Arena::kArenaCount]{};
    const auto linear = Arena::ComputeSegments(caps, linear_bytes);

    {
        EnvVarGuard env("NUKA_DISABLE_SCRATCH_ALIASING");
        env.Set("1");
        uint64_t disabled_bytes[Arena::kArenaCount]{};
        const auto disabled = Arena::ComputeSegments(
            caps, pipe.calls.data(), static_cast<int>(pipe.calls.size()), true, disabled_bytes);
        EXPECT_EQ(disabled_bytes[0], linear_bytes[0]);
        EXPECT_EQ(disabled_bytes[1], linear_bytes[1]);
        ASSERT_EQ(disabled.size(), linear.size());
        for (size_t i = 0; i < linear.size(); ++i) {
            EXPECT_EQ(disabled[i].field, linear[i].field);
            EXPECT_EQ(disabled[i].offset, linear[i].offset);
            EXPECT_EQ(disabled[i].bytes, linear[i].bytes);
        }
    }

    EnvVarGuard env("NUKA_DISABLE_SCRATCH_ALIASING");
    env.Unset();
    uint64_t run1_bytes[Arena::kArenaCount]{};
    uint64_t run2_bytes[Arena::kArenaCount]{};
    ScratchPlanStats stats1{}, stats2{};
    const auto segs1 = PlanScratchSegments(
        caps, pipe.calls.data(), static_cast<int>(pipe.calls.size()), true, run1_bytes, &stats1);
    const auto segs2 = PlanScratchSegments(
        caps, pipe.calls.data(), static_cast<int>(pipe.calls.size()), true, run2_bytes, &stats2);
    EXPECT_EQ(run1_bytes[1], run2_bytes[1]);
    EXPECT_EQ(stats1.aliased_bytes, stats2.aliased_bytes);
    EXPECT_EQ(stats1.aliased_field_count, stats2.aliased_field_count);
    ASSERT_EQ(segs1.size(), segs2.size());
    for (size_t i = 0; i < segs1.size(); ++i) {
        EXPECT_EQ(segs1[i].field, segs2[i].field);
        EXPECT_EQ(segs1[i].offset, segs2[i].offset);
        EXPECT_EQ(segs1[i].bytes, segs2[i].bytes);
    }
}

TEST(ScratchPlannerTest, SyntheticRcfE256SavingsAtLeast10Percent) {
    EnvVarGuard env("NUKA_DISABLE_SCRATCH_ALIASING");
    env.Unset();

    const ModelCapacities caps = MakeRcfE256Caps();
    SyntheticPipeline pipe;
    pipe.BuildRcfPipeline(true, false);

    uint64_t aliased_bytes[Arena::kArenaCount]{};
    ScratchPlanStats stats{};
    const auto segs = PlanScratchSegments(
        caps, pipe.calls.data(), static_cast<int>(pipe.calls.size()), true, aliased_bytes, &stats);
    VerifySegmentBoundsAndAlignment(segs, aliased_bytes);

    ASSERT_GT(stats.unaliased_bytes, 0u);
    const double savings_pct =
        100.0 * static_cast<double>(stats.unaliased_bytes - stats.aliased_bytes) /
        static_cast<double>(stats.unaliased_bytes);
    std::printf("[scratch_planner] rcf_e256: unaliased=%.2f MiB aliased=%.2f MiB savings=%.1f%% (%u aliased fields)\n",
                static_cast<double>(stats.unaliased_bytes) / (1024.0 * 1024.0),
                static_cast<double>(stats.aliased_bytes) / (1024.0 * 1024.0),
                savings_pct, stats.aliased_field_count);
    EXPECT_GE(savings_pct, 10.0);
    EXPECT_EQ(aliased_bytes[1], stats.aliased_bytes);
}

TEST(ScratchPlannerTest, SyntheticGo2E4096SavingsAtLeast15Percent) {
    EnvVarGuard env("NUKA_DISABLE_SCRATCH_ALIASING");
    env.Unset();

    const ModelCapacities caps = MakeGo2E4096Caps();
    SyntheticPipeline pipe;
    pipe.BuildGo2Pipeline();

    uint64_t aliased_bytes[Arena::kArenaCount]{};
    ScratchPlanStats stats{};
    const auto segs = PlanScratchSegments(
        caps, pipe.calls.data(), static_cast<int>(pipe.calls.size()), true, aliased_bytes, &stats);
    VerifySegmentBoundsAndAlignment(segs, aliased_bytes);

    ASSERT_GT(stats.unaliased_bytes, 0u);
    const double savings_pct =
        100.0 * static_cast<double>(stats.unaliased_bytes - stats.aliased_bytes) /
        static_cast<double>(stats.unaliased_bytes);
    std::printf("[scratch_planner] go2_4096: unaliased=%.2f MiB aliased=%.2f MiB savings=%.1f%% (%u aliased fields)\n",
                static_cast<double>(stats.unaliased_bytes) / (1024.0 * 1024.0),
                static_cast<double>(stats.aliased_bytes) / (1024.0 * 1024.0),
                savings_pct, stats.aliased_field_count);
    EXPECT_GE(savings_pct, 15.0);
    EXPECT_EQ(aliased_bytes[1], stats.aliased_bytes);
}

}  // namespace
}  // namespace nuka::nk
