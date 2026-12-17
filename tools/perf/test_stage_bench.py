#!/usr/bin/env python3
"""Unit and offline integration tests for Nuka-Physics stage-timing benchmark tooling."""

from __future__ import annotations

import contextlib
import io
import json
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

_PERF_DIR = Path(__file__).resolve().parent
if str(_PERF_DIR) not in sys.path:
    sys.path.insert(0, str(_PERF_DIR))

import nuka_stage_bench as bench
from nsys_sqlite_parser import (
    compute_theoretical_occupancy,
    merge_interval_union_ns,
    parse_nsys_sqlite,
)
from stage_catalog import (
    CANONICAL_STAGES,
    STAGE_BROADPHASE,
    STAGE_CONTROL,
    STAGE_DIAGNOSTICS,
    STAGE_INTEGRATION,
    STAGE_KINEMATICS,
    STAGE_MPM,
    STAGE_NARROWPHASE,
    STAGE_ROW_ASSEMBLY,
    STAGE_SOLVER_COMMIT,
    STAGE_SOLVER_PREPARE,
    STAGE_SOLVER_SOLVE,
    STAGE_UNCLASSIFIED,
    STAGE_VBD,
    classify_kernel,
    classify_op,
    format_kernel_label,
    refine_step_event_stages,
)

REPO_ROOT = _PERF_DIR.parent.parent


def _create_synthetic_sqlite(
    db_path: Path,
    *,
    with_cuda_events: bool = True,
    with_graph_id: int | None = None,
    include_unknown: bool = False,
) -> None:
    """Create a deterministic minimal Nsight Systems SQLite trace for exact math tests."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE TARGET_INFO_GPU (
            name TEXT, smCount INTEGER, computeMajor INTEGER, computeMinor INTEGER,
            totalMemory INTEGER, l2CacheSize INTEGER, clockRate INTEGER, memoryBandwidth INTEGER,
            maxWarpsPerSm INTEGER, maxBlocksPerSm INTEGER, maxRegistersPerSm INTEGER,
            maxShmemPerSm INTEGER, threadsPerWarp INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, streamId INTEGER, correlationId INTEGER,
            shortName INTEGER, demangledName INTEGER,
            registersPerThread INTEGER, staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
            localMemoryPerThread INTEGER,
            gridX INTEGER, gridY INTEGER, gridZ INTEGER,
            blockX INTEGER, blockY INTEGER, blockZ INTEGER,
            graphId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
            start INTEGER, end INTEGER, correlationId INTEGER, nameId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
            start INTEGER, end INTEGER, bytes INTEGER, correlationId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (
            start INTEGER, end INTEGER, bytes INTEGER, correlationId INTEGER
        );
        """
    )
    if with_cuda_events:
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_CUDA_EVENT (correlationId INTEGER)")

    conn.execute(
        "INSERT INTO TARGET_INFO_GPU VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("Synthetic GPU", 36, 12, 0, 16 * 1024**3, 32 * 1024**2, 2500_000_000, 448_000_000_000, 48, 24, 65536, 102400, 32),
    )

    strings: Dict[str, int] = {}

    def sid(text: str) -> int:
        if text not in strings:
            strings[text] = len(strings) + 1
            conn.execute("INSERT INTO StringIds VALUES (?, ?)", (strings[text], text))
        return strings[text]

    # Warmup step outside CUDA_EVENT window (should be excluded when with_cuda_events=True).
    conn.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            100_000, 200_000, 10, 5,
            sid("ArticulationDynamicsKernel"),
            sid("nuka::phi::ArticulationDynamicsKernel()"),
            64, 0, 0, 0, 1, 1, 1, 128, 1, 1, with_graph_id,
        ),
    )
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?)", (90_000, 95_000, 5, sid("cudaLaunchKernel")))

    if with_cuda_events:
        # Outer front event (10), Step 0: [11, 20], Step 1: [21, 30], outer back (31).
        for ev_cid in (10, 11, 20, 21, 30, 31):
            conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_CUDA_EVENT VALUES (?)", (ev_cid,))

    # Build 2 timed steps with exact overlap and inter-kernel gap geometry.
    step_bases = [
        (1_000_000, 12, 100_000, 30_000),  # Step 0: vel=100us, pos=30us
        (2_000_000, 22, 200_000, 50_000),  # Step 1: vel=200us, pos=50us
    ]
    for base_ns, cid_start, vel_ns, pos_ns in step_bases:
        c = cid_start
        # Stream 1 [0,40us] overlaps Stream 2 [20,50us] by 20us; [50,60us] is a 10us gap.
        # Solver splits NewtonPCG [vel] before PositionHeads and NewtonPCG [pos] after.
        events_spec: List[Tuple[int, int, int, str, str, int, int]] = [
            (base_ns, base_ns + 40_000, 1, "ArticulationDynamicsKernel", "nuka::phi::ArticulationDynamicsKernel()", 64, 16384),
            (base_ns + 20_000, base_ns + 50_000, 2, "BuildAabbsKernel", "nuka::phi::BuildAabbsKernel()", 32, 0),
            (
                base_ns + 60_000, base_ns + 60_000 + vel_ns, 1,
                "NewtonPCG",
                "void nuka::phi::pal::<unnamed>::NewtonPCG<(unsigned int)256, (unsigned int)1, (bool)0>(nuka::phi::pal::System)",
                223, 61152,
            ),
            (
                base_ns + 60_000 + vel_ns, base_ns + 70_000 + vel_ns, 1,
                "PositionHeads", "nuka::phi::pal::<unnamed>::PositionHeads()", 64, 0,
            ),
            (
                base_ns + 70_000 + vel_ns, base_ns + 70_000 + vel_ns + pos_ns, 1,
                "NewtonPCG",
                "void nuka::phi::pal::<unnamed>::NewtonPCG<(unsigned int)256, (unsigned int)2, (bool)0>(nuka::phi::pal::System)",
                128, 4096,
            ),
            (
                base_ns + 70_000 + vel_ns + pos_ns, base_ns + 80_000 + vel_ns + pos_ns, 1,
                "IntegratePositionArticulationKernel", "nuka::phi::IntegratePositionArticulationKernel()", 40, 0,
            ),
        ]
        if include_unknown:
            t_end = base_ns + 80_000 + vel_ns + pos_ns
            events_spec.append((t_end, t_end + 15_000, 1, "BrandNewMysteryKernel", "foo::BrandNewMysteryKernel()", 32, 0))

        for idx, (s, e, stream, short, demangled, regs, dsmem) in enumerate(events_spec):
            cid_use = cid_start if with_graph_id is not None else (c + idx)
            conn.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (s, e, stream, cid_use, sid(short), sid(demangled), regs, 0, dsmem, 0, 4, 1, 1, 256, 1, 1, with_graph_id),
            )
            if with_graph_id is None or idx == 0:
                conn.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?)",
                    (base_ns - 5000 + idx * 1000, base_ns - 5000 + (idx + 1) * 1000, cid_use, sid("cudaLaunchKernel")),
                )

        # Add one 4-byte memcpy inside the step window (embedded inside kernel span).
        conn.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?)",
            (base_ns + 5_000, base_ns + 7_000, 4, cid_start),
        )

    conn.commit()
    conn.close()


class TestStageCatalog(unittest.TestCase):
    def test_all_op_catalog_entries_classified(self) -> None:
        catalog_path = REPO_ROOT / "src" / "phi" / "op_catalog.inc"
        self.assertTrue(catalog_path.is_file(), f"Missing {catalog_path}")
        text = catalog_path.read_text(encoding="utf-8")
        ops = re.findall(r"NUKA_OP\(([A-Za-z0-9_]+)\s*,", text)
        self.assertGreaterEqual(len(ops), 50)
        unclassified = [op for op in ops if classify_op(op) == STAGE_UNCLASSIFIED]
        self.assertEqual(unclassified, [], f"Unclassified NkOps: {unclassified}")

    def test_core_taxonomy_mapping(self) -> None:
        cases = [
            ("ApplyAffineDriveKernel", "", STAGE_CONTROL),
            ("ProjectGravityCompensationKernel", "", STAGE_CONTROL),
            ("ReadoutDrivesKernel", "", STAGE_CONTROL),
            ("UpdateWorldLinkPosesKernel", "", STAGE_KINEMATICS),
            ("ArticulationDynamicsKernel", "", STAGE_KINEMATICS),
            ("BodyIntegrateVelocityKernel", "", STAGE_KINEMATICS),
            ("BuildAabbsKernel", "", STAGE_BROADPHASE),
            ("EnvAllPairsKernel", "", STAGE_BROADPHASE),
            ("BeginPairQueryKernel", "", STAGE_BROADPHASE),
            ("PairDrivenNarrowphaseKernel", "", STAGE_NARROWPHASE),
            ("OgcParticleEdgeEdgeKernel", "", STAGE_NARROWPHASE),
            ("RefitParticleSurfacesKernel", "", STAGE_NARROWPHASE),
            ("LocalContactWarmStartKernel", "", STAGE_NARROWPHASE),
            ("EmitPairDrivenRowsKernel", "", STAGE_ROW_ASSEMBLY),
            ("EmitJointRowsKernel", "", STAGE_ROW_ASSEMBLY),
            ("ComputeContactChainJacobianKernel", "", STAGE_ROW_ASSEMBLY),
            ("PackQdotFlatMultiKernel", "", STAGE_ROW_ASSEMBLY),
            ("MpmP2GCellsKernel", "", STAGE_MPM),
            ("EmitBodyContacts", "nuka::phi::mpm_contact::EmitBodyContacts()", STAGE_MPM),
            ("ClothResponseKernel", "", STAGE_VBD),
            ("MarkContactRestartKernel", "", STAGE_VBD),
            ("CountTerms", "nuka::phi::pal::<unnamed>::CountTerms()", STAGE_SOLVER_PREPARE),
            ("FillTerms", "", STAGE_SOLVER_PREPARE),
            ("Canonicalize", "", STAGE_SOLVER_PREPARE),
            ("WordSpansKernel", "", STAGE_SOLVER_PREPARE),
            ("NewtonResident", "", STAGE_SOLVER_SOLVE),
            ("NewtonPCG", "", STAGE_SOLVER_SOLVE),
            ("PositionHeads", "", STAGE_SOLVER_SOLVE),
            ("CommitPoints", "", STAGE_SOLVER_COMMIT),
            ("CommitDense", "", STAGE_SOLVER_COMMIT),
            ("MeasureRowsKernel", "", STAGE_SOLVER_COMMIT),
            ("IntegratePositionArticulationKernel", "", STAGE_INTEGRATION),
            ("BodyIntegratePositionKernel", "", STAGE_INTEGRATION),
            ("ClearGyroStatusKernel", "", STAGE_INTEGRATION),
            ("EnergyLedgerKernel", "", STAGE_DIAGNOSTICS),
            ("ContactAuditKernel", "", STAGE_DIAGNOSTICS),
            ("SampleStateSensorKernel", "", STAGE_DIAGNOSTICS),
            ("TotallyUnknownFutureKernel", "", STAGE_UNCLASSIFIED),
        ]
        for short, demangled, expected in cases:
            with self.subTest(kernel=short):
                self.assertEqual(classify_kernel(short, demangled), expected)

    def test_cub_disambiguation_and_pass_tagging(self) -> None:
        events = [
            {"short_name": "SnapshotContactCacheKernel", "demangled_name": "", "stream_id": 1, "stage": STAGE_NARROWPHASE, "pass_tag": None},
            {"short_name": "DeviceScanInitKernel", "demangled_name": "cub::DeviceScanInitKernel<unsigned int>", "stream_id": 1, "stage": STAGE_SOLVER_PREPARE, "pass_tag": None},
            {"short_name": "DeviceScanKernel", "demangled_name": "cub::DeviceScanKernel<nuka::phi::contact_cache::ValidEntry>", "stream_id": 1, "stage": STAGE_NARROWPHASE, "pass_tag": None},
            {"short_name": "MpmCellKeysKernel", "demangled_name": "", "stream_id": 2, "stage": STAGE_MPM, "pass_tag": None},
            {"short_name": "DeviceRadixSortSingleTileKernel", "demangled_name": "cub::DeviceRadixSortSingleTileKernel<unsigned int>", "stream_id": 2, "stage": STAGE_BROADPHASE, "pass_tag": None},
            {"short_name": "MpmBuildCellRangesKernel", "demangled_name": "", "stream_id": 2, "stage": STAGE_MPM, "pass_tag": None},
            {"short_name": "CompactKernel", "demangled_name": "nuka::phi::contact_index::CompactKernel()", "stream_id": 3, "stage": STAGE_DIAGNOSTICS, "pass_tag": None},
            {"short_name": "DeviceSegmentedRadixSortKernel", "demangled_name": "cub::DeviceSegmentedRadixSortKernel<unsigned long, NullType>", "stream_id": 3, "stage": STAGE_BROADPHASE, "pass_tag": None},
            {"short_name": "LinkSpansKernel", "demangled_name": "nuka::phi::contact_index::LinkSpansKernel()", "stream_id": 3, "stage": STAGE_DIAGNOSTICS, "pass_tag": None},
            {"short_name": "NewtonPCG", "demangled_name": "void nuka::phi::pal::<unnamed>::NewtonPCG<(unsigned int)256, (unsigned int)1, (bool)0>()", "stream_id": 4, "stage": STAGE_SOLVER_SOLVE, "pass_tag": None},
            {"short_name": "PositionHeads", "demangled_name": "", "stream_id": 4, "stage": STAGE_SOLVER_SOLVE, "pass_tag": None},
            {"short_name": "NewtonPCG", "demangled_name": "void nuka::phi::pal::<unnamed>::NewtonPCG<(unsigned int)256, (unsigned int)4, (bool)1>()", "stream_id": 4, "stage": STAGE_SOLVER_SOLVE, "pass_tag": None},
        ]
        refine_step_event_stages(events)
        self.assertEqual(events[1]["stage"], STAGE_NARROWPHASE)
        self.assertEqual(events[4]["stage"], STAGE_MPM)
        self.assertEqual(events[7]["stage"], STAGE_DIAGNOSTICS)
        self.assertEqual(events[9]["kernel_label"], "NewtonPCG<256,1,local> [vel]")
        self.assertEqual(events[11]["kernel_label"], "NewtonPCG<256,4,coop> [pos]")
        self.assertEqual(
            format_kernel_label("DeviceScanKernel", "cub::DeviceScanKernel<nuka::phi::contact_cache::Ranks>"),
            "DeviceScanKernel [contact_cache]",
        )


class TestSqliteParserMath(unittest.TestCase):
    def test_interval_union_and_occupancy(self) -> None:
        self.assertEqual(merge_interval_union_ns([(0, 40), (20, 50), (60, 100)]), 90)
        gpu = {
            "threads_per_warp": 32,
            "max_warps_per_sm": 48,
            "max_blocks_per_sm": 24,
            "max_registers_per_sm": 65536,
            "max_shmem_per_sm": 102400,
        }
        # 32 threads/block with 0 smem must be limited by blocks, never smem.
        occ, lim = compute_theoretical_occupancy(32, 40, 0, gpu)
        self.assertEqual(occ, 50.0)
        self.assertEqual(lim, "blocks")
        # High regs + high smem like NewtonPCG<256,1,local>.
        occ2, lim2 = compute_theoretical_occupancy(256, 223, 64384, gpu)
        self.assertEqual(occ2, 16.7)
        self.assertEqual(lim2, "regs/smem")

    def test_synthetic_cuda_event_exact_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "synth.sqlite"
            _create_synthetic_sqlite(db, with_cuda_events=True, include_unknown=True)
            res = parse_nsys_sqlite(db)

        self.assertEqual(res["window"]["mode"], "cuda-events")
        self.assertEqual(res["window"]["step_count"], 2)
        # Step 0 span: 80+100+30+15 = 225 us; Step 1 span: 80+200+50+15 = 345 us -> mean 285 us.
        self.assertAlmostEqual(res["summary"]["gpu_step_span_us"]["mean"], 285.0, places=2)
        # Gap is exactly 10 us per step; multi-stream overlap is exactly 20 us per step.
        self.assertAlmostEqual(res["summary"]["gpu_gap_us"]["mean"], 10.0, places=2)
        self.assertAlmostEqual(res["summary"]["gpu_overlap_us"]["mean"], 20.0, places=2)
        self.assertAlmostEqual(res["summary"]["gpu_busy_union_us"]["mean"], 275.0, places=2)
        self.assertEqual(res["summary"]["memcpy"]["count"], 2)
        self.assertEqual(res["summary"]["memcpy"]["total_bytes"], 8)
        self.assertAlmostEqual(res["summary"]["memcpy"]["per_step_us"], 2.0, places=2)

        # Verify NewtonPCG vel/pos split and exact per-step averages.
        kmap = {k["kernel_label"]: k for k in res["kernels"]}
        self.assertIn("NewtonPCG<256,1,local> [vel]", kmap)
        self.assertIn("NewtonPCG<256,2,local> [pos]", kmap)
        self.assertAlmostEqual(kmap["NewtonPCG<256,1,local> [vel]"]["per_step_us"], 150.0, places=2)
        self.assertAlmostEqual(kmap["NewtonPCG<256,2,local> [pos]"]["per_step_us"], 40.0, places=2)

        # Verify unknown kernel is explicitly surfaced.
        self.assertEqual(res["summary"]["unclassified_kernel_count"], 1)
        self.assertEqual(res["unclassified_kernels"][0]["short_name"], "BrandNewMysteryKernel")

        # Verify stage percentages sum to 100.0%.
        pct_sum = sum(s["pct_of_kernel_sum"] for s in res["stages"])
        self.assertAlmostEqual(pct_sum, 100.0, delta=0.1)

    def test_synthetic_graph_launches_and_skip_warmup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "graph.sqlite"
            _create_synthetic_sqlite(db, with_cuda_events=False, with_graph_id=7, include_unknown=False)
            # 3 launches total (warmup cid=5, step 0 cid=12, step 1 cid=22); skip first 1.
            res = parse_nsys_sqlite(db, skip_warmup=1)
        self.assertEqual(res["window"]["mode"], "graph-launches")
        self.assertEqual(res["window"]["graph_id"], 7)
        self.assertEqual(res["window"]["total_detected_steps"], 3)
        self.assertEqual(res["window"]["step_count"], 2)
        self.assertEqual(res["execution_kind"], "graph")
        self.assertEqual(res["summary"]["unclassified_kernel_count"], 0)


class TestRealOfflineTraces(unittest.TestCase):
    def test_real_rcf_e1_sqlite(self) -> None:
        path = REPO_ROOT / ".nuka-runs" / "nsys" / "rcf_e1.sqlite"
        if not path.is_file():
            self.skipTest(f"Offline trace not present: {path}")
        res = parse_nsys_sqlite(path)
        self.assertEqual(res["window"]["mode"], "cuda-events")
        self.assertEqual(res["window"]["step_count"], 100)
        self.assertEqual(res["summary"]["unclassified_kernel_count"], 0, res["unclassified_kernels"])
        self.assertAlmostEqual(sum(s["pct_of_kernel_sum"] for s in res["stages"]), 100.0, delta=0.15)
        self.assertLessEqual(
            res["summary"]["gpu_busy_union_us"]["mean"],
            res["summary"]["gpu_step_span_us"]["mean"] + 0.01,
        )
        labels = {k["kernel_label"] for k in res["kernels"]}
        self.assertIn("NewtonPCG<256,1,local> [vel]", labels)
        self.assertIn("NewtonPCG<256,2,local> [pos]", labels)

        # Also verify auditing graphId=5 (quality replay with EnergyLedger / ContactAudit).
        audit = parse_nsys_sqlite(path, graph_id=5)
        self.assertEqual(audit["window"]["step_count"], 150)
        self.assertEqual(audit["summary"]["unclassified_kernel_count"], 0, audit["unclassified_kernels"])
        diag_stage = next(s for s in audit["stages"] if s["stage"] == STAGE_DIAGNOSTICS)
        self.assertGreater(diag_stage["per_step_us"], 100.0)

    def test_real_go2_4096_sqlite(self) -> None:
        path = REPO_ROOT / ".nuka-runs" / "nsys" / "go2_4096.sqlite"
        if not path.is_file():
            self.skipTest(f"Offline trace not present: {path}")
        res = parse_nsys_sqlite(path)
        self.assertEqual(res["window"]["mode"], "graph-launches")
        self.assertEqual(res["window"]["step_count"], 1000)
        self.assertEqual(res["window"]["slice_start"], 100)
        self.assertEqual(res["summary"]["unclassified_kernel_count"], 0, res["unclassified_kernels"])
        self.assertEqual(res["kernels"][0]["short_name"], "NewtonResident")
        self.assertEqual(res["kernels"][1]["short_name"], "ArticulationDynamicsKernel")

    def test_baseline_sqlite_traces_zero_unclassified(self) -> None:
        for rel in (
            ".nuka-runs/baseline/nsys_go2_4096.sqlite",
            ".nuka-runs/baseline/nsys_rcf_e16.sqlite",
            ".nuka-runs/baseline/nsys_rrmc_e1_imp.sqlite",
        ):
            path = REPO_ROOT / rel
            if not path.is_file():
                continue
            with self.subTest(trace=rel):
                res = parse_nsys_sqlite(path)
                self.assertEqual(res["summary"]["unclassified_kernel_count"], 0, res["unclassified_kernels"])
                self.assertGreater(res["window"]["step_count"], 0)


class TestBenchAndCompare(unittest.TestCase):
    def test_bench_aggregation_and_d1_check(self) -> None:
        def make_sample(ms: float, auth_hash: str) -> Dict[str, object]:
            return bench.parse_pipeline_benchmark_json(
                {
                    "config": {"envs": 16},
                    "execution": {"mode": "graph", "steps": 100, "warmup": 50},
                    "timing": {
                        "batch_step_ms": ms,
                        "host_submission_ms": 1.2,
                        "gpu_completion_ms": ms * 100,
                        "synchronized_wall_ms": ms * 100 + 0.5,
                        "env_steps_per_s": 16000.0 / ms,
                        "amortized_env_step_us": ms * 1000.0 / 16.0,
                    },
                    "timed_memory": {
                        "data_bytes": 100 * 1024 * 1024,
                        "persistent_bytes": 20 * 1024 * 1024,
                        "workspace_bytes": 80 * 1024 * 1024,
                        "model_bytes": 1024 * 1024,
                    },
                    "quality": {
                        "finite": True,
                        "timed_replay_bit_equal": True,
                        "authoritative_state_fnv1a64": auth_hash,
                        "state_fnv1a64": "aaa111",
                        "link_wrench_trace_fnv1a64": "bbb222",
                        "physical_acceptance": {
                            "checks": {
                                "solver_residual_budget": {"status": "passed"},
                                "passive_contact_work_rate": {"status": "passed"},
                                "contact_impulse_laws": {"status": "passed"},
                            },
                            "solver_residual": {
                                "budget_violations": 0,
                                "contact_normal": {"value": 1e-7},
                                "contact_tangent": {"value": 2e-7},
                                "joint": {"value": 3e-7},
                                "primal_coupling": {"value": 4e-7},
                            },
                        },
                    },
                    "status": {"valid": True, "passes_full_physics_acceptance": True},
                },
                workload_name="rcf_e16",
            )

        ok = bench.aggregate_bench_processes(
            "rcf_e16", [make_sample(10.0, "deadbeef"), make_sample(10.2, "deadbeef"), make_sample(10.1, "deadbeef")]
        )
        self.assertTrue(ok["d1"]["bit_equal"])
        self.assertAlmostEqual(ok["batch_step_ms"]["median"], 10.1, places=3)
        self.assertTrue(ok["meets_3x"])
        self.assertEqual(ok["physics"]["viol"], 0)
        self.assertAlmostEqual(ok["physics"]["max_r"], 4e-7, places=10)

        bad = bench.aggregate_bench_processes(
            "rcf_e16", [make_sample(10.0, "deadbeef"), make_sample(10.1, "cafebabe")]
        )
        self.assertFalse(bad["d1"]["bit_equal"])

    def test_go2_gtest_parser(self) -> None:
        sample = "[       OK ] Go2_4096env_StepTime.Gate: per_step=2150.4 us, per_env=0.525 us\n"
        parsed = bench.parse_go2_gtest_output(sample)
        self.assertAlmostEqual(parsed["batch_step_ms"], 2.1504, places=4)
        self.assertGreater(parsed["speedup"], 3.0)

    def test_compare_reports_regression_and_noise_floor(self) -> None:
        base = {
            "workloads": {
                "go2_4096": {
                    "nsys": {
                        "summary": {"gpu_step_span_us": {"median": 2000.0}},
                        "stages": [
                            {"stage": STAGE_KINEMATICS, "per_step_us": 200.0},
                            {"stage": STAGE_INTEGRATION, "per_step_us": 10.0},
                        ],
                        "kernels": [
                            {"kernel_label": "ArticulationDynamicsKernel", "stage": STAGE_KINEMATICS, "per_step_us": 200.0},
                        ],
                    }
                }
            }
        }
        cand = {
            "workloads": {
                "go2_4096": {
                    "nsys": {
                        "summary": {"gpu_step_span_us": {"median": 2050.0}},
                        "stages": [
                            {"stage": STAGE_KINEMATICS, "per_step_us": 250.0},  # +25% & +50us -> REGRESS
                            {"stage": STAGE_INTEGRATION, "per_step_us": 11.5},  # +15% but +1.5us <= 5us -> OK
                        ],
                        "kernels": [
                            {"kernel_label": "ArticulationDynamicsKernel", "stage": STAGE_KINEMATICS, "per_step_us": 250.0},
                        ],
                    }
                }
            }
        }
        diff = bench.compare_reports(base, cand, regress_pct=5.0, min_delta_us=5.0)
        self.assertTrue(diff["has_regressions"])
        self.assertEqual(len(diff["regressions"]), 1)
        self.assertEqual(diff["regressions"][0]["stage"], STAGE_KINEMATICS)

    def test_step_timing_log_parser(self) -> None:
        sample = """
[NUKA_STEP_TIMING] per-op GPU ms (calls=100, warmup_groups=10)
  op                          ms/call     total_ms       %%        calls
  ApplyDrives                   0.010         0.50     1.0%           50
  ArticulationDynamics          0.020         1.00     2.0%           50
  BlockDescentSolve             0.970        48.50    97.0%           50
  TOTAL                                      50.00
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "st.log"
            p.write_text(sample, encoding="utf-8")
            res = bench.parse_step_timing_log(p)
        self.assertEqual(res["inferred_steps"], 50)
        self.assertAlmostEqual(res["per_step_gpu_us"], 1000.0, places=2)
        self.assertEqual(res["unclassified_ops"], [])

    def test_cli_dry_run_and_compare_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan_json = Path(tmp) / "plan.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = bench.main(["--mode", "full", "--workloads", "go2_4096", "rcf_e1", "--dry-run", "--json-out", str(plan_json)])
            self.assertEqual(rc, 0)
            data = json.loads(plan_json.read_text(encoding="utf-8"))
            self.assertTrue(data["dry_run"])
            self.assertEqual(len(data["plan"]), 2)

            # Verify --fail-on-regress returns exit code 1 on a synthetic regression.
            db_a = Path(tmp) / "a.sqlite"
            db_b = Path(tmp) / "b.sqlite"
            _create_synthetic_sqlite(db_a, with_cuda_events=True, include_unknown=False)
            _create_synthetic_sqlite(db_b, with_cuda_events=True, include_unknown=True)
            base_json = Path(tmp) / "base.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(bench.main(["--from-sqlite", str(db_a), "--json-out", str(base_json)]), 0)
                # db_b has +15 us in Other/Unclassified -> triggers regression with --fail-on-regress.
                self.assertEqual(
                    bench.main(["--from-sqlite", str(db_b), "--compare", str(base_json), "--fail-on-regress"]),
                    1,
                )


if __name__ == "__main__":
    unittest.main()
