#!/usr/bin/env python3
"""Per-stage GPU/host benchmark and profiling tool for Nuka-Physics."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Ensure sibling modules under tools/perf/ resolve when invoked from any cwd.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from nsys_sqlite_parser import parse_nsys_sqlite, summarize_distribution
from stage_catalog import CANONICAL_STAGES, STAGE_UNCLASSIFIED, classify_op

REPO_ROOT = _SCRIPT_DIR.parent.parent

# Frozen baseline step times (ms) for canonical workloads.
FROZEN_BASELINES_MS: Dict[str, float] = {
    "go2_4096": 6.606,
    "rcf_e1": 19.61,
    "rcf_e16": 36.62,
    "rcf_e256": 374.00,
    "rrmc_exp": 516.02,
    "rrmc_imp": 1245.13,
}

WORKLOAD_ORDER: Tuple[str, ...] = (
    "go2_4096",
    "rcf_e1",
    "rcf_e16",
    "rcf_e256",
    "rrmc_exp",
    "rrmc_imp",
)

WORKLOAD_PRESETS: Dict[str, Dict[str, Any]] = {
    "go2_4096": {
        "kind": "gtest_perf",
        "binary_rel": "tests/nuka_perf_test",
        "args": ["--gtest_filter=Go2_4096env_StepTime.*"],
        "execution": "graph",
        "envs": 4096,
    },
    "rcf_e1": {
        "kind": "pipeline_benchmark",
        "binary_rel": "src/nuka_pipeline_benchmark",
        "scene": "robot-cloth-fluid",
        "envs": 1,
        "warmup": 50,
        "steps": 100,
        "velocity_iterations": 48,
        "execution": "graph",
        "extra_args": [],
    },
    "rcf_e16": {
        "kind": "pipeline_benchmark",
        "binary_rel": "src/nuka_pipeline_benchmark",
        "scene": "robot-cloth-fluid",
        "envs": 16,
        "warmup": 50,
        "steps": 100,
        "velocity_iterations": 48,
        "execution": "graph",
        "extra_args": [],
    },
    "rcf_e256": {
        "kind": "pipeline_benchmark",
        "binary_rel": "src/nuka_pipeline_benchmark",
        "scene": "robot-cloth-fluid",
        "envs": 256,
        "warmup": 0,
        "steps": 30,
        "velocity_iterations": 48,
        "execution": "graph",
        "extra_args": [],
    },
    "rrmc_exp": {
        "kind": "pipeline_benchmark",
        "binary_rel": "src/nuka_pipeline_benchmark",
        "scene": "robot-rigid-mpm-cloth",
        "envs": 1,
        "warmup": 0,
        "steps": 30,
        "velocity_iterations": 48,
        "execution": "graph",
        "extra_args": [],
    },
    "rrmc_imp": {
        "kind": "pipeline_benchmark",
        "binary_rel": "src/nuka_pipeline_benchmark",
        "scene": "robot-rigid-mpm-cloth",
        "envs": 1,
        "warmup": 0,
        "steps": 30,
        "velocity_iterations": 48,
        "execution": "eager",
        "extra_args": ["--mpm-implicit-stress", "1"],
    },
}

_STEP_TIMING_HEADER_RE = re.compile(
    r"\[NUKA_STEP_TIMING\]\s+per-op GPU ms\s+\(calls=(\d+),\s+warmup_groups=(\d+)\)"
)
_STEP_TIMING_ROW_RE = re.compile(
    r"^\s+(\S+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)%\s+(\d+)\s*$"
)
_GO2_PER_STEP_RE = re.compile(r"per_step=([0-9.]+)\s*us")
_GO2_PER_ENV_RE = re.compile(r"per_env=([0-9.]+)\s*us")


def detect_build_dir(explicit: Optional[Path] = None) -> Path:
    """Resolve the active Nuka-Physics build directory."""
    if explicit is not None:
        return explicit.resolve()
    for candidate in ("build-cuda128", "build"):
        path = REPO_ROOT / candidate
        if path.is_dir():
            return path
    return REPO_ROOT / "build-cuda128"


def build_runtime_env(build_dir: Path, extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Assemble child process environment with required shared library paths."""
    env = dict(os.environ)
    ld_parts: List[str] = []
    for candidate in (
        build_dir / "src",
        REPO_ROOT / ".nuka-deps" / "openusd-v26.08" / "lib",
    ):
        if candidate.is_dir():
            ld_parts.append(str(candidate))
    cuda_home = env.get("CUDA_HOME")
    if not cuda_home:
        packman_cuda = Path.home() / ".cache/packman/chk/cuda/12.8.0-5-manylinux_2_35_x86_64-release"
        if packman_cuda.is_dir():
            cuda_home = str(packman_cuda)
    if cuda_home:
        lib64 = Path(cuda_home) / "lib64"
        if lib64.is_dir():
            ld_parts.append(str(lib64))
    existing = env.get("LD_LIBRARY_PATH", "")
    if existing:
        ld_parts.append(existing)
    if ld_parts:
        env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    if extra_env:
        env.update(extra_env)
    return env


def build_workload_command(
    workload: str,
    build_dir: Path,
    *,
    execution: Optional[str] = None,
    warmup: Optional[int] = None,
    steps: Optional[int] = None,
    envs: Optional[int] = None,
    velocity_iterations: Optional[int] = None,
    perf_json_path: Optional[Path] = None,
) -> List[str]:
    """Construct the exact command vector for a canonical workload."""
    if workload not in WORKLOAD_PRESETS:
        raise ValueError(f"Unknown workload preset: {workload}")
    spec = WORKLOAD_PRESETS[workload]
    binary = str(build_dir / spec["binary_rel"])
    if spec["kind"] == "gtest_perf":
        return [binary, *spec["args"]]

    cmd = [
        binary,
        "--scene",
        str(spec["scene"]),
        "--envs",
        str(envs if envs is not None else spec["envs"]),
        "--warmup",
        str(warmup if warmup is not None else spec["warmup"]),
        "--steps",
        str(steps if steps is not None else spec["steps"]),
        "--velocity-iterations",
        str(velocity_iterations if velocity_iterations is not None else spec["velocity_iterations"]),
        "--execution",
        str(execution if execution is not None else spec["execution"]),
        *spec["extra_args"],
    ]
    if perf_json_path is not None:
        cmd.extend(["--perf-json", str(perf_json_path)])
    return cmd


def parse_pipeline_benchmark_json(data: Dict[str, Any], workload_name: str = "") -> Dict[str, Any]:
    """Extract timing, memory, physics acceptance, and D1 hashes from pipeline_benchmark JSON."""
    timing = data.get("timing") or {}
    quality = data.get("quality") or {}
    pa = quality.get("physical_acceptance") or {}
    checks = pa.get("checks") or {}
    sr = pa.get("solver_residual") or {}
    memory = data.get("timed_memory") or data.get("memory") or {}
    status = data.get("status") or {}
    execution = data.get("execution") or {}
    config = data.get("config") or {}

    viol = sr.get("budget_violations", sr.get("violations", -1))
    if viol == -1:
        for k, v in sr.items():
            if "viol" in k and isinstance(v, int):
                viol = v
                break

    channels = {
        ch: float((sr.get(ch) or {}).get("value", 0.0))
        for ch in ("contact_normal", "contact_tangent", "joint", "primal_coupling")
    }
    max_r = max(channels.values()) if channels else 0.0
    batch_step_ms = float(timing.get("batch_step_ms", 0.0))

    baseline_ms = FROZEN_BASELINES_MS.get(workload_name)
    speedup = (baseline_ms / batch_step_ms) if (baseline_ms and batch_step_ms > 0.0) else None

    return {
        "kind": "pipeline_benchmark",
        "envs": int(config.get("envs", 0)),
        "execution": execution.get("mode", "unknown"),
        "steps": int(execution.get("steps", 0)),
        "warmup": int(execution.get("warmup", 0)),
        "batch_step_ms": round(batch_step_ms, 6),
        "host_submission_ms": round(float(timing.get("host_submission_ms", 0.0)), 6),
        "gpu_completion_ms": round(float(timing.get("gpu_completion_ms", 0.0)), 6),
        "synchronized_wall_ms": round(float(timing.get("synchronized_wall_ms", 0.0)), 6),
        "env_steps_per_s": round(float(timing.get("env_steps_per_s", 0.0)), 3),
        "amortized_env_step_us": round(float(timing.get("amortized_env_step_us", 0.0)), 3),
        "baseline_ms": baseline_ms,
        "speedup": round(speedup, 4) if speedup is not None else None,
        "memory": {
            "data_bytes": int(memory.get("data_bytes", 0)),
            "persistent_bytes": int(memory.get("persistent_bytes", 0)),
            "workspace_bytes": int(memory.get("workspace_bytes", 0)),
            "model_bytes": int(memory.get("model_bytes", 0)),
            "data_mib": round(int(memory.get("data_bytes", 0)) / (1024.0 * 1024.0), 2),
            "workspace_mib": round(int(memory.get("workspace_bytes", 0)) / (1024.0 * 1024.0), 2),
        },
        "physics": {
            "res_status": (checks.get("solver_residual_budget") or {}).get("status", "unknown"),
            "viol": int(viol),
            "max_r": max_r,
            "residual_channels": channels,
            "work": (checks.get("passive_contact_work_rate") or {}).get("status", "unknown"),
            "law": (checks.get("contact_impulse_laws") or {}).get("status", "unknown"),
            "finite": bool(quality.get("finite", False)),
            "timed_replay_bit_equal": bool(quality.get("timed_replay_bit_equal", False)),
            "passes_full_physics_acceptance": bool(status.get("passes_full_physics_acceptance", False)),
            "valid": bool(status.get("valid", False)),
        },
        "hashes": {
            "authoritative_state_fnv1a64": str(quality.get("authoritative_state_fnv1a64", "")),
            "state_fnv1a64": str(quality.get("state_fnv1a64", "")),
            "link_wrench_trace_fnv1a64": str(quality.get("link_wrench_trace_fnv1a64", "")),
        },
    }


def parse_go2_gtest_output(text: str) -> Dict[str, Any]:
    """Extract per-step timing from Go2_4096env_StepTime gtest output."""
    m_step = _GO2_PER_STEP_RE.search(text)
    if not m_step:
        raise ValueError("Could not parse per_step=<us> from Go2 gtest output")
    per_step_us = float(m_step.group(1))
    batch_step_ms = per_step_us / 1000.0
    m_env = _GO2_PER_ENV_RE.search(text)
    per_env_us = float(m_env.group(1)) if m_env else (per_step_us / 4096.0)
    baseline_ms = FROZEN_BASELINES_MS["go2_4096"]
    return {
        "kind": "gtest_perf",
        "envs": 4096,
        "execution": "graph",
        "batch_step_ms": round(batch_step_ms, 6),
        "per_step_us": round(per_step_us, 3),
        "amortized_env_step_us": round(per_env_us, 4),
        "env_steps_per_s": round(4096.0 / (batch_step_ms / 1000.0), 2) if batch_step_ms > 0 else 0.0,
        "baseline_ms": baseline_ms,
        "speedup": round(baseline_ms / batch_step_ms, 4) if batch_step_ms > 0 else None,
        "memory": {},
        "physics": {
            "res_status": "gtest",
            "viol": 0,
            "max_r": 0.0,
            "work": "n/a",
            "law": "n/a",
            "finite": True,
            "passes_full_physics_acceptance": False,
            "valid": "FAILED" not in text,
        },
        "hashes": {},
    }


def aggregate_bench_processes(
    workload_name: str, process_runs: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    """Aggregate N independent process measurements and enforce strict D1 hash equality."""
    if not process_runs:
        raise ValueError(f"No process results collected for {workload_name}")

    step_times = [float(r["batch_step_ms"]) for r in process_runs]
    dist = summarize_distribution(step_times)
    baseline_ms = FROZEN_BASELINES_MS.get(workload_name)
    med_ms = dist["median"]
    speedup = (baseline_ms / med_ms) if (baseline_ms and med_ms > 0.0) else None

    auth_hashes = [
        r.get("hashes", {}).get("authoritative_state_fnv1a64", "")
        for r in process_runs
        if r.get("hashes", {}).get("authoritative_state_fnv1a64")
    ]
    state_hashes = [
        r.get("hashes", {}).get("state_fnv1a64", "")
        for r in process_runs
        if r.get("hashes", {}).get("state_fnv1a64")
    ]
    wrench_hashes = [
        r.get("hashes", {}).get("link_wrench_trace_fnv1a64", "")
        for r in process_runs
        if r.get("hashes", {}).get("link_wrench_trace_fnv1a64")
    ]

    d1_checked = bool(auth_hashes or state_hashes)
    d1_equal = True
    if auth_hashes:
        d1_equal = d1_equal and (len(set(auth_hashes)) == 1) and (len(auth_hashes) == len(process_runs))
    if state_hashes:
        d1_equal = d1_equal and (len(set(state_hashes)) == 1) and (len(state_hashes) == len(process_runs))
    if wrench_hashes:
        d1_equal = d1_equal and (len(set(wrench_hashes)) == 1)

    first = process_runs[0]
    worst_viol = max(int(r.get("physics", {}).get("viol", 0)) for r in process_runs)
    worst_max_r = max(float(r.get("physics", {}).get("max_r", 0.0)) for r in process_runs)
    all_finite = all(bool(r.get("physics", {}).get("finite", False)) for r in process_runs)

    host_subs = [float(r["host_submission_ms"]) for r in process_runs if "host_submission_ms" in r]
    gpu_comps = [float(r["gpu_completion_ms"]) for r in process_runs if "gpu_completion_ms" in r]

    return {
        "workload": workload_name,
        "processes": len(process_runs),
        "kind": first.get("kind", "unknown"),
        "envs": first.get("envs", 0),
        "execution": first.get("execution", "unknown"),
        "batch_step_ms": {
            "median": round(dist["median"], 4),
            "iqr": round(dist["iqr"], 4),
            "min": round(dist["min"], 4),
            "max": round(dist["max"], 4),
            "mean": round(dist["mean"], 4),
            "samples": [round(x, 4) for x in step_times],
        },
        "host_submission_ms_median": round(summarize_distribution(host_subs)["median"], 4) if host_subs else None,
        "gpu_completion_ms_median": round(summarize_distribution(gpu_comps)["median"], 4) if gpu_comps else None,
        "baseline_ms": baseline_ms,
        "speedup_vs_baseline": round(speedup, 3) if speedup is not None else None,
        "meets_3x": (speedup >= 3.0) if speedup is not None else None,
        "memory": first.get("memory", {}),
        "physics": {
            **first.get("physics", {}),
            "viol": worst_viol,
            "max_r": worst_max_r,
            "finite": all_finite,
        },
        "d1": {
            "checked": d1_checked,
            "bit_equal": d1_equal if d1_checked else None,
            "unique_authoritative_hashes": sorted(set(auth_hashes)),
            "unique_state_hashes": sorted(set(state_hashes)),
            "unique_wrench_hashes": sorted(set(wrench_hashes)),
        },
    }


def parse_step_timing_log(log_path: str | Path) -> Dict[str, Any]:
    """Parse NUKA_STEP_TIMING=1 eager per-op GPU timing output into canonical stages."""
    path = Path(log_path)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    total_calls = 0
    warmup_groups = 0
    ops: List[Dict[str, Any]] = []
    in_table = False

    for line in lines:
        m_hdr = _STEP_TIMING_HEADER_RE.search(line)
        if m_hdr:
            total_calls = int(m_hdr.group(1))
            warmup_groups = int(m_hdr.group(2))
            in_table = True
            ops = []
            continue
        if not in_table:
            continue
        if line.strip().startswith("TOTAL"):
            in_table = False
            continue
        m_row = _STEP_TIMING_ROW_RE.match(line)
        if m_row:
            op_name = m_row.group(1)
            if op_name == "op" and m_row.group(2) == "ms/call":
                continue
            ms_per_call = float(m_row.group(2))
            tot_ms = float(m_row.group(3))
            pct = float(m_row.group(4))
            calls = int(m_row.group(5))
            stage = STAGE_UNCLASSIFIED if op_name == "op" else classify_op(op_name)
            ops.append({
                "op": op_name,
                "stage": stage,
                "ms_per_call": ms_per_call,
                "total_ms": tot_ms,
                "pct": pct,
                "calls": calls,
            })

    if not ops:
        raise ValueError(f"No [NUKA_STEP_TIMING] table found in {path}")

    # Infer representative step count from primary once-per-step ops.
    anchor_ops = ("ArticulationDynamics", "AssembleRows", "ApplyDrives", "BuildAabbs", "BlockDescentSolve")
    step_count = 1
    for anchor in anchor_ops:
        found = [o["calls"] for o in ops if o["op"] == anchor and o["calls"] > 0]
        if found:
            step_count = found[0]
            break

    total_ms = sum(o["total_ms"] for o in ops)
    stage_totals: Dict[str, float] = {st: 0.0 for st in CANONICAL_STAGES}
    stage_calls: Dict[str, int] = {st: 0 for st in CANONICAL_STAGES}
    stage_ops: Dict[str, List[Dict[str, Any]]] = {st: [] for st in CANONICAL_STAGES}
    unclassified: List[Dict[str, Any]] = []

    for o in ops:
        st = o["stage"]
        stage_totals[st] += o["total_ms"]
        stage_calls[st] += o["calls"]
        stage_ops[st].append(o)
        if st == STAGE_UNCLASSIFIED:
            unclassified.append(o)

    stages_out = []
    for st in CANONICAL_STAGES:
        st_ms = stage_totals[st]
        stages_out.append({
            "stage": st,
            "total_ms": round(st_ms, 4),
            "per_step_us": round(st_ms * 1e3 / step_count, 3),
            "pct_of_kernel_sum": round((100.0 * st_ms / total_ms) if total_ms > 0 else 0.0, 2),
            "launch_count": stage_calls[st],
            "ops": sorted(stage_ops[st], key=lambda item: item["total_ms"], reverse=True),
        })

    return {
        "schema_version": 1,
        "source_log": str(path),
        "execution_kind": "eager_step_timing",
        "total_calls": total_calls,
        "warmup_groups": warmup_groups,
        "inferred_steps": step_count,
        "total_gpu_ms": round(total_ms, 4),
        "per_step_gpu_us": round(total_ms * 1e3 / step_count, 3),
        "stages": stages_out,
        "ops": sorted(ops, key=lambda item: item["total_ms"], reverse=True),
        "unclassified_ops": unclassified,
    }


def run_bench_workload(
    workload: str,
    cmd: List[str],
    env: Dict[str, str],
    procs: int,
    *,
    is_gtest: bool = False,
) -> Dict[str, Any]:
    """Run a workload across N independent processes and aggregate metrics."""
    runs: List[Dict[str, Any]] = []
    for proc_idx in range(procs):
        if is_gtest:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            if proc.returncode != 0 and not _GO2_PER_STEP_RE.search(combined):
                raise RuntimeError(
                    f"{workload} proc {proc_idx} failed (rc={proc.returncode}): {combined[-400:]}"
                )
            runs.append(parse_go2_gtest_output(combined))
        else:
            with tempfile.NamedTemporaryFile(
                prefix=f"nuka_bench_{workload}_p{proc_idx}_", suffix=".json", delete=False
            ) as tmp:
                json_path = Path(tmp.name)
            try:
                run_cmd = list(cmd)
                if "--perf-json" not in run_cmd:
                    run_cmd.extend(["--perf-json", str(json_path)])
                proc = subprocess.run(run_cmd, env=env, capture_output=True, text=True)
                data: Optional[Dict[str, Any]] = None
                if json_path.is_file() and json_path.stat().st_size > 0:
                    data = json.loads(json_path.read_text(encoding="utf-8"))
                else:
                    out = (proc.stdout or "").strip()
                    idx = out.find("{")
                    if idx >= 0:
                        data = json.loads(out[idx:])
                if data is None:
                    raise RuntimeError(
                        f"{workload} proc {proc_idx} produced no JSON (rc={proc.returncode}): "
                        f"{(proc.stderr or proc.stdout)[-400:]}"
                    )
                runs.append(parse_pipeline_benchmark_json(data, workload_name=workload))
            finally:
                json_path.unlink(missing_ok=True)
    return aggregate_bench_processes(workload, runs)


def run_nsys_capture(
    workload: str,
    cmd: List[str],
    env: Dict[str, str],
    out_dir: Path,
    *,
    window_mode: str = "auto",
    skip_warmup: Optional[int] = None,
    step_window: Optional[Tuple[int, int]] = None,
    graph_id: Optional[int] = None,
    steps_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Capture an nsys trace with graph node tracing and parse its SQLite database."""
    nsys_bin = shutil.which("nsys")
    if not nsys_bin:
        raise RuntimeError("`nsys` not found on PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"nsys_{workload}"
    sqlite_path = Path(f"{prefix}.sqlite")
    nsys_rep = Path(f"{prefix}.nsys-rep")

    nsys_cmd = [
        nsys_bin,
        "profile",
        "--trace=cuda",
        "--cuda-graph-trace=node",
        "--cuda-event-trace=true",
        "--export=sqlite",
        "--stats=false",
        "--force-overwrite=true",
        "-o",
        str(prefix),
        *cmd,
    ]
    proc = subprocess.run(nsys_cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0 and not nsys_rep.is_file():
        raise RuntimeError(
            f"nsys profile failed for {workload} (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout)[-500:]}"
        )

    if not sqlite_path.is_file():
        if not nsys_rep.is_file():
            raise RuntimeError(f"Neither {sqlite_path} nor {nsys_rep} was produced")
        export_cmd = [
            nsys_bin,
            "export",
            "--type=sqlite",
            "--force-overwrite=true",
            "-o",
            str(sqlite_path),
            str(nsys_rep),
        ]
        exp = subprocess.run(export_cmd, env=env, capture_output=True, text=True)
        if exp.returncode != 0 or not sqlite_path.is_file():
            raise RuntimeError(
                f"nsys export failed (rc={exp.returncode}): {(exp.stderr or exp.stdout)[-400:]}"
            )

    return parse_nsys_sqlite(
        sqlite_path,
        window_mode=window_mode,
        skip_warmup=skip_warmup,
        step_window=step_window,
        graph_id=graph_id,
        steps_override=steps_override,
    )


def _extract_workload_entries(report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Normalize either a multi-workload report or a single nsys report into {name: entry}."""
    if "workloads" in report and isinstance(report["workloads"], dict):
        return report["workloads"]
    if "stages" in report and "summary" in report:
        name = Path(report.get("source_sqlite", "trace")).stem
        return {name: {"nsys": report}}
    return {}


def compare_reports(
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
    *,
    regress_pct: float = 5.0,
    min_delta_us: float = 5.0,
) -> Dict[str, Any]:
    """Compare candidate benchmark/stage report against a saved baseline JSON."""
    base_map = _extract_workload_entries(baseline)
    cand_map = _extract_workload_entries(candidate)

    # Match single-entry reports even when filenames differ.
    if len(base_map) == 1 and len(cand_map) == 1:
        b_key = next(iter(base_map))
        c_key = next(iter(cand_map))
        if b_key != c_key:
            pairs = [(c_key, base_map[b_key], cand_map[c_key])]
        else:
            pairs = [(c_key, base_map[b_key], cand_map[c_key])]
    else:
        common = [k for k in cand_map if k in base_map]
        pairs = [(k, base_map[k], cand_map[k]) for k in common]

    regressions: List[Dict[str, Any]] = []
    workload_diffs: Dict[str, Any] = {}

    for name, b_entry, c_entry in pairs:
        w_diff: Dict[str, Any] = {"stages": [], "bench": None, "regressions": []}

        # Compare bench metrics when present in both reports.
        b_bench = b_entry.get("bench")
        c_bench = c_entry.get("bench")
        if b_bench and c_bench:
            b_ms = float(b_bench["batch_step_ms"]["median"])
            c_ms = float(c_bench["batch_step_ms"]["median"])
            delta_ms = c_ms - b_ms
            pct = (100.0 * delta_ms / b_ms) if b_ms > 0 else 0.0
            is_reg = pct > regress_pct and (delta_ms * 1000.0) > min_delta_us
            d1_reg = c_bench.get("d1", {}).get("bit_equal") is False
            viol_reg = int(c_bench.get("physics", {}).get("viol", 0)) > int(
                b_bench.get("physics", {}).get("viol", 0)
            )
            w_diff["bench"] = {
                "baseline_ms": round(b_ms, 4),
                "candidate_ms": round(c_ms, 4),
                "delta_ms": round(delta_ms, 4),
                "delta_pct": round(pct, 2),
                "speedup": round(b_ms / c_ms, 3) if c_ms > 0 else None,
                "regressed": is_reg or d1_reg or viol_reg,
                "d1_regressed": d1_reg,
                "physics_viol_regressed": viol_reg,
            }
            if is_reg or d1_reg or viol_reg:
                reg = {"workload": name, "scope": "bench", "delta_pct": round(pct, 2), "delta_ms": round(delta_ms, 4)}
                w_diff["regressions"].append(reg)
                regressions.append(reg)

        # Compare nsys per-stage timings when present in both reports.
        b_nsys = b_entry.get("nsys")
        c_nsys = c_entry.get("nsys")
        if b_nsys and c_nsys:
            b_stages = {s["stage"]: s for s in b_nsys.get("stages", [])}
            c_stages = {s["stage"]: s for s in c_nsys.get("stages", [])}
            for st in CANONICAL_STAGES:
                b_us = float((b_stages.get(st) or {}).get("per_step_us", 0.0))
                c_us = float((c_stages.get(st) or {}).get("per_step_us", 0.0))
                if b_us == 0.0 and c_us == 0.0:
                    continue
                delta_us = c_us - b_us
                pct = (100.0 * delta_us / b_us) if b_us > 0 else (100.0 if c_us > 0 else 0.0)
                regressed = (pct > regress_pct) and (delta_us > min_delta_us)
                item = {
                    "stage": st,
                    "baseline_us": round(b_us, 3),
                    "candidate_us": round(c_us, 3),
                    "delta_us": round(delta_us, 3),
                    "delta_pct": round(pct, 2),
                    "regressed": regressed,
                }
                w_diff["stages"].append(item)
                if regressed:
                    reg = {
                        "workload": name,
                        "scope": "stage",
                        "stage": st,
                        "delta_us": round(delta_us, 3),
                        "delta_pct": round(pct, 2),
                    }
                    w_diff["regressions"].append(reg)
                    regressions.append(reg)

            b_span = float(b_nsys.get("summary", {}).get("gpu_step_span_us", {}).get("median", 0.0))
            c_span = float(c_nsys.get("summary", {}).get("gpu_step_span_us", {}).get("median", 0.0))
            w_diff["gpu_step_span_us"] = {
                "baseline_median_us": round(b_span, 3),
                "candidate_median_us": round(c_span, 3),
                "delta_us": round(c_span - b_span, 3),
                "delta_pct": round((100.0 * (c_span - b_span) / b_span) if b_span > 0 else 0.0, 2),
            }

            b_kernels = {k["kernel_label"]: k for k in b_nsys.get("kernels", [])}
            c_kernels = {k["kernel_label"]: k for k in c_nsys.get("kernels", [])}
            k_deltas: List[Dict[str, Any]] = []
            for klbl in set(b_kernels) | set(c_kernels):
                b_us = float((b_kernels.get(klbl) or {}).get("per_step_us", 0.0))
                c_us = float((c_kernels.get(klbl) or {}).get("per_step_us", 0.0))
                delta_us = c_us - b_us
                if abs(delta_us) < min_delta_us:
                    continue
                stage = (c_kernels.get(klbl) or b_kernels.get(klbl) or {}).get("stage", "")
                pct = (100.0 * delta_us / b_us) if b_us > 0 else 100.0
                k_deltas.append({
                    "kernel_label": klbl,
                    "stage": stage,
                    "baseline_us": round(b_us, 3),
                    "candidate_us": round(c_us, 3),
                    "delta_us": round(delta_us, 3),
                    "delta_pct": round(pct, 2),
                })
            k_deltas.sort(key=lambda item: abs(item["delta_us"]), reverse=True)
            w_diff["kernel_deltas"] = k_deltas[:15]

        workload_diffs[name] = w_diff

    return {
        "regress_pct_threshold": regress_pct,
        "min_delta_us_threshold": min_delta_us,
        "has_regressions": bool(regressions),
        "regressions": regressions,
        "workloads": workload_diffs,
    }


def _fmt_smem(static_b: int, dyn_b: int) -> str:
    tot = static_b + dyn_b
    if tot == 0:
        return "0"
    if tot >= 1024:
        return f"{tot / 1024.0:.1f} KiB"
    return f"{tot} B"


def format_nsys_markdown(name: str, data: Dict[str, Any], top_kernels: int = 20) -> str:
    """Format a single parsed nsys SQLite profile as clean Markdown tables."""
    lines: List[str] = []
    gpu = data.get("gpu") or {}
    win = data.get("window") or {}
    summ = data.get("summary") or {}

    lines.append(f"## Stage Profile: `{name}`")
    gpu_desc = gpu.get("name", "unknown GPU")
    if gpu.get("sm_count"):
        gpu_desc += f" ({gpu['sm_count']} SMs, sm_{str(gpu.get('compute_capability', '')).replace('.', '')})"
    lines.append(
        f"- **Trace**: `{data.get('source_sqlite', '')}` | **Mode**: `{data.get('execution_kind')}` "
        f"| **GPU**: {gpu_desc}"
    )
    lines.append(
        f"- **Window**: `{win.get('mode')}` steps `[{win.get('slice_start')}:{win.get('slice_end')})` "
        f"of `{win.get('total_detected_steps')}` -> **`{win.get('step_count')}` steps** "
        f"({win.get('reason')}; `{win.get('active_streams')}` CUDA streams)"
    )

    span = summ.get("gpu_step_span_us", {})
    busy = summ.get("gpu_busy_union_us", {})
    ksum = summ.get("gpu_kernel_sum_us", {})
    gap = summ.get("gpu_gap_us", {})
    ovlp = summ.get("gpu_overlap_us", {})
    host = summ.get("host_submission_us", {})
    mc = summ.get("memcpy", {})
    ms = summ.get("memset", {})

    lines.append("")
    lines.append("### Step Timing Summary")
    lines.append("| Metric | Mean (µs) | Median (µs) | p95 (µs) | Min (µs) | Max (µs) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for label, d in (
        ("GPU Step Span (completion)", span),
        ("GPU Busy Union (de-overlapped)", busy),
        ("GPU Kernel Sum", ksum),
        ("Inter-Kernel Gap (span - union)", gap),
        ("Multi-Stream Overlap (sum - union)", ovlp),
        ("Host Submission (CUPTI runtime)", host),
    ):
        lines.append(
            f"| {label} | {d.get('mean', 0.0):.2f} | {d.get('median', 0.0):.2f} | "
            f"{d.get('p95', 0.0):.2f} | {d.get('min', 0.0):.2f} | {d.get('max', 0.0):.2f} |"
        )
    lines.append(
        f"- **Launches/step**: `{summ.get('launches_per_step', 0)}` "
        f"(`{summ.get('total_kernel_launches', 0)}` total) | "
        f"**Concurrency**: `{summ.get('concurrency_ratio', 1.0):.2f}x` | "
        f"**Memcpy**: `{mc.get('count', 0)}` (`{mc.get('per_step_us', 0.0):.2f}` µs/step, `{mc.get('total_bytes', 0)}` B) | "
        f"**Memset**: `{ms.get('count', 0)}` (`{ms.get('per_step_us', 0.0):.2f}` µs/step)"
    )

    lines.append("")
    lines.append("### Per-Stage Breakdown")
    lines.append(
        "| Stage | Total (ms) | Mean/step (µs) | Median (µs) | p95 (µs) | Min (µs) | Max (µs) | "
        "% Kernel | % GPU Step | Launches/step |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for st in data.get("stages", []):
        if st["launch_count"] == 0 and st["stage"] == STAGE_UNCLASSIFIED:
            continue
        lines.append(
            f"| {st['stage']} | {st['total_ms']:.3f} | {st['per_step_us']:.2f} | "
            f"{st['median_us']:.2f} | {st['p95_us']:.2f} | {st['min_us']:.2f} | {st['max_us']:.2f} | "
            f"{st['pct_of_kernel_sum']:.2f}% | {st['pct_of_gpu_step']:.2f}% | {st['launches_per_step']:.2f} |"
        )

    lines.append("")
    lines.append(f"### Top {min(top_kernels, len(data.get('kernels', [])))} Kernels")
    lines.append(
        "| # | Kernel | Stage | Mean/step (µs) | Median (µs) | p95 (µs) | % Step | "
        "Calls/step | Regs | SMEM | Grid / Block | Occ% (Lim) |"
    )
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for idx, k in enumerate(data.get("kernels", [])[:top_kernels], start=1):
        occ = f"{k['theoretical_occupancy_pct']:.1f}% ({k['occupancy_limiter']})" if k.get("theoretical_occupancy_pct") is not None else "n/a"
        lines.append(
            f"| {idx} | `{k['kernel_label']}` | {k['stage']} | {k['per_step_us']:.2f} | "
            f"{k['median_us']:.2f} | {k['p95_us']:.2f} | {k['pct_of_gpu_step']:.2f}% | "
            f"{k['launches_per_step']:.2f} | {k['registers_per_thread']} | "
            f"{_fmt_smem(k['static_smem_bytes'], k['dynamic_smem_bytes'])} | "
            f"`{k['grid']}` / `{k['block']}` | {occ} |"
        )

    unclass = data.get("unclassified_kernels", [])
    if unclass:
        lines.append("")
        lines.append("### Unclassified Kernels (Action Required)")
        for u in unclass:
            lines.append(
                f"- `{u['short_name']}`: {u['launch_count']} launches, {u['total_ms']:.3f} ms "
                f"({u['per_step_us']:.2f} µs/step) — `{u['demangled_name'][:140]}`"
            )
    else:
        lines.append("")
        lines.append("- **Classification coverage**: **100.0%** (0 unclassified kernels)")
    return "\n".join(lines)


def format_bench_markdown(bench_entries: Dict[str, Dict[str, Any]]) -> str:
    """Format multi-process benchmark summary as a Markdown table."""
    lines = [
        "## Multi-Process Benchmark Summary",
        "",
        "| Workload | Mode | Procs | Median (ms) | IQR (ms) | Range (ms) | Speedup | VRAM/Data (MiB) | Res | Viol | max_r | Work | Law | D1 |",
        "|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|---|---|",
    ]
    for name, b in bench_entries.items():
        st = b["batch_step_ms"]
        sp = f"{b['speedup_vs_baseline']:.2f}x" if b.get("speedup_vs_baseline") is not None else "n/a"
        if b.get("meets_3x") is True:
            sp += " [PASS]"
        elif b.get("meets_3x") is False:
            sp += " [NEED]"
        mem = b.get("memory") or {}
        mem_s = f"{mem['data_mib']:.1f} ({mem.get('workspace_mib', 0.0):.1f} scratch)" if "data_mib" in mem else "n/a"
        ph = b.get("physics") or {}
        d1_val = b.get("d1", {}).get("bit_equal")
        d1_s = "PASS" if d1_val is True else ("FAIL" if d1_val is False else "n/a")
        lines.append(
            f"| `{name}` | {b.get('execution', '?')} | {b.get('processes', 0)} | "
            f"{st['median']:.3f} | {st['iqr']:.3f} | {st['min']:.3f}–{st['max']:.3f} | "
            f"{sp} | {mem_s} | {ph.get('res_status', '?')} | {ph.get('viol', -1)} | "
            f"{ph.get('max_r', 0.0):.2e} | {ph.get('work', '?')} | {ph.get('law', '?')} | {d1_s} |"
        )
    return "\n".join(lines)


def format_step_timing_markdown(name: str, data: Dict[str, Any]) -> str:
    """Format parsed NUKA_STEP_TIMING breakdown as Markdown."""
    lines = [
        f"## Eager Step-Timing Profile: `{name}`",
        f"- **Log**: `{data['source_log']}` | **Inferred steps**: `{data['inferred_steps']}` "
        f"| **Total GPU**: `{data['total_gpu_ms']:.2f}` ms (`{data['per_step_gpu_us']:.2f}` µs/step)",
        "",
        "| Stage | Total (ms) | Mean/step (µs) | % Total | Calls |",
        "|---|---:|---:|---:|---:|",
    ]
    for st in data["stages"]:
        if st["launch_count"] == 0 and st["stage"] == STAGE_UNCLASSIFIED:
            continue
        lines.append(
            f"| {st['stage']} | {st['total_ms']:.3f} | {st['per_step_us']:.2f} | "
            f"{st['pct_of_kernel_sum']:.2f}% | {st['launch_count']} |"
        )
    if data["unclassified_ops"]:
        lines.append("")
        lines.append("- **Unclassified ops**: " + ", ".join(f"`{o['op']}` ({o['total_ms']:.2f} ms)" for o in data["unclassified_ops"]))
    return "\n".join(lines)


def format_compare_markdown(diff: Dict[str, Any]) -> str:
    """Format regression diff report as Markdown."""
    lines = [
        "## Regression Diff vs Baseline",
        f"- **Thresholds**: `> +{diff['regress_pct_threshold']:.1f}%` AND `> +{diff['min_delta_us_threshold']:.1f} µs` "
        f"| **Status**: **{'REGRESSION DETECTED' if diff['has_regressions'] else 'CLEAN'}**",
    ]
    for name, w in diff.get("workloads", {}).items():
        lines.append("")
        lines.append(f"### Workload `{name}`")
        if w.get("bench"):
            b = w["bench"]
            flag = " **REGRESS**" if b["regressed"] else ""
            lines.append(
                f"- **Bench median**: `{b['baseline_ms']:.3f} ms` -> `{b['candidate_ms']:.3f} ms` "
                f"(`{b['delta_ms']:+.3f} ms`, `{b['delta_pct']:+.2f}%`, `{b['speedup']:.2f}x`){flag}"
            )
        if w.get("gpu_step_span_us"):
            sp = w["gpu_step_span_us"]
            lines.append(
                f"- **GPU step span (median)**: `{sp['baseline_median_us']:.2f} µs` -> "
                f"`{sp['candidate_median_us']:.2f} µs` (`{sp['delta_us']:+.2f} µs`, `{sp['delta_pct']:+.2f}%`)"
            )
        if w.get("stages"):
            lines.append("")
            lines.append("| Stage | Baseline (µs/step) | Candidate (µs/step) | Delta (µs) | Delta (%) | Status |")
            lines.append("|---|---:|---:|---:|---:|---|")
            for st in w["stages"]:
                flag = "REGRESS" if st["regressed"] else ("IMPROVED" if st["delta_pct"] < -diff["regress_pct_threshold"] else "OK")
                lines.append(
                    f"| {st['stage']} | {st['baseline_us']:.2f} | {st['candidate_us']:.2f} | "
                    f"{st['delta_us']:+.2f} | {st['delta_pct']:+.2f}% | {flag} |"
                )
        if w.get("kernel_deltas"):
            lines.append("")
            lines.append("| Top Kernel Delta | Stage | Baseline (µs/step) | Candidate (µs/step) | Delta (µs) | Delta (%) |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for kd in w["kernel_deltas"][:10]:
                lines.append(
                    f"| `{kd['kernel_label']}` | {kd['stage']} | {kd['baseline_us']:.2f} | "
                    f"{kd['candidate_us']:.2f} | {kd['delta_us']:+.2f} | {kd['delta_pct']:+.2f}% |"
                )
    return "\n".join(lines)


def _parse_step_window(spec: Optional[str]) -> Optional[Tuple[int, int]]:
    if not spec:
        return None
    parts = spec.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--step-window must be START:END (e.g. 50:150)")
    return int(parts[0]), int(parts[1])


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Per-stage GPU/host benchmark & Nsight Systems profiling tool for Nuka-Physics."
    )
    parser.add_argument(
        "--mode",
        choices=["nsys", "bench", "full", "step-timing"],
        default=None,
        help="Live execution mode: nsys, bench, full (bench + nsys), or step-timing (eager NUKA_STEP_TIMING).",
    )
    parser.add_argument(
        "--from-sqlite",
        type=Path,
        nargs="+",
        default=None,
        help="Offline mode: parse one or more existing Nsight Systems .sqlite files without running GPU workloads.",
    )
    parser.add_argument(
        "--from-step-timing",
        type=Path,
        nargs="+",
        default=None,
        help="Offline mode: parse one or more NUKA_STEP_TIMING=1 logs into canonical stages.",
    )
    parser.add_argument(
        "--workloads",
        nargs="+",
        default=["go2_4096", "rcf_e1"],
        help=f"Workloads to run ({', '.join(WORKLOAD_ORDER)}, or 'all').",
    )
    parser.add_argument(
        "--cmd",
        type=str,
        default=None,
        help="Custom command string to profile/benchmark instead of a preset workload.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="custom",
        help="Workload label used when --cmd is provided.",
    )
    parser.add_argument("--build-dir", type=Path, default=None, help="Path to CMake build directory.")
    parser.add_argument("--procs", type=int, default=5, help="Independent processes for --mode bench/full (default: 5).")
    parser.add_argument("--execution", choices=["graph", "eager"], default=None, help="Override execution mode.")
    parser.add_argument("--envs", type=int, default=None, help="Override --envs for pipeline_benchmark workloads.")
    parser.add_argument("--warmup", type=int, default=None, help="Override --warmup steps.")
    parser.add_argument("--steps", type=int, default=None, help="Override --steps count (also step divisor in --window-mode all).")
    parser.add_argument("--velocity-iterations", type=int, default=None, help="Override --velocity-iterations.")
    parser.add_argument(
        "--window-mode",
        choices=["auto", "cuda-events", "graph-launches", "all"],
        default="auto",
        help="SQLite step segmentation strategy (default: auto).",
    )
    parser.add_argument("--skip-warmup", type=int, default=None, help="Skip first N detected steps when slicing SQLite trace.")
    parser.add_argument("--step-window", type=str, default=None, help="Explicit START:END slice over detected steps.")
    parser.add_argument("--graph-id", type=int, default=None, help="Explicit CUDA graphId to analyze in SQLite trace.")
    parser.add_argument("--top-kernels", type=int, default=20, help="Number of top kernels to show per Markdown report.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / ".nuka-runs" / "stage_bench", help="Directory for nsys artifacts.")
    parser.add_argument("--json-out", type=Path, default=None, help="Write unified JSON report to this path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Write Markdown report to this path.")
    parser.add_argument("--compare", type=Path, default=None, help="Compare results against a saved baseline JSON report.")
    parser.add_argument("--regress-pct", type=float, default=5.0, help="Regression percentage threshold (default: 5.0).")
    parser.add_argument("--min-delta-us", type=float, default=5.0, help="Noise-floor minimum regression in us (default: 5.0).")
    parser.add_argument("--fail-on-regress", action="store_true", help="Exit with code 1 if any regression is detected.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without launching GPU workloads.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    step_window = _parse_step_window(args.step_window)

    if args.from_sqlite is None and args.from_step_timing is None and args.mode is None:
        parser.error("Specify --from-sqlite, --from-step-timing, or --mode {nsys,bench,full,step-timing}")

    report: Dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": args.mode or ("from-sqlite" if args.from_sqlite else "from-step-timing"),
        "workloads": {},
    }
    md_sections: List[str] = ["# Nuka-Physics Stage-Timing Report", ""]

    # Offline SQLite parsing path.
    if args.from_sqlite:
        for sqlite_path in args.from_sqlite:
            w_name = sqlite_path.stem
            parsed = parse_nsys_sqlite(
                sqlite_path,
                window_mode=args.window_mode,
                skip_warmup=args.skip_warmup,
                step_window=step_window,
                graph_id=args.graph_id,
                steps_override=args.steps,
            )
            report["workloads"][w_name] = {"nsys": parsed}
            md_sections.append(format_nsys_markdown(w_name, parsed, top_kernels=args.top_kernels))
            md_sections.append("")

    # Offline NUKA_STEP_TIMING log parsing path.
    if args.from_step_timing:
        for log_path in args.from_step_timing:
            w_name = log_path.stem
            parsed = parse_step_timing_log(log_path)
            report["workloads"].setdefault(w_name, {})["step_timing"] = parsed
            md_sections.append(format_step_timing_markdown(w_name, parsed))
            md_sections.append("")

    # Live GPU execution path.
    if args.mode is not None:
        build_dir = detect_build_dir(args.build_dir)
        env = build_runtime_env(build_dir)
        targets: List[Tuple[str, List[str], bool]] = []
        if args.cmd:
            cmd = shlex.split(args.cmd)
            targets.append((args.label, cmd, "nuka_perf_test" in cmd[0]))
        else:
            wanted = list(WORKLOAD_ORDER) if "all" in args.workloads else list(args.workloads)
            for w in wanted:
                cmd = build_workload_command(
                    w,
                    build_dir,
                    execution=args.execution,
                    warmup=args.warmup,
                    steps=args.steps,
                    envs=args.envs,
                    velocity_iterations=args.velocity_iterations,
                )
                targets.append((w, cmd, WORKLOAD_PRESETS[w]["kind"] == "gtest_perf"))

        if args.dry_run:
            plan = []
            for w_name, cmd, _ in targets:
                plan.append({"workload": w_name, "mode": args.mode, "procs": args.procs, "cmd": cmd})
                print(f"[DRY-RUN] {w_name} ({args.mode}, procs={args.procs}): {' '.join(cmd)}")
            if args.json_out:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(json.dumps({"dry_run": True, "plan": plan}, indent=2) + "\n")
            return 0

        bench_entries: Dict[str, Dict[str, Any]] = {}
        for w_name, cmd, is_gtest in targets:
            entry = report["workloads"].setdefault(w_name, {})
            if args.mode in ("bench", "full"):
                bench_res = run_bench_workload(w_name, cmd, env, args.procs, is_gtest=is_gtest)
                entry["bench"] = bench_res
                bench_entries[w_name] = bench_res
            if args.mode in ("nsys", "full"):
                nsys_res = run_nsys_capture(
                    w_name,
                    cmd,
                    env,
                    args.out_dir,
                    window_mode=args.window_mode,
                    skip_warmup=args.skip_warmup,
                    step_window=step_window,
                    graph_id=args.graph_id,
                    steps_override=args.steps,
                )
                entry["nsys"] = nsys_res
            if args.mode == "step-timing":
                st_cmd = list(cmd)
                if "--execution" in st_cmd:
                    st_cmd[st_cmd.index("--execution") + 1] = "eager"
                st_env = dict(env)
                st_env["NUKA_STEP_TIMING"] = "1"
                st_env["NUKA_STEP_TIMING_WARMUP"] = str(args.warmup if args.warmup is not None else 10)
                args.out_dir.mkdir(parents=True, exist_ok=True)
                log_path = args.out_dir / f"step_timing_{w_name}.log"
                proc = subprocess.run(st_cmd, env=st_env, capture_output=True, text=True)
                log_path.write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")
                st_res = parse_step_timing_log(log_path)
                entry["step_timing"] = st_res
                md_sections.append(format_step_timing_markdown(w_name, st_res))
                md_sections.append("")

        if bench_entries:
            md_sections.append(format_bench_markdown(bench_entries))
            md_sections.append("")
        for w_name, entry in report["workloads"].items():
            if "nsys" in entry and not args.from_sqlite:
                md_sections.append(format_nsys_markdown(w_name, entry["nsys"], top_kernels=args.top_kernels))
                md_sections.append("")

    # Optional regression diff against a baseline JSON report.
    has_regressions = False
    if args.compare:
        baseline_data = json.loads(args.compare.read_text(encoding="utf-8"))
        diff = compare_reports(
            baseline_data,
            report,
            regress_pct=args.regress_pct,
            min_delta_us=args.min_delta_us,
        )
        report["comparison"] = diff
        has_regressions = bool(diff["has_regressions"])
        md_sections.append(format_compare_markdown(diff))
        md_sections.append("")

    md_text = "\n".join(md_sections).rstrip() + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")

    print(md_text)
    if args.fail_on_regress and has_regressions:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
