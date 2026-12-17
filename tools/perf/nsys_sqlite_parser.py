"""Direct SQLite parser for Nsight Systems CUDA kernel and graph traces."""

from __future__ import annotations

import bisect
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from stage_catalog import (
    CANONICAL_STAGES,
    STAGE_UNCLASSIFIED,
    classify_kernel,
    refine_step_event_stages,
)

AUDIT_KERNEL_MARKERS = frozenset({
    "EnergyLedgerKernel",
    "ContactAuditKernel",
    "PhysicsStageMetricsKernel",
})


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile on an already-sorted non-empty sequence."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_distribution(values: Sequence[float]) -> Dict[str, float]:
    """Compute mean, median, p95, p99, min, max, and IQR for a numeric series."""
    if not values:
        return {
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
            "iqr": 0.0,
        }
    s = sorted(float(v) for v in values)
    q25 = _percentile(s, 25.0)
    q75 = _percentile(s, 75.0)
    return {
        "mean": sum(s) / len(s),
        "median": _percentile(s, 50.0),
        "p95": _percentile(s, 95.0),
        "p99": _percentile(s, 99.0),
        "min": s[0],
        "max": s[-1],
        "iqr": q75 - q25,
    }


def merge_interval_union_ns(intervals: Sequence[Tuple[int, int]]) -> int:
    """Return total covered duration (ns) of overlapping [start, end] intervals."""
    if not intervals:
        return 0
    ordered = sorted(intervals)
    total = 0
    cur_start, cur_end = ordered[0]
    for start, end in ordered[1:]:
        if end <= cur_end:
            continue
        if start <= cur_end:
            cur_end = end
        else:
            total += max(0, cur_end - cur_start)
            cur_start, cur_end = start, end
    total += max(0, cur_end - cur_start)
    return total


def compute_theoretical_occupancy(
    threads_per_block: int,
    regs_per_thread: int,
    total_smem_bytes: int,
    gpu_info: Dict[str, Any],
) -> Tuple[Optional[float], str]:
    """Estimate theoretical SM warp occupancy (%) and primary hardware limiter."""
    if threads_per_block <= 0:
        return None, "unknown"
    threads_per_warp = int(gpu_info.get("threads_per_warp") or 32)
    max_warps_sm = int(gpu_info.get("max_warps_per_sm") or 48)
    max_blocks_sm = int(gpu_info.get("max_blocks_per_sm") or 24)
    max_regs_sm = int(gpu_info.get("max_registers_per_sm") or 65536)
    max_shmem_sm = int(gpu_info.get("max_shmem_per_sm") or 102400)

    warps_per_block = max(1, (threads_per_block + threads_per_warp - 1) // threads_per_warp)
    by_warps = max_warps_sm // warps_per_block
    by_blocks = max_blocks_sm

    if regs_per_thread > 0:
        regs_per_warp = ((regs_per_thread * threads_per_warp + 255) // 256) * 256
        regs_per_block = regs_per_warp * warps_per_block
        by_regs = max_regs_sm // regs_per_block if regs_per_block > 0 else max_blocks_sm
    else:
        by_regs = max_blocks_sm

    if total_smem_bytes > 0:
        smem_alloc = ((total_smem_bytes + 1023) // 1024) * 1024
        by_smem = max_shmem_sm // smem_alloc if smem_alloc > 0 else max_blocks_sm
    else:
        by_smem = max_blocks_sm

    active_blocks = max(0, min(by_warps, by_blocks, by_regs, by_smem))
    active_warps = min(max_warps_sm, active_blocks * warps_per_block)
    occ_pct = 100.0 * active_warps / max_warps_sm if max_warps_sm > 0 else 0.0

    limiters: List[str] = []
    if regs_per_thread > 0 and active_blocks == by_regs and by_regs < by_warps:
        limiters.append("regs")
    if total_smem_bytes > 0 and active_blocks == by_smem and by_smem < by_warps:
        limiters.append("smem")
    if active_blocks == by_blocks and by_blocks < by_warps:
        limiters.append("blocks")
    if not limiters:
        limiters.append("warps")
    return round(occ_pct, 1), "/".join(limiters)


def _read_gpu_info(conn: sqlite3.Connection, tables: set[str]) -> Dict[str, Any]:
    if "TARGET_INFO_GPU" not in tables:
        return {}
    cols = {r[1] for r in conn.execute("PRAGMA table_info(TARGET_INFO_GPU)")}
    want = [
        "name",
        "smCount",
        "computeMajor",
        "computeMinor",
        "totalMemory",
        "l2CacheSize",
        "clockRate",
        "memoryBandwidth",
        "maxWarpsPerSm",
        "maxBlocksPerSm",
        "maxRegistersPerSm",
        "maxShmemPerSm",
        "threadsPerWarp",
    ]
    present = [c for c in want if c in cols]
    if not present:
        return {}
    row = conn.execute(f"SELECT {', '.join(present)} FROM TARGET_INFO_GPU LIMIT 1").fetchone()
    if not row:
        return {}
    raw = dict(zip(present, row))
    major = raw.get("computeMajor")
    minor = raw.get("computeMinor")
    return {
        "name": raw.get("name"),
        "sm_count": raw.get("smCount"),
        "compute_capability": f"{major}.{minor}" if major is not None and minor is not None else None,
        "total_memory_bytes": raw.get("totalMemory"),
        "l2_cache_bytes": raw.get("l2CacheSize"),
        "clock_rate_hz": raw.get("clockRate"),
        "memory_bandwidth_bps": raw.get("memoryBandwidth"),
        "max_warps_per_sm": raw.get("maxWarpsPerSm"),
        "max_blocks_per_sm": raw.get("maxBlocksPerSm"),
        "max_registers_per_sm": raw.get("maxRegistersPerSm"),
        "max_shmem_per_sm": raw.get("maxShmemPerSm"),
        "threads_per_warp": raw.get("threadsPerWarp"),
    }


def _detect_cuda_event_brackets(
    conn: sqlite3.Connection, tables: set[str]
) -> Optional[List[Tuple[int, int]]]:
    """Detect per-step (corr_lo, corr_hi) brackets from CUPTI_ACTIVITY_KIND_CUDA_EVENT."""
    if "CUPTI_ACTIVITY_KIND_CUDA_EVENT" not in tables:
        return None
    evs = [
        r[0]
        for r in conn.execute(
            "SELECT correlationId FROM CUPTI_ACTIVITY_KIND_CUDA_EVENT ORDER BY correlationId"
        )
    ]
    if len(evs) < 2:
        return None

    # Detect outer [front, back] brackets vs plain per-step [start, end] pairs.
    first_has_kernel = (
        conn.execute(
            "SELECT 1 FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId > ? AND correlationId < ? LIMIT 1",
            (evs[0], evs[1]),
        ).fetchone()
        is not None
    )
    if not first_has_kernel and len(evs) >= 4 and len(evs) % 2 == 0:
        pairs = [(evs[2 * i + 1], evs[2 * i + 2]) for i in range((len(evs) - 2) // 2)]
    elif len(evs) % 2 == 0:
        pairs = [(evs[2 * i], evs[2 * i + 1]) for i in range(len(evs) // 2)]
    else:
        return None

    # Verify at least one bracket encloses CUDA kernel activity.
    c_min, c_max = pairs[0][0], pairs[-1][1]
    any_k = conn.execute(
        "SELECT 1 FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId > ? AND correlationId < ? LIMIT 1",
        (c_min, c_max),
    ).fetchone()
    return pairs if any_k is not None else None


def _summarize_graphs(
    conn: sqlite3.Connection, has_graph_id: bool
) -> List[Dict[str, Any]]:
    if not has_graph_id:
        return []
    rows = conn.execute(
        """
        SELECT k.graphId,
               COUNT(*) AS kernel_count,
               COUNT(DISTINCT k.correlationId) AS launch_count,
               MIN(k.start) AS first_start,
               MAX(k.end) AS last_end,
               SUM(CASE WHEN s.value IN ('EnergyLedgerKernel','ContactAuditKernel','PhysicsStageMetricsKernel')
                        THEN 1 ELSE 0 END) AS audit_count
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id = k.shortName
        WHERE k.graphId IS NOT NULL
        GROUP BY k.graphId
        ORDER BY first_start ASC
        """
    ).fetchall()
    return [
        {
            "graph_id": int(r[0]),
            "kernel_count": int(r[1]),
            "launch_count": int(r[2]),
            "first_start_ns": int(r[3]),
            "last_end_ns": int(r[4]),
            "has_audit": bool(r[5] > 0),
        }
        for r in rows
    ]


def _select_step_slice(
    total_steps: int,
    skip_warmup: Optional[int],
    step_window: Optional[Tuple[int, int]],
    auto_skip_1100: bool,
) -> Tuple[int, int, str]:
    """Compute [start_idx, end_idx) slice over detected steps."""
    if total_steps <= 0:
        return 0, 0, "empty"
    if step_window is not None:
        lo = max(0, min(step_window[0], total_steps))
        hi = max(lo, min(step_window[1], total_steps))
        return lo, hi, f"explicit step_window [{lo}:{hi})"
    if skip_warmup is not None:
        lo = max(0, min(skip_warmup, total_steps))
        return lo, total_steps, f"explicit skip_warmup={skip_warmup}"
    if auto_skip_1100 and total_steps == 1100:
        return 100, total_steps, "auto skip 100 warmup of 1100 graph launches"
    return 0, total_steps, "all detected steps"


def _load_memops_by_step(
    conn: sqlite3.Connection,
    tables: set[str],
    table_name: str,
    step_mode: str,
    corr_brackets: Optional[List[Tuple[int, int]]],
    cid_to_step: Optional[Dict[int, int]],
    c_min: int,
    c_max: int,
) -> Dict[int, List[Tuple[int, int, int]]]:
    """Load memcpy or memset (start, end, bytes) events grouped by selected step index."""
    result: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    if table_name not in tables:
        return result
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table_name})")}
    bytes_expr = "bytes" if "bytes" in cols else "0"
    rows = conn.execute(
        f"SELECT start, end, {bytes_expr}, correlationId FROM {table_name} "
        f"WHERE correlationId >= ? AND correlationId <= ?",
        (c_min, c_max),
    ).fetchall()
    if not rows:
        return result
    if step_mode == "cuda-events" and corr_brackets is not None:
        starts = [b[0] for b in corr_brackets]
        for start, end, nbytes, cid in rows:
            idx = bisect.bisect_left(starts, cid) - 1
            if 0 <= idx < len(corr_brackets):
                lo, hi = corr_brackets[idx]
                if lo < cid < hi:
                    result[idx].append((int(start), int(end), int(nbytes or 0)))
    elif step_mode == "graph-launches" and cid_to_step is not None:
        for start, end, nbytes, cid in rows:
            sidx = cid_to_step.get(int(cid))
            if sidx is not None:
                result[sidx].append((int(start), int(end), int(nbytes or 0)))
    else:
        for start, end, nbytes, _ in rows:
            result[0].append((int(start), int(end), int(nbytes or 0)))
    return result


def parse_nsys_sqlite(
    sqlite_path: str | Path,
    *,
    window_mode: str = "auto",
    skip_warmup: Optional[int] = None,
    step_window: Optional[Tuple[int, int]] = None,
    graph_id: Optional[int] = None,
    steps_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Parse an Nsight Systems .sqlite trace into per-stage and per-kernel metrics."""
    path = Path(sqlite_path)
    if not path.is_file():
        raise FileNotFoundError(f"SQLite trace not found: {path}")

    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables or "StringIds" not in tables:
            raise ValueError(f"SQLite file is missing CUPTI kernel tables: {path}")

        gpu_info = _read_gpu_info(conn, tables)
        kcols = {
            r[1]
            for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")
        }
        has_graph_id = "graphId" in kcols
        graphs = _summarize_graphs(conn, has_graph_id)

        # Decide step segmentation mode.
        selected_mode = window_mode
        event_brackets: Optional[List[Tuple[int, int]]] = None
        selected_graph_id: Optional[int] = graph_id

        if selected_mode == "auto":
            if graph_id is not None:
                selected_mode = "graph-launches"
            else:
                event_brackets = _detect_cuda_event_brackets(conn, tables)
                if event_brackets is not None:
                    selected_mode = "cuda-events"
                elif graphs:
                    selected_mode = "graph-launches"
                else:
                    selected_mode = "all"
        elif selected_mode == "cuda-events":
            event_brackets = _detect_cuda_event_brackets(conn, tables)
            if event_brackets is None:
                raise ValueError(f"No CUDA event brackets found in {path}")
        elif selected_mode == "graph-launches" and not graphs:
            raise ValueError(f"No CUDA graph launches found in {path}")

        # Build step event lists + host submission times per selected step.
        step_kernels: List[List[Dict[str, Any]]] = []
        host_submit_us_per_step: List[float] = []
        memcpys_by_step: Dict[int, List[Tuple[int, int, int]]] = {}
        memsets_by_step: Dict[int, List[Tuple[int, int, int]]] = {}
        total_detected_steps = 0
        slice_lo = 0
        slice_hi = 0
        slice_reason = ""

        # Shared SELECT columns for kernel metadata.
        def _col(name: str, default: str = "0") -> str:
            return f"k.{name}" if name in kcols else default

        base_select = (
            "SELECT k.start, k.end, k.streamId, k.correlationId, "
            "s.value AS short_name, d.value AS demangled_name, "
            f"{_col('registersPerThread')}, {_col('staticSharedMemory')}, "
            f"{_col('dynamicSharedMemory')}, {_col('localMemoryPerThread')}, "
            f"{_col('gridX', '1')}, {_col('gridY', '1')}, {_col('gridZ', '1')}, "
            f"{_col('blockX', '1')}, {_col('blockY', '1')}, {_col('blockZ', '1')}, "
            f"{_col('graphId', 'NULL')} "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id = k.shortName "
            "LEFT JOIN StringIds d ON d.id = k.demangledName "
        )

        def _row_to_event(r: Tuple[Any, ...]) -> Dict[str, Any]:
            short = str(r[4])
            demangled = str(r[5] or "")
            return {
                "start": int(r[0]),
                "end": int(r[1]),
                "dur_ns": max(0, int(r[1]) - int(r[0])),
                "stream_id": int(r[2]),
                "corr_id": int(r[3]),
                "short_name": short,
                "demangled_name": demangled,
                "regs": int(r[6] or 0),
                "static_smem": int(r[7] or 0),
                "dynamic_smem": int(r[8] or 0),
                "local_mem": int(r[9] or 0),
                "grid": (int(r[10] or 1), int(r[11] or 1), int(r[12] or 1)),
                "block": (int(r[13] or 1), int(r[14] or 1), int(r[15] or 1)),
                "graph_id": r[16],
                "stage": classify_kernel(short, demangled),
                "pass_tag": None,
                "kernel_label": short,
            }

        if selected_mode == "cuda-events":
            assert event_brackets is not None
            total_detected_steps = len(event_brackets)
            slice_lo, slice_hi, slice_reason = _select_step_slice(
                total_detected_steps, skip_warmup, step_window, auto_skip_1100=False
            )
            chosen_brackets = event_brackets[slice_lo:slice_hi]
            step_kernels = [[] for _ in range(len(chosen_brackets))]
            if chosen_brackets:
                c_min = chosen_brackets[0][0]
                c_max = chosen_brackets[-1][1]
                starts = [b[0] for b in chosen_brackets]
                rows = conn.execute(
                    base_select
                    + "WHERE k.correlationId > ? AND k.correlationId < ? ORDER BY k.start ASC",
                    (c_min, c_max),
                ).fetchall()
                for r in rows:
                    cid = int(r[3])
                    idx = bisect.bisect_left(starts, cid) - 1
                    if 0 <= idx < len(chosen_brackets):
                        lo, hi = chosen_brackets[idx]
                        if lo < cid < hi:
                            step_kernels[idx].append(_row_to_event(r))

                if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
                    rt_bounds: List[Optional[List[int]]] = [None] * len(chosen_brackets)
                    for cid, r_start, r_end in conn.execute(
                        "SELECT correlationId, start, end FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                        "WHERE correlationId > ? AND correlationId < ?",
                        (c_min, c_max),
                    ):
                        idx = bisect.bisect_left(starts, cid) - 1
                        if 0 <= idx < len(chosen_brackets):
                            lo, hi = chosen_brackets[idx]
                            if lo < cid < hi:
                                b = rt_bounds[idx]
                                if b is None:
                                    rt_bounds[idx] = [int(r_start), int(r_end)]
                                else:
                                    if r_start < b[0]:
                                        b[0] = int(r_start)
                                    if r_end > b[1]:
                                        b[1] = int(r_end)
                    host_submit_us_per_step = [
                        max(0.0, (b[1] - b[0]) / 1e3) if b is not None else 0.0
                        for b in rt_bounds
                    ]
                else:
                    host_submit_us_per_step = [0.0] * len(chosen_brackets)

                memcpys_by_step = _load_memops_by_step(
                    conn, tables, "CUPTI_ACTIVITY_KIND_MEMCPY",
                    "cuda-events", chosen_brackets, None, c_min, c_max,
                )
                memsets_by_step = _load_memops_by_step(
                    conn, tables, "CUPTI_ACTIVITY_KIND_MEMSET",
                    "cuda-events", chosen_brackets, None, c_min, c_max,
                )

        elif selected_mode == "graph-launches":
            if selected_graph_id is None:
                non_audit = [g for g in graphs if not g["has_audit"]]
                pool = non_audit if non_audit else graphs
                selected_graph_id = max(pool, key=lambda g: g["launch_count"])["graph_id"]
            cids = [
                int(r[0])
                for r in conn.execute(
                    "SELECT correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL "
                    "WHERE graphId = ? GROUP BY correlationId ORDER BY MIN(start) ASC",
                    (selected_graph_id,),
                )
            ]
            total_detected_steps = len(cids)
            slice_lo, slice_hi, slice_reason = _select_step_slice(
                total_detected_steps, skip_warmup, step_window, auto_skip_1100=True
            )
            chosen_cids = cids[slice_lo:slice_hi]
            cid_to_step = {cid: i for i, cid in enumerate(chosen_cids)}
            step_kernels = [[] for _ in range(len(chosen_cids))]
            if chosen_cids:
                c_min, c_max = min(chosen_cids), max(chosen_cids)
                rows = conn.execute(
                    base_select
                    + "WHERE k.graphId = ? AND k.correlationId >= ? AND k.correlationId <= ? "
                    + "ORDER BY k.start ASC",
                    (selected_graph_id, c_min, c_max),
                ).fetchall()
                for r in rows:
                    sidx = cid_to_step.get(int(r[3]))
                    if sidx is not None:
                        step_kernels[sidx].append(_row_to_event(r))

                if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
                    rt_dur: Dict[int, float] = {}
                    for cid, r_start, r_end in conn.execute(
                        "SELECT correlationId, start, end FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                        "WHERE correlationId >= ? AND correlationId <= ?",
                        (c_min, c_max),
                    ):
                        if int(cid) in cid_to_step:
                            rt_dur[int(cid)] = max(0.0, (int(r_end) - int(r_start)) / 1e3)
                    host_submit_us_per_step = [rt_dur.get(cid, 0.0) for cid in chosen_cids]
                else:
                    host_submit_us_per_step = [0.0] * len(chosen_cids)

                memcpys_by_step = _load_memops_by_step(
                    conn, tables, "CUPTI_ACTIVITY_KIND_MEMCPY",
                    "graph-launches", None, cid_to_step, c_min, c_max,
                )
                memsets_by_step = _load_memops_by_step(
                    conn, tables, "CUPTI_ACTIVITY_KIND_MEMSET",
                    "graph-launches", None, cid_to_step, c_min, c_max,
                )

        else:
            # Whole-trace aggregation mode.
            rows = conn.execute(base_select + "ORDER BY k.start ASC").fetchall()
            events = [_row_to_event(r) for r in rows]
            step_kernels = [events] if events else []
            total_detected_steps = 1 if events else 0
            slice_lo, slice_hi, slice_reason = 0, total_detected_steps, "all trace kernels"
            if events:
                c_min = min(e["corr_id"] for e in events)
                c_max = max(e["corr_id"] for e in events)
                if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
                    rt = conn.execute(
                        "SELECT MIN(start), MAX(end) FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                        "WHERE correlationId >= ? AND correlationId <= ?",
                        (c_min, c_max),
                    ).fetchone()
                    h_us = max(0.0, (int(rt[1]) - int(rt[0])) / 1e3) if rt and rt[0] is not None else 0.0
                    host_submit_us_per_step = [h_us]
                else:
                    host_submit_us_per_step = [0.0]
                memcpys_by_step = _load_memops_by_step(
                    conn, tables, "CUPTI_ACTIVITY_KIND_MEMCPY",
                    "all", None, None, c_min, c_max,
                )
                memsets_by_step = _load_memops_by_step(
                    conn, tables, "CUPTI_ACTIVITY_KIND_MEMSET",
                    "all", None, None, c_min, c_max,
                )
    finally:
        conn.close()

    # Drop empty steps (e.g. if a bracket was empty) while keeping alignment.
    non_empty_indices = [i for i, ks in enumerate(step_kernels) if ks]
    n_steps_actual = len(non_empty_indices)
    step_divisor = int(steps_override) if (selected_mode == "all" and steps_override) else max(1, n_steps_actual)

    gpu_step_span_us: List[float] = []
    gpu_busy_union_us: List[float] = []
    gpu_kernel_sum_us: List[float] = []
    gpu_gap_us: List[float] = []
    gpu_overlap_us: List[float] = []
    host_submit_us: List[float] = []

    stage_per_step_us: Dict[str, List[float]] = {st: [] for st in CANONICAL_STAGES}
    stage_launches: Dict[str, int] = {st: 0 for st in CANONICAL_STAGES}
    stage_kernel_totals: Dict[str, Dict[str, float]] = {st: defaultdict(float) for st in CANONICAL_STAGES}

    kernel_per_step_us: Dict[Tuple[str, str], List[float]] = {}
    kernel_launch_durs_us: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    kernel_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}

    total_memcpy_us = 0.0
    total_memcpy_count = 0
    total_memcpy_bytes = 0
    total_memset_us = 0.0
    total_memset_count = 0
    total_memset_bytes = 0
    stream_set: set[int] = set()
    used_graph_ids: set[int] = set()

    for step_pos, orig_idx in enumerate(non_empty_indices):
        events = step_kernels[orig_idx]
        refine_step_event_stages(events)

        k_intervals: List[Tuple[int, int]] = []
        all_intervals: List[Tuple[int, int]] = []
        step_stage_sum: Dict[str, float] = defaultdict(float)
        step_kernel_sum: Dict[Tuple[str, str], float] = defaultdict(float)
        k_sum_ns = 0

        for ev in events:
            dur_ns = ev["dur_ns"]
            dur_us = dur_ns / 1e3
            k_sum_ns += dur_ns
            k_intervals.append((ev["start"], ev["end"]))
            all_intervals.append((ev["start"], ev["end"]))
            stream_set.add(ev["stream_id"])
            if ev["graph_id"] is not None:
                used_graph_ids.add(int(ev["graph_id"]))

            stage = ev["stage"]
            label = ev["kernel_label"]
            key = (stage, label)
            step_stage_sum[stage] += dur_us
            stage_launches[stage] += 1
            stage_kernel_totals[stage][label] += dur_us
            step_kernel_sum[key] += dur_us
            kernel_launch_durs_us[key].append(dur_us)

            if key not in kernel_meta:
                grid = ev["grid"]
                block = ev["block"]
                tpb = block[0] * block[1] * block[2]
                tot_smem = ev["static_smem"] + ev["dynamic_smem"]
                occ, limiter = compute_theoretical_occupancy(tpb, ev["regs"], tot_smem, gpu_info)
                kernel_meta[key] = {
                    "stage": stage,
                    "kernel_label": label,
                    "short_name": ev["short_name"],
                    "demangled_name": ev["demangled_name"],
                    "registers_per_thread": ev["regs"],
                    "static_smem_bytes": ev["static_smem"],
                    "dynamic_smem_bytes": ev["dynamic_smem"],
                    "total_smem_bytes": tot_smem,
                    "local_mem_per_thread": ev["local_mem"],
                    "grid": f"{grid[0]}x{grid[1]}x{grid[2]}",
                    "block": f"{block[0]}x{block[1]}x{block[2]}",
                    "threads_per_block": tpb,
                    "theoretical_occupancy_pct": occ,
                    "occupancy_limiter": limiter,
                }

        for m_start, m_end, m_bytes in memcpys_by_step.get(orig_idx, ()):
            all_intervals.append((m_start, m_end))
            total_memcpy_us += max(0, m_end - m_start) / 1e3
            total_memcpy_count += 1
            total_memcpy_bytes += m_bytes

        for m_start, m_end, m_bytes in memsets_by_step.get(orig_idx, ()):
            all_intervals.append((m_start, m_end))
            total_memset_us += max(0, m_end - m_start) / 1e3
            total_memset_count += 1
            total_memset_bytes += m_bytes

        span_us = (max(e for _, e in all_intervals) - min(s for s, _ in all_intervals)) / 1e3
        busy_us = merge_interval_union_ns(all_intervals) / 1e3
        k_busy_us = merge_interval_union_ns(k_intervals) / 1e3
        k_sum_us = k_sum_ns / 1e3

        gpu_step_span_us.append(span_us)
        gpu_busy_union_us.append(busy_us)
        gpu_kernel_sum_us.append(k_sum_us)
        gpu_gap_us.append(max(0.0, span_us - busy_us))
        gpu_overlap_us.append(max(0.0, k_sum_us - k_busy_us))
        host_submit_us.append(host_submit_us_per_step[orig_idx] if orig_idx < len(host_submit_us_per_step) else 0.0)

        for st in CANONICAL_STAGES:
            stage_per_step_us[st].append(step_stage_sum.get(st, 0.0))

        # Keep dense per-step vectors for every seen kernel (0.0 on steps where absent).
        for key in step_kernel_sum:
            if key not in kernel_per_step_us:
                kernel_per_step_us[key] = [0.0] * step_pos
        for key, series in kernel_per_step_us.items():
            series.append(step_kernel_sum.get(key, 0.0))

    total_kernel_sum_us = sum(gpu_kernel_sum_us)
    mean_step_span_us = (sum(gpu_step_span_us) / step_divisor) if gpu_step_span_us else 0.0
    mean_busy_union_us = (sum(gpu_busy_union_us) / step_divisor) if gpu_busy_union_us else 0.0
    mean_kernel_sum_us = (total_kernel_sum_us / step_divisor) if gpu_kernel_sum_us else 0.0

    stages_out: List[Dict[str, Any]] = []
    for st in CANONICAL_STAGES:
        series = stage_per_step_us[st]
        tot_us = sum(series)
        per_step_us = tot_us / step_divisor
        dist = summarize_distribution(series)
        top_k = sorted(stage_kernel_totals[st].items(), key=lambda kv: kv[1], reverse=True)
        stages_out.append({
            "stage": st,
            "total_ms": round(tot_us / 1e3, 4),
            "per_step_us": round(per_step_us, 3),
            "median_us": round(dist["median"] / (step_divisor if selected_mode == "all" and steps_override else 1), 3),
            "p95_us": round(dist["p95"] / (step_divisor if selected_mode == "all" and steps_override else 1), 3),
            "min_us": round(dist["min"] / (step_divisor if selected_mode == "all" and steps_override else 1), 3),
            "max_us": round(dist["max"] / (step_divisor if selected_mode == "all" and steps_override else 1), 3),
            "pct_of_kernel_sum": round((100.0 * tot_us / total_kernel_sum_us) if total_kernel_sum_us > 0 else 0.0, 2),
            "pct_of_gpu_step": round((100.0 * per_step_us / mean_step_span_us) if mean_step_span_us > 0 else 0.0, 2),
            "launch_count": stage_launches[st],
            "launches_per_step": round(stage_launches[st] / step_divisor, 2),
            "top_kernels": [
                {
                    "kernel_label": lbl,
                    "per_step_us": round(kus / step_divisor, 3),
                    "pct_of_stage": round((100.0 * kus / tot_us) if tot_us > 0 else 0.0, 1),
                }
                for lbl, kus in top_k[:5]
            ],
        })

    kernels_out: List[Dict[str, Any]] = []
    unclassified_out: List[Dict[str, Any]] = []
    for key, series in kernel_per_step_us.items():
        tot_us = sum(series)
        per_step_us = tot_us / step_divisor
        step_dist = summarize_distribution(series)
        launch_durs = kernel_launch_durs_us[key]
        launch_dist = summarize_distribution(launch_durs)
        meta = kernel_meta[key]
        scale = step_divisor if (selected_mode == "all" and steps_override) else 1
        entry = {
            **meta,
            "total_ms": round(tot_us / 1e3, 4),
            "per_step_us": round(per_step_us, 3),
            "median_us": round(step_dist["median"] / scale, 3),
            "p95_us": round(step_dist["p95"] / scale, 3),
            "min_us": round(step_dist["min"] / scale, 3),
            "max_us": round(step_dist["max"] / scale, 3),
            "avg_launch_us": round(launch_dist["mean"], 3),
            "launch_p50_us": round(launch_dist["median"], 3),
            "launch_p95_us": round(launch_dist["p95"], 3),
            "launch_max_us": round(launch_dist["max"], 3),
            "pct_of_kernel_sum": round((100.0 * tot_us / total_kernel_sum_us) if total_kernel_sum_us > 0 else 0.0, 2),
            "pct_of_gpu_step": round((100.0 * per_step_us / mean_step_span_us) if mean_step_span_us > 0 else 0.0, 2),
            "launch_count": len(launch_durs),
            "launches_per_step": round(len(launch_durs) / step_divisor, 2),
        }
        kernels_out.append(entry)
        if meta["stage"] == STAGE_UNCLASSIFIED:
            unclassified_out.append({
                "short_name": meta["short_name"],
                "demangled_name": meta["demangled_name"],
                "launch_count": len(launch_durs),
                "total_ms": entry["total_ms"],
                "per_step_us": entry["per_step_us"],
            })

    kernels_out.sort(key=lambda item: item["total_ms"], reverse=True)
    unclassified_out.sort(key=lambda item: item["total_ms"], reverse=True)

    execution_kind = "graph" if used_graph_ids else "eager"
    return {
        "schema_version": 1,
        "source_sqlite": str(path),
        "gpu": gpu_info,
        "execution_kind": execution_kind,
        "graphs_in_trace": graphs,
        "window": {
            "mode": selected_mode,
            "graph_id": selected_graph_id,
            "total_detected_steps": total_detected_steps,
            "slice_start": slice_lo,
            "slice_end": slice_hi,
            "step_count": step_divisor,
            "reason": slice_reason,
            "active_streams": len(stream_set),
        },
        "summary": {
            "total_kernel_launches": sum(stage_launches.values()),
            "launches_per_step": round(sum(stage_launches.values()) / step_divisor, 2),
            "total_kernel_ms": round(total_kernel_sum_us / 1e3, 4),
            "gpu_step_span_us": {k: round(v, 3) for k, v in summarize_distribution(gpu_step_span_us).items()},
            "gpu_busy_union_us": {k: round(v, 3) for k, v in summarize_distribution(gpu_busy_union_us).items()},
            "gpu_kernel_sum_us": {k: round(v, 3) for k, v in summarize_distribution(gpu_kernel_sum_us).items()},
            "gpu_gap_us": {k: round(v, 3) for k, v in summarize_distribution(gpu_gap_us).items()},
            "gpu_overlap_us": {k: round(v, 3) for k, v in summarize_distribution(gpu_overlap_us).items()},
            "concurrency_ratio": round(
                (mean_kernel_sum_us / mean_busy_union_us) if mean_busy_union_us > 0 else 1.0, 3
            ),
            "host_submission_us": {k: round(v, 3) for k, v in summarize_distribution(host_submit_us).items()},
            "memcpy": {
                "count": total_memcpy_count,
                "total_us": round(total_memcpy_us, 3),
                "per_step_us": round(total_memcpy_us / step_divisor, 3),
                "total_bytes": total_memcpy_bytes,
            },
            "memset": {
                "count": total_memset_count,
                "total_us": round(total_memset_us, 3),
                "per_step_us": round(total_memset_us / step_divisor, 3),
                "total_bytes": total_memset_bytes,
            },
            "unclassified_kernel_count": len(unclassified_out),
            "unclassified_pct": round(
                next((s["pct_of_kernel_sum"] for s in stages_out if s["stage"] == STAGE_UNCLASSIFIED), 0.0),
                2,
            ),
        },
        "stages": stages_out,
        "kernels": kernels_out,
        "unclassified_kernels": unclassified_out,
    }
