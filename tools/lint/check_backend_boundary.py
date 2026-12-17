#!/usr/bin/env python3
"""Enforce zero new CUDA backend header leaks outside src/phi/backend_cuda/ and tests/."""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOT = REPO_ROOT / "src"
ALLOWED_PREFIX = "src/phi/backend_cuda/"
SOURCE_SUFFIXES = {".h", ".hpp", ".hh", ".c", ".cc", ".cpp", ".cu", ".cuh", ".inc"}

LEAK_PATTERNS = (
    ("cuda_runtime_include", re.compile(r'^\s*#\s*include\s*[<"]cuda_runtime')),
    ("backend_cuda_include", re.compile(r'^\s*#\s*include\s*[<"]phi/backend_cuda')),
)

# Tracked legacy files outside src/phi/backend_cuda/ pending backend relocation.
TRACKED_BASELINE: dict[str, str] = {
    "src/c_abi/cuda_interop.cpp": "C ABI CUDA stream/event interop wrapper",
    "src/c_abi/device.cpp": "C ABI CUDA device selection wrapper",
    "src/c_abi/error.cpp": "C ABI CUDA error-code translation",
    "src/c_abi/noise.cpp": "C ABI domain randomization host upload path",
    "src/codegen/generated/featherstone_contact_adjoint.cuh": "Generated test-only adjoint kernel header",
    "src/codegen/generated/maximal_contact_adjoint.cuh": "Generated test-only adjoint kernel header",
    "src/codegen/generated/maximal_drive_adjoint.cuh": "Generated test-only adjoint kernel header",
    "src/codegen/generated/maximal_joint_adjoint.cuh": "Generated test-only adjoint kernel header",
    "src/collision/broadphase_lbvh.cu": "GPU LBVH broadphase pending backend relocation",
    "src/collision/broadphase_lbvh.hpp": "GPU LBVH broadphase header pending backend relocation",
    "src/collision/candidate_pair.cu": "Test-only GPU candidate-pair stream",
    "src/collision/candidate_pair.hpp": "Test-only GPU candidate-pair header",
    "src/collision/cross_system_query.cu": "Test-only GPU cross-system query",
    "src/collision/cross_system_query.hpp": "Test-only GPU cross-system query header",
    "src/collision/gpu/broadphase.cu": "Test-only GPU SAP broadphase oracle",
    "src/collision/gpu/broadphase.cuh": "Test-only GPU SAP broadphase oracle header",
    "src/collision/lbvh_batched.cuh": "Batched GPU LBVH header pending backend relocation",
    "src/collision/lbvh_node.cuh": "GPU LBVH node header pending backend relocation",
    "src/collision/lbvh_refit.cu": "GPU LBVH refit pending backend relocation",
    "src/collision/lbvh_refit.cuh": "GPU LBVH refit header pending backend relocation",
    "src/collision/lbvh_traversal.cuh": "GPU LBVH traversal header pending backend relocation",
    "src/collision/morton_codes.cuh": "GPU Morton code header pending backend relocation",
    "src/collision/particle_candidate_pairs.cu": "Test-only GPU particle candidate pairs",
    "src/collision/particle_candidate_pairs.hpp": "Test-only GPU particle candidate pairs header",
    "src/collision/particle_grid_traversal.cuh": "Test-only GPU particle grid traversal header",
    "src/collision/particle_uniform_grid.cu": "Test-only GPU particle uniform grid",
    "src/collision/particle_uniform_grid.hpp": "Test-only GPU particle uniform grid header",
    "src/collision/rigid_candidate_pairs.cu": "Test-only GPU rigid candidate pairs",
    "src/collision/rigid_candidate_pairs.hpp": "Test-only GPU rigid candidate pairs header",
    "src/core/perf/timing.hpp": "CUDA event timing helper",
    "src/include/nuka/nuka.hpp": "Public C++ wrapper stream interop overload",
    "src/runtime/app/viewer/pose_scatter.cu": "Editor CUDA pose scatter kernel",
    "src/runtime/inference/gpu_policy.cu": "Device-resident MLP policy inference kernel",
    "src/sensor/noise/n1_gaussian.cu": "Sensor Gaussian noise CUDA kernel",
    "src/sensor/noise/n1_gaussian.hpp": "Sensor Gaussian noise header",
    "src/sensor/noise/n1_poisson.cu": "Sensor Poisson noise CUDA kernel",
    "src/sensor/noise/n1_poisson.hpp": "Sensor Poisson noise header",
}


@dataclasses.dataclass(frozen=True)
class Leak:
    path: str
    line: int
    rule: str
    text: str


def _relative_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT).as_posix()


def _iter_targets(selected_files: list[str] | None) -> list[Path]:
    if selected_files is not None:
        targets: list[Path] = []
        for raw in selected_files:
            candidate = (REPO_ROOT / raw).resolve()
            if not candidate.is_file():
                continue
            rel = _relative_posix(candidate)
            if rel.startswith("src/") and not rel.startswith(ALLOWED_PREFIX):
                if candidate.suffix in SOURCE_SUFFIXES:
                    targets.append(candidate)
        return sorted(set(targets))

    targets = []
    for path in SCAN_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        rel = _relative_posix(path)
        if rel.startswith(ALLOWED_PREFIX):
            continue
        targets.append(path)
    return sorted(targets)


def _scan_file(path: Path) -> list[Leak]:
    rel = _relative_posix(path)
    leaks: list[Leak] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line_no, line in enumerate(lines, start=1):
        for rule, regex in LEAK_PATTERNS:
            if regex.search(line):
                leaks.append(Leak(path=rel, line=line_no, rule=rule, text=line.strip()))
    return leaks


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs="+", help="scan only these repository-relative files")
    parser.add_argument(
        "--check-stale",
        action="store_true",
        help="also fail if a tracked baseline entry no longer leaks or no longer exists",
    )
    args = parser.parse_args(argv)

    leaks_by_file: dict[str, list[Leak]] = {}
    for target in _iter_targets(args.files):
        found = _scan_file(target)
        if found:
            leaks_by_file[_relative_posix(target)] = found

    errors = 0
    for rel, found in sorted(leaks_by_file.items()):
        if rel in TRACKED_BASELINE:
            continue
        for leak in found:
            print(
                f"{leak.path}:{leak.line}: error: [backend_boundary/{leak.rule}] "
                f"CUDA backend header outside {ALLOWED_PREFIX}: {leak.text}"
            )
            errors += 1

    if args.check_stale and args.files is None:
        for rel in sorted(TRACKED_BASELINE):
            if rel not in leaks_by_file:
                print(
                    f"tools/lint/check_backend_boundary.py:1: error: [backend_boundary/stale_baseline] "
                    f"tracked entry no longer leaks and can be removed: {rel}"
                )
                errors += 1

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
