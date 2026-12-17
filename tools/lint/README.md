# Physics-Smell and Backend-Boundary Lint

`tools/lint/physics_smell.py` enforces CUDA determinism and ABI guardrails,
and `tools/lint/check_backend_boundary.py` prevents new CUDA header leaks
outside `src/phi/backend_cuda/`.

## What It Blocks

The pattern set lives in `tools/lint/banned_patterns.yaml`:

- `float_atomic_add`: `atomicAdd` in CUDA physics and backend paths.
- `hot_path_cuda_malloc`: `cudaMalloc` or `cudaMallocAsync` inside per-step kernels.
- `shared_mem_cross_row_class`: shared-memory dispatches spanning multiple row classes.
- `exception_across_c_abi`: `throw` in C ABI implementation files.
- `stl_in_public_header`: STL containers or strings in public core wrapper headers
  (`src/include/nuka/editor/plugin.hpp` is excluded as an in-TU C++ wrapper over the C plugin ABI).
- `generated_do_not_edit_header`: generated codegen outputs under
  `src/codegen/generated/` must start with `// GENERATED — DO NOT EDIT`.
- `backend_boundary`: `check_backend_boundary.py` blocks untracked `#include <cuda_runtime...>`
  and `#include "phi/backend_cuda..."` outside `src/phi/backend_cuda/` and `tests/`.

## Usage

```bash
python3 tools/lint/physics_smell.py
python3 tools/lint/physics_smell.py --pattern float_atomic_add
python3 tools/lint/check_backend_boundary.py
python3 tools/lint/check_backend_boundary.py --check-stale
```

Violations print in compiler style:

```text
src/runtime/gpu/foo.cu:42: error: [float_atomic_add] atomicAdd on float/double breaks D1 strong determinism
```

Exit code is `0` when clean and `1` when any non-allowlisted violation is found.

## Allowlist

`tools/lint/allowlist.yaml` is only for documented migration debt or validation
code paths. Every entry must include:

- `path`
- `pattern`
- `line` or `match`
- `reason`

Do not use the allowlist to land new physics code. If a rule is too broad,
tighten the scope or regex and document the change in this README.
