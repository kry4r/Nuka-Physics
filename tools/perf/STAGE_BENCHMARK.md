# Nuka-Physics Per-Stage Benchmark & Profiling Tool

`tools/perf/nuka_stage_bench.py` captures per-stage GPU completion times, host submission overhead, multi-stream overlap, launch occupancy metadata, multi-process throughput, memory cost, physics acceptance residuals, and N-process D1 hash equality across the Nuka-Physics pipeline.

## Quick Start

### 1. Offline SQLite Trace Analysis (No GPU Required)

Parse existing Nsight Systems `.sqlite` captures directly with Python `sqlite3` (both CUDA Graph and Eager traces):

```bash
python3 tools/perf/nuka_stage_bench.py \
  --from-sqlite .nuka-runs/nsys/go2_4096.sqlite .nuka-runs/nsys/rcf_e1.sqlite \
  --top-kernels 20 \
  --json-out .nuka-runs/stage_bench/offline.json \
  --md-out .nuka-runs/stage_bench/offline.md
```

Inspect a specific CUDA graph or step slice:

```bash
# Inspect quality-replay graph (with EnergyLedger / ContactAudit):
python3 tools/perf/nuka_stage_bench.py --from-sqlite .nuka-runs/nsys/rcf_e1.sqlite --graph-id 5

# Custom step slice:
python3 tools/perf/nuka_stage_bench.py --from-sqlite trace.sqlite --window-mode graph-launches --skip-warmup 50
python3 tools/perf/nuka_stage_bench.py --from-sqlite trace.sqlite --step-window 100:600
```

Parse eager `NUKA_STEP_TIMING=1` logs offline:

```bash
python3 tools/perf/nuka_stage_bench.py --from-step-timing .nuka-runs/baseline/rrmc_e1_steptiming.log
```

### 2. Live Capture Modes

#### `nsys` Mode (CUDA Graph & Eager Per-Stage GPU Profile)

Launches `nsys profile --trace=cuda --cuda-graph-trace=node --cuda-event-trace=true --export=sqlite` and parses the generated `.sqlite` directly:

```bash
python3 tools/perf/nuka_stage_bench.py \
  --mode nsys \
  --workloads go2_4096 rcf_e1 \
  --json-out .nuka-runs/stage_bench/latest_nsys.json
```

Profile any custom binary or scene command:

```bash
python3 tools/perf/nuka_stage_bench.py \
  --mode nsys \
  --label custom_eager \
  --cmd "./build-cuda128/src/nuka_pipeline_benchmark --scene robot-cloth-fluid --envs 16 --warmup 20 --steps 30 --execution eager"
```

#### `bench` Mode (Multi-Process Uncontended Throughput, Physics & D1 Check)

Runs `N` independent processes (default `--procs 5`) and aggregates median/IQR/range `batch_step_ms`, speedup vs frozen baselines, VRAM/scratch MiB, solver residuals (`viol`, `max_r`), contact work/law checks, and strict cross-process D1 hash equality:

```bash
python3 tools/perf/nuka_stage_bench.py \
  --mode bench \
  --workloads all \
  --procs 5 \
  --json-out .nuka-runs/stage_bench/bench_5proc.json
```

#### `full` Mode (Combined Multi-Process Bench + `nsys` Stage Profile)

```bash
python3 tools/perf/nuka_stage_bench.py \
  --mode full \
  --workloads go2_4096 rcf_e1 rcf_e16 rcf_e256 rrmc_exp rrmc_imp \
  --procs 5 \
  --json-out .nuka-runs/stage_bench/full.json \
  --md-out .nuka-runs/stage_bench/full.md
```

#### `step-timing` Mode (Lightweight Eager Per-Op Timing Without `nsys`)

Runs with `NUKA_STEP_TIMING=1` in eager mode and aggregates per-`NkOp` CUDA event timings into the canonical stage taxonomy:

```bash
python3 tools/perf/nuka_stage_bench.py --mode step-timing --workloads rcf_e1
```

#### Dry-Run Planning

Print exact commands without executing GPU workloads:

```bash
python3 tools/perf/nuka_stage_bench.py --mode full --workloads all --dry-run
```

### 3. Regression Diff & Gating (`--compare`)

Compare a candidate run (either live or `--from-sqlite`) against any saved baseline JSON report:

```bash
python3 tools/perf/nuka_stage_bench.py \
  --from-sqlite candidate_go2.sqlite \
  --compare .nuka-runs/stage_bench/baseline_go2.json \
  --regress-pct 5.0 \
  --min-delta-us 5.0 \
  --fail-on-regress
```

A stage or benchmark median is flagged as a regression when it increases by more than `--regress-pct` AND exceeds the `--min-delta-us` noise floor, or when D1 bit-equality / physics violation checks regress.

## Canonical Pipeline Stage Taxonomy

Defined in `tools/perf/stage_catalog.py`. Every kernel maps to one canonical stage using C++ demangled namespace/functor inspection, exact kernel names, and adjacent same-stream CUB pairing. Any unknown kernel is isolated under `Other / Unclassified` and printed with its exact `shortName` and `demangledName`.

| Stage | Representative Kernels / Ops |
|---|---|
| `Control & Drives` | `ApplyAffineDrive`, `ApplyDynamicsDrive`, `ProjectGravityCompensation`, `ReadoutDrives` |
| `Kinematics & Dynamics` | `UpdateWorldLinkPoses` (`FkWorldPoses`), `FkLinkVelocities`, `ArticulationDynamics`, `BodyIntegrateVelocity`, `SyncLinkBodyPose`, `SyncProxyCollidablePose`, `MimicReduce` |
| `Broadphase` | `BuildAabbs`, `EnvAllPairs`, `BeginPairQuery`, LBVH (`EnvMorton`, `EnvInitNodes`, `EnvBuildInternal`, `EnvPropagate`), radix sort |
| `Narrowphase & OGC` | `PairDrivenNarrowphase`, `NarrowphaseSdf`, `NarrowphaseHeightfield`, `NarrowphaseBodyParticle`, `Ogc*`, `RefitParticleSurfaces`, `RebuildContactCache`, `LocalContactWarmStart`, `contact_cache::*`, `ogc_order::*` |
| `Row Assembly` | `ClearPairDrivenRows`, `InitializeWarpRanges`, `EmitPairDrivenRows`, `EmitJointRows`, `ComputeContactChainJacobian`, `PrepareContactRows`, `PackQdotFlatMulti` |
| `MPM Transfers & Grid` | `Mpm*` (P2G, G2P, grid prepare/finalize, F update, stress rows), `mpm_contact::*` |
| `VBD / Cloth Prep` | `ClothPredict`, `ClothResponse`, `ClothFinalize`, `ClothAero*`, `CacheMembraneStart`, `MarkContactRestart`, `ParticlePredict`, `ParticleProjectionVelocity`, `ParticleContactDelta` |
| `Unified Solver — Prepare` | `CountTerms`, `FillTerms`, `Canonicalize`, `InitializePoints`, `InitializeDense`, `CompactOwners`, `WordSpansKernel`, solver CUB select/scan |
| `Unified Solver — Solve (Vel & Pos)` | `NewtonResident`, `NewtonPCG<NT,MinBlocks,mode> [vel|pos]`, `PositionHeads` |
| `Unified Solver — Commit & Readout` | `CommitPoints`, `CommitDense`, `ReadoutOffsets`, `ReadoutRows`, `MeasureRows`, `MeasureWorstRows`, `MeasureVertices`, `WriteBlockJointLimitImpulses`, `MapRowContacts`, `Telemetry*` |
| `Integration` | `IntegratePositionArticulation`, `BodyIntegratePosition`, `ClearGyroStatus`, `ParticleFinalize` |
| `Diagnostics / Ledger / Sensors` | `EnergyLedger*`, `EnergyLinkFrames`, `EnergyDampingSplit`, `PhysicsStageMetrics`, `ContactAudit`, `ContactForce`, `LinkContactWrench`, `contact_index::*`, `Sensor*`, `Render*` |
| `Other / Unclassified` | Catch-all for newly added kernels (printed explicitly for catalog updates) |

## Understanding Step Metrics

- **Step Window Detection (`--window-mode auto`)**:
  - `cuda-events`: Uses `CUPTI_ACTIVITY_KIND_CUDA_EVENT` pairs recorded around each timed step by `nuka_pipeline_benchmark` (excluding fixture setup, graph capture, warmup, and untimed quality replay).
  - `graph-launches`: Groups kernels per `cudaGraphLaunch` correlation ID on the primary non-audit CUDA graph; skips the first 100 warmup launches automatically for 1,100-launch Go2 runs (override via `--skip-warmup` or `--step-window`).
- **GPU Step Span**: `max(end) - min(start)` across all GPU work in a step (matches CUDA-event completion time).
- **GPU Busy Union**: Exact merged interval union across streams (de-overlapped GPU active time).
- **Inter-Kernel Gap**: `GPU Step Span - GPU Busy Union` (launch/scheduling latency between kernels).
- **Multi-Stream Overlap**: `GPU Kernel Sum - Kernel Busy Union` (work hidden by concurrent CUDA graph lanes).
- **Host Submission**: `CUPTI_ACTIVITY_KIND_RUNTIME` CPU span per step (exposes eager launch overhead or async graph queue backpressure).
- **Occupancy (`Occ% (Lim)`)**: Theoretical SM warp occupancy from `TARGET_INFO_GPU` limits, registers/thread, block size, and static+dynamic shared memory, annotated with the binding hardware limiter (`regs`, `smem`, `blocks`, or `warps`).

## Workload Presets

| Preset | Binary & Scene | Execution | Frozen Baseline (ms) | 3x Target (ms) |
|---|---|---|---:|---:|
| `go2_4096` | `nuka_perf_test --gtest_filter=Go2_4096env_StepTime.*` | `graph` | 6.606 | 2.202 |
| `rcf_e1` | `robot-cloth-fluid` (`e=1`, `w=50`, `s=100`, `v=48`) | `graph` | 19.610 | 6.537 |
| `rcf_e16` | `robot-cloth-fluid` (`e=16`, `w=50`, `s=100`, `v=48`) | `graph` | 36.620 | 12.207 |
| `rcf_e256` | `robot-cloth-fluid` (`e=256`, `w=0`, `s=30`, `v=48`) | `graph` | 374.000 | 124.667 |
| `rrmc_exp` | `robot-rigid-mpm-cloth` (`e=1`, `w=0`, `s=30`, `v=48`) | `graph` | 516.020 | 172.007 |
| `rrmc_imp` | `robot-rigid-mpm-cloth` (`e=1`, implicit MPM, `w=0`, `s=30`, `v=48`) | `eager` | 1245.130 | 415.043 |

## Running Tests

```bash
python3 -m unittest -v tools/perf/test_stage_bench.py
```
