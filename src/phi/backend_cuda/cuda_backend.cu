// CUDA dispatch and graph replay share the backend execution stream.
// Graph capture maps physical resource dependencies to owned streams.

#include "nk/solve/nk_row.hpp"
#include "phi/backend_cuda/cuda_internal.cuh"
#include "phi/op_access.hpp"
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/solver/solver_iface.cuh"

#include <cstdio>
#include <cstdlib>
#include <new>
#include <exception>
#include <vector>

namespace nuka::phi {

// NUKA_STEP_TIMING: env-gated per-op GPU-time breakdown, off by default.
// Brackets each dispatched op with CUDA events; a warmup gate skips the transient.
namespace {
const char* NkOpName(int op) {
    switch (static_cast<NkOp>(op)) {
        case NkOp::ApplyDrives: return "ApplyDrives";
        case NkOp::ApplyDynamicsDrives: return "ApplyDynamicsDrives";
        case NkOp::ReadoutDrives: return "ReadoutDrives";
        case NkOp::RefitParticleSurfaces: return "RefitParticleSurfaces";
        case NkOp::ArticulationDynamics: return "ArticulationDynamics";
        case NkOp::ArticulationDamping: return "ArticulationDamping";
        case NkOp::IntegrateVelocity: return "IntegrateVelocity";
        case NkOp::FkWorldPoses: return "FkWorldPoses";
        case NkOp::IntegratePosition: return "IntegratePosition";
        case NkOp::BuildAabbs: return "BuildAabbs";
        case NkOp::LbvhBuild: return "LbvhBuild";
        case NkOp::LbvhQueryPairs: return "LbvhQueryPairs";
        case NkOp::NarrowphasePrimitives: return "NarrowphasePrimitives";
        case NkOp::NarrowphaseSdf: return "NarrowphaseSdf";
        case NkOp::AssembleRows: return "AssembleRows";
        case NkOp::BlockDescentSolve: return "BlockDescentSolve";
        case NkOp::ParticleAeroDrag: return "ParticleAeroDrag";
        case NkOp::ParticlePredict: return "ParticlePredict";
        case NkOp::ParticleFinalize: return "ParticleFinalize";
        case NkOp::MpmPredict: return "MpmPredict";
        case NkOp::MpmExchange: return "MpmExchange";
        case NkOp::MpmCommit: return "MpmCommit";
        case NkOp::ReadoutContactWrench: return "ReadoutContactWrench";
        case NkOp::ExportObs: return "ExportObs";
        case NkOp::SampleObservation: return "SampleObservation";
        case NkOp::ResetObservation: return "ResetObservation";
        case NkOp::ReadoutMotion: return "ReadoutMotion";
        case NkOp::SampleStateSensor: return "SampleStateSensor";
        case NkOp::ReadoutSensorWrenches: return "ReadoutSensorWrenches";
        case NkOp::ReadoutContactRegion: return "ReadoutContactRegion";
        case NkOp::AdvanceSensorTime: return "AdvanceSensorTime";
        case NkOp::ResetEnvs: return "ResetEnvs";
        case NkOp::SnapshotState: return "SnapshotState";
        case NkOp::RestoreState: return "RestoreState";
        case NkOp::RandomizeMaterialBuckets: return "RandomizeMaterialBuckets";
        case NkOp::RandomizeBodyParams: return "RandomizeBodyParams";
        case NkOp::SyncLinkBodyPose: return "SyncLinkBodyPose";
        case NkOp::NarrowphaseBodyParticle: return "NarrowphaseBodyParticle";
        case NkOp::NarrowphaseHeightfield: return "NarrowphaseHeightfield";
        case NkOp::ContactWarmStart: return "ContactWarmStart";
        case NkOp::SnapshotStepVelocity: return "SnapshotStepVelocity";
        case NkOp::ParticleProjectionVelocity: return "ParticleProjectionVelocity";
        case NkOp::ParticleContactDelta: return "ParticleContactDelta";
        case NkOp::AccumulateStep: return "AccumulateStep";
        case NkOp::FkLinkVelocities: return "FkLinkVelocities";
        case NkOp::ClothPredict: return "ClothPredict";
        case NkOp::ClothFinalize: return "ClothFinalize";
        case NkOp::OgcDetect: return "OgcDetect";
        case NkOp::ReadoutEnergyLedger: return "ReadoutEnergyLedger";
        case NkOp::ReadoutContactAudit: return "ReadoutContactAudit";
        case NkOp::MimicReduce: return "MimicReduce";
        case NkOp::RecordTelemetry: return "RecordTelemetry";
        case NkOp::ApplyDomainRandomization: return "ApplyDomainRandomization";
        case NkOp::BroadcastLinkParam: return "BroadcastLinkParam";
        default: return "op";
    }
}
struct OpProfiler {
    static constexpr int kN = static_cast<int>(NkOp::Count);
    double ms[kN] = {0.0};
    unsigned long long calls[kN] = {0};
    cudaEvent_t a = nullptr, b = nullptr;
    bool seen[kN] = {false};
    long step = 0, warmup = 200;
    bool on = false, init = false;
    static OpProfiler& Get() { static OpProfiler p; return p; }
    void Ensure() {
        if (init) return;
        init = true;
        const char* e = std::getenv("NUKA_STEP_TIMING");
        on = (e != nullptr && e[0] != '0');
        const char* w = std::getenv("NUKA_STEP_TIMING_WARMUP");
        if (w != nullptr) warmup = std::atol(w);
        if (on) {
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            std::atexit(&OpProfiler::Dump);
        }
    }
    static void Dump() {
        OpProfiler& p = Get();
        double tot = 0.0;
        unsigned long long calls = 0;
        for (int i = 0; i < kN; ++i) { tot += p.ms[i]; calls += p.calls[i]; }
        if (calls == 0) return;
        std::printf("\n[NUKA_STEP_TIMING] per-op GPU ms (calls=%llu, warmup_groups=%ld)\n",
                    calls, p.warmup);
        std::printf("  %-24s %10s %12s %8s %12s\n", "op", "ms/call", "total_ms", "%%", "calls");
        for (int i = 0; i < kN; ++i) {
            if (p.calls[i] == 0) continue;
            const double per = p.ms[i] / static_cast<double>(p.calls[i]);
            std::printf("  %-24s %10.3f %12.2f %7.1f%% %12llu\n", NkOpName(i), per, p.ms[i],
                        tot > 0.0 ? 100.0 * p.ms[i] / tot : 0.0, p.calls[i]);
        }
        std::printf("  %-24s %10s %12.2f\n", "TOTAL", "", tot);
        std::fflush(stdout);
    }
};
}  // namespace

// ---------------------------------------------------------------------------
// Concrete Plan / Event.
// ---------------------------------------------------------------------------
struct CudaPlan {
    cudaGraph_t     graph;
    cudaGraphExec_t exec;
    PlanMetrics metrics{};
    bool allows_child_graph = false;
    cudaGraph_t repeated_graph = nullptr;
    cudaGraphExec_t repeated_exec = nullptr;
    uint32_t repetitions = 0u;
};

struct CudaEvent {
    cudaEvent_t event;
};

constexpr uint32_t capture_lanes = 4u;

struct CaptureBackend : CudaBackend {
    std::array<cudaStream_t, capture_lanes - 2u> extra{};
    cudaEvent_t ext_sync_event = nullptr;

    cudaError_t CreateBranches() {
        for (auto& stream : extra) {
            const auto result = cudaStreamCreate(&stream);
            if (result != cudaSuccess) return result;
        }
        return cudaEventCreateWithFlags(&ext_sync_event, cudaEventDisableTiming);
    }

    ~CaptureBackend() {
        if (ext_sync_event) cudaEventDestroy(ext_sync_event);
        for (auto stream : extra) if (stream) cudaStreamDestroy(stream);
    }
};

struct CaptureEvents {
    cudaEvent_t fork{};
    std::array<cudaEvent_t, capture_lanes - 1u> join{};
    std::vector<cudaEvent_t> completed;

    explicit CaptureEvents(int count) : completed(count) {}

    cudaError_t Create() {
        auto result = cudaEventCreateWithFlags(&fork, cudaEventDisableTiming);
        for (auto& event : join)
            if (result == cudaSuccess) result = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
        for (auto& event : completed)
            if (result == cudaSuccess) result = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
        return result;
    }

    ~CaptureEvents() {
        for (auto event : completed) if (event) cudaEventDestroy(event);
        for (auto event : join) if (event) cudaEventDestroy(event);
        if (fork) cudaEventDestroy(fork);
    }
};

namespace {

CudaBackend* AsBackend(Backend* b) { return reinterpret_cast<CudaBackend*>(b); }
CudaPlan*    AsPlan(Plan* p)       { return reinterpret_cast<CudaPlan*>(p); }
CudaEvent*   AsEvent(Event* e)     { return reinterpret_cast<CudaEvent*>(e); }

// --- Backend vtable ------------------------------------------------------

const char* BackendGetName(Backend*) { return "cuda"; }

void BackendFreeImpl(Backend* b) {
    CudaBackend* cb = AsBackend(b);
    if (cb == nullptr) {
        return;
    }
    if (cb->capture != nullptr) { (void)cudaStreamDestroy(cb->capture); }
    (void)cudaStreamDestroy(cb->capture_branch);
    if (cb->owns_main)          { (void)cudaStreamDestroy(cb->main); }
    delete static_cast<CaptureBackend*>(cb);
}

// Dispatch a single op onto an explicit stream (shared by dispatch + capture).
Status DispatchOn(const ModelView& model, const DataView& data,
                  const OpCall& call, cudaStream_t stream, bool programmatic_launch) {
    OpFn fn = GetCudaOp(call.op);
    if (fn == nullptr) {
        return Status::Unsupported;
    }
    CudaLaunchScope scope(programmatic_launch);
    return fn(model, data, call.params, stream);
}

Status BackendDispatchImpl(Backend* b, const ModelView& model,
                           const DataView& data, const OpCall& call) {
    CudaBackend* cb = AsBackend(b);
    // Pin the active device to the backend's device (the ported thrust grid /
    // LBVH sorts run on the default device via thrust::cuda::par.on(stream) —
    // they REQUIRE the current device to match the stream's device, which a
    // caller thread may not have set).
    const auto selected = cudaSetDevice(cb->device_id);
    if (selected != cudaSuccess) return CudaStatus(selected);
    OpProfiler& prof = OpProfiler::Get();
    prof.Ensure();
    if (!prof.on) {
        return DispatchOn(model, data, call, cb->main, cb->programmatic_launch);
    }
    const int oid = static_cast<int>(call.op);
    // Repeated op ids define warmup groups, not physical steps or solver intervals.
    if (oid >= 0 && oid < OpProfiler::kN) {
        if (prof.seen[oid]) {
            ++prof.step;
            for (int i = 0; i < OpProfiler::kN; ++i) prof.seen[i] = false;
        }
        prof.seen[oid] = true;
    }
    const bool acc = (prof.step > prof.warmup) && oid >= 0 && oid < OpProfiler::kN;
    if (acc) cudaEventRecord(prof.a, cb->main);
    const Status s = DispatchOn(model, data, call, cb->main, cb->programmatic_launch);
    if (acc) {
        cudaEventRecord(prof.b, cb->main);
        cudaEventSynchronize(prof.b);
        float el = 0.0f;
        cudaEventElapsedTime(&el, prof.a, prof.b);
        prof.ms[oid] += static_cast<double>(el);
        prof.calls[oid] += 1;
    }
    return s;
}

Status SetExecutionError(ExecutionError* error, Status status, NkOp op,
                         cudaError_t native, const char* message) {
    if (error) {
        *error = {};
        error->status = status;
        error->failed_op = op;
        error->native_code = static_cast<int32_t>(native);
        std::snprintf(error->message, sizeof(error->message), "%s", message ? message : "");
    }
    return status;
}

Status BackendSynchronizeImpl(Backend* b, ExecutionError* error) {
    CudaBackend* cb = AsBackend(b);
    auto status = cudaSetDevice(cb->device_id);
    if (status == cudaSuccess) status = cudaStreamSynchronize(cb->main);
    return SetExecutionError(error, CudaStatus(status), NkOp::Count, status,
                             status == cudaSuccess ? "" : cudaGetErrorString(status));
}

Plan* BackendPlanCreateImpl(Backend* b, const ModelView& model,
                            const DataView& data, const OpCall* calls, int n_calls,
                            ExecutionError* error) {
    CudaBackend* cb = AsBackend(b);
    ExecutionError failure{};
    if (error) *error = {};
    if (n_calls < 0 || (n_calls != 0 && calls == nullptr)) {
        SetExecutionError(error, Status::InvalidArgument, NkOp::Count, cudaErrorInvalidValue,
                          "invalid graph operator sequence");
        return nullptr;
    }
    auto native = cudaSetDevice(cb->device_id);
    const auto schedule = BuildOpSchedule(calls, n_calls, capture_lanes);
    CaptureEvents events(n_calls);
    std::array<cudaStream_t, capture_lanes> streams{cb->capture, cb->capture_branch};
    const auto& extra = static_cast<CaptureBackend*>(cb)->extra;
    std::copy(extra.begin(), extra.end(), streams.begin() + 2u);
    if (native == cudaSuccess) native = events.Create();
    if (native == cudaSuccess)
        native = cudaStreamBeginCapture(cb->capture, cudaStreamCaptureModeThreadLocal);
    if (native != cudaSuccess) {
        SetExecutionError(error, CudaStatus(native), NkOp::Count, native, cudaGetErrorString(native));
        return nullptr;
    }
    NkOp current = NkOp::Count;
    const auto check = [&](cudaError_t result) {
        if (result != cudaSuccess && failure.status == Status::Ok)
            SetExecutionError(&failure, CudaStatus(result), current, result, cudaGetErrorString(result));
    };
    check(cudaEventRecord(events.fork, cb->capture));
    for (uint32_t i = 1u; i < capture_lanes; ++i)
        check(cudaStreamWaitEvent(streams[i], events.fork, 0u));
    try {
        for (int i = 0; i < n_calls && failure.status == Status::Ok; ++i) {
            current = calls[i].op;
            const auto lane = schedule[i].lane;
            for (const int dependency : schedule[i].dependencies)
                if (schedule[dependency].lane != lane)
                    check(cudaStreamWaitEvent(streams[lane], events.completed[dependency], 0u));
            if (failure.status != Status::Ok) break;
            const auto status = DispatchOn(model, data, calls[i], streams[lane], cb->programmatic_launch);
            check(cudaEventRecord(events.completed[i], streams[lane]));
            if (status != Status::Ok) {
                SetExecutionError(&failure, status, current, cudaSuccess,
                                  "operator failed during graph capture");
                break;
            }
        }
    } catch (const std::bad_alloc& exception) {
        SetExecutionError(&failure, Status::OutOfMemory, current, cudaSuccess, exception.what());
    } catch (const std::exception& exception) {
        SetExecutionError(&failure, Status::Failed, current, cudaSuccess, exception.what());
    } catch (...) {
        SetExecutionError(&failure, Status::Failed, current, cudaSuccess,
                          "unknown exception during graph capture");
    }
    cudaGraph_t graph = nullptr;
    for (uint32_t i = 1u; i < capture_lanes; ++i) {
        check(cudaEventRecord(events.join[i - 1u], streams[i]));
        check(cudaStreamWaitEvent(cb->capture, events.join[i - 1u], 0u));
    }
    native = cudaStreamEndCapture(cb->capture, &graph);
    if (failure.status != Status::Ok || native != cudaSuccess || graph == nullptr) {
        if (failure.status == Status::Ok)
            SetExecutionError(&failure, native == cudaSuccess ? Status::Failed : CudaStatus(native),
                              current, native, native == cudaSuccess ? "empty captured graph" : cudaGetErrorString(native));
        if (error) *error = failure;
        if (graph) cudaGraphDestroy(graph);
        cudaGetLastError();
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    native = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if (native != cudaSuccess) {
        SetExecutionError(error, CudaStatus(native), NkOp::Count, native, cudaGetErrorString(native));
        cudaGraphDestroy(graph);
        return nullptr;
    }
    PlanMetrics metrics;
    metrics.capture_lanes = capture_lanes;
    for (const auto& entry : schedule) metrics.forked_operators += entry.lane != 0u;
    size_t count = 0;
    cudaGraphGetNodes(graph, nullptr, &count);
    std::vector<cudaGraphNode_t> nodes(count);
    cudaGraphGetNodes(graph, nodes.data(), &count);
    metrics.nodes = count;
    bool allows_child_graph = true;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(node, &type) != cudaSuccess) {
            // Clear consumed introspection errors so subsequent eager ops stay clean.
            cudaGetLastError();
            allows_child_graph = false;
            continue;
        }
        allows_child_graph &= type != cudaGraphNodeTypeConditional &&
            type != cudaGraphNodeTypeMemAlloc && type != cudaGraphNodeTypeMemFree;
        metrics.kernels += type == cudaGraphNodeTypeKernel;
        metrics.clears += type == cudaGraphNodeTypeMemset;
        metrics.copies += type == cudaGraphNodeTypeMemcpy;
    }
    size_t edge_count = 0u;
    std::vector<cudaGraphEdgeData> edges;
#if CUDART_VERSION >= 13000
    if (cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edge_count) == cudaSuccess) {
        std::vector<cudaGraphNode_t> from(edge_count), to(edge_count);
        edges.resize(edge_count);
        if (cudaGraphGetEdges(graph, from.data(), to.data(), edges.data(), &edge_count) != cudaSuccess) {
            cudaGetLastError();
            edges.clear();
        }
    } else {
        cudaGetLastError();
    }
#else
    if (cudaGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &edge_count) == cudaSuccess) {
        std::vector<cudaGraphNode_t> from(edge_count), to(edge_count);
        edges.resize(edge_count);
        if (cudaGraphGetEdges_v2(graph, from.data(), to.data(), edges.data(), &edge_count) != cudaSuccess) {
            cudaGetLastError();
            edges.clear();
        }
    } else {
        cudaGetLastError();
    }
#endif
    for (const auto& edge : edges)
        metrics.early_launch_dependencies += edge.type == cudaGraphDependencyTypeProgrammatic;
    CudaPlan* plan = new (std::nothrow) CudaPlan{graph, exec, metrics, allows_child_graph};
    if (!plan) {
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        SetExecutionError(error, Status::OutOfMemory, NkOp::Count, cudaSuccess,
                          "graph owner allocation failed");
    }
    return reinterpret_cast<Plan*>(plan);
}

Status BackendPlanExecuteImpl(Backend* b, Plan* p, ExecutionError* error) {
    CudaBackend* cb = AsBackend(b);
    CudaPlan* plan = AsPlan(p);
    if (plan == nullptr || plan->exec == nullptr)
        return SetExecutionError(error, Status::InvalidArgument, NkOp::Count,
                                 cudaErrorInvalidValue, "graph is not initialized");
    auto status = cudaSetDevice(cb->device_id);
    if (status == cudaSuccess) status = cudaGraphLaunch(plan->exec, cb->main);
    return SetExecutionError(error, CudaStatus(status), NkOp::Count, status,
                             status == cudaSuccess ? "" : cudaGetErrorString(status));
}

Status BackendPlanExecuteRepeatedImpl(Backend* b, Plan* p, uint32_t count,
                                      uint32_t* submitted, ExecutionError* error) {
    *submitted = 0u;
    if (count <= 1u) {
        const auto status = count == 0u ? Status::Ok : BackendPlanExecuteImpl(b, p, error);
        if (status == Status::Ok) *submitted = count;
        return status;
    }
    auto* cb = AsBackend(b);
    auto* plan = AsPlan(p);
    if (plan == nullptr || plan->graph == nullptr)
        return SetExecutionError(error, Status::InvalidArgument, NkOp::Count,
                                 cudaErrorInvalidValue, "graph is not initialized");
    auto status = cudaSetDevice(cb->device_id);
    if (status == cudaSuccess && !plan->allows_child_graph) {
        // CUDA cannot nest graphs containing conditional or allocation nodes.
        for (; *submitted < count; ++*submitted) {
            status = cudaGraphLaunch(plan->exec, cb->main);
            if (status != cudaSuccess) break;
        }
        return SetExecutionError(error, CudaStatus(status), NkOp::Count, status,
                                 status == cudaSuccess ? "" : cudaGetErrorString(status));
    }
    if (status == cudaSuccess && plan->repetitions != count) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        status = cudaGraphCreate(&graph, 0u);
        cudaGraphNode_t previous = nullptr;
        for (uint32_t i = 0u; status == cudaSuccess && i < count; ++i) {
            cudaGraphNode_t next = nullptr;
            status = cudaGraphAddChildGraphNode(&next, graph, previous ? &previous : nullptr,
                                                previous ? 1u : 0u, plan->graph);
            previous = next;
        }
        if (status == cudaSuccess) status = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        if (status == cudaSuccess) {
            if (plan->repeated_exec) cudaGraphExecDestroy(plan->repeated_exec);
            if (plan->repeated_graph) cudaGraphDestroy(plan->repeated_graph);
            plan->repeated_graph = graph;
            plan->repeated_exec = exec;
            plan->repetitions = count;
        } else {
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
        }
    }
    if (status == cudaSuccess) status = cudaGraphLaunch(plan->repeated_exec, cb->main);
    if (status == cudaSuccess) *submitted = count;
    return SetExecutionError(error, CudaStatus(status), NkOp::Count, status,
                             status == cudaSuccess ? "" : cudaGetErrorString(status));
}

void BackendPlanFreeImpl(Backend*, Plan* p) {
    CudaPlan* plan = AsPlan(p);
    if (plan == nullptr) {
        return;
    }
    if (plan->exec != nullptr)  { (void)cudaGraphExecDestroy(plan->exec); }
    if (plan->graph != nullptr) { (void)cudaGraphDestroy(plan->graph); }
    if (plan->repeated_exec != nullptr) (void)cudaGraphExecDestroy(plan->repeated_exec);
    if (plan->repeated_graph != nullptr) (void)cudaGraphDestroy(plan->repeated_graph);
    delete plan;
}

Event* BackendEventNewImpl(Backend*) {
    CudaEvent* e = new CudaEvent{};
    if (cudaEventCreate(&e->event) != cudaSuccess) {
        (void)cudaGetLastError();
        delete e;
        return nullptr;
    }
    return reinterpret_cast<Event*>(e);
}

void BackendEventRecordImpl(Backend* b, Event* e) {
    CudaBackend* cb = AsBackend(b);
    CudaEvent* ce = AsEvent(e);
    if (ce != nullptr) { (void)cudaEventRecord(ce->event, cb->main); }
}

void BackendEventWaitImpl(Backend* b, Event* e) {
    CudaBackend* cb = AsBackend(b);
    CudaEvent* ce = AsEvent(e);
    // Make the main stream wait on the recorded event.
    if (ce != nullptr) { (void)cudaStreamWaitEvent(cb->main, ce->event, 0); }
}

void BackendEventFreeImpl(Backend*, Event* e) {
    CudaEvent* ce = AsEvent(e);
    if (ce == nullptr) {
        return;
    }
    (void)cudaEventDestroy(ce->event);
    delete ce;
}

float BackendEventElapsedMsImpl(Backend*, Event* start, Event* end) {
    float elapsed = 0.0f;
    cudaEventSynchronize(AsEvent(end)->event);
    cudaEventElapsedTime(&elapsed, AsEvent(start)->event, AsEvent(end)->event);
    return elapsed;
}

ResourceInfo BackendResourceInfoImpl(Backend* backend) {
    auto* cb = AsBackend(backend);
    cudaSetDevice(cb->device_id);
    ResourceInfo info;
    size_t free_bytes, total_bytes, stack_bytes;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    cudaDeviceGetLimit(&stack_bytes, cudaLimitStackSize);
    info.free_bytes = free_bytes;
    info.total_bytes = total_bytes;
    info.thread_stack_limit_bytes = stack_bytes;
    cudaDeviceGetGraphMemAttribute(cb->device_id, cudaGraphMemAttrUsedMemCurrent, &info.graph_used_bytes);
    cudaDeviceGetGraphMemAttribute(cb->device_id, cudaGraphMemAttrReservedMemCurrent, &info.graph_reserved_bytes);
    cudaDeviceProp properties;
    cudaGetDeviceProperties(&properties, cb->device_id);
    info.compute_units = properties.multiProcessorCount;
    info.threads_per_unit = properties.maxThreadsPerMultiProcessor;
    return info;
}

PlanMetrics BackendPlanMetricsImpl(Backend*, Plan* plan) {
    return AsPlan(plan)->metrics;
}

Status BackendWaitExternalStreamImpl(Backend* b, void* external_stream) {
    if (external_stream == nullptr) return Status::Ok;
    auto* cb = static_cast<CaptureBackend*>(AsBackend(b));
    auto status = cudaSetDevice(cb->device_id);
    auto ext = static_cast<cudaStream_t>(external_stream);
    if (status == cudaSuccess) status = cudaEventRecord(cb->ext_sync_event, ext);
    if (status == cudaSuccess) status = cudaStreamWaitEvent(cb->main, cb->ext_sync_event, 0u);
    return CudaStatus(status);
}

Status BackendSignalExternalStreamImpl(Backend* b, void* external_stream) {
    if (external_stream == nullptr) return Status::Ok;
    auto* cb = static_cast<CaptureBackend*>(AsBackend(b));
    auto status = cudaSetDevice(cb->device_id);
    auto ext = static_cast<cudaStream_t>(external_stream);
    if (status == cudaSuccess) status = cudaEventRecord(cb->ext_sync_event, cb->main);
    if (status == cudaSuccess) status = cudaStreamWaitEvent(ext, cb->ext_sync_event, 0u);
    return CudaStatus(status);
}

const BackendI kCudaBackendI = {
    /*get_name     =*/ &BackendGetName,
    /*free         =*/ &BackendFreeImpl,
    /*dispatch     =*/ &BackendDispatchImpl,
    /*synchronize  =*/ &BackendSynchronizeImpl,
    /*plan_create  =*/ &BackendPlanCreateImpl,
    /*plan_execute =*/ &BackendPlanExecuteImpl,
    /*plan_free    =*/ &BackendPlanFreeImpl,
    /*event_new    =*/ &BackendEventNewImpl,
    /*event_record =*/ &BackendEventRecordImpl,
    /*event_wait   =*/ &BackendEventWaitImpl,
    /*event_free   =*/ &BackendEventFreeImpl,
    /*event_elapsed_ms =*/ &BackendEventElapsedMsImpl,
    /*resource_info =*/ &BackendResourceInfoImpl,
    /*plan_metrics =*/ &BackendPlanMetricsImpl,
    /*plan_execute_repeated =*/ &BackendPlanExecuteRepeatedImpl,
    /*wait_external_stream  =*/ &BackendWaitExternalStreamImpl,
    /*signal_external_stream =*/ &BackendSignalExternalStreamImpl,
};

// ---------------------------------------------------------------------------
// Device.
// ---------------------------------------------------------------------------
struct CudaDevice {
    const DeviceI* iface;   // MUST be first
    int            device_id;
    bool           programmatic_launch = false;
    char           name[256];
    CudaBufferType device_bt;
    CudaBufferType host_bt;
};

CudaDevice* AsDevice(Device* d) { return reinterpret_cast<CudaDevice*>(d); }

const char* DeviceGetNameImpl(Device* d) { return AsDevice(d)->name; }

void DeviceGetMemoryImpl(Device* d, size_t* free_b, size_t* total_b) {
    int prev = 0;
    (void)cudaGetDevice(&prev);
    (void)cudaSetDevice(AsDevice(d)->device_id);
    size_t f = 0, t = 0;
    (void)cudaMemGetInfo(&f, &t);
    (void)cudaSetDevice(prev);
    if (free_b  != nullptr) { *free_b  = f; }
    if (total_b != nullptr) { *total_b = t; }
}

Backend* DeviceInitBackendImpl(Device* d, const char* /*params_json*/) {
    CudaDevice* cd = AsDevice(d);
    if (cudaSetDevice(cd->device_id) != cudaSuccess) return nullptr;
    (void)solver::InitCudaSolvers(cd->device_id);

    auto* cb = new CaptureBackend{};
    cb->iface     = &kCudaBackendI;
    cb->device_id = cd->device_id;
    cb->programmatic_launch = cd->programmatic_launch;
    if (cudaStreamCreate(&cb->main) != cudaSuccess ||
        cudaStreamCreate(&cb->capture) != cudaSuccess ||
        cudaStreamCreate(&cb->capture_branch) != cudaSuccess ||
        cb->CreateBranches() != cudaSuccess) {
        (void)cudaGetLastError();
        if (cb->capture_branch != nullptr) { (void)cudaStreamDestroy(cb->capture_branch); }
        if (cb->capture != nullptr) { (void)cudaStreamDestroy(cb->capture); }
        if (cb->main != nullptr)    { (void)cudaStreamDestroy(cb->main); }
        delete cb;
        return nullptr;
    }

    cb->device_bt.iface   = &kCudaDeviceBufferTypeI;
    cb->device_bt.backend = cb;
    cb->device_bt.is_host = false;
    cb->device_bt.device_id = cd->device_id;

    cb->host_bt.iface   = &kCudaHostBufferTypeI;
    cb->host_bt.backend = cb;
    cb->host_bt.is_host = true;
    cb->host_bt.device_id = cd->device_id;

    return reinterpret_cast<Backend*>(cb);
}

BufferType* DeviceGetBufferTypeImpl(Device* device) {
    return reinterpret_cast<BufferType*>(&AsDevice(device)->device_bt);
}

BufferType* DeviceGetHostBufferTypeImpl(Device* device) {
    return reinterpret_cast<BufferType*>(&AsDevice(device)->host_bt);
}

bool DeviceSupportsOpImpl(Device* /*d*/, NkOp op) {
    return GetCudaOp(op) != nullptr;
}

Status DeviceQueryWorkspaceImpl(Device* d, NkOp op, const void* params, WorkspaceRequirements* out) {
    if (d == nullptr || out == nullptr) return Status::InvalidArgument;
    *out = {};
    if (params == nullptr) return Status::Ok;
    switch (op) {
        case NkOp::BlockDescentSolve: {
            const auto* p = static_cast<const BlockDescentSolveParams*>(params);
            const auto* algo = solver::ResolveCudaSolver(static_cast<nk::NkSolverId>(p->solver_id));
            if (algo == nullptr) return Status::Unsupported;
            out->scratch_bytes = algo->query_scratch_words(*p) * sizeof(uint32_t);
            return Status::Ok;
        }
        case NkOp::LbvhBuild: {
            const auto* p = static_cast<const LbvhBuildParams*>(params);
            out->scratch_bytes = LbvhSortScratchBytes(p->env_count, p->bodies_per_env);
            return Status::Ok;
        }
        case NkOp::LbvhQueryPairs: {
            const auto* p = static_cast<const LbvhQueryPairsParams*>(params);
            const uint32_t slots = p->env_count * p->rigid_slot_cap;
            out->scratch_bytes = PairSortScratchBytes(slots, p->env_count);
            return Status::Ok;
        }
        case NkOp::NarrowphaseSdf: {
            const auto* p = static_cast<const NarrowphaseSdfParams*>(params);
            uint64_t bytes = PairSampleChunkWords(*p) * sizeof(uint32_t);
            if (p->fsdf_grid_count > 0u) {
                const uint32_t pair_slots = std::min(p->max_contacts_per_env, p->rigid_slot_cap);
                bytes += (uint64_t{p->env_count} * pair_slots + uint64_t{p->env_count} + 1u) *
                             sizeof(uint32_t) +
                         SdfPairScanScratchBytes(p->env_count);
            }
            out->scratch_bytes = bytes;
            return Status::Ok;
        }
        case NkOp::ContactWarmStart: {
            const auto* p = static_cast<const ContactWarmStartParams*>(params);
            const uint32_t points = p->env_count * p->slot_count * nk::kPairDrivenPtsPerSlot;
            out->scratch_bytes = ContactCacheScratchBytes(points, p->env_count);
            return Status::Ok;
        }
        case NkOp::OgcDetect: {
            const auto* p = static_cast<const OgcDetectParams*>(params);
            out->scratch_bytes = OgcOrderScratchBytes(p->slot_capacity, p->env_count);
            return Status::Ok;
        }
        case NkOp::ReadoutContactWrench: {
            const auto* p = static_cast<const ReadoutContactWrenchParams*>(params);
            out->scratch_bytes = ContactIndexScratchBytes(p->env_count * p->rows_per_env, p->env_count);
            return Status::Ok;
        }
        case NkOp::AssembleRows: {
            const auto* p = static_cast<const AssembleRowsParams*>(params);
            out->thread_stack_bytes = ArticulationThreadStackBytes(p->max_dof);
            return Status::Ok;
        }
        case NkOp::MpmPredict:
        case NkOp::MpmExchange:
        case NkOp::MpmCommit: {
            const auto* p = static_cast<const MpmParams*>(params);
            const uint32_t ppe = p->particles_per_env == 0u ? p->particle_count : p->particles_per_env;
            const uint32_t mpm_pe = p->mpm_particles_per_env == 0u ? ppe : p->mpm_particles_per_env;
            out->scratch_bytes = MpmSortScratchBytes(
                mpm_pe * p->env_count, p->nodes_per_env * p->env_count,
                uint64_t{p->bodies_per_env} + p->particle_surfaces_per_env,
                uint64_t{p->contact_capacity} * p->env_count,
                (uint64_t{p->bodies_per_env} + nk::kMpmBoundaryCount) * p->env_count,
                uint64_t{p->stress_cells_per_env} * p->env_count);
            return Status::Ok;
        }
        default:
            return Status::Ok;
    }
}

const DeviceI kCudaDeviceI = {
    /*get_name             =*/ &DeviceGetNameImpl,
    /*get_memory           =*/ &DeviceGetMemoryImpl,
    /*init_backend         =*/ &DeviceInitBackendImpl,
    /*get_buffer_type      =*/ &DeviceGetBufferTypeImpl,
    /*get_host_buffer_type =*/ &DeviceGetHostBufferTypeImpl,
    /*supports_op          =*/ &DeviceSupportsOpImpl,
    /*query_workspace      =*/ &DeviceQueryWorkspaceImpl,
};

// ---------------------------------------------------------------------------
// RegistryEntry. Devices are enumerated lazily on first device_count/get_device.
// ---------------------------------------------------------------------------
constexpr int kMaxCudaDevices = 16;

struct CudaRegistryEntry {
    const RegistryEntryI* iface;   // MUST be first
    bool                  enumerated;
    int                   device_count;
    CudaDevice            devices[kMaxCudaDevices];
};

CudaRegistryEntry* AsRegistry(RegistryEntry* r) {
    return reinterpret_cast<CudaRegistryEntry*>(r);
}

void EnsureEnumerated(CudaRegistryEntry* reg) {
    if (reg->enumerated) {
        return;
    }
    reg->enumerated = true;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        (void)cudaGetLastError();
        n = 0;
    }
    if (n > kMaxCudaDevices) { n = kMaxCudaDevices; }
    reg->device_count = n;
    for (int i = 0; i < n; ++i) {
        CudaDevice& dev = reg->devices[i];
        dev.iface     = &kCudaDeviceI;
        dev.device_id = i;
        dev.device_bt = {&kCudaDeviceBufferTypeI, nullptr, false, i};
        dev.host_bt = {&kCudaHostBufferTypeI, nullptr, true, i};
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
            dev.programmatic_launch = prop.major >= 9;
            // copy name, NUL-terminated
            size_t k = 0;
            for (; k < sizeof(dev.name) - 1 && prop.name[k] != '\0'; ++k) {
                dev.name[k] = prop.name[k];
            }
            dev.name[k] = '\0';
        } else {
            (void)cudaGetLastError();
            dev.name[0] = '\0';
        }
    }
}

const char* RegistryGetNameImpl(RegistryEntry*) { return "cuda"; }

size_t RegistryDeviceCountImpl(RegistryEntry* r) {
    CudaRegistryEntry* reg = AsRegistry(r);
    EnsureEnumerated(reg);
    return static_cast<size_t>(reg->device_count);
}

Device* RegistryGetDeviceImpl(RegistryEntry* r, size_t i) {
    CudaRegistryEntry* reg = AsRegistry(r);
    EnsureEnumerated(reg);
    if (i >= static_cast<size_t>(reg->device_count)) {
        return nullptr;
    }
    return reinterpret_cast<Device*>(&reg->devices[i]);
}

void* RegistryGetProcAddressImpl(RegistryEntry*, const char* /*name*/) {
    return nullptr;
}

const RegistryEntryI kCudaRegistryEntryI = {
    /*get_name         =*/ &RegistryGetNameImpl,
    /*device_count     =*/ &RegistryDeviceCountImpl,
    /*get_device       =*/ &RegistryGetDeviceImpl,
    /*get_proc_address =*/ &RegistryGetProcAddressImpl,
};

// The singleton CUDA registry entry + a registered-once guard.
CudaRegistryEntry g_cuda_registry_entry = {&kCudaRegistryEntryI, false, 0, {}};
bool g_cuda_registered = false;

} // namespace

// ---------------------------------------------------------------------------
// Stream accessor used by cuda_buffer.cu.
// ---------------------------------------------------------------------------
cudaStream_t CudaBackendMainStream(CudaBackend* b) {
    return (b != nullptr) ? b->main : static_cast<cudaStream_t>(nullptr);
}

void CudaBackendUseCallerStream(CudaBackend* b, cudaStream_t stream) {
    (void)cudaStreamDestroy(b->main);
    b->main = stream;
    b->owns_main = false;
}

// ---------------------------------------------------------------------------
// Backend-bound buffer-type accessors (declared in phi/backend.hpp). These hand
// out the backend's own device_bt / host_bt, whose vtables resolve the async
// stream to backend->main (cuda_buffer.cu). The buffer-sweep consumers that run
// their ops on backend->main allocate from these (vs DeviceBufferType(device),
// the stream-0 default type). CUDA-free at the call site (BufferType* is opaque).
// ---------------------------------------------------------------------------
BufferType* BackendDeviceBufferType(Backend* b) {
    if (b == nullptr) { return nullptr; }
    return reinterpret_cast<BufferType*>(&reinterpret_cast<CudaBackend*>(b)->device_bt);
}

BufferType* BackendHostBufferType(Backend* b) {
    if (b == nullptr) { return nullptr; }
    return reinterpret_cast<BufferType*>(&reinterpret_cast<CudaBackend*>(b)->host_bt);
}

Status BackendReserveThreadStack(Backend* b, uint64_t bytes) {
    auto status = cudaSetDevice(reinterpret_cast<CudaBackend*>(b)->device_id);
    size_t current = 0;
    if (status == cudaSuccess) status = cudaDeviceGetLimit(&current, cudaLimitStackSize);
    if (status == cudaSuccess && current < bytes) status = cudaDeviceSetLimit(cudaLimitStackSize, bytes);
    return CudaStatus(status);
}

// ---------------------------------------------------------------------------
// Explicit registration entry point (the static-lib self-registration de-risk).
// Called from registry.cpp::InitBestDevice() under NUKA_PHI2_WITH_CUDA so the
// linker never drops this TU. Idempotent.
// ---------------------------------------------------------------------------
void RegisterCudaBackendEntry() {
    if (g_cuda_registered) {
        return;
    }
    g_cuda_registered = true;
    RegisterBackend(reinterpret_cast<RegistryEntry*>(&g_cuda_registry_entry));
    RegisterNkArticulationPipelineOps();
}

} // namespace nuka::phi
