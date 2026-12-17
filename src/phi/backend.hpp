#pragma once
// Backend, device, and registry vtables for opaque multi-backend execution.
// Pure C++ public surface with zero device-backend headers or STL types.

#include <cstddef>
#include <cstdint>

#include "phi/op_schema.hpp"
#include "phi/buffer.hpp"   // BufferType
#include "phi/plan.hpp"     // Plan
#include "phi/event.hpp"    // Event
#include "phi/status.hpp"

namespace nuka::phi {

// --- Opaque handles ------------------------------------------------------
struct Backend;
struct Device;
struct RegistryEntry;

// Forward-declared model and mutable data pointer views.
struct ModelView;
struct DataView;

struct WorkspaceRequirements {
    uint64_t scratch_bytes = 0u;
    uint64_t alignment_bytes = 256u;
    uint64_t thread_stack_bytes = 0u;
};

// --- Status --------------------------------------------------------------
struct ExecutionError {
    Status status = Status::Ok;
    NkOp failed_op = NkOp::Count;
    int32_t native_code = 0;
    char message[256]{};
};

struct ResourceInfo {
    uint64_t free_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t thread_stack_limit_bytes = 0;
    uint64_t graph_used_bytes = 0;
    uint64_t graph_reserved_bytes = 0;
    uint32_t compute_units = 0;
    uint32_t threads_per_unit = 0;
};

struct PlanMetrics {
    uint64_t nodes = 0;
    uint64_t kernels = 0;
    uint64_t clears = 0;
    uint64_t copies = 0;
    uint64_t early_launch_dependencies = 0;
    uint64_t capture_lanes = 0;
    uint64_t forked_operators = 0;
};

// --- OpCall --------------------------------------------------------------
// One unit of work: an op id + a pointer to that op's POD params (op_schema.hpp).
// `params` lifetime is the owning Pipeline (the caller keeps it alive across
// plan capture + execution).
struct OpCall {
    NkOp        op;
    const void* params;
};

// ---------------------------------------------------------------------------
// BackendI — ggml_backend_i analogue.
// ---------------------------------------------------------------------------
struct BackendI {
    const char* (*get_name)(Backend*);
    void        (*free)(Backend*);
    Status      (*dispatch)(Backend*, const ModelView&, const DataView&, const OpCall&);
    Status      (*synchronize)(Backend*, ExecutionError*);
    Plan*       (*plan_create)(Backend*, const ModelView&, const DataView&, const OpCall* calls, int n_calls, ExecutionError*);
    Status      (*plan_execute)(Backend*, Plan*, ExecutionError*);
    void        (*plan_free)(Backend*, Plan*);
    Event*      (*event_new)(Backend*);
    void        (*event_record)(Backend*, Event*);
    void        (*event_wait)(Backend*, Event*);
    void        (*event_free)(Backend*, Event*);
    float       (*event_elapsed_ms)(Backend*, Event*, Event*);
    ResourceInfo (*resource_info)(Backend*);
    PlanMetrics (*plan_metrics)(Backend*, Plan*);
    // Submit ordered repetitions of the complete plan and report the number successfully submitted.
    Status (*plan_execute_repeated)(Backend*, Plan*, uint32_t, uint32_t*, ExecutionError*) = nullptr;
    Status (*wait_external_stream)(Backend*, void* external_stream) = nullptr;
    Status (*signal_external_stream)(Backend*, void* external_stream) = nullptr;
};

// ---------------------------------------------------------------------------
// DeviceI — ggml_backend_device_i analogue.
// ---------------------------------------------------------------------------
struct DeviceI {
    const char* (*get_name)(Device*);
    void        (*get_memory)(Device*, size_t* free_b, size_t* total_b);
    Backend*    (*init_backend)(Device*, const char* params_json);
    BufferType* (*get_buffer_type)(Device*);
    BufferType* (*get_host_buffer_type)(Device*);
    bool        (*supports_op)(Device*, NkOp);
    Status      (*query_workspace)(Device*, NkOp, const void*, WorkspaceRequirements*) = nullptr;
};

// ---------------------------------------------------------------------------
// RegistryEntryI — ggml_backend_reg_i analogue. One per backend provider.
// ---------------------------------------------------------------------------
struct RegistryEntryI {
    const char* (*get_name)(RegistryEntry*);
    size_t      (*device_count)(RegistryEntry*);
    Device*     (*get_device)(RegistryEntry*, size_t i);
    void*       (*get_proc_address)(RegistryEntry*, const char* name); // optional extension point
};

// Opaque-handle layout contract: every concrete handle begins with its iface
// pointer. The wrappers reinterpret the handle as the matching head.
struct BackendHead       { const BackendI*       iface; };
struct DeviceHead        { const DeviceI*        iface; };
struct RegistryEntryHead { const RegistryEntryI* iface; };

inline const BackendI*       IfaceOf(Backend* b)       { return reinterpret_cast<const BackendHead*>(b)->iface; }
inline const DeviceI*        IfaceOf(Device* d)        { return reinterpret_cast<const DeviceHead*>(d)->iface; }
inline const RegistryEntryI* IfaceOf(RegistryEntry* r) { return reinterpret_cast<const RegistryEntryHead*>(r)->iface; }

// --- Backend convenience wrappers ---------------------------------------
inline const char* BackendName(Backend* b) { return IfaceOf(b)->get_name(b); }
inline void        BackendFree(Backend* b) { IfaceOf(b)->free(b); }
inline Status      BackendDispatch(Backend* b, const ModelView& m, const DataView& d, const OpCall& call) {
    return IfaceOf(b)->dispatch(b, m, d, call);
}
inline Status BackendSynchronize(Backend* b, ExecutionError* error = nullptr) {
    return IfaceOf(b)->synchronize(b, error);
}
inline Plan* BackendPlanCreate(Backend* b, const ModelView& m, const DataView& d,
                              const OpCall* calls, int n_calls, ExecutionError* error = nullptr) {
    return IfaceOf(b)->plan_create(b, m, d, calls, n_calls, error);
}
inline Status BackendPlanExecute(Backend* b, Plan* p, ExecutionError* error = nullptr) {
    return IfaceOf(b)->plan_execute(b, p, error);
}
inline Status BackendPlanExecuteRepeated(Backend* b, Plan* p, uint32_t count,
                                         uint32_t* submitted, ExecutionError* error = nullptr) {
    *submitted = 0u;
    if (error) *error = {};
    if (count == 0u) return Status::Ok;
    if (IfaceOf(b)->plan_execute_repeated)
        return IfaceOf(b)->plan_execute_repeated(b, p, count, submitted, error);
    for (; *submitted < count; ++*submitted) {
        const auto status = BackendPlanExecute(b, p, error);
        if (status != Status::Ok) return status;
    }
    return Status::Ok;
}
inline void        BackendPlanFree(Backend* b, Plan* p)    { IfaceOf(b)->plan_free(b, p); }
inline Event*      BackendEventNew(Backend* b)             { return IfaceOf(b)->event_new(b); }
inline void        BackendEventRecord(Backend* b, Event* e) { IfaceOf(b)->event_record(b, e); }
inline void        BackendEventWait(Backend* b, Event* e)   { IfaceOf(b)->event_wait(b, e); }
inline void        BackendEventFree(Backend* b, Event* e)   { IfaceOf(b)->event_free(b, e); }
inline float BackendEventElapsedMs(Backend* b, Event* start, Event* end) {
    return IfaceOf(b)->event_elapsed_ms(b, start, end);
}
inline ResourceInfo BackendResourceInfo(Backend* b) { return IfaceOf(b)->resource_info(b); }
inline PlanMetrics BackendPlanMetrics(Backend* b, Plan* p) { return IfaceOf(b)->plan_metrics(b, p); }
inline Status BackendWaitExternalStream(Backend* b, void* external_stream) {
    if (external_stream == nullptr) return Status::Ok;
    const auto fn = IfaceOf(b)->wait_external_stream;
    return fn ? fn(b, external_stream) : Status::Unsupported;
}
inline Status BackendSignalExternalStream(Backend* b, void* external_stream) {
    if (external_stream == nullptr) return Status::Ok;
    const auto fn = IfaceOf(b)->signal_external_stream;
    return fn ? fn(b, external_stream) : Status::Unsupported;
}

// --- Device convenience wrappers ----------------------------------------
inline const char* DeviceName(Device* d) { return IfaceOf(d)->get_name(d); }
inline void        DeviceGetMemory(Device* d, size_t* free_b, size_t* total_b) { IfaceOf(d)->get_memory(d, free_b, total_b); }
inline Backend*    DeviceInitBackend(Device* d, const char* params_json) { return IfaceOf(d)->init_backend(d, params_json); }
inline BufferType* DeviceBufferType(Device* d)     { return IfaceOf(d)->get_buffer_type(d); }
inline BufferType* DeviceHostBufferType(Device* d) { return IfaceOf(d)->get_host_buffer_type(d); }
inline bool        DeviceSupportsOp(Device* d, NkOp op) { return IfaceOf(d)->supports_op(d, op); }
inline Status      DeviceQueryWorkspace(Device* d, NkOp op, const void* params,
                                        WorkspaceRequirements* out) {
    if (d == nullptr || out == nullptr) return Status::InvalidArgument;
    *out = {};
    const auto fn = IfaceOf(d)->query_workspace;
    return fn ? fn(d, op, params, out) : Status::Ok;
}

// --- RegistryEntry convenience wrappers ---------------------------------
inline const char* RegistryEntryName(RegistryEntry* r) { return IfaceOf(r)->get_name(r); }
inline size_t      RegistryEntryDeviceCount(RegistryEntry* r) { return IfaceOf(r)->device_count(r); }
inline Device*     RegistryEntryGetDevice(RegistryEntry* r, size_t i) { return IfaceOf(r)->get_device(r, i); }
inline void*       RegistryEntryGetProcAddress(RegistryEntry* r, const char* name) { return IfaceOf(r)->get_proc_address(r, name); }

// ---------------------------------------------------------------------------
// Global registry (phi/registry.cpp).
// ---------------------------------------------------------------------------
void           RegisterBackend(RegistryEntry*);
size_t         BackendCount();
RegistryEntry* GetBackend(size_t i);

// Pick & init the best device's backend. This period: the first CUDA device.
// Returns nullptr if no backend/device is available.
Device*        InitBestDevice();

// --- Active architecture (the backend PHI compute + RHI render share) -------
// Selected when a device is created, else lazily the best device: physics and
// render run on one device + stream so their buffers interop zero-copy.
Backend*       ActiveBackend();
void           SetActiveBackend(Backend*);    // register the selected backend.
void           ResetActiveBackend(Backend*);  // clear if it is the active one.

BufferType*    BackendDeviceBufferType(Backend*);
BufferType*    BackendHostBufferType(Backend*);
// Raises the device's per-thread stack limit to at least `bytes`; it is never lowered.
Status         BackendReserveThreadStack(Backend*, uint64_t bytes);

} // namespace nuka::phi
