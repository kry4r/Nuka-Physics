#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "phi/backend.hpp"
#include "phi/op_schema.hpp"

#if __has_include("nk/solve/solver_contract.hpp")
#include "nk/solve/solver_contract.hpp"
#else
namespace nuka::nk {

enum class NkSolverId : uint16_t {
    PalSsnPcg = 0,
    Padmm = 1,
    Custom0 = 100,
};

enum class SolverScheduleHint : uint8_t {
    Auto = 0,
    ResidentWarp = 1,
    ResidentBlock = 2,
    CooperativeGrid = 3,
};

}  // namespace nuka::nk
#endif

namespace nuka::phi::solver {

using MeasureVelocityFn = Status (*)(const ModelView&, const DataView&,
                                     const BlockDescentSolveParams&, cudaStream_t);

// Non-allocating CUDA backend solver interface behind NkOp::BlockDescentSolve.
struct CudaSolverVtable {
    nk::NkSolverId id;
    const char* name;
    Status (*init_device)(int device_id);
    uint64_t (*query_scratch_words)(const BlockDescentSolveParams& params);
    Status (*validate)(const BlockDescentSolveParams& params);
    Status (*solve)(const ModelView& model, const DataView& data,
                    const BlockDescentSolveParams& params,
                    MeasureVelocityFn measure_velocity_fn, cudaStream_t stream);
};

Status RegisterCudaSolver(const CudaSolverVtable* vtable);
const CudaSolverVtable* ResolveCudaSolver(nk::NkSolverId id);
Status InitCudaSolvers(int device_id);

}  // namespace nuka::phi::solver
