#pragma once

#include <cuda_runtime.h>

#include "phi/backend.hpp"
#include "phi/op_schema.hpp"
#include "phi/backend_cuda/vbd/vertex_blocks.cuh"

namespace nuka::phi::solver {

__host__ __device__ inline nkops::VertexBlockView MakeVertexBlockView(
    ModelView model, DataView data, BlockDescentSolveParams p) {
    nkops::VertexBlockView b;
    b.elements = model.vbd_elements;
    b.membrane_start = data.vbd_membrane_start;
    b.offsets = model.vbd_incidence_offsets;
    b.incidence = model.vbd_incidence;
    b.start = data.particle_prev_pos;
    b.free_rate = data.vbd_free_rate;
    b.free_velocity = data.vbd_free_velocity;
    b.inertia = data.vbd_inertia;
    b.effective_step = data.vbd_step;
    b.solver_audit = p.measure_vertex_audit != 0u ? data.vbd_solve_audit : nullptr;
    b.env_status = data.env_status;
    b.layout = p.vertex_blocks;
    b.dt = p.dt;
    return b;
}

Status LaunchOpenTelemetry(const DataView& data, cudaStream_t stream);
Status LaunchMeasureSolve(const ModelView& model, const DataView& data,
                          const BlockDescentSolveParams& p, cudaStream_t stream);
Status LaunchTelemetrySolve(const DataView& data, const BlockDescentSolveParams& p,
                            cudaStream_t stream);

}  // namespace nuka::phi::solver
