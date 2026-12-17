#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/common/word_spans.cuh"
#include "phi/backend_cuda/solver/pal_ssn/system.cuh"
#include "phi/backend_cuda/solver/solver_iface.cuh"
#include "phi/backend_cuda/solver/solver_telemetry.cuh"

namespace nuka::phi {
namespace solver {
namespace {

constexpr uint32_t kMaxCudaSolvers = 16u;
const CudaSolverVtable* g_solvers[kMaxCudaSolvers] = {};
uint32_t g_solver_count = 0u;

Status PalSsnValidate(const BlockDescentSolveParams& p) {
    if (!(p.dt > 0.0f) || p.iterations == 0u || p.env_count == 0u) return Status::InvalidArgument;
    if (p.total_particle_count % p.env_count != 0u ||
        p.grid_particles_per_env > p.total_particle_count / p.env_count ||
        uint64_t{p.material_cells_per_env} * nk::kMpmStressRowsPerCell > p.rows_per_env)
        return Status::InvalidArgument;
    return Status::Ok;
}

uint64_t PalSsnQueryScratchWords(const BlockDescentSolveParams& p) {
    return pal::BindScratch(p, nullptr, nullptr);
}

Status PalSsnSolve(const ModelView& model, const DataView& data, const BlockDescentSolveParams& p,
                   MeasureVelocityFn measure_velocity_fn, cudaStream_t stream) {
    pal::BlockScratch s{};
    const uint64_t words = pal::BindScratch(p, data.block_descent_scratch, &s);
    if (words == 0u || words > p.workspace_words || data.block_descent_scratch == nullptr)
        return Status::InvalidArgument;
    pal::System a{p, s, MakeVertexBlockView(model, data, p), reinterpret_cast<const nkops::NkRow*>(data.urows),
                  data.chain_jacobian, data.chain_jacobian_b, data.lambda,
                  data.env_status, data.solver_residual, data.vbd_velocity_sweep_count,
                  data.solver_sweep_trace, data.solver_work_trace, false};
    a.step_control_block = data.step_control_block;
    const bool resident = pal::Resident(p);
    for (uint32_t pass = 0; pass < (!resident && p.position_iterations ? 2u : 1u); ++pass) {
        a.position = pass != 0u;
        a.lambda = a.position ? data.row_pseudo_lambda : data.lambda;
        if (resident) {
            if (pal::SolveResident(model, data, a, stream) != Status::Ok) return Status::Failed;
        } else if (pal::Prepare(model, data, a, stream) != Status::Ok ||
                   pal::Solve(a, stream) != Status::Ok ||
                   pal::Commit(model, data, a, stream) != Status::Ok) {
            return Status::Failed;
        }
        if (!a.position && measure_velocity_fn != nullptr &&
            measure_velocity_fn(model, data, p, stream) != Status::Ok)
            return Status::Failed;
    }
    return Status::Ok;
}

const CudaSolverVtable kPalSsnPcgVtable = {
    /*id                  =*/ nk::NkSolverId::PalSsnPcg,
    /*name                =*/ "pal_ssn_pcg",
    /*init_device         =*/ &pal::InitDevice,
    /*query_scratch_words =*/ &PalSsnQueryScratchWords,
    /*validate            =*/ &PalSsnValidate,
    /*solve               =*/ &PalSsnSolve,
};

void EnsureBuiltinSolversRegistered() {
    if (ResolveCudaSolver(nk::NkSolverId::PalSsnPcg) == nullptr)
        (void)RegisterCudaSolver(&kPalSsnPcgVtable);
}

}  // namespace

Status RegisterCudaSolver(const CudaSolverVtable* vtable) {
    if (vtable == nullptr || vtable->solve == nullptr || vtable->query_scratch_words == nullptr)
        return Status::InvalidArgument;
    for (uint32_t i = 0u; i < g_solver_count; ++i) {
        if (g_solvers[i]->id == vtable->id) {
            g_solvers[i] = vtable;
            return Status::Ok;
        }
    }
    if (g_solver_count >= kMaxCudaSolvers) return Status::OutOfMemory;
    g_solvers[g_solver_count++] = vtable;
    return Status::Ok;
}

const CudaSolverVtable* ResolveCudaSolver(nk::NkSolverId id) {
    for (uint32_t i = 0u; i < g_solver_count; ++i) {
        if (g_solvers[i]->id == id) return g_solvers[i];
    }
    if (id == nk::NkSolverId::PalSsnPcg) return &kPalSsnPcgVtable;
    return nullptr;
}

Status InitCudaSolvers(int device_id) {
    EnsureBuiltinSolversRegistered();
    Status result = Status::Ok;
    for (uint32_t i = 0u; i < g_solver_count; ++i) {
        if (g_solvers[i]->init_device != nullptr) {
            const Status s = g_solvers[i]->init_device(device_id);
            if (s != Status::Ok && result == Status::Ok) result = s;
        }
    }
    return result;
}

}  // namespace solver

namespace {

Status ValidateCommonSolveInputs(const ModelView& model, const DataView& data,
                                 const BlockDescentSolveParams& p) {
    if (!(p.dt > 0.0f) || p.iterations == 0u || p.env_count == 0u)
        return Status::InvalidArgument;
    if (p.total_particle_count % p.env_count != 0u ||
        p.grid_particles_per_env > p.total_particle_count / p.env_count ||
        uint64_t{p.material_cells_per_env} * nk::kMpmStressRowsPerCell > p.rows_per_env)
        return Status::InvalidArgument;
    if (p.total_grid_count > 0u) {
        if (p.total_grid_count % p.env_count != 0u || data.grid_inv_mass == nullptr ||
            data.grid_velocity == nullptr) return Status::InvalidArgument;
        const uint64_t nodes = p.total_grid_count / p.env_count;
        uint64_t extent = nk::kMpmLattices;
        for (uint32_t axis = 0u; axis < 3u; ++axis) {
            if (p.grid_dims[axis] == 0u || p.grid_dims[axis] > nodes / extent)
                return Status::InvalidArgument;
            extent *= p.grid_dims[axis];
        }
        if (extent != nodes) return Status::InvalidArgument;
    }
    if (p.material_cells_per_env > 0u && (p.total_grid_count == 0u ||
        data.point_endpoint_ranges == nullptr || data.point_endpoint_terms == nullptr))
        return Status::InvalidArgument;
    if (p.total_body_count > 0u && (p.total_body_count % p.env_count != 0u ||
        data.body_inv_mass == nullptr || data.body_world_inv_inertia == nullptr ||
        data.body_linear_velocity == nullptr || data.body_angular_velocity == nullptr))
        return Status::InvalidArgument;
    if (p.articulation_count > 0u && (p.max_dof == 0u ||
        p.articulation_count % p.env_count != 0u || model.articulation_link_offset == nullptr ||
        model.articulation_link_count == nullptr || model.joint_type == nullptr ||
        model.parent_link == nullptr || data.qdot == nullptr || data.qdot_flat == nullptr ||
        data.link_velocity == nullptr || data.m == nullptr || data.m_factor == nullptr ||
        data.chain_jacobian == nullptr || data.chain_jacobian_b == nullptr ||
        (p.mimic_couplings > 0u && (data.m_reduced == nullptr ||
         data.mimic_root_dof == nullptr || data.mimic_root_scale == nullptr))))
        return Status::InvalidArgument;
    if (p.vertex_blocks.vertices && (!model.vbd_incidence_offsets || !data.vbd_inertia ||
        !data.vbd_free_rate || !data.vbd_step || !data.vbd_free_velocity))
        return Status::InvalidArgument;
    return Status::Ok;
}

Status OpBlockDescentSolve(const ModelView& model, const DataView& data,
                           const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const BlockDescentSolveParams*>(params);
    if (p == nullptr) return Status::InvalidArgument;
    const Status common = ValidateCommonSolveInputs(model, data, *p);
    if (common != Status::Ok) return common;

    const auto* algo = solver::ResolveCudaSolver(static_cast<nk::NkSolverId>(p->solver_id));
    if (algo == nullptr) return Status::Unsupported;
    if (algo->validate != nullptr) {
        const Status valid = algo->validate(*p);
        if (valid != Status::Ok) return valid;
    }

    const uint64_t required = algo->query_scratch_words(*p);
    if (required == 0u || required > p->workspace_words || data.block_descent_scratch == nullptr)
        return Status::InvalidArgument;

    if (p->telemetry) {
        const Status opened = solver::LaunchOpenTelemetry(data, stream);
        if (opened != Status::Ok) return opened;
    }
    WordSpans clear;
    clear.Fill(data.solver_color_counts, size_t{p->env_count} * pal::kSolverCountWords * sizeof(uint32_t));
    clear.Fill(data.solver_phase_time, size_t{p->env_count} * pal::kSolverPhaseWords * sizeof(uint64_t));
    if (p->measure_vertex_audit) {
        clear.Fill(data.vbd_solve_audit,
                   size_t{p->vertex_blocks.vertices} * p->env_count * nk::kVbdSolveAuditColumnCount * sizeof(float));
    }
    if (p->trace_sweeps) {
        const size_t samples = size_t{p->env_count} * p->trace_sweeps;
        clear.Fill(data.solver_sweep_trace, samples * pal::kResidualClasses * sizeof(float));
        clear.Fill(data.solver_work_trace, samples * pal::kSolverWorkWords * sizeof(uint32_t));
        clear.Fill(data.solver_dense_motion_trace, samples * sizeof(float));
    }
    if (LaunchWordSpans(clear, stream) != cudaSuccess) return Status::Failed;

    const Status solved = algo->solve(model, data, *p, &solver::LaunchMeasureSolve, stream);
    if (solved != Status::Ok) return solved;
    if (p->telemetry && solver::LaunchTelemetrySolve(data, *p, stream) != Status::Ok)
        return Status::Failed;
    return Status::Ok;
}

}  // namespace

uint64_t BlockDescentScratchWords(const BlockDescentSolveParams& params) {
    const auto* algo = solver::ResolveCudaSolver(static_cast<nk::NkSolverId>(params.solver_id));
    return algo != nullptr ? algo->query_scratch_words(params) : 0u;
}

void RegisterNkBlockDescentOps() {
    solver::EnsureBuiltinSolversRegistered();
    SetCudaOp(NkOp::BlockDescentSolve, &OpBlockDescentSolve);
}

}  // namespace nuka::phi
