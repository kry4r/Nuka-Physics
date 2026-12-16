#include <limits>
#include "nk/readout/energy_ledger.hpp"
#include "nk/readout/telemetry.hpp"
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/launch_grid.cuh"
#include "phi/backend_cuda/ops/nk_op_registrations.cuh"
#include "phi/backend_cuda/ops/pal_ssn_rows.cuh"
#include "phi/backend_cuda/ops/prims_types.cuh"
#include "phi/backend_cuda/ops/registry.cuh"
#include "phi/backend_cuda/ops/word_spans.cuh"

namespace nuka::phi {
namespace {

using namespace pal;

__host__ __device__ VertexBlockView Vertices(ModelView model, DataView data, BlockDescentSolveParams p) {
    VertexBlockView b;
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

struct LocalTerm {
    Vec3 residual, dual, cone_compliance;
    float penalty, compliance, mu_first, mu_second, normal_bound;
    bool elliptic;
};

__device__ LocalTerm LoadLocalTerm(const DataView& data, const BlockScratch& s, uint32_t slot) {
    const auto* rows = reinterpret_cast<const NkRow*>(data.urows);
    const auto& row = rows[slot];
    uint32_t first = 0, end = *s.active_count;
    while (first < end) {
        const uint32_t mid = first + (end - first) / 2;
        if (s.active_rows[mid] < slot) first = mid + 1;
        else end = mid;
    }
    const auto& h = s.heads[s.head_ids[first]];
    const uint32_t d = row.group_normal_count;
    Vec3 r{row.compliance_alpha, 0, 0};
    if (h.axes == 3) {
        r.y = rows[slot + d].compliance_alpha;
        r.z = rows[slot + 2 * d].compliance_alpha;
    }
    return {Load3(h.residual), Load3(h.impulse), r, h.penalty, r.x, row.mu, row.friction_secondary,
            h.impulse[0], h.axes == 3 && bool(row.flags & flags::kMuJoCo)};
}

// Coulomb residual of a contact row at the current velocities and multipliers; `rates` gets the largest velocity
// of the normal and of a tangent axis along its own impulse, which the contact audit bounds by the tolerance.
__device__ constraint::CoulombContactResidual ContactRowResidual(DataView data, BlockDescentSolveParams p,
                                                                 BlockScratch s, uint32_t slot, const NkRow& row,
                                                                 float2* rates = nullptr) {
    const LocalTerm t = LoadLocalTerm(data, s, slot);
    if (t.elliptic) {
        const auto f = nk::augmented::EvaluateEllipticImpulse(t.dual, t.penalty, t.residual,
                                                             t.cone_compliance, t.mu_first);
        const Vec3 delta = nk::augmented::EllipticMultiplierStep(t.dual, f.impulse, t.penalty, t.cone_compliance);
        const Vec3 v{-t.residual.x + t.cone_compliance.x * t.dual.x,
                     -t.residual.y + t.cone_compliance.y * t.dual.y,
                     -t.residual.z + t.cone_compliance.z * t.dual.z};
        const float support = hypotf(t.mu_first * v.y, t.mu_second * v.z);
        const double tangent_work = double(t.dual.y) * v.y + double(t.dual.z) * v.z;
        constraint::CoulombContactResidual result;
        result.normal_natural_velocity = delta.x;
        result.tangent_natural_velocity = fmaxf(delta.y, delta.z);
        result.normal_velocity_violation = fmaxf(support - v.x, 0.0f);
        result.normal_impulse_violation = fmaxf(-t.dual.x, 0.0f);
        result.normal_complementarity = float(fabs(double(t.dual.x) * v.x + tangent_work));
        result.friction_impulse_violation = fmaxf(hypotf(t.dual.y / t.mu_first, t.dual.z / t.mu_second) - t.dual.x, 0.0f);
        result.friction_power_violation = float(fmax(tangent_work, 0.0));
        result.friction_dissipation_work = float(fabs(tangent_work + double(t.dual.x) * support));
        result.valid = result.Finite();
        if (rates != nullptr) *rates = {delta.x, fmaxf(delta.y, delta.z)};
        return result;
    }
    const Vec3 velocity{-t.residual.x + t.compliance * t.dual.x, -t.residual.y, -t.residual.z};
    if (rates != nullptr)
        *rates = {Along(t.dual.x, velocity.x), fmaxf(Along(t.dual.y, velocity.y), Along(t.dual.z, velocity.z))};
    return constraint::EvaluateCoulombContactResidual(
        data.row_contact_response[slot], velocity, t.dual, row.mu, row.friction_secondary);
}

__global__ void MeasureRowsKernel(DataView data, BlockDescentSolveParams p, BlockScratch s) {
    const auto* rows = reinterpret_cast<const NkRow*>(data.urows);
    for (uint32_t item = blockIdx.x * blockDim.x + threadIdx.x; item < *s.active_count;
         item += gridDim.x * blockDim.x) {
        const uint32_t slot = s.active_rows[item];
        const NkRow row = rows[slot];
        if (!(row.flags & (nk::nk_row_flags::kBlockNormal | nk::nk_row_flags::kContactNormal))) continue;
        const auto residual = ContactRowResidual(data, p, s, slot, row);
        const uint32_t env = slot / p.rows_per_env;
        atomicAdd(data.contact_solve_counts + env * constraint::kContactSolveCountSize, 1u);
        if (!residual.valid)
            atomicAdd(data.contact_solve_counts + env * constraint::kContactSolveCountSize + 1u, 1u);
        const float metrics[] = {residual.normal_natural_velocity, residual.tangent_natural_velocity,
            residual.normal_velocity_violation, residual.normal_impulse_violation,
            residual.normal_complementarity, residual.friction_impulse_violation,
            residual.friction_power_violation, residual.friction_dissipation_work};
        for (uint32_t metric = 0u; metric < constraint::kContactSolveMetricCount; ++metric) {
            const float value = residual.valid ? metrics[metric] : FLT_MAX;
            const unsigned long long packed =
                (static_cast<unsigned long long>(__float_as_uint(value)) << 32u) | (~slot);
            atomicMax(reinterpret_cast<unsigned long long*>(data.contact_solve_metrics +
                env * constraint::kContactSolveMetricCount + metric), packed);
        }
    }
}

// Terms of each metric's worst row, read back from the slot its packed record names.
__global__ void MeasureWorstRowsKernel(DataView data, BlockDescentSolveParams p, BlockScratch s) {
    constexpr uint32_t kColumns = constraint::kContactSolveWorstColumns;
    for (uint32_t item = blockIdx.x * blockDim.x + threadIdx.x;
         item < p.env_count * constraint::kContactSolveMetricCount; item += gridDim.x * blockDim.x) {
        const uint64_t packed = data.contact_solve_metrics[item];
        if (packed == 0u) continue;
        const uint32_t slot = ~static_cast<uint32_t>(packed);
        const LocalTerm t = LoadLocalTerm(data, s, slot);
        const Vec3 velocity{-t.residual.x + t.compliance * t.dual.x,
                            -t.residual.y + (t.elliptic ? t.cone_compliance.y * t.dual.y : 0.0f),
                            -t.residual.z + (t.elliptic ? t.cone_compliance.z * t.dual.z : 0.0f)};
        const auto f = t.elliptic
            ? nk::augmented::EvaluateEllipticImpulse(t.dual, t.penalty, t.residual, t.cone_compliance, t.mu_first)
            : nk::augmented::EvaluateTangent(t.dual, t.penalty, {0.0f, t.residual.y, t.residual.z},
                                             t.normal_bound, t.mu_first, t.mu_second);
        const SymmetricMat3& w = data.row_contact_response[slot];
        const float terms[kColumns] = {t.dual.x, t.dual.y, t.dual.z, velocity.x, velocity.y, velocity.z,
            t.elliptic ? f.impulse.x : t.normal_bound, f.impulse.y, f.impulse.z, t.penalty, t.compliance, w.xx, w.yy, w.zz, w.xy, w.xz,
            w.yz, t.mu_first, t.mu_second, __uint_as_float(slot)};
        for (uint32_t column = 0u; column < kColumns; ++column)
            data.contact_solve_worst_terms[size_t{item} * kColumns + column] = terms[column];
    }
}

__global__ void MeasureVerticesKernel(ModelView model, DataView data, BlockDescentSolveParams p) {
    const uint32_t lane = threadIdx.x % warpSize;
    const uint32_t first = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    const uint32_t stride = gridDim.x * blockDim.x / warpSize;
    const VertexBlockView b = Vertices(model, data, p);
    for (uint32_t item = first; item < b.layout.vertices * p.env_count; item += stride) {
        const uint32_t env = item / b.layout.dynamic_vertices;
        const uint32_t vertex = item % b.layout.vertices;
        if (b.inertia[b.Slot(env, vertex)] <= 0) continue;
        Vec3 u, force;
        SymmetricMat3 hessian, inverse;
        VertexBlockEquationWarp(b, PointMasses(data), nullptr, env, vertex, lane, u, force, hessian);
        const bool valid = Finite(force) && nk::vbd::Invert(hessian, 0.0f, &inverse);
        const Vec3 correction = valid ? inverse.Multiply(force) / p.dt : Vec3{FLT_MAX, FLT_MAX, FLT_MAX};
        if (lane != 0u) continue;
        RecordVertexEquationAudit(b, env, vertex, force, correction);
        const float values[2] = {fmaxf(fabsf(correction.x), fmaxf(fabsf(correction.y), fabsf(correction.z))),
            valid ? fmaxf(fabsf(force.x), fmaxf(fabsf(force.y), fabsf(force.z))) : FLT_MAX};
        for (uint32_t metric = 0u; metric < 2u; ++metric) {
            const unsigned long long packed =
                (static_cast<unsigned long long>(__float_as_uint(values[metric])) << 32u) |
                (~b.Particle(env, vertex));
            atomicMax(reinterpret_cast<unsigned long long*>(data.vbd_solve_metrics + env * 2u + metric), packed);
        }
    }
}


__device__ nk::TelemetryHeader* TelemetryHeaderOf(uint32_t* ring) {
    return reinterpret_cast<nk::TelemetryHeader*>(ring);
}

// The record of the running substep; the solve and the substep's RecordTelemetry fill it.
__device__ nk::TelemetryRecord* OpenTelemetryRecord(uint32_t* ring) {
    const nk::TelemetryHeader* header = TelemetryHeaderOf(ring);
    return reinterpret_cast<nk::TelemetryRecord*>(ring + nk::kTelemetryHeaderWords) +
           header->head % header->capacity;
}

__device__ float PackedValue(uint64_t packed) { return __uint_as_float(static_cast<uint32_t>(packed >> 32u)); }
__device__ uint32_t PackedIndex(uint64_t packed) { return ~static_cast<uint32_t>(packed); }
__device__ uint64_t Larger(uint64_t a, uint64_t b) { return a > b ? a : b; }

// Sample slot of the 1-based sweep n among 1, 2, 3, 4, 6, 8, 12, 16, ...; kTelemetrySamples when unsampled.
__device__ uint32_t SweepSampleSlot(uint32_t n) {
    const uint32_t k = 31u - static_cast<uint32_t>(__clz(n));
    if (n == 1u << k) return k == 0u ? 0u : 2u * k - 1u;
    if (k > 0u && n == 3u << (k - 1u)) return 2u * k;
    return nk::kTelemetrySamples;
}

__global__ void OpenTelemetryKernel(DataView data) {
    auto* words = reinterpret_cast<uint32_t*>(OpenTelemetryRecord(data.telemetry));
    for (uint32_t word = threadIdx.x; word < nk::kTelemetryRecordWords; word += blockDim.x) words[word] = 0u;
    if (threadIdx.x == 0u) TelemetryHeaderOf(data.telemetry)->penetration = 0u;
}
// Record outer iterations and the deepest active contact row for this substep.
__global__ void TelemetrySolveKernel(DataView data, BlockDescentSolveParams p, BlockScratch s) {
    auto* deepest = reinterpret_cast<unsigned long long*>(&TelemetryHeaderOf(data.telemetry)->penetration);
    const auto* rows = reinterpret_cast<const NkRow*>(data.urows);
    for (uint32_t item = blockIdx.x * blockDim.x + threadIdx.x; item < *s.active_count;
         item += gridDim.x * blockDim.x) {
        const uint32_t row_slot = s.active_rows[item];
        if (!(rows[row_slot].flags & nk::nk_row_flags::kBlockNormal)) continue;
        const float depth = data.row_penetration[row_slot];
        if (depth > 0.0f)
            atomicMax(deepest, (static_cast<unsigned long long>(__float_as_uint(depth)) << 32u) | ~row_slot);
    }
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    nk::TelemetryRecord* record = OpenTelemetryRecord(data.telemetry);
    record->sweeps = 0u;
    bool converged = true;
    for (uint32_t env = 0u; env < p.env_count; ++env) {
        record->sweeps = max(record->sweeps, data.vbd_velocity_sweep_count[env]);
        for (uint32_t kind = 0u; kind < kResidualClasses; ++kind)
            converged &= data.solver_residual[env * kResidualClasses + kind] <= p.velocity_tolerance;
        if (p.position_iterations && s.env[env].pushes)
            converged &= s.env[env].position_steps && s.env[env].position_error <= p.velocity_tolerance;
        converged &= !(data.env_status[env] & kEnvStatusSolverFailure);
    }
    record->sweep_budget = p.iterations;
    if (converged) record->flags |= nk::kTelemetryConverged;

    if (p.trace_sweeps) {
        for (uint32_t k = 0; k < record->sweeps && k < p.trace_sweeps; ++k) {
            const uint32_t sample = SweepSampleSlot(k + 1);
            if (sample >= nk::kTelemetrySamples) continue;
            float largest = 0;
            for (uint32_t env = 0; env < p.env_count; ++env) {
                if (k >= data.vbd_velocity_sweep_count[env]) continue;
                const size_t at = (size_t{env} * p.trace_sweeps + k) * kResidualClasses;
                for (uint32_t j = 0; j < kResidualClasses; ++j)
                    largest = fmaxf(largest, data.solver_sweep_trace[at + j]);
            }
            record->sample_sweep[sample] = k + 1;
            record->sample_residual[sample] = largest;
            record->sample_count = sample + 1;
        }
    }
}

// Completes the substep record from the measured solve and the energy ledger, then commits it.
__global__ void RecordTelemetryKernel(DataView data, RecordTelemetryParams p) {
    using nk::EnergyColumn;
    __shared__ uint64_t maxima[4][kThreads];
    __shared__ float sums[2][kThreads];
    __shared__ uint32_t counts[2][kThreads];
    uint64_t local[4] = {0u, 0u, 0u, 0u};
    float energy = 0.0f, residual = 0.0f;
    uint32_t contacts = 0u, invalid = 0u;
    const auto column = [](EnergyColumn c) { return static_cast<uint32_t>(c); };
    for (uint32_t env = threadIdx.x; env < p.env_count; env += blockDim.x) {
        const uint64_t* metrics = data.contact_solve_metrics + size_t{env} * constraint::kContactSolveMetricCount;
        local[0] = Larger(local[0], data.vbd_solve_metrics[env * 2u]);
        local[1] = Larger(local[1], data.vbd_solve_metrics[env * 2u + 1u]);
        local[2] = Larger(local[2], metrics[0]);
        local[3] = Larger(local[3], metrics[1]);
        contacts += data.contact_solve_counts[env * constraint::kContactSolveCountSize];
        if (p.energy == 0u) continue;
        const float* ledger = data.energy_ledger + (size_t{env} * p.substeps + p.substep) * nk::kEnergyColumnCount;
        energy += ledger[column(EnergyColumn::EndKinetic)] + ledger[column(EnergyColumn::EndGravity)] +
                  ledger[column(EnergyColumn::EndElastic)];
        residual += ledger[column(EnergyColumn::Residual)];
        invalid += ledger[column(EnergyColumn::Valid)] == 1.0f ? 0u : 1u;
    }
    for (uint32_t k = 0u; k < 4u; ++k) maxima[k][threadIdx.x] = local[k];
    sums[0][threadIdx.x] = energy;
    sums[1][threadIdx.x] = residual;
    counts[0][threadIdx.x] = contacts;
    counts[1][threadIdx.x] = invalid;
    __syncthreads();
    for (uint32_t half = blockDim.x / 2u; half > 0u; half /= 2u) {
        if (threadIdx.x < half) {
            const uint32_t other = threadIdx.x + half;
            for (uint32_t k = 0u; k < 4u; ++k) maxima[k][threadIdx.x] = Larger(maxima[k][threadIdx.x], maxima[k][other]);
            for (uint32_t k = 0u; k < 2u; ++k) {
                sums[k][threadIdx.x] += sums[k][other];
                counts[k][threadIdx.x] += counts[k][other];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x != 0u) return;
    nk::TelemetryHeader* header = TelemetryHeaderOf(data.telemetry);
    nk::TelemetryRecord* record = OpenTelemetryRecord(data.telemetry);
    const uint64_t vertex = maxima[0][0], contact = Larger(maxima[2][0], maxima[3][0]);
    record->sequence = header->head;
    record->substep = p.substep;
    record->contacts = counts[0][0];
    record->vertex_residual = vertex != 0u ? PackedValue(vertex) : 0.0f;
    record->vertex_force = maxima[1][0] != 0u ? PackedValue(maxima[1][0]) : 0.0f;
    record->contact_residual = contact != 0u ? PackedValue(contact) : 0.0f;
    record->max_penetration = header->penetration != 0u ? PackedValue(header->penetration) : 0.0f;
    record->penetration_row = header->penetration != 0u ? PackedIndex(header->penetration) : ~0u;
    record->energy = sums[0][0];
    record->energy_residual = sums[1][0];
    if (p.energy != 0u && counts[1][0] == 0u) record->flags |= nk::kTelemetryEnergyValid;
    record->worst_kind = nk::kTelemetryElementNone;
    record->worst_index = ~0u;
    for (uint32_t side = 0u; side < 2u; ++side) {
        record->worst_side_kind[side] = ~0u;
        record->worst_side_index[side] = ~0u;
    }
    if (vertex != 0u && vertex >= contact) {
        record->worst_kind = nk::kTelemetryElementParticle;
        record->worst_index = PackedIndex(vertex);
        record->worst_residual = PackedValue(vertex);
    } else if (contact != 0u) {
        const NkRow row = reinterpret_cast<const NkRow*>(data.urows)[PackedIndex(contact)];
        record->worst_kind = nk::kTelemetryElementRow;
        record->worst_index = PackedIndex(contact);
        record->worst_residual = PackedValue(contact);
        record->worst_side_kind[0] = row.a.kind;
        record->worst_side_index[0] = row.a.index;
        record->worst_side_kind[1] = row.b.kind;
        record->worst_side_index[1] = row.b.index;
    }
    const float alert = p.velocity_tolerance > 0.0f ? p.velocity_tolerance : header->alert_velocity;
    if (record->sweeps >= record->sweep_budget && record->worst_residual > alert)
        record->flags |= nk::kTelemetryCap;
    __threadfence();
    header->head += 1u;
}

template <typename Kernel, typename... Args>
cudaError_t LaunchWork(Kernel kernel, uint32_t work, uint32_t items_per_block,
                       cudaStream_t stream, Args... args) {
    if (work == 0u) return cudaSuccess;
    uint32_t grid = 0u;
    auto status = ResidentGridSize(kernel, kThreads, 0u,
                                   (work + items_per_block - 1u) / items_per_block, &grid);
    if (status != cudaSuccess) return status;
    LaunchCuda(kernel, dim3(grid), dim3(kThreads), 0u, stream, args...);
    return cudaGetLastError();
}
Status MeasureSolve(const ModelView& model, const DataView& data, const BlockDescentSolveParams& p,
                    const BlockScratch& s, cudaStream_t stream) {
    if (p.measure_contact_residual == 0u) return Status::Ok;
    const auto clear = [&](void* ptr, size_t bytes) {
        return bytes == 0u || (ptr != nullptr && FillWords(ptr, bytes, 0u, stream) == cudaSuccess);
    };
    if (!clear(data.contact_solve_metrics, size_t{p.env_count} * constraint::kContactSolveMetricCount * sizeof(uint64_t)) ||
        !clear(data.contact_solve_counts, size_t{p.env_count} * constraint::kContactSolveCountSize * sizeof(uint32_t)) ||
        !clear(data.vbd_solve_metrics, size_t{p.env_count} * 2u * sizeof(uint64_t)) ||
        !clear(data.contact_solve_worst_terms, size_t{p.env_count} * constraint::kContactSolveMetricCount *
            constraint::kContactSolveWorstColumns * sizeof(float))) return Status::Failed;
    if (LaunchWork(MeasureRowsKernel, s.rows, kThreads, stream, data, p, s) != cudaSuccess ||
        LaunchWork(MeasureWorstRowsKernel, p.env_count * constraint::kContactSolveMetricCount, kThreads,
            stream, data, p, s) != cudaSuccess ||
        LaunchWork(MeasureVerticesKernel, p.vertex_blocks.vertices * p.env_count,
            kThreads / 32u, stream, model, data, p) != cudaSuccess) return Status::Failed;
    return Status::Ok;
}

Status OpRecordTelemetry(const ModelView&, const DataView& data, const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const RecordTelemetryParams*>(params);
    if (p == nullptr || data.telemetry == nullptr) return Status::InvalidArgument;
    LaunchCuda(RecordTelemetryKernel, dim3(1u), dim3(kThreads), 0u, stream, data, *p);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}


Status OpBlockDescentSolve(const ModelView& model, const DataView& data,
                           const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const BlockDescentSolveParams*>(params);
    if (p == nullptr || !(p->dt > 0.0f) || p->iterations == 0u || p->env_count == 0u)
        return Status::InvalidArgument;
    if (p->total_particle_count % p->env_count != 0u ||
        p->grid_particles_per_env > p->total_particle_count / p->env_count ||
        uint64_t{p->material_cells_per_env} * nk::kMpmStressRowsPerCell > p->rows_per_env)
        return Status::InvalidArgument;
    if (p->total_grid_count > 0u) {
        if (p->total_grid_count % p->env_count != 0u || data.grid_inv_mass == nullptr ||
            data.grid_velocity == nullptr) return Status::InvalidArgument;
        const uint64_t nodes = p->total_grid_count / p->env_count;
        uint64_t extent = nk::kMpmLattices;
        for (uint32_t axis = 0u; axis < 3u; ++axis) {
            if (p->grid_dims[axis] == 0u || p->grid_dims[axis] > nodes / extent)
                return Status::InvalidArgument;
            extent *= p->grid_dims[axis];
        }
        if (extent != nodes) return Status::InvalidArgument;
    }
    if (p->material_cells_per_env > 0u && (p->total_grid_count == 0u ||
        data.point_endpoint_ranges == nullptr || data.point_endpoint_terms == nullptr))
        return Status::InvalidArgument;
    if (p->total_body_count > 0u && (p->total_body_count % p->env_count != 0u ||
        data.body_inv_mass == nullptr || data.body_world_inv_inertia == nullptr ||
        data.body_linear_velocity == nullptr || data.body_angular_velocity == nullptr))
        return Status::InvalidArgument;
    if (p->articulation_count > 0u && (p->max_dof == 0u ||
        p->articulation_count % p->env_count != 0u || model.articulation_link_offset == nullptr ||
        model.articulation_link_count == nullptr || model.joint_type == nullptr ||
        model.parent_link == nullptr || data.qdot == nullptr || data.qdot_flat == nullptr ||
        data.link_velocity == nullptr || data.m == nullptr || data.m_factor == nullptr ||
        data.chain_jacobian == nullptr || data.chain_jacobian_b == nullptr ||
        (p->mimic_couplings > 0u && (data.m_reduced == nullptr ||
         data.mimic_root_dof == nullptr || data.mimic_root_scale == nullptr))))
        return Status::InvalidArgument;
    BlockScratch s{};
    const uint64_t words = BindScratch(*p, data.block_descent_scratch, &s);
    if (words == 0u || words > p->workspace_words || data.block_descent_scratch == nullptr)
        return Status::InvalidArgument;

    if (p->vertex_blocks.vertices && (!model.vbd_incidence_offsets || !data.vbd_inertia ||
        !data.vbd_free_rate || !data.vbd_step || !data.vbd_free_velocity)) return Status::InvalidArgument;
    if (p->telemetry) {
        if (!data.telemetry) return Status::InvalidArgument;
        LaunchCuda(OpenTelemetryKernel, 1, kThreads, 0, stream, data);
    }
    WordSpans clear;
    clear.Fill(data.solver_color_counts, size_t{p->env_count} * kSolverCountWords * sizeof(uint32_t));
    clear.Fill(data.solver_phase_time, size_t{p->env_count} * kSolverPhaseWords * sizeof(uint64_t));
    if (p->measure_vertex_audit) clear.Fill(data.vbd_solve_audit,
        size_t{p->vertex_blocks.vertices} * p->env_count * nk::kVbdSolveAuditColumnCount * sizeof(float));
    if (p->trace_sweeps) {
        const size_t samples = size_t{p->env_count} * p->trace_sweeps;
        clear.Fill(data.solver_sweep_trace, samples * kResidualClasses * sizeof(float));
        clear.Fill(data.solver_work_trace, samples * kSolverWorkWords * sizeof(uint32_t));
        clear.Fill(data.solver_dense_motion_trace, samples * sizeof(float));
    }
    if (LaunchWordSpans(clear, stream) != cudaSuccess) return Status::Failed;
    System a{*p, s, Vertices(model, data, *p), reinterpret_cast<const NkRow*>(data.urows),
             data.chain_jacobian, data.chain_jacobian_b, data.lambda,
             data.env_status, data.solver_residual, data.vbd_velocity_sweep_count,
             data.solver_sweep_trace, data.solver_work_trace, false};
    const bool resident = Resident(*p);
    for (uint32_t pass = 0; pass < (!resident && p->position_iterations ? 2 : 1); ++pass) {
        a.position = pass != 0;
        a.lambda = a.position ? data.row_pseudo_lambda : data.lambda;
        if (resident) {
            if (SolveResident(model, data, a, stream) != Status::Ok) return Status::Failed;
        } else if (Prepare(model, data, a, stream) != Status::Ok || Solve(a, stream) != Status::Ok ||
            Commit(model, data, a, stream) != Status::Ok) return Status::Failed;
        if (!a.position && MeasureSolve(model, data, *p, s, stream) != Status::Ok) return Status::Failed;
    }
    if (p->telemetry && LaunchWork(TelemetrySolveKernel, std::max(s.rows, 1u), kThreads, stream,
            data, *p, s) != cudaSuccess) return Status::Failed;
    return Status::Ok;
}

// A contact side's frame: a body moves with its pose, an environment boundary stays put (no pose).
struct ContactSideFrame {
    const math::Transform* pose;
};

__device__ bool LoadContactSide(const DataView& data, uint32_t env, uint32_t bodies_per_env, uint32_t kind,
                                uint32_t index, ContactSideFrame* frame) {
    frame->pose = nullptr;
    if (kind == nk::kUContactSideBoundary) return true;
    if (kind != nk::kUContactSideBody || index >= bodies_per_env) return false;
    frame->pose = data.body_pose + size_t{env} * bodies_per_env + index;
    return true;
}

__device__ math::Vec3 ContactSideLocal(const ContactSideFrame& frame, math::Vec3 point) {
    return frame.pose != nullptr ? PrimInverseTransformPoint(*frame.pose, point) : point;
}

__device__ math::Vec3 ContactSideWorld(const ContactSideFrame& frame, math::Vec3 local) {
    return frame.pose != nullptr ? PrimRotate(frame.pose->rotation, local) + frame.pose->position : local;
}

__device__ void StoreAnchor(float* anchor, math::Vec3 v) {
    anchor[0] = v.x;
    anchor[1] = v.y;
    anchor[2] = v.z;
}

__device__ math::Vec3 LoadAnchor(const float* anchor) { return {anchor[0], anchor[1], anchor[2]}; }

// A thread per contact point anchors it or carries it with its sides' bodies; separation along the detected
// normal n is n . (p_a - p_b), as the normal row's Jacobian reads it.
__global__ void ContactRefreshKernel(DataView data, BlockScratch s, uint32_t points, uint32_t slots_per_env,
                                     uint32_t bodies_per_env, bool anchor_points) {
    const uint32_t at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= points) return;
    const uint32_t slot = at / nk::kPairDrivenPtsPerSlot;
    if (at % nk::kPairDrivenPtsPerSlot >= data.ucontact_count[slot]) return;
    const uint32_t env = slot / slots_per_env;
    ContactSideFrame a{}, b{};
    if (!LoadContactSide(data, env, bodies_per_env, data.ucontact_a_kind[at], data.ucontact_a[at], &a) ||
        !LoadContactSide(data, env, bodies_per_env, data.ucontact_b_kind[at], data.ucontact_b[at], &b)) {
        atomicOr(data.env_status + env, kEnvStatusContactGeometryUnavailable);
        return;
    }
    float* const anchor = s.contact_anchors + size_t{at} * kContactAnchorFloats;
    if (anchor_points) {
        const math::Vec3 point = data.ucontact_point[at];
        StoreAnchor(anchor, ContactSideLocal(a, point));
        StoreAnchor(anchor + 3u, ContactSideLocal(b, point));
        StoreAnchor(anchor + 6u, ContactSideLocal(a, data.ucontact_witness_a[at]));
        StoreAnchor(anchor + 9u, ContactSideLocal(b, data.ucontact_witness_b[at]));
        anchor[12] = data.ucontact_depth[at];
        return;
    }
    const math::Vec3 point_a = ContactSideWorld(a, LoadAnchor(anchor));
    const math::Vec3 point_b = ContactSideWorld(b, LoadAnchor(anchor + 3u));
    data.ucontact_point[at] = (point_a + point_b) * 0.5f;
    data.ucontact_witness_a[at] = ContactSideWorld(a, LoadAnchor(anchor + 6u));
    data.ucontact_witness_b[at] = ContactSideWorld(b, LoadAnchor(anchor + 9u));
    data.ucontact_depth[at] = anchor[12] - data.ucontact_normal[at].Dot(point_a - point_b);
}

Status OpContactRefresh(const ModelView& model, const DataView& data, const void* params, cudaStream_t stream) {
    (void)model;
    const auto* p = static_cast<const ContactRefreshParams*>(params);
    if (p == nullptr || p->solve == nullptr || p->solve->contact_anchors == 0u) return Status::InvalidArgument;
    const BlockDescentSolveParams& solve = *p->solve;
    BlockScratch s{};
    const uint64_t words = BindScratch(solve, data.block_descent_scratch, &s);
    if (words == 0u || words > solve.workspace_words || s.contact_anchors == nullptr || !data.ucontact_count ||
        !data.ucontact_point || !data.ucontact_normal || !data.ucontact_depth || !data.ucontact_witness_a ||
        !data.ucontact_witness_b || !data.body_pose)
        return Status::InvalidArgument;
    const uint64_t points = uint64_t{solve.env_count} * solve.contact_slots_per_env * nk::kPairDrivenPtsPerSlot;
    if (points == 0u) return Status::Ok;
    if (points > std::numeric_limits<uint32_t>::max()) return Status::InvalidArgument;
    constexpr uint32_t kThreads = 256u;
    LaunchCuda(ContactRefreshKernel, dim3(static_cast<uint32_t>((points + kThreads - 1u) / kThreads)), dim3(kThreads),
               0u, stream, data, s, static_cast<uint32_t>(points), solve.contact_slots_per_env, p->bodies_per_env,
               p->anchor != 0u);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace

uint64_t BlockDescentScratchWords(const BlockDescentSolveParams& params) {
    return BindScratch(params, nullptr, nullptr);
}

void RegisterNkBlockDescentOps() {
    SetCudaOp(NkOp::BlockDescentSolve, &OpBlockDescentSolve);
    SetCudaOp(NkOp::RecordTelemetry, &OpRecordTelemetry);
    SetCudaOp(NkOp::ContactRefresh, &OpContactRefresh);
}

}  // namespace nuka::phi
