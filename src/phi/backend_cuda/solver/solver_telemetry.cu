#include <algorithm>
#include <limits>

#include "nk/readout/energy_ledger.hpp"
#include "nk/readout/telemetry.hpp"
#include "phi/backend_cuda/common/device_math.cuh"
#include "phi/backend_cuda/common/launch_grid.cuh"
#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/packed_metric.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/common/word_spans.cuh"
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/solver/pal_ssn/rows.cuh"
#include "phi/backend_cuda/solver/solver_telemetry.cuh"

namespace nuka::phi {
namespace {

using namespace pal;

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

// Coulomb residual of a contact row at the current velocities and multipliers.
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
            AtomicMaxPackedMetric(data.contact_solve_metrics +
                env * constraint::kContactSolveMetricCount + metric, value, slot);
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
        const uint32_t slot = PackedMetricIndex(packed);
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
    const VertexBlockView b = solver::MakeVertexBlockView(model, data, p);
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
            AtomicMaxPackedMetric(data.vbd_solve_metrics + env * 2u + metric,
                                  values[metric], b.Particle(env, vertex));
        }
    }
}

__device__ nk::TelemetryHeader* TelemetryHeaderOf(uint32_t* ring) {
    return reinterpret_cast<nk::TelemetryHeader*>(ring);
}

// Active substep telemetry slot populated by the solve and RecordTelemetry.
__device__ nk::TelemetryRecord* OpenTelemetryRecord(uint32_t* ring) {
    const nk::TelemetryHeader* header = TelemetryHeaderOf(ring);
    return reinterpret_cast<nk::TelemetryRecord*>(ring + nk::kTelemetryHeaderWords) +
           header->head % header->capacity;
}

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
    auto* deepest = &TelemetryHeaderOf(data.telemetry)->penetration;
    const auto* rows = reinterpret_cast<const NkRow*>(data.urows);
    for (uint32_t item = blockIdx.x * blockDim.x + threadIdx.x; item < *s.active_count;
         item += gridDim.x * blockDim.x) {
        const uint32_t row_slot = s.active_rows[item];
        if (!(rows[row_slot].flags & nk::nk_row_flags::kBlockNormal)) continue;
        const float depth = data.row_penetration[row_slot];
        if (depth > 0.0f) AtomicMaxPackedMetric(deepest, depth, row_slot);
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
    record->sweep_budget = nkops::ResolveVelIters(data.step_control_block, p.iterations);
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
        local[0] = MaxPackedMetric(local[0], data.vbd_solve_metrics[env * 2u]);
        local[1] = MaxPackedMetric(local[1], data.vbd_solve_metrics[env * 2u + 1u]);
        local[2] = MaxPackedMetric(local[2], metrics[0]);
        local[3] = MaxPackedMetric(local[3], metrics[1]);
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
            for (uint32_t k = 0u; k < 4u; ++k)
                maxima[k][threadIdx.x] = MaxPackedMetric(maxima[k][threadIdx.x], maxima[k][other]);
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
    const uint64_t vertex = maxima[0][0], contact = MaxPackedMetric(maxima[2][0], maxima[3][0]);
    record->sequence = header->head;
    record->substep = p.substep;
    record->contacts = counts[0][0];
    record->vertex_residual = vertex != 0u ? PackedMetricValue(vertex) : 0.0f;
    record->vertex_force = maxima[1][0] != 0u ? PackedMetricValue(maxima[1][0]) : 0.0f;
    record->contact_residual = contact != 0u ? PackedMetricValue(contact) : 0.0f;
    record->max_penetration = header->penetration != 0u ? PackedMetricValue(header->penetration) : 0.0f;
    record->penetration_row = header->penetration != 0u ? PackedMetricIndex(header->penetration) : ~0u;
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
        record->worst_index = PackedMetricIndex(vertex);
        record->worst_residual = PackedMetricValue(vertex);
    } else if (contact != 0u) {
        const NkRow row = reinterpret_cast<const NkRow*>(data.urows)[PackedMetricIndex(contact)];
        record->worst_kind = nk::kTelemetryElementRow;
        record->worst_index = PackedMetricIndex(contact);
        record->worst_residual = PackedMetricValue(contact);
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

Status OpRecordTelemetry(const ModelView&, const DataView& data, const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const RecordTelemetryParams*>(params);
    if (p == nullptr || data.telemetry == nullptr) return Status::InvalidArgument;
    LaunchCuda(RecordTelemetryKernel, dim3(1u), dim3(kThreads), 0u, stream, data, *p);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace

namespace solver {

Status LaunchOpenTelemetry(const DataView& data, cudaStream_t stream) {
    if (!data.telemetry) return Status::InvalidArgument;
    LaunchCuda(OpenTelemetryKernel, 1, kThreads, 0, stream, data);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

Status LaunchMeasureSolve(const ModelView& model, const DataView& data,
                          const BlockDescentSolveParams& p, cudaStream_t stream) {
    if (p.measure_contact_residual == 0u) return Status::Ok;
    BlockScratch s{};
    if (BindScratch(p, data.block_descent_scratch, &s) == 0u) return Status::InvalidArgument;
    const auto clear = [&](void* ptr, size_t bytes) {
        return bytes == 0u || (ptr != nullptr && FillWords(ptr, bytes, 0u, stream) == cudaSuccess);
    };
    if (!clear(data.contact_solve_metrics, size_t{p.env_count} * constraint::kContactSolveMetricCount * sizeof(uint64_t)) ||
        !clear(data.contact_solve_counts, size_t{p.env_count} * constraint::kContactSolveCountSize * sizeof(uint32_t)) ||
        !clear(data.vbd_solve_metrics, size_t{p.env_count} * 2u * sizeof(uint64_t)) ||
        !clear(data.contact_solve_worst_terms, size_t{p.env_count} * constraint::kContactSolveMetricCount *
            constraint::kContactSolveWorstColumns * sizeof(float))) return Status::Failed;
    if (LaunchWork<kThreads>(MeasureRowsKernel, s.rows, kThreads, stream, data, p, s) != cudaSuccess ||
        LaunchWork<kThreads>(MeasureWorstRowsKernel, p.env_count * constraint::kContactSolveMetricCount, kThreads,
            stream, data, p, s) != cudaSuccess ||
        LaunchWork<kThreads>(MeasureVerticesKernel, p.vertex_blocks.vertices * p.env_count,
            kThreads / 32u, stream, model, data, p) != cudaSuccess) return Status::Failed;
    return Status::Ok;
}

Status LaunchTelemetrySolve(const DataView& data, const BlockDescentSolveParams& p,
                            cudaStream_t stream) {
    if (!p.telemetry) return Status::Ok;
    BlockScratch s{};
    if (BindScratch(p, data.block_descent_scratch, &s) == 0u) return Status::InvalidArgument;
    return LaunchWork<kThreads>(TelemetrySolveKernel, std::max(s.rows, 1u), kThreads, stream,
                                data, p, s) == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace solver

void RegisterNkSolverTelemetryOps() {
    SetCudaOp(NkOp::RecordTelemetry, &OpRecordTelemetry);
}

}  // namespace nuka::phi
