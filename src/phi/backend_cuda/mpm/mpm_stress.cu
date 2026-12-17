// Implicit MLS-MPM material stress row clearing and warp emission kernels.

#include <cfloat>

#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/mpm/mpm_internal.cuh"

namespace nuka::phi {
namespace {

using namespace ::nuka::phi::mpm_detail;

// Material blocks occupy the tail of each environment's row span.
// One thread clears a block and skips an already empty head.
__global__ void MpmClearStressRowsKernel(MpmParams p, DataView data) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.env_count * p.stress_cells_per_env) return;
    const uint32_t env = i / p.stress_cells_per_env;
    const uint32_t head = env * p.rows_per_env + p.rows_per_env -
        (p.stress_cells_per_env - i % p.stress_cells_per_env) * nk::kMpmStressRowsPerCell;
    auto* const urows = reinterpret_cast<nk::NkRow*>(data.urows);
    if (urows[head].flags == 0u) return;
    for (uint32_t slot = head; slot < head + nk::kMpmStressRowsPerCell; ++slot) {
        urows[slot] = nk::NkRow{};
        data.lambda[slot] = 0.0f;
        data.row_cj_link[slot] = data.row_cj_link_b[slot] = ~0u;
        data.row_penetration[slot] = 0.0f;
    }
}

// One warp emits a material point's MLS stress block, retaining its constitutive history.
// Each gradient is V w D^-1 (xi - xp), shared by its pressure and five deviator rows.
__global__ void MpmEmitStressRowsKernel(
    MpmParams p, DataView data, uint32_t particle_count,
    const uint32_t* __restrict__ particle_ids,
    const MpmTransferInput* __restrict__ input,
    uint32_t endpoint_base, uint32_t term_base) {
    const uint32_t lane = threadIdx.x % kCudaWarpThreads;
    const uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) / kCudaWarpThreads;
    const uint32_t warps = gridDim.x * blockDim.x / kCudaWarpThreads;
    for (uint32_t slot = warp; slot < particle_count; slot += warps) {
        const uint32_t particle = particle_ids[slot];
        const uint32_t env = particle / p.particles_per_env;
        const uint32_t ordinal = particle % p.particles_per_env;
        if (ordinal >= p.stress_cells_per_env) {
            if (lane == 0u) atomicOr(&data.env_status[env], kEnvStatusInvalidEndpoint);
            continue;
        }
        const MpmTransferInput& cached = input[slot];
        const MpmPointStress volume = cached.rows;
        if (!(volume.volume > 0.0f)) continue;
        const uint32_t first = env * p.point_endpoint_terms_per_env + term_base + ordinal * kStencilNodes;
        const uint32_t lattice = min(lane / kLatticeNodes, nk::kMpmLattices - 1u);
        const uint32_t corner[3] = {lane & 1u, (lane >> 1u) & 1u, (lane >> 2u) & 1u};
        const int64_t node[3] = {HalfCellNode(cached.half_cell[0], lattice, corner[0]),
            HalfCellNode(cached.half_cell[1], lattice, corner[1]),
            HalfCellNode(cached.half_cell[2], lattice, corner[2])};
        const int64_t index = lane < kStencilNodes ? nk::MpmNodeIndex(env, lattice,
            node[0], node[1], node[2], p.grid_dims, p.nodes_per_env) : -1;
        const uint32_t emit = __ballot_sync(kFullWarpMask, index >= 0);
        const uint32_t terms = __popc(emit);
        if (index >= 0) {
            const float shift = nk::MpmLatticeOffset(lattice);
            const m::Vec3 offset{p.grid_origin[0] + (float(node[0]) + shift) * p.dx - cached.position.x,
                p.grid_origin[1] + (float(node[1]) + shift) * p.dx - cached.position.y,
                p.grid_origin[2] + (float(node[2]) + shift) * p.dx - cached.position.z};
            const uint32_t row = lattice * kStencilWidth;
            const float weight = nk::kMpmLatticeShare * cached.volume *
                cached.weight[0][row + corner[0]] * cached.weight[1][row + corner[1]] *
                cached.weight[2][row + corner[2]];
            const float* inverse = cached.inverse_moment;
            const m::Vec3 gradient = weight * m::Vec3{
                inverse[0] * offset.x + inverse[3] * offset.y + inverse[4] * offset.z,
                inverse[3] * offset.x + inverse[1] * offset.y + inverse[5] * offset.z,
                inverse[4] * offset.x + inverse[5] * offset.y + inverse[2] * offset.z};
            nk::PointEndpointTerm term;
            term.kind = nk::kNkSideGrid;
            term.index = static_cast<uint32_t>(index);
            term.column[0] = {gradient.x, 0.0f, 0.0f};
            term.column[1] = {gradient.y, 0.0f, 0.0f};
            term.column[2] = {gradient.z, 0.0f, 0.0f};
            data.point_endpoint_terms[first + __popc(emit & ((1u << lane) - 1u))] = term;
        }
        if (lane != 0u || terms == 0u) continue;
        const uint32_t endpoint = env * p.point_endpoints_per_env + endpoint_base + ordinal;
        data.point_endpoint_ranges[endpoint] = {first, terms};
        const float h = p.dt;
        const float inverse_volume = 1.0f / volume.volume;
        const float pressure = volume.pressure * inverse_volume;
        const float bulk = volume.bulk * inverse_volume;
        const uint32_t row_slot = env * p.rows_per_env + p.rows_per_env -
            p.stress_cells_per_env * nk::kMpmStressRowsPerCell + ordinal * nk::kMpmStressRowsPerCell;
        nk::NkRow row;
        row.flags = nk::nk_row_flags::kActive | nk::nk_row_flags::kVelocityOnly |
                    nk::nk_row_flags::kMaterialBlock;
        row.group_first = row_slot;
        row.group_normal_count = 1u;
        row.env = env;
        row.lower = volume.tension < FLT_MAX ? -h * volume.tension : -FLT_MAX;
        row.upper = FLT_MAX;
        // The deviator impulse norm stays within mu * lambda + friction_secondary.
        row.mu = volume.cone_slope;
        row.friction_secondary = volume.cone_offset < FLT_MAX ? h * volume.cone_offset : FLT_MAX;
        const float compliance = volume.volume / (h * h * bulk);
        if (bulk > 0.0f && isfinite(compliance)) {
            row.compliance_alpha = compliance;
            row.rhs = compliance * pressure;
        } else {
            // Without a volumetric stiffness the row holds the transferred pressure.
            row.lower = row.upper = fmaxf(h * pressure, row.lower);
        }
        row.a.kind = nk::kNkSidePointEndpoint;
        row.a.index = endpoint;
        row.a.jlin = {1.0f, 0.0f, 0.0f};
        auto* const urows = reinterpret_cast<nk::NkRow*>(data.urows);
        urows[row_slot] = row;
        const float head_impulse = fminf(fmaxf(h * pressure, row.lower), row.upper);
        data.lambda[row_slot] = head_impulse;
        // Rows of infinite compliance carry no deviator.
        const float rate = 2.0f * h * (h * volume.shear + volume.viscosity) * inverse_volume;
        const float deviator_compliance = rate > 0.0f ? volume.volume / rate : FLT_MAX;
        float impulse[nk::kMpmDeviatorComponents];
        float norm = 0.0f;
        for (uint32_t k = 0u; k < nk::kMpmDeviatorComponents; ++k) {
            impulse[k] = deviator_compliance < FLT_MAX ? -h * volume.deviator[k] * inverse_volume : 0.0f;
            norm += impulse[k] * impulse[k];
        }
        norm = sqrtf(norm);
        const float bound = row.friction_secondary < FLT_MAX
            ? fmaxf(fmaf(row.mu, head_impulse, row.friction_secondary), 0.0f) : FLT_MAX;
        const float scale = norm > bound ? bound / norm : 1.0f;
        for (uint32_t k = 0u; k < nk::kMpmDeviatorComponents; ++k) {
            nk::NkRow member;
            member.group_first = row_slot;
            member.group_normal_count = 1u;
            member.env = env;
            member.lower = -FLT_MAX;
            member.upper = FLT_MAX;
            member.compliance_alpha = deviator_compliance;
            member.rhs = deviator_compliance < FLT_MAX
                ? -deviator_compliance * volume.deviator[k] * inverse_volume : 0.0f;
            member.a = row.a;
            urows[row_slot + 1u + k] = member;
            data.lambda[row_slot + 1u + k] = impulse[k] * scale;
        }
    }
}

}  // namespace

namespace mpm_detail {

cudaError_t LaunchMpmStressRows(const MpmParams& p, const DataView& data,
                                uint32_t mpm_count, uint32_t particles_per_env,
                                const uint32_t* sorted_idx,
                                const MpmTransferInput* transfer_input,
                                cudaStream_t stream) {
    const uint32_t stress_cells = p.env_count * p.stress_cells_per_env;
    LaunchCuda(MpmClearStressRowsKernel,
               dim3((stress_cells + kMpmBlockSize - 1u) / kMpmBlockSize),
               dim3(kMpmBlockSize), 0u, stream, p, data);
    cudaError_t error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    const uint32_t surfaces = p.particle_surfaces_per_env > 0u ? p.contact_capacity : 0u;
    LaunchCuda(MpmEmitStressRowsKernel,
               dim3((mpm_count + kCellGroups - 1u) / kCellGroups),
               dim3(kMpmBlockSize), 0u, stream,
               p, data, mpm_count, sorted_idx, transfer_input,
               static_cast<uint32_t>(nk::MpmPointEndpointCount(particles_per_env, surfaces, 0u)),
               static_cast<uint32_t>(nk::MpmPointEndpointTermCount(particles_per_env, surfaces, 0u)));
    return cudaPeekAtLastError();
}

}  // namespace mpm_detail

}  // namespace nuka::phi
