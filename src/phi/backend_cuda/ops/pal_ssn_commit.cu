#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/launch_grid.cuh"
#include "phi/backend_cuda/ops/pal_ssn_system.cuh"
#include "phi/backend_cuda/ops/word_spans.cuh"

namespace nuka::phi::pal {
namespace {

__device__ double RowVelocity(const NkRow& row, uint32_t slot, const DataView& data,
                             BlockDescentSolveParams p, PointMassView points,
                             const float* articulation_velocity, const float* rigid_velocity) {
    double velocity = 0.0;
    const NkRowSide sides[2] = {row.a, row.b};
    for (uint32_t endpoint = 0u; endpoint < 2u; ++endpoint) {
        const NkRowSide side = sides[endpoint];
        if (PointMassView::IsPointSide(side.kind)) velocity += points.RowVelocity(side);
        else if (side.kind == kNkSideRigid) {
            const size_t base = size_t{side.index} * kRigid;
            const Vec3 linear = rigid_velocity != nullptr
                ? Vec3{rigid_velocity[base], rigid_velocity[base + 1u], rigid_velocity[base + 2u]}
                : data.body_linear_velocity[side.index];
            const Vec3 angular = rigid_velocity != nullptr
                ? Vec3{rigid_velocity[base + 3u], rigid_velocity[base + 4u], rigid_velocity[base + 5u]}
                : data.body_angular_velocity[side.index];
            velocity += double(side.jlin.x) * linear.x + double(side.jlin.y) * linear.y +
                double(side.jlin.z) * linear.z + double(side.jang.x) * angular.x +
                double(side.jang.y) * angular.y + double(side.jang.z) * angular.z;
        }
        else if (side.kind == kNkSideArtic) {
            const auto* jacobian = static_cast<const float*>(endpoint == 0u
                ? data.chain_jacobian : data.chain_jacobian_b) + size_t{slot} * p.max_dof;
            const float* u = articulation_velocity + size_t{side.index} * p.max_dof;
            double value = 0.0;
            for (uint32_t dof = 0u; dof < p.max_dof; ++dof)
                value += double(jacobian[dof]) * u[dof];
            velocity += value;
        }
    }
    return velocity;
}

// Only bias beyond the rounding reserve starts the position pass.
struct PositionBias {
    float bias = 0.0f;
    float rounding = 0.0f;
    __device__ bool Pushes() const { return bias > rounding; }
};

// Position rows retain the gap left by physical motion, bounded by the geometric recovery.
// A velocity-solve residual alone must not generate a split position impulse.
__device__ PositionBias PositionRowBias(DataView data, BlockDescentSolveParams p, BlockScratch s,
                                        const NkRow& row, uint32_t slot, float slop) {
    const float penetration = fmaxf(data.row_penetration[slot] - slop, 0.0f);
    float physical = penetration;
    if ((row.flags & nk::nk_row_flags::kSpeculative) != 0u && s.row_contact != nullptr) {
        const uint32_t contact = s.row_contact[slot];
        const auto range = ContactRowRangeFor(data.ucontact_row_range, contact);
        const size_t point = size_t{contact} * nk::kPairDrivenPtsPerSlot + (slot - range.first) % range.points;
        const double depth = double(data.ucontact_depth[point]) - slop;
        const double reserve = double(data.row_penetration[slot]) - data.ucontact_depth[point];
        const double correction = p.position_beta * fmax(depth, 0.0) + reserve;
        const double target = fmin(depth, 0.0) + correction;
        const double velocity = RowVelocity(row, slot, data, p, PointMasses(data), data.qdot_flat, nullptr);
        const double limit = fmin(correction / p.dt, double(p.position_max_velocity));
        const double absorbed = target > 0.0 ? 0.0 : fmax(reserve, 0.0) / p.dt;
        return {float(fmin(target / p.dt - velocity, limit)), float(absorbed)};
    }
    const float correction = p.position_beta * physical + fmaxf(penetration - physical, 0.0f);
    return {fminf(correction / p.dt, p.position_max_velocity), 0.0f};
}

// Disjoint contact ranges map each normal row to its contact slot.
__global__ void MapRowContactsKernel(DataView data, BlockDescentSolveParams p, BlockScratch s) {
    const uint32_t contacts = p.env_count * p.contact_slots_per_env;
    for (uint32_t contact = blockIdx.x * blockDim.x + threadIdx.x; contact < contacts;
         contact += gridDim.x * blockDim.x) {
        const auto range = ContactRowRangeFor(data.ucontact_row_range, contact);
        const uint32_t env_first = contact / p.contact_slots_per_env * p.rows_per_env;
        for (uint32_t point = 0u; point < range.points; ++point) {
            const uint32_t row = range.first + point;
            if (row - env_first < p.contact_rows_per_env) s.row_contact[row] = contact;
        }
    }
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

__global__ void WriteBlockJointLimitImpulsesKernel(DataView data, BlockDescentSolveParams p) {
    const auto* rows = reinterpret_cast<const NkRow*>(data.urows);
    const uint64_t total_links = uint64_t{p.base_link_count} * p.env_count;
    for (uint64_t link = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; link < total_links;
         link += uint64_t{gridDim.x} * blockDim.x) {
        const uint32_t env = static_cast<uint32_t>(link / p.base_link_count);
        const uint32_t local_link = static_cast<uint32_t>(link % p.base_link_count);
        const size_t lower = size_t{env} * p.rows_per_env + p.contact_rows_per_env + size_t{local_link} * 2u;
        data.joint_limit_impulse[2u * link] =
            (rows[lower].flags & nk::nk_row_flags::kActive) != 0u ? data.lambda[lower] : 0.0f;
        data.joint_limit_impulse[2u * link + 1u] =
            (rows[lower + 1u].flags & nk::nk_row_flags::kActive) != 0u ? data.lambda[lower + 1u] : 0.0f;
    }
}


__global__ void PositionHeads(const __grid_constant__ System a, DataView data) {
    const auto& p = a.p;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < *a.s.active_count; i += gridDim.x * blockDim.x) {
        auto& h = a.s.heads[i];
        for (uint32_t t = h.first; t < h.end; ++t) a.s.live[a.s.terms[t].reverse] = 0;
        const auto& row = a.rows[h.slot];
        const uint32_t excluded = flags::kFriction | flags::kBlockTangent | flags::kVelocityOnly |
                                  flags::kMuJoCo | flags::kMaterialBlock;
        if ((row.flags & excluded) || !(row.flags & (flags::kContactNormal | flags::kJointLimit))) continue;
        const bool speculative = row.flags & flags::kSpeculative;
        const float slop = speculative ? 0 : p.position_slop;
        if (!speculative && data.row_penetration[h.slot] <= slop && !data.lambda[h.slot]) continue;
        const auto bias = PositionRowBias(data, p, a.s, row, h.slot, slop);
        h.bias = bias.bias;
        h.position = true;
        if (bias.Pushes()) atomicExch(&a.s.env[h.slot / p.rows_per_env].pushes, 1u);
    }
}

__global__ void CommitPoints(const __grid_constant__ System a, DataView data) {
    const auto& s = a.s;
    for (uint32_t id = blockIdx.x * blockDim.x + threadIdx.x; id < a.PointCount(); id += gridDim.x * blockDim.x) {
        auto& x = s.points[id];
        const bool grid = id >= a.p.total_particle_count;
        const auto i = grid ? id - a.p.total_particle_count : id;
        const uint32_t per = (grid ? a.p.total_grid_count : a.p.total_particle_count) / a.p.env_count;
        if (a.status[i / per] & kEnvStatusSolverFailure) continue;
        if (a.position) {
            (grid ? data.grid_pseudo_vel : data.particle_pseudo_vel)[i] = s.env[i / per].pushes ? x.u : Vec3{};
            continue;
        }
        (grid ? data.grid_velocity : data.particle_vel)[i] = x.u;
        if (!grid && data.particle_row_impulse) {
            Vec3 impulse{};
            for (uint32_t q = s.offsets[id]; q < s.offsets[id + 1]; ++q) {
                const auto& t = s.terms[s.reverse[q]];
                const auto& h = s.heads[t.head];
                impulse += PointTranspose(t, h.axes, h.impulse);
            }
            data.particle_row_impulse[i] = impulse;
        }
        if (a.p.position_iterations && !grid && x.mass > 0) x.mass = 1 / data.particle_inv_mass[id];
    }
}

__global__ void CommitDense(const __grid_constant__ System a, ArticulationDeviceState state, DataView data) {
    const auto& p = a.p;
    const uint32_t id = blockIdx.x;
    const auto& b = a.s.dense[id];
    const bool rigid = id < p.total_body_count;
    const uint32_t index = rigid ? id : id - p.total_body_count;
    const uint32_t env = index / ((rigid ? p.total_body_count : p.articulation_count) / p.env_count);
    const bool write = !a.position || a.s.env[env].pushes;
    const uint32_t d = threadIdx.x;
    if (rigid) {
        if (d >= kRigid || (!b.dimension && !a.position)) return;
        Vec3* v = d < 3 ? (a.position ? data.body_pseudo_linear_velocity : data.body_linear_velocity)
                        : (a.position ? data.body_pseudo_angular_velocity : data.body_angular_velocity);
        (&v[id].x)[d % 3] = write && b.dimension ? b.x[d].u : 0;
        return;
    }
    if (d >= p.max_dof) return;
    const size_t at = size_t{index} * p.max_dof + d;
    uint32_t link, component;
    const bool exists = ArticulationDofLocation(state, index, d, &link, &component);
    float velocity = 0;
    if (exists && write) {
        const auto root = p.mimic_couplings ? data.mimic_root_dof[at] : d;
        for (uint32_t j = 0; j < b.dimension; ++j)
            if (b.x[j].root == root) velocity = b.x[j].u;
        if (p.mimic_couplings) velocity *= data.mimic_root_scale[at];
    }
    if (a.position) {
        data.qdot_pseudo_flat[at] = velocity;
        if (!exists) return;
        if (component == ~0u) data.qdot_pseudo[link] = velocity;
        else reinterpret_cast<LinkSpatialVel*>(data.link_velocity_pseudo)[link].v[component] = velocity;
    } else {
        data.qdot_flat[at] = velocity;
        if (exists) DofVelocity(state, link, component) = velocity;
    }
}
}  // namespace

Status Commit(const ModelView& model, const DataView& data, System a, cudaStream_t stream) {
    const auto& p = a.p;
    if (LaunchWork(CommitPoints, p.total_particle_count + p.total_grid_count, kThreads, stream, a, data)
            != cudaSuccess) return Status::Failed;
    if (p.total_body_count || p.articulation_count) {
        const auto state = MakeArticulationDeviceState(model, data, p.base_link_count * p.env_count, p.articulation_count);
        if (a.position && p.base_link_count) {
            WordSpans clear;
            const size_t links = size_t{p.base_link_count} * p.env_count;
            clear.Fill(data.qdot_pseudo, links * sizeof(float));
            clear.Fill(data.link_velocity_pseudo, links * sizeof(LinkSpatialVel));
            if (LaunchWordSpans(clear, stream) != cudaSuccess) return Status::Failed;
        }
        LaunchCuda(CommitDense, p.total_body_count + p.articulation_count, kMaxArticulationDof, 0, stream, a, state, data);
    }
    if (!a.position && p.joint_limit_rows_per_env && data.joint_limit_impulse &&
        LaunchWork(WriteBlockJointLimitImpulsesKernel, p.base_link_count * p.env_count, kThreads, stream, data, p)
            != cudaSuccess) return Status::Failed;
    if (!a.position && p.position_iterations) {
        if (LaunchWork(MapRowContactsKernel, p.env_count * p.contact_slots_per_env, kThreads, stream, data, p, a.s)
                != cudaSuccess ||
            LaunchWork(PositionHeads, a.s.rows, kThreads, stream, a, data) != cudaSuccess) return Status::Failed;
    }
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace nuka::phi::pal
