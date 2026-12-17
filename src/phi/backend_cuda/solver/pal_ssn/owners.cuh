#pragma once

#include "phi/backend_cuda/solver/pal_ssn/system.cuh"

namespace nuka::phi::pal {

template<bool warp, class Data>
__device__ inline void LoadOwner(const System& a, const ArticulationDeviceState& state, const Data& data,
                                 uint32_t i, uint32_t lane, uint32_t* roots, uint32_t& dimension,
                                 float* shared_inertia = nullptr, float* shared_factor = nullptr,
                                 float* shared_mass = nullptr, Coordinate* shared_x = nullptr) {
    const auto& p = a.p;
    const auto& s = a.s;
    const bool rigid = i < p.total_body_count;
    const uint32_t index = rigid ? i : i - p.total_body_count;
    const uint32_t stride = rigid ? kRigid : p.max_dof;
    const size_t offset = rigid ? size_t{i} * stride : size_t{p.total_body_count} * kRigid + size_t{index} * stride;
    const size_t start = rigid ? size_t{i} * stride * stride :
        size_t{p.total_body_count} * kRigid * kRigid + size_t{index} * stride * stride;
    Dense b{0, shared_x ? shared_x : s.coordinates + offset,
            shared_mass ? shared_mass : s.mass + start,
            shared_factor ? shared_factor : s.factor + start + offset,
            shared_inertia ? shared_inertia : s.inertia + start + offset, nullptr, false};
    if (rigid) {
        if (lane) return;
        const float inv = data.body_inv_mass[i];
        if (inv == 0.0f && s.counts[p.total_particle_count + i] == 0) {
            s.dense[i] = b;
            return;
        }
        SymmetricMat3 inertia{};
        if (!(inv >= 0 && inv <= FLT_MAX) || (inv && !vbd::Invert(data.body_world_inv_inertia[i], 0, &inertia))) {
            a.Fail(i / (p.total_body_count / p.env_count), p.total_particle_count + i, nk::BlockSolveFailure::InvalidMass);
            s.dense[i] = b;
            return;
        }
        b.dimension = inv > 0 ? kRigid : 0;
        Vec3 linear = data.body_linear_velocity[i], angular = data.body_angular_velocity[i];
        for (uint32_t j = 0; j < kRigid; ++j) {
            b.x[j].root = j;
            b.x[j].tail = 0;
            b.x[j].u = b.x[j].free = j < 3 ? (&linear.x)[j] : (&angular.x)[j - 3];
            if (!inv) continue;
            for (uint32_t k = 0; k < kRigid; ++k) {
                const Vec3 axis{float(k == 3), float(k == 4), float(k == 5)};
                const auto col = inertia.Multiply(axis);
                b.mass[j * kRigid + k] = j < 3 ? (k == j && inv ? 1 / inv : 0) : (&col.x)[j - 3];
            }
        }
        s.dense[i] = b;
        return;
    }
    const size_t base = size_t{index} * stride;
    float qdot = 0.0f;
    if (lane < stride) {
        uint32_t link, component;
        const bool exists = ArticulationDofLocation(state, index, lane, &link, &component);
        qdot = exists ? DofVelocity(state, link, component) : 0.0f;
        data.qdot_flat[base + lane] = qdot;
        roots[lane] = exists && (!p.mimic_couplings || data.mimic_root_dof[base + lane] == lane) ? lane : ~0u;
    }
    if constexpr (warp) __syncwarp();
    else __syncthreads();
    if (!lane) {
        dimension = 0;
        for (uint32_t j = 0; j < stride; ++j)
            if (roots[j] != ~0u) roots[dimension++] = j;
        b.dimension = dimension;
        s.dense[i] = b;
    }
    if constexpr (warp) __syncwarp();
    else __syncthreads();
    float sh_q = 0.0f;
    if constexpr (warp) {
        sh_q = __shfl_sync(~0u, qdot, lane < dimension ? roots[lane] : 0u);
    }
    if (lane < dimension) {
        b.x[lane].root = roots[lane];
        b.x[lane].tail = 0;
        b.x[lane].u = b.x[lane].free = warp ? sh_q : data.qdot_flat[base + roots[lane]];
    }
    const float* m = (p.mimic_couplings ? data.m_reduced : data.m) + base * stride;
    if (dimension == stride) {
        const uint32_t step = warp ? warpSize : blockDim.x;
        for (uint32_t at = lane; at < dimension * dimension; at += step) b.mass[at] = m[at];
    } else if (lane < dimension) {
        for (uint32_t j = 0; j < dimension; ++j)
            b.mass[lane * dimension + j] = m[roots[lane] * stride + roots[j]];
    }
}

template<class Data>
__device__ inline void StoreOwner(const System& a, const ArticulationDeviceState& state, const Data& data,
                                  uint32_t id, uint32_t d) {
    const auto& p = a.p;
    const auto& b = a.s.dense[id];
    const bool rigid = id < p.total_body_count;
    const uint32_t index = rigid ? id : id - p.total_body_count;
    const uint32_t env = index / ((rigid ? p.total_body_count : p.articulation_count) / p.env_count);
    const bool write = !a.position || a.s.env[env].pushes;
    if (rigid) {
        if (d >= kRigid || !b.dimension) return;
        Vec3* v = d < 3 ? (a.position ? data.body_pseudo_linear_velocity : data.body_linear_velocity)
                        : (a.position ? data.body_pseudo_angular_velocity : data.body_angular_velocity);
        (&v[id].x)[d % 3] = write ? b.x[d].u : 0;
        return;
    }
    if (d >= p.max_dof) return;
    const size_t at = size_t{index} * p.max_dof + d;
    uint32_t link, component;
    const bool exists = ArticulationDofLocation(state, index, d, &link, &component);
    float velocity = 0;
    if (exists && write) {
        if (!p.mimic_couplings && b.dimension == p.max_dof) velocity = b.x[d].u;
        else {
            const auto root = p.mimic_couplings ? data.mimic_root_dof[at] : d;
            for (uint32_t j = 0; j < b.dimension; ++j)
                if (b.x[j].root == root) velocity = b.x[j].u;
            if (p.mimic_couplings) velocity *= data.mimic_root_scale[at];
        }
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

template<bool HasPoints = true, class Data>
__device__ inline double RowVelocity(const NkRow& row, uint32_t slot, const Data& data,
                             BlockDescentSolveParams p, PointMassView points,
                             const float* articulation_velocity, const float* rigid_velocity) {
    double velocity = 0.0;
    const NkRowSide sides[2] = {row.a, row.b};
    for (uint32_t endpoint = 0u; endpoint < 2u; ++endpoint) {
        const NkRowSide side = sides[endpoint];
        if (HasPoints && PointMassView::IsPointSide(side.kind)) velocity += points.RowVelocity(side);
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
template<bool HasPoints = true, class Data>
__device__ inline PositionBias PositionRowBias(const Data& data, const Params& p, const BlockScratch& s,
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
        PointMassView pm{};
        if constexpr (HasPoints) pm = PointMasses(data);
        const double velocity = RowVelocity<HasPoints>(row, slot, data, p, pm, data.qdot_flat, nullptr);
        const double limit = fmin(correction / p.dt, double(p.position_max_velocity));
        const double absorbed = target > 0.0 ? 0.0 : fmax(reserve, 0.0) / p.dt;
        return {float(fmin(target / p.dt - velocity, limit)), float(absorbed)};
    }
    const float correction = p.position_beta * physical + fmaxf(penetration - physical, 0.0f);
    return {fminf(correction / p.dt, p.position_max_velocity), 0.0f};
}

template<bool HasPoints = true, class Data>
__device__ inline bool PositionHead(const System& a, const Data& data, Head& h) {
    const auto& p = a.p;
    const bool cached = (h.hflags & kHeadCached) != 0;
    if (cached && !(h.hflags & kHeadPosEligible)) return false;
    bool bilateral = (h.hflags & kHeadBilateral) != 0;
    bool speculative = (h.hflags & kHeadSpeculative) != 0;
    if (cached && !bilateral && !speculative &&
        data.row_penetration[h.slot] <= p.position_slop && !data.lambda[h.slot])
        return false;
    const auto& row = a.rows[h.slot];
    if (!cached) {
        const uint32_t excluded = flags::kBlockTangent | flags::kVelocityOnly |
                                  flags::kMuJoCo | flags::kMaterialBlock;
        if ((row.flags & excluded) ||
            !(row.flags & (flags::kContactNormal | flags::kJointLimit |
                           flags::kBilateralLoop | flags::kTendonLimit)))
            return false;
        bilateral = (row.flags & flags::kBilateralLoop) != 0;
        speculative = (row.flags & flags::kSpeculative) != 0;
        if (!bilateral && !speculative &&
            data.row_penetration[h.slot] <= p.position_slop && !data.lambda[h.slot])
            return false;
    }
    if (bilateral) {
        const float err = data.row_penetration[h.slot];
        const float raw = -p.loop_position_beta * err / p.dt;
        h.rhs.x = fmaxf(-p.position_max_velocity, fminf(p.position_max_velocity, raw));
        h.hflags |= kHeadPosition | kHeadBilateral;
        return fabsf(err) > p.loop_position_slop;
    }
    const float slop = speculative ? 0 : p.position_slop;
    const auto bias = PositionRowBias<HasPoints>(data, p, a.s, row, h.slot, slop);
    h.rhs.x = bias.bias;
    h.hflags |= kHeadPosition;
    return bias.Pushes();
}

}  // namespace nuka::phi::pal
