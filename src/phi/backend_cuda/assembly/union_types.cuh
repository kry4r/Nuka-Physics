#pragma once
// Shared endpoint mass operators and cooked contact slot types for the CUDA solver.

#include <cstdint>

#include "math/symmetric_mat3.hpp"
#include "math/transform.hpp"
#include "math/vec3.hpp"
#include "nk/solve/nk_row.hpp"
#include "nk/solve/point_endpoint.hpp"
#include "phi/backend.hpp"   // Status / ModelView / DataView
#include "phi/backend_cuda/dynamics/articulation_types.cuh"
#include "phi/op_schema.hpp"

namespace nuka::phi::nkops {

using ::nuka::nk::Spatial6;
using ::nuka::nk::NkRow;
using ::nuka::nk::NkRowSide;
using ::nuka::nk::kNkSideArtic;
using ::nuka::nk::kNkSideParticle;
using ::nuka::nk::kNkSideRigid;
using ::nuka::nk::kNkSideStatic;
using ::nuka::nk::kNkSideGrid;
using ::nuka::nk::kNkSidePointEndpoint;

__device__ __forceinline__ float WarpSum(float value) {
    for (uint32_t offset = warpSize / 2u; offset > 0u; offset /= 2u)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return __shfl_sync(0xffffffffu, value, 0u);
}

__device__ __forceinline__ double WarpSum(double value) {
    for (uint32_t offset = warpSize / 2u; offset > 0u; offset /= 2u)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return __shfl_sync(0xffffffffu, value, 0u);
}

// Material particles and background nodes share scalar mass response with separate state.
// A world with vertex blocks gives every particle a frozen 3x3 response instead.
struct PointMassView {
    const float* particle_inv_mass = nullptr;
    math::Vec3* particle_velocity = nullptr;
    const float* grid_inv_mass = nullptr;
    math::Vec3* grid_velocity = nullptr;
    const nk::PointEndpointRange* ranges = nullptr;
    const nk::PointEndpointTerm* terms = nullptr;
    const math::SymmetricMat3* particle_response = nullptr;
    math::Vec3* particle_row_impulse = nullptr;

    struct Contribution {
        uint32_t kind;
        uint32_t index;
        math::Vec3 jacobian;
    };

    __device__ static bool IsPointSide(uint32_t kind) {
        return kind == kNkSideParticle || kind == kNkSideGrid || kind == nk::kNkSidePointEndpoint;
    }
    __device__ uint32_t Count(const NkRowSide& side) const {
        return side.kind == nk::kNkSidePointEndpoint ? ranges[side.index].count : 1u;
    }
    __device__ Contribution At(const NkRowSide& side, uint32_t term) const {
        if (side.kind != nk::kNkSidePointEndpoint) return {side.kind, side.index, side.jlin};
        const auto range = ranges[side.index];
        const auto* entries = terms + range.first;
        const auto projection = nk::ProjectPointEndpoint(entries, range.count, side.jlin);
        const auto& entry = entries[term];
        return {entry.kind, entry.index, projection.At(entries, term, side.jlin)};
    }

    __device__ const float* InverseMass(uint32_t kind) const {
        return kind == kNkSideGrid ? grid_inv_mass : particle_inv_mass;
    }
    __device__ math::Vec3* Velocity(uint32_t kind) const {
        return kind == kNkSideGrid ? grid_velocity : particle_velocity;
    }
    __device__ bool Shaped(uint32_t kind) const {
        return kind == kNkSideParticle && particle_response != nullptr;
    }
    // Velocity a unit impulse along `jacobian` gives one mass term of scalar inverse mass `inverse_mass`.
    __device__ math::Vec3 Respond(uint32_t kind, uint32_t index, math::Vec3 jacobian,
                                  float inverse_mass) const {
        return Shaped(kind) ? particle_response[index].Multiply(jacobian) : jacobian * inverse_mass;
    }
    __device__ math::Vec3 Respond(uint32_t kind, uint32_t index, math::Vec3 jacobian,
                                  float inverse_mass, float impulse) const {
        return Shaped(kind) ? particle_response[index].Multiply(jacobian) * impulse
                            : jacobian * (inverse_mass * impulse);
    }
    // Ordered velocity updates also retain their physical impulse for the vertex solve.
    __device__ void RecordImpulse(uint32_t kind, uint32_t index, math::Vec3 impulse) const {
        if (kind == kNkSideParticle && particle_row_impulse != nullptr)
            particle_row_impulse[index] += impulse;
    }
    __device__ void RecordBlockImpulse(uint32_t kind, uint32_t index, math::Vec3 a,
                                       math::Vec3 b, math::Vec3 c, math::Vec3 impulse) const {
        RecordImpulse(kind, index, a * impulse.x + b * impulse.y + c * impulse.z);
    }
    // u^T W v of one mass term.
    __device__ float Quad(uint32_t kind, uint32_t index, math::Vec3 u, math::Vec3 v) const {
        if (Shaped(kind)) return u.Dot(particle_response[index].Multiply(v));
        const float* inv_mass = InverseMass(kind);
        return inv_mass != nullptr ? inv_mass[index] * u.Dot(v) : 0.0f;
    }
    // Projected velocities accumulate before rounding, including cancellation between endpoint terms.
    __device__ double RowVelocity(const NkRowSide& side) const {
        double result = 0.0;
        if (side.kind != nk::kNkSidePointEndpoint) {
            const auto* velocity = Velocity(side.kind);
            if (velocity != nullptr) {
                const auto v = velocity[side.index];
                result = double(side.jlin.x) * v.x + double(side.jlin.y) * v.y + double(side.jlin.z) * v.z;
            }
            return result;
        }
        const nk::PointEndpointRange range = ranges[side.index];
        const auto* entries = terms + range.first;
        const auto projection = nk::ProjectPointEndpoint(entries, range.count, side.jlin);
#pragma unroll 4
        for (uint32_t i = 0u; i < range.count; ++i) {
            const auto& entry = entries[i];
            const auto* velocity = Velocity(entry.kind);
            if (velocity != nullptr) {
                const auto j = projection.At(entries, i, side.jlin);
                const auto v = velocity[entry.index];
                result += double(j.x) * v.x + double(j.y) * v.y + double(j.z) * v.z;
            }
        }
        return result;
    }
    __device__ float RowVelocityWarp(const NkRowSide& side, uint32_t lane) const {
        const uint32_t count = Count(side);
        if (count == 1u) {
            const auto term = At(side, 0u);
            const auto* velocity = Velocity(term.kind);
            return velocity != nullptr ? term.jacobian.Dot(velocity[term.index]) : 0.0f;
        }
        float result = 0.0f;
        for (uint32_t i = lane; i < count; i += warpSize) {
            const auto term = At(side, i);
            const auto* velocity = Velocity(term.kind);
            if (velocity != nullptr) result += term.jacobian.Dot(velocity[term.index]);
        }
        return WarpSum(result);
    }
    __device__ float Coupling(const NkRowSide& lhs, const NkRowSide& rhs) const {
        float result = 0.0f;
        uint32_t i = 0u, j = 0u;
        const uint32_t lhs_count = Count(lhs), rhs_count = Count(rhs);
        while (i < lhs_count && j < rhs_count) {
            const auto a = At(lhs, i);
            const auto b = At(rhs, j);
            const uint64_t a_key = (uint64_t{a.kind} << 32u) | a.index;
            const uint64_t b_key = (uint64_t{b.kind} << 32u) | b.index;
            if (a_key == b_key) result += Quad(a.kind, a.index, a.jacobian, b.jacobian);
            if (a_key <= b_key) ++i;
            if (b_key <= a_key) ++j;
        }
        return result;
    }
    __device__ PointMassView Pseudo(math::Vec3* particle_pseudo, math::Vec3* grid_pseudo) const {
        auto result = *this;
        result.particle_velocity = particle_pseudo;
        result.grid_velocity = grid_pseudo;
        result.particle_row_impulse = nullptr;
        return result;
    }
};

// Every solve stage sees particles through the response the vertex blocks froze for the step.
__host__ __device__ inline PointMassView PointMasses(const DataView& data) {
    return {data.particle_inv_mass, data.particle_vel, data.grid_inv_mass, data.grid_velocity,
            data.point_endpoint_ranges, data.point_endpoint_terms, data.particle_response,
            data.particle_row_impulse};
}

// Contact rows at or past the bound are empty in this and the previous pair-driven assembly and
// hold cleared values; extent stores each assembly's row end plus one, and 0 leaves it open.
__device__ __forceinline__ uint32_t ContactRowBound(const uint32_t* extent, uint32_t env,
                                                    uint32_t contact_rows) {
    if (extent == nullptr) return contact_rows;
    const uint32_t previous = extent[2u * env], current = extent[2u * env + 1u];
    return previous == 0u || current == 0u ? contact_rows
                                            : min(max(previous, current) - 1u, contact_rows);
}

}  // namespace nuka::phi::nkops
