#pragma once
// Backend-independent descriptors for bilateral closed-loop constraints.

#include <cstdint>
#include <type_traits>

#include "math/transform.hpp"
#include "math/vec3.hpp"
#include "nk/solve/nk_row.hpp"

namespace nuka::nk {

enum class LoopConstraintKind : uint8_t {
    Connect = 0,
    DistanceRod = 1,
    Revolute = 3,
    Weld = 6,
};

namespace loop_flags {
inline constexpr uint8_t kActive = 1u << 0;
}  // namespace loop_flags

constexpr uint32_t LoopConstraintRowCount(LoopConstraintKind kind) {
    switch (kind) {
        case LoopConstraintKind::Connect: return 3u;
        case LoopConstraintKind::DistanceRod: return 1u;
        case LoopConstraintKind::Revolute: return 5u;
        case LoopConstraintKind::Weld: return 6u;
    }
    return 0u;
}

inline constexpr uint32_t kLoopConstraintWords = 40u;

// Packed per-template closed-loop descriptor shared across all environments.
struct alignas(16) LoopConstraintDesc {
    uint32_t side_a_kind = kNkSideStatic;
    uint32_t side_a_index = ~0u;
    uint32_t side_a_artic = ~0u;
    uint32_t side_b_kind = kNkSideStatic;
    uint32_t side_b_index = ~0u;
    uint32_t side_b_artic = ~0u;
    uint32_t lca_local_link = ~0u;
    uint32_t row_offset = 0u;
    uint8_t type = 0u;
    uint8_t row_count = 0u;
    uint8_t law_source = 0u;
    uint8_t flags = 0u;
    math::Transform frame_a = math::Transform::Identity();
    math::Transform frame_b = math::Transform::Identity();
    math::Vec3 axis_a{0.0f, 0.0f, 1.0f};
    math::Vec3 axis_b{0.0f, 0.0f, 1.0f};
    float rest_length = 0.0f;
    float torquescale = 1.0f;
    float regularization = 0.0f;
    float solref[2] = {0.02f, 1.0f};
    float solimp[5] = {0.9f, 0.95f, 0.001f, 0.5f, 2.0f};
    uint32_t reserved = 0u;
};

static_assert(sizeof(LoopConstraintDesc) == kLoopConstraintWords * sizeof(uint32_t),
              "LoopConstraintDesc must match loop_constraints elem word stride");
static_assert(std::is_trivially_copyable_v<LoopConstraintDesc>,
              "LoopConstraintDesc must be trivially copyable");

}  // namespace nuka::nk
