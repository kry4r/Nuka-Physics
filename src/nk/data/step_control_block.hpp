#pragma once
// Device-visible scalar step parameters updated without rebuilding graphs.

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace nuka::nk {

inline constexpr uint32_t kStepControlFlagPerEnvGravity = 1u << 0;
inline constexpr uint32_t kStepControlFlagUniformGravity = 1u << 1;
inline constexpr uint32_t kStepControlFlagVelIters = 1u << 2;
inline constexpr uint32_t kStepControlFlagsWordIndex = 11u;

struct alignas(64) StepControlBlock {
    float gravity[3] = {0.0f, 0.0f, -9.81f};
    float dt = 1.0f / 240.0f;
    float substep_dt = 1.0f / 240.0f;
    float inv_outer_dt = 240.0f;
    uint32_t vel_iters = 32u;
    uint32_t pos_iters = 32u;
    float velocity_tolerance = 1.0e-5f;
    float pos_beta = 0.3f;
    float pos_slop = 0.001f;
    uint32_t flags = 0u;
    uint32_t reserved[4] = {};
};

static_assert(sizeof(StepControlBlock) == 64u, "StepControlBlock must fit one cache line");
static_assert(alignof(StepControlBlock) == 64u, "StepControlBlock must be 64-byte aligned");
static_assert(offsetof(StepControlBlock, flags) == kStepControlFlagsWordIndex * sizeof(uint32_t),
              "StepControlBlock::flags word index must match device atomicOr offset");
static_assert(std::is_trivially_copyable_v<StepControlBlock>,
              "StepControlBlock must be trivially copyable");

}  // namespace nuka::nk
