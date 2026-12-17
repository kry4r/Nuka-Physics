#pragma once

#include <cstdint>

namespace nuka::phi::nkops {

inline constexpr uint64_t kScratchAlignment = 256u;

inline __host__ __device__ uint64_t AlignScratchBytes(uint64_t bytes) {
    return (bytes + (kScratchAlignment - 1u)) & ~(kScratchAlignment - 1u);
}

struct ScratchCursor {
    uint64_t offset = 0u;

    __host__ __device__ uint64_t Reserve(uint64_t bytes) {
        const uint64_t start = AlignScratchBytes(offset);
        offset = AlignScratchBytes(start + bytes);
        return start;
    }
};

}  // namespace nuka::phi::nkops
