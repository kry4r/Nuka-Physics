#pragma once

#include <cstdint>

namespace nuka::phi::nkops {

// Pack a non-negative float metric and inverted index so uint64 max breaks ties deterministically.
__forceinline__ __device__ unsigned long long PackMetric(float value, uint32_t index) {
    return (static_cast<unsigned long long>(__float_as_uint(value)) << 32u) | (~index);
}

__forceinline__ __device__ float PackedMetricValue(uint64_t packed) {
    return __uint_as_float(static_cast<uint32_t>(packed >> 32u));
}

__forceinline__ __device__ uint32_t PackedMetricIndex(uint64_t packed) {
    return ~static_cast<uint32_t>(packed);
}

__forceinline__ __device__ uint64_t MaxPackedMetric(uint64_t a, uint64_t b) {
    return a > b ? a : b;
}

__forceinline__ __device__ void AtomicMaxPackedMetric(uint64_t* dst, float value, uint32_t index) {
    atomicMax(reinterpret_cast<unsigned long long*>(dst), PackMetric(value, index));
}

}  // namespace nuka::phi::nkops
