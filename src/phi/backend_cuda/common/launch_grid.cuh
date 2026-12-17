#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "phi/backend_cuda/launch.cuh"

namespace nuka::phi {

inline constexpr uint32_t kBlockSize = 128u;

inline cudaError_t RequireCooperativeLaunch() {
    int device = -1;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    static thread_local std::vector<int> supported_devices;
    for (int supported : supported_devices) {
        if (supported == device) return cudaSuccess;
    }
    int supported = 0;
    status = cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device);
    if (status != cudaSuccess) return status;
    if (supported == 0) return cudaErrorNotSupported;
    supported_devices.push_back(device);
    return cudaSuccess;
}

// A fixed resident grid consumes device-side work counts through grid-stride loops.
template <typename Kernel>
cudaError_t ResidentGridSize(Kernel kernel, uint32_t block_size, size_t shared_bytes,
                            uint32_t work_bound, uint32_t* grid_size) {
    if (!grid_size || block_size == 0u || block_size > std::numeric_limits<int>::max() ||
        shared_bytes > std::numeric_limits<int>::max()) return cudaErrorInvalidValue;
    if (work_bound == 0u) { *grid_size = 0u; return cudaSuccess; }
    int device = -1;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    struct Capacity {
        Kernel kernel;
        int device;
        uint32_t block_size;
        size_t shared_bytes;
        uint32_t blocks;
    };
    static thread_local std::vector<Capacity> capacities;
    for (const auto& capacity : capacities) {
        if (capacity.kernel == kernel && capacity.device == device &&
            capacity.block_size == block_size && capacity.shared_bytes == shared_bytes) {
            *grid_size = std::min(work_bound, capacity.blocks);
            return cudaSuccess;
        }
    }
    cudaFuncAttributes attributes{};
    status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess) return status;
    if (shared_bytes > static_cast<size_t>(attributes.maxDynamicSharedSizeBytes)) {
        int limit = 0;
        status = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        if (status != cudaSuccess) return status;
        if (shared_bytes + attributes.sharedSizeBytes > static_cast<size_t>(limit))
            return cudaErrorInvalidConfiguration;
        status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      limit - static_cast<int>(attributes.sharedSizeBytes));
        if (status != cudaSuccess) return status;
    }
    int blocks_per_sm = 0, sm_count = 0;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel,
                                                         static_cast<int>(block_size), shared_bytes);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
    if (status != cudaSuccess) return status;
    if (blocks_per_sm <= 0 || sm_count <= 0) return cudaErrorInvalidConfiguration;
    const auto blocks = static_cast<uint32_t>(std::min<uint64_t>(
        uint64_t{static_cast<uint32_t>(blocks_per_sm)} * static_cast<uint32_t>(sm_count),
        std::numeric_limits<uint32_t>::max()));
    capacities.push_back({kernel, device, block_size, shared_bytes, blocks});
    *grid_size = std::min(work_bound, blocks);
    return cudaSuccess;
}

// Launch a resident grid-stride kernel sized for `work` items with `BlockThreads` threads.
template <uint32_t BlockThreads = kBlockSize, typename Kernel, typename... Args>
cudaError_t LaunchWork(Kernel kernel, uint32_t work, uint32_t items_per_block,
                       cudaStream_t stream, Args... args) {
    if (work == 0u) return cudaSuccess;
    uint32_t grid = 0u;
    const auto status = ResidentGridSize(
        kernel, BlockThreads, 0u, (work + items_per_block - 1u) / items_per_block, &grid);
    if (status != cudaSuccess) return status;
    LaunchCuda(kernel, dim3(grid), dim3(BlockThreads), 0u, stream, args...);
    return cudaGetLastError();
}

// Prefer the smallest shared-memory carveout that preserves kernel occupancy.
template <typename Kernel>
cudaError_t PreferCacheCarveout(Kernel kernel, uint32_t block_size, size_t shared_bytes) {
    int device = -1;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    struct Preference {
        Kernel kernel;
        int device;
        uint32_t block_size;
        size_t shared_bytes;
    };
    static thread_local std::vector<Preference> preferences;
    for (const auto& preference : preferences) {
        if (preference.kernel == kernel && preference.device == device &&
            preference.block_size == block_size && preference.shared_bytes == shared_bytes) return cudaSuccess;
    }
    int blocks_per_sm = 0, capacity = 0, reserved = 0;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel,
                                                         static_cast<int>(block_size), shared_bytes);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&capacity, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device);
    if (status != cudaSuccess) return status;
    cudaFuncAttributes attributes{};
    status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess) return status;
    const uint64_t needed = uint64_t{static_cast<uint32_t>(blocks_per_sm)} *
        (shared_bytes + attributes.sharedSizeBytes + static_cast<uint32_t>(reserved));
    const auto percent = static_cast<int>(std::min<uint64_t>(
        (needed * 100u + static_cast<uint32_t>(capacity) - 1u) / static_cast<uint32_t>(capacity), 100u));
    status = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, percent);
    if (status != cudaSuccess) return status;
    preferences.push_back({kernel, device, block_size, shared_bytes});
    return cudaSuccess;
}

// Dynamic shared memory a block can take without lowering occupancy.
template <typename Kernel>
cudaError_t SpareSharedBytes(Kernel kernel, uint32_t block_size, size_t* shared_bytes) {
    if (!shared_bytes || block_size == 0u || block_size > std::numeric_limits<int>::max())
        return cudaErrorInvalidValue;
    int device = -1;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    struct Spare {
        Kernel kernel;
        int device;
        uint32_t block_size;
        size_t bytes;
    };
    static thread_local std::vector<Spare> spares;
    for (const auto& spare : spares) {
        if (spare.kernel == kernel && spare.device == device && spare.block_size == block_size) {
            *shared_bytes = spare.bytes;
            return cudaSuccess;
        }
    }
    int blocks_per_sm = 0;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel,
                                                         static_cast<int>(block_size), 0u);
    if (status != cudaSuccess) return status;
    if (blocks_per_sm <= 0) return cudaErrorInvalidConfiguration;
    size_t bytes = 0u;
    status = cudaOccupancyAvailableDynamicSMemPerBlock(&bytes, kernel, blocks_per_sm,
                                                       static_cast<int>(block_size));
    if (status != cudaSuccess) return status;
    spares.push_back({kernel, device, block_size, bytes});
    *shared_bytes = bytes;
    return cudaSuccess;
}

// Threads giving each warp scheduler on the device one active warp.
inline cudaError_t SchedulerThreads(uint32_t* threads) {
    if (!threads) return cudaErrorInvalidValue;
    int device = -1;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    static thread_local std::vector<std::pair<int, uint32_t>> devices;
    for (const auto& known : devices) {
        if (known.first == device) { *threads = known.second; return cudaSuccess; }
    }
    int sm_count = 0, warp_size = 0;
    status = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&warp_size, cudaDevAttrWarpSize, device);
    if (status != cudaSuccess) return status;
    if (sm_count <= 0 || warp_size <= 0) return cudaErrorInvalidConfiguration;
    constexpr uint32_t kSchedulersPerSm = 4u;
    *threads = static_cast<uint32_t>(sm_count) * kSchedulersPerSm * static_cast<uint32_t>(warp_size);
    devices.emplace_back(device, *threads);
    return cudaSuccess;
}

}  // namespace nuka::phi
