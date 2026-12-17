#pragma once
// Backend-independent 2-level sparse narrow-band brick SDF binary descriptors.

#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#define NUKA_SDF_HD __host__ __device__
#else
#define NUKA_SDF_HD
#endif

namespace nuka::collision::sdf {

inline constexpr uint32_t kFineSdfBrickEdge = 8u;
inline constexpr uint32_t kFineSdfBrickVoxels =
    kFineSdfBrickEdge * kFineSdfBrickEdge * kFineSdfBrickEdge;
inline constexpr uint32_t kFineSdfL1SuperblockEdge = 4u;
inline constexpr uint32_t kFineSdfHandleFlag = 0x80000000u;
inline constexpr uint32_t kFineSdfHeaderWords = 16u;
inline constexpr uint32_t kFineSdfAuxHeaderWords = 12u;

// Packed 32-bit Level-0 coarse cell descriptor bitfields.
inline constexpr uint32_t kFineSdfEmptyBrickMask = 0x00FFFFFFu;
inline constexpr uint32_t kFineSdfCellInside = 1u << 24u;
inline constexpr uint32_t kFineSdfCellSharp = 1u << 25u;
inline constexpr uint32_t kFineSdfCellThinShell = 1u << 26u;
inline constexpr uint32_t kFineSdfCellGuardOnly = 1u << 27u;

// Per-prototype FineSdfHeader::flags bits.
inline constexpr uint32_t kFineSdfFlagPrefilteredBspline = 1u << 0u;
inline constexpr uint32_t kFineSdfFlagClosedMesh = 1u << 1u;
inline constexpr uint32_t kFineSdfFlagHybridSharpSnap = 1u << 2u;

// Per-prototype sparse brick SDF header (64 bytes, one cache line).
struct alignas(16) FineSdfHeader {
    float origin[3] = {0.0f, 0.0f, 0.0f};
    float voxel_size = 0.0f;
    float inv_voxel_size = 0.0f;
    float phi_scale = 0.0f;
    float coarse_phi_scale = 0.0f;
    float band_radius = 0.0f;
    uint32_t brick_dims[3] = {0u, 0u, 0u};
    uint32_t flags = 0u;
    uint32_t coarse_cell_offset = 0u;
    uint32_t coarse_phi_offset = 0u;
    uint32_t brick_offset = 0u;
    uint32_t occ_l0_offset = 0u;
};

static_assert(sizeof(FineSdfHeader) == 64u, "FineSdfHeader must be 64 bytes");
static_assert(std::is_trivially_copyable_v<FineSdfHeader>,
              "FineSdfHeader must be trivially copyable");

// Auxiliary per-prototype metadata for occupancy pyramid and deep-center fallback.
struct alignas(16) FineSdfAuxHeader {
    uint32_t brick_count = 0u;
    uint32_t occ_l1_offset = 0u;
    uint32_t occ_l1_dims[3] = {0u, 0u, 0u};
    uint32_t reserved = 0u;
    float local_com[3] = {0.0f, 0.0f, 0.0f};
    float bound_radius = 0.0f;
    uint32_t pad[2] = {0u, 0u};
};

static_assert(sizeof(FineSdfAuxHeader) == 48u, "FineSdfAuxHeader must be 48 bytes");
static_assert(std::is_trivially_copyable_v<FineSdfAuxHeader>,
              "FineSdfAuxHeader must be trivially copyable");

// Compact quantized signed-distance bounds per active 8^3 brick.
struct FineSdfBrickBounds {
    int16_t phi_min_q = 0;
    int16_t phi_max_q = 0;
};

static_assert(sizeof(FineSdfBrickBounds) == 4u, "FineSdfBrickBounds must be 4 bytes");
static_assert(std::is_trivially_copyable_v<FineSdfBrickBounds>,
              "FineSdfBrickBounds must be trivially copyable");

NUKA_SDF_HD inline constexpr uint32_t FineSdfBrickId(uint32_t cell) {
    return cell & kFineSdfEmptyBrickMask;
}

NUKA_SDF_HD inline constexpr bool FineSdfIsEmptyCell(uint32_t cell) {
    return FineSdfBrickId(cell) == kFineSdfEmptyBrickMask;
}

NUKA_SDF_HD inline constexpr uint32_t FineSdfPackCoarseCell(uint32_t brick_id, uint32_t flags) {
    return (brick_id & kFineSdfEmptyBrickMask) | (flags & ~kFineSdfEmptyBrickMask);
}

NUKA_SDF_HD inline constexpr uint32_t FineSdfLocalVoxelIndex(uint32_t lx, uint32_t ly,
                                                             uint32_t lz) {
    return ((lz & 7u) << 6u) | ((ly & 7u) << 3u) | (lx & 7u);
}

NUKA_SDF_HD inline constexpr uint64_t FineSdfCoarseCellCount(const FineSdfHeader& header) {
    return uint64_t{header.brick_dims[0]} * header.brick_dims[1] * header.brick_dims[2];
}

NUKA_SDF_HD inline constexpr uint64_t FineSdfCoarseCornerCount(const FineSdfHeader& header) {
    return (uint64_t{header.brick_dims[0]} + 1u) * (uint64_t{header.brick_dims[1]} + 1u) *
           (uint64_t{header.brick_dims[2]} + 1u);
}

NUKA_SDF_HD inline constexpr uint32_t FineSdfPackHandle(uint32_t index) {
    return kFineSdfHandleFlag | (index & ~kFineSdfHandleFlag);
}

NUKA_SDF_HD inline constexpr bool FineSdfIsHandle(uint32_t handle) {
    return handle != ~0u && (handle & kFineSdfHandleFlag) != 0u;
}

NUKA_SDF_HD inline constexpr uint32_t FineSdfUnpackHandle(uint32_t handle) {
    return handle & ~kFineSdfHandleFlag;
}

NUKA_SDF_HD inline constexpr uint64_t FineSdfBitWords(uint64_t bit_count) {
    return (bit_count + 63u) >> 6u;
}

}  // namespace nuka::collision::sdf
