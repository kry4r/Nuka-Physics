#pragma once
// Host-CPU BVH-accelerated narrow-band Fine-SDF baker and binary SDF1 cache I/O.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "collision/sdf/fine_sdf_eval.hpp"
#include "collision/sdf/fine_sdf_types.hpp"

namespace nuka::collision::sdf {

struct FineSdfParams {
    float voxel_size = 0.0f;
    uint32_t target_resolution = 128u;
    uint32_t band_voxels = 4u;
    uint32_t guard_voxels = 2u;
    uint32_t max_brick_dim = 64u;
    bool prefilter_bspline = true;
    bool hybrid_sharp_snap = false;
    float shell_thickness = 0.0f;
};

struct FineSdfData {
    FineSdfHeader header{};
    FineSdfAuxHeader aux{};
    std::vector<uint32_t> coarse_cells;
    std::vector<int16_t> coarse_phi;
    std::vector<FineSdfBrickBounds> brick_bounds;
    std::vector<uint64_t> occupancy_l1;
    std::vector<uint64_t> occupancy_l0;
    std::vector<int16_t> bricks;

    bool Empty() const { return bricks.empty(); }
    uint32_t BrickCount() const { return aux.brick_count; }
    uint64_t MemoryBytes() const;
    FineSdfGridView View() const;
};

class FineSdfBakeBackend {
public:
    virtual ~FineSdfBakeBackend() = default;
    virtual FineSdfData Bake(const float* vertices, uint32_t vertex_count,
                             const uint32_t* indices, uint32_t triangle_count,
                             const FineSdfParams& params) const = 0;
    virtual std::string CacheKey(const float* vertices, uint32_t vertex_count,
                                 const uint32_t* indices, uint32_t triangle_count,
                                 const FineSdfParams& params) const = 0;
};

class CpuFineSdfBakeBackend final : public FineSdfBakeBackend {
public:
    FineSdfData Bake(const float* vertices, uint32_t vertex_count,
                     const uint32_t* indices, uint32_t triangle_count,
                     const FineSdfParams& params) const override;
    std::string CacheKey(const float* vertices, uint32_t vertex_count,
                         const uint32_t* indices, uint32_t triangle_count,
                         const FineSdfParams& params) const override;
};

const FineSdfBakeBackend& DefaultFineSdfBakeBackend();

FineSdfData BakeFineSdf(const float* vertices, uint32_t vertex_count,
                        const uint32_t* indices, uint32_t triangle_count,
                        const FineSdfParams& params = {});

std::string ComputeFineSdfCacheKey(const float* vertices, uint32_t vertex_count,
                                   const uint32_t* indices, uint32_t triangle_count,
                                   const FineSdfParams& params = {});

std::vector<uint8_t> EncodeFineSdf(const FineSdfData& data);
bool DecodeFineSdf(const uint8_t* bytes, size_t size, FineSdfData* out);
bool SaveFineSdfFile(const std::string& path, const FineSdfData& data);
bool LoadFineSdfFile(const std::string& path, FineSdfData* out);

}  // namespace nuka::collision::sdf
