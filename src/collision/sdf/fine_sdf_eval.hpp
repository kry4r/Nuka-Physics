#pragma once
// Backend-independent C2 tricubic B-spline evaluator over sparse 8^3 int16 bricks.

#include <cmath>
#include <cstdint>

#include "collision/mesh_surface_types.hpp"
#include "collision/sdf/fine_sdf_types.hpp"
#include "math/symmetric_mat3.hpp"
#include "math/vec3.hpp"

#if defined(__CUDA_ARCH__)
#define NUKA_FSDF_LOAD(ptr) __ldg(ptr)
#else
#define NUKA_FSDF_LOAD(ptr) (*(ptr))
#endif

namespace nuka::collision::sdf {

struct FineSdfGridView {
    FineSdfHeader header{};
    FineSdfAuxHeader aux{};
    const uint32_t* coarse_cells = nullptr;
    const int16_t* coarse_phi = nullptr;
    const FineSdfBrickBounds* brick_bounds = nullptr;
    const uint64_t* occupancy_l1 = nullptr;
    const uint64_t* occupancy_l0 = nullptr;
    const int16_t* bricks = nullptr;
};

struct FineSdfSample {
    float phi = 0.0f;
    math::Vec3 grad{};
    math::SymmetricMat3 hessian{};
    uint32_t cell_flags = 0u;
    uint32_t brick_linear_idx = ~0u;
    bool in_fine_band = false;
    bool valid = false;
};

NUKA_SDF_HD inline bool FineSdfGridValid(const FineSdfGridView& g) {
    return g.coarse_cells != nullptr && g.coarse_phi != nullptr &&
           g.header.voxel_size > 0.0f && g.header.inv_voxel_size > 0.0f &&
           g.header.brick_dims[0] > 0u && g.header.brick_dims[1] > 0u &&
           g.header.brick_dims[2] > 0u;
}

NUKA_SDF_HD inline int32_t FineSdfFloorInt(float x) {
    const int32_t i = static_cast<int32_t>(x);
    return (static_cast<float>(i) > x) ? (i - 1) : i;
}

NUKA_SDF_HD inline uint32_t FineSdfCoarseCellIndex(const FineSdfHeader& h,
                                                   uint32_t bx, uint32_t by, uint32_t bz) {
    return (bz * h.brick_dims[1] + by) * h.brick_dims[0] + bx;
}

NUKA_SDF_HD inline bool FineSdfOccupancyL1Bit(const FineSdfGridView& g,
                                              uint32_t sx, uint32_t sy, uint32_t sz) {
    if (!g.occupancy_l1) return true;
    const uint32_t bit = (sz * g.aux.occ_l1_dims[1] + sy) * g.aux.occ_l1_dims[0] + sx;
    return ((NUKA_FSDF_LOAD(g.occupancy_l1 + (bit >> 6u)) >> (bit & 63u)) & 1ull) != 0ull;
}

NUKA_SDF_HD inline bool FineSdfOccupancyL0Bit(const FineSdfGridView& g, uint32_t cell_idx) {
    if (!g.occupancy_l0) return !FineSdfIsEmptyCell(NUKA_FSDF_LOAD(g.coarse_cells + cell_idx));
    return ((NUKA_FSDF_LOAD(g.occupancy_l0 + (cell_idx >> 6u)) >> (cell_idx & 63u)) & 1ull) != 0ull;
}

// Patch-stable feature ID encoding coarse brick index and normal octant.
NUKA_SDF_HD inline uint32_t FineSdfMakePatchFeature(uint32_t brick_linear_idx,
                                                    const math::Vec3& local_normal) {
    const uint32_t octant = (local_normal.x >= 0.0f ? 1u : 0u) |
                            (local_normal.y >= 0.0f ? 2u : 0u) |
                            (local_normal.z >= 0.0f ? 4u : 0u);
    return 0x40000000u | (octant << 24u) | (brick_linear_idx & 0x00FFFFFFu);
}

NUKA_SDF_HD inline void FineSdfBsplineWeights(float t, float w[4], float dw[4], float d2w[4]) {
    const float omt = 1.0f - t;
    const float t2 = t * t;
    const float t3 = t2 * t;
    constexpr float kInv6 = 1.0f / 6.0f;
    w[0] = kInv6 * omt * omt * omt;
    w[1] = kInv6 * (3.0f * t3 - 6.0f * t2 + 4.0f);
    w[2] = kInv6 * (-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f);
    w[3] = kInv6 * t3;

    dw[0] = -0.5f * omt * omt;
    dw[1] = 0.5f * (3.0f * t2 - 4.0f * t);
    dw[2] = 0.5f * (-3.0f * t2 + 2.0f * t + 1.0f);
    dw[3] = 0.5f * t2;

    d2w[0] = omt;
    d2w[1] = 3.0f * t - 2.0f;
    d2w[2] = 1.0f - 3.0f * t;
    d2w[3] = t;
}

NUKA_SDF_HD inline float FineSdfReadCoarseCorner(const FineSdfGridView& g,
                                                 int32_t cx, int32_t cy, int32_t cz) {
    const int32_t nx = static_cast<int32_t>(g.header.brick_dims[0]);
    const int32_t ny = static_cast<int32_t>(g.header.brick_dims[1]);
    const int32_t nz = static_cast<int32_t>(g.header.brick_dims[2]);
    const uint32_t sx = static_cast<uint32_t>(nx + 1);
    const uint32_t sy = static_cast<uint32_t>(ny + 1);
    // Linear ghost reflection preserves exact linear reproduction at domain edges.
    auto axis_taps = [](int32_t c, int32_t n, uint32_t idx[2], float w[2]) -> uint32_t {
        if (c < 0 && n >= 1) {
            idx[0] = 0u; idx[1] = 1u; w[0] = 2.0f; w[1] = -1.0f;
            return 2u;
        }
        if (c > n && n >= 1) {
            idx[0] = static_cast<uint32_t>(n); idx[1] = static_cast<uint32_t>(n - 1);
            w[0] = 2.0f; w[1] = -1.0f;
            return 2u;
        }
        idx[0] = static_cast<uint32_t>(c < 0 ? 0 : (c > n ? n : c));
        idx[1] = 0u; w[0] = 1.0f; w[1] = 0.0f;
        return 1u;
    };
    uint32_t ix[2], iy[2], iz[2];
    float wx[2], wy[2], wz[2];
    const uint32_t tx = axis_taps(cx, nx, ix, wx);
    const uint32_t ty = axis_taps(cy, ny, iy, wy);
    const uint32_t tz = axis_taps(cz, nz, iz, wz);
    float acc = 0.0f;
    for (uint32_t k = 0u; k < tz; ++k) {
        const uint32_t zoff = iz[k] * sy;
        for (uint32_t j = 0u; j < ty; ++j) {
            const uint32_t yzoff = (zoff + iy[j]) * sx;
            const float wyz = wz[k] * wy[j];
            for (uint32_t i = 0u; i < tx; ++i) {
                acc += wyz * wx[i] * static_cast<float>(NUKA_FSDF_LOAD(g.coarse_phi + yzoff + ix[i]));
            }
        }
    }
    return acc;
}

NUKA_SDF_HD inline float FineSdfEvalCoarseTrilinear(const FineSdfGridView& g,
                                                    const math::Vec3& p) {
    const float inv_H = g.header.inv_voxel_size * 0.125f;
    const float gx = (p.x - g.header.origin[0]) * inv_H;
    const float gy = (p.y - g.header.origin[1]) * inv_H;
    const float gz = (p.z - g.header.origin[2]) * inv_H;
    const int32_t max_x = static_cast<int32_t>(g.header.brick_dims[0]) - 1;
    const int32_t max_y = static_cast<int32_t>(g.header.brick_dims[1]) - 1;
    const int32_t max_z = static_cast<int32_t>(g.header.brick_dims[2]) - 1;
    int32_t ix = FineSdfFloorInt(gx);
    int32_t iy = FineSdfFloorInt(gy);
    int32_t iz = FineSdfFloorInt(gz);
    ix = ix < 0 ? 0 : (ix > max_x ? max_x : ix);
    iy = iy < 0 ? 0 : (iy > max_y ? max_y : iy);
    iz = iz < 0 ? 0 : (iz > max_z ? max_z : iz);
    const float tx = fmaxf(0.0f, fminf(1.0f, gx - static_cast<float>(ix)));
    const float ty = fmaxf(0.0f, fminf(1.0f, gy - static_cast<float>(iy)));
    const float tz = fmaxf(0.0f, fminf(1.0f, gz - static_cast<float>(iz)));
    const uint32_t sx = g.header.brick_dims[0] + 1u;
    const uint32_t sy = g.header.brick_dims[1] + 1u;
    const uint32_t base = (static_cast<uint32_t>(iz) * sy + static_cast<uint32_t>(iy)) * sx +
                          static_cast<uint32_t>(ix);
    const float c000 = static_cast<float>(NUKA_FSDF_LOAD(g.coarse_phi + base));
    const float c100 = static_cast<float>(NUKA_FSDF_LOAD(g.coarse_phi + base + 1u));
    const float c010 = static_cast<float>(NUKA_FSDF_LOAD(g.coarse_phi + base + sx));
    const float c110 = static_cast<float>(NUKA_FSDF_LOAD(g.coarse_phi + base + sx + 1u));
    const uint32_t zstep = sx * sy;
    const float c001 = static_cast<float>(NUKA_FSDF_LOAD(g.coarse_phi + base + zstep));
    const float c101 = static_cast<float>(NUKA_FSDF_LOAD(g.coarse_phi + base + zstep + 1u));
    const float c011 = static_cast<float>(NUKA_FSDF_LOAD(g.coarse_phi + base + zstep + sx));
    const float c111 = static_cast<float>(NUKA_FSDF_LOAD(g.coarse_phi + base + zstep + sx + 1u));
    const float c00 = c000 + (c100 - c000) * tx;
    const float c10 = c010 + (c110 - c010) * tx;
    const float c01 = c001 + (c101 - c001) * tx;
    const float c11 = c011 + (c111 - c011) * tx;
    const float c0 = c00 + (c10 - c00) * ty;
    const float c1 = c01 + (c11 - c01) * ty;
    return (c0 + (c1 - c0) * tz) * g.header.coarse_phi_scale;
}

template <bool ComputeHessian = false>
NUKA_SDF_HD inline FineSdfSample FineSdfEvalCoarseC2(const FineSdfGridView& g,
                                                     const math::Vec3& p) {
    FineSdfSample out{};
    if (!FineSdfGridValid(g)) return out;
    const float inv_H = g.header.inv_voxel_size * 0.125f;
    const float gx = (p.x - g.header.origin[0]) * inv_H;
    const float gy = (p.y - g.header.origin[1]) * inv_H;
    const float gz = (p.z - g.header.origin[2]) * inv_H;
    const int32_t max_x = static_cast<int32_t>(g.header.brick_dims[0]) - 1;
    const int32_t max_y = static_cast<int32_t>(g.header.brick_dims[1]) - 1;
    const int32_t max_z = static_cast<int32_t>(g.header.brick_dims[2]) - 1;
    int32_t ix = FineSdfFloorInt(gx);
    int32_t iy = FineSdfFloorInt(gy);
    int32_t iz = FineSdfFloorInt(gz);
    ix = ix < 0 ? 0 : (ix > max_x ? max_x : ix);
    iy = iy < 0 ? 0 : (iy > max_y ? max_y : iy);
    iz = iz < 0 ? 0 : (iz > max_z ? max_z : iz);
    const float u = fmaxf(0.0f, fminf(1.0f, gx - static_cast<float>(ix)));
    const float v = fmaxf(0.0f, fminf(1.0f, gy - static_cast<float>(iy)));
    const float w = fmaxf(0.0f, fminf(1.0f, gz - static_cast<float>(iz)));

    float wx[4], dwx[4], d2wx[4];
    float wy[4], dwy[4], d2wy[4];
    float wz[4], dwz[4], d2wz[4];
    FineSdfBsplineWeights(u, wx, dwx, d2wx);
    FineSdfBsplineWeights(v, wy, dwy, d2wy);
    FineSdfBsplineWeights(w, wz, dwz, d2wz);

    float val = 0.0f, gx_acc = 0.0f, gy_acc = 0.0f, gz_acc = 0.0f;
    float hxx = 0.0f, hyy = 0.0f, hzz = 0.0f, hxy = 0.0f, hxz = 0.0f, hyz = 0.0f;

    for (int32_t c = 0; c < 4; ++c) {
        float uy = 0.0f, uy_x = 0.0f, uy_y = 0.0f;
        float uy_xx = 0.0f, uy_xy = 0.0f, uy_yy = 0.0f;
        const int32_t cz = iz - 1 + c;
        for (int32_t b = 0; b < 4; ++b) {
            float vx = 0.0f, vx_x = 0.0f, vx_xx = 0.0f;
            const int32_t cy = iy - 1 + b;
            for (int32_t a = 0; a < 4; ++a) {
                const float s = FineSdfReadCoarseCorner(g, ix - 1 + a, cy, cz);
                vx += wx[a] * s;
                vx_x += dwx[a] * s;
                if constexpr (ComputeHessian) vx_xx += d2wx[a] * s;
            }
            uy += wy[b] * vx;
            uy_x += wy[b] * vx_x;
            uy_y += dwy[b] * vx;
            if constexpr (ComputeHessian) {
                uy_xx += wy[b] * vx_xx;
                uy_xy += dwy[b] * vx_x;
                uy_yy += d2wy[b] * vx;
            }
        }
        val += wz[c] * uy;
        gx_acc += wz[c] * uy_x;
        gy_acc += wz[c] * uy_y;
        gz_acc += dwz[c] * uy;
        if constexpr (ComputeHessian) {
            hxx += wz[c] * uy_xx;
            hyy += wz[c] * uy_yy;
            hzz += d2wz[c] * uy;
            hxy += wz[c] * uy_xy;
            hxz += dwz[c] * uy_x;
            hyz += dwz[c] * uy_y;
        }
    }

    const float sc = g.header.coarse_phi_scale;
    const float sc_g = sc * inv_H;
    out.phi = val * sc;
    out.grad = {gx_acc * sc_g, gy_acc * sc_g, gz_acc * sc_g};
    if constexpr (ComputeHessian) {
        const float sc_h = sc_g * inv_H;
        out.hessian = {hxx * sc_h, hyy * sc_h, hzz * sc_h,
                       hxy * sc_h, hxz * sc_h, hyz * sc_h};
    }
    const uint32_t cell_idx = FineSdfCoarseCellIndex(
        g.header, static_cast<uint32_t>(ix), static_cast<uint32_t>(iy), static_cast<uint32_t>(iz));
    out.brick_linear_idx = cell_idx;
    out.cell_flags = NUKA_FSDF_LOAD(g.coarse_cells + cell_idx) & ~kFineSdfEmptyBrickMask;
    out.in_fine_band = false;
    out.valid = true;
    return out;
}

NUKA_SDF_HD inline bool FineSdfEvalFineTrilinear(const FineSdfGridView& g,
                                                 const math::Vec3& p,
                                                 float& out_phi,
                                                 math::Vec3* out_grad = nullptr) {
    if (!g.bricks) return false;
    const float gx = (p.x - g.header.origin[0]) * g.header.inv_voxel_size;
    const float gy = (p.y - g.header.origin[1]) * g.header.inv_voxel_size;
    const float gz = (p.z - g.header.origin[2]) * g.header.inv_voxel_size;
    const int32_t i0 = FineSdfFloorInt(gx);
    const int32_t j0 = FineSdfFloorInt(gy);
    const int32_t k0 = FineSdfFloorInt(gz);
    const int32_t lim_x = static_cast<int32_t>(g.header.brick_dims[0] * kFineSdfBrickEdge) - 1;
    const int32_t lim_y = static_cast<int32_t>(g.header.brick_dims[1] * kFineSdfBrickEdge) - 1;
    const int32_t lim_z = static_cast<int32_t>(g.header.brick_dims[2] * kFineSdfBrickEdge) - 1;
    if (i0 < 0 || j0 < 0 || k0 < 0 || i0 >= lim_x || j0 >= lim_y || k0 >= lim_z) return false;

    const uint32_t bx[2] = {static_cast<uint32_t>(i0 >> 3), static_cast<uint32_t>((i0 + 1) >> 3)};
    const uint32_t by[2] = {static_cast<uint32_t>(j0 >> 3), static_cast<uint32_t>((j0 + 1) >> 3)};
    const uint32_t bz[2] = {static_cast<uint32_t>(k0 >> 3), static_cast<uint32_t>((k0 + 1) >> 3)};
    const uint32_t nx = (bx[0] == bx[1]) ? 1u : 2u;
    const uint32_t ny = (by[0] == by[1]) ? 1u : 2u;
    const uint32_t nz = (bz[0] == bz[1]) ? 1u : 2u;
    const int16_t* bptr[2][2][2] = {};
    for (uint32_t dz = 0u; dz < nz; ++dz) {
        for (uint32_t dy = 0u; dy < ny; ++dy) {
            for (uint32_t dx = 0u; dx < nx; ++dx) {
                const uint32_t cell = NUKA_FSDF_LOAD(
                    g.coarse_cells + FineSdfCoarseCellIndex(g.header, bx[dx], by[dy], bz[dz]));
                if (FineSdfIsEmptyCell(cell)) return false;
                bptr[dz][dy][dx] = g.bricks + static_cast<size_t>(FineSdfBrickId(cell)) * kFineSdfBrickVoxels;
            }
        }
    }
    const uint32_t lx[2] = {static_cast<uint32_t>(i0 & 7), static_cast<uint32_t>((i0 + 1) & 7)};
    const uint32_t ly[2] = {static_cast<uint32_t>(j0 & 7), static_cast<uint32_t>((j0 + 1) & 7)};
    const uint32_t lz[2] = {static_cast<uint32_t>(k0 & 7), static_cast<uint32_t>((k0 + 1) & 7)};
    float c[2][2][2];
    for (uint32_t dz = 0u; dz < 2u; ++dz) {
        const uint32_t bz_i = (nz == 1u) ? 0u : dz;
        for (uint32_t dy = 0u; dy < 2u; ++dy) {
            const uint32_t by_i = (ny == 1u) ? 0u : dy;
            for (uint32_t dx = 0u; dx < 2u; ++dx) {
                const uint32_t bx_i = (nx == 1u) ? 0u : dx;
                c[dz][dy][dx] = static_cast<float>(NUKA_FSDF_LOAD(
                    bptr[bz_i][by_i][bx_i] + FineSdfLocalVoxelIndex(lx[dx], ly[dy], lz[dz])));
            }
        }
    }
    const float tx = gx - static_cast<float>(i0);
    const float ty = gy - static_cast<float>(j0);
    const float tz = gz - static_cast<float>(k0);
    const float c00 = c[0][0][0] + (c[0][0][1] - c[0][0][0]) * tx;
    const float c10 = c[0][1][0] + (c[0][1][1] - c[0][1][0]) * tx;
    const float c01 = c[1][0][0] + (c[1][0][1] - c[1][0][0]) * tx;
    const float c11 = c[1][1][0] + (c[1][1][1] - c[1][1][0]) * tx;
    const float c0 = c00 + (c10 - c00) * ty;
    const float c1 = c01 + (c11 - c01) * ty;
    out_phi = (c0 + (c1 - c0) * tz) * g.header.phi_scale;
    if (out_grad != nullptr) {
        const float d00 = c[0][0][1] - c[0][0][0];
        const float d10 = c[0][1][1] - c[0][1][0];
        const float d01 = c[1][0][1] - c[1][0][0];
        const float d11 = c[1][1][1] - c[1][1][0];
        const float gx_raw = (d00 + (d10 - d00) * ty) * (1.0f - tz) +
                             (d01 + (d11 - d01) * ty) * tz;
        const float gy_raw = (c10 - c00) * (1.0f - tz) + (c11 - c01) * tz;
        const float gz_raw = c1 - c0;
        const float sc_g = g.header.phi_scale * g.header.inv_voxel_size;
        *out_grad = {gx_raw * sc_g, gy_raw * sc_g, gz_raw * sc_g};
    }
    return true;
}

// Fast broad-culling distance query (8-corner trilinear or Tier-0 coarse / AABB clamp).
NUKA_SDF_HD inline float FineSdfEvalFast(const FineSdfGridView& g, const math::Vec3& p) {
    if (!FineSdfGridValid(g)) return 1.0e30f;
    const math::Vec3 lo{g.header.origin[0], g.header.origin[1], g.header.origin[2]};
    const float span_x = static_cast<float>(g.header.brick_dims[0] * kFineSdfBrickEdge) * g.header.voxel_size;
    const float span_y = static_cast<float>(g.header.brick_dims[1] * kFineSdfBrickEdge) * g.header.voxel_size;
    const float span_z = static_cast<float>(g.header.brick_dims[2] * kFineSdfBrickEdge) * g.header.voxel_size;
    const math::Vec3 hi{lo.x + span_x, lo.y + span_y, lo.z + span_z};
    if (p.x < lo.x || p.x > hi.x || p.y < lo.y || p.y > hi.y || p.z < lo.z || p.z > hi.z) {
        const math::Vec3 c{fmaxf(lo.x, fminf(hi.x, p.x)),
                           fmaxf(lo.y, fminf(hi.y, p.y)),
                           fmaxf(lo.z, fminf(hi.z, p.z))};
        const math::Vec3 d = p - c;
        return FineSdfEvalCoarseTrilinear(g, c) + sqrtf(d.LengthSq());
    }
    float fine_phi = 0.0f;
    if (FineSdfEvalFineTrilinear(g, p, fine_phi)) return fine_phi;
    return FineSdfEvalCoarseTrilinear(g, p);
}

NUKA_SDF_HD inline math::Vec3 FineSdfResolveNormal(const FineSdfGridView& g,
                                                   const math::Vec3& p,
                                                   const math::Vec3& raw_grad) {
    const float len_sq = raw_grad.LengthSq();
    if (len_sq >= 1.0e-8f) return raw_grad * (1.0f / sqrtf(len_sq));
    const FineSdfSample coarse = FineSdfEvalCoarseC2<false>(g, p);
    const float c_sq = coarse.grad.LengthSq();
    if (coarse.valid && c_sq >= 1.0e-8f) return coarse.grad * (1.0f / sqrtf(c_sq));
    const math::Vec3 radial{p.x - g.aux.local_com[0],
                            p.y - g.aux.local_com[1],
                            p.z - g.aux.local_com[2]};
    const float r_sq = radial.LengthSq();
    if (r_sq >= 1.0e-24f) return radial * (1.0f / sqrtf(r_sq));
    return {0.0f, 0.0f, 1.0f};
}

// Smooth C2 tricubic B-spline evaluation with continuous band-to-coarse and AABB fallback.
template <bool ComputeHessian = false>
NUKA_SDF_HD inline FineSdfSample FineSdfEvalC2(const FineSdfGridView& g,
                                               const math::Vec3& p) {
    FineSdfSample out{};
    if (!FineSdfGridValid(g)) return out;

    const math::Vec3 lo{g.header.origin[0], g.header.origin[1], g.header.origin[2]};
    const float span_x = static_cast<float>(g.header.brick_dims[0] * kFineSdfBrickEdge) * g.header.voxel_size;
    const float span_y = static_cast<float>(g.header.brick_dims[1] * kFineSdfBrickEdge) * g.header.voxel_size;
    const float span_z = static_cast<float>(g.header.brick_dims[2] * kFineSdfBrickEdge) * g.header.voxel_size;
    const math::Vec3 hi{lo.x + span_x, lo.y + span_y, lo.z + span_z};

    if (p.x < lo.x || p.x > hi.x || p.y < lo.y || p.y > hi.y || p.z < lo.z || p.z > hi.z) {
        const math::Vec3 c{fmaxf(lo.x, fminf(hi.x, p.x)),
                           fmaxf(lo.y, fminf(hi.y, p.y)),
                           fmaxf(lo.z, fminf(hi.z, p.z))};
        FineSdfSample bc = FineSdfEvalCoarseC2<ComputeHessian>(g, c);
        const math::Vec3 d = p - c;
        const float dist = sqrtf(d.LengthSq());
        bc.phi += dist;
        if (dist > 1.0e-7f) {
            const float inv_d = 1.0f / dist;
            const math::Vec3 dir = d * inv_d;
            bc.grad = dir;
            if constexpr (ComputeHessian) {
                bc.hessian = {(1.0f - dir.x * dir.x) * inv_d,
                              (1.0f - dir.y * dir.y) * inv_d,
                              (1.0f - dir.z * dir.z) * inv_d,
                              (-dir.x * dir.y) * inv_d,
                              (-dir.x * dir.z) * inv_d,
                              (-dir.y * dir.z) * inv_d};
            }
        }
        return bc;
    }

    const float gx = (p.x - lo.x) * g.header.inv_voxel_size;
    const float gy = (p.y - lo.y) * g.header.inv_voxel_size;
    const float gz = (p.z - lo.z) * g.header.inv_voxel_size;
    const int32_t i0 = FineSdfFloorInt(gx);
    const int32_t j0 = FineSdfFloorInt(gy);
    const int32_t k0 = FineSdfFloorInt(gz);
    const int32_t ix_lo = i0 - 1;
    const int32_t iy_lo = j0 - 1;
    const int32_t iz_lo = k0 - 1;
    const int32_t bx0 = ix_lo >> 3, bx1 = (ix_lo + 3) >> 3;
    const int32_t by0 = iy_lo >> 3, by1 = (iy_lo + 3) >> 3;
    const int32_t bz0 = iz_lo >> 3, bz1 = (iz_lo + 3) >> 3;

    bool all_active = g.bricks != nullptr &&
                      bx0 >= 0 && bx1 < static_cast<int32_t>(g.header.brick_dims[0]) &&
                      by0 >= 0 && by1 < static_cast<int32_t>(g.header.brick_dims[1]) &&
                      bz0 >= 0 && bz1 < static_cast<int32_t>(g.header.brick_dims[2]);

    const int16_t* bptr[2][2][2] = {};
    if (all_active) {
        const uint32_t nx = (bx0 == bx1) ? 1u : 2u;
        const uint32_t ny = (by0 == by1) ? 1u : 2u;
        const uint32_t nz = (bz0 == bz1) ? 1u : 2u;
        for (uint32_t dz = 0u; dz < nz && all_active; ++dz) {
            const uint32_t bz = static_cast<uint32_t>(dz == 0u ? bz0 : bz1);
            for (uint32_t dy = 0u; dy < ny && all_active; ++dy) {
                const uint32_t by = static_cast<uint32_t>(dy == 0u ? by0 : by1);
                for (uint32_t dx = 0u; dx < nx; ++dx) {
                    const uint32_t bx = static_cast<uint32_t>(dx == 0u ? bx0 : bx1);
                    const uint32_t cell = NUKA_FSDF_LOAD(
                        g.coarse_cells + FineSdfCoarseCellIndex(g.header, bx, by, bz));
                    if (FineSdfIsEmptyCell(cell)) {
                        all_active = false;
                        break;
                    }
                    bptr[dz][dy][dx] =
                        g.bricks + static_cast<size_t>(FineSdfBrickId(cell)) * kFineSdfBrickVoxels;
                }
            }
        }
    }

    if (all_active) {
        const float u = gx - static_cast<float>(i0);
        const float v = gy - static_cast<float>(j0);
        const float w = gz - static_cast<float>(k0);
        float wx[4], dwx[4], d2wx[4];
        float wy[4], dwy[4], d2wy[4];
        float wz[4], dwz[4], d2wz[4];
        FineSdfBsplineWeights(u, wx, dwx, d2wx);
        FineSdfBsplineWeights(v, wy, dwy, d2wy);
        FineSdfBsplineWeights(w, wz, dwz, d2wz);

        uint32_t lx_arr[4], ly_arr[4], lz_arr[4];
        uint32_t bx_idx[4], by_idx[4], bz_idx[4];
        for (int32_t m = 0; m < 4; ++m) {
            const int32_t sx = ix_lo + m;
            const int32_t sy = iy_lo + m;
            const int32_t sz = iz_lo + m;
            lx_arr[m] = static_cast<uint32_t>(sx & 7);
            ly_arr[m] = static_cast<uint32_t>(sy & 7);
            lz_arr[m] = static_cast<uint32_t>(sz & 7);
            bx_idx[m] = static_cast<uint32_t>((sx >> 3) != bx0);
            by_idx[m] = static_cast<uint32_t>((sy >> 3) != by0);
            bz_idx[m] = static_cast<uint32_t>((sz >> 3) != bz0);
        }

        float val = 0.0f, gx_acc = 0.0f, gy_acc = 0.0f, gz_acc = 0.0f;
        float hxx = 0.0f, hyy = 0.0f, hzz = 0.0f, hxy = 0.0f, hxz = 0.0f, hyz = 0.0f;

        for (int32_t c = 0; c < 4; ++c) {
            float uy = 0.0f, uy_x = 0.0f, uy_y = 0.0f;
            float uy_xx = 0.0f, uy_xy = 0.0f, uy_yy = 0.0f;
            const uint32_t bzi = bz_idx[c];
            const uint32_t lzs = lz_arr[c] << 6u;
            for (int32_t b = 0; b < 4; ++b) {
                float vx = 0.0f, vx_x = 0.0f, vx_xx = 0.0f;
                const uint32_t byi = by_idx[b];
                const uint32_t lyzs = lzs | (ly_arr[b] << 3u);
                for (int32_t a = 0; a < 4; ++a) {
                    const float s = static_cast<float>(
                        NUKA_FSDF_LOAD(bptr[bzi][byi][bx_idx[a]] + (lyzs | lx_arr[a])));
                    vx += wx[a] * s;
                    vx_x += dwx[a] * s;
                    if constexpr (ComputeHessian) vx_xx += d2wx[a] * s;
                }
                uy += wy[b] * vx;
                uy_x += wy[b] * vx_x;
                uy_y += dwy[b] * vx;
                if constexpr (ComputeHessian) {
                    uy_xx += wy[b] * vx_xx;
                    uy_xy += dwy[b] * vx_x;
                    uy_yy += d2wy[b] * vx;
                }
            }
            val += wz[c] * uy;
            gx_acc += wz[c] * uy_x;
            gy_acc += wz[c] * uy_y;
            gz_acc += dwz[c] * uy;
            if constexpr (ComputeHessian) {
                hxx += wz[c] * uy_xx;
                hyy += wz[c] * uy_yy;
                hzz += d2wz[c] * uy;
                hxy += wz[c] * uy_xy;
                hxz += dwz[c] * uy_x;
                hyz += dwz[c] * uy_y;
            }
        }

        const float sc = g.header.phi_scale;
        const float sc_g = sc * g.header.inv_voxel_size;
        out.phi = val * sc;
        out.grad = {gx_acc * sc_g, gy_acc * sc_g, gz_acc * sc_g};
        if constexpr (ComputeHessian) {
            const float sc_h = sc_g * g.header.inv_voxel_size;
            out.hessian = {hxx * sc_h, hyy * sc_h, hzz * sc_h,
                           hxy * sc_h, hxz * sc_h, hyz * sc_h};
        }
        const uint32_t cbx = static_cast<uint32_t>(i0 >> 3);
        const uint32_t cby = static_cast<uint32_t>(j0 >> 3);
        const uint32_t cbz = static_cast<uint32_t>(k0 >> 3);
        out.brick_linear_idx = FineSdfCoarseCellIndex(g.header, cbx, cby, cbz);
        out.cell_flags = NUKA_FSDF_LOAD(g.coarse_cells + out.brick_linear_idx) & ~kFineSdfEmptyBrickMask;
        out.in_fine_band = true;
        out.valid = true;

        // Smooth Hermite blend into Tier-0 coarse grid across the outer guard band.
        const float band = g.header.band_radius;
        const float blend_width = 2.0f * g.header.voxel_size;
        if (fabsf(out.phi) > band && blend_width > 0.0f) {
            const FineSdfSample coarse = FineSdfEvalCoarseC2<ComputeHessian>(g, p);
            const float abs_c = fabsf(coarse.phi);
            const float t = fmaxf(0.0f, fminf(1.0f, (abs_c - band) / blend_width));
            if (t >= 1.0f) return coarse;
            if (t > 0.0f) {
                const float alpha = t * t * (3.0f - 2.0f * t);
                const float dalpha_dt = 6.0f * t * (1.0f - t);
                const float sign_c = coarse.phi >= 0.0f ? 1.0f : -1.0f;
                const math::Vec3 grad_alpha = coarse.grad * (dalpha_dt * sign_c / blend_width);
                const float diff = coarse.phi - out.phi;
                out.phi = (1.0f - alpha) * out.phi + alpha * coarse.phi;
                out.grad = out.grad * (1.0f - alpha) + coarse.grad * alpha + grad_alpha * diff;
                if constexpr (ComputeHessian) {
                    const float oma = 1.0f - alpha;
                    out.hessian = {
                        oma * out.hessian.xx + alpha * coarse.hessian.xx,
                        oma * out.hessian.yy + alpha * coarse.hessian.yy,
                        oma * out.hessian.zz + alpha * coarse.hessian.zz,
                        oma * out.hessian.xy + alpha * coarse.hessian.xy,
                        oma * out.hessian.xz + alpha * coarse.hessian.xz,
                        oma * out.hessian.yz + alpha * coarse.hessian.yz,
                    };
                }
            }
        }
        return out;
    }

    // Outside full 4x4x4 fine stencil: use Tier-0 coarse C2 with smooth trilinear blend if available.
    FineSdfSample coarse = FineSdfEvalCoarseC2<ComputeHessian>(g, p);
    const float band = g.header.band_radius;
    const float blend_width = 2.0f * g.header.voxel_size;
    if (blend_width > 0.0f && fabsf(coarse.phi) < band + blend_width) {
        float tri_phi = 0.0f;
        math::Vec3 tri_grad{};
        if (FineSdfEvalFineTrilinear(g, p, tri_phi, &tri_grad)) {
            const float t = fmaxf(0.0f, fminf(1.0f, (fabsf(coarse.phi) - band) / blend_width));
            const float alpha = t * t * (3.0f - 2.0f * t);
            coarse.phi = (1.0f - alpha) * tri_phi + alpha * coarse.phi;
            coarse.grad = tri_grad * (1.0f - alpha) + coarse.grad * alpha;
        }
    }
    return coarse;
}

NUKA_SDF_HD inline bool FineSdfIsFinite(float x) {
#if defined(__CUDA_ARCH__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

// Unified surface query returning MeshSurfacePoint with degenerate-normal protection.
NUKA_SDF_HD inline MeshSurfacePoint FineSdfQuerySurface(const FineSdfGridView& g,
                                                        const math::Vec3& position) {
    MeshSurfacePoint result;
    if (!FineSdfGridValid(g)) return result;
    const FineSdfSample s = FineSdfEvalC2<false>(g, position);
    if (!s.valid || !FineSdfIsFinite(s.phi)) return result;
    const math::Vec3 n = FineSdfResolveNormal(g, position, s.grad);
    result.distance = s.phi;
    result.normal = n;
    result.point = position - n * s.phi;
    result.triangle = ~0u;
    result.feature = FineSdfMakePatchFeature(s.brick_linear_idx, n);
    result.valid = true;
    return result;
}

}  // namespace nuka::collision::sdf

#undef NUKA_FSDF_LOAD
