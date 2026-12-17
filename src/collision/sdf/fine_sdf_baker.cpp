// Host-CPU BVH-accelerated narrow-band Fine-SDF baker and SDF1 binary cache I/O.

#include "collision/sdf/fine_sdf_baker.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <thread>
#include <vector>

#include "collision/mesh_surface.hpp"
#include "import/cooker/mesh_surface_cooker.hpp"
#include "sha256.h"

namespace nuka::collision::sdf {

namespace {

constexpr char kFineSdfMagic[4] = {'S', 'D', 'F', '1'};
constexpr uint32_t kFineSdfFormatVersion = 1u;
constexpr double kFourPi = 12.56637061435917295385;
constexpr double kFwnBeta = 2.0;

struct FwnNode {
    double centroid[3] = {0.0, 0.0, 0.0};
    double area_normal[3] = {0.0, 0.0, 0.0};
    double area = 0.0;
    double radius = 0.0;
};

struct TriVerts {
    math::Vec3 a;
    math::Vec3 b;
    math::Vec3 c;
};

inline int16_t QuantizeI16(float value, float inv_scale) {
    const float q = std::round(value * inv_scale);
    if (!std::isfinite(q)) return 0;
    if (q <= -32767.0f) return static_cast<int16_t>(-32767);
    if (q >= 32767.0f) return static_cast<int16_t>(32767);
    return static_cast<int16_t>(q);
}

inline float Smoothstep(float x, float edge0, float edge1) {
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Half-open ray crossing along axis 0 (+X), 1 (+Y), or 2 (+Z) via cyclic permutation.
inline bool RayCrossesAxis(uint32_t axis, math::Vec3 p, math::Vec3 a, math::Vec3 b, math::Vec3 c) {
    if (axis == 0u) return MeshPositiveXRayCrosses(p, a, b, c);
    if (axis == 1u) {
        return MeshPositiveXRayCrosses({p.y, p.z, p.x}, {a.y, a.z, a.x},
                                       {b.y, b.z, b.x}, {c.y, c.z, c.x});
    }
    return MeshPositiveXRayCrosses({p.z, p.x, p.y}, {a.z, a.x, a.y},
                                   {b.z, b.x, b.y}, {c.z, c.x, c.y});
}

inline bool MeshContainsAxisRay(const MeshSurfaceView& view, const MeshSurfaceInfo& info,
                                math::Vec3 p, uint32_t axis) {
    bool inside = false;
    uint32_t cursor = 0u;
    while (cursor < info.node_count) {
        const MeshBvhNode& node = view.nodes[info.node_offset + cursor];
        if (node.escape <= cursor || node.escape > info.node_count) return false;
        bool miss = false;
        if (axis == 0u) {
            miss = node.upper.x < p.x || node.lower.y > p.y || node.upper.y < p.y ||
                   node.lower.z > p.z || node.upper.z < p.z;
        } else if (axis == 1u) {
            miss = node.upper.y < p.y || node.lower.z > p.z || node.upper.z < p.z ||
                   node.lower.x > p.x || node.upper.x < p.x;
        } else {
            miss = node.upper.z < p.z || node.lower.x > p.x || node.upper.x < p.x ||
                   node.lower.y > p.y || node.upper.y < p.y;
        }
        if (miss) {
            cursor = node.escape;
            continue;
        }
        if (node.triangle != ~0u) {
            math::Vec3 a, b, c;
            if (MeshSurfaceTriangle(view, info, node.triangle, a, b, c) &&
                RayCrossesAxis(axis, p, a, b, c)) {
                inside = !inside;
            }
        }
        ++cursor;
    }
    return inside;
}

inline bool MeshContainsThreeRayMajority(const MeshSurfaceView& view,
                                         const MeshSurfaceInfo& info,
                                         math::Vec3 p) {
    int votes = 0;
    votes += MeshContainsAxisRay(view, info, p, 0u) ? 1 : 0;
    votes += MeshContainsAxisRay(view, info, p, 1u) ? 1 : 0;
    if (votes == 2) return true;
    if (votes == 0) return false;
    votes += MeshContainsAxisRay(view, info, p, 2u) ? 1 : 0;
    return votes >= 2;
}

// Bottom-up dipole hierarchy for Barill et al. Fast Winding Number on open meshes.
std::vector<FwnNode> BuildFwnHierarchy(const MeshSurfaceView& view, const MeshSurfaceInfo& info) {
    std::vector<FwnNode> nodes(info.node_count);
    for (int32_t i = static_cast<int32_t>(info.node_count) - 1; i >= 0; --i) {
        const uint32_t idx = static_cast<uint32_t>(i);
        const MeshBvhNode& bvh = view.nodes[info.node_offset + idx];
        FwnNode& dst = nodes[idx];
        if (bvh.triangle != ~0u) {
            math::Vec3 a, b, c;
            if (!MeshSurfaceTriangle(view, info, bvh.triangle, a, b, c)) continue;
            const double ab[3] = {double(b.x) - a.x, double(b.y) - a.y, double(b.z) - a.z};
            const double ac[3] = {double(c.x) - a.x, double(c.y) - a.y, double(c.z) - a.z};
            const double cx = ab[1] * ac[2] - ab[2] * ac[1];
            const double cy = ab[2] * ac[0] - ab[0] * ac[2];
            const double cz = ab[0] * ac[1] - ab[1] * ac[0];
            const double area = 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
            dst.area = area;
            dst.area_normal[0] = 0.5 * cx;
            dst.area_normal[1] = 0.5 * cy;
            dst.area_normal[2] = 0.5 * cz;
            dst.centroid[0] = (double(a.x) + b.x + c.x) / 3.0;
            dst.centroid[1] = (double(a.y) + b.y + c.y) / 3.0;
            dst.centroid[2] = (double(a.z) + b.z + c.z) / 3.0;
            const math::Vec3 verts[3] = {a, b, c};
            double max_r = 0.0;
            for (const math::Vec3& v : verts) {
                const double dx = double(v.x) - dst.centroid[0];
                const double dy = double(v.y) - dst.centroid[1];
                const double dz = double(v.z) - dst.centroid[2];
                max_r = std::max(max_r, std::sqrt(dx * dx + dy * dy + dz * dz));
            }
            dst.radius = max_r;
        } else {
            const uint32_t left = idx + 1u;
            if (left >= info.node_count) continue;
            const uint32_t right = view.nodes[info.node_offset + left].escape;
            if (right <= left || right >= info.node_count) {
                dst = nodes[left];
                continue;
            }
            const FwnNode& L = nodes[left];
            const FwnNode& R = nodes[right];
            const double total_area = L.area + R.area;
            dst.area = total_area;
            for (int k = 0; k < 3; ++k) {
                dst.area_normal[k] = L.area_normal[k] + R.area_normal[k];
                dst.centroid[k] = total_area > 0.0
                    ? (L.centroid[k] * L.area + R.centroid[k] * R.area) / total_area
                    : 0.5 * (L.centroid[k] + R.centroid[k]);
            }
            auto child_reach = [&](const FwnNode& ch) {
                const double dx = ch.centroid[0] - dst.centroid[0];
                const double dy = ch.centroid[1] - dst.centroid[1];
                const double dz = ch.centroid[2] - dst.centroid[2];
                return std::sqrt(dx * dx + dy * dy + dz * dz) + ch.radius;
            };
            dst.radius = std::max(child_reach(L), child_reach(R));
        }
    }
    return nodes;
}

inline double TriangleSolidAngle(math::Vec3 p, math::Vec3 a, math::Vec3 b, math::Vec3 c) {
    const double ax = double(a.x) - p.x, ay = double(a.y) - p.y, az = double(a.z) - p.z;
    const double bx = double(b.x) - p.x, by = double(b.y) - p.y, bz = double(b.z) - p.z;
    const double cx = double(c.x) - p.x, cy = double(c.y) - p.y, cz = double(c.z) - p.z;
    const double la = std::sqrt(ax * ax + ay * ay + az * az);
    const double lb = std::sqrt(bx * bx + by * by + bz * bz);
    const double lc = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (la < 1.0e-12 || lb < 1.0e-12 || lc < 1.0e-12) return 0.0;
    const double num = ax * (by * cz - bz * cy) +
                       ay * (bz * cx - bx * cz) +
                       az * (bx * cy - by * cx);
    const double den = la * lb * lc +
                       (ax * bx + ay * by + az * bz) * lc +
                       (bx * cx + by * cy + bz * cz) * la +
                       (cx * ax + cy * ay + cz * az) * lb;
    return 2.0 * std::atan2(num, den);
}

inline double EvalFastWindingNumber(const MeshSurfaceView& view,
                                    const MeshSurfaceInfo& info,
                                    const std::vector<FwnNode>& fwn,
                                    math::Vec3 p) {
    double sum = 0.0;
    uint32_t cursor = 0u;
    while (cursor < info.node_count) {
        const MeshBvhNode& node = view.nodes[info.node_offset + cursor];
        if (node.escape <= cursor || node.escape > info.node_count) break;
        if (node.triangle != ~0u) {
            math::Vec3 a, b, c;
            if (MeshSurfaceTriangle(view, info, node.triangle, a, b, c)) {
                sum += TriangleSolidAngle(p, a, b, c);
            }
            ++cursor;
            continue;
        }
        const FwnNode& fn = fwn[cursor];
        const double dx = fn.centroid[0] - double(p.x);
        const double dy = fn.centroid[1] - double(p.y);
        const double dz = fn.centroid[2] - double(p.z);
        const double dist_sq = dx * dx + dy * dy + dz * dz;
        const double thresh = kFwnBeta * fn.radius;
        if (dist_sq > thresh * thresh && dist_sq > 1.0e-24) {
            const double dist = std::sqrt(dist_sq);
            const double dot = fn.area_normal[0] * dx +
                               fn.area_normal[1] * dy +
                               fn.area_normal[2] * dz;
            sum += dot / (dist_sq * dist);
            cursor = node.escape;
            continue;
        }
        ++cursor;
    }
    return sum / kFourPi;
}

inline float UnsignedMeshDistance(const MeshSurfaceView& view, const MeshSurfaceInfo& info,
                                  math::Vec3 p) {
    float best_sq = FLT_MAX;
    MeshSurfacePoint pt;
    math::Vec3 fn{};
    if (!MeshNearestSearch(view, info, p, best_sq, pt, fn) || pt.triangle == ~0u) return FLT_MAX;
    return std::sqrt(best_sq);
}

inline void GatherNearbyTriangles(const MeshSurfaceView& view, const MeshSurfaceInfo& info,
                                  math::Vec3 center, float radius_sq,
                                  std::vector<TriVerts>& out) {
    out.clear();
    uint32_t cursor = 0u;
    while (cursor < info.node_count) {
        const MeshBvhNode& node = view.nodes[info.node_offset + cursor];
        if (node.escape <= cursor || node.escape > info.node_count) break;
        if (MeshBoundsDistanceSquared(center, node) > radius_sq) {
            cursor = node.escape;
            continue;
        }
        if (node.triangle != ~0u) {
            math::Vec3 a, b, c;
            if (MeshSurfaceTriangle(view, info, node.triangle, a, b, c)) {
                out.push_back({a, b, c});
            }
        }
        ++cursor;
    }
}

template <typename Fn>
void ParallelForRange(uint32_t count, Fn&& fn) {
    const uint32_t hw = std::thread::hardware_concurrency();
    const uint32_t threads = std::min(4u, std::max(1u, hw));
    if (threads <= 1u || count < 128u) {
        fn(0u, count);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(threads);
    const uint32_t chunk = (count + threads - 1u) / threads;
    for (uint32_t t = 0u; t < threads; ++t) {
        const uint32_t begin = t * chunk;
        const uint32_t end = std::min(count, begin + chunk);
        if (begin >= end) break;
        pool.emplace_back([&, begin, end]() { fn(begin, end); });
    }
    for (auto& th : pool) th.join();
}

uint32_t ComputeCrc32(const uint8_t* data, size_t size) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < size; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int bit = 0; bit < 8; ++bit) {
            const uint32_t mask = -(crc & 1u);
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

template <typename T>
void AppendBytes(std::vector<uint8_t>& out, const T* ptr, size_t count) {
    if (count == 0u) return;
    const size_t bytes = count * sizeof(T);
    const size_t old_size = out.size();
    out.resize(old_size + bytes);
    std::memcpy(out.data() + old_size, ptr, bytes);
}

template <typename T>
bool ReadBytes(const uint8_t* src, size_t total, size_t& cursor, T* dst, size_t count) {
    const size_t bytes = count * sizeof(T);
    if (bytes > total - cursor) return false;
    if (bytes > 0u) std::memcpy(dst, src + cursor, bytes);
    cursor += bytes;
    return true;
}

}  // namespace

uint64_t FineSdfData::MemoryBytes() const {
    return sizeof(FineSdfHeader) + sizeof(FineSdfAuxHeader) +
           coarse_cells.size() * sizeof(uint32_t) +
           coarse_phi.size() * sizeof(int16_t) +
           brick_bounds.size() * sizeof(FineSdfBrickBounds) +
           occupancy_l1.size() * sizeof(uint64_t) +
           occupancy_l0.size() * sizeof(uint64_t) +
           bricks.size() * sizeof(int16_t);
}

FineSdfGridView FineSdfData::View() const {
    FineSdfGridView v{};
    v.header = header;
    v.aux = aux;
    v.coarse_cells = coarse_cells.empty() ? nullptr : coarse_cells.data();
    v.coarse_phi = coarse_phi.empty() ? nullptr : coarse_phi.data();
    v.brick_bounds = brick_bounds.empty() ? nullptr : brick_bounds.data();
    v.occupancy_l1 = occupancy_l1.empty() ? nullptr : occupancy_l1.data();
    v.occupancy_l0 = occupancy_l0.empty() ? nullptr : occupancy_l0.data();
    v.bricks = bricks.empty() ? nullptr : bricks.data();
    return v;
}

FineSdfData CpuFineSdfBakeBackend::Bake(const float* vertices, uint32_t vertex_count,
                                        const uint32_t* indices, uint32_t triangle_count,
                                        const FineSdfParams& params) const {
    return BakeFineSdf(vertices, vertex_count, indices, triangle_count, params);
}

std::string CpuFineSdfBakeBackend::CacheKey(const float* vertices, uint32_t vertex_count,
                                            const uint32_t* indices, uint32_t triangle_count,
                                            const FineSdfParams& params) const {
    return ComputeFineSdfCacheKey(vertices, vertex_count, indices, triangle_count, params);
}

const FineSdfBakeBackend& DefaultFineSdfBakeBackend() {
    static const CpuFineSdfBakeBackend kCpuBackend;
    return kCpuBackend;
}

std::string ComputeFineSdfCacheKey(const float* vertices, uint32_t vertex_count,
                                   const uint32_t* indices, uint32_t triangle_count,
                                   const FineSdfParams& params) {
    sha256::Hasher h;
    constexpr char kTag[] = "nuka.fine_sdf.v1";
    h.Update(kTag, sizeof(kTag) - 1u);
    h.Update(&vertex_count, sizeof(vertex_count));
    h.Update(&triangle_count, sizeof(triangle_count));
    if (vertices && vertex_count > 0u) {
        h.Update(vertices, static_cast<size_t>(vertex_count) * 3u * sizeof(float));
    }
    if (indices && triangle_count > 0u) {
        h.Update(indices, static_cast<size_t>(triangle_count) * 3u * sizeof(uint32_t));
    }
    h.Update(&params.voxel_size, sizeof(params.voxel_size));
    h.Update(&params.target_resolution, sizeof(params.target_resolution));
    h.Update(&params.band_voxels, sizeof(params.band_voxels));
    h.Update(&params.guard_voxels, sizeof(params.guard_voxels));
    h.Update(&params.max_brick_dim, sizeof(params.max_brick_dim));
    const uint8_t flags = (params.prefilter_bspline ? 1u : 0u) |
                          (params.hybrid_sharp_snap ? 2u : 0u);
    h.Update(&flags, sizeof(flags));
    h.Update(&params.shell_thickness, sizeof(params.shell_thickness));
    return sha256::ToHex(h.Final());
}

FineSdfData BakeFineSdf(const float* vertices, uint32_t vertex_count,
                        const uint32_t* indices, uint32_t triangle_count,
                        const FineSdfParams& params) {
    FineSdfData out{};
    if (!vertices || !indices || vertex_count == 0u || triangle_count == 0u) return out;

    const auto surface = import::cooker::CookMeshSurface(
        vertices, vertex_count, indices, triangle_count, false);
    const MeshSurfaceView mesh_view{
        vertices, indices, surface.nodes.data(),
        {vertex_count, triangle_count, static_cast<uint32_t>(surface.nodes.size())}};
    const MeshSurfaceInfo& info = surface.info;
    if (!MeshSurfaceRangeValid(mesh_view, info)) return out;

    // Compute domain bounds, voxel spacing, and sign acceleration structures.
    math::Vec3 lo{FLT_MAX, FLT_MAX, FLT_MAX};
    math::Vec3 hi{-FLT_MAX, -FLT_MAX, -FLT_MAX};
    double com[3] = {0.0, 0.0, 0.0};
    for (uint32_t v = 0u; v < vertex_count; ++v) {
        const float x = vertices[static_cast<size_t>(v) * 3u + 0u];
        const float y = vertices[static_cast<size_t>(v) * 3u + 1u];
        const float z = vertices[static_cast<size_t>(v) * 3u + 2u];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return out;
        lo.x = std::min(lo.x, x); lo.y = std::min(lo.y, y); lo.z = std::min(lo.z, z);
        hi.x = std::max(hi.x, x); hi.y = std::max(hi.y, y); hi.z = std::max(hi.z, z);
        com[0] += x; com[1] += y; com[2] += z;
    }
    const math::Vec3 local_com{static_cast<float>(com[0] / vertex_count),
                               static_cast<float>(com[1] / vertex_count),
                               static_cast<float>(com[2] / vertex_count)};
    float bound_r_sq = 0.0f;
    for (uint32_t v = 0u; v < vertex_count; ++v) {
        const math::Vec3 d{vertices[static_cast<size_t>(v) * 3u + 0u] - local_com.x,
                           vertices[static_cast<size_t>(v) * 3u + 1u] - local_com.y,
                           vertices[static_cast<size_t>(v) * 3u + 2u] - local_com.z};
        bound_r_sq = std::max(bound_r_sq, d.LengthSq());
    }

    const math::Vec3 span = hi - lo;
    const float longest = std::max({span.x, span.y, span.z});
    if (!(longest > 0.0f) || !std::isfinite(longest)) return out;

    const uint32_t band_v = std::max(2u, params.band_voxels);
    const uint32_t guard_v = std::max(2u, params.guard_voxels);
    const uint32_t max_bdim = std::clamp(params.max_brick_dim, 2u, 128u);
    const uint32_t pad_voxels = band_v + guard_v + 2u;

    float h = params.voxel_size;
    if (!(h > 0.0f)) {
        const uint32_t res = std::max(16u, params.target_resolution);
        const float denom = std::max(8.0f, static_cast<float>(res) - 2.0f * static_cast<float>(pad_voxels));
        h = longest / denom;
    }
    const float max_span_voxels = static_cast<float>(max_bdim * kFineSdfBrickEdge) -
                                  2.0f * static_cast<float>(pad_voxels);
    if (max_span_voxels > 0.0f && longest / h > max_span_voxels) {
        h = longest / max_span_voxels;
    }

    const float pad_dist = static_cast<float>(pad_voxels) * h;
    const float brick_world = static_cast<float>(kFineSdfBrickEdge) * h;
    uint32_t bdims[3];
    float origin[3];
    const float lo_arr[3] = {lo.x, lo.y, lo.z};
    const float hi_arr[3] = {hi.x, hi.y, hi.z};
    for (int a = 0; a < 3; ++a) {
        const float padded_span = (hi_arr[a] - lo_arr[a]) + 2.0f * pad_dist;
        bdims[a] = std::clamp(static_cast<uint32_t>(std::ceil(padded_span / brick_world)),
                              1u, max_bdim);
        const float total_span = static_cast<float>(bdims[a]) * brick_world;
        const float mid = 0.5f * (lo_arr[a] + hi_arr[a]);
        origin[a] = mid - 0.5f * total_span;
    }

    const float domain_x = static_cast<float>(bdims[0]) * brick_world;
    const float domain_y = static_cast<float>(bdims[1]) * brick_world;
    const float domain_z = static_cast<float>(bdims[2]) * brick_world;
    const float aabb_diag = std::sqrt(domain_x * domain_x + domain_y * domain_y + domain_z * domain_z);

    const float band_radius = static_cast<float>(band_v) * h;
    const float active_band = static_cast<float>(band_v + guard_v) * h;
    const float phi_max = std::max(static_cast<float>(band_v) + 8.0f, 16.0f) * h;
    const float phi_scale = phi_max / 32766.0f;
    const float inv_phi_scale = 1.0f / phi_scale;
    const float coarse_phi_scale = std::max(aabb_diag, phi_max) / 32766.0f;
    const float inv_coarse_scale = 1.0f / coarse_phi_scale;

    const bool is_closed = (info.flags & kMeshSurfaceClosed) != 0u;
    const bool is_shell = !is_closed && (info.flags & kMeshSurfaceOriented) != 0u &&
                          params.shell_thickness > 0.0f;
    std::vector<FwnNode> fwn_nodes;
    if (!is_closed && !is_shell) {
        fwn_nodes = BuildFwnHierarchy(mesh_view, info);
    }

    auto eval_inside = [&](math::Vec3 p) -> bool {
        if (is_closed) return MeshContainsThreeRayMajority(mesh_view, info, p);
        return EvalFastWindingNumber(mesh_view, info, fwn_nodes, p) > 0.5;
    };

    auto eval_signed_exact = [&](math::Vec3 p) -> float {
        const float d = UnsignedMeshDistance(mesh_view, info, p);
        if (is_shell) return d - 0.5f * params.shell_thickness;
        return eval_inside(p) ? -d : d;
    };

    // Evaluate Tier-0 dense coarse corner SDF across all (N_b + 1)^3 brick corners.
    const uint32_t cx_n = bdims[0] + 1u;
    const uint32_t cy_n = bdims[1] + 1u;
    const uint32_t cz_n = bdims[2] + 1u;
    const uint32_t coarse_corner_count = cx_n * cy_n * cz_n;
    std::vector<float> coarse_phi_f(coarse_corner_count, 0.0f);
    out.coarse_phi.resize(coarse_corner_count, 0);

    ParallelForRange(cz_n, [&](uint32_t z_begin, uint32_t z_end) {
        for (uint32_t cz = z_begin; cz < z_end; ++cz) {
            const float pz = origin[2] + static_cast<float>(cz) * brick_world;
            for (uint32_t cy = 0u; cy < cy_n; ++cy) {
                const float py = origin[1] + static_cast<float>(cy) * brick_world;
                const uint32_t row_off = (cz * cy_n + cy) * cx_n;
                for (uint32_t cx = 0u; cx < cx_n; ++cx) {
                    const float px = origin[0] + static_cast<float>(cx) * brick_world;
                    const float phi = eval_signed_exact({px, py, pz});
                    coarse_phi_f[row_off + cx] = phi;
                    out.coarse_phi[row_off + cx] = QuantizeI16(phi, inv_coarse_scale);
                }
            }
        }
    });

    // Discover conservative candidate bricks from triangle AABBs and coarse corner signs.
    const uint32_t coarse_cell_count = bdims[0] * bdims[1] * bdims[2];
    std::vector<uint8_t> cand_mask(coarse_cell_count, 0u);
    const float cand_expand = static_cast<float>(band_v + std::max(guard_v, 4u)) * h;
    const float inv_brick_world = 1.0f / brick_world;

    for (uint32_t t = 0u; t < triangle_count; ++t) {
        math::Vec3 a, b, c;
        if (!MeshSurfaceTriangle(mesh_view, info, t, a, b, c)) continue;
        const float tlo[3] = {std::min({a.x, b.x, c.x}) - cand_expand,
                              std::min({a.y, b.y, c.y}) - cand_expand,
                              std::min({a.z, b.z, c.z}) - cand_expand};
        const float thi[3] = {std::max({a.x, b.x, c.x}) + cand_expand,
                              std::max({a.y, b.y, c.y}) + cand_expand,
                              std::max({a.z, b.z, c.z}) + cand_expand};
        int32_t b0[3], b1[3];
        for (int axis = 0; axis < 3; ++axis) {
            b0[axis] = std::clamp(FineSdfFloorInt((tlo[axis] - origin[axis]) * inv_brick_world),
                                  0, static_cast<int32_t>(bdims[axis]) - 1);
            b1[axis] = std::clamp(FineSdfFloorInt((thi[axis] - origin[axis]) * inv_brick_world),
                                  0, static_cast<int32_t>(bdims[axis]) - 1);
        }
        for (int32_t bz = b0[2]; bz <= b1[2]; ++bz) {
            for (int32_t by = b0[1]; by <= b1[1]; ++by) {
                const uint32_t row = (static_cast<uint32_t>(bz) * bdims[1] +
                                      static_cast<uint32_t>(by)) * bdims[0];
                for (int32_t bx = b0[0]; bx <= b1[0]; ++bx) {
                    cand_mask[row + static_cast<uint32_t>(bx)] = 1u;
                }
            }
        }
    }

    auto coarse_corner_val = [&](uint32_t cx, uint32_t cy, uint32_t cz) -> float {
        return coarse_phi_f[(cz * cy_n + cy) * cx_n + cx];
    };

    std::vector<uint8_t> cell_inside(coarse_cell_count, 0u);
    for (uint32_t bz = 0u; bz < bdims[2]; ++bz) {
        for (uint32_t by = 0u; by < bdims[1]; ++by) {
            for (uint32_t bx = 0u; bx < bdims[0]; ++bx) {
                float sum_c = 0.0f;
                bool has_pos = false, has_neg = false;
                for (uint32_t dz = 0u; dz < 2u; ++dz) {
                    for (uint32_t dy = 0u; dy < 2u; ++dy) {
                        for (uint32_t dx = 0u; dx < 2u; ++dx) {
                            const float v = coarse_corner_val(bx + dx, by + dy, bz + dz);
                            sum_c += v;
                            if (v < 0.0f) has_neg = true;
                            else has_pos = true;
                        }
                    }
                }
                const uint32_t cidx = (bz * bdims[1] + by) * bdims[0] + bx;
                cell_inside[cidx] = (sum_c < 0.0f) ? 1u : 0u;
                if (has_pos && has_neg) cand_mask[cidx] = 1u;
            }
        }
    }

    std::vector<uint32_t> cand_cells;
    cand_cells.reserve(coarse_cell_count / 8u + 16u);
    for (uint32_t c = 0u; c < coarse_cell_count; ++c) {
        if (cand_mask[c] != 0u) cand_cells.push_back(c);
    }

    // Evaluate raw fine distances on candidate bricks using local triangle lists.
    const uint32_t cand_count = static_cast<uint32_t>(cand_cells.size());
    std::vector<float> cand_raw_phi(static_cast<size_t>(cand_count) * kFineSdfBrickVoxels, 0.0f);
    std::vector<float> cand_min_abs(cand_count, FLT_MAX);
    const float half_diag = 3.5f * 1.7320508f * h + 1.0e-5f * h;

    ParallelForRange(cand_count, [&](uint32_t begin, uint32_t end) {
        std::vector<TriVerts> local_tris;
        local_tris.reserve(64u);
        for (uint32_t ci = begin; ci < end; ++ci) {
            const uint32_t cell_idx = cand_cells[ci];
            const uint32_t bx = cell_idx % bdims[0];
            const uint32_t by = (cell_idx / bdims[0]) % bdims[1];
            const uint32_t bz = cell_idx / (bdims[0] * bdims[1]);
            const math::Vec3 center{
                origin[0] + (static_cast<float>(bx * kFineSdfBrickEdge) + 3.5f) * h,
                origin[1] + (static_cast<float>(by * kFineSdfBrickEdge) + 3.5f) * h,
                origin[2] + (static_cast<float>(bz * kFineSdfBrickEdge) + 3.5f) * h};
            const float d_center = UnsignedMeshDistance(mesh_view, info, center);
            const float search_r = d_center + 2.0f * half_diag + 1.0e-4f * h;
            GatherNearbyTriangles(mesh_view, info, center, search_r * search_r, local_tris);

            bool uniform_sign = false;
            bool brick_inside = false;
            if (!is_shell && is_closed && d_center > half_diag) {
                uniform_sign = true;
                brick_inside = eval_inside(center);
            } else if (!is_shell && !is_closed && d_center > 2.0f * half_diag) {
                const double w_center = EvalFastWindingNumber(mesh_view, info, fwn_nodes, center);
                if (w_center < 0.15 || w_center > 0.85) {
                    uniform_sign = true;
                    brick_inside = w_center > 0.5;
                }
            }

            float* dst = cand_raw_phi.data() + static_cast<size_t>(ci) * kFineSdfBrickVoxels;
            float min_abs = FLT_MAX;
            for (uint32_t lz = 0u; lz < kFineSdfBrickEdge; ++lz) {
                const float pz = origin[2] + static_cast<float>(bz * kFineSdfBrickEdge + lz) * h;
                for (uint32_t ly = 0u; ly < kFineSdfBrickEdge; ++ly) {
                    const float py = origin[1] + static_cast<float>(by * kFineSdfBrickEdge + ly) * h;
                    for (uint32_t lx = 0u; lx < kFineSdfBrickEdge; ++lx) {
                        const float px = origin[0] + static_cast<float>(bx * kFineSdfBrickEdge + lx) * h;
                        const math::Vec3 p{px, py, pz};
                        float best_sq = FLT_MAX;
                        for (const TriVerts& tri : local_tris) {
                            const auto cp = ClosestTrianglePoint(p, tri.a, tri.b, tri.c);
                            const float sq = (p - cp.point).LengthSq();
                            if (sq < best_sq) best_sq = sq;
                        }
                        const float dist = best_sq < FLT_MAX ? std::sqrt(best_sq)
                                                             : UnsignedMeshDistance(mesh_view, info, p);
                        float phi = 0.0f;
                        if (is_shell) {
                            phi = dist - 0.5f * params.shell_thickness;
                        } else {
                            const bool inside = uniform_sign ? brick_inside : eval_inside(p);
                            phi = inside ? -dist : dist;
                        }
                        dst[FineSdfLocalVoxelIndex(lx, ly, lz)] = phi;
                        min_abs = std::min(min_abs, std::fabs(phi));
                    }
                }
            }
            cand_min_abs[ci] = min_abs;
        }
    });

    // Keep exact narrow-band bricks plus full [-1, +2] tricubic stencil closure for |phi| <= band_radius.
    std::vector<uint8_t> keep_cell(coarse_cell_count, 0u);
    std::vector<uint8_t> primary_cell(coarse_cell_count, 0u);
    std::vector<uint32_t> cell_to_cand(coarse_cell_count, ~0u);
    for (uint32_t ci = 0u; ci < cand_count; ++ci) cell_to_cand[cand_cells[ci]] = ci;

    for (uint32_t ci = 0u; ci < cand_count; ++ci) {
        const uint32_t cell_idx = cand_cells[ci];
        if (cand_min_abs[ci] <= active_band) keep_cell[cell_idx] = 1u;
        if (cand_min_abs[ci] > band_radius) continue;
        primary_cell[cell_idx] = 1u;
        const uint32_t bx = cell_idx % bdims[0];
        const uint32_t by = (cell_idx / bdims[0]) % bdims[1];
        const uint32_t bz = cell_idx / (bdims[0] * bdims[1]);
        const float* src = cand_raw_phi.data() + static_cast<size_t>(ci) * kFineSdfBrickVoxels;
        for (uint32_t lz = 0u; lz < kFineSdfBrickEdge; ++lz) {
            for (uint32_t ly = 0u; ly < kFineSdfBrickEdge; ++ly) {
                for (uint32_t lx = 0u; lx < kFineSdfBrickEdge; ++lx) {
                    if (std::fabs(src[FineSdfLocalVoxelIndex(lx, ly, lz)]) > band_radius) continue;
                    const int32_t gx = static_cast<int32_t>(bx * kFineSdfBrickEdge + lx);
                    const int32_t gy = static_cast<int32_t>(by * kFineSdfBrickEdge + ly);
                    const int32_t gz = static_cast<int32_t>(bz * kFineSdfBrickEdge + lz);
                    const int32_t x0 = std::max(0, (gx - 1) >> 3);
                    const int32_t x1 = std::min(static_cast<int32_t>(bdims[0]) - 1, (gx + 2) >> 3);
                    const int32_t y0 = std::max(0, (gy - 1) >> 3);
                    const int32_t y1 = std::min(static_cast<int32_t>(bdims[1]) - 1, (gy + 2) >> 3);
                    const int32_t z0 = std::max(0, (gz - 1) >> 3);
                    const int32_t z1 = std::min(static_cast<int32_t>(bdims[2]) - 1, (gz + 2) >> 3);
                    for (int32_t nz = z0; nz <= z1; ++nz) {
                        for (int32_t ny = y0; ny <= y1; ++ny) {
                            for (int32_t nx = x0; nx <= x1; ++nx) {
                                const uint32_t ncell =
                                    (static_cast<uint32_t>(nz) * bdims[1] + static_cast<uint32_t>(ny)) *
                                    bdims[0] + static_cast<uint32_t>(nx);
                                if (cell_to_cand[ncell] != ~0u) keep_cell[ncell] = 1u;
                            }
                        }
                    }
                }
            }
        }
    }

    // Compact active bricks in canonical (bz, by, bx) order and build L0/L1 occupancy bitmasks.
    out.coarse_cells.assign(coarse_cell_count, FineSdfPackCoarseCell(kFineSdfEmptyBrickMask, 0u));
    const uint32_t l1_dims[3] = {
        (bdims[0] + kFineSdfL1SuperblockEdge - 1u) / kFineSdfL1SuperblockEdge,
        (bdims[1] + kFineSdfL1SuperblockEdge - 1u) / kFineSdfL1SuperblockEdge,
        (bdims[2] + kFineSdfL1SuperblockEdge - 1u) / kFineSdfL1SuperblockEdge};
    const uint32_t l1_total_bits = l1_dims[0] * l1_dims[1] * l1_dims[2];
    out.occupancy_l0.assign(static_cast<size_t>(FineSdfBitWords(coarse_cell_count)), 0ull);
    out.occupancy_l1.assign(static_cast<size_t>(FineSdfBitWords(l1_total_bits)), 0ull);

    std::vector<uint32_t> active_cells;
    std::vector<uint32_t> active_cand_idx;
    active_cells.reserve(cand_count);
    active_cand_idx.reserve(cand_count);
    for (uint32_t c = 0u; c < coarse_cell_count; ++c) {
        if (keep_cell[c] != 0u && cell_to_cand[c] != ~0u) {
            const uint32_t bid = static_cast<uint32_t>(active_cells.size());
            const uint32_t flags = primary_cell[c] ? 0u : kFineSdfCellGuardOnly;
            out.coarse_cells[c] = FineSdfPackCoarseCell(bid, flags);
            out.occupancy_l0[c >> 6u] |= (1ull << (c & 63u));
            const uint32_t bx = c % bdims[0];
            const uint32_t by = (c / bdims[0]) % bdims[1];
            const uint32_t bz = c / (bdims[0] * bdims[1]);
            const uint32_t sbit = ((bz >> 2u) * l1_dims[1] + (by >> 2u)) * l1_dims[0] + (bx >> 2u);
            out.occupancy_l1[sbit >> 6u] |= (1ull << (sbit & 63u));
            active_cells.push_back(c);
            active_cand_idx.push_back(cell_to_cand[c]);
        } else {
            const uint32_t flags = cell_inside[c] ? kFineSdfCellInside : 0u;
            out.coarse_cells[c] = FineSdfPackCoarseCell(kFineSdfEmptyBrickMask, flags);
        }
    }

    const uint32_t brick_count = static_cast<uint32_t>(active_cells.size());
    out.bricks.resize(static_cast<size_t>(brick_count) * kFineSdfBrickVoxels, 0);
    out.brick_bounds.resize(brick_count);

    // Apply gated Laplacian compensation, crease/thin-shell flags, and int16 quantization.
    const int32_t dim_x = static_cast<int32_t>(bdims[0] * kFineSdfBrickEdge);
    const int32_t dim_y = static_cast<int32_t>(bdims[1] * kFineSdfBrickEdge);
    const int32_t dim_z = static_cast<int32_t>(bdims[2] * kFineSdfBrickEdge);
    auto read_raw = [&](int32_t gx, int32_t gy, int32_t gz, float& val_out) -> bool {
        if (gx < 0 || gy < 0 || gz < 0 || gx >= dim_x || gy >= dim_y || gz >= dim_z) return false;
        const uint32_t cell_idx =
            (static_cast<uint32_t>(gz >> 3) * bdims[1] + static_cast<uint32_t>(gy >> 3)) *
            bdims[0] + static_cast<uint32_t>(gx >> 3);
        const uint32_t ci = cell_to_cand[cell_idx];
        if (ci == ~0u) return false;
        val_out = cand_raw_phi[static_cast<size_t>(ci) * kFineSdfBrickVoxels +
                               FineSdfLocalVoxelIndex(static_cast<uint32_t>(gx & 7),
                                                      static_cast<uint32_t>(gy & 7),
                                                      static_cast<uint32_t>(gz & 7))];
        return true;
    };

    const float inv_2h = 0.5f / h;
    ParallelForRange(brick_count, [&](uint32_t begin, uint32_t end) {
        for (uint32_t bi = begin; bi < end; ++bi) {
            const uint32_t cell_idx = active_cells[bi];
            const uint32_t ci = active_cand_idx[bi];
            const uint32_t bx = cell_idx % bdims[0];
            const uint32_t by = (cell_idx / bdims[0]) % bdims[1];
            const uint32_t bz = cell_idx / (bdims[0] * bdims[1]);
            const float* src = cand_raw_phi.data() + static_cast<size_t>(ci) * kFineSdfBrickVoxels;
            int16_t* dst = out.bricks.data() + static_cast<size_t>(bi) * kFineSdfBrickVoxels;

            bool has_sharp = false;
            bool has_thin_shell = false;
            for (uint32_t lz = 0u; lz < kFineSdfBrickEdge; ++lz) {
                const int32_t gz = static_cast<int32_t>(bz * kFineSdfBrickEdge + lz);
                for (uint32_t ly = 0u; ly < kFineSdfBrickEdge; ++ly) {
                    const int32_t gy = static_cast<int32_t>(by * kFineSdfBrickEdge + ly);
                    for (uint32_t lx = 0u; lx < kFineSdfBrickEdge; ++lx) {
                        const int32_t gx = static_cast<int32_t>(bx * kFineSdfBrickEdge + lx);
                        const float phi = src[FineSdfLocalVoxelIndex(lx, ly, lz)];
                        if (std::fabs(phi) > 2.0f * h) continue;
                        float pxm, pxp, pym, pyp, pzm, pzp;
                        if (read_raw(gx - 1, gy, gz, pxm) && read_raw(gx + 1, gy, gz, pxp) &&
                            read_raw(gx, gy - 1, gz, pym) && read_raw(gx, gy + 1, gz, pyp) &&
                            read_raw(gx, gy, gz - 1, pzm) && read_raw(gx, gy, gz + 1, pzp)) {
                            const float dx = (pxp - pxm) * inv_2h;
                            const float dy = (pyp - pym) * inv_2h;
                            const float dz = (pzp - pzm) * inv_2h;
                            const float g2 = dx * dx + dy * dy + dz * dz;
                            if (g2 < 0.85f * 0.85f) has_sharp = true;
                            if (phi < 0.0f &&
                                ((pxp > phi && pxm > phi) || (pyp > phi && pym > phi) ||
                                 (pzp > phi && pzm > phi))) {
                                has_thin_shell = true;
                            }
                        }
                    }
                }
            }

            uint32_t flags = out.coarse_cells[cell_idx] & ~kFineSdfEmptyBrickMask;
            if (has_sharp) flags |= kFineSdfCellSharp;
            if (has_thin_shell) flags |= kFineSdfCellThinShell;
            out.coarse_cells[cell_idx] = FineSdfPackCoarseCell(bi, flags);

            int16_t min_q = 32767;
            int16_t max_q = -32767;
            for (uint32_t lz = 0u; lz < kFineSdfBrickEdge; ++lz) {
                const int32_t gz = static_cast<int32_t>(bz * kFineSdfBrickEdge + lz);
                for (uint32_t ly = 0u; ly < kFineSdfBrickEdge; ++ly) {
                    const int32_t gy = static_cast<int32_t>(by * kFineSdfBrickEdge + ly);
                    for (uint32_t lx = 0u; lx < kFineSdfBrickEdge; ++lx) {
                        const int32_t gx = static_cast<int32_t>(bx * kFineSdfBrickEdge + lx);
                        const uint32_t lidx = FineSdfLocalVoxelIndex(lx, ly, lz);
                        const float phi = src[lidx];
                        float phi_ctrl = phi;
                        if (params.prefilter_bspline) {
                            float pxm, pxp, pym, pyp, pzm, pzp;
                            if (read_raw(gx - 1, gy, gz, pxm) && read_raw(gx + 1, gy, gz, pxp) &&
                                read_raw(gx, gy - 1, gz, pym) && read_raw(gx, gy + 1, gz, pyp) &&
                                read_raw(gx, gy, gz - 1, pzm) && read_raw(gx, gy, gz + 1, pzp)) {
                                const float dx = (pxp - pxm) * inv_2h;
                                const float dy = (pyp - pym) * inv_2h;
                                const float dz = (pzp - pzm) * inv_2h;
                                const float g2 = dx * dx + dy * dy + dz * dz;
                                const float psi = Smoothstep(g2, 0.75f, 0.95f);
                                const float lap = (pxp + pxm + pyp + pym + pzp + pzm) - 6.0f * phi;
                                float corr = (1.0f / 6.0f) * psi *
                                             std::clamp(lap, -0.25f * h, 0.25f * h);
                                if (has_thin_shell) {
                                    const float max_c = 0.4f * std::fabs(phi);
                                    corr = std::clamp(corr, -max_c, max_c);
                                }
                                phi_ctrl = phi - corr;
                            }
                        }
                        const int16_t q = QuantizeI16(phi_ctrl, inv_phi_scale);
                        dst[lidx] = q;
                        min_q = std::min(min_q, q);
                        max_q = std::max(max_q, q);
                    }
                }
            }
            out.brick_bounds[bi] = {min_q, max_q};
        }
    });

    out.header.origin[0] = origin[0];
    out.header.origin[1] = origin[1];
    out.header.origin[2] = origin[2];
    out.header.voxel_size = h;
    out.header.inv_voxel_size = 1.0f / h;
    out.header.phi_scale = phi_scale;
    out.header.coarse_phi_scale = coarse_phi_scale;
    out.header.band_radius = band_radius;
    out.header.brick_dims[0] = bdims[0];
    out.header.brick_dims[1] = bdims[1];
    out.header.brick_dims[2] = bdims[2];
    out.header.flags = (params.prefilter_bspline ? kFineSdfFlagPrefilteredBspline : 0u) |
                       (is_closed ? kFineSdfFlagClosedMesh : 0u) |
                       (params.hybrid_sharp_snap ? kFineSdfFlagHybridSharpSnap : 0u);
    out.header.coarse_cell_offset = 0u;
    out.header.coarse_phi_offset = 0u;
    out.header.brick_offset = 0u;
    out.header.occ_l0_offset = 0u;

    out.aux.brick_count = brick_count;
    out.aux.occ_l1_offset = 0u;
    out.aux.occ_l1_dims[0] = l1_dims[0];
    out.aux.occ_l1_dims[1] = l1_dims[1];
    out.aux.occ_l1_dims[2] = l1_dims[2];
    out.aux.reserved = 0u;
    out.aux.local_com[0] = local_com.x;
    out.aux.local_com[1] = local_com.y;
    out.aux.local_com[2] = local_com.z;
    out.aux.bound_radius = std::sqrt(bound_r_sq);
    return out;
}

std::vector<uint8_t> EncodeFineSdf(const FineSdfData& data) {
    FineSdfHeader hdr = data.header;
    hdr.coarse_cell_offset = 0u;
    hdr.coarse_phi_offset = 0u;
    hdr.brick_offset = 0u;
    hdr.occ_l0_offset = 0u;
    FineSdfAuxHeader aux = data.aux;
    aux.occ_l1_offset = 0u;

    std::vector<uint8_t> payload;
    const size_t approx = data.coarse_cells.size() * sizeof(uint32_t) +
                          data.coarse_phi.size() * sizeof(int16_t) + 4u +
                          data.brick_bounds.size() * sizeof(FineSdfBrickBounds) +
                          data.occupancy_l1.size() * sizeof(uint64_t) +
                          data.occupancy_l0.size() * sizeof(uint64_t) +
                          data.bricks.size() * sizeof(int16_t);
    payload.reserve(approx);
    AppendBytes(payload, data.coarse_cells.data(), data.coarse_cells.size());
    AppendBytes(payload, data.coarse_phi.data(), data.coarse_phi.size());
    if ((data.coarse_phi.size() & 1u) != 0u) {
        const int16_t pad = 0;
        AppendBytes(payload, &pad, 1u);
    }
    AppendBytes(payload, data.brick_bounds.data(), data.brick_bounds.size());
    AppendBytes(payload, data.occupancy_l1.data(), data.occupancy_l1.size());
    AppendBytes(payload, data.occupancy_l0.data(), data.occupancy_l0.size());
    AppendBytes(payload, data.bricks.data(), data.bricks.size());

    const uint32_t crc = ComputeCrc32(payload.data(), payload.size());
    const uint32_t reserved = 0u;

    std::vector<uint8_t> out;
    out.reserve(8u + sizeof(FineSdfHeader) + sizeof(FineSdfAuxHeader) + 8u + payload.size());
    AppendBytes(out, kFineSdfMagic, 4u);
    AppendBytes(out, &kFineSdfFormatVersion, 1u);
    AppendBytes(out, &hdr, 1u);
    AppendBytes(out, &aux, 1u);
    AppendBytes(out, &crc, 1u);
    AppendBytes(out, &reserved, 1u);
    AppendBytes(out, payload.data(), payload.size());
    return out;
}

bool DecodeFineSdf(const uint8_t* bytes, size_t size, FineSdfData* out) {
    if (!bytes || !out) return false;
    const size_t header_bytes = 8u + sizeof(FineSdfHeader) + sizeof(FineSdfAuxHeader) + 8u;
    if (size < header_bytes) return false;

    size_t cursor = 0u;
    char magic[4] = {};
    uint32_t version = 0u;
    FineSdfHeader hdr{};
    FineSdfAuxHeader aux{};
    uint32_t expected_crc = 0u;
    uint32_t reserved = 0u;
    if (!ReadBytes(bytes, size, cursor, magic, 4u) ||
        !ReadBytes(bytes, size, cursor, &version, 1u) ||
        !ReadBytes(bytes, size, cursor, &hdr, 1u) ||
        !ReadBytes(bytes, size, cursor, &aux, 1u) ||
        !ReadBytes(bytes, size, cursor, &expected_crc, 1u) ||
        !ReadBytes(bytes, size, cursor, &reserved, 1u)) {
        return false;
    }
    if (std::memcmp(magic, kFineSdfMagic, 4u) != 0 || version != kFineSdfFormatVersion) {
        return false;
    }
    if (!(hdr.voxel_size > 0.0f) || !(hdr.inv_voxel_size > 0.0f) ||
        !(hdr.phi_scale > 0.0f) || !(hdr.coarse_phi_scale > 0.0f) ||
        !std::isfinite(hdr.origin[0]) || !std::isfinite(hdr.origin[1]) ||
        !std::isfinite(hdr.origin[2]) || !std::isfinite(hdr.band_radius) ||
        hdr.brick_dims[0] == 0u || hdr.brick_dims[1] == 0u || hdr.brick_dims[2] == 0u ||
        hdr.brick_dims[0] > 128u || hdr.brick_dims[1] > 128u || hdr.brick_dims[2] > 128u) {
        return false;
    }

    const uint32_t actual_crc = ComputeCrc32(bytes + cursor, size - cursor);
    if (actual_crc != expected_crc) return false;

    const uint64_t n_cells = FineSdfCoarseCellCount(hdr);
    const uint64_t n_corners = FineSdfCoarseCornerCount(hdr);
    const uint64_t n_bricks = aux.brick_count;
    const uint64_t n_l1_bits =
        uint64_t{aux.occ_l1_dims[0]} * aux.occ_l1_dims[1] * aux.occ_l1_dims[2];
    const uint64_t n_l1_words = FineSdfBitWords(n_l1_bits);
    const uint64_t n_l0_words = FineSdfBitWords(n_cells);
    if (n_bricks > n_cells) return false;

    FineSdfData decoded{};
    decoded.header = hdr;
    decoded.aux = aux;
    decoded.coarse_cells.resize(static_cast<size_t>(n_cells));
    decoded.coarse_phi.resize(static_cast<size_t>(n_corners));
    decoded.brick_bounds.resize(static_cast<size_t>(n_bricks));
    decoded.occupancy_l1.resize(static_cast<size_t>(n_l1_words));
    decoded.occupancy_l0.resize(static_cast<size_t>(n_l0_words));
    decoded.bricks.resize(static_cast<size_t>(n_bricks * kFineSdfBrickVoxels));

    if (!ReadBytes(bytes, size, cursor, decoded.coarse_cells.data(), decoded.coarse_cells.size()))
        return false;
    if (!ReadBytes(bytes, size, cursor, decoded.coarse_phi.data(), decoded.coarse_phi.size()))
        return false;
    if ((n_corners & 1u) != 0u) {
        int16_t pad = 0;
        if (!ReadBytes(bytes, size, cursor, &pad, 1u)) return false;
    }
    if (!ReadBytes(bytes, size, cursor, decoded.brick_bounds.data(), decoded.brick_bounds.size()))
        return false;
    if (!ReadBytes(bytes, size, cursor, decoded.occupancy_l1.data(), decoded.occupancy_l1.size()))
        return false;
    if (!ReadBytes(bytes, size, cursor, decoded.occupancy_l0.data(), decoded.occupancy_l0.size()))
        return false;
    if (!ReadBytes(bytes, size, cursor, decoded.bricks.data(), decoded.bricks.size()))
        return false;
    if (cursor != size) return false;

    for (uint32_t cell : decoded.coarse_cells) {
        if (!FineSdfIsEmptyCell(cell) && FineSdfBrickId(cell) >= aux.brick_count) return false;
    }
    *out = std::move(decoded);
    return true;
}

bool SaveFineSdfFile(const std::string& path, const FineSdfData& data) {
    const std::vector<uint8_t> bytes = EncodeFineSdf(data);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    return f.good();
}

bool LoadFineSdfFile(const std::string& path, FineSdfData* out) {
    if (!out) return false;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streampos end_pos = f.tellg();
    if (end_pos <= 0) return false;
    std::vector<uint8_t> bytes(static_cast<size_t>(end_pos));
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f.good()) return false;
    return DecodeFineSdf(bytes.data(), bytes.size(), out);
}

}  // namespace nuka::collision::sdf
