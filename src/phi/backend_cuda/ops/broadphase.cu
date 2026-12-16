// ---------------------------------------------------------------------------
// PHI v2 CUDA backend — M5 broadphase ops (plan §3.5):
//   BuildAabbs        : per-body world-space AABB from shape_table + body_pose.
//   LbvhBuild         : per-env Karras 2012 LBVH over the env's body AABB set.
//   LbvhQueryPairs    : LBVH overlap query -> candidate_pairs (+ pair_count
//                       watermark), with TAGGED FILTERING folded in (contype/
//                       conaffinity bitmask + sorted excluded-pair binary search
//                       + same-body drop + cross-env gating).
//
// KERNEL BODIES ARE LINE-BY-LINE PORTS of the standalone collision sources
// (broadphase_lbvh.cu / lbvh_traversal.cuh) — the
// algorithm + the pair stable radix sort + exclusive scan D1 anchors are
// preserved (cub::DeviceRadixSort::SortPairs + DeviceScan::ExclusiveScan, the very
// primitives thrust dispatched to, drawing from a pre-allocated scratch so the op
// captures into a CUDA graph). Only the I/O wiring changes (inputs are the arena/
// Model device pointers; node/morton/visit + sort scratch are arena-resident; the
// output is the candidate_pairs Data fields).
//
// FAMILY GATING (plan §3.5 / op_schema kContactFamily*): the broadphase ops do
// real work ONLY for kContactFamilyPairDriven. The union slot-template family
// (the gate-pinned grasp / NkUnionN1 production path) and the fused-foot family
// run their OWN detection and never read candidate_pairs, so these ops EARLY-
// EXIT for them — the union StepPlanned graph stays bit-identical to M4 (these
// ops enqueue nothing in the captured stream). BuildAabbs writes only the
// body_aabb_* scratch the union path never reads, so it is harmless either way,
// but it too early-exits unless pair-driven to keep the captured graph minimal.
// ---------------------------------------------------------------------------

#include <cuda_runtime.h>

#include <cfloat>
#include <limits>
#include <stdexcept>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

// cub::Sum was removed in CUDA 13's CCCL; cuda::std::plus replaces it there.
#if __CUDACC_VER_MAJOR__ >= 13
#include <cuda/std/functional>
namespace { using NkScanSumOp = ::cuda::std::plus<>; }
#else
namespace { using NkScanSumOp = ::cub::Sum; }
#endif

#include "collision/lbvh_batched.cuh"   // BuildLbvhBatchedNodes (shared env-build)
#include "collision/lbvh_node.cuh"      // LbvhNode (query traversal)
#include "collision/mesh_surface_types.hpp"
#include "collision/shape_kind.hpp"     // nuka::collision::ShapeKind (R2: one enum)
#include "collision/contact_query.hpp"
#include "math/transform.hpp"
#include "math/vec3.hpp"
#include "nk/model/generated/views.hpp"  // ModelView / DataView (complete types)
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/ops/nk_op_registrations.cuh"
#include "phi/backend_cuda/ops/prims_types.cuh"  // kShapeTableRowStride (shared)
#include "phi/backend_cuda/ops/registry.cuh"
#include "phi/op_schema.hpp"

namespace nuka::phi {

namespace {

namespace cg = ::nuka::collision::gpu;
constexpr uint32_t kBlockSize = 128u;

// Round up to the 256B section alignment the Arena lays the scratch out at (so
// every scratch sub-region is 256B-aligned device memory).
constexpr uint64_t kScratchAlign = 256u;
inline __host__ uint64_t AlignScratch(uint64_t v) {
    return (v + (kScratchAlign - 1u)) & ~(kScratchAlign - 1u);
}

// Sorting keys, permutations, and pair snapshots share the compact rigid-slot domain.
// Per-environment counts and prefixes occupy separate aligned regions.
struct PairSortScratchLayout {
    uint64_t temp_bytes = 0u;   // cub temp-storage region size (max of sort/scan).
    uint64_t keys_in_off = 0u;  // byte offset of the unsorted u64 keys.
    uint64_t keys_out_off = 0u; // byte offset of the sorted u64 keys.
    uint64_t perms_in_off = 0u; // byte offset of the unsorted u32 source slots.
    uint64_t perms_out_off = 0u;// byte offset of the sorted u32 source slots.
    uint64_t snap_off = 0u;     // byte offset of the pair snapshot (2 u32/slot).
    uint64_t clamp_off = 0u;    // byte offset of the clamped per-env counts.
    uint64_t prefix_off = 0u;   // byte offset of the per-env live-count prefix.
    uint64_t total = 0u;        // full segment byte size.
    explicit PairSortScratchLayout(uint32_t sort_slots, uint32_t env_count) {
        const int n = static_cast<int>(sort_slots);
        size_t sort_bytes = 0u;
        if (cub::DeviceRadixSort::SortPairs<uint64_t, uint32_t>(
            nullptr, sort_bytes, static_cast<const uint64_t*>(nullptr),
            static_cast<uint64_t*>(nullptr), static_cast<const uint32_t*>(nullptr),
            static_cast<uint32_t*>(nullptr), n) != cudaSuccess) throw std::runtime_error("CUB workspace operation failed");
        size_t scan_bytes = 0u;
        if (cub::DeviceScan::ExclusiveScan(
            nullptr, scan_bytes, static_cast<uint32_t*>(nullptr),
            static_cast<uint32_t*>(nullptr), NkScanSumOp{}, 0u,
            static_cast<int>(env_count)) != cudaSuccess) throw std::runtime_error("CUB workspace operation failed");
        temp_bytes = sort_bytes > scan_bytes ? sort_bytes : scan_bytes;
        const uint64_t kbytes = static_cast<uint64_t>(sort_slots) * sizeof(uint64_t);
        const uint64_t pbytes = static_cast<uint64_t>(sort_slots) * sizeof(uint32_t);
        const uint64_t ebytes = static_cast<uint64_t>(env_count) * sizeof(uint32_t);
        keys_in_off = AlignScratch(temp_bytes);
        keys_out_off = AlignScratch(keys_in_off + kbytes);
        perms_in_off = AlignScratch(keys_out_off + kbytes);
        perms_out_off = AlignScratch(perms_in_off + pbytes);
        snap_off = AlignScratch(perms_out_off + pbytes);
        clamp_off = AlignScratch(snap_off + 2u * pbytes);
        prefix_off = AlignScratch(clamp_off + ebytes);
        total = AlignScratch(prefix_off + ebytes);
    }
};
// env_status diagnostic bits (kEnvStatus*) are shared in op_schema.hpp so the
// broadphase and CRBA ops agree on the readout layout.

// shape_table record: R1 GREW it 8 -> 10 packed f32 / body row
// (Model::PairDrivenShape). Lanes 0..7 unchanged; lanes 8/9 = body_id (int32) +
// group (uint32), the shape->body indirection. L-RECON-D GREW it 10 -> 12,
// appending the per-shape hull slice in lanes 10/11; the AABB broadphase reads
// only lanes 0..9 (the hull bound radius is baked into params[0] at cook), so it
// just needs the WIDENED stride to index the right row.
struct ShapeDev {
    uint32_t   kind;
    float      p[4];        // sphere r / capsule r,hh / box he.xyz
    uint32_t   contype;
    uint32_t   conaffinity;
    uint32_t   sdf_grid;
    int32_t    body_id;     // owning body row, or -1 == static (R1).
    uint32_t   group;       // signed collision-group filter key (R1).
};
__forceinline__ __device__ ShapeDev LoadShape(const float* table, uint32_t row) {
    const float* q = table + static_cast<size_t>(row) * nkops::kShapeTableRowStride;
    ShapeDev s;
    s.kind = __float_as_uint(q[0]);
    s.p[0] = q[1]; s.p[1] = q[2]; s.p[2] = q[3]; s.p[3] = q[4];
    s.contype = __float_as_uint(q[5]);
    s.conaffinity = __float_as_uint(q[6]);
    s.sdf_grid = __float_as_uint(q[7]);
    s.body_id = static_cast<int32_t>(__float_as_uint(q[8]));
    s.group = __float_as_uint(q[9]);
    return s;
}

// Shape kinds — R2: the ONE shared enum (collision/shape_kind.hpp). These local
// aliases keep the kernel switch text identical while removing the divergent
// copy-pasted sentinel block. Only the extents matter for the AABB.
constexpr uint32_t kKindSphere      = ::nuka::collision::kShapeSphere;
constexpr uint32_t kKindCapsule     = ::nuka::collision::kShapeCapsule;
constexpr uint32_t kKindBox         = ::nuka::collision::kShapeBox;
constexpr uint32_t kKindPlane       = ::nuka::collision::kShapePlane;
constexpr uint32_t kKindConvexHull  = ::nuka::collision::kShapeConvexHull;
constexpr uint32_t kKindSdfMesh     = ::nuka::collision::kShapeSdfMesh;
constexpr uint32_t kKindHeightfield = ::nuka::collision::kShapeHeightfield;
constexpr uint32_t kKindCylinder    = ::nuka::collision::kShapeCylinder;

__forceinline__ __device__ math::Vec3 RotAbs(math::Quat q, math::Vec3 v) {
    // |R| * v applied component-wise: the world AABB half-extent of a local box
    // is sum_k |col_k| * he_k; we build it from the absolute rotation columns.
    const math::Vec3 qv{q.x, q.y, q.z};
    auto rot = [&](math::Vec3 e) {
        const math::Vec3 t = 2.0f * qv.Cross(e);
        return e + q.w * t + qv.Cross(t);
    };
    const math::Vec3 cx = rot(math::Vec3{1, 0, 0});
    const math::Vec3 cy = rot(math::Vec3{0, 1, 0});
    const math::Vec3 cz = rot(math::Vec3{0, 0, 1});
    return {fabsf(cx.x) * v.x + fabsf(cy.x) * v.y + fabsf(cz.x) * v.z,
            fabsf(cx.y) * v.x + fabsf(cy.y) * v.y + fabsf(cz.y) * v.z,
            fabsf(cx.z) * v.x + fabsf(cy.z) * v.y + fabsf(cz.z) * v.z};
}

// --- BuildAabbs -------------------------------------------------------------
// One thread per (env x body). Derives the world AABB from the shape primitive
// extents + the body world pose, inflated by `margin`.
__global__ void BuildAabbsKernel(const float* __restrict__ shape_table,
                                 const math::Transform* __restrict__ body_pose,
                                 const collision::MeshSurfaceInfo* __restrict__ mesh_info,
                                 const collision::MeshBvhNode* __restrict__ mesh_nodes,
                                 uint32_t total_bodies,
                                 uint32_t bodies_per_env,
                                 float margin, float dt, float query_reach,
                                 const math::Vec3* __restrict__ linear_velocity,
                                 const math::Vec3* __restrict__ angular_velocity,
                                 const float* __restrict__ previous_motion,
                                 math::Vec3* __restrict__ out_lo,
                                 math::Vec3* __restrict__ out_hi) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_bodies) return;
    const uint32_t row = gid - (gid / bodies_per_env) * bodies_per_env;
    const ShapeDev s = LoadShape(shape_table, row);
    const math::Transform xf = body_pose[gid];
    math::Vec3 center = xf.position;
    math::Vec3 he{0, 0, 0};
    float r = 0.0f;
    switch (s.kind) {
        case kKindSphere:     r = s.p[0]; he = {r, r, r}; break;
        case kKindCapsule:    r = s.p[0]; he = RotAbs(xf.rotation,
                                  math::Vec3{r, r, r + s.p[1]}); break;
        case kKindBox:        he = RotAbs(xf.rotation,
                                  math::Vec3{s.p[0], s.p[1], s.p[2]}); break;
        // Cylinder: per world axis hh*|a_i| + r*sqrt(1 - a_i^2) for the world axis a (exact).
        case kKindCylinder: {
            const math::Vec3 qv{xf.rotation.x, xf.rotation.y, xf.rotation.z};
            const math::Vec3 ez{0.0f, 0.0f, 1.0f};
            const math::Vec3 tz = 2.0f * qv.Cross(ez);
            const math::Vec3 a = ez + xf.rotation.w * tz + qv.Cross(tz);
            he = {s.p[1] * fabsf(a.x) + s.p[0] * sqrtf(fmaxf(0.0f, 1.0f - a.x * a.x)),
                  s.p[1] * fabsf(a.y) + s.p[0] * sqrtf(fmaxf(0.0f, 1.0f - a.y * a.y)),
                  s.p[1] * fabsf(a.z) + s.p[0] * sqrtf(fmaxf(0.0f, 1.0f - a.z * a.z))};
            break;
        }
        // Hull: conservative BOUND-RADIUS sphere (p[0] = the cooked max |vertex|
        // — rotation-invariant, so no RotAbs needed).
        case kKindConvexHull: r = s.p[0]; he = {r, r, r}; break;
        // SDF mesh: p[1..3] = the cooked per-axis grid bound (a rotated box);
        // a cook without the stamp falls back to the p[0] bound-radius cube.
        case kKindSdfMesh:
            if (mesh_info != nullptr && mesh_nodes != nullptr && mesh_info[row].node_count > 0u) {
                const auto& bounds = mesh_nodes[mesh_info[row].node_offset];
                const math::Vec3 local_center = (bounds.lower + bounds.upper) * 0.5f;
                const math::Vec3 qv{xf.rotation.x, xf.rotation.y, xf.rotation.z};
                const math::Vec3 twice_cross = 2.0f * qv.Cross(local_center);
                center = center + local_center + xf.rotation.w * twice_cross + qv.Cross(twice_cross);
                he = RotAbs(xf.rotation, (bounds.upper - bounds.lower) * 0.5f);
            } else if (s.p[1] > 0.0f && s.p[2] > 0.0f && s.p[3] > 0.0f) {
                he = RotAbs(xf.rotation, math::Vec3{s.p[1], s.p[2], s.p[3]});
            } else {
                r = s.p[0]; he = {r, r, r};
            }
            break;
        // Bound the full solid triangle prisms, including their downward extrusion.
        // A penetrating shape remains a candidate after its top crosses the sampled surface.
        case kKindHeightfield: {
            const float hx = s.p[0];           // half X span (grid centre -> edge)
            const float hy = s.p[1];           // half Y span
            const float zmin = s.p[2] - collision::HeightfieldPrismExtrusion(s.p[3] - s.p[2]);
            const float zmax = s.p[3];
            const float hz = 0.5f * (zmax - zmin);
            const float zc = 0.5f * (zmax + zmin);  // local z-centre offset.
            he = RotAbs(xf.rotation, math::Vec3{hx, hy, hz});
            // Rotate the asymmetric local volume's centre into world space.
            const math::Quat q = xf.rotation;
            const math::Vec3 qv{q.x, q.y, q.z};
            const math::Vec3 zloc{0.0f, 0.0f, zc};
            const math::Vec3 tt = 2.0f * qv.Cross(zloc);
            const math::Vec3 zoff_w = zloc + q.w * tt + qv.Cross(tt);
            const math::Vec3 c2 = xf.position + zoff_w;
            const float m = margin;
            out_lo[gid] = {c2.x - he.x - m, c2.y - he.y - m, c2.z - he.z - m};
            out_hi[gid] = {c2.x + he.x + m, c2.y + he.y + m, c2.z + he.z + m};
            return;
        }
        case kKindPlane:
            // An unbounded half-space must retain candidates at every penetration
            // depth and lateral position. Symmetric finite limits keep Morton centers finite.
            out_lo[gid] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            out_hi[gid] = {FLT_MAX, FLT_MAX, FLT_MAX};
            return;
        default:
            out_lo[gid] = {FLT_MAX, FLT_MAX, FLT_MAX};
            out_hi[gid] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            return;
    }
    const math::Vec3 c = center;
    const float radius = sqrtf(he.LengthSq()) + sqrtf((center - xf.position).LengthSq());
    const float speed = fmaxf(previous_motion != nullptr ? previous_motion[gid] : 0.0f,
        sqrtf(linear_velocity[gid].LengthSq()) + sqrtf(angular_velocity[gid].LengthSq()) * radius);
    const float m = fmaxf(margin, collision::ContactQueryRadius(
        collision::ContactMotionRadius(margin, dt, speed, 0.0f, kContactQueryRelaxation), query_reach));
    out_lo[gid] = {c.x - he.x - m, c.y - he.y - m, c.z - he.z - m};
    out_hi[gid] = {c.x + he.x + m, c.y + he.y + m, c.z + he.z + m};
}

// The per-env Karras build lives in collision/lbvh_batched.cuh
// (BuildLbvhBatchedNodes), shared by OpLbvhBuild below + the render TLAS.

// --- LbvhQueryPairs (tagged) ------------------------------------------------
__device__ __forceinline__ bool Overlaps(const collision::AABB& a,
                                          const collision::AABB& b) {
    if (a.max.x < b.min.x || a.min.x > b.max.x) return false;
    if (a.max.y < b.min.y || a.min.y > b.max.y) return false;
    if (a.max.z < b.min.z || a.min.z > b.max.z) return false;
    return true;
}

// Binary search a key in the ASCENDING excluded_pairs list.
__device__ __forceinline__ bool IsExcluded(const uint64_t* keys, uint32_t n,
                                           uint64_t key) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t mk = keys[mid];
        if (mk < key) lo = mid + 1u;
        else if (mk > key) hi = mid;
        else return true;
    }
    return false;
}

__device__ __forceinline__ uint32_t ReservePairSlot(uint32_t* count,
                                                     uint32_t capacity) {
    uint32_t old = *count;
    while (old < capacity) {
        const uint32_t observed = atomicCAS(count, old, old + 1u);
        if (observed == old) return old;
        old = observed;
    }
    return old;
}

// One thread per (env x leaf). Walks the env's tree, emits canonical i<j pairs
// surviving the contype/conaffinity mask + excluded-list + same-body drop. The
// pair is stored env-LOCAL (a,b in [0,N)); the cross-env gate is implicit (the
// traversal only ever touches the env's own node slice). pair_count[env] is the
// per-env watermark.
__global__ void EnvQueryPairsKernel(const cg::LbvhNode* __restrict__ nodes,
                                    const float* __restrict__ shape_table,
                                    const uint64_t* __restrict__ excluded,
                                    uint32_t excluded_count,
                                    const uint64_t* __restrict__ pair_keys,
                                    const uint32_t* __restrict__ pair_profiles,
                                    uint32_t pair_count,
                                    uint32_t bodies_per_env,
                                    uint32_t slot_stride,
                                    uint32_t rigid_slot_cap,
                                    uint32_t max_pairs,
                                    uint32_t* __restrict__ out_pairs,   // elem:2 per slot
                                    uint32_t* __restrict__ out_count,
                                    uint32_t* __restrict__ env_status) {
    const uint32_t env = blockIdx.y;
    const uint32_t N = bodies_per_env;
    if (N < 2u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) out_count[env] = 0u;
        return;
    }
    const uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= N) return;
    const uint32_t internal = N - 1u;
    const uint32_t nbase = env * (2u * N - 1u);
    const cg::LbvhNode myleaf = nodes[nbase + internal + lane];
    const collision::AABB query = myleaf.aabb;
    const int32_t my_body = myleaf.left;
    const ShapeDev sa = LoadShape(shape_table, static_cast<uint32_t>(my_body));

    int32_t stack[64];
    int32_t top = 0;
    stack[top++] = 0;  // env-local root internal node
    while (top > 0) {
        const int32_t ni = stack[--top];
        const cg::LbvhNode node = nodes[nbase + ni];
        const int32_t children[2] = {node.left, node.right};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int32_t child = children[c];
            const bool is_leaf = (static_cast<uint32_t>(child) >= internal);
            const collision::AABB& cbox = nodes[nbase + child].aabb;
            if (!Overlaps(query, cbox)) continue;
            if (is_leaf) {
                const int32_t ob = nodes[nbase + child].left;
                if (my_body < ob) {
                    const ShapeDev sb =
                        LoadShape(shape_table, static_cast<uint32_t>(ob));
                    // Two static collidables (body_id < 0 each) have no reaction
                    // side on either body, so any contact between them is an
                    // unsolvable no-op (MuJoCo/Newton skip static-static). Drop the
                    // pair so static terrain never consumes the candidate/row budget
                    // against another static.
                    if (sa.body_id < 0 && sb.body_id < 0) continue;
                    const uint32_t a32 = static_cast<uint32_t>(my_body);
                    const uint32_t b32 = static_cast<uint32_t>(ob);
                    // An authored pair bypasses the shape filter and the exclude list.
                    const bool authored =
                        nkops::AuthoredPairProfile(pair_keys, pair_profiles, pair_count, a32, b32) != ~0u;
                    if (!authored && !collision::ShapeFilterAdmits(sa.contype, sa.conaffinity, sa.group,
                                                                   sb.contype, sb.conaffinity, sb.group)) continue;
                    const uint64_t key =
                        (static_cast<uint64_t>(a32) << 32) | static_cast<uint64_t>(b32);
                    if (!authored && excluded_count > 0u &&
                        IsExcluded(excluded, excluded_count, key)) {
                        continue;
                    }
                    const uint32_t slot =
                        ReservePairSlot(&out_count[env], min(rigid_slot_cap, max_pairs));
                    // Full slot stride for addressing, but cap emission at the
                    // configured rigid pair capacity so body<->body never spills
                    // into the body<->particle sub-range.
                    if (slot < min(rigid_slot_cap, max_pairs)) {
                        const size_t at =
                            (static_cast<size_t>(env) * slot_stride + slot) * 2u;
                        out_pairs[at + 0] = a32;
                        out_pairs[at + 1] = b32;
                    } else if (env_status != nullptr) {
                        // Capacity miss: this pair was dropped. Surface it (never
                        // silent); the watermark out_count[env] also stays honest.
                        atomicOr(&env_status[env], kEnvStatusPairOverflow);
                    }
                }
            } else if (top < 63) {
                stack[top++] = child;
            }
        }
    }
}

// Pair grids up to this many threads test every leaf pair instead of walking the trees.
constexpr uint64_t kAllPairsItems = uint64_t{1} << 20u;

constexpr uint32_t kOrderedBodies = 64u;

// A block prefixes consecutive pair tiles in lexicographic order. Larger grids use a global key sort.
template <bool Ordered>
__global__ void EnvAllPairsKernel(const math::Vec3* __restrict__ aabb_lo,
                                  const math::Vec3* __restrict__ aabb_hi,
                                  const float* __restrict__ shape_table,
                                  const uint64_t* __restrict__ excluded,
                                  uint32_t excluded_count,
                                  const uint64_t* __restrict__ pair_keys,
                                  const uint32_t* __restrict__ pair_profiles,
                                  uint32_t pair_count,
                                  uint32_t bodies_per_env,
                                  uint32_t slot_stride,
                                  uint32_t rigid_slot_cap,
                                  uint32_t max_pairs,
                                  uint32_t* __restrict__ out_pairs,
                                  uint32_t* __restrict__ out_count,
                                  uint32_t* __restrict__ env_status) {
    const uint32_t env = Ordered ? blockIdx.x : blockIdx.y;
    const uint32_t N = bodies_per_env;
    const uint32_t capacity = min(rigid_slot_cap, max_pairs);
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t warp = threadIdx.x / 32u;
    constexpr uint32_t warps = kBlockSize / 32u;
    __shared__ uint32_t prefix[warps + 1u];
    uint32_t carry = 0u;
    const uint32_t tiles = Ordered ? (N * N + kBlockSize - 1u) / kBlockSize : 1u;
    for (uint32_t tile = 0u; tile < tiles; ++tile) {
        const uint32_t item = (Ordered ? tile : blockIdx.x) * kBlockSize + threadIdx.x;
        const uint32_t i = item / N, j = item % N;
        const uint32_t body0 = env * N;
        bool emit = false;
        uint32_t a32 = 0u, b32 = 0u;
        if (i < j && i < N) {
            collision::AABB first, second;
            first.min = aabb_lo[body0 + i];
            first.max = aabb_hi[body0 + i];
            second.min = aabb_lo[body0 + j];
            second.max = aabb_hi[body0 + j];
            if (Overlaps(first, second)) {
                a32 = i;
                b32 = j;
                const ShapeDev sa = LoadShape(shape_table, a32);
                const ShapeDev sb = LoadShape(shape_table, b32);
                const uint64_t key = (static_cast<uint64_t>(a32) << 32) | static_cast<uint64_t>(b32);
                const bool authored =
                    nkops::AuthoredPairProfile(pair_keys, pair_profiles, pair_count, a32, b32) != ~0u;
                emit = !(sa.body_id < 0 && sb.body_id < 0) &&
                       (authored || (collision::ShapeFilterAdmits(sa.contype, sa.conaffinity, sa.group,
                                                                  sb.contype, sb.conaffinity, sb.group) &&
                                     !(excluded_count > 0u && IsExcluded(excluded, excluded_count, key))));
            }
        }
        const uint32_t lanes = __ballot_sync(~0u, emit);
        uint32_t base = 0u;
        if constexpr (Ordered) {
            if (lane == 0u) prefix[warp + 1u] = __popc(lanes);
            __syncthreads();
            if (threadIdx.x == 0u) {
                prefix[0] = carry;
#pragma unroll
                for (uint32_t i = 0u; i < warps; ++i) prefix[i + 1u] += prefix[i];
            }
            __syncthreads();
            base = prefix[warp];
            carry = prefix[warps];
            __syncthreads();
        } else {
            if (lanes == 0u) return;
            const uint32_t leader = __ffs(lanes) - 1u;
            if (lane == leader) {
                base = out_count[env];
                while (base < capacity) {
                    const uint32_t seen = atomicCAS(&out_count[env], base, min(base + __popc(lanes), capacity));
                    if (seen == base) break;
                    base = seen;
                }
            }
            base = __shfl_sync(~0u, base, leader);
        }
        if (!emit) continue;
        const uint32_t slot = base + __popc(lanes & ((1u << lane) - 1u));
        if (slot < capacity) {
            const size_t at = (static_cast<size_t>(env) * slot_stride + slot) * 2u;
            out_pairs[at] = a32;
            out_pairs[at + 1u] = b32;
        } else if (env_status != nullptr) {
            atomicOr(&env_status[env], kEnvStatusPairOverflow);
        }
    }
    if (Ordered && threadIdx.x == 0u) out_count[env] = min(carry, capacity);
}

// Snapshot compact rigid slots and sort their global pair identities.
// Permutations address the compact snapshot, independent of particle-reserved slots.
__global__ void PairSortFillKernel(uint32_t env_count, uint32_t slot_cap,
                                   uint32_t slot_stride,
                                   const uint32_t* __restrict__ counts,
                                   const uint32_t* __restrict__ pairs,
                                   uint32_t bodies_per_env,
                                   uint32_t key_bits,
                                   uint64_t* __restrict__ keys,
                                   uint32_t* __restrict__ perms,
                                   uint32_t* __restrict__ snap) {
    const uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(env_count) * slot_cap;
    if (f >= total) return;
    const uint32_t env = static_cast<uint32_t>(f / slot_cap);
    const uint32_t slot = static_cast<uint32_t>(f - env * slot_cap);
    const uint32_t live = min(counts[env], slot_cap);
    const size_t at = (static_cast<size_t>(env) * slot_stride + slot) * 2u;
    if (slot >= live) {
        // All ones in the sorted bits too, so dead slots rank after every live pair.
        keys[f] = 0xFFFFFFFFFFFFFFFFull;
        perms[f] = 0u;
        return;
    }
    const uint32_t a = pairs[at + 0];
    const uint32_t b = pairs[at + 1];
    snap[f * 2u + 0u] = a;
    snap[f * 2u + 1u] = b;
    // Emission guarantees a < b, so the packed key is already canonical; global
    // ids keep every env's segment contiguous and ascending under one sort.
    const uint64_t ga = static_cast<uint64_t>(env) * bodies_per_env + a;
    const uint64_t gb = static_cast<uint64_t>(env) * bodies_per_env + b;
    keys[f] = (ga << key_bits) | gb;
    perms[f] = static_cast<uint32_t>(f);
}

// Prefix of the per-env clamped live counts: dst_env's sorted entries occupy
// [prefix[dst_env], prefix[dst_env] + min(count,cap)) of the global order.
__global__ void PairClampCountsKernel(const uint32_t* __restrict__ counts,
                                      uint32_t env_count, uint32_t slot_cap,
                                      uint32_t* __restrict__ clamped) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= env_count) return;
    clamped[e] = min(counts[e], slot_cap);
}

// Canonicalization pass 2: the stable sort ranked every live entry by pair id
// globally; recover the destination env from the key itself and its slot from
// the per-env prefix, then copy through the snapshot (dead slots past the
// watermark stay stale -- never consumed).
__global__ void PairSortScatterKernel(
    uint32_t env_count, uint32_t slot_cap,
    const uint64_t* __restrict__ keys_out, const uint32_t* __restrict__ perms,
    const uint32_t* __restrict__ prefix, uint32_t slot_stride,
    uint32_t bodies_per_env, uint32_t key_bits, const uint32_t* __restrict__ snap,
    uint32_t* __restrict__ pairs) {
    const uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (f >= static_cast<uint64_t>(env_count) * slot_cap) return;
    if (keys_out[f] == 0xFFFFFFFFFFFFFFFFull) return;
    const uint64_t ga = keys_out[f] >> key_bits;
    const uint32_t dst_env = static_cast<uint32_t>(ga / bodies_per_env);
    const uint32_t dst_slot = static_cast<uint32_t>(f) - prefix[dst_env];
    const size_t dst_at = (static_cast<size_t>(dst_env) * slot_stride + dst_slot) * 2u;
    const size_t src_at = static_cast<size_t>(perms[f]) * 2u;
    pairs[dst_at + 0] = snap[src_at + 0];
    pairs[dst_at + 1] = snap[src_at + 1];
}

__global__ void BeginPairQueryKernel(uint32_t* pair_count, uint32_t* env_status, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    pair_count[i] = 0u;
    if (env_status != nullptr) atomicAnd(env_status + i, ~kEnvStatusPairOverflow);
}

// --- op entry points ---------------------------------------------------------

Status OpBuildAabbs(const ModelView& model, const DataView& data,
                    const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const BuildAabbsParams*>(params);
    if (p == nullptr) return Status::Failed;
    if (p->family != kContactFamilyPairDriven) return Status::Ok;  // early-exit.
    if (p->env_count == 0u || p->bodies_per_env == 0u) return Status::Ok;
    const uint32_t total = p->env_count * p->bodies_per_env;
    const uint32_t blocks = (total + kBlockSize - 1u) / kBlockSize;
    LaunchCuda(BuildAabbsKernel, dim3(blocks), dim3(kBlockSize), 0u, stream,
               static_cast<const float*>(model.shape_table),
               static_cast<const math::Transform*>(data.body_pose),
               static_cast<const collision::MeshSurfaceInfo*>(model.mesh_surface_info),
               static_cast<const collision::MeshBvhNode*>(model.mesh_bvh_nodes),
               total, p->bodies_per_env, p->margin, p->dt, p->query_reach,
               data.body_linear_velocity, data.body_angular_velocity, data.dat_body_motion,
               data.body_aabb_lo, data.body_aabb_hi);
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::Failed;
}

Status OpLbvhBuild(const ModelView& /*model*/, const DataView& data,
                   const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const LbvhBuildParams*>(params);
    if (p == nullptr) return Status::Failed;
    if (p->family != kContactFamilyPairDriven) return Status::Ok;  // early-exit.
    const uint32_t N = p->bodies_per_env;
    const uint32_t E = p->env_count;
    if (E == 0u || N < 2u) return Status::Ok;  // a <2-body env has no pairs.
    // All-pairs grids read the body AABBs directly; only particle queries still walk the tree.
    if (!p->tree_queries && (N <= kOrderedBodies || uint64_t{N} * N * E <= kAllPairsItems)) return Status::Ok;

    auto* nodes = reinterpret_cast<cg::LbvhNode*>(data.lbvh_nodes);
    // Shared batched env-build over the arena's split lo/hi AABBs. Leaf `.left`
    // is the env-LOCAL body index (the query maps it via the env's node slice).
    const auto result = cg::BuildLbvhBatchedNodes(stream, /*device_id=*/0, data.body_aabb_lo,
                              data.body_aabb_hi, E, N, nodes, data.lbvh_morton,
                              data.lbvh_index, data.lbvh_sortkey, data.lbvh_visit,
                              data.lbvh_sort_scratch, p->workspace_bytes);
    return result == cudaSuccess ? Status::Ok : Status::Failed;
}

Status OpLbvhQueryPairs(const ModelView& model, const DataView& data,
                        const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const LbvhQueryPairsParams*>(params);
    if (p == nullptr) return Status::Failed;
    if (p->family != kContactFamilyPairDriven) return Status::Ok;  // early-exit.
    const uint32_t N = p->bodies_per_env;
    const uint32_t E = p->env_count;
    if (E == 0u) return Status::Ok;
    // Initialize each environment's query count and its overflow bit.
    {
        const uint32_t b = (E + kBlockSize - 1u) / kBlockSize;
        LaunchCuda(BeginPairQueryKernel, dim3(b), dim3(kBlockSize), 0u, stream,
                   data.pair_count, data.env_status, E);
    }
    if (N < 2u) return Status::Ok;
    if (N <= kOrderedBodies || uint64_t{N} * N * E <= kAllPairsItems) {
        const bool ordered = N <= kOrderedBodies;
        const dim3 grid = ordered ? dim3(E) : dim3((N * N + kBlockSize - 1u) / kBlockSize, E);
        LaunchCuda(ordered ? EnvAllPairsKernel<true> : EnvAllPairsKernel<false>, grid, dim3(kBlockSize), 0u,
                   stream, static_cast<const math::Vec3*>(data.body_aabb_lo),
                   static_cast<const math::Vec3*>(data.body_aabb_hi), static_cast<const float*>(model.shape_table),
                   static_cast<const uint64_t*>(model.excluded_pairs),
                   p->excluded_count, static_cast<const uint64_t*>(model.contact_pair_keys),
                   static_cast<const uint32_t*>(model.contact_pair_profiles), p->contact_pair_count,
                   N, p->max_contacts_per_env, p->rigid_slot_cap,
                   p->max_pairs, data.candidate_pairs, data.pair_count, data.env_status);
        if (ordered) return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
    } else {
        LaunchCuda(EnvQueryPairsKernel, dim3((N + kBlockSize - 1u) / kBlockSize, E), dim3(kBlockSize), 0u, stream,
                   reinterpret_cast<const cg::LbvhNode*>(data.lbvh_nodes),
                   static_cast<const float*>(model.shape_table),
                   static_cast<const uint64_t*>(model.excluded_pairs),
                   p->excluded_count, static_cast<const uint64_t*>(model.contact_pair_keys),
                   static_cast<const uint32_t*>(model.contact_pair_profiles), p->contact_pair_count,
                   N, p->max_contacts_per_env, p->rigid_slot_cap,
                   p->max_pairs, data.candidate_pairs, data.pair_count, data.env_status);
    }
    // Canonicalize the emitted stream: the atomicAdd slot claim above orders
    // pairs by warp-scheduling race, which would leak into contact slots, row
    // slots, the GS sweep order, and the warm-start match as last-ULP float
    // noise. One stable radix sort over global pair ids makes the stream a pure
    // function of the ids (the repo determinism model: integer-only atomics,
    // radix stable_sort, sorted compact output).
    const uint64_t sort_slots64 =
        static_cast<uint64_t>(E) * p->rigid_slot_cap;
    if (sort_slots64 > 0u) {
        if (sort_slots64 > 0xFFFFFFFFull ||
            sort_slots64 > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
            E > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
            data.pair_sort_scratch == nullptr) {
            return Status::Failed;  // LOUD: no silent nondeterministic fallback.
        }
        const uint32_t sort_slots = static_cast<uint32_t>(sort_slots64);
        // Keys pack two global body ids of key_bits each, so the sort covers only those bits.
        uint32_t key_bits = 1u;
        while ((uint64_t{1} << key_bits) < uint64_t{E} * N) ++key_bits;
        const PairSortScratchLayout sl(sort_slots, E);
        if (p->workspace_bytes < sl.total) return Status::InvalidArgument;
        char* sbase = reinterpret_cast<char*>(data.pair_sort_scratch);
        void* sort_temp = sbase;
        uint64_t* keys_in = reinterpret_cast<uint64_t*>(sbase + sl.keys_in_off);
        uint64_t* keys_out = reinterpret_cast<uint64_t*>(sbase + sl.keys_out_off);
        uint32_t* perms_in = reinterpret_cast<uint32_t*>(sbase + sl.perms_in_off);
        uint32_t* perms_out = reinterpret_cast<uint32_t*>(sbase + sl.perms_out_off);
        uint32_t* snap = reinterpret_cast<uint32_t*>(sbase + sl.snap_off);
        uint32_t* clamped = reinterpret_cast<uint32_t*>(sbase + sl.clamp_off);
        uint32_t* prefix = reinterpret_cast<uint32_t*>(sbase + sl.prefix_off);
        size_t temp_bytes = static_cast<size_t>(sl.temp_bytes);
        const uint32_t blocks = static_cast<uint32_t>(
            (sort_slots64 + kBlockSize - 1u) / kBlockSize);
        LaunchCuda(PairSortFillKernel, dim3(blocks), dim3(kBlockSize), 0u, stream,
                   E, p->rigid_slot_cap, p->max_contacts_per_env, data.pair_count,
                   data.candidate_pairs, N, key_bits, keys_in, perms_in, snap);
        if (cub::DeviceRadixSort::SortPairs(
            sort_temp, temp_bytes, keys_in, keys_out, perms_in, perms_out,
            static_cast<int>(sort_slots), 0, static_cast<int>(2u * key_bits), stream) != cudaSuccess) throw std::runtime_error("CUB workspace operation failed");
        {
            const uint32_t eb = (E + kBlockSize - 1u) / kBlockSize;
            LaunchCuda(PairClampCountsKernel, dim3(eb), dim3(kBlockSize), 0u,
                       stream, data.pair_count, E, p->rigid_slot_cap, clamped);
            size_t scan_bytes = static_cast<size_t>(sl.temp_bytes);
            if (cub::DeviceScan::ExclusiveScan(
                sort_temp, scan_bytes, clamped, prefix, NkScanSumOp{}, 0u,
                static_cast<int>(E), stream) != cudaSuccess) throw std::runtime_error("CUB workspace operation failed");
        }
        LaunchCuda(PairSortScatterKernel, dim3(blocks), dim3(kBlockSize), 0u, stream,
                   E, p->rigid_slot_cap, keys_out, perms_out, prefix,
                   p->max_contacts_per_env, N, key_bits, snap, data.candidate_pairs);
    }
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::Failed;
}

}  // namespace

uint64_t PairSortScratchBytes(uint32_t total_sort_slots, uint32_t env_count) {
    if (total_sort_slots == 0u || env_count == 0u) {
        return 0u;
    }
    return PairSortScratchLayout(total_sort_slots, env_count).total;
}

uint64_t LbvhSortScratchBytes(uint32_t env_count, uint32_t bodies_per_env) {
    size_t bytes = 0u;
    const auto status = cg::QueryLbvhWorkspaceBytes(env_count, bodies_per_env, &bytes);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return bytes;
}

void RegisterNkBroadphaseOps() {
    SetCudaOp(NkOp::BuildAabbs, &OpBuildAabbs);
    SetCudaOp(NkOp::LbvhBuild, &OpLbvhBuild);
    SetCudaOp(NkOp::LbvhQueryPairs, &OpLbvhQueryPairs);
}

}  // namespace nuka::phi
