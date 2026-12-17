#pragma once

#include <cfloat>
#include <cuda_runtime.h>
#include "constraint/coulomb_contact.hpp"
#include "nk/material/mpm_constitutive.hpp"
#include "nk/solve/augmented_row.hpp"
#include "nk/solve/block_row_schedule.hpp"
#include "nk/solve/vertex_block_forms.hpp"
#include "phi/backend_cuda/dynamics/articulation_types.cuh"
#include "phi/backend_cuda/assembly/contact_row_layout.cuh"
#include "phi/backend_cuda/vbd/vertex_blocks.cuh"

namespace nuka::phi::pal {
using namespace nkops;
using math::SymmetricMat3;
using math::Vec3;
using Params = BlockDescentSolveParams;
namespace flags = nk::nk_row_flags;
namespace aug = nk::augmented;
namespace vbd = nk::vbd;

constexpr uint32_t kThreads = 128;
constexpr uint32_t kSparseThreads = 256;
constexpr uint32_t kStripWarps = 4;
constexpr uint32_t kRigid = 6;
constexpr uint32_t kAxes = nk::kMpmStressRowsPerCell;
constexpr uint32_t kDev = nk::kMpmDeviatorComponents;
constexpr uint32_t kContactAnchorFloats = 13;
constexpr uint32_t kResidualClasses = 4;
constexpr uint32_t kSolverCountWords = 6;
constexpr uint32_t kSolverPhaseWords = 13;
constexpr uint32_t kSolverWorkWords = 3;

struct Environment {
    uint32_t first, heads, points, dense, pushes;
    uint32_t position_heads, position_steps;
    float position_error, stress_error;
};

constexpr uint32_t kForce = 1, kCurved = 2;
struct Term {
    uint32_t owner, head, reverse;
    struct Span { uint32_t first, end; float single; uint32_t strip, stride; };
    union {
        Vec3 j[3]{};
        Span span;
    };
};

struct StressHead {
    float residual[kDev], impulse[kDev], product[kDev], radial[kDev];
    float shear, compliance;
};

constexpr uint32_t kHeadContact = 1u << 0;
constexpr uint32_t kHeadCone = 1u << 1;
constexpr uint32_t kHeadElliptic = 1u << 2;
constexpr uint32_t kHeadFixed = 1u << 3;
constexpr uint32_t kHeadPosition = 1u << 4;
constexpr uint32_t kHeadCurved = 1u << 5;
constexpr uint32_t kHeadCached = 1u << 6;
constexpr uint32_t kHeadPosEligible = 1u << 7;
constexpr uint32_t kHeadSpeculative = 1u << 8;
constexpr uint32_t kHeadSpanReady = 1u << 9;
constexpr uint32_t kHeadBilateral = 1u << 10;

struct Head {
    uint32_t slot, first;
    uint16_t count, stride, axes, hflags;
    float residual[3], impulse[3], product[3];
    SymmetricMat3 curvature;
    float weight, penalty, previous, compliance_x;
    float normal, tangent_penalty, mu, secondary;
    union {
        struct { float lower, upper; };
        struct { float tangent, tangent_weight; };
    };
    Vec3 rhs;
    __device__ uint32_t End() const { return first + count; }
};
static_assert(sizeof(Head) == 128);

struct Point {
    Vec3 u, tail, free, force, r, z, d, q, step;
    SymmetricMat3 inverse;
    float mass;
};

struct Coordinate {
    float u, tail, free, force, r, z, d, q, step;
    uint32_t root;
};

struct Dense {
    uint32_t dimension;
    Coordinate* x;
    float* mass;
    float* factor;
    float* inertia;
    float* fixed;
    bool reuse, wide_factor, wide_inertia;
};

struct ElementAction {
    Vec3 v[4];
};

struct StvkForm {
    Vec3 f0, f1, normal;
    float r[4], s[3], mu2, lam, wbar;
};

struct HingeDiff {
    Vec3 e, a, b, m1, m2, p;
    float scale, length, t, c, before;
    bool had, valid;
};

struct ElementCold {
    vbd::ElementCurvature damping;
    union {
        vbd::MembraneDifferential stvk_diff;
        HingeDiff hinge_diff;
    };
    float scale;
    float damp_grad_factor;
    uint8_t damp_mode, pad[3];
    union {
        StvkForm stvk;
        SymmetricMat3 spr;
        Vec3 wire_d[3];
    } damp_hot;
    double gradient[4][3];
    SymmetricMat3 diagonal[4], damp_diagonal[4];
};

struct BlockScratch {
    uint32_t blocks, rows;
    uint32_t *counts, *offsets, *incidence, *active_rows, *active_count;
    uint32_t *failure_reasons, *failure_rows, *failure_substeps;
    double* failure_equations;
    float *penalty, *contact_anchors, *prev_delta;
    uint32_t *live, *row_contact, *reverse, *nonzero, *effective, *end, *cursor, *point_ids, *dense_ids, *head_ids;
    Head* heads;
    StressHead* stress;
    float* saved;
    Term* terms;
    Environment* env;
    Point* points;
    Dense* dense;
    Coordinate* coordinates;
    float* mass;
    float* factor;
    float* inertia;
    ElementAction* element_action;
    uint2* elem_v;
    uint8_t* elem_mode;
    float4 *elem_f0, *elem_f1, *elem_f2, *elem_f3, *elem_f4;
    float4 *elem_d0, *elem_d1, *elem_d2;
    vbd::ElementCurvature* element_elastic;
    ElementCold* elements;
    Vec3* packed_cols;
    uint32_t* packed_cursor;
    uint32_t packed_per_env;
    double* partial;
    void* scan;
    size_t scan_bytes;
};

struct System {
    Params p;
    BlockScratch s;
    VertexBlockView vertices;
    const NkRow* rows;
    const float *chain, *chain_b;
    float* lambda;
    uint32_t* status;
    float* residual;
    uint32_t* sweeps;
    float* trace;
    uint32_t* work;
    bool position;
    uint32_t cached_points = 0;
    uint32_t cached_elem_action_off = 0;
    uint32_t packed_cols_off = 0;
    Vec3* packed_cols = nullptr;
    uint32_t* packed_cursor = nullptr;
    uint32_t packed_capacity = 0;
    uint32_t packed_stride = 0;
    Vec3* strips = nullptr;
    uint32_t strip_stride = 0;
    const uint32_t* step_control_block = nullptr;

    __device__ Point& PointAt(uint32_t id) const {
        extern __shared__ __align__(8) unsigned char pal_points[];
        if (cached_points) return reinterpret_cast<Point*>(pal_points)[id - blockIdx.x * cached_points];
        return s.points[id];
    }
    __device__ ElementAction& ElemActionAt(uint32_t env, uint32_t i) const {
        extern __shared__ __align__(8) unsigned char pal_points[];
        if (cached_elem_action_off)
            return reinterpret_cast<ElementAction*>(pal_points + cached_elem_action_off)[i];
        return s.element_action[env * vertices.layout.elements + i];
    }
    __device__ Vec3* PackedColsPtr() const {
        extern __shared__ __align__(8) unsigned char pal_points[];
        if (packed_cols_off) return reinterpret_cast<Vec3*>(pal_points + packed_cols_off);
        return packed_cols;
    }
    __device__ uint32_t DenseCount() const { return p.total_body_count + p.articulation_count; }
    __device__ uint32_t PointCount() const { return p.total_particle_count + p.total_grid_count; }
    __device__ bool IsDense(uint32_t owner) const {
        return owner - p.total_particle_count < DenseCount();
    }
    __device__ uint32_t PointId(uint32_t owner) const {
        return owner < p.total_particle_count ? owner : owner - DenseCount();
    }
    __device__ uint32_t OwnerId(uint32_t point) const {
        return point < p.total_particle_count ? point : point + DenseCount();
    }
    __device__ uint32_t Vertex(uint32_t point) const {
        if (point >= p.total_particle_count || !vertices.layout.vertices) return ~0u;
        const uint32_t local = point % vertices.layout.particles_per_env - vertices.layout.begin;
        return local < vertices.layout.vertices ? local : ~0u;
    }
    __device__ uint32_t Vertex(uint32_t env, uint32_t point) const {
        if (point >= p.total_particle_count || !vertices.layout.vertices) return ~0u;
        const uint32_t local = point - env * vertices.layout.particles_per_env - vertices.layout.begin;
        return local < vertices.layout.vertices ? local : ~0u;
    }
    __device__ uint32_t Axis(const Head& h, uint32_t k) const {
        return h.slot + k * (h.axes == kAxes ? 1u : h.stride);
    }
    __device__ uint32_t Axes(const Head& h) const { return position ? 1 : h.axes; }
    __device__ bool Enabled(const Head& h) const { return !position || (h.hflags & kHeadPosition); }
    __device__ float Rhs(const Head& h, uint32_t k) const {
        if (position) return h.rhs.x;
        if (k < 3) return (&h.rhs.x)[k];
        return __fmul_rn(rows[h.slot + k].rhs, p.dt);
    }
    __device__ __noinline__ float DenseJ(uint32_t owner, uint32_t slot, uint32_t dof) const {
        const auto& row = rows[slot];
        uint32_t index = owner - p.total_particle_count;
        if (index >= p.total_body_count) {
            index -= p.total_body_count;
            const size_t at = size_t{slot} * p.max_dof + dof;
            return (row.a.kind == kNkSideArtic && row.a.index == index ? chain[at] : 0.0f) +
                   (row.b.kind == kNkSideArtic && row.b.index == index ? chain_b[at] : 0.0f);
        }
        float j = 0;
        if (row.a.kind == kNkSideRigid && row.a.index == index)
            j += dof < 3 ? (&row.a.jlin.x)[dof] : (&row.a.jang.x)[dof - 3];
        if (row.b.kind == kNkSideRigid && row.b.index == index)
            j += dof < 3 ? (&row.b.jlin.x)[dof] : (&row.b.jang.x)[dof - 3];
        return j;
    }
    __device__ Vec3 Column(const Term& t, const Head& h, uint32_t dof) const {
        if (t.span.strip) {
            const float* j = (t.span.strip == 1 ? chain : chain_b) + size_t{h.slot} * p.max_dof + dof;
            const uint32_t d = t.span.stride;
            return Axes(h) == 3 ? Vec3{j[0], j[d], j[2 * d]} : Vec3{j[0], 0, 0};
        }
        const uint32_t owner = t.owner;
        Vec3 j{DenseJ(owner, h.slot, dof), 0, 0};
        if (Axes(h) == 3) {
            j.y = DenseJ(owner, Axis(h, 1), dof);
            j.z = DenseJ(owner, Axis(h, 2), dof);
        }
        return j;
    }
    __device__ Vec3 ColumnReduced(const Term& t, const Head& h, uint32_t d, uint32_t root) const {
        if (t.span.strip == 3) return PackedColsPtr()[t.span.stride + (d - t.span.first)];
        return Column(t, h, root);
    }
    __device__ void Fail(uint32_t env, uint32_t owner, nk::BlockSolveFailure error, uint32_t row = ~0u) const {
        atomicOr(status + env, kEnvStatusSolverFailure);
        if (owner < s.blocks && atomicCAS(s.failure_reasons + owner, 0u, uint32_t(error)) == 0u) {
            s.failure_rows[owner] = row;
            s.failure_substeps[owner] = p.substep_index;
        }
    }
};

__device__ inline bool Finite(Vec3 v) { return isfinite(v.x) && isfinite(v.y) && isfinite(v.z); }
__device__ inline double Dot(Vec3 a, Vec3 b) {
    return double(a.x) * b.x + double(a.y) * b.y + double(a.z) * b.z;
}
__device__ inline float Dotf(Vec3 a, Vec3 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z));
}
__device__ inline float MaxAbs(Vec3 x) {
    return fmaxf(fabsf(x.x), fmaxf(fabsf(x.y), fabsf(x.z)));
}
__device__ inline Vec3 Load3(const float* x) { return {x[0], x[1], x[2]}; }
__device__ inline void Store3(float* x, Vec3 v) { x[0] = v.x; x[1] = v.y; x[2] = v.z; }

__device__ inline Vec3 StressColumn(Vec3 g, uint32_t k) {
    if (!k) return g;
    float j[3];
    nk::material::MpmDeviatorGradient(k - 1, g.x, g.y, g.z, j);
    return Load3(j);
}

static __device__ __noinline__ Vec3 PointTransposeStress(const System& a, const Term& term,
                                                         const Head& h, bool impulse) {
    Vec3 value = term.j[0] * (impulse ? h.impulse[0] : h.product[0]);
    const float* dev = impulse ? a.s.stress[h.slot].impulse : a.s.stress[h.slot].product;
    for (uint32_t k = 0; k < kDev; ++k) value += StressColumn(term.j[0], k + 1) * dev[k];
    return value;
}

__device__ inline Vec3 PointTransposeHead(const System& a, const Term& term, const Head& h, bool impulse) {
    const uint32_t axes = a.Axes(h);
    const float* x = impulse ? h.impulse : h.product;
    if (axes == 1) return term.j[0] * x[0];
    if (axes == 3) return term.j[0] * x[0] + term.j[1] * x[1] + term.j[2] * x[2];
    return PointTransposeStress(a, term, h, impulse);
}

Status InitDevice(int device_id);
uint64_t BindScratch(const Params& p, uint32_t* base, BlockScratch* result);
Status Prepare(const ModelView& model, const DataView& data, const System& a, cudaStream_t stream);
Status Commit(const ModelView& model, const DataView& data, System a, cudaStream_t stream);
Status Solve(const System& a, cudaStream_t stream);
bool Resident(const Params& p);
Status SolveResident(const ModelView& model, const DataView& data, const System& a, cudaStream_t stream);

}  // namespace nuka::phi::pal
