#pragma once

#include "phi/backend_cuda/solver/pal_ssn/rows.cuh"

namespace nuka::phi::pal {

// One lower-triangle entry per lane. Retry the original matrix in double on a bad scaled pivot.
__device__ inline bool EquilibratedRigid(float* matrix, uint32_t lane) {
    constexpr uint32_t entries = kRigid * (kRigid + 1) / 2;
    const uint32_t i = lane < entries ? uint32_t((sqrtf(8.0f * lane + 1.0f) - 1) * 0.5f) : 0;
    const uint32_t j = lane < entries ? lane - i * (i + 1) / 2 : 0;
    const auto at = [](uint32_t r, uint32_t c) { return r * (r + 1) / 2 + c; };
    float x = lane < entries ? matrix[lane] : 0.0f;
    const float si = rsqrtf(__shfl_sync(~0u, x, at(i, i)));
    const float sj = rsqrtf(__shfl_sync(~0u, x, at(j, j)));
    x = x * si * sj;
#pragma unroll
    for (uint32_t k = 0; k < kRigid; ++k) {
        const float pivot = __shfl_sync(~0u, x, at(k, k));
        if (!(pivot > sqrtf(FLT_EPSILON) && isfinite(pivot))) return false;
        const float inverse = rsqrtf(pivot);
        if (j == k) x = i == k ? inverse : x * inverse;
        const auto u = __shfl_sync(~0u, x, at(i, k));
        const auto v = __shfl_sync(~0u, x, at(j, k));
        if (j > k) x = fmaf(-u, v, x);
    }
    if (lane < entries) matrix[lane] = i == j ? x * si : x / si;
    __syncwarp();
    return true;
}

// Both FP32 and FP64 dense Cholesky factors store only the packed lower triangle.
__device__ inline uint32_t Packed(uint32_t i, uint32_t j) { return i * (i + 1) / 2 + j; }

template<class T>
__device__ inline T LoadFactor(const T* l, uint32_t, uint32_t i, uint32_t j) {
    return l[Packed(i, j)];
}

__device__ inline float* DenseGlobalFactor(const System& a, uint32_t id, bool base) {
    const auto& p = a.p;
    const bool rigid = id < p.total_body_count;
    const uint32_t index = rigid ? id : id - p.total_body_count;
    const uint32_t stride = rigid ? kRigid : p.max_dof;
    const size_t offset = rigid ? size_t{id} * stride : size_t{p.total_body_count} * kRigid + size_t{index} * stride;
    const size_t start = rigid ? size_t{id} * stride * stride :
        size_t{p.total_body_count} * kRigid * kRigid + size_t{index} * stride * stride;
    return (base ? a.s.inertia : a.s.factor) + start + offset;
}

__device__ inline double InertiaEntry(const Dense& b, uint32_t i, uint32_t j) {
    return b.wide_inertia ? LoadFactor(reinterpret_cast<const double*>(b.inertia), b.dimension, i, j)
                          : LoadFactor(b.inertia, b.dimension, i, j);
}

static __device__ __noinline__ void FactorWide(const System& a, uint32_t env, uint32_t id, bool base) {
    const auto& b = a.s.dense[id];
    const uint32_t lane = threadIdx.x % warpSize, n = b.dimension;
    const uint32_t owner = a.p.total_particle_count + id;
    auto* l = reinterpret_cast<double*>(base ? b.inertia : b.factor);
    for (uint32_t k = 0; k < n; ++k) {
        double v[2]{};
        for (uint32_t i = k + lane; i < n; i += warpSize) {
            double value = b.mass[i * n + k];
            if (!base) for (uint32_t q = a.s.offsets[owner]; q < a.s.end[owner]; ++q) {
                const auto& t = a.s.terms[a.s.effective[q]];
                if (i < t.span.first || i >= t.span.end || k < t.span.first || k >= t.span.end) continue;
                const auto& h = a.s.heads[t.head];
                const Vec3 left = a.ColumnReduced(t, h, i, b.x[i].root);
                const Vec3 right = a.ColumnReduced(t, h, k, b.x[k].root);
                const auto& c = h.curvature;
                value += double(left.x) * (double(c.xx) * right.x + double(c.xy) * right.y + double(c.xz) * right.z)
                       + double(left.y) * (double(c.xy) * right.x + double(c.yy) * right.y + double(c.yz) * right.z)
                       + double(left.z) * (double(c.xz) * right.x + double(c.yz) * right.y + double(c.zz) * right.z);
            }
            for (uint32_t j = 0; j < k; ++j) value -= l[Packed(i, j)] * l[Packed(k, j)];
            v[(i - k) / warpSize] = value;
        }
        const double pivot = __shfl_sync(~0u, v[0], 0);
        if (!(pivot > 0 && isfinite(pivot))) {
            if (!lane) a.Fail(env, owner, nk::BlockSolveFailure::Factorization);
            return;
        }
        const double inv = rsqrt(pivot);
        for (uint32_t i = k + lane; i < n; i += warpSize)
            l[Packed(i, k)] = i == k ? inv : v[(i - k) / warpSize] * inv;
        __syncwarp();
    }
}

// Factor S A S in packed lower-triangle storage and fold S back into the triangular solve.
__device__ inline bool Equilibrate(float* l, uint32_t n, float* scales, uint32_t lane) {
    for (uint32_t i = lane; i < n; i += warpSize) scales[i] = rsqrtf(l[Packed(i, i)]);
    __syncwarp();
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t i = k + lane;
        const uint32_t rk = Packed(k, 0);
        const uint32_t ri = i < n ? Packed(i, 0) : 0u;
        float column = i < n ? (l[ri + k] * scales[i]) * scales[k] : 0;
        if (i < n) {
#pragma unroll 4
            for (uint32_t j = 0; j < k; ++j) column -= l[ri + j] * l[rk + j];
        }
        const float pivot = __shfl_sync(~0u, column, 0);
        if (!(pivot > sqrtf(FLT_EPSILON) && isfinite(pivot))) return false;
        const float inv = rsqrtf(pivot);
        if (i < n) l[ri + k] = i == k ? inv : column * inv;
        if (i + warpSize < n) {
            const uint32_t row = i + warpSize;
            const uint32_t rr = Packed(row, 0);
            float x = (l[rr + k] * scales[row]) * scales[k];
            for (uint32_t j = 0; j < k; ++j) x -= l[rr + j] * l[rk + j];
            l[rr + k] = x * inv;
        }
        __syncwarp();
    }
    for (uint32_t i = lane; i < n; i += warpSize) {
        float* row = l + Packed(i, 0);
        const float scale = scales[i];
        row[i] *= scale;
        const float inv = 1 / scale;
        for (uint32_t j = 0; j < i; ++j) row[j] *= inv;
    }
    __syncwarp();
    return true;
}

static __shared__ uint32_t pal_warp_cursor[kStripWarps];
#ifndef NUKA_PAL_RESIDENT_STRIPS
constexpr uint32_t kStripDofs = kMaxArticulationDof;
static __shared__ Vec3 pal_strips[kStripWarps][kStripDofs];
#endif

__device__ inline Vec3* WarpStrip(const System& a) {
#ifdef NUKA_PAL_RESIDENT_STRIPS
    return a.strips + (threadIdx.x / warpSize) * a.strip_stride;
#else
    return a.strips ? a.strips + (threadIdx.x / warpSize) * a.strip_stride
                    : pal_strips[(threadIdx.x / warpSize) % kStripWarps];
#endif
}

static __device__ __noinline__ void FactorWarp(const System& a, uint32_t env, uint32_t id, bool base) {
    auto* columns = WarpStrip(a);
    auto& b = a.s.dense[id];
    const uint32_t lane = threadIdx.x % warpSize, n = b.dimension;
    const uint32_t owner = a.p.total_particle_count + id;
    auto* matrix = base ? b.inertia : b.factor;
    if (n <= warpSize) {
        if (lane < n) {
            float* dst = matrix + Packed(lane, 0);
            const float* src = b.mass + lane * n;
            for (uint32_t j = 0; j <= lane; ++j) dst[j] = src[j];
        }
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            float* dst = matrix + Packed(i, 0);
            const float* src = b.mass + i * n;
            for (uint32_t j = lane; j <= i; j += warpSize) dst[j] = src[j];
        }
    }
    __syncwarp();
    if (!base) {
        const uint32_t first = a.s.offsets[owner], end = a.s.end[owner];
        for (uint32_t i = lane; i < n; i += warpSize) {
            float diag = 0.0f;
            for (uint32_t q = first; q < end; ++q) {
                const auto& t = a.s.terms[a.s.effective[q]];
                if (t.span.single != 0 && t.span.first == i)
                    diag = fmaf(t.span.single * t.span.single, a.s.heads[t.head].curvature.xx, diag);
            }
            if (diag != 0.0f) matrix[Packed(i, i)] += diag;
        }
        __syncwarp();
        for (uint32_t q = first; q < end; ++q) {
            const auto& t = a.s.terms[a.s.effective[q]];
            if (t.span.single != 0) continue;
            const auto span = t.span;
            if (span.first >= span.end) continue;
            const auto& h = a.s.heads[t.head];
            for (uint32_t i = span.first + lane; i < span.end; i += warpSize)
                columns[i] = a.ColumnReduced(t, h, i, b.x[i].root);
            __syncwarp();
            for (uint32_t i = span.first + lane; i < span.end; i += warpSize) {
                const Vec3 c = h.curvature.Multiply(columns[i]);
                float* dst = matrix + Packed(i, 0);
                for (uint32_t j = span.first; j <= i; ++j) dst[j] += c.Dot(columns[j]);
            }
            __syncwarp();
        }
    }
    const bool wide = !(id < a.p.total_body_count && EquilibratedRigid(matrix, lane)) &&
                      !Equilibrate(matrix, n, reinterpret_cast<float*>(columns), lane);
    if (wide) {
        if (!lane) (base ? b.inertia : b.factor) = DenseGlobalFactor(a, id, base);
        __syncwarp();
        FactorWide(a, env, id, base);
    }
    if (!lane) (base ? b.wide_inertia : b.wide_factor) = wide;
    __syncwarp();
}

// Invert the inertia Cholesky factor into b.factor before InitializeHead; zero stack arrays.
static __device__ __noinline__ void InvertLowerWide(const Dense& b, uint32_t lane) {
    const uint32_t n = b.dimension;
    const auto* l = reinterpret_cast<const double*>(b.inertia);
    auto* u = reinterpret_cast<double*>(b.factor);
    for (uint32_t c = lane; c < n; c += warpSize) {
        const double d = l[Packed(c, c)];
        u[Packed(c, c)] = d;
        double norm_sq = d * d;
        for (uint32_t i = c + 1; i < n; ++i) {
            double sum = 0.0;
            for (uint32_t k = c; k < i; ++k) sum += l[Packed(i, k)] * u[Packed(k, c)];
            const double val = -sum * l[Packed(i, i)];
            u[Packed(i, c)] = val;
            norm_sq += val * val;
        }
        b.x[c].q = float(norm_sq);
    }
    __syncwarp();
}

__device__ inline void InvertLowerWarp(const System& a, uint32_t id) {
    auto& b = a.s.dense[id];
    const uint32_t lane = threadIdx.x % warpSize, n = b.dimension;
    if (b.wide_inertia) {
        if (!lane) b.factor = DenseGlobalFactor(a, id, false);
        __syncwarp();
        InvertLowerWide(b, lane);
        return;
    }
    const float* l = b.inertia;
    float* u = b.factor;
    for (uint32_t c = lane; c < n; c += warpSize) {
        const float d = l[Packed(c, c)];
        u[Packed(c, c)] = d;
        float norm_sq = d * d;
        for (uint32_t i = c + 1; i < n; ++i) {
            const float* li = l + Packed(i, 0);
            float sum = 0.0f;
            for (uint32_t k = c; k < i; ++k) sum = fmaf(li[k], u[Packed(k, c)], sum);
            const float val = -sum * li[i];
            u[Packed(i, c)] = val;
            norm_sq = fmaf(val, val, norm_sq);
        }
        b.x[c].q = norm_sq;
    }
    __syncwarp();
}

// Both solves keep one coordinate per lane, with a second register for wider reduced trees.
template<class T>
__device__ inline void Substitute(const Dense& b, bool base, const T* l) {
    const uint32_t lane = threadIdx.x % warpSize, n = b.dimension;
    if (n <= warpSize) {
        const uint32_t row = min(lane, n - 1);
        const T* lrow = l + Packed(row, 0);
        const T scale = lrow[row];
        T x = base ? b.x[row].force : b.x[row].r;
#pragma unroll 4
        for (uint32_t k = 0; k < n; ++k) {
            const T entry = lane > k && lane < n ? lrow[k] : 0;
            const T pivot = __shfl_sync(~0u, x * scale, k);
            if (lane == k) x = pivot;
            else if (lane > k) x -= pivot * entry;
        }
        uint32_t rk = Packed(n - 1, 0);
#pragma unroll 4
        for (uint32_t k = n; k > 0; --k) {
            const T entry = lane < k - 1 ? l[rk + row] : 0;
            const T pivot = __shfl_sync(~0u, x * scale, k - 1);
            if (lane == k - 1) x = pivot;
            else if (lane < k - 1) x -= pivot * entry;
            rk -= (k - 1);
        }
        if (lane < n) b.x[lane].z = float(x);
        __syncwarp();
        return;
    }
    constexpr uint32_t width = (kMaxArticulationDof + 31) / 32;
    T x[width]{};
#pragma unroll
    for (uint32_t i = 0; i < width; ++i) {
        const uint32_t d = lane + i * 32;
        if (d < n) x[i] = base ? b.x[d].force : b.x[d].r;
    }
    for (uint32_t it = 0; it < 2 * n; ++it) {
        const bool forward = it < n;
        const uint32_t k = forward ? it : 2 * n - 1 - it;
        T y = 0;
#pragma unroll
        for (uint32_t i = 0; i < width; ++i)
            if (i == k / 32) y = x[i];
        y = __shfl_sync(~0u, y, k % 32) * LoadFactor(l, n, k, k);
#pragma unroll
        for (uint32_t i = 0; i < width; ++i) {
            const uint32_t d = lane + i * 32;
            if (d == k) x[i] = y;
            else if (d < n && (forward ? d > k : d < k))
                x[i] -= y * (forward ? LoadFactor(l, n, d, k) : LoadFactor(l, n, k, d));
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < width; ++i) {
        const uint32_t d = lane + i * 32;
        if (d < n) b.x[d].z = float(x[i]);
    }
    __syncwarp();
}

static __device__ __noinline__ void SolveWarpNoInline(const Dense& b, bool base, bool uncurved = false) {
    const bool inertia = base || uncurved;
    const auto* l = inertia ? b.inertia : b.factor;
    if (inertia ? b.wide_inertia : b.wide_factor) Substitute(b, base, reinterpret_cast<const double*>(l));
    else Substitute(b, base, l);
}

static __device__ __noinline__ void SolveWarpWide(const Dense& b, bool base, const double* l) {
    Substitute(b, base, l);
}

template<bool InlineFloat = true>
__device__ inline void SolveWarp(const Dense& b, bool base, bool uncurved = false) {
    if constexpr (!InlineFloat) {
        SolveWarpNoInline(b, base, uncurved);
        return;
    }
    const bool inertia = base || uncurved;
    const auto* l = inertia ? b.inertia : b.factor;
    if (inertia ? b.wide_inertia : b.wide_factor) SolveWarpWide(b, base, reinterpret_cast<const double*>(l));
    else Substitute(b, base, l);
}

// Store the nonzero interval of a scalar Jacobian in the dense owner's incidence slot.
__device__ inline void BoundColumns(const System& a, const Head& h, Term& t) {
    const auto id = t.owner - a.p.total_particle_count;
    const auto& b = a.s.dense[id];
    const uint32_t n = id < a.p.total_body_count ? kRigid : b.dimension;
    if (!a.position && (h.hflags & kHeadSpanReady)) {
        if (t.span.single != 0.0f) {
            const uint32_t dof = t.span.first;
            if (dof < n && b.x[dof].root == dof) return;
            uint32_t idx = n;
            for (uint32_t i = 0; i < n; ++i)
                if (b.x[i].root == dof) { idx = i; break; }
            t.span.first = idx;
            t.span.end = idx < n ? idx + 1 : n;
            if (idx == n) t.span.single = 0.0f;
        } else if (t.span.end != n) {
            t.span.end = n;
        }
        return;
    }
    const auto& row = a.rows[h.slot];
    const auto index = id - a.p.total_body_count;
    const bool tree = id >= a.p.total_body_count;
    const bool first_side = tree && row.a.kind == kNkSideArtic && row.a.index == index;
    const bool second_side = tree && row.b.kind == kNkSideArtic && row.b.index == index;
    const uint32_t strip = first_side != second_side ? (first_side ? 1u : 2u) : 0;
    t.span = {0, n, 0, strip, h.stride * a.p.max_dof};
    if (tree && !a.p.mimic_couplings && (row.flags & flags::kUnitArticColumn) && first_side && !second_side) {
        const uint32_t dof = uint32_t(row.a.jang.y);
        uint32_t idx = dof < n && b.x[dof].root == dof ? dof : n;
        if (idx == n) {
            for (uint32_t i = 0; i < n; ++i)
                if (b.x[i].root == dof) { idx = i; break; }
        }
        t.span.first = idx;
        t.span.end = idx < n ? idx + 1 : n;
        t.span.single = idx < n ? row.a.jang.x : 0.0f;
        return;
    }
    if (tree) return;
    if (a.Axes(h) != 1) return;
    uint32_t first = n, end = n;
    float value = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const Vec3 v = a.Column(t, h, b.x[i].root);
        if (v.x || v.y || v.z) {
            first = min(i, first);
            end = i + 1;
            value = v.x;
        }
    }
    t.span.first = first;
    t.span.end = end;
    t.span.single = a.Axes(h) == 1 && end == first + 1 ? value : 0;
}

static __device__ __noinline__ void WideDenseMetric(const System& a, const Term& t, const Head& h,
                                                    bool cone, double& weight, SymmetricMat3& metric,
                                                    SymmetricMat3& tangent) {
    const auto& b = a.s.dense[t.owner - a.p.total_particle_count];
    const auto span = t.span;
    if (span.first >= span.end) return;
    if (span.single != 0) {
        const double r = double(span.single) * double(span.single) * b.x[span.first].q;
        weight += r;
        metric.xx += float(r);
        return;
    }
    const uint32_t n = b.dimension;
    const auto* u = reinterpret_cast<const double*>(b.factor);
    double w = 0.0, yy = 0.0, zz = 0.0, yz = 0.0;
    for (uint32_t i = span.first; i < n; ++i) {
        const uint32_t lim = min(i + 1, span.end);
        double y0 = 0.0, y1 = 0.0, y2 = 0.0;
        for (uint32_t k = span.first; k < lim; ++k) {
            const double uk = u[Packed(i, k)];
            if (cone) {
                const Vec3 col = a.Column(t, h, b.x[k].root);
                y0 += uk * col.x;
                y1 += uk * col.y;
                y2 += uk * col.z;
            } else {
                y0 += uk * a.DenseJ(t.owner, h.slot, b.x[k].root);
            }
        }
        w += y0 * y0;
        if (cone) {
            yy += y1 * y1;
            zz += y2 * y2;
            yz += y1 * y2;
        }
    }
    weight += w;
    metric.xx += float(w);
    if (cone) {
        metric.yy += float(yy);
        metric.zz += float(zz);
        metric.yz += float(yz);
        tangent.yy += float(yy);
        tangent.zz += float(zz);
        tangent.yz += float(yz);
    }
}

__device__ inline void FinishHead(const System& a, Head& h, const Law& law,
                                  double weight, const SymmetricMat3& metric, const SymmetricMat3& tangent) {
    h.weight = float(weight);
    // Treat kinematically null bilateral axes (e.g., out-of-plane planar rows) as inactive.
    if ((h.hflags & kHeadBilateral) && h.weight < 1.0e-12f) h.weight = 0.0f;
    h.previous = FLT_MAX;
    h.curvature = {};
    h.impulse[1] = h.impulse[2] = 0.0f;
    h.residual[1] = h.residual[2] = 0.0f;
    h.product[1] = h.product[2] = 0.0f;
    const float comp_x = (a.position && (h.hflags & kHeadBilateral))
        ? a.p.loop_position_reg * h.weight : law.compliance.x;
    h.penalty = Penalty(h.weight, comp_x, law.elliptic, h.count);
    if (law.elliptic) {
        const auto er = aug::ComputeEllipticResponse(h.penalty, law.compliance);
        h.normal = er.dual_scale.x;
        h.tangent_penalty = er.dual_scale.y;
        h.tangent_weight = er.residual_scale.y;
    } else {
        h.normal = metric.xx;
        if (law.cone) {
            h.tangent = constraint::CoulombTangentSpectralResponse(metric, law.mu, law.secondary);
            h.tangent_weight = fmaxf(constraint::CoulombTangentSpectralResponse(tangent, law.mu, law.secondary), float(weight));
            h.tangent_penalty = Penalty(h.tangent_weight, 0, false, h.count);
        } else {
            h.tangent_penalty = 0.0f;
        }
    }
    if (!(weight >= 0 && weight <= FLT_MAX && h.penalty > 0 && isfinite(h.penalty)))
        a.Fail(h.slot / a.p.rows_per_env, ~0u, nk::BlockSolveFailure::InvalidRow, h.slot);
}

// Warp-parallel metric for multi-DOF dense rows: loads each Jacobian column once into shared strips.
static __device__ __noinline__ void InitializeMultiDenseHeadWarp(const System& a, Head& h) {
    auto* columns = WarpStrip(a);
    const uint32_t lane = threadIdx.x % warpSize;
    const auto law = ReadLaw(a, h);
    const bool cone = law.cone && !law.elliptic;
    double weight = 0;
    SymmetricMat3 metric{law.compliance.x, law.compliance.y, law.compliance.z, 0, 0, 0};
    SymmetricMat3 tangent{};
    for (uint32_t q = h.first; q < h.End(); ++q) {
        auto& t = a.s.terms[q];
        if (a.IsDense(t.owner)) {
            const auto& b = a.s.dense[t.owner - a.p.total_particle_count];
            const auto span = t.span;
            if (span.first >= span.end) continue;
            if (span.single != 0) {
                if (!lane) {
                    const float r = span.single * span.single * b.x[span.first].q;
                    weight += r;
                    metric.xx += r;
                }
                continue;
            }
            if (b.wide_inertia) {
                if (!lane) WideDenseMetric(a, t, h, cone, weight, metric, tangent);
                __syncwarp();
                continue;
            }
            const uint32_t n = b.dimension;
            uint32_t first = n, end = 0;
            for (uint32_t base = span.first; base < span.end; base += warpSize) {
                const uint32_t k = base + lane;
                Vec3 col{};
                bool nz = false;
                if (k < span.end) {
                    col = a.Column(t, h, b.x[k].root);
                    columns[k] = col;
                    nz = col.x != 0.0f || col.y != 0.0f || col.z != 0.0f;
                }
                const uint32_t mask = __ballot_sync(~0u, nz);
                if (mask) {
                    first = min(first, base + uint32_t(__ffs(mask) - 1));
                    end = max(end, base + uint32_t(32 - __clz(mask)));
                }
            }
            __syncwarp();
            if (first >= end) first = end = n;
            uint32_t packed_base = ~0u;
            const uint32_t len = end - first;
            const bool is_single = a.Axes(h) == 1 && len == 1;
            Vec3* pcols = a.PackedColsPtr();
            if (pcols && a.packed_stride && len > 0 && !is_single) {
                const uint32_t slice = threadIdx.x / warpSize;
                if (!lane) {
                    const uint32_t slot = pal_warp_cursor[slice];
                    if (slot + len <= a.packed_capacity) {
                        pal_warp_cursor[slice] = slot + len;
                        packed_base = slice * a.packed_stride + slot;
                    }
                }
                packed_base = __shfl_sync(~0u, packed_base, 0);
                if (packed_base != ~0u) {
                    for (uint32_t k = first + lane; k < end; k += warpSize)
                        pcols[packed_base + (k - first)] = columns[k];
                }
            }
            if (!lane) {
                t.span.first = first;
                t.span.end = end;
                t.span.single = is_single ? columns[first].x : 0.0f;
                if (packed_base != ~0u) {
                    t.span.strip = 3;
                    t.span.stride = packed_base;
                }
            }
            __syncwarp();
            if (first >= end) continue;
            const float* u = b.factor;
            float w = 0.0f, yy = 0.0f, zz = 0.0f, yz = 0.0f;
            for (uint32_t i = first + lane; i < n; i += warpSize) {
                const uint32_t lim = min(i + 1, end);
                const float* row_u = u + Packed(i, 0);
                float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f;
                for (uint32_t k = first; k < lim; ++k) {
                    const float uk = row_u[k];
                    const Vec3 col = columns[k];
                    y0 = fmaf(uk, col.x, y0);
                    if (cone) {
                        y1 = fmaf(uk, col.y, y1);
                        y2 = fmaf(uk, col.z, y2);
                    }
                }
                w = fmaf(y0, y0, w);
                if (cone) {
                    yy = fmaf(y1, y1, yy);
                    zz = fmaf(y2, y2, zz);
                    yz = fmaf(y1, y2, yz);
                }
            }
            for (int mask = 16; mask; mask >>= 1) {
                w += __shfl_xor_sync(~0u, w, mask);
                if (cone) {
                    yy += __shfl_xor_sync(~0u, yy, mask);
                    zz += __shfl_xor_sync(~0u, zz, mask);
                    yz += __shfl_xor_sync(~0u, yz, mask);
                }
            }
            if (!lane) {
                weight += w;
                metric.xx += w;
                if (cone) {
                    metric.yy += yy; metric.zz += zz; metric.yz += yz;
                    tangent.yy += yy; tangent.zz += zz; tangent.yz += yz;
                }
            }
            __syncwarp();
        } else if (!lane) {
            const auto& x = a.PointAt(a.PointId(t.owner));
            if (!x.mass) continue;
            weight += Dotf(t.j[0], x.inverse.Multiply(t.j[0]));
            metric.xx += t.j[0].LengthSq() / x.mass;
            if (cone) {
                metric.yy += t.j[1].LengthSq() / x.mass;
                metric.zz += t.j[2].LengthSq() / x.mass;
                metric.yz += t.j[1].Dot(t.j[2]) / x.mass;
                const Vec3 y = x.inverse.Multiply(t.j[1]), z = x.inverse.Multiply(t.j[2]);
                tangent.yy += t.j[1].Dot(y);
                tangent.zz += t.j[2].Dot(z);
                tangent.yz += t.j[1].Dot(z);
            }
        }
    }
    if (!lane) FinishHead(a, h, law, weight, metric, tangent);
    __syncwarp();
}

__device__ inline bool InitializeHead(const System& a, Head& h) {
    if (!a.position && !(h.hflags & kHeadCached)) CacheLaw(a, h);
    const auto law = ReadLaw(a, h);
    const bool fixed = !a.position && (h.hflags & kHeadFixed);
    double weight = 0;
    SymmetricMat3 metric{law.compliance.x, law.compliance.y, law.compliance.z, 0, 0, 0};
    SymmetricMat3 tangent{};
    const bool cone = law.cone && !law.elliptic;
    bool defer = false;
    for (uint32_t q = h.first; q < h.End(); ++q) {
        auto& t = a.s.terms[q];
        if (a.IsDense(t.owner)) {
            BoundColumns(a, h, t);
            if (fixed) continue;
            if (t.span.single != 0) {
                const auto& b = a.s.dense[t.owner - a.p.total_particle_count];
                const float r = t.span.single * t.span.single * b.x[t.span.first].q;
                weight += r;
                metric.xx += r;
            } else if (t.span.first < t.span.end) {
                defer = true;
            }
        } else {
            if (fixed || defer) continue;
            const auto& x = a.PointAt(a.PointId(t.owner));
            if (!x.mass) continue;
            weight += Dotf(t.j[0], x.inverse.Multiply(t.j[0]));
            metric.xx += t.j[0].LengthSq() / x.mass;
            if (cone) {
                metric.yy += t.j[1].LengthSq() / x.mass;
                metric.zz += t.j[2].LengthSq() / x.mass;
                metric.yz += t.j[1].Dot(t.j[2]) / x.mass;
                const Vec3 y = x.inverse.Multiply(t.j[1]), z = x.inverse.Multiply(t.j[2]);
                tangent.yy += t.j[1].Dot(y);
                tangent.zz += t.j[2].Dot(z);
                tangent.yz += t.j[1].Dot(z);
            }
        }
    }
    if (defer) {
        h.weight = -1.0f;
        return true;
    }
    FinishHead(a, h, law, weight, metric, tangent);
    return false;
}

// Compact a dense owner's rows in incidence order before its coordinate-wise transpose product.
__device__ inline uint32_t ActiveTerms(const System& a, uint32_t owner, bool gradient) {
    const uint32_t lane = threadIdx.x % warpSize;
    auto* indices = gradient ? a.s.nonzero : a.s.effective;
    uint32_t end = a.s.offsets[owner];
    const uint32_t limit = end + a.s.counts[owner];
    for (uint32_t i = end; i < limit; i += warpSize) {
        const uint32_t at = i + lane;
        bool keep = at < limit && (a.s.live[at] & (gradient ? kForce : kCurved));
        if (keep) {
            const auto& span = a.s.terms[a.s.reverse[at]].span;
            keep = span.first != span.end;
        }
        const uint32_t mask = __ballot_sync(~0u, keep);
        if (keep) indices[end + __popc(mask & ((1u << lane) - 1u))] = a.s.reverse[at];
        end += __popc(mask);
    }
    __syncwarp();
    return end;
}

// Warp-cooperative dense transpose gather for n <= warpSize: loads 32 terms per wave.
__device__ inline float DenseGatherWarp(const System& a, uint32_t id, uint32_t lane, bool gradient,
                                        bool truth, uint32_t end, bool moved = true) {
    const auto& b = a.s.dense[id];
    const uint32_t n = b.dimension;
    const uint32_t owner = a.p.total_particle_count + id;
    const uint32_t first = a.s.offsets[owner];
    const uint32_t* idx_arr = gradient ? a.s.nonzero : a.s.effective;
    const Vec3* pcols = a.PackedColsPtr();
    const uint32_t root = lane < n ? b.x[lane].root : 0u;
    if (!gradient) {
        float value = 0.0f;
        if (lane < n) {
            const float* mrow = b.mass + lane * n;
            for (uint32_t j = 0; j < n; ++j)
                value = fmaf(truth ? b.x[j].step : b.x[j].d, mrow[j], value);
        }
        for (uint32_t batch = first; batch < end; batch += warpSize) {
            const uint32_t at = batch + lane;
            uint32_t sfirst = 0, send = 0, sstrip = 0, sstride = 0, hslot = 0, hstride = 0, haxes = 1;
            float single = 0.0f;
            Vec3 f{};
            bool is_single = false, is_multi = false;
            if (at < end) {
                const auto& t = a.s.terms[idx_arr[at]];
                const auto& h = a.s.heads[t.head];
                if (a.Enabled(h) && t.span.first < t.span.end) {
                    sfirst = t.span.first;
                    send = t.span.end;
                    single = t.span.single;
                    f = Load3(h.product);
                    if (single != 0.0f) {
                        is_single = f.x != 0.0f;
                    } else if (f.x || f.y || f.z) {
                        is_multi = true;
                        sstrip = t.span.strip;
                        sstride = t.span.stride;
                        hslot = h.slot;
                        hstride = h.stride;
                        haxes = a.Axes(h);
                    }
                }
            }
            const float prod_s = is_single ? single * f.x : 0.0f;
            for (uint32_t ms = __ballot_sync(~0u, is_single); ms; ms &= ms - 1) {
                const uint32_t src = __ffs(ms) - 1;
                const uint32_t dof = __shfl_sync(~0u, sfirst, src);
                const float contrib = __shfl_sync(~0u, prod_s, src);
                if (lane == dof) value += contrib;
            }
            for (uint32_t mm = __ballot_sync(~0u, is_multi); mm; mm &= mm - 1) {
                const uint32_t src = __ffs(mm) - 1;
                const uint32_t sf = __shfl_sync(~0u, sfirst, src);
                const uint32_t se = __shfl_sync(~0u, send, src);
                const uint32_t st = __shfl_sync(~0u, sstrip, src);
                const uint32_t sd = __shfl_sync(~0u, sstride, src);
                const float fx = __shfl_sync(~0u, f.x, src);
                const float fy = __shfl_sync(~0u, f.y, src);
                const float fz = __shfl_sync(~0u, f.z, src);
                const uint32_t hs = __shfl_sync(~0u, hslot, src);
                const uint32_t hd = __shfl_sync(~0u, hstride, src);
                const uint32_t ha = __shfl_sync(~0u, haxes, src);
                if (lane >= sf && lane < se) {
                    Vec3 col;
                    if (st == 3) {
                        col = pcols[sd + (lane - sf)];
                    } else if (st) {
                        const float* j = (st == 1 ? a.chain : a.chain_b) + size_t{hs} * a.p.max_dof + root;
                        col = ha == 3 ? Vec3{j[0], j[sd], j[2 * sd]} : Vec3{j[0], 0, 0};
                    } else {
                        col = {a.DenseJ(owner, hs, root), 0, 0};
                        if (ha == 3) {
                            col.y = a.DenseJ(owner, hs + hd, root);
                            col.z = a.DenseJ(owner, hs + 2u * hd, root);
                        }
                    }
                    value = fmaf(col.x, fx, fmaf(col.y, fy, fmaf(col.z, fz, value)));
                }
            }
        }
        return value;
    }
    double value = (!a.position && b.fixed && lane < n) ? double(b.fixed[lane]) : 0.0;
    if (lane < n) {
        if (moved) {
            const float* mrow = b.mass + lane * n;
            for (uint32_t j = 0; j < n; ++j) {
                const auto& x = b.x[j];
                value += (double(x.free) - x.u - x.tail) * mrow[j];
            }
        }
        b.x[lane].q = float(-value);
    }
    const uint32_t limit = first + a.s.counts[owner];
    for (uint32_t batch = first; batch < limit; batch += warpSize) {
        const uint32_t at = batch + lane;
        uint32_t sfirst = 0, send = 0, sstrip = 0, sstride = 0, hslot = 0, hstride = 0, haxes = 1;
        float single = 0.0f;
        Vec3 f{};
        bool is_single = false, is_multi = false;
        if (at < limit && (a.s.live[at] & kForce)) {
            const auto& t = a.s.terms[a.s.reverse[at]];
            const auto& h = a.s.heads[t.head];
            if (a.Enabled(h) && t.span.first < t.span.end) {
                sfirst = t.span.first;
                send = t.span.end;
                single = t.span.single;
                if (single != 0.0f) {
                    f.x = h.impulse[0];
                    is_single = f.x != 0.0f;
                } else {
                    f = Load3(h.impulse);
                    if (f.x || f.y || f.z) {
                        is_multi = true;
                        sstrip = t.span.strip;
                        sstride = t.span.stride;
                        hslot = h.slot;
                        hstride = h.stride;
                        haxes = a.Axes(h);
                    }
                }
            }
        }
        const double prod_s = is_single ? double(single) * f.x : 0.0;
        for (uint32_t ms = __ballot_sync(~0u, is_single); ms; ms &= ms - 1) {
            const uint32_t src = __ffs(ms) - 1;
            const uint32_t dof = __shfl_sync(~0u, sfirst, src);
            const double contrib = __shfl_sync(~0u, prod_s, src);
            if (lane == dof) value += contrib;
        }
        for (uint32_t mm = __ballot_sync(~0u, is_multi); mm; mm &= mm - 1) {
            const uint32_t src = __ffs(mm) - 1;
            const uint32_t sf = __shfl_sync(~0u, sfirst, src);
            const uint32_t se = __shfl_sync(~0u, send, src);
            const uint32_t st = __shfl_sync(~0u, sstrip, src);
            const uint32_t sd = __shfl_sync(~0u, sstride, src);
            const float fx = __shfl_sync(~0u, f.x, src);
            const float fy = __shfl_sync(~0u, f.y, src);
            const float fz = __shfl_sync(~0u, f.z, src);
            const uint32_t hs = __shfl_sync(~0u, hslot, src);
            const uint32_t hd = __shfl_sync(~0u, hstride, src);
            const uint32_t ha = __shfl_sync(~0u, haxes, src);
            if (lane >= sf && lane < se) {
                Vec3 col;
                if (st == 3) {
                    col = pcols[sd + (lane - sf)];
                } else if (st) {
                    const float* j = (st == 1 ? a.chain : a.chain_b) + size_t{hs} * a.p.max_dof + root;
                    col = ha == 3 ? Vec3{j[0], j[sd], j[2 * sd]} : Vec3{j[0], 0, 0};
                } else {
                    col = {a.DenseJ(owner, hs, root), 0, 0};
                    if (ha == 3) {
                        col.y = a.DenseJ(owner, hs + hd, root);
                        col.z = a.DenseJ(owner, hs + 2u * hd, root);
                    }
                }
                value += double(col.x) * fx + double(col.y) * fy + double(col.z) * fz;
            }
        }
    }
    return float(value);
}

__device__ inline float DenseGather(const System& a, uint32_t id, uint32_t i, bool gradient, bool truth,
                                    uint32_t end, bool moved = true) {
    const auto& b = a.s.dense[id];
    const uint32_t owner = a.p.total_particle_count + id;
    const float* mrow = b.mass + i * b.dimension;
    if (!gradient) {
        float value = 0.0f;
        for (uint32_t j = 0; j < b.dimension; ++j)
            value = fmaf(truth ? b.x[j].step : b.x[j].d, mrow[j], value);
        for (uint32_t q = a.s.offsets[owner]; q < end; ++q) {
            const auto& t = a.s.terms[a.s.effective[q]];
            if (i < t.span.first || i >= t.span.end) continue;
            const auto& h = a.s.heads[t.head];
            if (!a.Enabled(h)) continue;
            const auto f = Load3(h.product);
            if (t.span.single != 0) value = fmaf(t.span.single, f.x, value);
            else if (f.x || f.y || f.z) value += Dotf(a.ColumnReduced(t, h, i, b.x[i].root), f);
        }
        return value;
    }
    double value = (!a.position && b.fixed) ? double(b.fixed[i]) : 0.0;
    if (moved) {
        for (uint32_t j = 0; j < b.dimension; ++j) {
            const auto& x = b.x[j];
            value += (double(x.free) - x.u - x.tail) * mrow[j];
        }
    }
    b.x[i].q = float(-value);
    for (uint32_t q = a.s.offsets[owner]; q < end; ++q) {
        const auto& t = a.s.terms[a.s.nonzero[q]];
        if (i < t.span.first || i >= t.span.end) continue;
        const auto& h = a.s.heads[t.head];
        if (!a.Enabled(h)) continue;
        const auto f = Load3(h.impulse);
        if (t.span.single != 0) value += double(t.span.single) * f.x;
        else if (f.x || f.y || f.z) value += Dot(a.ColumnReduced(t, h, i, b.x[i].root), f);
    }
    return float(value);
}
}  // namespace nuka::phi::pal
