#pragma once

#include "phi/backend_cuda/ops/pal_ssn_rows.cuh"

namespace nuka::phi::pal {

// One lower-triangle entry per lane. Retry the original matrix in double on a bad scaled pivot.
__device__ inline bool EquilibratedRigid(double* matrix, uint32_t lane) {
    constexpr uint32_t entries = kRigid * (kRigid + 1) / 2;
    const uint32_t i = lane < entries ? uint32_t((sqrtf(8.0f * lane + 1.0f) - 1) * 0.5f) : 0;
    const uint32_t j = lane < entries ? lane - i * (i + 1) / 2 : 0;
    const auto at = [](uint32_t r, uint32_t c) { return r * (r + 1) / 2 + c; };
    float x = float(matrix[i * kRigid + j]);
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
    if (lane < entries) matrix[i * kRigid + j] = i == j ? x * si : x / si;
    __syncwarp();
    return true;
}

static __device__ __noinline__ void FactorWarp(const System& a, uint32_t env, uint32_t id, bool base) {
    const auto& b = a.s.dense[id];
    const uint32_t owner = a.p.total_particle_count + id;
    const uint32_t lane = threadIdx.x % warpSize, n = b.dimension;
    double* matrix = base ? b.inertia : b.factor;
    for (uint32_t at = lane; at < n * n; at += warpSize) {
        const uint32_t i = at / n, j = at % n;
        if (i < j) continue;
        double value = b.mass[at];
        if (!base) {
            for (uint32_t q = a.s.offsets[owner]; q < a.s.end[owner]; ++q) {
                const auto& t = a.s.terms[a.s.effective[q]];
                const auto& h = a.s.heads[t.head];
                if (t.span.single != 0) {
                    if (i == t.span.first && j == i)
                        value += double(t.span.single) * (h.curvature.xx * t.span.single);
                    continue;
                }
                const Vec3 left = a.Column(owner, h, b.x[i].root);
                const Vec3 right = a.Column(owner, h, b.x[j].root);
                value += Dot(left, h.curvature.Multiply(right));
            }
        }
        matrix[at] = value;
    }
    __syncwarp();
    if (!base && id < a.p.total_body_count && EquilibratedRigid(matrix, lane)) return;
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t i = k + lane;
        double column = i < n ? matrix[i * n + k] : 0;
        for (uint32_t j = 0; i < n && j < k; ++j) column -= matrix[i * n + j] * matrix[k * n + j];
        const double pivot = __shfl_sync(~0u, column, 0);
        if (!(pivot > 0 && isfinite(pivot))) {
            if (!lane) a.Fail(env, owner, nk::BlockSolveFailure::Factorization);
            return;
        }
        const double inv = rsqrt(pivot);
        if (i < n) matrix[i * n + k] = i == k ? inv : column * inv;
        if (i + warpSize < n) {
            const auto row = i + warpSize;
            double value = matrix[row * n + k];
            for (uint32_t j = 0; j < k; ++j) value -= matrix[row * n + j] * matrix[k * n + j];
            matrix[row * n + k] = value * inv;
        }
        __syncwarp();
    }
}

// Both solves keep one coordinate per lane, with a second register for wider reduced trees.
static __device__ __noinline__ void SolveWarp(const Dense& b, bool base, bool uncurved = false) {
    const uint32_t lane = threadIdx.x % warpSize, n = b.dimension;
    const double* l = base || uncurved ? b.inertia : b.factor;
    if (n <= warpSize) {
        const uint32_t row = min(lane, n - 1);
        const double scale = l[row * n + row];
        double x = base ? b.x[row].force : b.x[row].r;
#pragma unroll 4
        for (uint32_t k = 0; k < n; ++k) {
            const double entry = lane > k && lane < n ? l[row * n + k] : 0;
            const double pivot = __shfl_sync(~0u, x * scale, k);
            if (lane == k) x = pivot;
            else if (lane > k) x -= pivot * entry;
        }
#pragma unroll 4
        for (uint32_t k = n; k > 0; --k) {
            const double entry = lane < k - 1 ? l[(k - 1) * n + row] : 0;
            const double pivot = __shfl_sync(~0u, x * scale, k - 1);
            if (lane == k - 1) x = pivot;
            else if (lane < k - 1) x -= pivot * entry;
        }
        if (lane < n) b.x[lane].z = float(x);
        __syncwarp();
        return;
    }
    constexpr uint32_t width = (kMaxArticulationDof + 31) / 32;
    double x[width]{};
#pragma unroll
    for (uint32_t i = 0; i < width; ++i) {
        const uint32_t d = lane + i * 32;
        if (d < n) x[i] = base ? b.x[d].force : b.x[d].r;
    }
    for (uint32_t it = 0; it < 2 * n; ++it) {
        const bool forward = it < n;
        const uint32_t k = forward ? it : 2 * n - 1 - it;
        double y = 0;
#pragma unroll
        for (uint32_t i = 0; i < width; ++i)
            if (i == k / 32) y = x[i];
        y = __shfl_sync(~0u, y, k % 32) * l[k * n + k];
#pragma unroll
        for (uint32_t i = 0; i < width; ++i) {
            const uint32_t d = lane + i * 32;
            if (d == k) x[i] = y;
            else if (d < n && (forward ? d > k : d < k))
                x[i] -= y * l[forward ? d * n + k : k * n + d];
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < width; ++i) {
        const uint32_t d = lane + i * 32;
        if (d < n) b.x[d].z = float(x[i]);
    }
    __syncwarp();
}

// Store the nonzero interval of a scalar Jacobian in the dense owner's incidence slot.
__device__ inline void BoundColumns(const System& a, const Head& h, Term& t) {
    const auto id = t.owner - a.p.total_particle_count;
    const auto& b = a.s.dense[id];
    const uint32_t n = id < a.p.total_body_count ? kRigid : b.dimension;
    t.span = {0, n, 0};
    if (a.Axes(h) != 1) return;
    uint32_t first = n, end = n;
    float value = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const float j = a.DenseJ(t.owner, h.slot, b.x[i].root);
        if (j != 0) {
            first = min(i, first);
            end = i + 1;
            value = j;
        }
    }
    t.span = {first, end, end == first + 1 ? value : 0};
}

static __device__ __noinline__ double DenseResponse(const System& a, const Term& t, uint32_t slot) {
    const auto& b = a.s.dense[t.owner - a.p.total_particle_count];
    const auto span = t.span;
    double y[kMaxArticulationDof];
    double result = 0;
    for (uint32_t i = span.first; i < b.dimension; ++i) {
        const auto* l = b.inertia + i * b.dimension;
        double v = i >= span.end ? 0 : span.single != 0
            ? span.single : a.DenseJ(t.owner, slot, b.x[i].root);
        for (uint32_t j = span.first; j < i; ++j) v -= y[j] * l[j];
        y[i] = v * l[i];
        result += y[i] * y[i];
    }
    return result;
}

static __device__ __noinline__ void TangentResponse(const System& a, uint32_t owner, const Head& h,
                                                      SymmetricMat3& metric) {
    const auto& b = a.s.dense[owner - a.p.total_particle_count];
    double y[kMaxArticulationDof], z[kMaxArticulationDof];
    for (uint32_t i = 0; i < b.dimension; ++i) {
        const auto* l = b.inertia + i * b.dimension;
        double u = a.DenseJ(owner, a.Axis(h, 1), b.x[i].root);
        double v = a.DenseJ(owner, a.Axis(h, 2), b.x[i].root);
        for (uint32_t j = 0; j < i; ++j) {
            u -= y[j] * l[j];
            v -= z[j] * l[j];
        }
        y[i] = u * l[i];
        z[i] = v * l[i];
        metric.yy += float(y[i] * y[i]);
        metric.zz += float(z[i] * z[i]);
        metric.yz += float(y[i] * z[i]);
    }
}

static __device__ __noinline__ void InitializeHead(const System& a, Head& h) {
    double weight = 0;
    const auto law = ReadLaw(a, h);
    h.fixed = a.Axes(h) == 1 && law.lower == law.upper && !law.contact;
    SymmetricMat3 metric{law.compliance.x, law.compliance.y, law.compliance.z, 0, 0, 0};
    SymmetricMat3 tangent{};
    for (uint32_t q = h.first; q < h.end; ++q) {
        auto& t = a.s.terms[q];
        if (a.IsDense(t.owner)) {
            BoundColumns(a, h, t);
            if (h.fixed) continue;
            const auto response = DenseResponse(a, t, h.slot);
            weight += response;
            metric.xx += float(response);
            if (law.cone && !law.elliptic) {
                SymmetricMat3 response_t{};
                TangentResponse(a, t.owner, h, response_t);
                vbd::AddTo(metric, response_t);
                vbd::AddTo(tangent, response_t);
            }
        } else {
            const auto& x = a.s.points[a.PointId(t.owner)];
            if (h.fixed || !x.mass) continue;
            weight += Dot(t.j[0], x.inverse.Multiply(t.j[0]));
            metric.xx += t.j[0].LengthSq() / x.mass;
            if (law.cone && !law.elliptic) {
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
    h.normal = metric.xx;
    h.tangent = law.cone ? constraint::CoulombTangentSpectralResponse(metric, law.mu, law.secondary) : 0;
    h.tangent_weight = law.cone ? constraint::CoulombTangentSpectralResponse(tangent, law.mu, law.secondary) : 0;
    h.tangent_weight = fmaxf(h.tangent_weight, float(weight));
    h.tangent_penalty = Penalty(h.tangent_weight, 0, false);
    h.weight = float(weight);
    h.previous = FLT_MAX;
    h.curvature = {};
    h.penalty = Penalty(h.weight, law.compliance.x, law.elliptic);
    if (!(weight >= 0 && weight <= FLT_MAX && h.penalty > 0 && isfinite(h.penalty)))
        a.Fail(h.slot / a.p.rows_per_env, ~0u, nk::BlockSolveFailure::InvalidRow, h.slot);
}

// Compact a dense owner's rows in incidence order before its coordinate-wise transpose product.
__device__ inline uint32_t ActiveTerms(const System& a, uint32_t owner, bool gradient) {
    const uint32_t lane = threadIdx.x % warpSize;
    auto* indices = gradient ? a.s.nonzero : a.s.effective;
    uint32_t end = a.s.offsets[owner];
    const uint32_t limit = a.s.offsets[owner + 1];
    for (uint32_t i = end; i < limit; i += warpSize) {
        const uint32_t at = i + lane;
        const bool keep = at < limit && (a.s.live[at] & (gradient ? kForce : kCurved));
        const uint32_t mask = __ballot_sync(~0u, keep);
        if (keep) indices[end + __popc(mask & ((1u << lane) - 1u))] = a.s.reverse[at];
        end += __popc(mask);
    }
    __syncwarp();
    return end;
}

static __device__ __noinline__ float DenseGather(const System& a, uint32_t id, uint32_t i, bool gradient, bool truth,
                                               uint32_t end) {
    const auto& b = a.s.dense[id];
    const uint32_t owner = a.p.total_particle_count + id;
    double value = 0;
    for (uint32_t j = 0; j < b.dimension; ++j) {
        const auto& x = b.x[j];
        const double v = gradient ? double(x.free) - x.u - x.tail : truth ? x.step : x.d;
        value += v * b.mass[i * b.dimension + j];
    }
    for (uint32_t q = a.s.offsets[owner]; q < end; ++q) {
        const auto& t = a.s.terms[(gradient ? a.s.nonzero : a.s.effective)[q]];
        if (i < t.span.first || i >= t.span.end) continue;
        const auto& h = a.s.heads[t.head];
        if (!a.Enabled(h)) continue;
        const auto f = Load3(gradient ? h.impulse : h.product);
        if (t.span.single != 0) value += double(t.span.single) * f.x;
        else if (f.x || f.y || f.z) value += Dot(a.Column(owner, h, b.x[i].root), f);
    }
    return float(value);
}
}  // namespace nuka::phi::pal
