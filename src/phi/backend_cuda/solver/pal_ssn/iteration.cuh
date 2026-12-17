#pragma once

#include "phi/backend_cuda/common/device_math.cuh"
#include "phi/backend_cuda/solver/pal_ssn/dense.cuh"
#include "phi/backend_cuda/solver/pal_ssn/elements.cuh"

namespace nuka::phi::pal {
namespace {
template<class Group>
__device__ __noinline__ void Initialize(const System& a, const Group& g) {
    if (a.packed_stride && g.Warp() < kStripWarps && !g.Lane())
        pal_warp_cursor[threadIdx.x / warpSize] = 0u;
    if constexpr (Group::kHasElements) {
        for (uint32_t i = g.rank; i < g.Elements(); i += g.size) LinearizeElement(a, g.env, i, true);
    }
    const uint32_t strip_warps = min(g.Warps(), kStripWarps);
    if (g.Warp() < strip_warps) {
        for (uint32_t w = g.Warp(); w < g.dense; w += strip_warps) {
            if (!a.position) FactorWarp(a, g.env, g.dense_ids[w], true);
            InvertLowerWarp(a, g.dense_ids[w]);
        }
    }
    g.Sync();
    if constexpr (Group::kHasPoints) {
        for (uint32_t i = g.rank; i < g.Points(); i += g.size) PointDiagonal(a, g.env, g.point_ids[i], true);
        g.Sync();
    }
    if constexpr (!Group::kHasPoints) {
        // One-warp resident path uses warp ballot to visit only deferred multi-DOF heads.
        for (uint32_t base = 0; base < g.heads; base += warpSize) {
            const uint32_t i = base + g.Lane();
            const bool def = i < g.heads && InitializeHead(a, a.s.heads[g.head_ids[i]]);
            for (uint32_t mask = __ballot_sync(~0u, def); mask; mask &= mask - 1)
                InitializeMultiDenseHeadWarp(a, a.s.heads[g.head_ids[base + uint32_t(__ffs(mask) - 1)]]);
        }
        return;
    }
    bool deferred = false;
    for (uint32_t i = g.rank; i < g.heads; i += g.size)
        deferred |= InitializeHead(a, a.s.heads[g.head_ids[i]]);
    if (g.Max(float(deferred)) > 0.0f) {
        if (g.Warp() < strip_warps) {
            for (uint32_t i = g.Warp(); i < g.heads; i += strip_warps) {
                auto& h = a.s.heads[g.head_ids[i]];
                if (h.weight < 0.0f) InitializeMultiDenseHeadWarp(a, h);
            }
        }
        g.Sync();
    }
}

static __device__ __noinline__ float DenseGradientWarp(const System& a, uint32_t dense,
                                                       const uint32_t* dense_ids, uint32_t lane) {
    float defect = 0.0f;
    for (uint32_t w = 0; w < dense; ++w) {
        const uint32_t id = dense_ids[w];
        const auto& b = a.s.dense[id];
        bool local_moved = false;
        for (uint32_t i = lane; i < b.dimension; i += warpSize)
            local_moved |= b.x[i].u != b.x[i].free || b.x[i].tail != 0.0f;
        const bool moved = __any_sync(~0u, local_moved);
        if (b.dimension <= warpSize) {
            const float val = DenseGatherWarp(a, id, lane, true, false, 0u, moved);
            if (lane < b.dimension) b.x[lane].force = val;
        } else {
            const auto end = ActiveTerms(a, a.p.total_particle_count + id, true);
            for (uint32_t i = lane; i < b.dimension; i += warpSize)
                b.x[i].force = DenseGather(a, id, i, true, false, end, moved);
        }
        __syncwarp();
        SolveWarp<false>(b, true);
        for (uint32_t i = lane; i < b.dimension; i += warpSize)
            defect = isfinite(b.x[i].z) ? fmaxf(defect, fabsf(b.x[i].z)) : FLT_MAX;
    }
    if (!isfinite(defect)) defect = FLT_MAX;
    for (int mask = 16; mask; mask >>= 1) defect = fmaxf(defect, __shfl_xor_sync(~0u, defect, mask));
    return defect;
}

template<class Group>
__device__ __noinline__ float Gradient(const System& a, const Group& g) {
    if constexpr (!Group::kHasPoints) {
        return DenseGradientWarp(a, g.dense, g.dense_ids, g.Lane());
    } else {
        float defect = 0;
        for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
            const uint32_t id = g.point_ids[i];
            auto& x = a.PointAt(id);
            x.force = PointGather(a, g.env, id, true, false);
            const auto vertex = a.Vertex(g.env, id);
            const float ratio = !a.position && vertex != ~0u ?
                a.p.dt / a.vertices.effective_step[a.vertices.Slot(g.env, vertex)] : 1;
            defect = Finite(x.force) ? fmaxf(defect, MaxAbs(x.force) * (ratio / x.mass)) : FLT_MAX;
        }
        for (uint32_t w = g.Warps() - 1 - g.Warp(); w < g.dense; w += g.Warps()) {
            const uint32_t id = g.dense_ids[w];
            const auto& b = a.s.dense[id];
            bool local_moved = false;
            for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize)
                local_moved |= b.x[i].u != b.x[i].free || b.x[i].tail != 0.0f;
            const bool moved = __any_sync(~0u, local_moved);
            if (b.dimension <= warpSize) {
                const float val = DenseGatherWarp(a, id, g.Lane(), true, false, 0u, moved);
                if (g.Lane() < b.dimension) b.x[g.Lane()].force = val;
            } else {
                const auto end = ActiveTerms(a, a.p.total_particle_count + id, true);
                for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize)
                    b.x[i].force = DenseGather(a, id, i, true, false, end, moved);
            }
            __syncwarp();
            SolveWarp<true>(b, true);
            for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize)
                defect = isfinite(b.x[i].z) ? fmaxf(defect, fabsf(b.x[i].z)) : FLT_MAX;
        }
        return g.Max(defect);
    }
}

template<class Group>
__device__ inline double StartDirection(const System& a, const Group& g, bool changed) {
    double sum = 0;
    if constexpr (Group::kHasPoints) {
        for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
            const uint32_t id = g.point_ids[i];
            auto& x = a.PointAt(id);
            PointDiagonal(a, g.env, id, false);
            x.r = x.force;
            x.step = {};
            x.z = x.d = x.inverse.Multiply(x.r);
            sum += Dot(x.r, x.z);
        }
    }
    const uint32_t strip_warps = min(g.Warps(), kStripWarps);
    if (g.dense > strip_warps && g.Warps() > kStripWarps) {
        if (g.Warp() < strip_warps) {
            for (uint32_t w = g.Warp(); w < g.dense; w += strip_warps) {
                const auto id = g.dense_ids[w];
                auto& b = a.s.dense[id];
                if (changed || !b.reuse) {
                    const uint32_t owner = a.p.total_particle_count + id;
                    const auto end = ActiveTerms(a, owner, false);
                    if (!g.Lane()) a.s.end[owner] = end;
                    __syncwarp();
                    if (end > a.s.offsets[owner]) FactorWarp(a, g.env, id, false);
                    if (!g.Lane()) b.reuse = true;
                    __syncwarp();
                }
            }
        }
        g.Sync();
    }
    const bool rev_dense = g.dense <= strip_warps && g.Warps() >= strip_warps;
    for (uint32_t w = rev_dense ? (g.Warps() - 1 - g.Warp()) : g.Warp(); w < g.dense; w += g.Warps()) {
        const auto id = g.dense_ids[w];
        auto& b = a.s.dense[id];
        if ((g.dense <= strip_warps || g.Warps() <= kStripWarps) && (changed || !b.reuse)) {
            const uint32_t owner = a.p.total_particle_count + id;
            const auto end = ActiveTerms(a, owner, false);
            if (!g.Lane()) a.s.end[owner] = end;
            __syncwarp();
            if (end > a.s.offsets[owner]) FactorWarp(a, g.env, id, false);
            if (!g.Lane()) b.reuse = true;
            __syncwarp();
        }
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
            b.x[i].r = b.x[i].force;
            b.x[i].step = 0;
        }
        __syncwarp();
        SolveWarp<Group::kHasPoints>(b, false, a.s.offsets[a.p.total_particle_count + id] == a.s.end[a.p.total_particle_count + id]);
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
            auto& x = b.x[i];
            x.d = x.z;
            sum += double(x.r) * x.z;
        }
    }
    return g.Reduce(sum);
}

template<class Group>
__device__ inline double Product(const System& a, const Group& g, bool truth) {
    if constexpr (Group::kHasElements) {
        for (uint32_t i = g.rank; i < g.Elements(); i += g.size) ElementProduct(a, g.env, i, truth);
    }
    for (uint32_t i = g.size - 1 - g.rank; i < g.heads; i += g.size)
        RowProduct(a, a.s.heads[g.head_ids[i]], truth ? Vector::Step : Vector::Search);
    g.Sync();
    double sum = 0;
    if constexpr (Group::kHasPoints) {
        for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
            const uint32_t id = g.point_ids[i];
            auto& x = a.PointAt(id);
            x.q = PointGather(a, g.env, id, false, truth);
            sum += Dot(x.d, x.q);
        }
    }
    for (uint32_t w = g.Warps() - 1 - g.Warp(); w < g.dense; w += g.Warps()) {
        const uint32_t id = g.dense_ids[w];
        const auto& b = a.s.dense[id];
        const uint32_t end = a.s.end[a.p.total_particle_count + id];
        if (b.dimension <= warpSize) {
            const float val = DenseGatherWarp(a, id, g.Lane(), false, truth, end);
            if (g.Lane() < b.dimension) {
                auto& x = b.x[g.Lane()];
                x.q = val;
                sum += double(x.d) * val;
            }
        } else {
            for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
                auto& x = b.x[i];
                x.q = DenseGather(a, id, i, false, truth, end);
                sum += double(x.d) * x.q;
            }
        }
    }
    return g.Reduce(sum);
}

template<class Group>
__device__ inline double UpdateResidual(const System& a, const Group& g, float alpha, bool truth) {
    double sum = 0;
    if constexpr (Group::kHasPoints) {
        for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
            auto& x = a.PointAt(g.point_ids[i]);
            if (truth) x.r = x.force - x.q;
            else {
                x.step += x.d * alpha;
                x.r -= x.q * alpha;
            }
            x.z = x.inverse.Multiply(x.r);
            sum += Dot(x.r, x.z);
        }
    }
    for (uint32_t w = g.Warps() - 1 - g.Warp(); w < g.dense; w += g.Warps()) {
        const uint32_t id = g.dense_ids[w];
        const auto& b = a.s.dense[id];
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
            auto& x = b.x[i];
            if (truth) x.r = x.force - x.q;
            else {
                x.step += alpha * x.d;
                x.r -= alpha * x.q;
            }
        }
        __syncwarp();
        SolveWarp<Group::kHasPoints>(b, false, a.s.offsets[a.p.total_particle_count + id] == a.s.end[a.p.total_particle_count + id]);
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize)
            sum += double(b.x[i].r) * b.x[i].z;
    }
    return g.Reduce(sum);
}

template<class Group>
__device__ __noinline__ double Direction(const System& a, Group g, bool changed, double& initial,
                                         float primal, float goal, uint32_t newton, bool allow_loose) {
    const bool exact = g.dense + g.Points() == 1;
    double gamma = StartDirection(a, g, changed);
    if (!(gamma > 0 && isfinite(gamma))) return 0;
    if (initial == 0) initial = gamma;
    const double ratio = double(goal) / fmax(double(primal), 1.e-30);
    // Target-aware forcing: aim for 0.25*goal without oversolving far nonlinear steps.
    const double desired = 0.0625 * ratio * ratio;
    const double floor_eta = (ratio < 0.01 && newton < 4) ? (newton == 0 ? 4.e-4 : 1.e-4)
                           : (newton == 0 && ratio < 0.02) ? 4.e-4 : 1.e-10;
    const double tolerance = gamma * fmax(floor_eta, fmin(0.04, desired));
    const double loose_tolerance = gamma * 0.04;
    if (exact) {
        if constexpr (Group::kHasPoints) {
            for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
                auto& x = a.PointAt(g.point_ids[i]);
                x.step = x.d;
            }
        }
        for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
            const auto& b = a.s.dense[g.dense_ids[w]];
            for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) b.x[i].step = b.x[i].d;
        }
        g.Sync();
        return gamma;
    }
    for (uint32_t iter = 0; iter < 128; ++iter) {
        const double curvature = Product(a, g, false);
        if (!(curvature > 0 && isfinite(curvature))) return 0;
        const float alpha = g.Ratio(gamma, curvature);
        double next = UpdateResidual(a, g, alpha, false);
        const bool refresh = (iter + 1) % 32 == 0;
        if (refresh) {
            Product(a, g, true);
            next = UpdateResidual(a, g, 0, true);
        }
        if (next <= tolerance ||
            (allow_loose && newton < 6 && iter >= 20 && next <= loose_tolerance) ||
            (ratio < 0.01 && newton < 4 && iter >= 24 && next <= gamma * 4.e-3)) break;
        const float beta = refresh ? 0.0f : g.Ratio(next, gamma);
        if constexpr (Group::kHasPoints) {
            for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
                auto& x = a.PointAt(g.point_ids[i]);
                x.d = x.z + x.d * beta;
            }
        }
        for (uint32_t w = g.Warps() - 1 - g.Warp(); w < g.dense; w += g.Warps()) {
            const auto& b = a.s.dense[g.dense_ids[w]];
            for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
                auto& x = b.x[i];
                x.d = x.z + beta * x.d;
            }
        }
        gamma = next;
        g.Sync();
    }
    double slope = 0;
    if constexpr (Group::kHasPoints) {
        for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
            const auto& x = a.PointAt(g.point_ids[i]);
            slope += Dot(x.force, x.step);
        }
    }
    for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
        const auto& b = a.s.dense[g.dense_ids[w]];
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize)
            slope += double(b.x[i].force) * b.x[i].step;
    }
    return g.Reduce(slope);
}

template<class Group>
__device__ inline double Energy(const System& a, const Group& g, float step, bool frozen) {
    double value = 0;
    if constexpr (Group::kHasElements) {
        for (uint32_t i = g.rank; i < g.Elements(); i += g.size)
            value += ElementChange(a, g.env, i, step);
    }
    for (uint32_t i = g.size - 1 - g.rank; i < g.heads; i += g.size) {
        auto& h = a.s.heads[g.head_ids[i]];
        if (frozen) {
            if (step == 1) {
                float j[kAxes];
                ForwardDelta(a, h, true, j);
                Store3(h.product, Load3(j));
                if constexpr (Group::kHasStress) {
                    if (a.Axes(h) == kAxes) {
                        auto& st = a.s.stress[h.slot];
                        for (uint32_t k = 0; k < kDev; ++k) st.product[k] = j[k + 1];
                    }
                }
            }
            if constexpr (Group::kHasStress) {
                if (a.Axes(h) == kAxes) {
                    value -= double(h.product[0]) * h.impulse[0] * step;
                    const auto& st = a.s.stress[h.slot];
                    for (uint32_t k = 0; k < kDev; ++k) value -= double(st.product[k]) * st.impulse[k] * step;
                    continue;
                }
            }
            for (uint32_t k = 0; k < a.Axes(h); ++k) value -= double(h.product[k]) * h.impulse[k] * step;
        } else value += RowChange(a, h, step);
    }
    if constexpr (Group::kHasPoints) {
        for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
            const auto& x = a.PointAt(g.point_ids[i]);
            value += double(x.mass) * step * (Dot(x.step, x.u - x.free) + Dot(x.step, x.tail) + 0.5 * step * Dot(x.step, x.step));
        }
    }
    const bool cached_lin = (g.dense + g.Points() == 1) && !frozen;
    for (uint32_t w = g.Warps() - 1 - g.Warp(); w < g.dense; w += g.Warps()) {
        const auto& b = a.s.dense[g.dense_ids[w]];
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
            if (step == 1) {
                const float* mrow = b.mass + i * b.dimension;
                double lin = cached_lin ? double(b.x[i].q) : ((!a.position && b.fixed) ? -double(b.fixed[i]) : 0.0);
                float quad = 0.0f;
                for (uint32_t j = 0; j < b.dimension; ++j) {
                    const float m = mrow[j];
                    if (!cached_lin) lin += m * (double(b.x[j].u) - b.x[j].free + b.x[j].tail);
                    quad = fmaf(m, b.x[j].step, quad);
                }
                if (!cached_lin) b.x[i].q = float(lin);
                b.x[i].d = quad;
                value += (lin + 0.5 * double(quad)) * b.x[i].step;
            } else {
                value += (double(b.x[i].q) + 0.5 * double(step) * b.x[i].d) * step * b.x[i].step;
            }
        }
    }
    return g.Reduce(value);
}

template<class Group>
__device__ __noinline__ float Move(const System& a, const Group& g, double slope, uint32_t& evaluations,
                                   bool frozen = false) {
    float step = 1;
    double change = 0;
    uint32_t backtracks = 0;
    for (uint32_t trial = 0; ; ++trial) {
        ++evaluations;
        change = Energy(a, g, step, frozen);
        if (isfinite(change) && change <= -1.e-4 * step * slope) {
            backtracks = trial;
            break;
        }
        if (trial == kVertexStepHalvings || (trial >= 10 && step < 1.e-5f)) return 0.0f;
        const double denom = 2.0 * (change + double(step) * slope);
        if (isfinite(change) && denom > 0.0) {
            const float interp = float(double(step) * double(step) * slope / denom);
            step = fminf(0.5f * step, fmaxf(0.1f * step, interp));
        } else {
            step *= 0.5f;
        }
    }
    bool moved = false;
    if constexpr (Group::kHasPoints) {
        for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
            const uint32_t id = g.point_ids[i];
            auto& x = a.PointAt(id);
            const Vec3 move = x.tail + x.step * step;
            const Vec3 next = x.u + move;
            x.tail = move - (next - x.u);
            moved |= MaxAbs(move) > 0;
            const auto v = a.Vertex(g.env, id);
            if (!a.position && a.vertices.solver_audit && v != ~0u)
                RecordVertexDescentAudit(a.vertices, g.env, v, x.force / a.p.dt, x.step, x.u, next,
                                         step, float(change), backtracks, true, true);
            x.u = next;
        }
    }
    for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
        const auto& b = a.s.dense[g.dense_ids[w]];
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
            auto& x = b.x[i];
            const float move = x.tail + step * x.step;
            const float next = x.u + move;
            x.tail = move - (next - x.u);
            moved |= move != 0;
            x.u = next;
        }
    }
    return g.Max(moved) > 0 ? step : 0.0f;
}

// A single impulse ulp can exceed the velocity tolerance on light coordinates.
template<class Group>
__device__ __noinline__ float ImpulseResolution(const System& a, const Group& g) {
    float resolution = 0;
    if constexpr (Group::kHasPoints) {
        for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
            const auto id = g.point_ids[i], owner = a.OwnerId(id);
            float total = 0;
            for (uint32_t j = a.s.offsets[owner]; j < a.s.offsets[owner + 1]; ++j) {
                if (!(a.s.live[j] & kForce)) continue;
                const auto& t = a.s.terms[a.s.reverse[j]];
                const auto& h = a.s.heads[t.head];
                total += MaxAbs(PointTransposeHead(a, t, h, true));
            }
            resolution = fmaxf(resolution, FLT_EPSILON * total / a.PointAt(id).mass);
        }
    }
    return g.Max(resolution);
}

template<class Group>
__device__ __noinline__ Vec3 CheckState(const System& a, const Group& g) {
    Vec3 local{};
    for (uint32_t i = g.rank; i < g.heads; i += g.size) {
        auto& h = a.s.heads[g.head_ids[i]];
        ForwardStateHead(a, h);
        const auto error = CheckLaw(a, h);
        local.x = fmaxf(local.x, error.x);
        local.y = fmaxf(local.y, error.y);
        local.z = fmaxf(local.z, error.z);
    }
    return {g.Max(local.x), g.Max(local.y), g.Max(local.z)};
}

// Freeze representable impulses to refine momentum, then recheck their unlagged laws.
template<class Group>
__device__ __noinline__ Vec3 RefineMomentum(const System& a, const Group& g, bool nonlinear,
                                            uint32_t& evaluations) {
    if constexpr (Group::kHasElements) {
        if (nonlinear) {
            for (uint32_t i = g.rank; i < g.heads; i += g.size) {
                auto& h = a.s.heads[g.head_ids[i]];
                h.hflags &= ~kHeadCurved;
                Mark(a, h);
            }
            g.Sync();
            double initial = 0;
            const double slope = Direction(a, g, true, initial, 1.0f, 0.01f, 1u, false);
            if (slope > 0 && isfinite(slope) && Move(a, g, slope, evaluations, true) > 0.0f) {
                for (uint32_t i = g.rank; i < g.Elements(); i += g.size) LinearizeElement(a, g.env, i, false);
                g.Sync();
            }
            return CheckState(a, g);
        }
    }
    if constexpr (Group::kHasPoints) {
        for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
            const auto id = g.point_ids[i], v = a.Vertex(g.env, id);
            if (!a.position && v != ~0u && a.vertices.offsets[v + 1] != a.vertices.offsets[v]) continue;
            auto& x = a.PointAt(id);
            x.u += x.tail + x.force / x.mass;
            x.tail = {};
        }
    }
    for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
        const auto& b = a.s.dense[g.dense_ids[w]];
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
            auto& x = b.x[i];
            x.u += x.tail + x.z;
            x.tail = 0;
        }
    }
    g.Sync();
    return CheckState(a, g);
}

template<class Group>
__device__ __noinline__ bool ExtrapolateDual(const System& a, const Group& g, uint32_t outer,
                                             bool allow, float omega_cap) {
    bool fired = false;
    for (uint32_t i = g.rank; i < g.heads; i += g.size) {
        const auto& h = a.s.heads[g.head_ids[i]];
        if (h.hflags & (kHeadFixed | kHeadElliptic)) continue;
        const uint32_t axes = h.axes;
        if (axes == 1) {
            const float dc = h.product[0];
            if (!allow || outer == 0) {
                a.s.prev_delta[h.slot] = allow ? dc : 0.0f;
            } else {
                const float dp = a.s.prev_delta[h.slot];
                if (dp != 0.0f && dc * dp > 0.0f && fabsf(dc) < fabsf(dp)) {
                    const float r = dc / dp;
                    if (r > 0.20f && r < 0.97f) {
                        const float omega = fminf(r / (1.0f - r), omega_cap);
                        a.lambda[h.slot] = fminf(h.upper, fmaxf(h.lower, a.lambda[h.slot] + omega * dc));
                        a.s.prev_delta[h.slot] = 0.0f;
                        fired = true;
                        continue;
                    }
                }
                a.s.prev_delta[h.slot] = dc;
            }
        } else if (axes == 3) {
            const uint32_t s0 = h.slot, s1 = a.Axis(h, 1), s2 = a.Axis(h, 2);
            const Vec3 dc = Load3(h.product);
            if (!allow || outer == 0) {
                a.s.prev_delta[s0] = allow ? dc.x : 0.0f;
                a.s.prev_delta[s1] = allow ? dc.y : 0.0f;
                a.s.prev_delta[s2] = allow ? dc.z : 0.0f;
            } else {
                const Vec3 dp{a.s.prev_delta[s0], a.s.prev_delta[s1], a.s.prev_delta[s2]};
                const float np2 = dp.Dot(dp), nc2 = dc.Dot(dc), dot_dp = dc.Dot(dp);
                if (np2 > 0.0f && dot_dp > 0.0f && nc2 < np2 && dot_dp * dot_dp > 0.85f * nc2 * np2) {
                    const float r = dot_dp / np2;
                    if (r > 0.20f && r < 0.97f) {
                        const float omega = fminf(r / (1.0f - r), omega_cap);
                        Vec3 ext{fmaxf(0.0f, a.lambda[s0] + omega * dc.x),
                                 a.lambda[s1] + omega * dc.y,
                                 a.lambda[s2] + omega * dc.z};
                        const auto t = Group::kHasPoints
                            ? EvaluateTangentD(ext, h.penalty, {}, ext.x, h.mu, h.secondary)
                            : EvaluateTangentFast(ext, h.penalty, {}, ext.x, h.mu, h.secondary);
                        a.lambda[s0] = ext.x;
                        a.lambda[s1] = t.impulse.y;
                        a.lambda[s2] = t.impulse.z;
                        a.s.prev_delta[s0] = a.s.prev_delta[s1] = a.s.prev_delta[s2] = 0.0f;
                        fired = true;
                        continue;
                    }
                }
                a.s.prev_delta[s0] = dc.x;
                a.s.prev_delta[s1] = dc.y;
                a.s.prev_delta[s2] = dc.z;
            }
        }
    }
    return g.Max(float(fired)) > 0.0f;
}

template<class Group>
__device__ __noinline__ void Iterate(const System& a, const Group& g) {
    Initialize(a, g);
    const uint32_t budget = a.position
        ? a.p.position_iterations
        : nkops::ResolveVelIters(a.step_control_block, a.p.iterations);
    const float tolerance = a.p.velocity_tolerance;
    const float threshold = tolerance > 0 ? tolerance * 0.9f : 0;
    bool rebuild = true, linearize = false, extrap_last = false;
    float floor_target = threshold;
    float target = threshold;
    float prev_largest = FLT_MAX;
    float omega_cap = 6.0f;
    for (uint32_t outer = 0; outer < budget; ++outer) {
        uint32_t newton = 0, evaluations = 0, factorizations = 0;
        double initial = 0;
        float start = 0, primal = 0, prev_primal = FLT_MAX, last_step = 1.0f;
        if (outer + 14 >= budget) target = floor_target;
        const bool allow_inexact = (outer + 14 < budget) && ((outer == 0) || (target > floor_target));
        const uint32_t max_newton = (outer + 4 >= budget) ? 24u : 12u;
        for (;;) {
            if constexpr (Group::kHasElements) {
                if (linearize) for (uint32_t i = g.rank; i < g.Elements(); i += g.size)
                    LinearizeElement(a, g.env, i, false);
            }
            linearize = false;
            bool changed = false;
            for (uint32_t i = g.size - 1 - g.rank; i < g.heads; i += g.size)
                changed |= Evaluate(a, a.s.heads[g.head_ids[i]], !outer || newton);
            if (g.dense) rebuild |= g.Max(changed) > 0;
            else g.Sync();
            primal = Gradient(a, g);
            if (!newton) start = primal;
            if (primal <= target || (allow_inexact && newton && primal < 0.10f * start) ||
                newton == max_newton ||
                (newton >= 2 && last_step < 1.e-3f && primal < 1.e-3f && primal >= 0.99f * prev_primal))
                break;
            prev_primal = primal;
            if (rebuild) factorizations += g.dense;
            const float goal = allow_inexact ? fmaxf(target, 0.08f * start) : target;
            const double slope = Direction(a, g, rebuild, initial, primal, goal, newton, allow_inexact);
            rebuild = false;
            ++newton;
            if (!(slope > 0 && isfinite(slope))) {
                if (!g.rank) a.Fail(g.env, ~0u, nk::BlockSolveFailure::InvalidDirection);
                break;
            }
            last_step = Move(a, g, slope, evaluations);
            if (!(last_step > 0.0f)) break;
            linearize = true;
        }
        bool projected = false;
        Vec3 local{};
        for (uint32_t i = g.rank; i < g.heads; i += g.size) {
            auto& h = a.s.heads[g.head_ids[i]];
            const auto error = Advance(a, h, projected);
            local.x = fmaxf(local.x, error.x);
            local.y = fmaxf(local.y, error.y);
            local.z = fmaxf(local.z, error.z);
        }
        Vec3 row{g.Max(local.x), g.Max(local.y), g.Max(local.z)};
        const bool any_proj = !a.position && g.Max(projected) > 0;
        float dual_err = MaxAbs(row);
        const bool need_grad = any_proj && (Group::kHasElements || dual_err <= tolerance || outer + 1 == budget || outer < a.p.trace_sweeps);
        float momentum = need_grad ? Gradient(a, g) : primal;
        float largest = fmaxf(dual_err, momentum);
        if (dual_err <= tolerance && g.dense + g.Points() > 1 && momentum > 0) {
            const bool nonlinear = momentum > tolerance;
            if ((!nonlinear && outer + 1 < budget) ||
                (nonlinear && Group::kHasElements && g.Elements() && momentum <= ImpulseResolution(a, g))) {
                row = RefineMomentum(a, g, nonlinear, evaluations);
                momentum = Gradient(a, g);
                dual_err = MaxAbs(row);
                largest = fmaxf(dual_err, momentum);
                rebuild |= nonlinear;
            }
        }
        const bool done = largest <= tolerance || outer + 1 == budget;
        if constexpr (Group::kHasStress) {
            if (done && !a.position && a.p.material_cells_per_env) {
                float stress = 0;
                for (uint32_t i = g.rank; i < g.heads; i += g.size) {
                    const auto& h = a.s.heads[g.head_ids[i]];
                    if (h.axes == kAxes) stress = fmaxf(stress, CheckLaw(a, h).z);
                }
                const auto defect = g.Max(stress);
                if (!g.rank) a.s.env[g.env].stress_error = defect;
            }
        }
        if (!g.rank && a.position && done) {
            a.s.env[g.env].position_steps = outer + 1;
            a.s.env[g.env].position_error = largest;
        }
        if (!g.rank && !a.position) {
            const float error[4] = {row.x, row.y, row.z, momentum};
            if (outer < a.p.trace_sweeps) {
                const size_t index = size_t{g.env} * a.p.trace_sweeps + outer;
                for (uint32_t k = 0; k < kResidualClasses; ++k)
                    a.trace[index * kResidualClasses + k] = error[k];
                a.work[index * kSolverWorkWords] = newton;
                a.work[index * kSolverWorkWords + 1] = evaluations;
                a.work[index * kSolverWorkWords + 2] = factorizations;
            }
            if (done) {
                a.sweeps[g.env] = outer + 1;
                for (uint32_t k = 0; k < kResidualClasses; ++k)
                    a.residual[g.env * kResidualClasses + k] = error[k];
            }
        }
        if (done) break;
        const bool overshot = extrap_last && largest > prev_largest;
        if (overshot) omega_cap = fmaxf(0.5f, 0.5f * omega_cap);
        else if (extrap_last && largest < 0.75f * prev_largest) omega_cap = fminf(6.0f, 1.5f * omega_cap);
        prev_largest = largest;
        extrap_last = !a.position &&
            ExtrapolateDual(a, g, outer, !overshot && (outer + 2 < budget) && (dual_err > tolerance || any_proj), omega_cap);
        if (newton == 0 && primal > 0.0f) {
            floor_target = fmaxf(1.e-3f * threshold, fminf(floor_target, 0.25f * primal));
            target = floor_target;
        } else {
            target = fmaxf(floor_target, 0.25f * largest);
        }
    }
}


}  // namespace
}  // namespace nuka::phi::pal
