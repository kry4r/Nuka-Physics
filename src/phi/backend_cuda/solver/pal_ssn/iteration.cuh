#pragma once

#include "phi/backend_cuda/solver/pal_ssn/dense.cuh"
#include "phi/backend_cuda/solver/pal_ssn/elements.cuh"

namespace nuka::phi::pal {
namespace {
template<class Group>
__device__ __noinline__ void Initialize(const System& a, const Group& g) {
    for (uint32_t i = g.rank; i < g.Elements(); i += g.size) LinearizeElement(a, g.env, i, true);
    if (!a.position) for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps())
        FactorWarp(a, g.env, g.dense_ids[w], true);
    g.Sync();
    for (uint32_t i = g.rank; i < g.Points(); i += g.size) PointDiagonal(a, g.env, g.point_ids[i], true);
    g.Sync();
    for (uint32_t i = g.rank; i < g.heads; i += g.size) InitializeHead(a, a.s.heads[g.head_ids[i]]);
    g.Sync();
}

template<class Group>
__device__ __noinline__ float Gradient(const System& a, const Group& g) {
    float defect = 0;
    for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
        const uint32_t id = g.point_ids[i];
        auto& x = a.PointAt(id);
        x.force = PointGather(a, g.env, id, true, false);
        const auto vertex = a.Vertex(id);
        const float ratio = !a.position && vertex != ~0u ?
            a.p.dt / a.vertices.effective_step[a.vertices.Slot(g.env, vertex)] : 1;
        defect = Finite(x.force) ? fmaxf(defect, MaxAbs(x.force) * (ratio / x.mass)) : FLT_MAX;
    }
    for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
        const uint32_t id = g.dense_ids[w];
        const auto& b = a.s.dense[id];
        const auto end = ActiveTerms(a, a.p.total_particle_count + id, true);
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize)
            b.x[i].force = DenseGather(a, id, i, true, false, end);
        __syncwarp();
        SolveWarp(b, true);
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize)
            defect = isfinite(b.x[i].z) ? fmaxf(defect, fabsf(b.x[i].z)) : FLT_MAX;
    }
    return g.Max(defect);
}

template<class Group>
__device__ __noinline__ double StartDirection(const System& a, const Group& g, bool changed) {
    double sum = 0;
    for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
        const uint32_t id = g.point_ids[i];
        auto& x = a.PointAt(id);
        PointDiagonal(a, g.env, id, false);
        x.r = x.force;
        x.step = {};
        x.z = x.d = x.inverse.Multiply(x.r);
        sum += Dot(x.r, x.z);
    }
    for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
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
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
            b.x[i].r = b.x[i].force;
            b.x[i].step = 0;
        }
        __syncwarp();
        SolveWarp(b, false, a.s.offsets[a.p.total_particle_count + id] == a.s.end[a.p.total_particle_count + id]);
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
            auto& x = b.x[i];
            x.d = x.z;
            sum += double(x.r) * x.z;
        }
    }
    return g.Reduce(sum);
}

template<class Group>
__device__ __noinline__ double Product(const System& a, const Group& g, bool truth) {
    for (uint32_t i = g.rank; i < g.heads; i += g.size)
        RowProduct(a, a.s.heads[g.head_ids[i]], truth ? Vector::Step : Vector::Search);
    for (uint32_t i = g.rank; i < g.Elements(); i += g.size) ElementProduct(a, g.env, i, truth);
    g.Sync();
    double sum = 0;
    for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
        const uint32_t id = g.point_ids[i];
        auto& x = a.PointAt(id);
        x.q = PointGather(a, g.env, id, false, truth);
        sum += Dot(x.d, x.q);
    }
    for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
        const uint32_t id = g.dense_ids[w];
        const auto& b = a.s.dense[id];
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
            auto& x = b.x[i];
            x.q = DenseGather(a, id, i, false, truth, a.s.end[a.p.total_particle_count + id]);
            sum += double(x.d) * x.q;
        }
    }
    return g.Reduce(sum);
}

template<class Group>
__device__ __noinline__ double UpdateResidual(const System& a, const Group& g, float alpha, bool truth) {
    double sum = 0;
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
    for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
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
        SolveWarp(b, false, a.s.offsets[a.p.total_particle_count + id] == a.s.end[a.p.total_particle_count + id]);
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize)
            sum += double(b.x[i].r) * b.x[i].z;
    }
    return g.Reduce(sum);
}

template<class Group>
__device__ __noinline__ double Direction(const System& a, const Group& g, bool changed, double& initial) {
    double gamma = StartDirection(a, g, changed);
    if (!(gamma > 0 && isfinite(gamma))) return 0;
    if (initial == 0) initial = gamma;
    const double tolerance = gamma * fmax(1.e-10, fmin(0.0625, sqrt(gamma / initial)));
    const bool exact = g.dense + g.Points() == 1;
    for (uint32_t iter = 0; iter < 128; ++iter) {
        if (exact) {
            for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
                auto& x = a.PointAt(g.point_ids[i]);
                x.step = x.d;
            }
            for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
                const auto& b = a.s.dense[g.dense_ids[w]];
                for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) b.x[i].step = b.x[i].d;
            }
            g.Sync();
            return gamma;
        }
        const double curvature = Product(a, g, false);
        if (!(curvature > 0 && isfinite(curvature))) return 0;
        double next = UpdateResidual(a, g, float(gamma / curvature), false);
        const bool refresh = (iter + 1) % 32 == 0;
        if (refresh) {
            Product(a, g, true);
            next = UpdateResidual(a, g, 0, true);
        }
        if (next <= tolerance) break;
        const float beta = refresh ? 0 : float(next / gamma);
        for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
            auto& x = a.PointAt(g.point_ids[i]);
            x.d = x.z + x.d * beta;
        }
        for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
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
    for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
        const auto& x = a.PointAt(g.point_ids[i]);
        slope += Dot(x.force, x.step);
    }
    for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
        const auto& b = a.s.dense[g.dense_ids[w]];
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize)
            slope += double(b.x[i].force) * b.x[i].step;
    }
    return g.Reduce(slope);
}

template<class Group>
__device__ __noinline__ double Energy(const System& a, const Group& g, float step, bool frozen) {
    double value = 0;
    for (uint32_t i = g.rank; i < g.heads; i += g.size) {
        auto& h = a.s.heads[g.head_ids[i]];
        if (frozen) {
            if (step == 1) Forward(a, h, Vector::Step, h.product);
            for (uint32_t k = 0; k < a.Axes(h); ++k) value -= double(h.product[k]) * h.impulse[k] * step;
        } else value += RowChange(a, h, step);
    }
    for (uint32_t i = g.rank; i < g.Elements(); i += g.size)
        value += ElementChange(a, g.env, i, step);
    for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
        const auto& x = a.PointAt(g.point_ids[i]);
        value += double(x.mass) * step * (Dot(x.step, x.u - x.free) + Dot(x.step, x.tail) + 0.5 * step * Dot(x.step, x.step));
    }
    for (uint32_t w = g.Warp(); w < g.dense; w += g.Warps()) {
        const auto& b = a.s.dense[g.dense_ids[w]];
        for (uint32_t i = g.Lane(); i < b.dimension; i += warpSize) {
            double term = 0;
            for (uint32_t j = 0; j < b.dimension; ++j)
                term += b.mass[i * b.dimension + j] * (double(b.x[j].u) - b.x[j].free + b.x[j].tail + 0.5 * step * b.x[j].step);
            value += term * step * b.x[i].step;
        }
    }
    return g.Reduce(value);
}

template<class Group>
__device__ __noinline__ bool Move(const System& a, const Group& g, double slope, uint32_t& evaluations,
                                  bool frozen = false) {
    float step = 1;
    double change = 0;
    for (uint32_t trial = 0; ; ++trial) {
        ++evaluations;
        change = Energy(a, g, step, frozen);
        if (isfinite(change) && change <= -1.e-4 * step * slope) break;
        if (trial == kVertexStepHalvings) return false;
        step *= 0.5f;
    }
    bool moved = false;
    for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
        const uint32_t id = g.point_ids[i];
        auto& x = a.PointAt(id);
        const Vec3 move = x.tail + x.step * step;
        const Vec3 next = x.u + move;
        x.tail = move - (next - x.u);
        moved |= MaxAbs(move) > 0;
        const auto v = a.Vertex(id);
        if (!a.position && a.vertices.solver_audit && v != ~0u)
            RecordVertexDescentAudit(a.vertices, g.env, v, x.force / a.p.dt, x.step, x.u, next,
                                     step, float(change), uint32_t(-ilogbf(step)), true, true);
        x.u = next;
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
    return g.Max(moved) > 0;
}

// A single impulse ulp can exceed the velocity tolerance on light coordinates.
template<class Group>
__device__ __noinline__ float ImpulseResolution(const System& a, const Group& g) {
    float resolution = 0;
    for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
        const auto id = g.point_ids[i], owner = a.OwnerId(id);
        float total = 0;
        for (uint32_t j = a.s.offsets[owner]; j < a.s.offsets[owner + 1]; ++j) {
            if (!(a.s.live[j] & kForce)) continue;
            const auto& t = a.s.terms[a.s.reverse[j]];
            const auto& h = a.s.heads[t.head];
            total += MaxAbs(PointTranspose(t, a.Axes(h), h.impulse));
        }
        resolution = fmaxf(resolution, FLT_EPSILON * total / a.PointAt(id).mass);
    }
    return g.Max(resolution);
}

template<class Group>
__device__ __noinline__ Vec3 CheckState(const System& a, const Group& g) {
    Vec3 local{};
    for (uint32_t i = g.rank; i < g.heads; i += g.size) {
        auto& h = a.s.heads[g.head_ids[i]];
        Forward(a, h, Vector::State, h.residual);
        const auto error = CheckLaw(a, h);
        local.x = fmaxf(local.x, error.x);
        local.y = fmaxf(local.y, error.y);
        local.z = fmaxf(local.z, error.z);
    }
    return {g.Max(local.x), g.Max(local.y), g.Max(local.z)};
}

// Freeze representable impulses to refine momentum, then recheck their unlagged laws.
template<class Group>
__device__ __noinline__ Vec3 RefineMomentum(const System& a, const Group& g, bool nonlinear, uint32_t& evaluations) {
    if (nonlinear) {
        for (uint32_t i = g.rank; i < g.heads; i += g.size) {
            auto& h = a.s.heads[g.head_ids[i]];
            h.curved = false;
            Mark(a, h);
        }
        g.Sync();
        double initial = 0;
        const double slope = Direction(a, g, true, initial);
        if (slope > 0 && isfinite(slope) && Move(a, g, slope, evaluations, true)) {
            for (uint32_t i = g.rank; i < g.Elements(); i += g.size) LinearizeElement(a, g.env, i, false);
            g.Sync();
        }
        return CheckState(a, g);
    }
    for (uint32_t i = g.rank; i < g.Points(); i += g.size) {
        const auto id = g.point_ids[i], v = a.Vertex(id);
        if (!a.position && v != ~0u && a.vertices.offsets[v + 1] != a.vertices.offsets[v]) continue;
        auto& x = a.PointAt(id);
        x.u += x.tail + x.force / x.mass;
        x.tail = {};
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
__device__ __noinline__ void Iterate(const System& a, const Group& g) {
    Initialize(a, g);
    const uint32_t budget = a.position ? a.p.position_iterations : a.p.iterations;
    const float tolerance = a.p.velocity_tolerance;
    const float threshold = tolerance > 0 ? tolerance * 0.9f : 0;
    bool rebuild = true, linearize = false;
    float target = threshold;
    for (uint32_t outer = 0; outer < budget; ++outer) {
        uint32_t newton = 0, evaluations = 0, factorizations = 0;
        double initial = 0;
        float start = 0, primal = 0;
        for (;;) {
            bool changed = false;
            for (uint32_t i = g.rank; i < g.heads; i += g.size)
                changed |= Evaluate(a, a.s.heads[g.head_ids[i]], !outer || newton);
            if (linearize) for (uint32_t i = g.rank; i < g.Elements(); i += g.size)
                LinearizeElement(a, g.env, i, false);
            linearize = false;
            if (g.dense) rebuild |= g.Max(changed) > 0;
            else g.Sync();
            primal = Gradient(a, g);
            if (!newton) start = primal;
            if (primal <= target || (newton && primal < 0.10f * start) || newton == 12) break;
            if (rebuild) factorizations += g.dense;
            const double slope = Direction(a, g, rebuild, initial);
            rebuild = false;
            ++newton;
            if (!(slope > 0 && isfinite(slope))) {
                if (!g.rank) a.Fail(g.env, ~0u, nk::BlockSolveFailure::InvalidDirection);
                break;
            }
            if (!Move(a, g, slope, evaluations)) break;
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
        float momentum = !a.position && g.Max(projected) > 0 ? Gradient(a, g) : primal;
        float largest = fmaxf(MaxAbs(row), momentum);
        if (MaxAbs(row) <= tolerance && g.dense + g.Points() > 1 && momentum > 0 &&
            outer + 1 < budget) {
            const bool nonlinear = momentum > tolerance;
            if (!nonlinear || (g.Elements() && momentum <= ImpulseResolution(a, g))) {
                row = RefineMomentum(a, g, nonlinear, evaluations);
                momentum = Gradient(a, g);
                largest = fmaxf(MaxAbs(row), momentum);
                rebuild |= nonlinear;
            }
        }
        const bool done = largest <= tolerance || outer + 1 == budget;
        if (done && !a.position && a.p.material_cells_per_env) {
            float stress = 0;
            for (uint32_t i = g.rank; i < g.heads; i += g.size) {
                const auto& h = a.s.heads[g.head_ids[i]];
                if (h.axes == kAxes) stress = fmaxf(stress, CheckLaw(a, h).z);
            }
            const auto defect = g.Max(stress);
            if (!g.rank) a.s.env[g.env].stress_error = defect;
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
        target = fmaxf(threshold, 0.25f * largest);
    }
}


}  // namespace
}  // namespace nuka::phi::pal
