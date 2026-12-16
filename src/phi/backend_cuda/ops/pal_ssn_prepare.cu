#include <cub/block/block_scan.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/ops/pal_ssn_system.cuh"
#include "phi/backend_cuda/ops/word_spans.cuh"

namespace nuka::phi::pal {
namespace {
struct ActiveHead {
    const NkRow* rows;
    const uint32_t* extent;
    uint32_t stride, contacts;
    __device__ bool operator()(uint32_t slot) const {
        if (slot % stride < contacts && slot % stride >= ContactRowBound(extent, slot / stride, contacts))
            return false;
        return (rows[slot].flags & (flags::kActive | flags::kBlockTangent)) == flags::kActive;
    }
};

using Scan = cub::BlockScan<uint32_t, kThreads>;

__device__ uint32_t LowerBound(const uint32_t* slots, uint32_t count, uint32_t target) {
    uint32_t first = 0;
    while (first < count) {
        const uint32_t mid = first + (count - first) / 2;
        if (slots[mid] < target) first = mid + 1;
        else count = mid;
    }
    return first;
}

__device__ uint32_t Owner(const Params& p, uint32_t kind, uint32_t index) {
    if (kind == kNkSideParticle) return index;
    if (kind == kNkSideRigid) return p.total_particle_count + index;
    if (kind == kNkSideArtic) return p.total_particle_count + p.total_body_count + index;
    if (kind == kNkSideGrid) return p.total_particle_count + p.total_body_count + p.articulation_count + index;
    return ~0u;
}

__device__ uint32_t TermOwner(const Params& p, PointMassView points, const NkRowSide& side, uint32_t j) {
    if (side.kind != kNkSidePointEndpoint) return Owner(p, side.kind, side.index);
    const auto& term = points.terms[points.ranges[side.index].first + j];
    return Owner(p, term.kind, term.index);
}

template<class Visitor>
__device__ uint32_t Visit(const Params& p, PointMassView points, const NkRow& row, Visitor visitor) {
    uint32_t n = 0;
    for (uint32_t side = 0; side < 2; ++side) {
        const auto& end = side ? row.b : row.a;
        for (uint32_t i = 0; i < points.Count(end); ++i) {
            uint32_t owner = TermOwner(p, points, end, i);
            if (owner == ~0u) continue;
            if (i && TermOwner(p, points, end, i - 1) == owner) continue;
            bool seen = false;
            if (side) for (uint32_t j = 0; j < points.Count(row.a); ++j)
                seen |= TermOwner(p, points, row.a, j) == owner;
            if (!seen) visitor(owner, n++);
        }
    }
    return n;
}

__global__ void CountTerms(const __grid_constant__ System a, PointMassView points) {
    __shared__ Scan::TempStorage storage;
    const auto& s = a.s;
    const uint32_t env = blockIdx.x;
    const uint32_t first = LowerBound(s.active_rows, *s.active_count, env * a.p.rows_per_env);
    const uint32_t end = LowerBound(s.active_rows, *s.active_count, (env + 1) * a.p.rows_per_env);
    uint32_t total = 0;
    for (uint32_t i = first; i < end; i += kThreads) {
        const uint32_t id = i + threadIdx.x;
        uint32_t count = 0, offset, sum;
        if (id < end) {
            const uint32_t slot = s.active_rows[id];
            count = Visit(a.p, points, a.rows[slot], [&](uint32_t owner, uint32_t) {
                if (owner < s.blocks) atomicInc(s.counts + owner, UINT_MAX);
                else a.Fail(env, owner, nk::BlockSolveFailure::InvalidRow, slot);
            });
        }
        Scan(storage).ExclusiveSum(count, offset, sum);
        __syncthreads();
        if (id < end) {
            Head& h = s.heads[id];
            h.slot = s.active_rows[id];
            h.first = uint32_t(env * a.p.incidence_per_env) + total + offset;
            h.end = h.first + count;
            const uint32_t mask = a.rows[h.slot].flags;
            h.axes = mask & flags::kMaterialBlock ? kAxes : mask & flags::kBlockNormal ? 3 : 1;
            h.position = false;
            s.head_ids[id] = id;
            if (a.Axis(h, h.axes - 1) >= (env + 1) * a.p.rows_per_env)
                a.Fail(env, ~0u, nk::BlockSolveFailure::InvalidRow, h.slot);
        }
        total += sum;
    }
    if (!threadIdx.x) {
        s.env[env] = {first, end - first};
        if (total > a.p.incidence_per_env) a.Fail(env, ~0u, nk::BlockSolveFailure::InvalidRow);
    }
}

__global__ void FillTerms(const __grid_constant__ System a, PointMassView points) {
    const auto& s = a.s;
    if (s.offsets[s.blocks] > a.p.incidence_per_env * a.p.env_count) return;
    for (uint32_t id = blockIdx.x * blockDim.x + threadIdx.x; id < *s.active_count; id += gridDim.x * blockDim.x) {
        const auto& h = s.heads[id];
        const auto& row = a.rows[h.slot];
        if (a.status[h.slot / a.p.rows_per_env] & kEnvStatusSolverFailure) continue;
        Visit(a.p, points, row, [&](uint32_t owner, uint32_t local) {
            const uint32_t index = h.first + local;
            const uint32_t at = s.offsets[owner] + atomicInc(s.cursor + owner, UINT_MAX);
            s.reverse[at] = index;
            Term term{};
            term.owner = owner;
            term.head = id;
            if (!a.IsDense(owner)) {
                for (uint32_t side = 0; side < 2; ++side) {
                    const auto& end = side ? row.b : row.a;
                    for (uint32_t j = 0; j < points.Count(end); ++j) {
                        if (TermOwner(a.p, points, end, j) != owner) continue;
                        for (uint32_t k = 0; k < (h.axes == 3 ? 3 : 1); ++k) {
                            const auto& axis = a.rows[a.Axis(h, k)];
                            term.j[k] += points.At(side ? axis.b : axis.a, j).jacobian;
                        }
                    }
                }
            }
            s.terms[index] = term;
        });
    }
}

// Sorting by forward term restores the canonical head order after integer reservations.
__device__ void Sift(uint32_t* array, uint32_t root, uint32_t count) {
    const uint32_t value = array[root];
    for (uint32_t child = 2 * root + 1; child < count; child = 2 * root + 1) {
        if (child + 1 < count && array[child] < array[child + 1]) ++child;
        if (array[child] <= value) break;
        array[root] = array[child];
        root = child;
    }
    array[root] = value;
}

// A warp sorts two registers per lane when all owners are dense blocks.
__device__ void SortWarp(uint32_t* indices, uint32_t n, uint32_t lane) {
    uint32_t low = lane < n ? indices[lane] : UINT_MAX;
    uint32_t high = lane + 32 < n ? indices[lane + 32] : UINT_MAX;
#pragma unroll
    for (uint32_t width = 2; width <= 32; width *= 2) {
#pragma unroll
        for (uint32_t offset = width / 2; offset; offset /= 2) {
            const auto a = __shfl_xor_sync(~0u, low, offset);
            const auto b = __shfl_xor_sync(~0u, high, offset);
            const bool ascending = ((lane & width) == 0) == ((lane & offset) == 0);
            low = ascending ? min(low, a) : max(low, a);
            high = ascending != (width == 32) ? min(high, b) : max(high, b);
        }
    }
    if (n > 32) {
        const uint32_t a = low;
        low = min(a, high);
        high = max(a, high);
#pragma unroll
        for (uint32_t offset = 16; offset; offset /= 2) {
            const auto x = __shfl_xor_sync(~0u, low, offset);
            const auto y = __shfl_xor_sync(~0u, high, offset);
            low = lane & offset ? max(low, x) : min(low, x);
            high = lane & offset ? max(high, y) : min(high, y);
        }
    }
    if (lane < n) indices[lane] = low;
    if (lane + 32 < n) indices[lane + 32] = high;
}

template<uint32_t lanes>
__global__ void Canonicalize(const __grid_constant__ System a) {
    const auto& s = a.s;
    if (s.offsets[s.blocks] > a.p.incidence_per_env * a.p.env_count) return;
    const uint32_t lane = threadIdx.x % lanes;
    for (uint32_t owner = (blockIdx.x * blockDim.x + threadIdx.x) / lanes; owner < s.blocks;
         owner += blockDim.x * gridDim.x / lanes) {
        const uint32_t n = s.cursor[owner], first = s.offsets[owner];
        auto* indices = s.reverse + first;
        if (lanes == 32 && n <= 64) SortWarp(indices, n, lane);
        else if (!lane) {
            for (uint32_t i = n / 2; i; --i) Sift(indices, i - 1, n);
            for (uint32_t i = n; i > 1; --i) {
                const auto top = indices[0];
                indices[0] = indices[i - 1];
                indices[i - 1] = top;
                Sift(indices, 0, i - 1);
            }
        }
        if (lanes == 32) __syncwarp();
        for (uint32_t i = lane; i < n; i += lanes) {
            auto& t = s.terms[indices[i]];
            t.reverse = first + i;
            s.incidence[first + i] = s.heads[t.head].slot;
        }
    }
}

__global__ void InitializePoints(const __grid_constant__ System a, PointMassView points) {
    const auto& p = a.p;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < a.PointCount(); i += blockDim.x * gridDim.x) {
        auto& x = a.s.points[i];
        const bool grid = i >= p.total_particle_count;
        const uint32_t index = grid ? i - p.total_particle_count : i;
        const uint32_t stride = (grid ? p.total_grid_count : p.total_particle_count) / p.env_count;
        const uint32_t env = index / stride;
        const uint32_t kind = grid ? kNkSideGrid : kNkSideParticle;
        const float inv = points.InverseMass(kind)[index];
        const uint32_t vertex = a.Vertex(i);
        x.u = x.free = points.Velocity(kind)[index];
        x.mass = inv > 0 && (grid || index % stride >= p.grid_particles_per_env) ? 1 / inv : 0;
        if (vertex != ~0u) {
            const uint32_t slot = a.vertices.Slot(env, vertex);
            x.free = a.vertices.free_rate[slot];
            x.mass = a.vertices.inertia[slot] * p.dt * p.dt;
        }
        x.d = x.step = x.tail = {};
        if (!Finite(x.u) || !Finite(x.free) || !(inv >= 0 && inv <= FLT_MAX && x.mass >= 0 && x.mass <= FLT_MAX))
            a.Fail(env, a.OwnerId(i), nk::BlockSolveFailure::InvalidMass);
    }
}

__global__ void InitializeDense(const __grid_constant__ System a, ArticulationDeviceState state, DataView data) {
    const auto& p = a.p;
    const auto& s = a.s;
    const uint32_t i = blockIdx.x, lane = threadIdx.x;
    const bool rigid = i < p.total_body_count;
    const uint32_t index = rigid ? i : i - p.total_body_count;
    const uint32_t stride = rigid ? kRigid : p.max_dof;
    const size_t offset = rigid ? size_t{i} * stride : size_t{p.total_body_count} * kRigid + size_t{index} * stride;
    const size_t start = rigid ? size_t{i} * stride * stride :
        size_t{p.total_body_count} * kRigid * kRigid + size_t{index} * stride * stride;
    Dense b{0, s.coordinates + offset, s.mass + start, s.factor + start, s.inertia + start, false};
    __shared__ uint32_t roots[kMaxArticulationDof];
    __shared__ uint32_t dimension;
    if (rigid) {
        if (lane) return;
        const float inv = data.body_inv_mass[i];
        SymmetricMat3 inertia{};
        if (!(inv >= 0 && inv <= FLT_MAX) || (inv && !vbd::Invert(data.body_world_inv_inertia[i], 0, &inertia))) {
            a.Fail(i / (p.total_body_count / p.env_count), p.total_particle_count + i, nk::BlockSolveFailure::InvalidMass);
            s.dense[i] = b;
            return;
        }
        b.dimension = inv > 0 ? kRigid : 0;
        Vec3 linear = data.body_linear_velocity[i], angular = data.body_angular_velocity[i];
        for (uint32_t j = 0; j < kRigid; ++j) {
            b.x[j].root = j;
            b.x[j].tail = 0;
            b.x[j].u = b.x[j].free = j < 3 ? (&linear.x)[j] : (&angular.x)[j - 3];
            for (uint32_t k = 0; k < kRigid; ++k) {
                const Vec3 axis{float(k == 3), float(k == 4), float(k == 5)};
                const auto col = inertia.Multiply(axis);
                b.mass[j * kRigid + k] = j < 3 ? (k == j && inv ? 1 / inv : 0) : (&col.x)[j - 3];
            }
        }
        s.dense[i] = b;
        return;
    }
    const size_t base = size_t{index} * stride;
    if (lane < stride) {
        uint32_t link, component;
        const bool exists = ArticulationDofLocation(state, index, lane, &link, &component);
        data.qdot_flat[base + lane] = exists ? DofVelocity(state, link, component) : 0;
        roots[lane] = exists && (!p.mimic_couplings || data.mimic_root_dof[base + lane] == lane) ? lane : ~0u;
    }
    __syncthreads();
    if (!lane) {
        dimension = 0;
        for (uint32_t j = 0; j < stride; ++j)
            if (roots[j] != ~0u) roots[dimension++] = j;
        b.dimension = dimension;
        s.dense[i] = b;
    }
    __syncthreads();
    if (lane < dimension) {
        b.x[lane].root = roots[lane];
        b.x[lane].tail = 0;
        b.x[lane].u = b.x[lane].free = data.qdot_flat[base + roots[lane]];
        const float* m = (p.mimic_couplings ? data.m_reduced : data.m) + base * stride;
        for (uint32_t j = 0; j < dimension; ++j)
            b.mass[lane * dimension + j] = m[roots[lane] * stride + roots[j]];
    }
}

__device__ bool Incident(const BlockScratch& s, uint32_t owner) {
    for (uint32_t i = s.offsets[owner]; i < s.offsets[owner + 1]; ++i)
        if (s.heads[s.terms[s.reverse[i]].head].position) return true;
    return false;
}

__global__ void CompactOwners(const __grid_constant__ System a) {
    __shared__ Scan::TempStorage storage;
    const uint32_t env = blockIdx.x;
    const auto& p = a.p;
    const auto& s = a.s;
    auto& e = s.env[env];
    if (a.status[env] & kEnvStatusSolverFailure) return;
    if (a.position && !e.pushes) return;
    const uint32_t np = p.total_particle_count / p.env_count, ng = p.total_grid_count / p.env_count;
    const uint32_t nb = p.total_body_count / p.env_count, na = p.articulation_count / p.env_count;
    for (uint32_t kind = 0; kind < 3; ++kind) {
        const uint32_t count = kind == 0 ? np + ng : kind == 1 ? nb + na : a.position ? e.heads : 0;
        auto* ids = kind == 0 ? s.point_ids + env * count : kind == 1 ? s.dense_ids + env * count : s.head_ids + e.first;
        uint32_t total = 0;
        for (uint32_t i = 0; i < count; i += kThreads) {
            const uint32_t j = i + threadIdx.x;
            uint32_t id = 0, sum, prefix;
            bool keep = false;
            if (j < count && kind == 0) {
                id = j < np ? env * np + j : p.total_particle_count + env * ng + j - np;
                auto& x = s.points[id];
                const uint32_t owner = a.OwnerId(id);
                keep = x.mass > 0 && (a.position ? Incident(s, owner) : s.counts[owner] || a.Vertex(id) != ~0u);
                if (a.position) x.free = x.u = x.tail = {};
            } else if (j < count && kind == 1) {
                id = j < nb ? env * nb + j : p.total_body_count + env * na + j - nb;
                auto& b = s.dense[id];
                const uint32_t owner = p.total_particle_count + id;
                keep = b.dimension && (a.position ? Incident(s, owner) : s.counts[owner] != 0);
                if (a.position) {
                    for (uint32_t k = 0; k < b.dimension; ++k) b.x[k].u = b.x[k].free = b.x[k].tail = 0;
                    b.reuse = false;
                }
            } else if (j < count) {
                id = e.first + j;
                keep = s.heads[id].position;
            }
            Scan(storage).ExclusiveSum(uint32_t(keep), prefix, sum);
            __syncthreads();
            if (keep) ids[total + prefix] = id;
            total += sum;
        }
        if (!threadIdx.x) {
            if (kind == 0) e.points = total;
            if (kind == 1) e.dense = total;
            if (kind == 2 && a.position) e.position_heads = total;
        }
    }
}

}  // namespace

uint64_t BindScratch(const Params& p, uint32_t* base, BlockScratch* result) {
    const uint64_t dense = uint64_t{p.total_body_count} + p.articulation_count;
    const uint64_t points = uint64_t{p.total_particle_count} + p.total_grid_count;
    const uint64_t rows = uint64_t{p.env_count} * p.rows_per_env;
    if (points + dense >= INT_MAX || rows >= INT_MAX || p.max_dof > kMaxArticulationDof) return 0;
    const auto layout = nk::MakeBlockRowScheduleLayout(points + dense, rows, p.incidence_per_env, p.env_count);
    if (layout.incidence_capacity > UINT32_MAX) return 0;
    BlockScratch s{};
    s.blocks = uint32_t(points + dense);
    s.rows = uint32_t(rows);
    auto at = [&](uint64_t word) { return base ? base + word : nullptr; };
    s.counts = at(layout.CountsWord());
    s.offsets = at(layout.OffsetsWord());
    s.incidence = at(layout.IncidenceWord());
    s.active_rows = at(layout.ActiveRowsWord());
    s.active_count = at(layout.ActiveCountWord());
    s.failure_reasons = at(layout.FailureReasonsWord());
    s.failure_rows = at(layout.FailureRowsWord());
    s.failure_substeps = at(layout.FailureSubstepsWord());
    s.failure_equations = reinterpret_cast<double*>(at(layout.FailureEquationsWord()));
    uint64_t words = layout.Words();
    auto take = [&](auto*& ptr, uint64_t count) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        words = CheckedAlignUp(words, 2);
        ptr = reinterpret_cast<T*>(at(words));
        words = CheckedAdd(words, CheckedProduct({count, sizeof(T) / 4}));
    };
    take(s.penalty, rows);
    take(s.contact_anchors, p.contact_anchors
         ? uint64_t{p.env_count} * p.contact_slots_per_env * nk::kPairDrivenPtsPerSlot * kContactAnchorFloats : 0);
    take(s.row_contact, p.position_iterations ? rows : 0);
    take(s.cursor, s.blocks);
    take(s.reverse, layout.incidence_capacity);
    take(s.live, layout.incidence_capacity);
    take(s.nonzero, dense ? layout.incidence_capacity : 0);
    take(s.effective, layout.incidence_capacity);
    take(s.end, s.blocks);
    take(s.point_ids, points);
    take(s.dense_ids, dense);
    take(s.head_ids, rows);
    take(s.heads, rows);
    take(s.terms, layout.incidence_capacity);
    take(s.env, p.env_count);
    take(s.points, points);
    take(s.dense, dense);
    take(s.coordinates, uint64_t{p.total_body_count} * kRigid + uint64_t{p.articulation_count} * p.max_dof);
    const uint64_t matrices = uint64_t{p.total_body_count} * kRigid * kRigid +
                              uint64_t{p.articulation_count} * p.max_dof * p.max_dof;
    take(s.mass, matrices);
    take(s.factor, matrices);
    take(s.inertia, matrices);
    take(s.elements, uint64_t{p.vertex_blocks.elements} * p.env_count);
    take(s.partial, 2 * std::max<uint64_t>(1, (std::max({points, rows, dense, uint64_t{p.vertex_blocks.elements}}) +
        kThreads - 1) / kThreads));
    size_t select = 0, scan = 0;
    if (cub::DeviceSelect::If(nullptr, select, thrust::counting_iterator<uint32_t>(0), s.active_rows,
            s.active_count, int(rows), ActiveHead{}) != cudaSuccess ||
        cub::DeviceScan::ExclusiveSum(nullptr, scan, s.counts, s.offsets, int(s.blocks + 1)) != cudaSuccess)
        return 0;
    s.scan_bytes = std::max(select, scan);
    words = CheckedAlignUp(words, 64);
    s.scan = at(words);
    if (result) *result = s;
    return CheckedAdd(words, (s.scan_bytes + 3) / 4);
}

Status Prepare(const ModelView& model, const DataView& data, const System& a, cudaStream_t stream) {
    auto s = a.s;
    const auto& p = a.p;
    if (!a.position) {
        WordSpans clear;
        clear.Fill(s.counts, (s.blocks + 1) * sizeof(uint32_t));
        clear.Fill(s.cursor, s.blocks * sizeof(uint32_t));
        if (p.clear_failure_diagnostics) {
            clear.Fill(s.failure_reasons, s.blocks * sizeof(uint32_t));
            clear.Fill(s.failure_rows, s.blocks * sizeof(uint32_t), ~0u);
            clear.Fill(s.failure_substeps, s.blocks * sizeof(uint32_t), ~0u);
            clear.Fill(s.failure_equations, size_t{s.blocks} * nk::kBlockSolveFailureEquationColumnCount * sizeof(double));
        }
        if (p.position_iterations) clear.Fill(data.row_pseudo_lambda, s.rows * sizeof(float));
        if (LaunchWordSpans(clear, stream) != cudaSuccess) return Status::Failed;
        size_t bytes = s.scan_bytes;
        if (cub::DeviceSelect::If(s.scan, bytes, thrust::counting_iterator<uint32_t>(0), s.active_rows,
                s.active_count, int(s.rows), ActiveHead{a.rows, data.contact_row_extent, p.rows_per_env,
                p.contact_rows_per_env}, stream) != cudaSuccess) return Status::Failed;
        LaunchCuda(CountTerms, p.env_count, kThreads, 0, stream, a, PointMasses(data));
        bytes = s.scan_bytes;
        if (cub::DeviceScan::ExclusiveSum(s.scan, bytes, s.counts, s.offsets, int(s.blocks + 1), stream)
                != cudaSuccess) return Status::Failed;
        const auto grid = [](uint32_t n) { return std::max(1u, std::min(1024u, (n + kThreads - 1) / kThreads)); };
        LaunchCuda(FillTerms, grid(s.rows), kThreads, 0, stream, a, PointMasses(data));
        if (!p.total_particle_count && !p.total_grid_count) {
            constexpr uint32_t warps = kThreads / 32;
            const auto blocks = std::min(1024u, (s.blocks + warps - 1) / warps);
            LaunchCuda(Canonicalize<32>, std::max(1u, blocks), kThreads, 0, stream, a);
        } else LaunchCuda(Canonicalize<1>, grid(s.blocks), kThreads, 0, stream, a);
        if (p.total_particle_count || p.total_grid_count)
            LaunchCuda(InitializePoints, grid(p.total_particle_count + p.total_grid_count), kThreads, 0, stream, a, PointMasses(data));
        if (p.total_body_count || p.articulation_count) {
            const auto state = MakeArticulationDeviceState(model, data, p.base_link_count * p.env_count, p.articulation_count);
            LaunchCuda(InitializeDense, p.total_body_count + p.articulation_count, kMaxArticulationDof, 0, stream, a, state, data);
        }
    }
    LaunchCuda(CompactOwners, p.env_count, kThreads, 0, stream, a);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}
}  // namespace nuka::phi::pal
