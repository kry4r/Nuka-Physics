#pragma once
// Benchmark VBD deformation, block-CSR schedule coverage, and multi-system coupling checks.

#include "benchmark_state_trace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <utility>
#include <vector>

#include "core/checked_size.hpp"
#include "nk/solve/block_row_schedule.hpp"
#include "nk/solve/point_endpoint.hpp"
#include "nk/solve/vertex_block.hpp"

namespace nuka::perf::bench {

inline Json VbdWorkload(const nk::Model& model) {
    const auto& caps = model.capacities;
    const auto& particles = model.particles;
    const uint64_t total_elements = nuka::CheckedProduct({caps.vbd_elements_per_env, caps.env_count});
    fixture::Require(total_elements <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                     "VBD element count exceeds JSON integer range");
    std::array<uint64_t, 5> counts{};
    for (const nk::VbdElement& element : particles.vbd_elements) {
        switch (element.kind) {
            case nk::kVbdTriangle: ++counts[0]; break;
            case nk::kVbdHinge: ++counts[1]; break;
            case nk::kVbdSpring: ++counts[2]; break;
            case nk::kVbdRodBend: ++counts[3]; break;
            default: ++counts[4]; break;
        }
    }
    Json kinds = Json::Object();
    const char* names[] = {"triangle", "hinge", "spring", "rod_bend", "unknown"};
    for (size_t i = 0u; i < counts.size(); ++i) kinds.Set(names[i], Json::Int(counts[i]));
    fixture::Require(particles.vbd_color_segments.size() == size_t{caps.vbd_colors} * 2u,
                     "invalid VBD color table");
    Json colors = Json::Array();
    uint64_t colored_vertices = 0u;
    for (uint32_t color = 0u; color < caps.vbd_colors; ++color) {
        const uint32_t count = particles.vbd_color_segments[size_t{color} * 2u + 1u];
        colors.PushBack(Json::Int(count));
        colored_vertices = nuka::CheckedAdd(colored_vertices, count);
    }
    Json result = Json::Object();
    result.Set("vertices_per_env", Json::Int(caps.vbd_vertices_per_env));
    result.Set("particle_begin_per_env", Json::Int(caps.vbd_particle_begin));
    result.Set("elements_per_env", Json::Int(caps.vbd_elements_per_env));
    result.Set("total_elements", Json::Int(static_cast<int64_t>(total_elements)));
    result.Set("counts_by_kind", std::move(kinds));
    result.Set("counts_by_kind_scope", Json::Str("per environment"));
    result.Set("static_colors", Json::Int(caps.vbd_colors));
    result.Set("colored_vertices_per_env", Json::Int(colored_vertices));
    result.Set("vertices_per_color_per_env", std::move(colors));
    result.Set("particle_mode", Json::Int(static_cast<uint32_t>(particles.mode)));
    return result;
}

inline Json VbdQuality(nk::World& world, uint32_t step) {
    const auto& model = world.GetModel();
    const auto& particles = model.particles;
    const auto& caps = model.capacities;
    fixture::Require(particles.inv_mass.size() >= caps.particles_per_env &&
                     particles.initial_pos.size() >= caps.particles_per_env,
                     "particle quality input extent is invalid");
    for (uint32_t i = 0u; i < caps.particles_per_env; ++i) {
        const auto& initial = particles.initial_pos[i];
        fixture::Require(std::isfinite(particles.inv_mass[i]) && particles.inv_mass[i] >= 0.0f &&
                         std::isfinite(initial.x) && std::isfinite(initial.y) && std::isfinite(initial.z),
                         "particle quality input is nonfinite or has invalid inverse mass");
    }
    std::vector<nuka::math::Vec3> positions(size_t{caps.env_count} * caps.particles_per_env);
    fixture::Require(world.GetData().DownloadField(nk::FieldId::ParticlePos, positions.data(),
                     positions.size() * sizeof(nuka::math::Vec3)), "VBD position download failed");
    double distance_max = 0.0, distance_squared = 0.0;
    double pinned_max = 0.0, distance_rms_max_env = 0.0;
    uint64_t distance_count = 0u, defined_distance_count = 0u;
    uint64_t vbd_edge_samples = 0u;
    bool finite = true, pinned_finite = true, strain_defined = true;
    std::vector<uint32_t> nonfinite_count(caps.env_count, 0u), first_nonfinite_index(caps.env_count, 0u);
    const auto point_finite = [](const nuka::math::Vec3& point) {
        return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
    };
    for (uint32_t env = 0u; env < caps.env_count; ++env) {
        const auto* points = positions.data() + size_t{env} * caps.particles_per_env;
        double env_distance_squared = 0.0;
        bool env_strain_defined = true;
        for (uint32_t i = 0u; i < caps.particles_per_env; ++i) {
            const auto& point = points[i];
            const bool valid_point = point_finite(point);
            if (!valid_point) {
                finite = false;
                if (nonfinite_count[env] == 0u) first_nonfinite_index[env] = i;
                ++nonfinite_count[env];
            }
            if (particles.inv_mass[i] != 0.0f) continue;
            if (!valid_point) {
                pinned_finite = false;
                continue;
            }
            const auto& initial = particles.initial_pos[i];
            const double dx = double{point.x} - initial.x;
            const double dy = double{point.y} - initial.y;
            const double dz = double{point.z} - initial.z;
            pinned_max = std::max(pinned_max, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        uint64_t env_distance_count = 0u;
        const auto strain = [&](uint32_t ia, uint32_t ib, double rest) {
            fixture::Require(ia < caps.particles_per_env && ib < caps.particles_per_env &&
                             rest > 0.0 && std::isfinite(rest), "invalid distance strain indices or rest length");
            ++distance_count;
            ++env_distance_count;
            const auto& a = points[ia];
            const auto& b = points[ib];
            if (!point_finite(a) || !point_finite(b)) {
                strain_defined = false;
                env_strain_defined = false;
                return;
            }
            const double dx = double{a.x} - b.x, dy = double{a.y} - b.y, dz = double{a.z} - b.z;
            const double error = std::abs(std::sqrt(dx * dx + dy * dy + dz * dz) / rest - 1.0);
            if (!std::isfinite(error) || !std::isfinite(error * error)) {
                strain_defined = false;
                env_strain_defined = false;
                return;
            }
            distance_max = std::max(distance_max, error);
            distance_squared += error * error;
            env_distance_squared += error * error;
            ++defined_distance_count;
        };
        for (const nk::VbdElement& element : particles.vbd_elements) {
            const uint32_t n = element.kind == nk::kVbdTriangle ? 3u
                : element.kind == nk::kVbdSpring ? 2u : 0u;
            for (uint32_t j = 0u; j < n && (n == 3u || j == 0u); ++j) {
                const uint64_t a64 = uint64_t{caps.vbd_particle_begin} + element.vertex[j];
                const uint64_t b64 = uint64_t{caps.vbd_particle_begin} + element.vertex[(j + 1u) % n];
                fixture::Require(a64 < caps.particles_per_env && b64 < caps.particles_per_env,
                                 "VBD quality edge index exceeds the particle extent");
                const uint32_t a = static_cast<uint32_t>(a64), b = static_cast<uint32_t>(b64);
                const auto d = particles.initial_pos[a] - particles.initial_pos[b];
                strain(a, b, std::sqrt(double{d.x} * d.x + double{d.y} * d.y + double{d.z} * d.z));
                ++vbd_edge_samples;
            }
        }
        if (env_distance_count > 0u && env_strain_defined)
            distance_rms_max_env = std::max(distance_rms_max_env,
                std::sqrt(env_distance_squared / static_cast<double>(env_distance_count)));
    }
    strain_defined = strain_defined && std::isfinite(distance_squared) && std::isfinite(distance_rms_max_env);
    Json result = Json::Object(), nonfinite_counts = Json::Array(), nonfinite_indices = Json::Array();
    for (uint32_t env = 0u; env < caps.env_count; ++env) {
        nonfinite_counts.PushBack(Json::Int(nonfinite_count[env]));
        nonfinite_indices.PushBack(nonfinite_count[env] != 0u ? Json::Int(first_nonfinite_index[env]) : Json::Null());
    }
    result.Set("step", Json::Int(step));
    result.Set("finite", Json::Bool(finite));
    result.Set("nonfinite_particle_count_by_env", std::move(nonfinite_counts));
    result.Set("nonfinite_particle_first_index_by_env", std::move(nonfinite_indices));
    result.Set("nonfinite_particle_scope", Json::Str("position coordinates; first indices are environment-local, null when none"));
    result.Set("pinned_valid", Json::Bool(pinned_finite && pinned_max == 0.0));
    result.Set("strain_defined", Json::Bool(strain_defined));
    result.Set("distance_count", Json::Int(distance_count));
    result.Set("defined_distance_count", Json::Int(defined_distance_count));
    result.Set("vbd_edge_samples", Json::Int(vbd_edge_samples));
    result.Set("distance_count_scope", Json::Str("vbd_edge_samples, including undefined samples"));
    result.Set("distance_strain_max", strain_defined ? Json::Float(distance_max) : Json::Null());
    result.Set("distance_strain_rms", strain_defined ? Json::Float(distance_count ?
        std::sqrt(distance_squared / static_cast<double>(distance_count)) : 0.0) : Json::Null());
    result.Set("distance_strain_rms_max_env", strain_defined ? Json::Float(distance_rms_max_env) : Json::Null());
    result.Set("pinned_displacement_max_m", pinned_finite ? Json::Float(pinned_max) : Json::Null());
    return result;
}

struct VbdAcceptance {
    static constexpr double max_strain_limit = 0.05, rms_strain_limit = 0.01;
    double max_strain = 0.0, max_rms_strain = 0.0;
    uint32_t steps_checked = 0u, first_failed_step = 0u, first_nonfinite_step = 0u;
    uint32_t first_pinned_failure_step = 0u, first_undefined_strain_step = 0u, first_strain_failure_step = 0u;
    bool strain_coverage = true;
    Json first_nonfinite_sample = Json::Null(), first_pinned_failure_sample = Json::Null();

    void Observe(const Json& sample) {
        const uint32_t step = static_cast<uint32_t>(sample.At("step").AsInt());
        const bool finite = sample.At("finite").AsBool(), pinned_valid = sample.At("pinned_valid").AsBool();
        const bool measured = sample.At("strain_defined").AsBool() &&
                              !sample.At("distance_strain_max").IsNull() && !sample.At("distance_strain_rms_max_env").IsNull();
        bool strain_failed = false;
        if (measured) {
            const double strain = sample.At("distance_strain_max").AsDouble();
            const double rms = sample.At("distance_strain_rms_max_env").AsDouble();
            fixture::Require(std::isfinite(strain) && std::isfinite(rms), "defined strain report contains a nonfinite value");
            max_strain = std::max(max_strain, strain);
            max_rms_strain = std::max(max_rms_strain, rms);
            strain_failed = strain > max_strain_limit || rms > rms_strain_limit;
            if (strain_failed && first_strain_failure_step == 0u) first_strain_failure_step = step;
        } else {
            strain_coverage = false;
            if (first_undefined_strain_step == 0u) first_undefined_strain_step = step;
        }
        if (!finite && first_nonfinite_step == 0u) {
            first_nonfinite_step = step;
            first_nonfinite_sample = sample;
        }
        if (!pinned_valid && first_pinned_failure_step == 0u) {
            first_pinned_failure_step = step;
            first_pinned_failure_sample = sample;
        }
        ++steps_checked;
        if (first_failed_step == 0u && (!finite || !pinned_valid || !measured || strain_failed))
            first_failed_step = step;
    }

    bool Valid() const { return steps_checked > 0u && first_failed_step == 0u; }

    Json Report() const {
        Json result = Json::Object();
        result.Set("scope", Json::Str("all replay steps and environments, including warmup; finite positions, fixed pins and edge strain against cooked rest shape"));
        result.Set("budget", Json::Str("declared deformation budget: 5% maximum edge strain and 1% per-environment RMS"));
        result.Set("distance_strain_max_limit", Json::Float(max_strain_limit));
        result.Set("distance_strain_rms_limit", Json::Float(rms_strain_limit));
        result.Set("distance_strain_max", strain_coverage ? Json::Float(max_strain) : Json::Null());
        result.Set("distance_strain_rms_max_env", strain_coverage ? Json::Float(max_rms_strain) : Json::Null());
        result.Set("strain_coverage_complete", Json::Bool(strain_coverage));
        result.Set("finite", Json::Bool(first_nonfinite_step == 0u));
        result.Set("pinned_valid", Json::Bool(first_pinned_failure_step == 0u));
        result.Set("steps_checked", Json::Int(steps_checked));
        result.Set("first_failed_step", first_failed_step > 0u ? Json::Int(first_failed_step) : Json::Null());
        result.Set("first_nonfinite_step", first_nonfinite_step > 0u ? Json::Int(first_nonfinite_step) : Json::Null());
        result.Set("first_nonfinite_sample", first_nonfinite_sample);
        result.Set("first_pinned_failure_step", first_pinned_failure_step > 0u ? Json::Int(first_pinned_failure_step) : Json::Null());
        result.Set("first_pinned_failure_sample", first_pinned_failure_sample);
        result.Set("first_undefined_strain_step", first_undefined_strain_step > 0u ? Json::Int(first_undefined_strain_step) : Json::Null());
        result.Set("first_strain_failure_step", first_strain_failure_step > 0u ? Json::Int(first_strain_failure_step) : Json::Null());
        result.Set("valid", Json::Bool(Valid()));
        return result;
    }
};

inline Json BlockWorkload(nk::World& world, const std::vector<nk::NkRow>& rows, uint32_t step,
                          const phi::BlockDescentSolveParams& p) {
    const auto& model = world.GetModel();
    const auto& caps = model.capacities;
    fixture::Require(p.env_count != 0u && p.env_count == caps.env_count &&
                     p.rows_per_env == caps.max_rows_per_env,
                     "invalid block schedule environment or row extent");
    fixture::Require(p.total_particle_count == nuka::CheckedProduct({caps.particles_per_env, p.env_count}) &&
                     p.total_body_count == nuka::CheckedProduct({caps.bodies_per_env, p.env_count}) &&
                     p.articulation_count == nuka::CheckedProduct({model.articulation.articulation_count, p.env_count}) &&
                     p.total_grid_count == nuka::CheckedProduct({caps.mpm_grid_nodes_per_env, p.env_count}),
                     "block schedule owner extents disagree with the model");
    fixture::Require(p.material_cells_per_env == caps.mpm_stress_cells_per_env,
                     "block material cell extent disagrees with the model");
    const uint64_t material_rows = nuka::CheckedProduct({p.material_cells_per_env, nk::kMpmStressRowsPerCell});
    fixture::Require(material_rows <= p.rows_per_env, "material reserved rows exceed the environment row extent");
    const uint64_t material_begin = p.rows_per_env - material_rows;
    const uint64_t owners = nuka::CheckedAdd(
        nuka::CheckedAdd(p.total_particle_count, p.total_body_count),
        nuka::CheckedAdd(p.articulation_count, p.total_grid_count));
    const uint64_t row_count = nuka::CheckedProduct({p.rows_per_env, p.env_count});
    fixture::Require(owners <= UINT32_MAX && row_count <= UINT32_MAX && row_count == rows.size(),
                     "block schedule exceeds row or owner index extent");
    const auto layout = nk::MakeBlockRowScheduleLayout(owners, row_count, p.incidence_per_env, p.env_count);
    fixture::Require(layout.Words() <= caps.ElementCount(nk::FieldId::BlockDescentScratch),
                     "block schedule prefix exceeds scratch storage");
    const auto download = [&](uint64_t word, void* destination, uint64_t count, const char* message) {
        if (count != 0u)
            fixture::Require(world.GetData().DownloadField(nk::FieldId::BlockDescentScratch, destination,
                nuka::CheckedProduct({count, sizeof(uint32_t)}),
                nuka::CheckedProduct({word, sizeof(uint32_t)})), message);
    };
    std::vector<uint32_t> offsets(static_cast<size_t>(owners + 1u)), counts(offsets.size());
    uint32_t scheduled_count = 0u;
    download(layout.OffsetsWord(), offsets.data(), offsets.size(), "block offsets download failed");
    download(layout.CountsWord(), counts.data(), counts.size(), "block counts download failed");
    download(layout.ActiveCountWord(), &scheduled_count, 1u, "active block rows count download failed");
    fixture::Require(offsets.front() == 0u && scheduled_count <= row_count,
                     "invalid block schedule origin or active row count");
    for (uint32_t owner = 0u; owner < owners; ++owner) {
        fixture::Require(offsets[owner] <= offsets[owner + 1u] &&
                         offsets[owner + 1u] <= layout.incidence_capacity &&
                         counts[owner] == offsets[owner + 1u] - offsets[owner],
                         "invalid block CSR offset or count");
    }
    fixture::Require(offsets.back() <= layout.incidence_capacity && counts.back() == 0u,
                     "invalid block CSR terminal offset or sentinel count");
    std::vector<uint32_t> failure_reasons(static_cast<size_t>(owners)), failure_rows(failure_reasons.size());
    std::vector<uint32_t> failure_substeps(failure_reasons.size());
    download(layout.FailureReasonsWord(), failure_reasons.data(), failure_reasons.size(),
             "block failure reasons download failed");
    download(layout.FailureRowsWord(), failure_rows.data(), failure_rows.size(),
             "block failure witness rows download failed");
    download(layout.FailureSubstepsWord(), failure_substeps.data(), failure_substeps.size(),
             "block failure substeps download failed");
    Json solver_failure_owners = Json::Array(), solver_failure_equations = Json::Array();
    for (uint32_t owner = 0u; owner < owners; ++owner) {
        if (failure_reasons[owner] == 0u) continue;
        Json failure = Json::Array();
        failure.PushBack(Json::Int(owner));
        failure.PushBack(Json::Int(failure_reasons[owner]));
        failure.PushBack(Json::Int(failure_rows[owner]));
        failure.PushBack(Json::Int(failure_substeps[owner]));
        solver_failure_owners.PushBack(std::move(failure));
        std::array<double, nk::kBlockSolveFailureEquationColumnCount> equation;
        const uint64_t equation_word = nuka::CheckedAdd(layout.FailureEquationsWord(),
            nuka::CheckedProduct({owner, nk::kBlockSolveFailureEquationColumnCount, 2u}));
        download(equation_word, equation.data(), uint64_t{equation.size()} * 2u,
                 "block failure equation download failed");
        Json record = Json::Array();
        record.PushBack(Json::Int(owner));
        for (double value : equation) {
            if (!std::isfinite(value)) {
                record.PushBack(Json::Str(std::isnan(value) ? "NaN" : value < 0.0 ? "-Infinity" : "Infinity"));
            } else {
                std::ostringstream encoded;
                encoded << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
                record.PushBack(Json::Str(encoded.str()));
            }
        }
        solver_failure_equations.PushBack(std::move(record));
    }
    std::vector<uint32_t> active(scheduled_count), incidence(offsets.back());
    download(layout.ActiveRowsWord(), active.data(), active.size(), "active block rows download failed");
    download(layout.IncidenceWord(), incidence.data(), incidence.size(), "block incidence download failed");

    static_assert(sizeof(float) == sizeof(uint32_t), "cached penalties require one scratch word");
    fixture::Require(nuka::CheckedAdd(layout.Words(), row_count) <=
                     caps.ElementCount(nk::FieldId::BlockDescentScratch),
                     "cached block penalties exceed scratch storage");
    std::vector<float> penalties(static_cast<size_t>(row_count));
    download(layout.Words(), penalties.data(), row_count, "cached block penalties download failed");
    struct PenaltyRange {
        uint64_t active_count = 0u, finite_count = 0u;
        double min = 0.0, max = 0.0;
        uint32_t max_row_id = 0u;
        void Observe(float value, uint32_t row) {
            ++active_count;
            if (!std::isfinite(value)) return;
            if (finite_count == 0u) { min = max = value; max_row_id = row; }
            else {
                min = std::min(min, double{value});
                if (value > max || (value == max && row < max_row_id)) { max = value; max_row_id = row; }
            }
            ++finite_count;
        }
        Json Report() const {
            Json result = Json::Object();
            result.Set("active_count", Json::Int(active_count));
            result.Set("finite_count", Json::Int(finite_count));
            result.Set("finite", Json::Bool(finite_count == active_count));
            result.Set("min", finite_count != 0u ? Json::Float(min) : Json::Null());
            result.Set("max", finite_count != 0u ? Json::Float(max) : Json::Null());
            result.Set("max_row_id", finite_count != 0u ? Json::Int(max_row_id) : Json::Null());
            return result;
        }
    };
    PenaltyRange penalty_range;
    std::map<std::pair<uint32_t, uint32_t>, PenaltyRange> penalty_by_endpoint_kind;

    std::vector<nk::PointEndpointRange> ranges(caps.ElementCount(nk::FieldId::PointEndpointRanges));
    std::vector<nk::PointEndpointTerm> terms(caps.ElementCount(nk::FieldId::PointEndpointTerms));
    if (!ranges.empty())
        fixture::Require(world.GetData().DownloadField(nk::FieldId::PointEndpointRanges,
            ranges.data(), ranges.size() * sizeof(ranges[0])), "block endpoint range download failed");
    if (!terms.empty())
        fixture::Require(world.GetData().DownloadField(nk::FieldId::PointEndpointTerms,
            terms.data(), terms.size() * sizeof(terms[0])), "block endpoint term download failed");
    const auto append_owner = [&](uint32_t kind, uint32_t index, uint32_t env,
                                  std::vector<uint32_t>& result) {
        if (kind == nk::kNkSideStatic) return;
        uint32_t per_env = 0u, total = 0u;
        uint64_t first = 0u;
        if (kind == nk::kNkSideParticle) {
            per_env = caps.particles_per_env;
            total = p.total_particle_count;
        } else if (kind == nk::kNkSideRigid) {
            per_env = caps.bodies_per_env;
            total = p.total_body_count;
            first = p.total_particle_count;
        } else if (kind == nk::kNkSideArtic) {
            per_env = caps.articulations_per_env;
            total = p.articulation_count;
            first = uint64_t{p.total_particle_count} + p.total_body_count;
        } else if (kind == nk::kNkSideGrid) {
            per_env = caps.mpm_grid_nodes_per_env;
            total = p.total_grid_count;
            first = uint64_t{p.total_particle_count} + p.total_body_count + p.articulation_count;
        } else {
            fixture::Require(false, "invalid block endpoint kind");
        }
        fixture::Require(per_env != 0u && index < total && index / per_env == env &&
                         first + index < owners, "block endpoint index or environment is invalid");
        result.push_back(static_cast<uint32_t>(first + index));
    };
    const auto row_owners = [&](const nk::NkRow& row, uint32_t env) {
        std::vector<uint32_t> result;
        for (const auto& side : {row.a, row.b}) {
            if (side.kind != nk::kNkSidePointEndpoint) {
                if (row.flags & nk::nk_row_flags::kMaterialBlock)
                    fixture::Require(side.kind == nk::kNkSideStatic, "material block requires one interpolated endpoint");
                append_owner(side.kind, side.index, env, result);
                continue;
            }
            fixture::Require(caps.point_endpoints_per_env != 0u && side.index < ranges.size() &&
                             side.index / caps.point_endpoints_per_env == env,
                             "block interpolated endpoint index or environment is invalid");
            const auto range = ranges[side.index];
            const uint64_t first = nuka::CheckedProduct({env, caps.point_endpoint_terms_per_env});
            const uint64_t end = nuka::CheckedAdd(first, caps.point_endpoint_terms_per_env);
            fixture::Require(range.count != 0u && range.first <= terms.size() &&
                             range.count <= terms.size() - range.first &&
                             range.first >= first && uint64_t{range.first} + range.count <= end,
                             "block interpolated endpoint range crosses storage or environment");
            for (uint32_t term = 0u; term < range.count; ++term) {
                const auto& entry = terms[range.first + term];
                if (row.flags & nk::nk_row_flags::kMaterialBlock)
                    fixture::Require(entry.kind == nk::kNkSideParticle || entry.kind == nk::kNkSideGrid,
                                     "material endpoint term is not a particle or grid owner");
                append_owner(entry.kind, entry.index, env, result);
            }
        }
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    };

    uint64_t grid_lattice_nodes = 0u;
    if (p.total_grid_count != 0u) {
        fixture::Require(p.grid_dims[0] != 0u && p.grid_dims[1] != 0u && p.grid_dims[2] != 0u,
                         "grid color coverage requires actual nonzero grid dimensions");
        grid_lattice_nodes = nuka::CheckedProduct({p.grid_dims[0], p.grid_dims[1], p.grid_dims[2]});
        fixture::Require(nuka::CheckedProduct({grid_lattice_nodes, nk::kMpmLattices}) == caps.mpm_grid_nodes_per_env,
                         "grid color topology disagrees with the owner extent");
    }
    const uint64_t grid_owner_begin =
        uint64_t{p.total_particle_count} + p.total_body_count + p.articulation_count;
    std::vector<std::set<uint32_t>> occupied_cells(p.env_count), expected_cells(p.env_count);
    std::vector<std::set<uint32_t>> material_heads(p.env_count);
    if (p.material_cells_per_env != 0u) {
        fixture::Require(p.grid_particles_per_env != 0u &&
                         p.grid_particles_per_env == model.MpmParticlesPerEnv() &&
                         p.grid_particles_per_env <= caps.particles_per_env &&
                         p.grid_dims[0] != 0u && p.grid_dims[1] != 0u && p.grid_dims[2] != 0u,
                         "material coverage requires valid grid dimensions and MPM particle extent");
        const uint64_t lattice_nodes = nuka::CheckedProduct({p.grid_dims[0], p.grid_dims[1], p.grid_dims[2]});
        const uint64_t half_cells_per_env = nuka::CheckedProduct({lattice_nodes, nk::kMpmHalfCellsPerLatticeNode});
        const uint64_t total_half_cells = nuka::CheckedProduct({half_cells_per_env, p.env_count});
        fixture::Require(nuka::CheckedProduct({lattice_nodes, nk::kMpmLattices}) == caps.mpm_grid_nodes_per_env &&
                         total_half_cells <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
                         "material coverage grid or half-cell key extent is invalid or overflowing");
        const uint64_t mpm_count = nuka::CheckedProduct({p.grid_particles_per_env, p.env_count});
        fixture::Require(mpm_count <= caps.ElementCount(nk::FieldId::MpmGridCellKey) &&
                         mpm_count <= caps.ElementCount(nk::FieldId::MpmGridPartIdx),
                         "material coverage key prefix exceeds storage");
        std::vector<uint32_t> keys(static_cast<size_t>(mpm_count)), particles(keys.size());
        std::vector<float> volume(p.total_particle_count);
        fixture::Require(world.GetData().DownloadField(nk::FieldId::MpmGridCellKey, keys.data(),
                         keys.size() * sizeof(keys[0])), "material Predict half-cell keys download failed");
        fixture::Require(world.GetData().DownloadField(nk::FieldId::MpmGridPartIdx, particles.data(),
                         particles.size() * sizeof(particles[0])), "material Predict particle indices download failed");
        fixture::Require(world.GetData().DownloadField(nk::FieldId::ParticleVol0, volume.data(),
                         volume.size() * sizeof(volume[0])), "material reference volume download failed");
        std::vector<bool> particle_seen(p.total_particle_count, false);
        for (size_t item = 0u; item < keys.size(); ++item) {
            const uint32_t particle = particles[item];
            const uint32_t env = static_cast<uint32_t>(item / p.grid_particles_per_env);
            fixture::Require(particle < volume.size() && !particle_seen[particle] &&
                             particle / caps.particles_per_env == env &&
                             particle % caps.particles_per_env < p.grid_particles_per_env,
                             "material Predict index is repeated, invalid or crosses environments");
            particle_seen[particle] = true;
            fixture::Require(keys[item] < total_half_cells && keys[item] / half_cells_per_env == env,
                             "material Predict half-cell key is invalid or crosses environments");
            fixture::Require(std::isfinite(volume[particle]), "material reference volume is nonfinite");
            const uint32_t local = particle % caps.particles_per_env;
            occupied_cells[env].insert(local);
            if (volume[particle] > 0.0f) expected_cells[env].insert(local);
        }
        for (uint32_t env = 0u; env < p.env_count; ++env)
            fixture::Require(occupied_cells[env].size() <= p.material_cells_per_env,
                             "material points exceed the reserved per-environment capacity");
    }

    std::vector<bool> scheduled(rows.size(), false), visited(rows.size(), false);
    std::vector<std::vector<uint32_t>> expected(static_cast<size_t>(owners));
    std::map<uint32_t, uint64_t> rows_per_block, blocks_per_row;
    uint64_t expected_incidence_count = 0u, material_blocks = 0u;
    uint64_t grid_color_conflict_count = 0u, grid_color_heads_checked = 0u;
    for (uint32_t id : active) {
        fixture::Require(id < rows.size() && !scheduled[id] &&
                         (rows[id].flags & nk::nk_row_flags::kActive) &&
                         !(rows[id].flags & nk::nk_row_flags::kBlockTangent),
                         "invalid or repeated active block row");
        scheduled[id] = true;
        penalty_range.Observe(penalties[id], id);
        penalty_by_endpoint_kind[{std::min(rows[id].a.kind, rows[id].b.kind),
                                  std::max(rows[id].a.kind, rows[id].b.kind)}].Observe(penalties[id], id);
        const uint32_t env = id / p.rows_per_env;
        fixture::Require(((rows[id].flags & nk::nk_row_flags::kMaterialBlock) != 0u) ==
                         (id % p.rows_per_env >= material_begin),
                         "active row disagrees with the material reserved region");
        const auto visit = [&](uint64_t slot) {
            fixture::Require(slot < rows.size() && slot / p.rows_per_env == env && !visited[slot] &&
                             (rows[slot].flags & nk::nk_row_flags::kActive),
                             "invalid, repeated or cross-environment block row coverage");
            visited[slot] = true;
        };
        visit(id);
        if (rows[id].flags & nk::nk_row_flags::kMaterialBlock) {
            const auto& head = rows[id];
            const uint64_t local = id % p.rows_per_env;
            fixture::Require(local >= material_begin &&
                             (local - material_begin) % nk::kMpmStressRowsPerCell == 0u &&
                             local + nk::kMpmStressRowsPerCell <= p.rows_per_env &&
                             uint64_t{id} + nk::kMpmStressRowsPerCell <= rows.size() &&
                             head.group_first == id && head.group_normal_count == 1u && head.env == env &&
                             !(head.flags & nk::nk_row_flags::kBlockNormal) &&
                             head.a.kind == nk::kNkSidePointEndpoint && std::isfinite(head.compliance_alpha),
                             "invalid material block head or reserved row alignment");
            for (uint32_t axis = 1u; axis < nk::kMpmStressRowsPerCell; ++axis) {
                const auto& payload = rows[id + axis];
                fixture::Require(!(payload.flags & nk::nk_row_flags::kActive) &&
                                 payload.group_first == id && payload.group_normal_count == 1u &&
                                 payload.env == head.env && payload.a.kind == head.a.kind &&
                                 payload.a.index == head.a.index && std::isfinite(payload.compliance_alpha),
                                 "invalid inactive material payload row");
            }
            material_heads[env].insert(id);
            ++material_blocks;
        } else if (rows[id].flags & nk::nk_row_flags::kBlockNormal) {
            fixture::Require(rows[id].group_normal_count != 0u, "block normal has zero tangent stride");
            for (uint32_t axis = 1u; axis <= 2u; ++axis) {
                const uint64_t tangent = uint64_t{id} + uint64_t{axis} * rows[id].group_normal_count;
                fixture::Require(tangent < rows.size() &&
                                 (rows[tangent].flags & nk::nk_row_flags::kBlockTangent) &&
                                 !(rows[tangent].flags & (nk::nk_row_flags::kBlockNormal | nk::nk_row_flags::kMaterialBlock)),
                                 "invalid block tangent ownership");
                visit(tangent);
            }
        }
        const auto associated = row_owners(rows[id], env);
        fixture::Require(!associated.empty(), "active block row has no physical owner");
        fixture::Require(associated.size() <= UINT32_MAX, "block row owner count exceeds index extent");
        std::map<uint32_t, uint32_t> color_counts;
        for (uint32_t owner : associated) {
            if (owner < grid_owner_begin) continue;
            fixture::Require(grid_lattice_nodes != 0u && owner - grid_owner_begin < p.total_grid_count,
                             "grid color owner lacks a measured topology");
            const uint64_t node = (owner - grid_owner_begin) % caps.mpm_grid_nodes_per_env;
            const uint32_t lattice = static_cast<uint32_t>(node / grid_lattice_nodes);
            fixture::Require(lattice < nk::kMpmLattices, "unsupported grid lattice in color coverage");
            const uint64_t spatial = node % grid_lattice_nodes;
            const uint32_t x = static_cast<uint32_t>(spatial % p.grid_dims[0]);
            const uint32_t y = static_cast<uint32_t>((spatial / p.grid_dims[0]) % p.grid_dims[1]);
            const uint32_t z = static_cast<uint32_t>(spatial / (uint64_t{p.grid_dims[0]} * p.grid_dims[1]));
            const uint32_t color = lattice == 0u ? x % 2u + 2u * (y % 2u + 2u * (z % 2u)) :
                nk::kMpmLatticeStencilNodes + x % 3u + 3u * (y % 3u + 3u * (z % 3u));
            fixture::Require(color < nk::kMpmCellStencilNodes, "grid color exceeds the shared stencil topology");
            grid_color_conflict_count += color_counts[color]++;
        }
        ++grid_color_heads_checked;
        ++blocks_per_row[static_cast<uint32_t>(associated.size())];
        expected_incidence_count = nuka::CheckedAdd(expected_incidence_count, associated.size());
        for (uint32_t owner : associated) expected[owner].push_back(id);
    }

    uint64_t active_count = 0u, articulation_sides = 0u;
    for (size_t id = 0u; id < rows.size(); ++id) {
        const bool is_active = (rows[id].flags & nk::nk_row_flags::kActive) != 0u;
        fixture::Require(visited[id] == is_active, "active rows missing from block schedule");
        if (!is_active) continue;
        ++active_count;
        articulation_sides += (rows[id].a.kind == nk::kNkSideArtic) + (rows[id].b.kind == nk::kNkSideArtic);
    }
    if (p.material_cells_per_env != 0u) {
        for (uint32_t env = 0u; env < p.env_count; ++env) {
            std::set<uint32_t> expected_heads;
            for (uint32_t ordinal : occupied_cells[env]) {
                if (expected_cells[env].count(ordinal) != 0u) {
                    const uint64_t head = nuka::CheckedAdd(nuka::CheckedProduct({env, p.rows_per_env}),
                        nuka::CheckedAdd(material_begin, nuka::CheckedProduct({ordinal, nk::kMpmStressRowsPerCell})));
                    fixture::Require(head < rows.size(), "expected material head exceeds reserved row storage");
                    expected_heads.insert(static_cast<uint32_t>(head));
                }
            }
            fixture::Require(material_heads[env].size() == expected_cells[env].size() &&
                             material_heads[env] == expected_heads,
                             "active material heads do not cover positive-volume material points in the reserved tail");
        }
    }
    fixture::Require(expected_incidence_count == incidence.size(), "block CSR incidence total is incomplete or excessive");
    uint64_t hash = 14695981039346656037ull, owners_with_rows = 0u;
    hash = UpdateDigest(hash, &owners, sizeof(owners));
    for (uint32_t owner = 0u; owner < owners; ++owner) {
        auto& required = expected[owner];
        std::sort(required.begin(), required.end());
        std::vector<uint32_t> actual(incidence.begin() + offsets[owner], incidence.begin() + offsets[owner + 1u]);
        for (uint32_t id : actual)
            fixture::Require(id < rows.size() && scheduled[id] &&
                             std::binary_search(required.begin(), required.end(), id),
                             "block CSR row is inactive or belongs to another owner");
        std::sort(actual.begin(), actual.end());
        fixture::Require(std::adjacent_find(actual.begin(), actual.end()) == actual.end(),
                         "duplicate owner-row incidence in block CSR");
        fixture::Require(actual == required, "expected owner-row incidence is missing from block CSR");
        const uint32_t count = static_cast<uint32_t>(actual.size());
        ++rows_per_block[count];
        owners_with_rows += count != 0u;
        hash = UpdateDigest(hash, &owner, sizeof(owner));
        hash = UpdateDigest(hash, &count, sizeof(count));
        if (count != 0u) hash = UpdateDigest(hash, actual.data(), actual.size() * sizeof(uint32_t));
    }
    Json result = Json::Object();
    result.Set("step", Json::Int(step));
    result.Set("schedule_type", Json::Str("block_csr"));
    result.Set("active_rows", Json::Int(active_count));
    result.Set("scheduled_contact_blocks_and_rows", Json::Int(scheduled_count));
    Json cached_penalty = penalty_range.Report(), penalty_kinds = Json::Array();
    const auto endpoint_kind_name = [](uint32_t kind) -> const char* {
        switch (kind) {
            case nk::kNkSideRigid: return "Rigid";
            case nk::kNkSideArtic: return "Articulation";
            case nk::kNkSideParticle: return "Particle";
            case nk::kNkSideStatic: return "Static";
            case nk::kNkSideGrid: return "Grid";
            case nk::kNkSidePointEndpoint: return "PointEndpoint";
            default: fixture::Require(false, "unknown cached penalty endpoint kind"); return "";
        }
    };
    for (const auto& entry : penalty_by_endpoint_kind) {
        Json range = entry.second.Report();
        range.Set("a_kind", Json::Str(endpoint_kind_name(entry.first.first)));
        range.Set("b_kind", Json::Str(endpoint_kind_name(entry.first.second)));
        penalty_kinds.PushBack(std::move(range));
    }
    cached_penalty.Set("by_endpoint_kind", std::move(penalty_kinds));
    cached_penalty.Set("scope", Json::Str("current last-substep schedule; cached rho for active heads only, not earlier-substep first failures"));
    cached_penalty.Set("range_scope", Json::Str("min/max over finite cached values; max_row_id uses the smallest global row ID on ties"));
    cached_penalty.Set("endpoint_kind_scope", Json::Str("unordered pairs of original NkRow side kinds; PointEndpoint is not expanded"));
    result.Set("cached_penalty", std::move(cached_penalty));
    result.Set("penalty_definition", Json::Str("rho = min(block Gauss-Seidel root, 1e4 / largest owner share of the row's inertial response); grid rows use 1 / full response; rho is a solver numerical parameter; physical compliance, friction mu and rhs are unchanged"));
    result.Set("material_blocks", Json::Int(material_blocks));
    result.Set("material_cells_per_env", Json::Int(p.material_cells_per_env));
    const bool grid_color_coverage = grid_color_heads_checked == scheduled_count;
    result.Set("grid_color_conflict_count", Json::Int(grid_color_conflict_count));
    result.Set("grid_color_coverage", Json::Bool(grid_color_coverage));
    result.Set("grid_color_heads_checked", Json::Int(grid_color_heads_checked));
    result.Set("grid_color_scope",
               Json::Str("all active heads; deduplicated Grid owners from actual row endpoints; lattice-0 modulo 2 and lattice-1 modulo 3"));
    result.Set("valid", Json::Bool(grid_color_coverage && grid_color_conflict_count == 0u));
    Json grid_dimensions = Json::Array(), material_counts = Json::Array(), expected_material_counts = Json::Array();
    for (uint32_t dimension : p.grid_dims) grid_dimensions.PushBack(Json::Int(dimension));
    for (uint32_t env = 0u; env < p.env_count; ++env) {
        material_counts.PushBack(Json::Int(material_heads[env].size()));
        if (p.material_cells_per_env != 0u)
            expected_material_counts.PushBack(Json::Int(expected_cells[env].size()));
    }
    result.Set("grid_dims", std::move(grid_dimensions));
    result.Set("material_blocks_by_env", std::move(material_counts));
    result.Set("expected_material_points_by_env",
               p.material_cells_per_env != 0u ? std::move(expected_material_counts) : Json::Null());
    result.Set("material_coverage_scope", Json::Str(p.material_cells_per_env != 0u ?
        "last substep Predict particle identities and positive ParticleVol0; per-point stress blocks in the Exchange reserved tail" :
        "unmeasured: implicit material stress is disabled"));
    result.Set("material_key_boundary_rule",
               Json::Str("Predict clamps each half-cell coordinate to [0, 2*grid_dim-1]; grid escape remains an environment failure"));
    result.Set("material_head_order",
               Json::Str("environment-local material point index"));
    result.Set("solver_failure_owners", std::move(solver_failure_owners));
    result.Set("solver_failure_equations", std::move(solver_failure_equations));
    constexpr std::array<const char*, nk::kBlockSolveFailureEquationColumnCount> equation_names{
        "mass", "force_x", "force_y", "force_z", "hessian_xx", "hessian_yy", "hessian_zz",
        "hessian_xy", "hessian_xz", "hessian_yz", "snapshot_x", "snapshot_y", "snapshot_z",
        "free_x", "free_y", "free_z", "iteration", "dominant_row", "dominant_penalty",
        "dominant_response_a", "dominant_response_b", "dominant_residual_normal",
        "dominant_dual_normal", "dominant_curvature_trace"};
    static_assert(equation_names.back() != nullptr, "failure equation columns require declared names");
    Json equation_columns = Json::Array();
    for (const char* column : equation_names) equation_columns.PushBack(Json::Str(column));
    result.Set("solver_failure_equations_columns", std::move(equation_columns));
    result.Set("solver_failure_equations_column_count", Json::Int(nk::kBlockSolveFailureEquationColumnCount));
    result.Set("solver_failure_equations_record_layout", Json::Str("owner followed by the declared equation columns"));
    result.Set("solver_failure_equations_encoding",
               Json::Str("binary64 max_digits10 decimal strings; nonfinite values are NaN, Infinity or -Infinity strings"));
    Json failure_columns = Json::Array();
    for (const char* column : {"owner", "reason", "row", "substep"}) failure_columns.PushBack(Json::Str(column));
    result.Set("solver_failure_owners_columns", std::move(failure_columns));
    result.Set("solver_failure_scope", Json::Str("first failure per owner within the policy step; cleared at its first solve; zero-based substep"));
    result.Set("owners", Json::Int(owners));
    result.Set("owners_with_rows", Json::Int(owners_with_rows));
    result.Set("block_incidence_count", Json::Int(incidence.size()));
    result.Set("rows_per_block", Histogram(rows_per_block));
    result.Set("blocks_per_row", Histogram(blocks_per_row));
    result.Set("articulation_sides", Json::Int(articulation_sides));
    result.Set("canonical_schedule_fnv1a64", Json::Str(FormatDigest(hash)));
    return result;
}

inline Json SolverWorkload(nk::World& world, const std::vector<nk::NkRow>& rows, uint32_t step) {
    for (const auto& call : world.GetPipeline().Calls()) {
        if (call.op != phi::NkOp::BlockDescentSolve) continue;
        fixture::Require(call.params != nullptr, "block solve parameters are missing");
        return BlockWorkload(world, rows, step, *static_cast<const phi::BlockDescentSolveParams*>(call.params));
    }
    fixture::Require(false, "block solve call is missing");
    return Json::Object();
}

enum class ContactSystem : uint32_t { Rigid, Articulation, Vbd, Mpm, Fixed, Count };
inline constexpr uint32_t kContactSystems = static_cast<uint32_t>(ContactSystem::Count);
inline constexpr std::array<const char*, kContactSystems> kContactSystemNames{
    "rigid", "articulation", "vbd", "mpm", "fixed"};

struct CouplingAcceptance {
    struct Pair {
        double impulse = 0.0;
        double timed_impulse = 0.0;
        uint64_t timed_rows = 0u;
        uint32_t first_step = 0u, last_step = 0u;
    };
    std::vector<std::array<Pair, kContactSystems * kContactSystems>> pairs;
    bool four_systems;

    CouplingAcceptance(uint32_t envs, bool four) : pairs(envs), four_systems(four) {}

    static uint32_t PairIndex(ContactSystem a, ContactSystem b) {
        const auto first = static_cast<uint32_t>(a), second = static_cast<uint32_t>(b);
        return std::min(first, second) * kContactSystems + std::max(first, second);
    }

    bool Required(uint32_t a, uint32_t b) const {
        return four_systems ? a < 4u && b < 4u && a < b :
            a == static_cast<uint32_t>(ContactSystem::Articulation) &&
            b == static_cast<uint32_t>(ContactSystem::Vbd);
    }

    void Observe(nk::World& world, const std::vector<nk::NkRow>& rows,
                 const std::vector<float>& impulses, uint32_t step, bool timed) {
        const auto& model = world.GetModel();
        const auto& caps = model.capacities;
        std::vector<nk::PointEndpointRange> ranges(caps.ElementCount(nk::FieldId::PointEndpointRanges));
        std::vector<nk::PointEndpointTerm> terms(caps.ElementCount(nk::FieldId::PointEndpointTerms));
        if (!ranges.empty()) {
            fixture::Require(world.GetData().DownloadField(nk::FieldId::PointEndpointRanges,
                ranges.data(), ranges.size() * sizeof(ranges[0])), "endpoint range download failed");
            fixture::Require(world.GetData().DownloadField(nk::FieldId::PointEndpointTerms,
                terms.data(), terms.size() * sizeof(terms[0])), "endpoint term download failed");
        }
        const auto classify = [&](uint32_t kind, uint32_t index, uint32_t env) {
            if (kind == nk::kNkSideStatic) return ContactSystem::Fixed;
            if (kind == nk::kNkSideRigid) {
                fixture::Require(caps.bodies_per_env && index / caps.bodies_per_env == env,
                    "rigid endpoint crosses environments");
                return model.body_init.at(index % caps.bodies_per_env).inv_mass > 0.0f ?
                    ContactSystem::Rigid : ContactSystem::Fixed;
            }
            if (kind == nk::kNkSideArtic) {
                fixture::Require(caps.articulations_per_env && index / caps.articulations_per_env == env,
                    "articulation endpoint crosses environments");
                return ContactSystem::Articulation;
            }
            if (kind == nk::kNkSideGrid) {
                fixture::Require(caps.mpm_grid_nodes_per_env && index / caps.mpm_grid_nodes_per_env == env,
                    "grid endpoint crosses environments");
                return ContactSystem::Mpm;
            }
            fixture::Require(kind == nk::kNkSideParticle && caps.particles_per_env &&
                index / caps.particles_per_env == env, "invalid particle endpoint");
            const uint32_t local = index % caps.particles_per_env;
            if (local < model.MpmParticlesPerEnv()) return ContactSystem::Mpm;
            fixture::Require(model.particles.mode == nk::Model::ParticleMode::MpmVbd ||
                model.particles.mode == nk::Model::ParticleMode::Vbd, "unknown particle system in coupling report");
            return ContactSystem::Vbd;
        };
        const auto category = [&](const nk::NkRowSide& side, uint32_t env) {
            if (side.kind != nk::kNkSidePointEndpoint) return classify(side.kind, side.index, env);
            fixture::Require(caps.point_endpoints_per_env && side.index / caps.point_endpoints_per_env == env &&
                side.index < ranges.size(), "invalid interpolated endpoint");
            const auto range = ranges[side.index];
            fixture::Require(range.count && range.first <= terms.size() && range.count <= terms.size() - range.first,
                "invalid interpolated endpoint range");
            const auto system = classify(terms[range.first].kind, terms[range.first].index, env);
            for (uint32_t i = 1u; i < range.count; ++i)
                fixture::Require(classify(terms[range.first + i].kind, terms[range.first + i].index, env) == system,
                    "interpolated endpoint spans different physical systems");
            return system;
        };
        for (size_t index = 0u; index < rows.size(); ++index) {
            const auto& row = rows[index];
            if (!(row.flags & nk::nk_row_flags::kActive) || !(row.flags & nk::nk_row_flags::kContactNormal)) continue;
            fixture::Require(std::isfinite(impulses[index]) && impulses[index] >= 0.0f,
                "invalid unilateral contact impulse");
            const uint32_t env = static_cast<uint32_t>(index / caps.max_rows_per_env);
            const auto a = category(row.a, env), b = category(row.b, env);
            auto& sample = pairs.at(env)[PairIndex(a, b)];
            if (timed) {
                ++sample.timed_rows;
                sample.timed_impulse += impulses[index];
            }
            sample.impulse += impulses[index];
            if (impulses[index] > 0.0f) {
                if (!sample.first_step) sample.first_step = step;
                sample.last_step = step;
            }
        }
    }

    bool Valid() const {
        for (const auto& env : pairs)
            for (uint32_t a = 0u; a < kContactSystems; ++a)
                for (uint32_t b = a + 1u; b < kContactSystems; ++b)
                    if (Required(a, b)) {
                        const auto& sample = env[a * kContactSystems + b];
                        if (!(sample.impulse > 0.0) || sample.timed_rows == 0u ||
                            !(sample.timed_impulse > 0.0)) return false;
                    }
        return true;
    }

    Json Report() const {
        Json result = Json::Object(), observations = Json::Array();
        bool timed_coverage = true;
        for (uint32_t a = 0u; a < kContactSystems; ++a) {
            for (uint32_t b = a; b < kContactSystems; ++b) {
                Json pair = Json::Object(), impulses = Json::Array(), rows = Json::Array();
                Json timed_impulses = Json::Array();
                Json first = Json::Array(), last = Json::Array();
                bool observed = false;
                for (const auto& env : pairs) {
                    const auto& sample = env[a * kContactSystems + b];
                    observed |= sample.first_step > 0u || sample.timed_rows > 0u;
                    impulses.PushBack(Json::Float(sample.impulse));
                    timed_impulses.PushBack(Json::Float(sample.timed_impulse));
                    rows.PushBack(Json::Int(sample.timed_rows));
                    first.PushBack(sample.first_step ? Json::Int(sample.first_step) : Json::Null());
                    last.PushBack(sample.last_step ? Json::Int(sample.last_step) : Json::Null());
                    if (Required(a, b))
                        timed_coverage &= sample.timed_rows > 0u && sample.timed_impulse > 0.0;
                }
                if (!observed && !Required(a, b)) continue;
                pair.Set("a", Json::Str(kContactSystemNames[a]));
                pair.Set("b", Json::Str(kContactSystemNames[b]));
                pair.Set("required", Json::Bool(Required(a, b)));
                pair.Set("sampled_normal_impulse_by_env_Ns", std::move(impulses));
                pair.Set("timed_sampled_normal_impulse_by_env_Ns", std::move(timed_impulses));
                pair.Set("timed_normal_rows_by_env", std::move(rows));
                pair.Set("first_impulse_step_by_env", std::move(first));
                pair.Set("last_impulse_step_by_env", std::move(last));
                observations.PushBack(std::move(pair));
            }
        }
        result.Set("scope", Json::Str("final substep of every replay step, including warmup; sampled impulses are not time-integrated totals"));
        result.Set("pairs", std::move(observations));
        result.Set("timed_samples_cover_required_pairs", Json::Bool(timed_coverage));
        result.Set("valid", Json::Bool(Valid()));
        return result;
    }
};

}  // namespace nuka::perf::bench
