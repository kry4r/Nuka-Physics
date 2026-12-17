#pragma once
// Benchmark state snapshots, interval traces, replica/reset diffs, digests, and memory stats.

#include "benchmark_options.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "nk/readout/interval_state.hpp"

namespace nuka::perf::bench {

inline constexpr std::array<nk::FieldId, 16> kPhysicalFields{
    nk::FieldId::BasePose, nk::FieldId::Q, nk::FieldId::Qdot,
    nk::FieldId::LinkVelocity, nk::FieldId::JointRotation, nk::FieldId::JointAngularVelocity, nk::FieldId::BodyPose,
    nk::FieldId::BodyLinearVelocity, nk::FieldId::BodyAngularVelocity,
    nk::FieldId::ParticlePos, nk::FieldId::ParticlePrevPos, nk::FieldId::ParticleVel,
    nk::FieldId::ParticleF, nk::FieldId::ParticleC, nk::FieldId::ParticlePlastic, nk::FieldId::ParticlePlasticF};

inline std::vector<nk::FieldId> StateFields(bool cache) {
    std::vector<nk::FieldId> fields(kPhysicalFields.begin(), kPhysicalFields.end());
    if (cache) {
        for (const auto field : {nk::FieldId::ContactCachePair, nk::FieldId::ContactCacheFeature,
                                nk::FieldId::ContactCacheMaterial, nk::FieldId::ContactCacheAge,
                                nk::FieldId::ContactCacheNormal, nk::FieldId::ContactCacheLambda,
                                nk::FieldId::LinkContactWrench})
            fields.push_back(field);
    }
    return fields;
}

inline std::vector<uint8_t> State(nk::World& world, bool cache = true) {
    std::vector<uint8_t> result;
    for (const auto field : StateFields(cache)) {
        const auto count = world.GetModel().capacities.ElementCount(field);
        const auto bytes = count * nk::LayoutOf(field).elem_size;
        if (!bytes) continue;
        const size_t offset = result.size();
        result.resize(offset + bytes);
        fixture::Require(world.GetData().DownloadField(field, result.data() + offset, bytes),
                         "state download failed");
    }
    return result;
}

inline Json StateLayout(const nk::World& world) {
    Json fields = Json::Array();
    uint64_t offset = 0u;
    for (const auto field : StateFields(true)) {
        const uint64_t count = world.GetModel().capacities.ElementCount(field);
        const uint64_t bytes = count * nk::LayoutOf(field).elem_size;
        Json item = Json::Object();
        item.Set("name", Json::Str(nk::FieldName(field)));
        item.Set("field_id", Json::Int(static_cast<uint32_t>(field)));
        item.Set("offset", Json::Int(offset));
        item.Set("bytes", Json::Int(bytes));
        item.Set("element_count", Json::Int(count));
        item.Set("element_bytes", Json::Int(nk::LayoutOf(field).elem_size));
        fields.PushBack(std::move(item));
        offset += bytes;
    }
    return fields;
}

class IntervalStateTrace {
public:
    IntervalStateTrace(nk::World& world, const std::string& destination,
                       const nk::Pipeline::SolverConfig& config) : directory_(destination) {
        if (destination.empty()) return;
        fixture::Require(!std::filesystem::exists(directory_), "interval trace output already exists");
        std::filesystem::create_directories(directory_);
        fixture::Require(world.FieldPtr(nk::FieldId::IntervalStateDt) != nullptr,
                         "interval state readout demand failed");
        fields_.push_back(nk::FieldId::IntervalStateDt);
        for (auto field : nk::kIntervalParticleFields) fields_.push_back(field);
        for (auto field : nk::kIntervalBodyFields) fields_.push_back(field);
        for (auto field : nk::kIntervalLinkFields) fields_.push_back(field);
        fields_.push_back(nk::FieldId::IntervalBasePose);
        for (auto field : {nk::FieldId::EnergyLedger, nk::FieldId::EnergyLedgerStatus,
                          nk::FieldId::PhysicsStageMetrics, nk::FieldId::ContactAuditCounts,
                          nk::FieldId::ContactAuditMetrics, nk::FieldId::EnvStatus}) fields_.push_back(field);
        manifest_ = Json::Object();
        manifest_.Set("schema_version", Json::Int(1));
        manifest_.Set("scope", Json::Str("Untimed quality replay; committed state after every physical interval"));
        const auto& cap = world.GetModel().capacities;
        manifest_.Set("environments", Json::Int(cap.env_count));
        manifest_.Set("substeps", Json::Int(cap.integration_substeps));
        manifest_.Set("particles_per_env", Json::Int(cap.particles_per_env));
        manifest_.Set("mpm_particles_per_env", Json::Int(world.GetModel().MpmParticlesPerEnv()));
        manifest_.Set("bodies_per_env", Json::Int(cap.bodies_per_env));
        manifest_.Set("links_per_env", Json::Int(cap.links_per_env));
        manifest_.Set("articulations_per_env", Json::Int(cap.articulations_per_env));
        manifest_.Set("policy_dt", Json::Float(config.dt));
        manifest_.Set("position_iterations", Json::Int(config.pos_iters));
        manifest_.Set("position_slop", Json::Float(config.pos_slop));
        manifest_.Set("position_beta", Json::Float(config.pos_beta));
        manifest_.Set("cloth_integrator", Json::Int(config.cloth_integrator));
        manifest_.Set("mpm_transfer_loss", Json::Str("weighted least-squares velocity residual; floating-point transfer defects remain in the energy residual"));
        Json gravity = Json::Array();
        for (float value : config.gravity) gravity.PushBack(Json::Float(value));
        manifest_.Set("gravity", std::move(gravity));
        const auto& particles = world.GetModel().particles;
        Json grid = Json::Object(), origin = Json::Array(), dims = Json::Array(), floor = Json::Array();
        for (float value : {particles.mpm_grid_min.x, particles.mpm_grid_min.y, particles.mpm_grid_min.z})
            origin.PushBack(Json::Float(value));
        for (uint32_t value : particles.mpm_grid_dims) dims.PushBack(Json::Int(value));
        for (float value : {particles.mpm_floor_normal.x, particles.mpm_floor_normal.y, particles.mpm_floor_normal.z})
            floor.PushBack(Json::Float(value));
        grid.Set("origin", std::move(origin));
        grid.Set("dims", std::move(dims));
        grid.Set("dx", Json::Float(particles.mpm_cell_size));
        grid.Set("nodes_per_env", Json::Int(cap.mpm_grid_nodes_per_env));
        grid.Set("lattices", Json::Int(nk::kMpmLattices));
        grid.Set("floor_normal", std::move(floor));
        grid.Set("floor_d", Json::Float(particles.mpm_floor_d));
        grid.Set("floor_friction", Json::Float(particles.mpm_floor_friction));
        manifest_.Set("mpm_grid", std::move(grid));
        manifest_.Set("initial_fields", WriteFields(world, directory_ / "initial.bin", StateFields(true)));
        std::vector<nk::FieldId> inputs;
        for (int i = 0; i < nk::kFieldCount; ++i) {
            const auto field = static_cast<nk::FieldId>(i);
            const auto layout = nk::LayoutOf(field);
            if (layout.owner == nk::FieldOwner::Model || layout.arena == nk::FieldArena::Persistent)
                inputs.push_back(field);
        }
        manifest_.Set("input_fields", WriteFields(world, directory_ / "inputs.bin", inputs));
        manifest_.Set("interval_fields", Layout(world, fields_));
        for (auto field : fields_)
            frame_bytes_ += cap.ElementCount(field) * nk::LayoutOf(field).elem_size;
        manifest_.Set("bytes_per_policy_step", Json::Int(frame_bytes_));
        manifest_.Set("contact_motion_policy", Json::Str("discrete_constraints"));
        last_fields_ = {nk::FieldId::DatParticleTruncationCount, nk::FieldId::DatParticleTruncationEnergy,
            nk::FieldId::DatParticleTruncationMomentum, nk::FieldId::DatBodyTruncationCount,
            nk::FieldId::DatBodyTruncationEnergy, nk::FieldId::DatJointTruncationCount,
            nk::FieldId::DatJointTruncationEnergy, nk::FieldId::DatQueryLimitCount};
        manifest_.Set("last_interval_fields", Layout(world, last_fields_));
        manifest_.Set("last_interval_scope", Json::Str("One sample per policy step: its final physical interval only"));
        uint64_t last_bytes = 0u;
        for (auto field : last_fields_) last_bytes += cap.ElementCount(field) * nk::LayoutOf(field).elem_size;
        manifest_.Set("last_interval_bytes_per_policy_step", Json::Int(last_bytes));
        last_output_.open(directory_ / "last_intervals.bin", std::ios::binary);
        fixture::Require(last_output_.is_open(), "cannot open last interval trace");
        output_.open(directory_ / "intervals.bin", std::ios::binary);
        fixture::Require(output_.is_open(), "cannot open interval trace");
        Save();
    }

    void Observe(nk::World& world) {
        if (directory_.empty()) return;
        Write(world, output_, fields_);
        Write(world, last_output_, last_fields_);
        ++steps_;
        if (steps_ % 25u == 0u) { output_.flush(); last_output_.flush(); Save(); }
    }

    void Close(bool replay_equal, bool replay_measured = true) {
        if (directory_.empty()) return;
        output_.close();
        fixture::Require(!output_.fail(), "cannot close interval trace");
        last_output_.close();
        fixture::Require(!last_output_.fail(), "cannot close last interval trace");
        closed_ = true;
        replay_equal_ = replay_equal;
        replay_measured_ = replay_measured;
        Save();
    }

private:
    static Json Layout(nk::World& world, const std::vector<nk::FieldId>& fields) {
        Json result = Json::Array();
        uint64_t offset = 0u;
        for (auto field : fields) {
            const auto layout = nk::LayoutOf(field);
            const uint64_t count = world.GetModel().capacities.ElementCount(field);
            Json item = Json::Object();
            item.Set("name", Json::Str(nk::FieldName(field)));
            item.Set("offset", Json::Int(offset));
            item.Set("element_count", Json::Int(count));
            item.Set("element_bytes", Json::Int(layout.elem_size));
            result.PushBack(std::move(item));
            offset += count * layout.elem_size;
        }
        return result;
    }

    static void Write(nk::World& world, std::ofstream& output, const std::vector<nk::FieldId>& fields) {
        for (auto field : fields) {
            const auto layout = nk::LayoutOf(field);
            const uint64_t bytes = world.GetModel().capacities.ElementCount(field) * layout.elem_size;
            if (!bytes) continue;
            std::vector<uint8_t> values(bytes);
            const auto status = layout.owner == nk::FieldOwner::Model
                ? world.GetModel().DownloadFieldStatus(field, values.data(), bytes)
                : world.GetData().DownloadFieldStatus(field, values.data(), bytes);
            fixture::Require(status == phi::Status::Ok, "interval trace download failed");
            output.write(reinterpret_cast<const char*>(values.data()), values.size());
        }
        fixture::Require(output.good(), "cannot write interval trace");
    }

    static Json WriteFields(nk::World& world, const std::filesystem::path& path,
                            const std::vector<nk::FieldId>& fields) {
        std::ofstream output(path, std::ios::binary);
        fixture::Require(output.is_open(), "cannot open interval input trace");
        Write(world, output, fields);
        return Layout(world, fields);
    }

    void Save() {
        Json manifest = manifest_;
        manifest.Set("status", Json::Str(closed_ ? "closed" : "recording"));
        manifest.Set("policy_steps", Json::Int(steps_));
        if (closed_) manifest.Set("timed_replay_bit_equal",
            replay_measured_ ? Json::Bool(replay_equal_) : Json::Null());
        std::ofstream output(directory_ / "manifest.json");
        output << manifest.Dump() << '\n';
        fixture::Require(output.good(), "cannot write interval trace manifest");
    }

    std::filesystem::path directory_;
    std::vector<nk::FieldId> fields_;
    std::vector<nk::FieldId> last_fields_;
    std::ofstream output_;
    std::ofstream last_output_;
    Json manifest_;
    uint64_t frame_bytes_ = 0u;
    uint32_t steps_ = 0u;
    bool closed_ = false, replay_equal_ = false, replay_measured_ = false;
};

inline Json StateDifferences(nk::World& world, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    fixture::Require(a.size() == b.size(), "state extent changed during replay");
    Json differences = Json::Array();
    size_t offset = 0u;
    for (const auto field : StateFields(true)) {
        const size_t bytes = world.GetModel().capacities.ElementCount(field) * nk::LayoutOf(field).elem_size;
        size_t unequal = 0u;
        for (size_t i = 0u; i < bytes; ++i) unequal += a[offset + i] != b[offset + i];
        if (unequal != 0u) {
            Json item = Json::Object();
            item.Set("field_id", Json::Int(static_cast<uint32_t>(field)));
            item.Set("different_bytes", Json::Int(unequal));
            item.Set("field_bytes", Json::Int(bytes));
            differences.PushBack(std::move(item));
        }
        offset += bytes;
    }
    return differences;
}

inline std::vector<uint32_t> MismatchedReplicas(nk::World& world, const std::vector<uint8_t>& state) {
    const auto& capacities = world.GetModel().capacities;
    std::vector<bool> mismatch(capacities.env_count, false);
    size_t offset = 0u;
    for (const auto field : kPhysicalFields) {
        const size_t bytes = capacities.ElementCount(field) * nk::LayoutOf(field).elem_size;
        fixture::Require(bytes % capacities.env_count == 0u && bytes <= state.size() - offset,
                         "invalid environment state extent");
        const size_t stride = bytes / capacities.env_count;
        if (stride != 0u) {
            for (uint32_t env = 1u; env < capacities.env_count; ++env)
                mismatch[env] = mismatch[env] ||
                    std::memcmp(state.data() + offset, state.data() + offset + env * stride, stride) != 0;
        }
        offset += bytes;
    }
    fixture::Require(offset == state.size(), "incomplete environment state comparison");
    std::vector<uint32_t> result;
    for (uint32_t env = 1u; env < capacities.env_count; ++env)
        if (mismatch[env]) result.push_back(env);
    return result;
}

inline std::vector<uint32_t> MaskedResetMismatches(nk::World& world,
    const std::vector<uint8_t>& initial, const std::vector<uint8_t>& stepped,
    const std::vector<uint8_t>& reset, const std::vector<uint32_t>& selected) {
    const auto& cap = world.GetModel().capacities;
    std::vector<bool> mismatch(cap.env_count, false);
    size_t offset = 0u;
    for (const auto field : kPhysicalFields) {
        const size_t bytes = cap.ElementCount(field) * nk::LayoutOf(field).elem_size;
        const size_t stride = bytes / cap.env_count;
        for (uint32_t env = 0u; env < cap.env_count; ++env) {
            const auto& expected = std::binary_search(selected.begin(), selected.end(), env) ? initial : stepped;
            const size_t start = offset + size_t{env} * stride;
            mismatch[env] = mismatch[env] ||
                std::memcmp(reset.data() + start, expected.data() + start, stride) != 0;
        }
        offset += bytes;
    }
    std::vector<uint32_t> result;
    for (uint32_t env = 0u; env < cap.env_count; ++env)
        if (mismatch[env]) result.push_back(env);
    return result;
}

inline uint64_t UpdateDigest(uint64_t hash, const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0u; i < size; ++i) { hash ^= bytes[i]; hash *= 1099511628211ull; }
    return hash;
}

inline std::string FormatDigest(uint64_t hash) {
    std::ostringstream output;
    output << std::hex << std::setfill('0') << std::setw(16) << hash;
    return output.str();
}

inline std::string Digest(const std::vector<uint8_t>& bytes) {
    return FormatDigest(UpdateDigest(14695981039346656037ull, bytes.data(), bytes.size()));
}

inline Json Distribution(std::vector<double> values) {
    Json output = Json::Object();
    std::sort(values.begin(), values.end());
    const auto quantile = [&](double q) {
        const double rank = q * static_cast<double>(values.size() - 1u);
        const auto low = static_cast<size_t>(rank);
        return values[low] + (values[std::min(low + 1u, values.size() - 1u)] - values[low]) * (rank - static_cast<double>(low));
    };
    output.Set("count", Json::Int(values.size()));
    double sum = 0.0;
    for (double value : values) sum += value;
    output.Set("mean_us", Json::Float(sum / static_cast<double>(values.size())));
    output.Set("p50_us", Json::Float(quantile(0.5)));
    output.Set("p95_us", Json::Float(quantile(0.95)));
    output.Set("p99_us", Json::Float(quantile(0.99)));
    output.Set("min_us", Json::Float(values.front()));
    output.Set("max_us", Json::Float(values.back()));
    return output;
}

inline Json Memory(nk::World& world) {
    Json memory = Json::Object(), fields = Json::Array();
    uint64_t model_bytes = 0u, arena_bytes[nk::Arena::kArenaCount]{};
    world.GetModel().ComputeModelSegments(&model_bytes);
    nk::Arena::ComputeSegments(world.GetModel().capacities, arena_bytes);
    memory.Set("model_bytes", Json::Int(model_bytes));
    const uint64_t persistent = world.GetData().AllocatedBytes(nk::FieldArena::Persistent);
    const uint64_t workspace = world.GetData().AllocatedBytes(nk::FieldArena::Scratch);
    memory.Set("persistent_bytes", Json::Int(persistent));
    memory.Set("workspace_bytes", Json::Int(workspace));
    memory.Set("data_bytes", Json::Int(persistent + workspace));
    memory.Set("compact_layout_persistent_bytes", Json::Int(arena_bytes[0]));
    memory.Set("compact_layout_workspace_bytes", Json::Int(arena_bytes[1]));
    memory.Set("allocation_scope", Json::Str("retained arenas plus dedicated replacement buffers; excludes backend plans and renderer storage"));
    memory.Set("state_sensor_bytes", Json::Int(world.StateSensors().StorageBytes()));
    for (const auto& segment : world.GetData().Segments()) {
        Json item = Json::Object();
        item.Set("field_id", Json::Int(static_cast<uint32_t>(segment.field)));
        item.Set("name", Json::Str(nk::FieldName(segment.field)));
        item.Set("arena", Json::Int(segment.arena));
        item.Set("bytes", Json::Int(segment.bytes));
        item.Set("offset", Json::Int(segment.offset));
        fields.PushBack(std::move(item));
    }
    memory.Set("fields", std::move(fields));
    return memory;
}

inline Json Histogram(const std::map<uint32_t, uint64_t>& counts) {
    Json result = Json::Array();
    for (const auto& [size, count] : counts) {
        Json item = Json::Object();
        item.Set("size", Json::Int(size));
        item.Set("count", Json::Int(count));
        result.PushBack(std::move(item));
    }
    return result;
}

}  // namespace nuka::perf::bench
