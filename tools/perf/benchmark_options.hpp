#pragma once
// Benchmark CLI options, CUDA stream/event RAII owners, and stepping helper.

#include "measurement_clock.hpp"
#include "robot_cloth_fluid_scene.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "c_abi/handle_table.hpp"
#include "c_abi/internal.hpp"
#include "phi/backend_cuda/cuda_internal.cuh"
#include "scene/format/json.hpp"

namespace nuka::perf::bench {

namespace nk = ::nuka::nk;
namespace phi = ::nuka::phi;
namespace fixture = ::nuka::perf::fixture;
using Json = ::nuka::scene::json::Value;
using Clock = ::nuka::perf::MeasurementClock;

inline double Milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline void CheckCuda(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

struct Options {
    std::string scene = "robot-cloth-fluid", execution = "eager", output = "-", state_output, wrench_output;
    std::string interval_output;
    uint32_t envs = 1u, steps = 200u, warmup = 250u, seed = 20260908u;
    float dt = 1.0f / 240.0f;
    uint32_t capacity_scale = 1u;
    uint32_t substeps = 1u;
    uint32_t mpm_implicit_stress = 0u;
    uint32_t mpm_grid_refinement = 1u;
    uint32_t quality_only = 0u;
    uint32_t velocity_iterations = 48u;
    bool velocity_iterations_explicit = false;
    uint32_t state_sensors = 0u;
    uint32_t tactile_grid = 0u;
    uint32_t cloth_nx = fixture::kClothNx;
    uint32_t render_sensors = 0u, render_width = 256u, render_height = 256u;
    uint32_t render_samples = 4u, render_shadows = 4u, render_ao = 3u, render_warmup = 32u;
    uint32_t imaging_models = 0u;
    std::string render_output;
};

inline uint32_t ParseU32(const std::string& value) {
    size_t consumed = 0u;
    if (value.empty() || value.front() == '-') throw std::invalid_argument("invalid unsigned integer");
    const auto number = std::stoull(value, &consumed);
    if (consumed != value.size() || number > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("unsigned integer out of range");
    return static_cast<uint32_t>(number);
}

inline Options Parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag(argv[i]);
        if (++i == argc) throw std::invalid_argument("missing value for " + flag);
        const std::string value(argv[i]);
        if (flag == "--scene") options.scene = value;
        else if (flag == "--envs") options.envs = ParseU32(value);
        else if (flag == "--steps") options.steps = ParseU32(value);
        else if (flag == "--warmup") options.warmup = ParseU32(value);
        else if (flag == "--substeps") options.substeps = ParseU32(value);
        else if (flag == "--mpm-implicit-stress") options.mpm_implicit_stress = ParseU32(value);
        else if (flag == "--mpm-grid-refinement") options.mpm_grid_refinement = ParseU32(value);
        else if (flag == "--quality-only") options.quality_only = ParseU32(value);
        else if (flag == "--velocity-iterations") {
            options.velocity_iterations = ParseU32(value);
            options.velocity_iterations_explicit = true;
        }
        else if (flag == "--state-sensors") options.state_sensors = ParseU32(value);
        else if (flag == "--tactile-grid") options.tactile_grid = ParseU32(value);
        else if (flag == "--seed") options.seed = ParseU32(value);
        else if (flag == "--dt") {
            size_t consumed = 0u;
            options.dt = std::stof(value, &consumed);
            if (consumed != value.size()) throw std::invalid_argument("invalid timestep");
        }
        else if (flag == "--execution") options.execution = value;
        else if (flag == "--perf-json") options.output = value;
        else if (flag == "--state-output") options.state_output = value;
        else if (flag == "--interval-output") options.interval_output = value;
        else if (flag == "--wrench-output") options.wrench_output = value;
        else if (flag == "--capacity-scale") options.capacity_scale = ParseU32(value);
        else if (flag == "--cloth-grid") options.cloth_nx = ParseU32(value);
        else if (flag == "--render-sensors") options.render_sensors = ParseU32(value);
        else if (flag == "--render-width") options.render_width = ParseU32(value);
        else if (flag == "--render-height") options.render_height = ParseU32(value);
        else if (flag == "--render-samples") options.render_samples = ParseU32(value);
        else if (flag == "--render-shadows") options.render_shadows = ParseU32(value);
        else if (flag == "--render-ao") options.render_ao = ParseU32(value);
        else if (flag == "--render-warmup") options.render_warmup = ParseU32(value);
        else if (flag == "--imaging-models") options.imaging_models = ParseU32(value);
        else if (flag == "--render-output") options.render_output = value;
        else throw std::invalid_argument("unknown option " + flag);
    }
    if (options.envs == 0u || options.steps == 0u || options.capacity_scale == 0u || options.substeps == 0u ||
        options.mpm_grid_refinement == 0u ||
        options.velocity_iterations == 0u || options.velocity_iterations > UINT16_MAX ||
        (options.scene == "robot-rigid-mpm-cloth" && options.cloth_nx != fixture::kClothNx) ||
        options.state_sensors > 2u || options.imaging_models > 1u || options.mpm_implicit_stress > 1u ||
        options.quality_only > 1u ||
        uint64_t{options.tactile_grid} * options.tactile_grid + 1u > UINT32_MAX ||
        !(options.dt > 0.0f) || !std::isfinite(options.dt) ||
        uint64_t{options.steps} + options.warmup > std::numeric_limits<uint32_t>::max() ||
        (options.execution != "eager" && options.execution != "graph"))
        throw std::invalid_argument("invalid benchmark configuration");
    if (options.render_sensors != 0u && (options.render_width == 0u || options.render_height == 0u ||
        options.render_width > 65535u || options.render_height > 65535u || options.render_samples == 0u ||
        uint64_t{options.envs} * options.render_sensors >
            std::numeric_limits<uint32_t>::max() / options.render_width / options.render_height))
        throw std::invalid_argument("invalid render configuration");
    return options;
}

struct StreamOwner {
    cudaStream_t stream = nullptr;
    StreamOwner() { CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~StreamOwner() { (void)cudaStreamDestroy(stream); }
};

struct DeviceOwner {
    nuka_device_handle device = nullptr;
    ~DeviceOwner() { nuka_device_destroy(device); }
};

struct Events {
    std::vector<cudaEvent_t> events;
    explicit Events(size_t count) : events(count, nullptr) {
        try {
            for (auto& event : events) CheckCuda(cudaEventCreate(&event));
        } catch (...) {
            for (auto event : events) if (event) cudaEventDestroy(event);
            throw;
        }
    }
    ~Events() { for (auto event : events) if (event) cudaEventDestroy(event); }
};

inline void Step(nk::World& world, const Options& options) {
    const auto status = options.execution == "graph" ? world.StepPlanned() : world.Step().result;
    if (status != phi::Status::Ok) {
        const auto& error = world.LastExecutionError();
        throw std::runtime_error(options.execution + " step failed with status " +
                                 std::to_string(static_cast<unsigned>(status)) +
                                 ", op " + std::to_string(static_cast<unsigned>(error.failed_op)) +
                                 ", native " + std::to_string(error.native_code) + ": " + error.message);
    }
}

}  // namespace nuka::perf::bench
