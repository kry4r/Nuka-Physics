#pragma once
// Benchmark state sensors, tactile arrays, and batched ray-traced sensor rendering.

#include "benchmark_state_trace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <vector>

#include "phi/articulation_contract.hpp"
#include "render/render_world.hpp"
#include "render/rt_adapter.hpp"
#include "render/sensor_backend.hpp"

namespace nuka::perf::bench {

inline void AttachStateSensors(nk::World& world, const Options& options) {
    if (!options.state_sensors) return;
    const auto& topology = world.GetModel().articulation;
    for (size_t articulation = 0u; articulation < topology.articulation_link_offset.size(); ++articulation) {
        nuka::sensor::StateSensorDesc desc;
        desc.mount = nuka::sensor::StateSensorMount::Link;
        desc.index = topology.articulation_link_offset[articulation];
        desc.latency = double{options.dt} * 2.0;
        desc.latency_jitter = double{options.dt} * 0.5;
        desc.dropout_probability = 0.1f;
        desc.seed = options.seed;
        for (auto& error : desc.errors) {
            error.error.noise_density = 0.01f;
            error.error.initial_bias_stddev = 0.02f;
            error.error.bias_random_walk = 0.002f;
            error.error.correlated_bias_stddev = 0.005f;
            error.error.correlation_time = 0.2f;
        }
        uint32_t id;
        for (auto kind : {nuka::sensor::StateSensorKind::Imu, nuka::sensor::StateSensorKind::FramePose,
                          nuka::sensor::StateSensorKind::LinearVelocity}) {
            desc.kind = kind;
            fixture::Require(world.AttachStateSensor(desc, &id) == phi::Status::Ok, "state sensor attachment failed");
        }
        const auto end = desc.index + topology.articulation_link_count[articulation];
        for (uint32_t link = desc.index; link < end; ++link) {
            const auto kind = static_cast<phi::ArticulationJointType>(topology.joint_type[link]);
            if (kind != phi::ArticulationJointType::Revolute && kind != phi::ArticulationJointType::Prismatic) continue;
            desc.kind = nuka::sensor::StateSensorKind::JointState;
            desc.index = link;
            fixture::Require(world.AttachStateSensor(desc, &id) == phi::Status::Ok, "joint sensor attachment failed");
            if (options.state_sensors >= 2u) {
                desc.kind = nuka::sensor::StateSensorKind::ForceTorque;
                fixture::Require(world.AttachStateSensor(desc, &id) == phi::Status::Ok, "load sensor attachment failed");
                desc.kind = nuka::sensor::StateSensorKind::ContactWrench;
                fixture::Require(world.AttachStateSensor(desc, &id) == phi::Status::Ok, "contact sensor attachment failed");
            }
            break;
        }
    }
}

inline void AttachTactileSensors(nk::World& world, const Options& options, const fixture::PreparedScene& prepared) {
    if (!options.tactile_grid) return;
    std::vector<nuka::math::Transform> poses(world.GetModel().capacities.links_per_env);
    fixture::Require(world.GetData().DownloadField(nk::FieldId::LinkPose, poses.data(),
        poses.size() * sizeof(poses[0])), "tactile mounting pose download failed");
    const auto inverse = poses.at(prepared.front_link).rotation.Conjugate();
    nuka::sensor::StateSensorDesc desc;
    desc.kind = nuka::sensor::StateSensorKind::Touch;
    desc.mount = nuka::sensor::StateSensorMount::Link;
    desc.index = prepared.front_link;
    desc.local_offset.position = prepared.link_geom_local.at(prepared.front_link).position;
    desc.local_offset.rotation = inverse;
    desc.tactile.size = {0.1f, 0.1f, 0.1f};
    desc.tactile.hysteresis_strength = 0.2f;
    desc.tactile.hysteresis_time = 0.03f;
    desc.latency = double{options.dt} * 2.0;
    desc.latency_jitter = double{options.dt} * 0.5;
    desc.dropout_probability = 0.1f;
    desc.seed = options.seed;
    for (auto& error : desc.errors) {
        error.error.noise_density = 0.01f;
        error.error.initial_bias_stddev = 0.02f;
        error.error.bias_random_walk = 0.002f;
        error.error.correlated_bias_stddev = 0.005f;
        error.error.correlation_time = 0.2f;
    }
    uint32_t id;
    fixture::Require(world.AttachStateSensor(desc, &id) == phi::Status::Ok, "touch volume attachment failed");
    desc.kind = nuka::sensor::StateSensorKind::Tactile;
    const auto origin = desc.local_offset.position;
    const float pitch = 0.1f / static_cast<float>(options.tactile_grid);
    desc.tactile.size = {0.5f * pitch, 0.5f * pitch, 0.1f};
    desc.tactile.spread_fraction = 0.3f;
    desc.tactile.spread_sigma = 0.005f;
    for (uint32_t y = 0u; y < options.tactile_grid; ++y) {
        for (uint32_t x = 0u; x < options.tactile_grid; ++x) {
            desc.local_offset.position = origin + inverse.Rotate({(static_cast<float>(x) + 0.5f) * pitch - 0.05f,
                (static_cast<float>(y) + 0.5f) * pitch - 0.05f, 0.0f});
            fixture::Require(world.AttachStateSensor(desc, &id) == phi::Status::Ok, "taxel attachment failed");
        }
    }
}

inline std::vector<uint8_t> StateSensorBytes(nk::World& world, bool include_tactile = true) {
    std::vector<uint8_t> bytes;
    if (!world.StateSensors().HasActive()) return bytes;
    nuka::sensor::StateSensorBankSnapshot snapshot;
    fixture::Require(world.StateSensors().Capture(&snapshot) == phi::Status::Ok, "sensor snapshot failed");
    for (const auto& channel : snapshot.sensors)
        if (channel.active && (include_tactile || !nuka::sensor::IsContactRegionSensor(channel.desc.kind)))
            bytes.insert(bytes.end(), channel.bytes.begin(), channel.bytes.end());
    const auto* times = reinterpret_cast<const uint8_t*>(snapshot.times.data());
    bytes.insert(bytes.end(), times, times + snapshot.times.size() * sizeof(double));
    return bytes;
}

inline constexpr nuka::math::Vec3 kClothAlbedo{0.06f, 0.48f, 0.34f};
inline constexpr nuka::math::Vec3 kMpmAlbedo{0.75f, 0.22f, 0.06f};

class PipelineSensor {
public:
    PipelineSensor(nk::World& physics, const fixture::SceneVisuals& visuals,
                   const Options& options) : options_(options) {
        const auto world = nuka::render::BuildRenderWorld(visuals.scene.Ecs(), visuals.scene_map);
        nuka::render::SensorSceneDesc desc;
        desc.scene = nuka::render::RenderWorldToTwoLevelScene(world);
        fixture::Require(!world.instances.empty(), "no sensor geometry");
        for (const auto& instance : world.instances) {
            phi::InstanceScatterRow row;
            row.kind = static_cast<uint32_t>(instance.pose_source.kind);
            row.row = instance.pose_source.row;
            const auto& pose = instance.cached_visual_local;
            const float values[] = {pose.position.x, pose.position.y, pose.position.z,
                                    pose.rotation.w, pose.rotation.x, pose.rotation.y, pose.rotation.z};
            std::copy(std::begin(values), std::end(values), row.cached_visual_local);
            desc.rows.push_back(row);
            desc.blas_id.push_back(instance.mesh_id);
            desc.material_id.push_back(instance.render_material_id < world.materials.size()
                ? instance.render_material_id : static_cast<uint32_t>(desc.scene.materials.size() - 1u));
        }
        desc.particles = {static_cast<const nuka::math::Vec3*>(physics.FieldPtr(nk::FieldId::ParticlePos)),
            physics.GetModel().capacities.particles_per_env, physics.EnvCount()};
        const auto& particles = physics.GetModel().particles;
        const auto append_material = [&](nuka::math::Vec3 color) {
            nuka::rt::Material material;
            material.albedo = color;
            const auto id = static_cast<uint32_t>(desc.scene.materials.size());
            desc.scene.materials.push_back(material);
            return id;
        };
        const auto cloth_material = append_material(kClothAlbedo), mpm_material = append_material(kMpmAlbedo);
        for (const auto& info : particles.surface_info) {
            nuka::rt::ParticleSurfaceBinding surface;
            const auto first = particles.surface_triangles.begin() + 3u * info.triangle_offset;
            surface.triangle_particles.assign(first, first + 3u * info.triangle_count);
            for (auto& vertex : surface.triangle_particles) vertex += info.vertex_offset;
            nuka::render::AppendParticleSurface(desc, std::move(surface), cloth_material);
        }
        for (const auto& info : visuals.material_surfaces) {
            nuka::rt::ParticleSurfaceBinding surface;
            surface.triangle_particles = info.triangles;
            surface.normal_offset = info.normal_offset;
            surface.smooth_iters = info.smooth_iters;
            surface.smooth_lambda = info.smooth_lambda;
            nuka::render::AppendParticleSurface(desc, std::move(surface), mpm_material);
        }
        for (uint32_t camera = 0u; camera < options_.render_sensors; ++camera) {
            nuka::scene::SensorDesc sensor;
            sensor.type = nuka::scene::SensorType::Camera;
            sensor.mount = nuka::scene::MountFrame::Base;
            const auto yaw = nuka::math::Quat::FromAxisAngle({0, 0, 1},
                6.28318530718f * static_cast<float>(camera) / static_cast<float>(options_.render_sensors));
            sensor.local_offset.position = yaw.Rotate({0.0f, -1.25f, 0.65f});
            sensor.local_offset.rotation = yaw * nuka::math::Quat::FromAxisAngle({1, 0, 0}, std::atan2(1.25f, 0.65f));
            sensor.cam.width = static_cast<uint16_t>(options_.render_width);
            sensor.cam.height = static_cast<uint16_t>(options_.render_height);
            sensor.cam.vfov_degrees = 50.0f;
            desc.sensors.push_back(sensor);
        }
        backend_ = nuka::render::CreateCudaSensorBackend();
        fixture::Require(backend_ != nullptr, "sensor backend unavailable");
        handle_ = backend_->BuildSensorScene(desc);
        fixture::Require(handle_ != nullptr, "sensor scene build failed");
        nuka::rt::SensorFidelityConfig fidelity;
        fidelity.spp = options_.render_samples;
        fidelity.shadow_samples = options_.render_shadows;
        fidelity.ao_samples = options_.render_ao;
        fidelity.ao_enabled = options_.render_ao != 0u;
        fidelity.seed = options_.seed;
        try {
            backend_->SetSensorFidelity(handle_, fidelity);
            if (options_.imaging_models) for (uint32_t camera = 0u; camera < options_.render_sensors; ++camera) {
                nuka::sensor::CameraResponse color;
                color.enabled = 1u;
                color.read_noise_electrons = 3.0f;
                color.row_noise_electrons = 1.0f;
                color.pixel_gain_stddev = 0.01f;
                color.dark_current = 25.0f;
                color.dark_doubling_temperature = 6.0f;
                color.temperature = 35.0f;
                color.seed = options_.seed;
                backend_->SetCameraResponse(handle_, camera, color);
                nuka::sensor::RangeResponse depth;
                depth.enabled = 1u;
                depth.distance_stddev = 0.0005f;
                depth.quadratic_stddev = 0.0001f;
                depth.quantization = 0.0005f;
                depth.return_photons = 1500.0f;
                depth.precision = 0.02f;
                depth.dropout_probability = 0.001f;
                depth.seed = options_.seed;
                backend_->SetRangeResponse(handle_, false, camera, depth);
            }
        } catch (...) {
            backend_->FreeSensorScene(handle_);
            handle_ = nullptr;
            throw;
        }
    }

    ~PipelineSensor() { if (handle_) backend_->FreeSensorScene(handle_); }

    void Render(nk::World& world) {
        phi::ScatterFkSource fk;
        fk.link_pose = world.FieldPtr(nk::FieldId::LinkPose);
        fk.body_pose = world.FieldPtr(nk::FieldId::BodyPose);
        fk.base_pose = world.FieldPtr(nk::FieldId::BasePose);
        fk.links_per_env = world.GetModel().capacities.links_per_env;
        fk.bodies_per_env = world.GetModel().capacities.bodies_per_env;
        fk.world_backend = world.Backend();
        std::vector<double> times(options_.envs);
        for (uint32_t env = 0u; env < options_.envs; ++env) times[env] = world.StateSensors().SimulationTime(env);
        backend_->SetSensorSampleTimes(handle_, times);
        backend_->RenderSensors(handle_, fk, options_.envs, options_.render_width, options_.render_height);
    }

    nuka::rt::SensorStateSnapshot Capture() const { return backend_->CaptureSensorState(handle_); }
    void Restore(const nuka::rt::SensorStateSnapshot& snapshot) { backend_->RestoreSensorState(handle_, snapshot); }

    std::vector<uint8_t> Output() const {
        const size_t pixels = size_t{options_.envs} * options_.render_sensors * options_.render_width * options_.render_height;
        std::vector<uint8_t> output;
        auto append = [&](const void* source, size_t bytes) {
            fixture::Require(source != nullptr, "missing sensor output");
            const size_t offset = output.size();
            output.resize(offset + bytes);
            CheckCuda(cudaMemcpy(output.data() + offset, source, bytes, cudaMemcpyDeviceToHost));
        };
        append(backend_->SensorColorDevice(handle_), pixels * 3u * sizeof(float));
        append(backend_->SensorDepthDevice(handle_), pixels * sizeof(float));
        append(backend_->SensorNormalDevice(handle_), pixels * 3u * sizeof(float));
        append(backend_->SensorAlbedoDevice(handle_), pixels * 3u * sizeof(float));
        append(backend_->SensorPrimDevice(handle_), pixels * sizeof(uint32_t));
        return output;
    }

private:
    const Options& options_;
    std::unique_ptr<nuka::render::SensorBackendI> backend_;
    nuka::render::SensorSceneHandle* handle_ = nullptr;
};

inline Json RenderMeasurements(nk::World& world, const fixture::SceneVisuals& visuals,
                               const Options& options, const std::vector<uint8_t>& expected_state) {
    struct ActiveBackendScope {
        phi::Backend* previous = phi::ActiveBackend();
        ~ActiveBackendScope() { phi::SetActiveBackend(previous); }
    } active_scope;
    phi::SetActiveBackend(world.Backend());
    const auto stream = phi::CudaBackendMainStream(reinterpret_cast<phi::CudaBackend*>(world.Backend()));
    size_t free_before = 0u, total_bytes = 0u;
    CheckCuda(cudaMemGetInfo(&free_before, &total_bytes));
    const auto create_start = Clock::now();
    PipelineSensor renderer(world, visuals, options);
    const double creation_ms = Milliseconds(create_start);
    fixture::Require(world.Reset() == phi::Status::Ok, "render replay reset failed");
    for (uint32_t i = 0u; i < options.warmup; ++i) Step(world, options);
    CheckCuda(cudaStreamSynchronize(stream));
    for (uint32_t i = 0u; i < options.render_warmup; ++i) renderer.Render(world);
    const auto measure = [&](bool coupled) {
        Events events(size_t{options.steps} * 3u);
        std::vector<double> physics, render, completion, wall;
        CheckCuda(cudaStreamSynchronize(stream));
        const auto batch_start = Clock::now();
        for (uint32_t i = 0u; i < options.steps; ++i) {
            const auto start = Clock::now();
            CheckCuda(cudaEventRecord(events.events[size_t{i} * 3u], stream));
            if (coupled) Step(world, options);
            CheckCuda(cudaEventRecord(events.events[size_t{i} * 3u + 1u], stream));
            renderer.Render(world);
            CheckCuda(cudaEventRecord(events.events[size_t{i} * 3u + 2u], stream));
            wall.push_back(Milliseconds(start) * 1000.0);
        }
        CheckCuda(cudaEventSynchronize(events.events.back()));
        const double wall_ms = Milliseconds(batch_start);
        for (uint32_t i = 0u; i < options.steps; ++i) {
            float p = 0.0f, r = 0.0f, c = 0.0f;
            CheckCuda(cudaEventElapsedTime(&p, events.events[size_t{i} * 3u], events.events[size_t{i} * 3u + 1u]));
            CheckCuda(cudaEventElapsedTime(&r, events.events[size_t{i} * 3u + 1u], events.events[size_t{i} * 3u + 2u]));
            CheckCuda(cudaEventElapsedTime(&c, events.events[size_t{i} * 3u], events.events[size_t{i} * 3u + 2u]));
            physics.push_back(p * 1000.0);
            render.push_back(r * 1000.0);
            completion.push_back(c * 1000.0);
        }
        Json result = Json::Object();
        if (coupled) result.Set("physics_gpu", Distribution(std::move(physics)));
        result.Set("render_gpu", Distribution(std::move(render)));
        result.Set("completion_gpu", Distribution(std::move(completion)));
        result.Set("host_submission", Distribution(std::move(wall)));
        result.Set("synchronized_wall_ms", Json::Float(wall_ms));
        result.Set("host_clock", Json::Str(Clock::Name()));
        result.Set("synchronized_wall_mean_us", Json::Float(wall_ms * 1000.0 / options.steps));
        return result;
    };
    Json result = Json::Object(), config = Json::Object();
    result.Set("creation_ms", Json::Float(creation_ms));
    result.Set("physics_to_sensor", measure(true));
    const bool coupled_state_equal = State(world) == expected_state;
    const auto coupled_output = renderer.Output();
    const auto replay_start = renderer.Capture();
    for (uint32_t i = 0u; i < options.render_warmup; ++i) renderer.Render(world);
    result.Set("render_only", measure(false));
    const auto output = renderer.Output();
    const bool repeated_output_equal = output == coupled_output;
    const bool render_state_equal = State(world) == expected_state;
    renderer.Restore(replay_start);
    for (uint32_t i = 0u; i < options.render_warmup + options.steps; ++i) renderer.Render(world);
    const bool replay_output_equal = renderer.Output() == output;
    const size_t pixels = size_t{options.envs} * options.render_sensors * options.render_width * options.render_height;
    const size_t geometry_offset = pixels * 4u * sizeof(float);
    const bool geometry_output_equal = std::equal(output.begin() + geometry_offset, output.end(),
                                                   coupled_output.begin() + geometry_offset);
    uint64_t hits = 0u, cloth_pixels = 0u, mpm_pixels = 0u;
    bool finite = true;
    for (size_t i = 0u; i < pixels * 10u; ++i) {
        float value;
        std::memcpy(&value, output.data() + i * sizeof(float), sizeof(float));
        if (i >= pixels * 3u && i < pixels * 4u) finite &= std::isfinite(value) || value == std::numeric_limits<float>::infinity();
        else finite &= std::isfinite(value);
    }
    for (size_t i = 0u; i < pixels; ++i) {
        uint32_t prim;
        std::memcpy(&prim, output.data() + (pixels * 10u + i) * sizeof(uint32_t), sizeof(uint32_t));
        if (prim != ~0u) ++hits;
        nuka::math::Vec3 albedo;
        std::memcpy(&albedo, output.data() + (pixels * 7u + i * 3u) * sizeof(float), sizeof(albedo));
        if ((albedo - kClothAlbedo).LengthSq() < 1.0e-10f) ++cloth_pixels;
        if ((albedo - kMpmAlbedo).LengthSq() < 1.0e-10f) ++mpm_pixels;
    }
    if (!options.render_output.empty()) {
        std::ofstream file(options.render_output, std::ios::binary);
        file.write(reinterpret_cast<const char*>(output.data()), output.size());
        fixture::Require(file.good(), "cannot write sensor output");
    }
    size_t free_after = 0u;
    CheckCuda(cudaMemGetInfo(&free_after, &total_bytes));
    result.Set("resident_device_delta_bytes", Json::Int(static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after)));
    result.Set("memory_scope", Json::Str("cudaMemGetInfo resident delta; allocation peak requires separate profiling"));
    config.Set("cameras_per_env", Json::Int(options.render_sensors));
    config.Set("width", Json::Int(options.render_width));
    config.Set("height", Json::Int(options.render_height));
    config.Set("samples", Json::Int(options.render_samples));
    config.Set("shadow_samples", Json::Int(options.render_shadows));
    config.Set("ao_samples", Json::Int(options.render_ao));
    config.Set("seed", Json::Int(options.seed));
    config.Set("warmup_frames", Json::Int(options.render_warmup));
    config.Set("imaging_models", Json::Int(options.imaging_models));
    result.Set("config", std::move(config));
    result.Set("geometry_scope", Json::Str("same cook's SceneIR and SceneMap; particle collision surfaces and an MPM lattice boundary skin follow live particles on the public batched sensor path"));
    result.Set("boundary", Json::Str("physics-to-sensor uses live per-step poses and particle positions; render-only repeats its final world; both complete all AOVs on device; output download is untimed"));
    result.Set("output_layout", Json::Str("env-camera-major color f32x3, depth f32, normal f32x3, albedo f32x3, prim u32"));
    result.Set("output_fnv1a64", Json::Str(Digest(output)));
    result.Set("hit_pixels", Json::Int(hits));
    result.Set("vbd_visible_pixels", Json::Int(cloth_pixels));
    result.Set("mpm_visible_pixels", Json::Int(mpm_pixels));
    const bool material_visible = options.scene != "robot-rigid-mpm-cloth" || (cloth_pixels > 0u && mpm_pixels > 0u);
    result.Set("material_visible", Json::Bool(material_visible));
    result.Set("finite", Json::Bool(finite));
    result.Set("coupled_state_equal", Json::Bool(coupled_state_equal));
    result.Set("render_state_equal", Json::Bool(render_state_equal));
    result.Set("repeated_output_equal", Json::Bool(repeated_output_equal));
    result.Set("replay_output_equal", Json::Bool(replay_output_equal));
    result.Set("geometry_output_equal", Json::Bool(geometry_output_equal));
    const bool expected_frame_change = options.imaging_models ? !repeated_output_equal : repeated_output_equal;
    result.Set("valid", Json::Bool(finite && hits > 0u && material_visible && coupled_state_equal && render_state_equal &&
        replay_output_equal && geometry_output_equal && expected_frame_change));
    return result;
}

}  // namespace nuka::perf::bench
