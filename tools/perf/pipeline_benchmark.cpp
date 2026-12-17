// End-to-end physics, sensor, and render pipeline benchmark runner.

#include "benchmark_acceptance.hpp"
#include "benchmark_options.hpp"
#include "benchmark_sensors.hpp"
#include "benchmark_state_trace.hpp"
#include "pipeline_physics_acceptance.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using namespace nuka::perf::bench;

Json Run(const Options& options) {
    StreamOwner caller;
    DeviceOwner owner;
    nuka_device_desc_t desc{};
    desc.cuda_stream = caller.stream;
    desc.backend_selection_layer_enabled = 1u;
    fixture::Require(nuka_device_create(&desc, &owner.device) == NUKA_RESULT_OK, "no physics device");
    auto* record = nuka::c_abi::DeviceTable().Get(owner.device);
    auto* device = record->phi_device;
    auto* backend = reinterpret_cast<phi::CudaBackend*>(record->backend);
    CheckCuda(cudaSetDevice(backend->device_id));
    const auto stream = phi::CudaBackendMainStream(backend);
    auto config = fixture::Cfg();
    config.dt = options.dt;
    config.substeps = options.substeps;
    config.vel_iters = static_cast<uint16_t>(options.velocity_iterations);
    config.velocity_iterations_override = options.velocity_iterations_explicit;
    const bool four_systems = options.scene == "robot-rigid-mpm-cloth";
    const auto scene_path = options.scene == "robot-cloth-fluid" || four_systems
        ? std::filesystem::path(NUKA_SOURCE_DIR) / "examples/scenes/go2_stand.usda"
        : std::filesystem::path(options.scene);
    const auto prepare_start = Clock::now();
    const auto fixture_config = fixture::Cfg();
    const auto prepared = fixture::Prepare(scene_path, device, record->backend, fixture_config);
    const double preparation_ms = Milliseconds(prepare_start);
    const auto cook_start = Clock::now();
    fixture::SceneVisuals visuals;
    auto model = four_systems ? fixture::CookMpmPrepared(prepared, options.envs, &visuals,
        options.mpm_implicit_stress != 0u, options.mpm_grid_refinement)
                             : fixture::CookPrepared(prepared, options.envs, true, options.cloth_nx, &visuals);
    const auto slots = uint64_t{model.capacities.max_contacts_per_env} * options.capacity_scale;
    const auto rows = slots * nk::kPairDrivenRowsPerSlot;
    fixture::Require(rows * options.envs <= std::numeric_limits<int>::max(), "contact capacity exceeds index range");
    if (options.capacity_scale != 1u) {
        model.capacities.max_contacts_per_env = static_cast<uint32_t>(slots);
        model.capacities.max_rows_per_env = static_cast<uint32_t>(rows);
    }
    const double cook_ms = Milliseconds(cook_start);
    const auto create_start = Clock::now();
    nk::World world(std::move(model), options.envs, device, record->backend, config);
    fixture::Require(world.Ready(), world.CreationError());
    AttachStateSensors(world, options);
    AttachTactileSensors(world, options, prepared);
    fixture::Require(world.FieldPtr(nk::FieldId::ContactForce) != nullptr, "contact readout unavailable");
    CheckCuda(cudaStreamSynchronize(stream));
    const double creation_ms = Milliseconds(create_start);
    const auto initial = State(world, false);
    fixture::Require(MismatchedReplicas(world, initial).empty(), "benchmark inputs are not identical replicas");

    double capture_ms = 0.0, warmup_ms = 0.0, submission_ms = 0.0, wall_ms = 0.0;
    float gpu_ms = 0.0f;
    std::vector<double> host_us(options.steps), gpu_us(options.steps);
    std::vector<uint8_t> timed_state, timed_sensors;
    Json timed_memory = Json::Null(), render_measurements = Json::Null();
    bool render_valid = true;
    if (!options.quality_only) {
        if (options.execution == "graph") {
            const auto capture_start = Clock::now();
            Step(world, options);
            CheckCuda(cudaStreamSynchronize(stream));
            capture_ms = Milliseconds(capture_start);
            fixture::Require(world.Reset() == phi::Status::Ok, "reset after capture failed");
        }
        const auto warmup_start = Clock::now();
        for (uint32_t i = 0; i < options.warmup; ++i) Step(world, options);
        CheckCuda(cudaStreamSynchronize(stream));
        warmup_ms = Milliseconds(warmup_start);

        Events events(size_t{options.steps} * 2u + 2u);
        const auto timed_start = Clock::now();
        CheckCuda(cudaEventRecord(events.events.front(), stream));
        const auto submit_start = Clock::now();
        for (uint32_t i = 0; i < options.steps; ++i) {
            CheckCuda(cudaEventRecord(events.events[size_t{i} * 2u + 1u], stream));
            const auto host_start = Clock::now();
            Step(world, options);
            host_us[i] = Milliseconds(host_start) * 1000.0;
            CheckCuda(cudaEventRecord(events.events[size_t{i} * 2u + 2u], stream));
        }
        CheckCuda(cudaEventRecord(events.events.back(), stream));
        submission_ms = Milliseconds(submit_start);
        CheckCuda(cudaEventSynchronize(events.events.back()));
        wall_ms = Milliseconds(timed_start);
        CheckCuda(cudaEventElapsedTime(&gpu_ms, events.events.front(), events.events.back()));
        for (uint32_t i = 0; i < options.steps; ++i) {
            float elapsed = 0.0f;
            CheckCuda(cudaEventElapsedTime(&elapsed, events.events[size_t{i} * 2u + 1u],
                                          events.events[size_t{i} * 2u + 2u]));
            gpu_us[i] = static_cast<double>(elapsed) * 1000.0;
        }
        timed_state = State(world);
        timed_sensors = StateSensorBytes(world);
        timed_memory = Memory(world);
        if (options.render_sensors != 0u) {
            render_measurements = RenderMeasurements(world, visuals, options, timed_state);
            render_valid = render_measurements.At("valid").AsBool();
        }
    }

    const auto quality_start = Clock::now();
    nuka::perf::PipelinePhysicsAcceptance physics_acceptance(world);
    fixture::Require(world.Reset() == phi::Status::Ok, "quality replay reset failed");
    const bool reset_equal = State(world, false) == initial;
    IntervalStateTrace interval_trace(world, options.interval_output, config);
    std::vector<uint32_t> status(options.envs);
    uint32_t status_union = 0u;
    std::vector<uint32_t> status_first_failure_step_by_env(options.envs, 0u);
    std::vector<uint32_t> status_first_failure_flags_by_env(options.envs, 0u);
    const auto& caps = world.GetModel().capacities;
    std::vector<nk::NkRow> rows_host(size_t{caps.max_rows_per_env} * options.envs);
    std::vector<float> impulses(rows_host.size());
    CouplingAcceptance coupling_acceptance(options.envs, four_systems);
    const size_t wrench_bytes = caps.ElementCount(nk::FieldId::LinkContactWrench) *
                                nk::LayoutOf(nk::FieldId::LinkContactWrench).elem_size;
    std::vector<float> wrench(wrench_bytes / sizeof(float));
    std::ofstream wrench_output;
    if (!options.wrench_output.empty()) {
        wrench_output.open(options.wrench_output, std::ios::binary);
        fixture::Require(wrench_output.is_open(), "cannot open wrench output");
    }
    uint64_t wrench_hash = 14695981039346656037ull;
    bool wrench_finite = true;
    Json workload_samples = Json::Array(), vbd_samples = Json::Array();
    bool solver_workload_valid = true;
    VbdAcceptance vbd_acceptance;
    for (uint32_t i = 0; i < options.warmup + options.steps; ++i) {
        Step(world, options);
        physics_acceptance.Observe(world, i + 1u);
        interval_trace.Observe(world);
        fixture::Require(world.GetData().DownloadField(nk::FieldId::EnvStatus, status.data(),
                         status.size() * sizeof(uint32_t)), "status download failed");
        bool first_failure_step = false;
        for (uint32_t env = 0u; env < status.size(); ++env) {
            const uint32_t flags = status[env];
            status_union |= flags;
            if (flags != 0u && status_first_failure_step_by_env[env] == 0u) {
                status_first_failure_step_by_env[env] = i + 1u;
                status_first_failure_flags_by_env[env] = flags;
                first_failure_step = true;
            }
        }
        fixture::Require(world.GetData().DownloadField(nk::FieldId::LinkContactWrench,
                         wrench.data(), wrench_bytes), "link wrench download failed");
        for (float value : wrench) wrench_finite &= std::isfinite(value);
        wrench_hash = UpdateDigest(wrench_hash, wrench.data(), wrench_bytes);
        if (wrench_output.is_open()) {
            wrench_output.write(reinterpret_cast<const char*>(wrench.data()), wrench_bytes);
            fixture::Require(wrench_output.good(), "cannot write wrench output");
        }
        auto vbd_quality = VbdQuality(world, i + 1u);
        vbd_acceptance.Observe(vbd_quality);
        fixture::Require(world.GetData().DownloadField(nk::FieldId::Urows, rows_host.data(),
                         rows_host.size() * sizeof(nk::NkRow)), "row download failed");
        fixture::Require(world.GetData().DownloadField(nk::FieldId::Lambda, impulses.data(),
                         impulses.size() * sizeof(float)), "impulse download failed");
        physics_acceptance.ObserveRows(world, rows_host, impulses, i + 1u);
        coupling_acceptance.Observe(world, rows_host, impulses, i + 1u, i >= options.warmup);
        const bool periodic_sample =
            i >= options.warmup && (i % 25u == 0u || i + 1u == options.warmup + options.steps);
        if (first_failure_step || periodic_sample) {
            auto sample = SolverWorkload(world, rows_host, i + 1u);
            if (sample.At("schedule_type").AsString() == "block_csr") {
                fixture::Require(sample.Has("valid"), "block workload validity coverage is missing");
                solver_workload_valid &= sample.At("valid").AsBool();
            }
            workload_samples.PushBack(std::move(sample));
        }
        if (periodic_sample) vbd_samples.PushBack(std::move(vbd_quality));
    }
    const auto replay_state = State(world);
    interval_trace.Close(timed_state == replay_state, !options.quality_only);
    const auto replay_sensors = StateSensorBytes(world);
    const auto replay_existing_sensors = StateSensorBytes(world, false);
    bool finite = true;
    const auto physical_state = State(world, false);
    const auto mismatched_envs = MismatchedReplicas(world, physical_state);
    for (size_t offset = 0; offset + sizeof(float) <= physical_state.size(); offset += sizeof(float)) {
        float value = 0.0f;
        std::memcpy(&value, physical_state.data() + offset, sizeof(float));
        finite &= std::isfinite(value);
    }
    if (!options.state_output.empty()) {
        std::ofstream output(options.state_output, std::ios::binary);
        output.write(reinterpret_cast<const char*>(replay_state.data()), replay_state.size());
        fixture::Require(output.good(), "cannot write state output");
    }
    if (options.quality_only && options.render_sensors != 0u) {
        render_measurements = RenderMeasurements(world, visuals, options, replay_state);
        render_valid = render_measurements.At("valid").AsBool();
    }
    const std::vector<uint32_t> reset_envs{0u};
    fixture::Require(world.Reset(reset_envs) == phi::Status::Ok, "masked reset failed");
    const auto masked_reset_errors = MaskedResetMismatches(world, initial, physical_state,
                                                           State(world, false), reset_envs);
    const double quality_ms = Milliseconds(quality_start);

    Json result = Json::Object(), execution = Json::Object(), timing = Json::Object();
    result.Set("schema_version", Json::Int(4));
    result.Set("scene", Json::Str(options.scene));
    Json configuration = Json::Object();
    configuration.Set("envs", Json::Int(options.envs));
    configuration.Set("quality_only", Json::Bool(options.quality_only != 0u));
    configuration.Set("dt", Json::Float(options.dt));
    configuration.Set("substeps", Json::Int(options.substeps));
    configuration.Set("mpm_substeps", Json::Int(world.GetModel().particles.mpm_substeps));
    configuration.Set("mpm_grid_refinement", Json::Int(options.mpm_grid_refinement));
    configuration.Set("mpm_particles_per_env", Json::Int(world.GetModel().MpmParticlesPerEnv()));
    Json mpm_stress = Json::Object();
    mpm_stress.Set("requested", Json::Bool(options.mpm_implicit_stress != 0u));
    mpm_stress.Set("actual", Json::Bool(caps.mpm_stress_cells_per_env != 0u));
    mpm_stress.Set("capacity", Json::Int(caps.mpm_stress_cells_per_env));
    mpm_stress.Set("capacity_scope", Json::Str("reserved material point stress blocks per environment"));
    configuration.Set("mpm_implicit_stress", std::move(mpm_stress));
    configuration.Set("state_sensors", Json::Int(options.state_sensors));
    configuration.Set("tactile_grid", Json::Int(options.tactile_grid));
    configuration.Set("fixture_dt", Json::Float(fixture_config.dt));
    configuration.Set("fixture_substeps", Json::Int(fixture_config.substeps));
    configuration.Set("fixture_vel_iters", Json::Int(fixture_config.vel_iters));
    configuration.Set("cloth_surface_density_kg_m2", Json::Float(fixture::kClothSurfaceDensity));
    configuration.Set("hold_stiffness_Nm_rad", Json::Float(fixture::kHoldStiffness));
    configuration.Set("hold_damping_Nms_rad", Json::Float(fixture::kHoldDamping));
    configuration.Set("fixture_velocity_iterations_override", Json::Bool(fixture_config.velocity_iterations_override));
    configuration.Set("fixture_actual_iterations_status", Json::Str("unmeasured"));
    configuration.Set("seed", Json::Int(options.seed));
    configuration.Set("seed_usage", Json::Str("deterministic held control; optional sensor error and delivery randomization"));
    configuration.Set("vel_iters", Json::Int(config.vel_iters));
    configuration.Set("scene_source_path", Json::Str(std::filesystem::absolute(scene_path).string()));
    configuration.Set("actual_substeps", Json::Int(nk::Pipeline::SubstepCount(world.GetModel(), config)));
    Json solver = Json::Object(), solver_environment = Json::Object(), solve_calls = Json::Array();
    solver.Set("requested_velocity_iterations", Json::Int(options.velocity_iterations));
    solver.Set("request_explicit", Json::Bool(options.velocity_iterations_explicit));
    solver.Set("configured_velocity_iterations", Json::Int(config.vel_iters));
    solver.Set("velocity_iterations_override", Json::Bool(config.velocity_iterations_override));
    solver.Set("actual_velocity_iterations", Json::Int(world.GetPipeline().VelocityIterations()));
    solver.Set("actual_budget_scope", Json::Str("built pipeline budget per interval; individual solve calls are listed separately"));
    solver.Set("executed_iterations_status", Json::Str("unmeasured"));
    uint32_t solve_call_count = 0u;
    for (const auto& call : world.GetPipeline().Calls()) {
        Json solve = Json::Object();
        if (call.op == phi::NkOp::BlockDescentSolve) {
            const auto& params = *static_cast<const phi::BlockDescentSolveParams*>(call.params);
            solve.Set("solver", Json::Str("block_descent"));
            solve.Set("iterations", Json::Int(params.iterations));
            solve.Set("substep", Json::Int(params.substep_index));
            solve.Set("dt", Json::Float(params.dt));
            solve.Set("velocity_tolerance_m_s", Json::Float(params.velocity_tolerance));
            solve.Set("measures_contact_residual", Json::Bool(params.measure_contact_residual != 0u));
        } else continue;
        solve_calls.PushBack(std::move(solve));
        ++solve_call_count;
    }
    solver.Set("mode", Json::Str(solve_call_count == 0u ? "no_solve_calls" : "block_descent"));
    solver.Set("solve_call_count", Json::Int(solve_call_count));
    solver.Set("budget_priority", Json::Str(solve_call_count == 0u ? "no scheduled solve calls" :
        config.velocity_iterations_override ? "explicit world override" :
        std::getenv("NUKA_BLOCK_DESCENT_ITERATIONS") != nullptr ? "solver environment" : "solver default"));
    solver.Set("solve_calls", std::move(solve_calls));
    for (const char* key : {"NUKA_BLOCK_DESCENT_ITERATIONS", "NUKA_SOLVER_VEL_TOLERANCE"}) {
        const char* value = std::getenv(key);
        solver_environment.Set(key, value != nullptr ? Json::Str(value) : Json::Null());
    }
    solver.Set("environment", std::move(solver_environment));
    configuration.Set("solver", std::move(solver));
    configuration.Set("cloth_grid", Json::Int(options.cloth_nx));
    configuration.Set("capacity_scale", Json::Int(options.capacity_scale));
    configuration.Set("contact_slots_per_env", Json::Int(caps.max_contacts_per_env));
    configuration.Set("rows_per_env", Json::Int(caps.max_rows_per_env));
    configuration.Set("particles_per_env", Json::Int(caps.particles_per_env));
    configuration.Set("initial_state_fnv1a64", Json::Str(Digest(initial)));
    result.Set("config", std::move(configuration));
    execution.Set("mode", Json::Str(options.execution));
    execution.Set("stream", Json::Str("nonblocking caller"));
    const auto graph = world.GraphMetrics();
    execution.Set("graph_nodes", Json::Int(graph.nodes));
    execution.Set("graph_kernels", Json::Int(graph.kernels));
    execution.Set("graph_clears", Json::Int(graph.clears));
    execution.Set("graph_copies", Json::Int(graph.copies));
    execution.Set("graph_early_launch_dependencies", Json::Int(graph.early_launch_dependencies));
    execution.Set("graph_capture_lanes", Json::Int(graph.capture_lanes));
    execution.Set("graph_forked_operators", Json::Int(graph.forked_operators));
    execution.Set("warmup", Json::Int(options.warmup));
    execution.Set("steps", Json::Int(options.steps));
    execution.Set("boundary", Json::Str(options.quality_only ? "full physical quality replay; no timed pass" :
        "full physics pipeline with contact readout; held control; per-step GPU events; no timed D2H"));
    result.Set("execution", std::move(execution));
    if (!options.quality_only) {
        timing.Set("scene_preparation_ms", Json::Float(preparation_ms));
        timing.Set("host_clock", Json::Str(Clock::Name()));
        timing.Set("cook_ms", Json::Float(cook_ms));
        timing.Set("create_upload_ms", Json::Float(creation_ms));
        timing.Set("capture_first_execute_ms", Json::Float(capture_ms));
        timing.Set("warmup_ms", Json::Float(warmup_ms));
        timing.Set("host_submission_ms", Json::Float(submission_ms));
        timing.Set("gpu_completion_ms", Json::Float(gpu_ms));
        timing.Set("synchronized_wall_ms", Json::Float(wall_ms));
        timing.Set("gpu_to_host_duration_ratio", Json::Float(gpu_ms / wall_ms));
        timing.Set("batch_step_ms", Json::Float(static_cast<double>(gpu_ms) / options.steps));
        timing.Set("env_steps_per_s", Json::Float(static_cast<double>(options.envs) * options.steps * 1000.0 / wall_ms));
        timing.Set("amortized_env_step_us", Json::Float(gpu_ms * 1000.0 / options.steps / options.envs));
        timing.Set("rtf", Json::Float(static_cast<double>(options.dt) * options.steps * 1000.0 / gpu_ms));
    }
    timing.Set("quality_replay_ms", Json::Float(quality_ms));
    if (options.quality_only) {
        timing = Json::Object();
        timing.Set("status", Json::Str("unmeasured"));
        timing.Set("scope", Json::Str("quality-only run; no performance samples"));
        timing.Set("quality_replay_ms", Json::Float(quality_ms));
    }
    result.Set("timing", std::move(timing));
    Json per_tag = Json::Object();
    per_tag.Set("gpu_step", options.quality_only ? Json::Null() : Distribution(std::move(gpu_us)));
    per_tag.Set("host_step_submission", options.quality_only ? Json::Null() : Distribution(std::move(host_us)));
    result.Set("per_tag", std::move(per_tag));
    result.Set("memory", Memory(world));
    result.Set("timed_memory", timed_memory);
    Json sensors = Json::Object();
    sensors.Set("count", Json::Int(world.StateSensors().Count()));
    sensors.Set("timed_replay_bit_equal", options.quality_only ? Json::Null() : Json::Bool(timed_sensors == replay_sensors));
    sensors.Set("state_fnv1a64", Json::Str(Digest(replay_sensors)));
    sensors.Set("existing_state_fnv1a64", Json::Str(Digest(replay_existing_sensors)));
    sensors.Set("tactile_count", Json::Int(options.tactile_grid ? 1u + options.tactile_grid * options.tactile_grid : 0u));
    sensors.Set("scope", Json::Str(options.state_sensors >= 2u ?
        "IMU, pose and velocity per base; encoder, contact wrench and F/T on each articulation's first scalar joint" :
        "IMU, pose and velocity per base; encoder on each articulation's first scalar joint"));
    sensors.Set("update_period", Json::Int(1));
    sensors.Set("noise_density", Json::Float(0.01));
    sensors.Set("initial_bias_stddev", Json::Float(0.02));
    sensors.Set("bias_random_walk", Json::Float(0.002));
    sensors.Set("correlated_bias_stddev", Json::Float(0.005));
    sensors.Set("correlation_time", Json::Float(0.2));
    sensors.Set("latency", Json::Float(double{options.dt} * 2.0));
    sensors.Set("latency_jitter", Json::Float(double{options.dt} * 0.5));
    sensors.Set("dropout_probability", Json::Float(0.1));
    result.Set("state_sensors", std::move(sensors));
    Json workload = Json::Object();
    workload.Set("scope", Json::Str("untimed quality replay; actual solver schedule and owner coverage checked"));
    workload.Set("samples", std::move(workload_samples));
    workload.Set("valid", Json::Bool(solver_workload_valid));
    auto vbd_workload = VbdWorkload(world.GetModel());
    vbd_workload.Set("integrator", Json::Null());
    for (const auto& call : world.GetPipeline().Calls()) {
        if (call.op != phi::NkOp::ClothPredict) continue;
        const auto& params = *static_cast<const phi::ClothStepParams*>(call.params);
        vbd_workload.Set("integrator", Json::Int(params.integrator));
        break;
    }
    workload.Set("vbd", std::move(vbd_workload));
    result.Set("workload", std::move(workload));
    Json quality = Json::Object();
    quality.Set("finite", Json::Bool(finite));
    quality.Set("link_wrench_finite", Json::Bool(wrench_finite));
    quality.Set("link_wrench_trace_fnv1a64", Json::Str(FormatDigest(wrench_hash)));
    quality.Set("link_wrench_bytes_per_step", Json::Int(wrench_bytes));
    quality.Set("state_layout", Json::Str("physical fields including MPM F/C/plastic history, contact cache, link wrench"));
    quality.Set("env_status_union", Json::Int(status_union));
    Json first_failure_steps = Json::Array(), first_failure_flags = Json::Array();
    for (uint32_t env = 0u; env < options.envs; ++env) {
        first_failure_steps.PushBack(Json::Int(status_first_failure_step_by_env[env]));
        first_failure_flags.PushBack(Json::Int(status_first_failure_flags_by_env[env]));
    }
    quality.Set("status_first_failure_step_by_env", std::move(first_failure_steps));
    quality.Set("status_first_failure_flags_by_env", std::move(first_failure_flags));
    quality.Set("status_first_failure_scope",
                Json::Str("untimed quality replay including warmup; 1-based steps, zero step/flags means no observed failure"));
    quality.Set("reset_state_equal", Json::Bool(reset_equal));
    quality.Set("masked_reset_state_equal", Json::Bool(masked_reset_errors.empty()));
    Json masked_errors = Json::Array();
    for (uint32_t env : masked_reset_errors) masked_errors.PushBack(Json::Int(env));
    quality.Set("masked_reset_mismatch_envs", std::move(masked_errors));
    quality.Set("timed_replay_bit_equal", options.quality_only ? Json::Null() : Json::Bool(timed_state == replay_state));
    quality.Set("timed_replay_differences", options.quality_only ? Json::Null() : StateDifferences(world, timed_state, replay_state));
    quality.Set("state_fnv1a64", Json::Str(Digest(replay_state)));
    quality.Set("authoritative_state_fnv1a64", Json::Str(Digest(
        std::vector<uint8_t>(replay_state.begin(), replay_state.begin() + initial.size()))));
    quality.Set("authoritative_state_bytes", Json::Int(initial.size()));
    quality.Set("state_fields", StateLayout(world));
    quality.Set("replica_state_equal", Json::Bool(mismatched_envs.empty()));
    Json replica_errors = Json::Array();
    for (uint32_t env : mismatched_envs) replica_errors.PushBack(Json::Int(env));
    quality.Set("replica_mismatch_envs", std::move(replica_errors));
    const bool coupling_valid = coupling_acceptance.Valid();
    quality.Set("coupling_acceptance", coupling_acceptance.Report());
    quality.Set("vbd_samples", std::move(vbd_samples));
    quality.Set("vbd_acceptance", vbd_acceptance.Report());
    const auto physical_acceptance = physics_acceptance.Report(timed_state == replay_state, !options.quality_only);
    quality.Set("physical_acceptance", physical_acceptance);
    result.Set("quality", std::move(quality));
    if (options.render_sensors != 0u) {
        result.Set("render", std::move(render_measurements));
    }
    Json hardware = Json::Object();
    cudaDeviceProp properties{};
    CheckCuda(cudaGetDeviceProperties(&properties, backend->device_id));
    int driver = 0, runtime = 0;
    CheckCuda(cudaDriverGetVersion(&driver));
    CheckCuda(cudaRuntimeGetVersion(&runtime));
    hardware.Set("gpu", Json::Str(properties.name));
    hardware.Set("cuda_driver_api", Json::Int(driver));
    hardware.Set("cuda_runtime", Json::Int(runtime));
    hardware.Set("total_device_bytes", Json::Int(properties.totalGlobalMem));
    result.Set("hardware", std::move(hardware));
    Json validity = Json::Object(), unavailable = Json::Array();
    const bool valid = finite && wrench_finite && status_union == 0u && reset_equal && masked_reset_errors.empty() &&
                       (options.quality_only || timed_state == replay_state) &&
                       solver_workload_valid &&
                       coupling_valid && mismatched_envs.empty() && vbd_acceptance.Valid() && render_valid &&
                       (options.quality_only || timed_sensors == replay_sensors);
    validity.Set("valid", Json::Bool(valid));
    validity.Set("valid_scope", Json::Str("lifecycle/state/render/deformation/coupling workload contracts"));
    validity.Set("passes_full_physics_acceptance", physical_acceptance.At("passes_full_physics_acceptance"));
    validity.Set("physical_acceptance_status", physical_acceptance.At("status"));
    validity.Set("physical_acceptance_reason", Json::Str("quality.physical_acceptance separates observed violations from incomplete energy, analytic, external reference, convergence and independent CCD coverage"));
    Json failures = Json::Array();
    if (status_union != 0u) failures.PushBack(Json::Str("nonzero environment failure flags"));
    if (!solver_workload_valid) failures.PushBack(Json::Str("grid block coloring conflicts or lacks owner coverage"));
    if (vbd_acceptance.first_nonfinite_step != 0u) failures.PushBack(Json::Str("nonfinite particles in quality replay"));
    if (vbd_acceptance.first_pinned_failure_step != 0u) failures.PushBack(Json::Str("pinned particles moved or became nonfinite in quality replay"));
    if (vbd_acceptance.first_undefined_strain_step != 0u) failures.PushBack(Json::Str("cloth strain is undefined in quality replay"));
    if (vbd_acceptance.first_strain_failure_step != 0u) failures.PushBack(Json::Str("cloth length error exceeds the physical quality budget"));
    if (!coupling_valid) failures.PushBack(Json::Str("missing rows or positive impulse for a required system pair in the timed window of an environment"));
    if (!masked_reset_errors.empty()) failures.PushBack(Json::Str("masked reset changed unselected state or missed selected state"));
    if (!render_valid) failures.PushBack(Json::Str("sensor lifecycle, output or physics parity failed"));
    if (!options.quality_only && timed_sensors != replay_sensors) failures.PushBack(Json::Str("mounted sensor replay mismatch"));
    validity.Set("failures", std::move(failures));
    unavailable.PushBack(Json::Str("GPU clocks, source/binary SHA256 and process identity are collected by the sweep runner"));
    unavailable.PushBack(Json::Str("full energy balance, independent CCD, matched external references and convergence remain unmeasured; committed gap and multi-substep residual coverage may be incomplete"));
    validity.Set("unavailable", std::move(unavailable));
    result.Set("status", std::move(validity));
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    Json result;
    int exit_code = 0;
    try {
        options = Parse(argc, argv);
        result = Run(options);
        if (!result.At("status").At("valid").AsBool()) exit_code = 2;
    } catch (const std::exception& error) {
        result = Json::Object();
        result.Set("schema_version", Json::Int(4));
        Json status = Json::Object();
        status.Set("valid", Json::Bool(false));
        status.Set("valid_scope", Json::Str("lifecycle/state/render/deformation/coupling workload contracts"));
        status.Set("passes_full_physics_acceptance", Json::Bool(false));
        status.Set("physical_acceptance_status", Json::Str("unmeasured"));
        status.Set("physical_acceptance_reason", Json::Str("benchmark aborted before a complete physical acceptance report; see error"));
        status.Set("error", Json::Str(error.what()));
        result.Set("status", std::move(status));
        std::cerr << error.what() << '\n';
        exit_code = 1;
    }
    if (options.output == "-") std::cout << result.Dump() << '\n';
    else {
        std::ofstream output(options.output);
        output << result.Dump() << '\n';
        if (!output.good()) { std::cerr << "cannot write perf JSON\n"; return 1; }
    }
    return exit_code;
}
