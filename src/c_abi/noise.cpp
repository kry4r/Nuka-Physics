// Sensor observations keep measured values separate from the physics state.

#include "nuka/nuka_noise.h"

#include "c_abi/dlpack_table.hpp"
#include "c_abi/handle_table.hpp"
#include "c_abi/internal.hpp"
#include "c_abi/measurement_error.hpp"
#include "nk/model/generated/field_ids.hpp"
#include "nk/pipeline/world.hpp"
#include "sensor/noise/n2_domain_randomization.hpp"
#include "sensor/noise/noise_config.hpp"

#include <cstdint>
#include <cmath>
#include <exception>
#include <limits>
#include <new>
#include <vector>

namespace {

namespace noise = nuka::sensor::noise;

// Public field descriptors define the supported field indices.
bool FieldInRange(nuka_state_field_t field) {
    return nuka::c_abi::FindDlpackFieldRow(field) != nullptr;
}

nuka_result_t ResolveObservation(nuka_world_handle world, nuka::c_abi::WorldRecord& record,
    nuka_state_field_t field, nuka::sensor::Observation** observation, nuka_buffer_view_t* source) {
    const auto* descriptor = nuka::c_abi::FindDlpackFieldRow(field);
    if (!descriptor) return NUKA_RESULT_INVALID_ARG;
    if (descriptor->dtype != nuka::c_abi::kWireDtypeF32 ||
        descriptor->element_stride_bytes != sizeof(float)) return NUKA_RESULT_NOT_SUPPORTED;
    auto result = nuka_world_get_buffer_view(world, field, source);
    if (result != NUKA_RESULT_OK) return result;
    if (source->dtype != nuka::c_abi::kWireDtypeF32 ||
        source->element_stride_bytes != sizeof(float)) return NUKA_RESULT_NOT_SUPPORTED;
    if (!record.world) return NUKA_RESULT_NOT_SUPPORTED;
    const uint32_t env_count = record.world->EnvCount();
    if (!env_count || !source->element_count || source->element_count % env_count != 0u ||
        source->element_count > std::numeric_limits<uint32_t>::max()) return NUKA_RESULT_NOT_SUPPORTED;
    auto found = record.field_observations.find(field);
    if (found == record.field_observations.end()) {
        auto created = std::make_unique<nuka::sensor::Observation>();
        const auto status = created->Initialize(record.world->Backend(), env_count,
            static_cast<uint32_t>(source->element_count / env_count), static_cast<uint32_t>(field));
        if (status != nuka::phi::Status::Ok) return nuka::c_abi::MapStatusToResult(status);
        found = record.field_observations.emplace(field, std::move(created)).first;
    }
    *observation = found->second.get();
    return NUKA_RESULT_OK;
}

nuka_result_t ApplyPerEpisodeRandomization(
    nuka::c_abi::WorldRecord& record,
    const noise::DomainRandomizationConfig& cfg) {
    if (!cfg.enabled) return NUKA_RESULT_OK;
    if (!record.world || record.articulation_host.TotalLinkCount() == 0u)
        return NUKA_RESULT_NOT_SUPPORTED;
    if (record.device == nullptr) return NUKA_RESULT_NULL_HANDLE;

    auto params = nuka::c_abi::BuildDomainRandomizationParams(record, cfg, false);
    params.selection_mode = static_cast<uint32_t>(nuka::phi::EnvSelectionMode::All);
    const nuka::phi::Status status = record.world->ApplyDomainRandomization(params);
    if (status != nuka::phi::Status::Ok) return nuka::c_abi::MapStatusToResult(status);
    const nuka::phi::Status sync_status = record.world->Synchronize();
    if (sync_status != nuka::phi::Status::Ok) return nuka::c_abi::MapStatusToResult(sync_status);

    const noise::SampledRandomization sampled = noise::SampleEpisodeRandomization(cfg, 0u);
    record.step_options.gravity.z = record.dr_nominal_gravity_z + sampled.gravity_z_offset;
    return NUKA_RESULT_OK;
}

}  // namespace

namespace nuka::c_abi {

phi::ApplyDomainRandomizationParams BuildDomainRandomizationParams(
    WorldRecord& record, const sensor::noise::DomainRandomizationConfig& cfg,
    bool advance_episode) {
    if (!record.dr_baseline_captured) {
        record.dr_nominal_gravity_z = record.step_options.gravity.z;
        record.dr_baseline_captured = true;
    }
    phi::ApplyDomainRandomizationParams p{};
    p.param_mask = phi::kDrLinkMass | phi::kDrJointArmature |
                   phi::kDrContactFriction | phi::kDrContactSolref |
                   phi::kDrEnvGravity | phi::kDrRigidBodyMass;
    p.inertia_scale_mode = 0u;
    p.advance_episode = advance_episode ? 1u : 0u;
    p.enable_per_env_gravity = 1u;
    p.seed = cfg.seed;
    p.mass_mul = {cfg.mass_multiplier.lo, cfg.mass_multiplier.hi};
    p.friction_mul = {cfg.friction_multiplier.lo, cfg.friction_multiplier.hi};
    p.spin_roll_mul = {cfg.friction_multiplier.lo, cfg.friction_multiplier.hi};
    p.restitution_off = {cfg.restitution_offset.lo, cfg.restitution_offset.hi};
    p.solref_timeconst_mul = {1.0f, 1.0f};
    p.armature_off = {cfg.joint_armature_offset.lo, cfg.joint_armature_offset.hi};
    p.gravity_z_off = {cfg.gravity_z_offset.lo, cfg.gravity_z_offset.hi};
    p.nominal_gravity[0] = record.step_options.gravity.x;
    p.nominal_gravity[1] = record.step_options.gravity.y;
    p.nominal_gravity[2] = record.dr_nominal_gravity_z;
    return p;
}

}  // namespace nuka::c_abi

extern "C" {

nuka_result_t nuka_world_set_sensor_noise(nuka_world_handle world,
    nuka_state_field_t field, const nuka_sensor_noise_desc_t* desc) {
    if (!FieldInRange(field)) return NUKA_RESULT_INVALID_ARG;
    auto* record = nuka::c_abi::WorldTable().Get(world);
    if (!record) return NUKA_RESULT_NULL_HANDLE;
    try {
        nuka::sensor::ObservationConfig config;
        if (desc) {
            config.noise.kind = static_cast<noise::NoiseKind>(desc->kind);
            config.noise.param1 = desc->param1;
            config.noise.param2 = desc->param2;
            config.noise.seed = desc->seed;
        }
        if (!nuka::sensor::ValidObservationConfig(config)) return NUKA_RESULT_INVALID_ARG;
        if (!desc && record->field_observations.find(field) == record->field_observations.end())
            return NUKA_RESULT_OK;
        nuka_buffer_view_t source{};
        nuka::sensor::Observation* observation = nullptr;
        const auto result = ResolveObservation(world, *record, field, &observation, &source);
        if (result != NUKA_RESULT_OK) return result;
        return nuka::c_abi::MapStatusToResult(observation->Configure(config));
    } catch (const std::bad_alloc&) { return NUKA_RESULT_OUT_OF_MEMORY;
    } catch (const std::exception& error) { return nuka::c_abi::MapExceptionToResult(error);
    } catch (...) { return NUKA_RESULT_INTERNAL; }
}

nuka_result_t nuka_world_set_sensor_error(nuka_world_handle world,
    nuka_state_field_t field, const nuka_sensor_error_desc_t* desc) {
    if (!FieldInRange(field) || (desc && desc->struct_size < sizeof(*desc)))
        return NUKA_RESULT_INVALID_ARG;
    auto* record = nuka::c_abi::WorldTable().Get(world);
    if (!record) return NUKA_RESULT_NULL_HANDLE;
    if (!desc) return nuka_world_set_sensor_noise(world, field, nullptr);
    try {
        const auto config = nuka::c_abi::MeasurementErrorConfig(desc);
        if (!nuka::sensor::ValidObservationConfig(config)) return NUKA_RESULT_INVALID_ARG;
        nuka_buffer_view_t source{};
        nuka::sensor::Observation* observation = nullptr;
        const auto result = ResolveObservation(world, *record, field, &observation, &source);
        if (result != NUKA_RESULT_OK) return result;
        return nuka::c_abi::MapStatusToResult(observation->Configure(config));
    } catch (const std::bad_alloc&) { return NUKA_RESULT_OUT_OF_MEMORY;
    } catch (const std::exception& error) { return nuka::c_abi::MapExceptionToResult(error);
    } catch (...) { return NUKA_RESULT_INTERNAL; }
}

nuka_result_t nuka_world_sample_observation(nuka_world_handle world,
    nuka_state_field_t field, double sample_interval, float temperature) {
    if (!FieldInRange(field) || !(sample_interval > 0.0) || !std::isfinite(sample_interval) ||
        sample_interval > std::numeric_limits<float>::max() || !std::isfinite(temperature))
        return NUKA_RESULT_INVALID_ARG;
    auto* record = nuka::c_abi::WorldTable().Get(world);
    if (!record) return NUKA_RESULT_NULL_HANDLE;
    try {
        nuka_buffer_view_t source{};
        nuka::sensor::Observation* observation = nullptr;
        const auto result = ResolveObservation(world, *record, field, &observation, &source);
        if (result != NUKA_RESULT_OK) return result;
        const auto status = observation->Sample(static_cast<const float*>(source.device_ptr),
                                                sample_interval, temperature);
        if (status != nuka::phi::Status::Ok) return nuka::c_abi::MapStatusToResult(status);
        return nuka::c_abi::MapStatusToResult(record->world->Synchronize());
    } catch (const std::bad_alloc&) { return NUKA_RESULT_OUT_OF_MEMORY;
    } catch (const std::exception& error) { return nuka::c_abi::MapExceptionToResult(error);
    } catch (...) { return NUKA_RESULT_INTERNAL; }
}

nuka_result_t nuka_world_apply_sensor_noise(nuka_world_handle world, nuka_state_field_t field) {
    if (!FieldInRange(field)) return NUKA_RESULT_INVALID_ARG;
    auto* record = nuka::c_abi::WorldTable().Get(world);
    if (!record) return NUKA_RESULT_NULL_HANDLE;
    const auto found = record->field_observations.find(field);
    const float temperature = found == record->field_observations.end() ? 25.0f :
        found->second->Config().error.reference_temperature;
    return nuka_world_sample_observation(world, field, record->step_options.dt, temperature);
}

nuka_result_t nuka_world_get_observation_view(nuka_world_handle world,
    nuka_state_field_t field, nuka_buffer_view_t* out) {
    if (!out) return NUKA_RESULT_INVALID_ARG;
    *out = {};
    if (!FieldInRange(field)) return NUKA_RESULT_INVALID_ARG;
    auto* record = nuka::c_abi::WorldTable().Get(world);
    if (!record) return NUKA_RESULT_NULL_HANDLE;
    const auto found = record->field_observations.find(field);
    if (found == record->field_observations.end() || !found->second->Active()) return NUKA_RESULT_NOT_SUPPORTED;
    out->device_ptr = found->second->Values();
    out->element_count = found->second->ValueBytes() / sizeof(float);
    out->element_stride_bytes = sizeof(float);
    out->dtype = nuka::c_abi::kWireDtypeF32;
    return NUKA_RESULT_OK;
}

nuka_result_t nuka_world_download_observation(nuka_world_handle world,
    nuka_state_field_t field, void* bytes, size_t nbytes, size_t byte_offset) {
    if (!FieldInRange(field)) return NUKA_RESULT_INVALID_ARG;
    auto* record = nuka::c_abi::WorldTable().Get(world);
    if (!record) return NUKA_RESULT_NULL_HANDLE;
    const auto found = record->field_observations.find(field);
    if (found == record->field_observations.end() || !found->second->Active()) return NUKA_RESULT_NOT_SUPPORTED;
    try {
        return nuka::c_abi::MapStatusToResult(found->second->Download(bytes, nbytes, byte_offset));
    } catch (const std::exception& error) { return nuka::c_abi::MapExceptionToResult(error);
    } catch (...) { return NUKA_RESULT_INTERNAL; }
}

nuka_result_t nuka_world_get_observation_stamp(nuka_world_handle world,
    nuka_state_field_t field, uint32_t env, nuka_observation_stamp_t* out) {
    if (!out) return NUKA_RESULT_INVALID_ARG;
    *out = {};
    if (!FieldInRange(field)) return NUKA_RESULT_INVALID_ARG;
    auto* record = nuka::c_abi::WorldTable().Get(world);
    if (!record) return NUKA_RESULT_NULL_HANDLE;
    const auto found = record->field_observations.find(field);
    if (found == record->field_observations.end() || !found->second->Active()) return NUKA_RESULT_NOT_SUPPORTED;
    try {
        nuka::sensor::ObservationStamp stamp;
        const auto status = found->second->ReadStamp(env, &stamp);
        if (status != nuka::phi::Status::Ok) return nuka::c_abi::MapStatusToResult(status);
        out->sequence = stamp.sequence;
        out->elapsed_time = stamp.elapsed_time;
        out->valid = stamp.valid;
        return NUKA_RESULT_OK;
    } catch (const std::exception& error) { return nuka::c_abi::MapExceptionToResult(error);
    } catch (...) { return NUKA_RESULT_INTERNAL; }
}

nuka_result_t nuka_world_set_domain_randomization(
    nuka_world_handle world, const nuka_domain_randomization_desc_t* desc) {
    auto* record = nuka::c_abi::WorldTable().Get(world);
    if (record == nullptr) {
        return NUKA_RESULT_NULL_HANDLE;
    }
    // NULL desc clears DR back to disabled (apply becomes a byte no-op).
    if (desc == nullptr) {
        record->dr_config = noise::DomainRandomizationConfig{};
        record->dr_config.enabled = false;
        return NUKA_RESULT_OK;
    }
    noise::DomainRandomizationConfig cfg;
    cfg.mass_multiplier = {desc->mass_mul_lo, desc->mass_mul_hi};
    cfg.friction_multiplier = {desc->friction_mul_lo, desc->friction_mul_hi};
    cfg.restitution_offset = {desc->restitution_off_lo, desc->restitution_off_hi};
    cfg.joint_armature_offset = {desc->armature_off_lo, desc->armature_off_hi};
    cfg.gravity_z_offset = {desc->gravity_off_lo, desc->gravity_off_hi};
    cfg.seed = desc->seed;
    cfg.enabled = (desc->enabled != 0);
    record->dr_config = cfg;
    // NOTE: recording does NOT reset dr_baseline_captured -- the nominal baseline
    // is the world's true cooked state, independent of which DR ranges are set.
    return NUKA_RESULT_OK;
}

nuka_result_t nuka_world_apply_domain_randomization(nuka_world_handle world) {
    auto* record = nuka::c_abi::WorldTable().Get(world);
    if (record == nullptr) {
        return NUKA_RESULT_NULL_HANDLE;
    }
    try {
        return ApplyPerEpisodeRandomization(*record, record->dr_config);
    } catch (const std::bad_alloc&) {
        return NUKA_RESULT_OUT_OF_MEMORY;
    } catch (const std::exception& error) {
        return nuka::c_abi::MapExceptionToResult(error);
    } catch (...) {
        return NUKA_RESULT_INTERNAL;
    }
}

nuka_result_t nuka_world_apply_domain_randomization_mask_device(
    nuka_world_handle world,
    const void* device_mask_ptr,
    uint32_t env_count,
    nuka_mask_dtype_t mask_dtype,
    void* external_stream) {
    auto* record = nuka::c_abi::WorldTable().Get(world);
    if (record == nullptr) return NUKA_RESULT_NULL_HANDLE;
    if (!record->world) return NUKA_RESULT_NOT_SUPPORTED;
    if (env_count != record->world->EnvCount() ||
        (mask_dtype != NUKA_MASK_U8 && mask_dtype != NUKA_MASK_I32)) {
        return NUKA_RESULT_INVALID_ARG;
    }
    if (!record->dr_config.enabled) return NUKA_RESULT_OK;
    try {
        auto params = nuka::c_abi::BuildDomainRandomizationParams(*record, record->dr_config, true);
        if (device_mask_ptr == nullptr) {
            params.selection_mode = static_cast<uint32_t>(nuka::phi::EnvSelectionMode::All);
            params.external_mask = nullptr;
        } else {
            params.selection_mode = static_cast<uint32_t>(nuka::phi::EnvSelectionMode::DeviceMask);
            params.external_mask = device_mask_ptr;
            params.mask_dtype = static_cast<uint32_t>(mask_dtype);
        }
        return nuka::c_abi::MapStatusToResult(
            record->world->ApplyDomainRandomization(params, external_stream));
    } catch (const std::bad_alloc&) {
        return NUKA_RESULT_OUT_OF_MEMORY;
    } catch (const std::exception& error) {
        return nuka::c_abi::MapExceptionToResult(error);
    } catch (...) {
        return NUKA_RESULT_INTERNAL;
    }
}

}  // extern "C"
