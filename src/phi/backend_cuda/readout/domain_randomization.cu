// GPU-native Philox4x32-10 domain randomization and per-link parameter broadcast ops.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "nk/contact/contact_profile.hpp"
#include "nk/data/step_control_block.hpp"
#include "nk/model/generated/field_ids.hpp"
#include "nk/model/generated/views.hpp"
#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/dynamics/rigid_types.cuh"
#include "phi/backend_cuda/launch.cuh"
#include "phi/op_schema.hpp"
#include "sensor/noise/philox.cuh"

namespace nuka::phi {
namespace {

using nuka::sensor::noise::Philox4x32_10;
using nuka::sensor::noise::Philox4x32Counter;
using nuka::sensor::noise::Philox4x32Key;
using nuka::sensor::noise::SplitSeed;
using nuka::sensor::noise::Uint32ToUniform01;

constexpr uint32_t kDrBlockSize = 128u;
constexpr uint64_t kEpisodeKeyMix = 0x9E3779B97F4A7C15ull;

enum DrLane : uint32_t {
    kLaneMass = 0u,
    kLaneFriction = 1u,
    kLaneRestitution = 2u,
    kLaneArmature = 3u,
    kLaneGravityZ = 4u,
    kLaneComOffsetX = 5u,
    kLaneComOffsetY = 6u,
    kLaneComOffsetZ = 7u,
    kLaneSolrefTimeconstMul = 8u,
    kLaneSpinRollMul = 9u,
    kLaneJointDampingMul = 10u,
    kLaneJointFrictionlossMul = 11u,
    kLaneDriveStiffnessMul = 12u,
    kLaneDriveDampingMul = 13u,
    kLaneDriveForceLimitMul = 14u,
    kLaneGravityX = 15u,
    kLaneGravityY = 16u,
    kLaneRigidBodyMassMul = 17u,
};

__device__ __forceinline__ float DrawDrRange(
    Philox4x32Key key, uint32_t env, uint32_t lane, uint32_t sub_index, DrRange range) {
    const Philox4x32Counter ctr{{env, lane, sub_index, 0u}};
    const uint32_t word = Philox4x32_10(ctr, key).v[0];
    const float u = Uint32ToUniform01(word);
    return range.lo + u * (range.hi - range.lo);
}

__global__ void NormalizeDrMaskI32Kernel(
    const uint32_t* __restrict__ src, uint8_t* __restrict__ dst, uint32_t env_count) {
    const uint32_t env = blockIdx.x * blockDim.x + threadIdx.x;
    if (env < env_count) dst[env] = src[env] != 0u ? 1u : 0u;
}

__device__ __forceinline__ void ParallelAxis33(math::Vec3 c, float out[9]) {
    const float c_dot = c.x * c.x + c.y * c.y + c.z * c.z;
    out[0] = c_dot - c.x * c.x;
    out[1] = -c.x * c.y;
    out[2] = -c.x * c.z;
    out[3] = -c.y * c.x;
    out[4] = c_dot - c.y * c.y;
    out[5] = -c.y * c.z;
    out[6] = -c.z * c.x;
    out[7] = -c.z * c.y;
    out[8] = c_dot - c.z * c.z;
}

__global__ void ApplyDomainRandomizationKernel(
    ModelView model, DataView data, ApplyDomainRandomizationParams p) {
    const uint32_t slot = blockIdx.x;
    uint32_t env = slot;
    if (p.selection_mode == static_cast<uint32_t>(EnvSelectionMode::EnvIds)) {
        if (slot >= p.selected_count) return;
        env = data.reset_env_ids[slot];
        if (env >= p.env_count) return;
    } else if (p.selection_mode == static_cast<uint32_t>(EnvSelectionMode::DeviceMask)) {
        if (env >= p.env_count || data.reset_env_mask[env] == 0u) return;
    } else {
        if (env >= p.env_count) return;
    }

    __shared__ uint32_t s_episode;
    if (threadIdx.x == 0u) {
        uint32_t ep = data.dr_env_episode != nullptr ? data.dr_env_episode[env] : 0u;
        s_episode = ep;
        if (p.advance_episode != 0u && data.dr_env_episode != nullptr) {
            data.dr_env_episode[env] = ep + 1u;
        }
    }
    __syncthreads();

    const uint64_t eff_seed = p.seed ^ (uint64_t{s_episode} * kEpisodeKeyMix);
    const Philox4x32Key key = SplitSeed(eff_seed);
    const uint32_t mask = p.param_mask;

    const float mass_mul =
        (mask & kDrLinkMass) != 0u ? DrawDrRange(key, env, kLaneMass, 0u, p.mass_mul) : 1.0f;
    const math::Vec3 com_off = (mask & kDrLinkCom) != 0u
        ? math::Vec3{DrawDrRange(key, env, kLaneComOffsetX, 0u, p.com_offset_x),
                     DrawDrRange(key, env, kLaneComOffsetY, 0u, p.com_offset_y),
                     DrawDrRange(key, env, kLaneComOffsetZ, 0u, p.com_offset_z)}
        : math::Vec3{0.0f, 0.0f, 0.0f};
    const float armature_off =
        (mask & kDrJointArmature) != 0u ? DrawDrRange(key, env, kLaneArmature, 0u, p.armature_off) : 0.0f;
    const float damping_mul = (mask & kDrJointDamping) != 0u
        ? DrawDrRange(key, env, kLaneJointDampingMul, 0u, p.joint_damping_mul) : 1.0f;
    const float frictionloss_mul = (mask & kDrJointFriction) != 0u
        ? DrawDrRange(key, env, kLaneJointFrictionlossMul, 0u, p.joint_frictionloss_mul) : 1.0f;
    const float drive_kp_mul = (mask & kDrDriveStiffness) != 0u
        ? DrawDrRange(key, env, kLaneDriveStiffnessMul, 0u, p.drive_stiffness_mul) : 1.0f;
    const float drive_kd_mul = (mask & kDrDriveDamping) != 0u
        ? DrawDrRange(key, env, kLaneDriveDampingMul, 0u, p.drive_damping_mul) : 1.0f;
    const float drive_lim_mul = (mask & kDrDriveForceLimit) != 0u
        ? DrawDrRange(key, env, kLaneDriveForceLimitMul, 0u, p.drive_force_limit_mul) : 1.0f;

    const bool update_inertia = (mask & (kDrLinkMass | kDrLinkCom)) != 0u &&
        model.link_inertia != nullptr && model.nominal_link_inertia != nullptr &&
        model.link_inertial_frame != nullptr;
    for (uint32_t local = threadIdx.x; local < p.links_per_env; local += blockDim.x) {
        const uint32_t idx = env * p.links_per_env + local;
        if (update_inertia) {
            const float* src = model.nominal_link_inertia[local].m;
            float* dst = model.link_inertia[idx].m;
            const float m0 = src[21];
            if (m0 > 0.0f) {
                const float m = fmaxf(m0 * mass_mul, 1.0e-6f);
                const math::Vec3 c0 = model.link_inertial_frame[local].position;
                const math::Vec3 c{c0.x + com_off.x, c0.y + com_off.y, c0.z + com_off.z};
                float p0[9], p1[9];
                ParallelAxis33(c0, p0);
                ParallelAxis33(c, p1);
                const float rot_scale = p.inertia_scale_mode != 0u ? (m / m0) : 1.0f;
                const float skew[9] = {
                    0.0f, -c.z, c.y,
                    c.z, 0.0f, -c.x,
                    -c.y, c.x, 0.0f
                };
                for (uint32_t r = 0u; r < 3u; ++r) {
                    for (uint32_t col = 0u; col < 3u; ++col) {
                        const float i_com = src[r * 6u + col] - m0 * p0[r * 3u + col];
                        dst[r * 6u + col] = i_com * rot_scale + m * p1[r * 3u + col];
                        dst[r * 6u + (col + 3u)] = m * skew[r * 3u + col];
                        dst[(r + 3u) * 6u + col] = -m * skew[r * 3u + col];
                        dst[(r + 3u) * 6u + (col + 3u)] = (r == col) ? m : 0.0f;
                    }
                }
            }
        }
        if ((mask & kDrJointArmature) != 0u && model.joint_armature != nullptr &&
            model.nominal_joint_armature != nullptr) {
            model.joint_armature[idx] = fmaxf(0.0f, model.nominal_joint_armature[local] + armature_off);
        }
        if ((mask & kDrJointDamping) != 0u && model.joint_damping != nullptr &&
            model.nominal_joint_damping != nullptr) {
            model.joint_damping[idx] = fmaxf(0.0f, model.nominal_joint_damping[local] * damping_mul);
        }
        if ((mask & kDrJointFriction) != 0u && model.joint_frictionloss != nullptr &&
            model.nominal_joint_frictionloss != nullptr) {
            model.joint_frictionloss[idx] =
                fmaxf(0.0f, model.nominal_joint_frictionloss[local] * frictionloss_mul);
        }
        if ((mask & kDrDriveStiffness) != 0u && data.drive_stiffness != nullptr &&
            model.nominal_drive_stiffness != nullptr) {
            data.drive_stiffness[idx] = fmaxf(0.0f, model.nominal_drive_stiffness[local] * drive_kp_mul);
        }
        if ((mask & kDrDriveDamping) != 0u && data.drive_damping != nullptr &&
            model.nominal_drive_damping != nullptr) {
            data.drive_damping[idx] = fmaxf(0.0f, model.nominal_drive_damping[local] * drive_kd_mul);
        }
        if ((mask & kDrDriveForceLimit) != 0u && data.drive_force_limit != nullptr &&
            model.nominal_drive_force_limit != nullptr) {
            data.drive_force_limit[idx] =
                fmaxf(0.0f, model.nominal_drive_force_limit[local] * drive_lim_mul);
        }
    }

    if ((mask & (kDrContactFriction | kDrContactSolref)) != 0u &&
        p.num_material_buckets > 0u && data.mat_buckets != nullptr &&
        model.nominal_mat_buckets != nullptr) {
        const float mu_mul = (mask & kDrContactFriction) != 0u
            ? DrawDrRange(key, env, kLaneFriction, 0u, p.friction_mul) : 1.0f;
        const float sr_mul = (mask & kDrContactFriction) != 0u
            ? DrawDrRange(key, env, kLaneSpinRollMul, 0u, p.spin_roll_mul) : 1.0f;
        const float rest_off = (mask & kDrContactSolref) != 0u
            ? DrawDrRange(key, env, kLaneRestitution, 0u, p.restitution_off) : 0.0f;
        const float tc_mul = (mask & kDrContactSolref) != 0u
            ? DrawDrRange(key, env, kLaneSolrefTimeconstMul, 0u, p.solref_timeconst_mul) : 1.0f;
        constexpr uint32_t kStride = nk::kContactProfileWordCount;
        for (uint32_t bucket = threadIdx.x; bucket < p.num_material_buckets; bucket += blockDim.x) {
            const float* src_f = model.nominal_mat_buckets + size_t{bucket} * kStride;
            float* dst_f = data.mat_buckets + (size_t{env} * p.num_material_buckets + bucket) * kStride;
            const auto* src_u = reinterpret_cast<const uint32_t*>(src_f);
            auto* dst_u = reinterpret_cast<uint32_t*>(dst_f);
            for (uint32_t w = 0u; w < kStride; ++w) dst_u[w] = src_u[w];
            if ((mask & kDrContactFriction) != 0u) {
                dst_f[nk::kContactProfileMu1] = fmaxf(0.0f, src_f[nk::kContactProfileMu1] * mu_mul);
                dst_f[nk::kContactProfileMu2] = fmaxf(0.0f, src_f[nk::kContactProfileMu2] * mu_mul);
                dst_f[nk::kContactProfileSpin] = fmaxf(0.0f, src_f[nk::kContactProfileSpin] * sr_mul);
                dst_f[nk::kContactProfileRoll] = fmaxf(0.0f, src_f[nk::kContactProfileRoll] * sr_mul);
            }
            if ((mask & kDrContactSolref) != 0u) {
                const float sr0 = src_f[nk::kContactProfileSolref0];
                const float sr1 = src_f[nk::kContactProfileSolref1];
                dst_f[nk::kContactProfileSolref0] =
                    sr0 > 0.0f ? fmaxf(1.0e-4f, sr0 * tc_mul) : sr0 * tc_mul;
                if (sr1 > 0.0f) {
                    dst_f[nk::kContactProfileSolref1] = fminf(fmaxf(sr1 - rest_off, 0.05f), 5.0f);
                } else if (sr1 < 0.0f) {
                    dst_f[nk::kContactProfileSolref1] =
                        fminf(sr1 * fmaxf(1.0f - rest_off, 0.05f), -1.0e-4f);
                }
            }
        }
    }

    if ((mask & kDrRigidBodyMass) != 0u && p.bodies_per_env > 0u &&
        data.body_inv_mass != nullptr && model.nominal_body_inv_mass != nullptr) {
        const float body_mul = fmaxf(DrawDrRange(key, env, kLaneRigidBodyMassMul, 0u, p.mass_mul), 1.0e-6f);
        const float inv_scale = 1.0f / body_mul;
        for (uint32_t b = threadIdx.x; b < p.bodies_per_env; b += blockDim.x) {
            const uint32_t idx = env * p.bodies_per_env + b;
            const float inv_m0 = model.nominal_body_inv_mass[b];
            if (!(inv_m0 > 0.0f)) continue;
            data.body_inv_mass[idx] = inv_m0 * inv_scale;
            if (data.body_inv_inertia != nullptr && model.nominal_body_inv_inertia != nullptr) {
                const math::Vec3 inv_i = model.nominal_body_inv_inertia[b] * inv_scale;
                data.body_inv_inertia[idx] = inv_i;
                if (data.body_world_inv_inertia != nullptr && data.body_pose != nullptr &&
                    data.body_inertial_frame != nullptr) {
                    data.body_world_inv_inertia[idx] = nkops::BodyWorldInverseInertia(
                        data.body_pose[idx], data.body_inertial_frame[idx], inv_i);
                }
            }
        }
    }

    if ((mask & kDrEnvGravity) != 0u && threadIdx.x == 0u && data.env_gravity != nullptr) {
        const float gx_off = DrawDrRange(key, env, kLaneGravityX, 0u, p.gravity_x_off);
        const float gy_off = DrawDrRange(key, env, kLaneGravityY, 0u, p.gravity_y_off);
        const float gz_off = DrawDrRange(key, env, kLaneGravityZ, 0u, p.gravity_z_off);
        data.env_gravity[env] = {
            p.nominal_gravity[0] + gx_off,
            p.nominal_gravity[1] + gy_off,
            p.nominal_gravity[2] + gz_off,
        };
        if (p.enable_per_env_gravity != 0u && data.step_control_block != nullptr) {
            uint32_t* flags_ptr = data.step_control_block + nk::kStepControlFlagsWordIndex;
            if ((*flags_ptr & nk::kStepControlFlagPerEnvGravity) == 0u) {
                atomicOr(flags_ptr, nk::kStepControlFlagPerEnvGravity);
            }
        }
    }
}

__global__ void BroadcastLinkParamKernel(
    float* __restrict__ target, float* __restrict__ nominal,
    BroadcastLinkParamParams p) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = uint64_t{p.env_count} * p.width;
    if (tid >= total) return;
    const uint32_t env = tid / p.width;
    const uint32_t w = tid % p.width;
    const size_t dst = (size_t{env} * p.links_per_env + p.link_index) * p.width + w;
    target[dst] = p.values[w];
    if (env == 0u && nominal != nullptr) {
        nominal[size_t{p.link_index} * p.width + w] = p.values[w];
    }
}

Status OpApplyDomainRandomization(const ModelView& model, const DataView& data,
                                  const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const ApplyDomainRandomizationParams*>(params);
    if (p == nullptr) return Status::InvalidArgument;
    if (p->env_count == 0u || p->param_mask == 0u) return Status::Ok;
    uint32_t blocks = p->env_count;
    if (p->selection_mode == static_cast<uint32_t>(EnvSelectionMode::EnvIds)) {
        if (p->selected_count == 0u) return Status::Ok;
        if (p->selected_count > p->env_count || data.reset_env_ids == nullptr)
            return Status::InvalidArgument;
        blocks = p->selected_count;
    } else if (p->selection_mode == static_cast<uint32_t>(EnvSelectionMode::DeviceMask)) {
        if (data.reset_env_mask == nullptr) return Status::InvalidArgument;
        if (p->external_mask != nullptr) {
            if (p->mask_dtype == 0u) {
                if (cudaMemcpyAsync(data.reset_env_mask, p->external_mask, p->env_count,
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    return Status::Failed;
                }
            } else if (p->mask_dtype == 1u) {
                const uint32_t norm_blocks = (p->env_count + kDrBlockSize - 1u) / kDrBlockSize;
                LaunchCuda(NormalizeDrMaskI32Kernel, dim3(norm_blocks), dim3(kDrBlockSize), 0u,
                           stream, static_cast<const uint32_t*>(p->external_mask),
                           data.reset_env_mask, p->env_count);
                if (cudaGetLastError() != cudaSuccess) return Status::Failed;
            } else {
                return Status::InvalidArgument;
            }
        }
    } else if (p->selection_mode != static_cast<uint32_t>(EnvSelectionMode::All)) {
        return Status::InvalidArgument;
    }

    LaunchCuda(ApplyDomainRandomizationKernel, dim3(blocks), dim3(kDrBlockSize), 0u, stream,
               model, data, *p);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

Status OpBroadcastLinkParam(const ModelView& model, const DataView& data,
                            const void* params, cudaStream_t stream) {
    const auto* p = static_cast<const BroadcastLinkParamParams*>(params);
    if (p == nullptr || p->width == 0u || p->width > 36u || p->links_per_env == 0u ||
        p->link_index >= p->links_per_env) {
        return Status::InvalidArgument;
    }
    if (p->env_count == 0u) return Status::Ok;
    float* target = nullptr;
    float* nominal = nullptr;
    switch (static_cast<nk::FieldId>(p->field_id)) {
        case nk::FieldId::LinkInertia:
            if (p->width != 36u) return Status::InvalidArgument;
            target = reinterpret_cast<float*>(model.link_inertia);
            nominal = reinterpret_cast<float*>(model.nominal_link_inertia);
            break;
        case nk::FieldId::JointDamping:
            if (p->width != 1u) return Status::InvalidArgument;
            target = model.joint_damping;
            nominal = model.nominal_joint_damping;
            break;
        case nk::FieldId::JointArmature:
            if (p->width != 1u) return Status::InvalidArgument;
            target = model.joint_armature;
            nominal = model.nominal_joint_armature;
            break;
        case nk::FieldId::JointFrictionloss:
            if (p->width != 1u) return Status::InvalidArgument;
            target = model.joint_frictionloss;
            nominal = model.nominal_joint_frictionloss;
            break;
        case nk::FieldId::DriveStiffness:
            if (p->width != 1u) return Status::InvalidArgument;
            target = data.drive_stiffness;
            nominal = model.nominal_drive_stiffness;
            break;
        case nk::FieldId::DriveDamping:
            if (p->width != 1u) return Status::InvalidArgument;
            target = data.drive_damping;
            nominal = model.nominal_drive_damping;
            break;
        case nk::FieldId::DriveForceLimit:
            if (p->width != 1u) return Status::InvalidArgument;
            target = data.drive_force_limit;
            nominal = model.nominal_drive_force_limit;
            break;
        case nk::FieldId::DriveJointForceLimit:
            if (p->width != 1u) return Status::InvalidArgument;
            target = data.drive_joint_force_limit;
            break;
        default:
            return Status::Unsupported;
    }
    if (target == nullptr) return Status::InvalidArgument;
    const uint64_t total = uint64_t{p->env_count} * p->width;
    const uint32_t blocks = static_cast<uint32_t>((total + kDrBlockSize - 1u) / kDrBlockSize);
    LaunchCuda(BroadcastLinkParamKernel, dim3(blocks), dim3(kDrBlockSize), 0u, stream,
               target, nominal, *p);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace

void RegisterNkDomainRandomizationOps() {
    SetCudaOp(NkOp::ApplyDomainRandomization, &OpApplyDomainRandomization);
    SetCudaOp(NkOp::BroadcastLinkParam, &OpBroadcastLinkParam);
}

}  // namespace nuka::phi
