#pragma once

#include <cmath>

#include "math/cuda_vec_ops.cuh"
#include "math/quat.hpp"
#include "math/transform.hpp"
#include "math/vec3.hpp"

namespace nuka::phi::nkops {

__forceinline__ __device__ bool FiniteVec3(math::Vec3 v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

__forceinline__ __device__ bool FiniteTransform(math::Transform pose) {
    return FiniteVec3(pose.position) && isfinite(pose.rotation.w) &&
           isfinite(pose.rotation.x) && isfinite(pose.rotation.y) && isfinite(pose.rotation.z);
}

__forceinline__ __device__ double DotDouble(math::Vec3 a, math::Vec3 b) {
    return double(a.x) * b.x + double(a.y) * b.y + double(a.z) * b.z;
}

__forceinline__ __device__ float MaxAbsVec3(math::Vec3 x) {
    return fmaxf(fabsf(x.x), fmaxf(fabsf(x.y), fabsf(x.z)));
}

__forceinline__ __device__ math::Vec3 LoadVec3(const float* x) {
    return {x[0], x[1], x[2]};
}

__forceinline__ __device__ void StoreVec3(float* x, math::Vec3 v) {
    x[0] = v.x;
    x[1] = v.y;
    x[2] = v.z;
}

__forceinline__ __device__ math::Vec3 RotateByQuatUnit(math::Quat q, math::Vec3 v) {
    const float norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if (norm_sq > 1.0e-12f) {
        const float inv = rsqrtf(norm_sq);
        q.w *= inv;
        q.x *= inv;
        q.y *= inv;
        q.z *= inv;
    }
    const math::Vec3 qv{q.x, q.y, q.z};
    const math::Vec3 t = math::gpu::Scale(math::gpu::Cross(qv, v), 2.0f);
    return math::gpu::Add(v, math::gpu::Add(math::gpu::Scale(t, q.w), math::gpu::Cross(qv, t)));
}

__forceinline__ __device__ math::Vec3 RotateByQuatInverseUnit(math::Quat q, math::Vec3 v) {
    const float norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if (norm_sq > 1.0e-12f) {
        const float inv = rsqrtf(norm_sq);
        q.w *= inv;
        q.x *= inv;
        q.y *= inv;
        q.z *= inv;
    }
    const math::Vec3 qv{-q.x, -q.y, -q.z};
    const math::Vec3 t = math::gpu::Scale(math::gpu::Cross(qv, v), 2.0f);
    return math::gpu::Add(v, math::gpu::Add(math::gpu::Scale(t, q.w), math::gpu::Cross(qv, t)));
}

__forceinline__ __device__ float Sum3Rn(float a, float b, float c) {
    return __fadd_rn(__fadd_rn(a, b), c);
}

}  // namespace nuka::phi::nkops
