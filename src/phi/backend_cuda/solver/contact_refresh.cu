#include <limits>

#include "phi/backend_cuda/collision/prims_types.cuh"
#include "phi/backend_cuda/common/device_math.cuh"
#include "phi/backend_cuda/common/nk_op_registrations.cuh"
#include "phi/backend_cuda/common/registry.cuh"
#include "phi/backend_cuda/launch.cuh"
#include "phi/backend_cuda/solver/pal_ssn/system.cuh"

namespace nuka::phi {
namespace {

using namespace pal;

// A contact side's frame: a body moves with its pose, an environment boundary stays put.
struct ContactSideFrame {
    const math::Transform* pose;
};

__device__ bool LoadContactSide(const DataView& data, uint32_t env, uint32_t bodies_per_env, uint32_t kind,
                                uint32_t index, ContactSideFrame* frame) {
    frame->pose = nullptr;
    if (kind == nk::kUContactSideBoundary) return true;
    if (kind != nk::kUContactSideBody || index >= bodies_per_env) return false;
    frame->pose = data.body_pose + size_t{env} * bodies_per_env + index;
    return true;
}

__device__ math::Vec3 ContactSideLocal(const ContactSideFrame& frame, math::Vec3 point) {
    return frame.pose != nullptr ? PrimInverseTransformPoint(*frame.pose, point) : point;
}

__device__ math::Vec3 ContactSideWorld(const ContactSideFrame& frame, math::Vec3 local) {
    return frame.pose != nullptr ? PrimRotate(frame.pose->rotation, local) + frame.pose->position : local;
}

// Each contact point anchors on its sides' bodies and updates separation along its detected normal.
__global__ void ContactRefreshKernel(DataView data, BlockScratch s, uint32_t points, uint32_t slots_per_env,
                                     uint32_t bodies_per_env, bool anchor_points) {
    const uint32_t at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= points) return;
    const uint32_t slot = at / nk::kPairDrivenPtsPerSlot;
    if (at % nk::kPairDrivenPtsPerSlot >= data.ucontact_count[slot]) return;
    const uint32_t env = slot / slots_per_env;
    ContactSideFrame a{}, b{};
    if (!LoadContactSide(data, env, bodies_per_env, data.ucontact_a_kind[at], data.ucontact_a[at], &a) ||
        !LoadContactSide(data, env, bodies_per_env, data.ucontact_b_kind[at], data.ucontact_b[at], &b)) {
        atomicOr(data.env_status + env, kEnvStatusContactGeometryUnavailable);
        return;
    }
    float* const anchor = s.contact_anchors + size_t{at} * kContactAnchorFloats;
    if (anchor_points) {
        const math::Vec3 point = data.ucontact_point[at];
        StoreVec3(anchor, ContactSideLocal(a, point));
        StoreVec3(anchor + 3u, ContactSideLocal(b, point));
        StoreVec3(anchor + 6u, ContactSideLocal(a, data.ucontact_witness_a[at]));
        StoreVec3(anchor + 9u, ContactSideLocal(b, data.ucontact_witness_b[at]));
        anchor[12] = data.ucontact_depth[at];
        return;
    }
    const math::Vec3 point_a = ContactSideWorld(a, LoadVec3(anchor));
    const math::Vec3 point_b = ContactSideWorld(b, LoadVec3(anchor + 3u));
    data.ucontact_point[at] = (point_a + point_b) * 0.5f;
    data.ucontact_witness_a[at] = ContactSideWorld(a, LoadVec3(anchor + 6u));
    data.ucontact_witness_b[at] = ContactSideWorld(b, LoadVec3(anchor + 9u));
    data.ucontact_depth[at] = anchor[12] - data.ucontact_normal[at].Dot(point_a - point_b);
}

Status OpContactRefresh(const ModelView& model, const DataView& data, const void* params, cudaStream_t stream) {
    (void)model;
    const auto* p = static_cast<const ContactRefreshParams*>(params);
    if (p == nullptr || p->solve == nullptr || p->solve->contact_anchors == 0u) return Status::InvalidArgument;
    const BlockDescentSolveParams& solve = *p->solve;
    BlockScratch s{};
    const uint64_t words = BindScratch(solve, data.block_descent_scratch, &s);
    if (words == 0u || words > solve.workspace_words || s.contact_anchors == nullptr || !data.ucontact_count ||
        !data.ucontact_point || !data.ucontact_normal || !data.ucontact_depth || !data.ucontact_witness_a ||
        !data.ucontact_witness_b || !data.body_pose)
        return Status::InvalidArgument;
    const uint64_t points = uint64_t{solve.env_count} * solve.contact_slots_per_env * nk::kPairDrivenPtsPerSlot;
    if (points == 0u) return Status::Ok;
    if (points > std::numeric_limits<uint32_t>::max()) return Status::InvalidArgument;
    constexpr uint32_t kRefreshThreads = 256u;
    LaunchCuda(ContactRefreshKernel, dim3(static_cast<uint32_t>((points + kRefreshThreads - 1u) / kRefreshThreads)),
               dim3(kRefreshThreads), 0u, stream, data, s, static_cast<uint32_t>(points),
               solve.contact_slots_per_env, p->bodies_per_env, p->anchor != 0u);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Failed;
}

}  // namespace

void RegisterNkContactRefreshOps() {
    SetCudaOp(NkOp::ContactRefresh, &OpContactRefresh);
}

}  // namespace nuka::phi
