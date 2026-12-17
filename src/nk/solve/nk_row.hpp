#pragma once
// Articulation Jacobians are row-major; mass responses use the shared LDL factors.

#include <cstdint>

#include "math/vec3.hpp"
#include "math/symmetric_mat3.hpp"

namespace nuka::nk {

// Reaction-side kinds — the constraint::ReactionProviderKind dispatch values,
// mirrored as plain u32 codes (the row solver's side dispatch semantics).
inline constexpr uint32_t kNkSideRigid    = 0u;  // RigidInvMass
inline constexpr uint32_t kNkSideArtic    = 1u;  // ArticulationChainJ
inline constexpr uint32_t kNkSideParticle = 2u;  // ParticleInvMass
inline constexpr uint32_t kNkSideStatic   = 3u;  // StaticNull
inline constexpr uint32_t kNkSideGrid     = 4u;  // GridInvMass
inline constexpr uint32_t kNkSidePointEndpoint = 5u;  // Interpolated point-mass stencil

// Per-contact-slot side-kind tag for the unified contact buffer's a/b index
// channel. It declares what each ucontact_a/b index ADDRESSES so the row
// assembly resolves the side before any body-row table lookup: a body-local
// collidable row (resolved via shape_table -> Static/Rigid/Artic) or a global
// particle id (resolved against the particle state). The zero default is the
// body-row meaning, so a zero-initialized slot resolves exactly as before.
inline constexpr uint32_t kUContactSideBody     = 0u;  // index = body-local row
inline constexpr uint32_t kUContactSideParticle = 1u;  // index = global particle
inline constexpr uint32_t kUContactSideGrid     = 2u;  // index = global grid node
inline constexpr uint32_t kUContactSideBoundary = 3u;  // index = environment-local boundary
inline constexpr uint32_t kUContactSidePointEndpoint = 4u;  // index = global endpoint range

// Compliant contacts integrate a reference acceleration; velocity contacts impose Jv >= 0.
inline constexpr uint32_t kContactLawCompliant = 0u;
inline constexpr uint32_t kContactLawVelocity = 1u;
// Speculative contacts close positive gaps; existing overlap is removed by the position solve.
inline constexpr uint32_t kContactLawSpeculative = 2u;
inline constexpr uint32_t kMpmBoundaryCount = 1u;  // Authored floor; containers use collidable geometry.

namespace nk_row_flags {
inline constexpr uint32_t kActive       = 1u << 0;
inline constexpr uint32_t kFriction     = 1u << 1;  // legacy, non-production
inline constexpr uint32_t kBlockNormal  = 1u << 2;
inline constexpr uint32_t kBlockTangent = 1u << 3;
inline constexpr uint32_t kJointLimitLower = 1u << 4;
inline constexpr uint32_t kJointLimitUpper = 1u << 5;
inline constexpr uint32_t kJointLimit = kJointLimitLower | kJointLimitUpper;
inline constexpr uint32_t kContactNormal = 1u << 6;
inline constexpr uint32_t kVelocityOnly = 1u << 7;
inline constexpr uint32_t kSpeculative = 1u << 8;
// Heads a material stress block; the block's inactive rows follow it and store their data.
inline constexpr uint32_t kMaterialBlock = 1u << 9;
// Moves a vertex-block particle, whose velocity also changes between row colors of a sweep.
inline constexpr uint32_t kVertexBlock = 1u << 10;
inline constexpr uint32_t kMuJoCo = 1u << 11;
inline constexpr uint32_t kPyramidal = 1u << 12;
inline constexpr uint32_t kUnitArticColumn = 1u << 13;
inline constexpr uint32_t kBilateralLoop = 1u << 14;
inline constexpr uint32_t kTendonLimit = 1u << 15;
inline constexpr uint32_t kTendonElastic = 1u << 16;
inline constexpr uint32_t kTendonFriction = 1u << 17;
inline constexpr uint32_t kTendonDrive = 1u << 18;
inline constexpr uint32_t kTendon = kTendonLimit | kTendonElastic | kTendonFriction | kTendonDrive;
}  // namespace nk_row_flags

// Rigid points reserve four scalar edges; elliptic contacts occupy the first three axes.
inline constexpr uint32_t kPairDrivenPtsPerSlot = 4u;
inline constexpr uint32_t kPairDrivenTangentRowsPerPt = 2u;
inline constexpr uint32_t kRigidContactRowsPerPt = 4u;
inline constexpr uint32_t kPairDrivenRowsPerSlot =
    kPairDrivenPtsPerSlot * kRigidContactRowsPerPt;

// A body<->particle provider models every particle as a sphere and therefore
// emits at most one manifold point, independent of the particle solver mode.
// Its reserved slot range uses this exact footprint; rigid candidate slots keep
// the four-point worst case above.
inline constexpr uint32_t kPairDrivenParticlePtsPerSlot = 1u;
inline constexpr uint32_t kPairDrivenParticleRowsPerSlot =
    kPairDrivenParticlePtsPerSlot * (1u + kPairDrivenTangentRowsPerPt);  // 3

struct NkRowSide {
    uint32_t   kind  = kNkSideStatic;  // kNkSide* dispatch code
    uint32_t   index = ~0u;            // rigid: GLOBAL body row; artic: art index
    math::Vec3 jlin{};                 // contact Jacobian, linear part
    math::Vec3 jang{};                 // rigid: r x jlin (others: unused, 0)
};

// A repeated articulation owner stores its net chain Jacobian on side A and zero on B.
// Contact endpoints remain separate for force readout and geometric identity.

struct NkRow {
    uint32_t flags = 0u;               // nk_row_flags
    uint32_t group_first = 0u;         // GLOBAL row slot of the group's normals
    uint32_t group_normal_count = 0u;  // worst-case normal slots in the group
    uint32_t env = 0u;                 // owning env
    float    rhs = 0.0f;               // aref
    float    compliance_alpha = 0.0f;  // R
    float    lower = 0.0f;
    float    upper = 0.0f;
    float    mu = 0.0f;                // first tangent cone coefficient
    float    friction_secondary = 0.0f;
    NkRowSide a;
    NkRowSide b;
};

static_assert(sizeof(NkRowSide) == 8 * sizeof(float),
              "NkRowSide must pack to 8 scalars");
static_assert(sizeof(NkRow) == 26 * sizeof(float),
              "urows field elem:26 must match NkRow");

}  // namespace nuka::nk
