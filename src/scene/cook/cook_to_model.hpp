#pragma once
// Host scene-to-model cooking entry points converting SceneIR to nk::Model and SceneMap.

#include "collision/sdf/fine_sdf_baker.hpp"
#include "math/vec3.hpp"
#include "nk/model/model.hpp"
#include "scene/cook/media_render_surface.hpp"
#include "scene/scene_ir.hpp"
#include "scene/scene_map.hpp"
#include "scene/terrain/heightfield.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace nuka::scene {
struct CookedBlob;
}

namespace nuka::scene::cook {

struct CookToModelResult {
    nk::Model model;
    SceneMap  scene_map;
    // Baked terrain grid when the scene carries a TerrainRecord (invalid otherwise).
    ::nuka::terrain::HeightField terrain;
    // The cooked tables this model was transcribed from, for host-side mirrors.
    std::shared_ptr<const CookedBlob> blob;
};

// Cook a SceneIR into an nk::Model replicated across `env_count` envs, plus the
// EntityId<->row SceneMap. env_count must be >= 1 (clamped to 1 if 0).
CookToModelResult CookToModel(const SceneIR& scene, int env_count);

// Contact family selector; general pair-driven contact is the default production path.
enum class CookContactFamily { FusedFoot, PairDriven };
struct CookToModelOptions {
    CookContactFamily contact_family = CookContactFamily::PairDriven;
    // Disabling contacts zeroes per-env contact and row budgets for dynamics-only worlds.
    bool enable_contacts = true;
    // Produce optional visual distance fields without binding them to colliders.
    bool bake_link_sdf = false;
    // Enable legacy sparse SDF cooking for convex pieces when requested.
    bool bake_sdf = false;
    // Enable sparse narrow-band brick Fine-SDF cooking for meshes and links.
    bool bake_fine_sdf = false;
    collision::sdf::FineSdfParams fine_sdf_params{};
};
CookToModelResult CookToModel(const SceneIR& scene, int env_count,
                              const CookToModelOptions& options);

// Bakes a square-celled HeightField into model.heightfield_heights as a static
// collidable row, returning its body row or ~0u if invalid.
uint32_t CookHeightfieldGrid(nk::Model& model,
                             const ::nuka::terrain::HeightField& hf);

// Bakes a HeightField as the static terrain collidable at orig_bodies and
// recomputes the model's rigid and particle contact budgets.
uint32_t CookTerrainIntoModel(nk::Model& model,
                              const ::nuka::terrain::HeightField& hf,
                              uint32_t orig_bodies);

// Reserve one-point particle contacts above the rigid manifold budget.
// row_exempt is the grid-owned particle count from Model::MpmParticlesPerEnv().
void GrowContactBudgetForParticles(nk::ModelCapacities& cap, uint32_t rigid_base,
                                   uint32_t row_exempt = 0u);

void SetOgcContactCapacity(nk::Model& model, uint32_t capacity);

// Stages vertex-block or MLS-MPM particle media into nk::Model.

// A surface's contact thickness and friction bound those of its vertices.
struct CookParticleSurface {
    std::vector<uint32_t> triangles;
    std::vector<uint32_t> edges;
    bool self_contact = true;   // contact with particle surfaces, this one included
    uint32_t contact_pairs_per_vertex = 0u;  // mesh contact pairs reserved per vertex
    bool oriented = false;  // open surfaces contact on both sides unless explicitly oriented
};

struct VbdCookInput {
    std::vector<math::Vec3>      positions;     // per-particle rest state
    std::vector<math::Vec3>      velocities;    // per-particle initial velocity
    std::vector<float>           inv_mass;      // 1/mass (0 == pinned)
    // Cloth aerodynamic-drag surface triangles (3 particle indices / triangle).
    // Empty => no drag (the drag op is inert; the cook stays byte-identical).
    std::vector<std::array<uint32_t, 3>> aero_triangles;
    // Lumped anisotropic air-drag coeffs (0.5*rho*Cn, 0.5*rho*Ct) + per-step
    // impulse clamp. All 0 => drag off. Cn >> Ct seeds flutter on a falling sheet.
    float    aero_drag_normal  = 0.0f;
    float    aero_drag_tangent = 0.0f;
    float    aero_drag_max_dv  = 0.0f;
    // Per-particle contact half thickness against bodies and against particle surfaces (empty shares
    // half_thickness), and Coulomb mu.
    std::vector<float> half_thickness;
    std::vector<float> self_half_thickness;
    std::vector<float> friction;
    std::vector<CookParticleSurface> surfaces;
    // Vertex-block elements over input particles [vbd_begin, vbd_begin + vbd_count), indexed by input particle.
    std::vector<nk::VbdElement> vbd_elements;
    uint32_t vbd_begin = 0u, vbd_count = 0u;
};

// Stage a vertex-block soft body into the Model (single-env template;
// SeedInitialState replicates env-major).
void CookVbdParticles(nk::Model& model, uint32_t env_count,
                       const VbdCookInput& in);

// One MLS-MPM material the cook appends to model.mpm_materials (the constitutive
// branch, later, reads it). Mirrors nk::MpmMaterial 1:1.
struct MpmMaterialInput {
    float youngs = 0.0f, poisson = 0.0f, density = 0.0f;
    float dp_friction = 0.0f, dp_cohesion = 0.0f;
    // 0 = fixed-corotated elastic, 1 = Drucker-Prager (reserved), 2 = Neo-Hookean,
    // 3 = weakly-compressible fluid (Tait EOS, reads the three fields below).
    float model_kind = 0.0f;
    float bulk_modulus = 0.0f, tait_gamma = 0.0f, viscosity = 0.0f;
    float yield_stress = 0.0f, hardening_modulus = 0.0f;
};

struct MpmCookInput {
    uint32_t contact_capacity = 0u;  // Zero reserves one slot per reachable grid node.
    std::vector<math::Vec3> positions;     // per-particle rest state
    std::vector<math::Vec3> velocities;    // per-particle initial velocity
    std::vector<float>      inv_mass;      // 1/mass (0 == pinned)
    std::vector<float>      vol0;           // per-particle sampling-lattice volume
    std::vector<float>      elastic_deformation, affine_velocity;
    std::vector<float>      plastic_deformation, equivalent_plastic_strain;
    MpmMaterialInput        material;       // single-material cook: appended as id 0
    // Heterogeneous cook: N material rows + a per-particle material index into them.
    // Empty (default) => the single `material` above, all particles id 0 (byte-identical).
    std::vector<MpmMaterialInput> materials;
    std::vector<uint32_t>         material_id;
    math::Vec3 grid_origin{0.0f, 0.0f, 0.0f};  // world corner of node (0,0,0)
    uint32_t   grid_dims[3] = {0u, 0u, 0u};    // per-env node resolution
    float      dx = 0.0f;                       // uniform node spacing (> 0).
    // Internal explicit substeps per World.Step (CFL headroom for a stiff medium).
    uint32_t   substeps = 1u;
    // Static floor plane the grid BC projects against (z-up). normal need not be
    // unit (the BC normalizes); friction is the Coulomb mu on the tangential drag.
    math::Vec3 floor_normal{0.0f, 0.0f, 1.0f};
    float      floor_d = 0.0f;
    float      floor_friction = 0.4f;
    // Stress joins the shared row solve as one block of rows per occupied grid cell.
    bool       implicit_stress = false;
};

// Stages an MLS-MPM continuum into model.particles and updates contact budgets.
void CookMpmParticles(nk::Model& model, uint32_t env_count,
                      const MpmCookInput& in);

// Validate the (kind x method) of every medium: vertex blocks for cloth/cable, MLS-MPM otherwise.
void ValidateMedia(const std::vector<MediaRecord>& media);


// Co-resident [mpm | vertex blocks] cook: MPM occupies [0, n_mpm), the soft set the rest.
// One empty side reduces to the single-medium cook; contact_d_min is the body<->particle diameter.
void CookMpmVbd(nk::Model& model, uint32_t env_count, const MpmCookInput& mpm,
                 const VbdCookInput& soft, float contact_d_min = 0.0f);

// Builders converting scene MediaRecord items into VBD and MLS-MPM cook inputs.

// Whether a medium solves as vertex blocks (cloth, tet VBD, or cable).
bool IsVertexBlockMedium(const MediaRecord& media);

// Builds vertex-block cloth input from a baked mesh or flat (nx x ny) grid.
VbdCookInput BuildClothVertexBlockInput(const MediaRecord& media);

// Builds tetrahedral stable Neo-Hookean vertex blocks with rest and initial state.
VbdCookInput BuildTetVertexBlockInput(const MediaRecord& media);

// Builds cable chain and optional welded slab vertex blocks from a MediaRecord.
VbdCookInput BuildCableVertexBlockInput(const MediaRecord& media);

// Builds an MLS-MPM cook input for a single soft-tet, fluid, or granular medium.
MpmCookInput BuildMpmInput(const MediaRecord& media);

// Concatenates MLS-MPM media onto a single shared grid with matching spacing.
MpmCookInput BuildMpmInput(const std::vector<MediaRecord>& media);

// Returns row-major cloth surface triangles matching BuildClothVertexBlockInput.
std::vector<uint32_t> BuildClothSurfaceTriangles(const MediaRecord& media);

// Builds render surfaces referencing the same particle order as CookSceneMedia.
std::vector<MediaRenderSurface> BuildSceneMediaRenderSurfaces(
    const std::vector<MediaRecord>& media);

// Dispatches a validated media list onto an already-cooked model.
void CookSceneMedia(nk::Model& model, uint32_t env_count,
                    const std::vector<MediaRecord>& media,
                    float particle_contact_radius = 0.0f);

// Cooks rigid/articulated state followed by media dispatch over the same SceneIR.
CookToModelResult CookSceneToModel(const SceneIR& scene, int env_count,
                                   const CookToModelOptions& options);

} // namespace nuka::scene::cook
