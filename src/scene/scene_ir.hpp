#pragma once
// ---------------------------------------------------------------------------
// nuka::scene::SceneIR – Canonical intermediate representation for scenes
//
// M2b: SceneIR is now a FACADE with a dual representation. The record vectors
// below REMAIN the storage and the legacy read API (zero churn for the cooker /
// render / compose / oracle paths). In addition, every Add* mutator
// write-through-builds the new structural world: ECS entities + components
// (scene/ecs) hung on a scene TREE (scene/graph). The tree + Registry are the
// structural authority that .nks Save/Load (M2c) consumes; the records keep
// full legacy fidelity (contact metadata, inline mesh geometry, decompose mode
// stay record-only) while the components carry the five-component projection.
//
// Copy semantics: SceneIR is copyable. Because the tree is a shared_ptr node
// graph (a shallow copy would alias nodes across instances and leave the copy's
// Registry backrefs pointing into the source tree), the copy ctor / assignment
// REBUILD tree_ + ecs_ from the record vectors via the same write-through path
// Add* uses (see scene_ir.cpp). This deep-copy is exactly what Compose() needs
// for purity (it returns by value and callers assert the base is unchanged).
// ---------------------------------------------------------------------------

#include "scene/asset/asset_ref.hpp"
#include "scene/canonical_types.hpp"
#include "constraint/solver_contract.hpp"
#include "scene/cook/settle_spec.hpp"   // SettleSpec (plain data; persisted IC seam)
#include "scene/ecs/entity.hpp"
#include "scene/ecs/registry.hpp"
#include "scene/graph/scene_graph.hpp"
#include "scene/scene_metadata.hpp"     // SceneInitialState
#include "math/transform.hpp"
#include "sensor/tactile.hpp"

#include <memory>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace nuka::scene {

// ---------------------------------------------------------------------------
// Record types
// ---------------------------------------------------------------------------

struct RigidBodyRecord {
    std::string name;
    BodyId id                              = kInvalidBody;
    BodyId parent_id                       = kInvalidBody;
    math::Transform local_transform        = math::Transform::Identity();
    math::Transform inertial_transform     = math::Transform::Identity();
    float mass                             = 1.0f;
    math::Vec3 inertia                     = {1.0f, 1.0f, 1.0f};
    bool is_static                         = false;
    float gravity_compensation             = 0.0f;
};

struct CollisionShapeRecord {
    ShapeId id                             = 0;
    BodyId body_id                         = kInvalidBody;
    MaterialId material_id                 = kInvalidMaterial;
    std::string name;
    ShapeType type                         = ShapeType::Box;
    math::Transform local_transform        = math::Transform::Identity();
    math::Vec3 half_extents                = {0.5f, 0.5f, 0.5f};
    float radius                           = 0.5f;
    float half_height                      = 0.5f;  // Capsule segment / cylinder half-length along local Z.

    // Collision meshes carry complete source triangles; explicit decomposition
    // emits convex pieces while Auto/Skip retain the authored surface.
    DecomposeMode decompose_mode           = DecomposeMode::Auto;
    uint32_t      decompose_max_pieces     = 32;
    bool          mesh_oriented           = false;
    enum class MeshContact : uint8_t { Ogc = 0, Sdf = 1 };
    MeshContact   mesh_contact            = MeshContact::Ogc;
    uint32_t      mesh_triangle_limit     = 0u;
    // Largest sampled one-sided Hausdorff error of the reduced surface, metres; zero keeps 1 mm.
    float         mesh_error_limit        = 0.0f;
    std::vector<float>    mesh_vertices;   // x,y,z triples (source mesh)
    std::vector<uint32_t> mesh_indices;    // triangle indices (source mesh)
    // Authored per-vertex normals (x,y,z triples, 1:1 with mesh_vertices in
    // declaration order; empty => none). Threaded to the .nka MESH normals
    // stream by SaveShape; empty keeps the cooked .nka byte-identical.
    std::vector<float>    mesh_normals;
    // Authored per-vertex UVs (u,v pairs, 1:1 with mesh_vertices; empty => none).
    // Threaded to the .nka MESH UV stream so textured visual meshes use their
    // source UV layout instead of the world-space triplanar fallback.
    std::vector<float>    mesh_uvs;

    // -- Visual-mesh asset reference (M8.5 T5: the visual-mesh cook) ---------
    // For a VISUAL-only geom (contype==0 && conaffinity==0) carrying triangle
    // geometry, .nks Save routes the triangles to a .nka MESH chunk (vs the CMSH
    // chunk a colliding mesh uses) and stores the resolved AssetRef TEXT here at
    // Load time ("<nka-path>#MESH/<idx>", with nka_path the full sibling path).
    // ProjectShape parses it into VisualMeshComponent.mesh so the render consumer
    // (render_world.cpp) decodes real triangles instead of a placeholder box.
    // NOT serialized as a record field (the on-disk authority is the JSON "mesh"
    // ref on the visual_mesh node); empty for collision shapes and for visual
    // geoms with no triangles.
    std::string           visual_mesh_ref;

    // -- Contact metadata (v0.8 C1a) ----------------------------------------
    // Per-SHAPE contact parameters, matching MuJoCo's per-geom semantics
    // (per-shape strictly generalizes per-material and gives a material-less
    // collision geom somewhere to store its params). Defaults are MuJoCo's.
    // The cooker copies these verbatim into CookedContactParamTable, EXCEPT
    // friction_mu, which is RESOLVED at cook time (see cooker.cpp precedence).
    uint32_t contype          = 1;
    uint32_t conaffinity      = 1;
    int32_t  collision_group  = 0;
    float    solref[2]        = {0.02f, 1.0f};                     // timeconst, dampratio
    float    solimp[5]        = {0.9f, 0.95f, 0.001f, 0.5f, 2.0f}; // dmin,dmax,width,mid,power
    float    friction_mu      = -1.0f;   // SENTINEL: <0 => inherit material μ; >=0 => explicit per-shape override
    float    friction_spin    = 0.005f;
    float    friction_roll    = 0.0001f;
    constraint::LawSource law_source = constraint::LawSource::None;
    int32_t  priority         = 0;
    float    solmix           = 1.0f;
    float    margin           = 0.0f;
    float    gap              = 0.0f;
    uint8_t  condim           = 3;       // {1,3,4,6}; v0.8 uses 1 & 3
};

struct JointRecord {
    std::string name;
    JointId id                             = kInvalidJoint;
    BodyId parent_body                     = kInvalidBody;
    BodyId child_body                      = kInvalidBody;
    JointType type                         = JointType::Revolute;
    math::Vec3 axis                        = {0.0f, 0.0f, 1.0f};
    math::Transform parent_frame           = math::Transform::Identity();
    math::Transform child_frame            = math::Transform::Identity();
    float lower_limit                      = -3.14159f;
    float upper_limit                      =  3.14159f;
    bool has_lower_limit                   = false;
    bool has_upper_limit                   = false;
    float damping                          = 0.0f;
    float armature                         = 0.0f;
    float stiffness                        = 0.0f;
    float spring_reference                 = 0.0f;
    float initial_position                 = 0.0f;
    float frictionloss                     = 0.0f;   // MuJoCo joint dry friction
    float actuator_force_limit             = 0.0f;   // MuJoCo actfrcrange on the summed drive; 0 is unlimited
    bool actuator_gravity_compensation     = false;
    constraint::LawSource law_source       = constraint::LawSource::None;
    constraint::SolverReference limit_reference;
    constraint::SolverReference friction_reference;
    float limit_margin                     = 0.0f;
    JointId mimic_source                   = kInvalidJoint;
    float mimic_multiplier                 = 1.0f;
    float mimic_offset                     = 0.0f;
};

// Bilateral closed-loop constraint joining two bodies or a body and the world frame.
struct LoopConstraintRecord {
    std::string name;
    LoopConstraintId id                    = kInvalidLoopConstraint;
    BodyId body_a                          = kInvalidBody;
    BodyId body_b                          = kInvalidBody;
    LoopConstraintType type                = LoopConstraintType::Connect;
    math::Transform frame_a                = math::Transform::Identity();
    math::Transform frame_b                = math::Transform::Identity();
    math::Vec3 axis_a                      = {0.0f, 0.0f, 1.0f};
    math::Vec3 axis_b                      = {0.0f, 0.0f, 1.0f};
    float rest_length                      = -1.0f;
    float torquescale                      = 1.0f;
    constraint::LawSource law_source       = constraint::LawSource::None;
    constraint::SolverReference reference;
    float regularization                   = 0.0f;
    bool active                            = true;
};

// Render-camera intrinsics carried inside a Camera/Depth SensorDesc. Width/height
// are 0 until authored; vFOV is the physCamera-derived vertical field of view.
struct CameraIntrinsics {
    uint16_t width                         = 0;
    uint16_t height                        = 0;
    float vfov_degrees                     = 45.0f;
    float near_clip                        = 0.01f;
    float far_clip                         = 1000.0f;
    uint8_t distortion                     = 0;
    float k1                               = 0.0f;
    float k2                               = 0.0f;
};

// Ray-fan pattern for a Lidar/RangeScan SensorDesc (1-ray rangefinder uses
// az_count=el_count=1); dir_table_off points at an external direction table.
struct LidarPattern {
    uint16_t az_count                      = 0;
    uint16_t el_count                      = 0;
    float az_min                           = 0.0f;
    float az_max                           = 0.0f;
    float el_min                           = 0.0f;
    float el_max                           = 0.0f;
    float min_range                        = 0.0f;
    float max_range                        = 100.0f;
    uint32_t dir_table_off                 = ~0u;
};

// Unified sensor descriptor: ONE IR for analytic + render sensors. mount/
// mount_index name the FK pose for local_offset; cam/lidar are render payloads.
struct SensorDesc {
    std::string name;
    SensorId id                            = 0;
    SensorType type                        = SensorType::Imu;
    MountFrame mount                       = MountFrame::Link;
    uint32_t mount_index                   = kInvalidBody;
    JointId joint_id                       = kInvalidJoint;
    math::Transform local_offset           = math::Transform::Identity();
    CameraIntrinsics cam;
    LidarPattern lidar;
    ::nuka::sensor::TactileConfig tactile;
    // Bit positions match camera channels COLOR..PRIM (bits 0..4). Zero means
    // the backwards-compatible all-AOV profile. RANGE is a separate lidar tensor.
    uint32_t aov_mask                      = 0;
    uint32_t update_period                 = 1;
    float sample_rate_hz                   = 0.0f;
};

struct MaterialRecord {
    std::string name;
    MaterialId id                          = kInvalidMaterial;
    math::Vec3 base_color                  = {1.0f, 1.0f, 1.0f};
    float alpha                            = 1.0f;
    float roughness                        = 0.5f;
    float metallic                         = 0.0f;

    // Render-only beauty fields (1:1 with RenderMaterial). emissive lights both
    // tiers; sheen/transmission/ior/absorption are consumed by the offline beauty
    // path. Defaults are strict no-ops, so a material lacking these keys on disk
    // reconstructs the identical RenderMaterial (no cook / render change).
    math::Vec3 emissive                    = {0.0f, 0.0f, 0.0f};
    float sheen                            = 0.0f;
    float transmission                     = 0.0f;
    float ior                              = 1.0f;
    math::Vec3 absorption                  = {0.0f, 0.0f, 0.0f};

    // Per-material default friction coefficient μ (owner Q8 "per-material μ").
    // Resolved into the per-shape cooked μ at cook time when a shape does not
    // carry an explicit per-shape override (see cooker.cpp precedence). (v0.8 C1a)
    float friction_mu                      = 1.0f;

    // Image-file PBR maps (paths, resolved against the .nks dir at load). Empty
    // (default) reconstructs the identical untextured RenderMaterial. uv_scale
    // tiles the maps; triplanar projects them in body-local space for geometry
    // without authored UVs (boxes / terrain / particle surfaces).
    // A path may end in "#offset+length" to name image bytes inside a file (a .glb).
    std::string albedo_map;
    std::string roughness_map;
    std::string normal_map;
    std::string metallic_map;
    std::string emissive_map;
    uint32_t roughness_channel             = 0;  // 0 R, 1 G, 2 B; glTF packs roughness in G
    uint32_t metallic_channel              = 0;  // 0 R, 1 G, 2 B; glTF packs metallic in B
    float uv_scale                         = 1.0f;
    bool  triplanar                        = true;
    ClothWeave weave;
};

// The render half of `rec`, as the scene's projection gives it.
RenderMaterial RenderMaterialOf(const MaterialRecord& rec);

// Scene-level HDR environment backing the offline beauty render (equirect
// background + sky-dome light). `hdri` empty (default) keeps the procedural
// studio sky. `use_scene_materials` renders instances with their AUTHORED
// materials instead of the studio hero palette override (default false keeps
// every existing scene's beauty frames unchanged). Authored metadata like
// initial_state/terrain: never cooked.
struct EnvironmentRecord {
    std::string hdri;                      // path, resolved against the .nks dir
    float yaw_deg                          = 0.0f;
    float intensity                        = 1.0f;
    bool  use_scene_materials              = false;

    // Offline beauty look levers (opt-in; neutral defaults keep existing beauty
    // frames byte-identical). render_beauty maps each onto the studio tracer.
    bool  ibl_full_fill                    = false;  // env-miss fill at `intensity`, not the dim sky
    float exposure_ev                      = 0.0f;   // post exposure in stops
    float grade                            = 0.0f;   // post filmic contrast/saturation strength
    float sun_disc                         = 0.0f;   // sky sun-disc radiance scale, keyed to the key light
    bool  specular_env                     = false;  // opaque arm: Cook-Torrance + env reflection ray

    struct Sky {
        bool enabled = false;
        math::Vec3 top{0.22f, 0.32f, 0.52f};
        math::Vec3 bottom{0.58f, 0.66f, 0.74f};
        math::Vec3 ground{0.18f, 0.19f, 0.21f};
        math::Vec3 ambient_sky{0.16f, 0.19f, 0.26f};
        math::Vec3 ambient_ground{0.10f, 0.10f, 0.11f};
        math::Vec3 background{0.055f, 0.067f, 0.09f};
        float fill = 0.30f;
    } sky;

    struct ShadowBounds {
        bool enabled = false;
        math::Vec3 center{};
        float radius = 1.0f;
        std::optional<uint32_t> map_size;
        std::optional<float> strength;
        std::optional<float> bias;
        std::optional<float> filter_radius;
    } shadow;

    bool Authored() const {
        return !hdri.empty() || yaw_deg != 0.0f || intensity != 1.0f ||
               use_scene_materials || ibl_full_fill || exposure_ev != 0.0f ||
               grade != 0.0f || sun_disc != 0.0f || specular_env || sky.enabled || shadow.enabled;
    }
};

// Where part of a scene was imported from, so it can be imported again: `node` is the group the import
// made ("" for an asset opened whole), with the options the importer took. Authored metadata: never cooked.
struct SourceRecord {
    std::string node;
    std::string file;                      // a relative path resolves against the .nks dir
    std::string kind;                      // "urdf", "mjcf", "usd" or "mesh"
    std::string profile;
    bool fix_base                          = false;
    std::vector<std::string> package_paths;
    std::string light_units;
    std::string link_colliders;            // "hull" or "mesh"
    bool ground                            = true;
};

struct CameraRecord {
    std::string name;
    CameraId id                            = 0;
    BodyId attached_body                   = kInvalidBody;
    math::Transform local_transform        = math::Transform::Identity();
    float vertical_fov_degrees             = 45.0f;
    float near_clip                        = 0.01f;
    float far_clip                         = 1000.0f;
    float focus_distance                   = 1.0f;
    float shadow_radius                    = 0.0f;
};

struct LightRecord {
    std::string name;
    LightId id                             = 0;
    LightType type                         = LightType::Point;
    BodyId attached_body                   = kInvalidBody;
    math::Transform local_transform        = math::Transform::Identity();
    math::Vec3 color                       = {1.0f, 1.0f, 1.0f};
    float intensity                        = 1.0f;
};

struct ActuatorRecord {
    std::string name;
    ActuatorId id                          = 0;
    JointId joint_id                       = kInvalidJoint;
    TendonId tendon_id                     = kInvalidTendon;
    ActuatorType type                      = ActuatorType::Motor;
    float gain                             = 1.0f;
    float gear                             = 1.0f;
    float force_limit                      = 0.0f;
    bool has_force_range                   = false;
    float force_range[2]                   = {-1.0e30f, 1.0e30f};
    bool has_ctrl_range                    = false;
    float ctrl_range[2]                    = {-1.0e30f, 1.0e30f};
    bool pull_only                         = false;
    // Joint-space velocity gain; NaN keeps the critically damped default of a position servo.
    float damping                          = std::numeric_limits<float>::quiet_NaN();
};

// Named attachment site on a rigid body or the static world frame (kInvalidBody).
struct SiteRecord {
    std::string name;
    SiteId id                              = kInvalidSite;
    BodyId body_id                         = kInvalidBody;
    math::Transform local_transform        = math::Transform::Identity();
};

// One routing waypoint, wrapping obstacle, pulley branch, or fixed-joint term.
struct TendonPathItemRecord {
    TendonItemKind kind                    = TendonItemKind::Site;
    SiteId site_id                         = kInvalidSite;
    ShapeId shape_id                       = kInvalidShape;
    SiteId side_site_id                    = kInvalidSite;
    JointId joint_id                       = kInvalidJoint;
    float coef                             = 1.0f;
};

// Authored spatial or fixed tendon with routing path, compliance, limits, and sheath friction.
struct TendonRecord {
    std::string name;
    TendonId id                            = kInvalidTendon;
    TendonKind kind                        = TendonKind::Spatial;
    std::vector<TendonPathItemRecord> items;
    bool limited                           = false;
    float range[2]                         = {0.0f, 0.0f};
    float margin                           = 0.0f;
    float stiffness                        = 0.0f;
    float damping                          = 0.0f;
    float spring_length[2]                 = {-1.0f, -1.0f};
    bool unilateral_spring                 = false;
    float frictionloss                     = 0.0f;
    constraint::LawSource law_source       = constraint::LawSource::None;
    constraint::SolverReference limit_reference;
    constraint::SolverReference friction_reference;
};

// An authored <contact><pair>: the full parameter set of one geom pair's contacts, which bypass the filters.
// Absent attributes keep MuJoCo's pair defaults; friction is (slide1, slide2, spin, roll1, roll2).
struct ContactPairOverride {
    ShapeId geom1       = kInvalidShape;
    ShapeId geom2       = kInvalidShape;
    uint8_t condim      = 3;
    float   friction[5] = {1.0f, 1.0f, 0.005f, 0.0001f, 0.0001f};
    float   solref[2]   = {0.02f, 1.0f};
    // Elliptic friction rows use this reference unless both entries are zero.
    float   solreffriction[2] = {0.0f, 0.0f};
    float   solimp[5]   = {0.9f, 0.95f, 0.001f, 0.5f, 2.0f};
    float   margin      = 0.0f;
    float   gap         = 0.0f;
};

// ---------------------------------------------------------------------------
// Media records (cloth / soft tet / fluid). Each field maps 1:1 to an existing
// cook input; one geometry/material variant is used per MediaRecord::Kind.
// ---------------------------------------------------------------------------

// Cloth membrane law: StVK with an area-loss barrier, or stable Neo-Hookean (Smith et al. 2018).
enum class MembraneLaw : uint32_t { Stvk = 0u, NeoHookean = 1u };

// Material of a vertex-block cloth or cable: mass, friction, elastic moduli and drag.
// Fields map to cook::VbdCookInput.
struct MediaVbdMaterial {
    float    particle_mass     = 0.0f;
    float    surface_density   = 0.0f;   // kg / m^2; mutually exclusive with particle_mass.
    float    half_thickness    = 0.0f;   // m from the cloth midsurface.
    // Particle-particle contact half distance (m); 0 shares half_thickness, the body contact distance.
    float    self_half_thickness = 0.0f;
    bool     self_contact      = true;   // contact with particle surfaces, its own included
    // Mesh contact pairs reserved per surface vertex; below one per vertex and edge, that count stands.
    uint32_t contact_pairs_per_vertex = 0u;
    float    friction          = 0.6f;   // body<->soft contact mu
    float    stretch_stiffness = 0.0f;   // cloth Young's modulus times thickness (N/m); cable EA (N)
    float    poisson           = 0.0f;   // cloth membrane Poisson ratio
    float    youngs            = 0.0f;   // volumetric Young's modulus (Pa)
    float    density           = 0.0f;   // volumetric density (kg/m^3)
    float    bend_stiffness    = 0.0f;   // cloth hinge (N m); cable EI (N m^2)
    float    damping           = 0.0f;   // Rayleigh coefficient on the elastic stiffness (s)
    float    compression_ratio = 1.0f;   // cloth compressive over tensile membrane stiffness, (0, 1]
    MembraneLaw membrane       = MembraneLaw::Stvk;
    float    aero_drag_normal  = 0.0f;
    float    aero_drag_tangent = 0.0f;
    float    aero_drag_max_dv  = 0.0f;
};

inline float SelfHalfThickness(const MediaVbdMaterial& material) {
    return material.self_half_thickness > 0.0f ? material.self_half_thickness : material.half_thickness;
}

// Constitutive material for an MLS-MPM medium. Mirrors cook::MpmMaterialInput
// plus the cook::MpmCookInput grid/floor scalars.
struct MediaMpmMaterial {
    uint32_t contact_capacity = 0u;
    float youngs       = 0.0f;
    float poisson      = 0.0f;
    float density      = 0.0f;
    float dp_friction  = 0.0f;   // granular internal friction angle (deg).
    float dp_cohesion  = 0.0f;   // granular cohesion stress (Pa; 0 = cohesionless).
    float model_kind   = 0.0f;   // 0 corotated, 2 Neo-Hookean, 3 fluid, 4 DP, 5 J2, 6 Hencky elastic
    float bulk_modulus = 0.0f;
    float tait_gamma   = 0.0f;
    float viscosity    = 0.0f;
    float      dx             = 0.0f;   // uniform grid node spacing
    uint32_t   substeps       = 1u;
    math::Vec3 floor_normal{0.0f, 0.0f, 1.0f};
    float      floor_d        = 0.0f;
    float      floor_friction = 0.4f;
    // Extra +z grid headroom (m) above the sampled box so kicked/lofted debris does
    // not trip the +z escape clip. 0 (default) keeps today's motion headroom.
    float      loft_headroom  = 0.0f;
    float      yield_stress = 0.0f, hardening_modulus = 0.0f;
    // Solve the stress with the contact rows instead of transferring it explicitly.
    bool       implicit_stress = false;
    math::Vec3 grid_origin{};
    uint32_t   grid_dims[3]{};  // all zero derives a padded grid from geometry
    float      particle_radius = 0.0f;  // baked-particle render radius; zero uses dx/2
};

// Render-skin metadata for surface baking. The cloth fields mirror the particle
// SurfaceTopology (inflation + Laplacian relax); skin_mesh refs a baked tet skin.
struct MediaRenderSkin {
    float    normal_offset = 0.0f;   // outward inflation along the smooth normal
    uint32_t smooth_iters  = 0u;     // Laplacian relaxation passes (render-only)
    float    smooth_lambda = 0.5f;   // per-pass blend weight in [0,1]
    AssetRef skin_mesh;              // embedded tet skin chunk; empty => particle surface
    // Instanced-sphere grain look (granular/MPM/cable-bead skins): analytic spheres
    // vs octahedra, plus deterministic per-grain radius/albedo scatter. All 0/false
    // (default) => today's uniform octahedra, byte-identical.
    uint32_t grain_round         = 0u;
    float    grain_radius_jitter = 0.0f;
    float    grain_tint_jitter   = 0.0f;
};

// A first-class media entry: WHAT it is (kind), HOW it solves (method),
// procedural-or-baked geometry, a constitutive material, and a render skin.
struct MediaRecord {
    std::string name;
    MediaId     id = kInvalidMedia;

    // WHAT it is (solver routing) and HOW it solves (one method per medium).
    // Granular is an MLS-MPM Drucker-Prager sand/gravel bed (box geometry, model_kind 4).
    // Cable is a vertex-block rod, optionally weighted by a spring-lattice slab welded
    // to its loaded end. Cloth and cable solve as vertex blocks (Vbd).
    enum class Kind   : uint8_t { Cloth, SoftTet, Fluid, Granular, Cable };
    enum class Method : uint8_t { MlsMpm, Vbd };
    Kind   kind   = Kind::Cloth;
    Method method = Method::Vbd;

    // Procedural geometry (one populated per kind); a baked .obj/.nka mesh
    // medium references its chunk via `baked` instead.
    // Which node set is pinned (inv_mass 0): none (a free drape), the perimeter
    // (a taut membrane), or ONE grid edge (a hung curtain / flag).
    enum class ClothPin : uint8_t { FromFree = 0, None, Perimeter,
                                    EdgeX0, EdgeX1, EdgeY0, EdgeY1 };
    struct ClothGrid {
        uint32_t   nx = 0u, ny = 0u;
        float      spacing = 0.0f;
        math::Vec3 origin{0.0f, 0.0f, 0.0f};
        bool       free = false;
        // FromFree defers to the legacy `free` flag; any other value overrides it.
        ClothPin   pin = ClothPin::FromFree;
    };
    struct ClothMesh {
        math::Transform local_transform{};
        AssetRef material_mesh;
        std::vector<uint32_t> pinned_vertices;
        // Rest dihedral of mesh edge (a, b) in radians, signed under the mesh's own face winding; hinges not
        // listed rest at the mesh's dihedral, or flat when a material pattern is given.
        struct HingeRest {
            uint32_t a = 0u, b = 0u;
            float angle = 0.0f;
        };
        std::vector<HingeRest> hinge_rest_angles;
    };
    struct TetSphere {
        math::Vec3 center{0.0f, 0.0f, 0.0f};
        float      radius = 0.0f;
        uint32_t   cells = 0u;
        float      cell_len = 0.0f;
    };
    // A box of particles sampled on a uniform lattice; the geometry for a Fluid
    // and a Granular (sand/gravel) MPM medium alike.
    struct FluidBox {
        math::Vec3 min{0.0f, 0.0f, 0.0f};
        math::Vec3 max{0.0f, 0.0f, 0.0f};
        float      spacing = 0.0f;
        // Lattice-break jitter (fraction of the half-spacing; deterministic per cell).
        // 0 (default) => the exact lattice, byte-identical.
        float      position_jitter = 0.0f;
    };
    // A cable / rope: a vertex-block rod of `segments` links (segments+1 particles)
    // from `start` to `end`; `radius` is the render bead + contact size.
    struct CableLine {
        // Which endpoint(s) are kinematic (inv_mass 0): the anchor, the loaded end,
        // both, or none (a free-falling chain).
        enum class Pin : uint8_t { Start = 0, End, Both, None };
        // An optional slab welded to the loaded end: a box of `half_extents` whose 8
        // corners form a 28-spring lattice; all-zero extents => a bare cable.
        struct Slab {
            math::Vec3 half_extents{0.0f, 0.0f, 0.0f};
            float      mass = 0.0f;       // per-corner mass (0 => the cable mass).
            float      stiffness = 0.0f;  // lattice spring EA (N); 0 => the cable's.
            uint32_t   render_material_id = kInvalidMaterial;
        };
        math::Vec3 start{0.0f, 0.0f, 0.0f};
        math::Vec3 end{0.0f, 0.0f, 0.0f};
        uint32_t   segments = 0u;
        float      radius = 0.0f;
        Pin        pin = Pin::Start;
        Slab       slab{};
    };
    // A heterogeneous MLS-MPM sub-fill: a sub-box region sampled with its OWN
    // constitutive material (the medium's `mpm` block still supplies the shared grid
    // scalars: dx / substeps / floor / loft). Fills APPEND to the base bed
    // (fluid_box + mpm), each getting a distinct per-particle material id; the grid
    // AABB is the union. Empty (default) => a single homogeneous bed, byte-identical.
    struct MpmFill {
        FluidBox         box{};
        MediaMpmMaterial material{};   // constitutive only; grid scalars ignored here.
        uint32_t         render_material_id = kInvalidMaterial;  // ~0u => inherit medium.
    };
    // Cloth vertices take a region's contact thickness, friction and particle mass; faces with all three
    // vertices in it take its density and moduli. Later regions win; the drag stays the medium's.
    struct ClothRegion {
        std::vector<uint32_t> vertices;
        MediaVbdMaterial      material{};
    };
    ClothGrid cloth_grid{};
    ClothMesh cloth_mesh{};
    std::vector<ClothRegion> cloth_regions{};
    std::vector<MediaVbdMaterial> tet_materials{};
    TetSphere tet_sphere{};
    FluidBox  fluid_box{};
    CableLine cable_line{};
    std::vector<MpmFill> mpm_fills{};
    std::vector<MediaMpmMaterial> mpm_materials{};
    AssetRef  baked;            // .nka tet/cloth chunk; empty => procedural.

    MediaVbdMaterial vbd{};
    MediaMpmMaterial  mpm{};

    MediaRenderSkin render_skin{};
    uint32_t        render_material_id = kInvalidMaterial;
};

// A first-class terrain field: the parametric elevation grid the cook bakes into a
// static heightfield collidable (the ONE terrain::HeightField source). Fields mirror
// terrain::TerrainGenConfig 1:1 -- the engine has NO terrain-type enum: a flat field
// is every amplitude 0, a staircase is ring_rise>0, the composite rolling field is
// feature_cell>0. base_z is the absolute ground floor. An optional grayscale image
// source fills the grid instead when image_path is set.
struct TerrainRecord {
    std::string name;
    uint32_t   nrow = 0u, ncol = 0u;       // grid rows (+Y) / cols (+X).
    float      cell = 0.0f;                 // square cell spacing (cell_x == cell_y).
    math::Vec3 origin{0.0f, 0.0f, 0.0f};    // world corner cell (0,0).
    float      base_z = 0.0f;               // absolute z of the ground floor.

    // Parametric feature amplitudes (each independent; 0 == absent).
    float    grade_x = 0.0f, grade_y = 0.0f;
    float    ring_rise = 0.0f, ring_width = 0.0f, ring_platform = 0.0f;
    uint32_t ring_count = 0u;
    float    bump_height = 0.0f, bump_cell = 0.0f;
    float    feature_cell = 0.0f, feature_margin = 0.0f;
    uint32_t feature_seed = 0u;
    uint32_t curric_levels = 0u, curric_types = 0u;

    // Optional grayscale height-map source. Non-empty => the image fills the grid
    // (placed by radius/elevation) and the parametric amplitudes above are ignored.
    std::string image_path;
    float       image_radius_x = 0.0f, image_radius_y = 0.0f;
    float       image_elevation_z = 0.0f;

    // Optional explicit grid (an MJCF <hfield>): normalized [0,1] heights, row-major nrow x ncol, rising
    // height_scale above base_z; rows step cell_y. Non-empty => the grid fills the field as given.
    std::vector<float> heights;
    float              height_scale = 0.0f;
    float              cell_y = 0.0f;
};

// A first-class scripting node: inline source the editor's ScriptHost execs +
// dispatches (on_ready/on_step/on_reset), a stable id that survives a reload, and
// an explicit parent tree-path to hang the /script node under ("" => root). Persisted
// by .nks; ignored by the cook (scripts never reach the physics model).
struct ScriptRecord {
    std::string name = "script";
    ScriptId    id   = kInvalidScript;
    std::string source;
    uint64_t    stable_id   = 0;
    std::string parent_path;
};

// ---------------------------------------------------------------------------
// SceneIR
// ---------------------------------------------------------------------------

class SceneIR {
public:
    // -- lifecycle ----------------------------------------------------------
    // Default-constructible; copy DEEP-rebuilds the facade (tree_ + ecs_) from
    // the records; move transfers everything. (See the file header + .cpp.)
    SceneIR();
    SceneIR(const SceneIR& other);
    SceneIR& operator=(const SceneIR& other);
    SceneIR(SceneIR&&) noexcept = default;
    SceneIR& operator=(SceneIR&&) noexcept = default;
    ~SceneIR() = default;

    // -- mutators -----------------------------------------------------------
    BodyId   AddRigidBody(std::string name);
    BodyId   AddRigidBody(RigidBodyRecord record);

    ShapeId  AddCollisionShape(BodyId body, ShapeType type);
    ShapeId  AddCollisionShape(CollisionShapeRecord record);

    JointId  AddJoint(std::string name, BodyId parent, BodyId child);
    JointId  AddJoint(JointRecord record);
    LoopConstraintId AddLoopConstraint(LoopConstraintRecord record);

    SensorId AddSensor(std::string name, BodyId body);
    SensorId AddSensor(SensorDesc record);
    // Erases one sensor record; later sensors shift down one id.
    void     RemoveSensor(SensorId id);
    MaterialId AddMaterial(MaterialRecord record);
    CameraId AddCamera(CameraRecord record);
    LightId AddLight(LightRecord record);
    ActuatorId AddActuator(ActuatorRecord record);
    SiteId AddSite(SiteRecord record);
    TendonId AddSpatialTendon(TendonRecord record);
    MediaId  AddMedia(MediaRecord record);
    ScriptId AddScript(ScriptRecord record);

    // Authored terrain field (scene-global config, like gravity; NOT a tree node).
    // Persisted by .nks, consumed by the cook (CookToModel bakes it into the static
    // heightfield collidable). Copied verbatim by the copy ctor / assignment.
    TerrainId AddTerrain(TerrainRecord record);

    // Record an explicit collision-exclusion between two bodies. Stored
    // canonicalized as (min,max) so call order does not matter. The filter
    // POLICY that consumes this list (and the <contact><pair> explicit-override
    // list) is C1b/C1c; C1a only stores the authored excludes. (v0.8 C1a)
    void AddExcludePair(BodyId a, BodyId b);

    // Record an authored <contact><pair> explicit contact override (v0.8 C1b).
    // Stored verbatim in authoring order; the merge/policy that consumes these
    // is C1c.
    void AddContactPair(ContactPairOverride pair);

    // Remove the body subtree at `root` + every record referencing it; survivors
    // re-densify with all cross-references remapped. False when `root` is invalid.
    bool RemoveBodySubtree(BodyId root);

    // Remove one script record (ids re-densify, facade re-projects). False when
    // `id` is invalid.
    bool RemoveScript(ScriptId id);

    // Remove one material: what used it takes `replace` (an id from before the removal,
    // or kInvalidMaterial) and later ids shift down one. False when `id` is invalid.
    bool RemoveMaterial(MaterialId id, MaterialId replace);

    // Remove one collision shape; later shapes re-densify and <pair> overrides naming it
    // drop. False when `id` is invalid.
    bool RemoveShape(ShapeId id);
    // Remove one camera or light; later ones re-densify. False when `id` is invalid.
    bool RemoveCamera(CameraId id);
    bool RemoveLight(LightId id);
    // Remove one terrain field; later ones shift down one. False when `id` is invalid.
    bool RemoveTerrain(TerrainId id);
    // Add a shape after its body's last one, the id a reload gives it; later shapes and
    // the <pair> overrides naming them shift up by one.
    ShapeId InsertCollisionShape(CollisionShapeRecord record);
    // Add a joint after those of lower child bodies, the id a reload gives it; the
    // later joints and every mimic, actuator and sensor reference to them shift up by one.
    JointId InsertJoint(JointRecord record);

    // -- counts -------------------------------------------------------------
    size_t RigidBodyCount() const;
    size_t JointCount()     const;
    size_t LoopConstraintCount() const;
    size_t ShapeCount()     const;
    size_t SensorCount()    const;
    size_t MaterialCount()  const;
    size_t CameraCount()    const;
    size_t LightCount()     const;
    size_t ActuatorCount()  const;
    size_t SiteCount()      const;
    size_t SpatialTendonCount() const;
    size_t MediaCount()     const;
    size_t TerrainCount()   const;
    size_t ScriptCount()    const;

    // -- accessors ----------------------------------------------------------
    const RigidBodyRecord&      GetBody(BodyId id)    const;
    const JointRecord&          GetJoint(JointId id)  const;
    const LoopConstraintRecord& GetLoopConstraint(LoopConstraintId id) const;
    const CollisionShapeRecord& GetShape(ShapeId id)  const;
    const SensorDesc&           GetSensor(SensorId id) const;
    const MaterialRecord&       GetMaterial(MaterialId id) const;
    const CameraRecord&         GetCamera(CameraId id) const;
    const LightRecord&          GetLight(LightId id) const;
    const ActuatorRecord&       GetActuator(ActuatorId id) const;
    const SiteRecord&           GetSite(SiteId id) const;
    const TendonRecord&         GetSpatialTendon(TendonId id) const;
    const MediaRecord&          GetMedia(MediaId id) const;
    const TerrainRecord&        GetTerrain(TerrainId id) const;
    const ScriptRecord&         GetScript(ScriptId id) const;

    // Mutable record access. Mutating a record through these BYPASSES the Add*
    // write-through, so each Get*Mut marks the facade DIRTY; the next facade
    // read (Tree / Ecs / EntityOf*) lazily re-projects tree_ + ecs_ from the
    // records. NOTE: the re-projection creates fresh entities/nodes — EntityIds
    // and SceneNode pointers obtained BEFORE a Get*Mut are invalidated by it.
    RigidBodyRecord&      GetBodyMut(BodyId id);
    JointRecord&          GetJointMut(JointId id);
    LoopConstraintRecord& GetLoopConstraintMut(LoopConstraintId id);
    CollisionShapeRecord& GetShapeMut(ShapeId id);
    SensorDesc&           GetSensorMut(SensorId id);
    MaterialRecord&       GetMaterialMut(MaterialId id);
    CameraRecord&         GetCameraMut(CameraId id);
    LightRecord&          GetLightMut(LightId id);
    ActuatorRecord&       GetActuatorMut(ActuatorId id);
    SiteRecord&           GetSiteMut(SiteId id);
    TendonRecord&         GetSpatialTendonMut(TendonId id);
    MediaRecord&          GetMediaMut(MediaId id);
    TerrainRecord&        GetTerrainMut(TerrainId id);
    ScriptRecord&         GetScriptMut(ScriptId id);

    // -- bulk accessors -----------------------------------------------------
    const std::vector<RigidBodyRecord>&      Bodies()  const;
    const std::vector<JointRecord>&          Joints()  const;
    const std::vector<LoopConstraintRecord>& LoopConstraints() const;
    const std::vector<CollisionShapeRecord>& Shapes()  const;
    const std::vector<SensorDesc>&           Sensors() const;
    const std::vector<MaterialRecord>&       Materials() const;
    const std::vector<CameraRecord>&         Cameras() const;
    const std::vector<LightRecord>&          Lights() const;
    const std::vector<ActuatorRecord>&       Actuators() const;
    const std::vector<SiteRecord>&           Sites() const;
    const std::vector<TendonRecord>&         SpatialTendons() const;
    const std::vector<MediaRecord>&          Media() const;
    const std::vector<TerrainRecord>&        Terrain() const;
    const std::vector<ScriptRecord>&         Scripts() const;
    const std::vector<std::pair<BodyId, BodyId>>& ExcludePairs() const;
    const std::vector<ContactPairOverride>&       ContactPairs() const;

    // -- authored scene METADATA (M7: not cook-fidelity records) -------------
    // The per-articulation settled IC (initial_state, R4-baked) and the
    // deterministic-settle directive (settle). Persisted by .nks Save/Load,
    // consumed by the cook (IC seed). NOT part of the facade (the tree /
    // Registry / cook are unaffected): plain authoring data copied verbatim by
    // the copy ctor / assignment. Mutable access does NOT mark the facade dirty.
    const SceneInitialState&     InitialState() const { return initial_state_; }
    SceneInitialState&           InitialStateMut() { return initial_state_; }
    const cook::SettleSpec&      Settle() const { return settle_; }
    cook::SettleSpec&            SettleMut() { return settle_; }
    const EnvironmentRecord&     Environment() const { return environment_; }
    EnvironmentRecord&           EnvironmentMut() { return environment_; }
    const constraint::SolverOptions& SolverOptions() const { return solver_options_; }
    constraint::SolverOptions& SolverOptionsMut() { return solver_options_; }
    const std::vector<SourceRecord>& Sources() const { return sources_; }
    std::vector<SourceRecord>&       SourcesMut() { return sources_; }

    // -- facade: structural world (M2b) -------------------------------------
    // The scene TREE and the ECS Registry built by the Add* write-through. The
    // tree is the hierarchy authority; the Registry holds the five-component
    // projection. Records are authoritative: Add* write-through keeps the
    // facade current, and record mutation via Get*Mut marks it dirty so these
    // readers lazily re-project before returning. There is deliberately NO
    // mutable facade access (no TreeMut/EcsMut): mutating the derived
    // representation directly would silently diverge from the records.
    const SceneGraph& Tree() const { EnsureFacade(); return tree_; }
    const Registry&   Ecs()  const { EnsureFacade(); return ecs_; }

    // record-id -> projected entity (kInvalidEntity if the record produced no
    // entity, which cannot happen for bodies/shapes/joints today).
    EntityId EntityOfBody(BodyId id)   const;
    EntityId EntityOfShape(ShapeId id) const;
    EntityId EntityOfJoint(JointId id) const;
    EntityId EntityOfMedia(MediaId id) const;
    EntityId EntityOfScript(ScriptId id) const;

private:
    // Rebuild tree_ + ecs_ from the current record vectors (used by the copy
    // ctor / assignment and by the move-from default; see scene_ir.cpp).
    void RebuildFacade();

    // Lazy facade resync: re-projects when a Get*Mut marked the facade dirty.
    void EnsureFacade() const;

    // -- per-record write-through helpers (build the tree + ECS for one
    //    just-appended record). Defined in scene_ir.cpp. -------------------
    void ProjectBody(const RigidBodyRecord& rec);
    void ProjectShape(const CollisionShapeRecord& rec);
    void ProjectJoint(const JointRecord& rec);
    void ProjectMaterial(const MaterialRecord& rec);
    void ProjectCamera(const CameraRecord& rec);
    void ProjectLight(const LightRecord& rec);
    void ProjectActuator(const ActuatorRecord& rec);
    void ProjectMedia(const MediaRecord& rec);
    void ProjectScript(const ScriptRecord& rec);

    std::vector<RigidBodyRecord>      bodies_;
    std::vector<JointRecord>          joints_;
    std::vector<LoopConstraintRecord> loop_constraints_;
    std::vector<CollisionShapeRecord> shapes_;
    std::vector<SensorDesc>           sensors_;
    std::vector<MaterialRecord>       materials_;
    std::vector<CameraRecord>         cameras_;
    std::vector<LightRecord>          lights_;
    std::vector<ActuatorRecord>       actuators_;
    std::vector<SiteRecord>           sites_;
    std::vector<TendonRecord>         spatial_tendons_;
    std::vector<MediaRecord>          media_;
    std::vector<ScriptRecord>         scripts_;
    std::vector<std::pair<BodyId, BodyId>> exclude_pairs_;
    std::vector<ContactPairOverride>       contact_pairs_;

    // -- authored metadata (M7; not facade-derived, copied verbatim) --------
    SceneInitialState  initial_state_;
    cook::SettleSpec   settle_;
    std::vector<TerrainRecord> terrain_;
    EnvironmentRecord  environment_;
    constraint::SolverOptions solver_options_;
    std::vector<SourceRecord> sources_;

    // -- facade state -------------------------------------------------------
    SceneGraph tree_;
    Registry   ecs_;
    bool       facade_dirty_ = false;  // set by Get*Mut; cleared by EnsureFacade

    // record-id -> entity, and BodyId -> its body node (so a child body / shape
    // / joint can be hung under its parent). Index == record id (dense).
    std::vector<EntityId>                    body_entity_;
    std::vector<EntityId>                    shape_entity_;
    std::vector<EntityId>                    joint_entity_;
    std::vector<EntityId>                    media_entity_;
    std::vector<EntityId>                    script_entity_;
    std::vector<std::shared_ptr<SceneNode>>  body_node_;

    // MaterialId -> {physics-material id, render-material id} in the Registry's
    // asset tables. Both default to Registry::kNoSlot until a material projects.
    struct MaterialIds {
        uint32_t phys   = Registry::kNoSlot;
        uint32_t render = Registry::kNoSlot;
    };
    std::vector<MaterialIds>                 material_ids_;
};

} // namespace nuka::scene
