#pragma once

#include "nuka/nuka.h"

#include "core/diagnostics/invariants.hpp"
#include "sensor/noise/noise_config.hpp"
#include "sensor/observation.hpp"
#include <map>
#include "rt/render_dr.hpp"
#include "rt/sensor_fidelity.hpp"
#include "sensor/imaging.hpp"
#include "phi/backend.hpp"
#include "phi/op_schema.hpp"
#include "runtime/articulation/articulation_state.hpp"
#include "runtime/articulation/control_mode.hpp"
#include "runtime/step_options.hpp"
#include "scene/cook/media_render_surface.hpp"
#include "scene/terrain/heightfield.hpp"

#include <memory>
#include <string>
#include <vector>

namespace nuka::scene {
class SceneIR;     // scene/scene_ir.hpp -- fwd-declared (held by unique_ptr below).
struct SensorDesc; // scene/scene_ir.hpp -- accumulated mount list (vector member).
}  // namespace nuka::scene

namespace nuka::nk {
class World;  // nk/pipeline/world.hpp -- fwd-declared (held by unique_ptr below;
              // complete in world.cpp where the World ctor runs).
class Model;  // nk/model/model.hpp -- a cooked Model (passed by &&/& to the
              // shared world-create helpers below; complete at each call site).
}  // namespace nuka::nk

namespace nuka::math { struct Vec3; }  // math/vec3.hpp (gravity vector param).

namespace nuka::render {
class SensorBackendI;     // render/sensor_backend.hpp -- the batched sensor facet.
struct SensorSceneHandle; // backend-owned built scene; freed via FreeSensorScene.
struct StudioScene;       // render/studio_beauty.hpp -- the shared studio render scene.
class StudioRtRenderer;   // render/studio_beauty.hpp -- the offline RT beauty tracer.
}  // namespace nuka::render

namespace nuka::c_abi {

nuka_result_t MapStatusToResult(phi::Status status) noexcept;

struct DeviceRecord {
    // Device ordinal shared by physics and noise.
    int device_id = 0;

    // The registry owns the device; this record owns the backend borrowed by worlds.
    // Physics and orchestration use that backend's execution stream.
    phi::Device* phi_device = nullptr;   // registry-owned; do NOT free
    phi::Backend* backend = nullptr;     // OWNED; BackendFree'd in dtor

    ~DeviceRecord() {
        // The nk::World that BORROWS this backend lives on the WorldRecord, which
        // the API contract destroys before its DeviceRecord (nuka_world_destroy
        // before nuka_device_destroy), so the backend has no live borrower here.
        if (backend != nullptr) {
            phi::ResetActiveBackend(backend);  // drop the global selection first.
            phi::BackendFree(backend);
            backend = nullptr;
        }
        // phi_device is registry-owned; not freed.
    }
};

// The world's batched sensors: the backend + the backend-owned scene handle + the
// image size + the accumulated mount list. Cameras AND lidars ride ONE handle/TLAS;
// `sensors` holds both (the backend splits by type). Each camera attach appends one
// camera (S cameras per env); a lidar attach replaces the lidar set (one (E,S,az,el)
// fan). The out-of-line dtor frees the handle through the backend.
struct SensorAttachment {
    std::unique_ptr<nuka::render::SensorBackendI> backend;
    nuka::render::SensorSceneHandle* handle = nullptr;
    std::vector<nuka::scene::SensorDesc> sensors;  // appended per attach (cameras + lidars).
    uint32_t width = 0u;
    uint32_t height = 0u;
    bool rendered = false;  // a device AOV/range tensor exists only after the first render.
    // Lidar fan dims (0 until a lidar is attached). The (E,S,az,el) RANGE tensor's
    // az/el extent; lidars_per_env*env_count*az*el == the range cell count.
    uint32_t lidar_az = 0u;
    uint32_t lidar_el = 0u;
    uint32_t lidars_per_env = 0u;
    // Per-env appearance DR (disabled -> base replicas). Retained so a re-attach
    // (which rebuilds the sensor scene) re-applies it onto the fresh tables.
    nuka::rt::RenderDrConfig render_dr;
    // Default high-quality sensor shading (textured materials + MSAA + soft shadow +
    // AO/GI + ACES + sRGB). Retained so a re-attach reapplies the profile.
    nuka::rt::SensorFidelityConfig fidelity;
    // Camera AOV selection (0 => the default all-AOV profile). Retained across a
    // camera/lidar re-attach so an observation pipeline keeps its selected planes.
    uint32_t aov_mask = 0u;
    uint64_t revision = 1u;
    // Built from the scene's authored cameras and lidars, so a scene rebuild re-attaches it.
    bool from_scene = false;
    // Scene node path per render instance (the PRIM plane's instance field); empty for particles.
    std::vector<std::string> instance_paths;
    std::vector<nuka::sensor::CameraResponse> camera_responses;
    std::vector<nuka::sensor::RangeResponse> depth_responses, lidar_responses;
    SensorAttachment();     // out-of-line (the SensorDesc vector member is incomplete here).
    ~SensorAttachment();    // defined in c_abi/sensor.cpp (FreeSensorScene then backend).
    SensorAttachment(SensorAttachment&&) = delete;
    SensorAttachment& operator=(SensorAttachment&&) = delete;
    SensorAttachment(const SensorAttachment&) = delete;
    SensorAttachment& operator=(const SensorAttachment&) = delete;
};

// The world's offline beauty render bridge (lazily built by the first render_beauty
// call): the shared studio render scene built once from the world's cooked scene +
// the live RT beauty tracer. Held by unique_ptrs to fwd-declared render types so this
// header stays free of the render headers; the out-of-line dtor (render_beauty.cpp)
// destroys them where they are complete. Rebuilt if the image size changes.
struct BeautyRender {
    std::unique_ptr<nuka::render::StudioScene> scene;
    std::unique_ptr<nuka::render::StudioRtRenderer> renderer;
    BeautyRender();     // out-of-line in render_beauty.cpp (StudioScene incomplete here).
    ~BeautyRender();    // out-of-line in render_beauty.cpp.
    BeautyRender(BeautyRender&&) = delete;
    BeautyRender& operator=(BeautyRender&&) = delete;
    BeautyRender(const BeautyRender&) = delete;
    BeautyRender& operator=(const BeautyRender&) = delete;
};

// The creation options a world was cooked and built with, kept so a rebuild cooks an edited
// scene the same way. String pointers in `desc` are cleared; the image path is owned here.
struct WorldRecipe {
    nuka_world_desc_t desc{};
    std::string image_path;
    bool media_before_terrain = false;
    bool bake_link_sdf = false;
    float contact_radius = 0.0f;
    float baumgarte_max_velocity = 0.0f;
    float overlap_recovery_velocity = 0.0f;
    uint32_t solver_vel_iters = 0u;
    uint32_t solver_pos_iters = 0u;
    float solver_contact_margin = 0.0f;
    uint32_t solver_max_pairs = 0u;
    uint32_t cloth_integrator = 0u;
};

struct WorldRecord {
    // M9 T5/T6: the ONE generic live sim — Scene->CookToModel->nk::World. Owns
    // the device-resident Model+Data+Pipeline. BORROWS the DeviceRecord's phi v2
    // backend (World::~World -> BackendPlanFree, never frees the backend), so it
    // MUST be torn down BEFORE the DeviceRecord frees the backend. The two are
    // separate handles/tables; by the public API contract nuka_world_destroy is
    // called before nuka_device_destroy. Held by unique_ptr behind a forward
    // declaration; the ctor/dtor are out-of-line in world.cpp (where nk::World is
    // complete) so the other C-ABI TUs that touch WorldTable need not see it.
    std::unique_ptr<nuka::nk::World> world;

    // Worlds replaced by a rebuild while views still lease their storage, keyed by
    // generation; each is freed when its last lease is released.
    std::map<uint64_t, std::unique_ptr<nuka::nk::World>> retired_worlds;
    std::map<uint64_t, uint32_t> storage_leases;
    uint64_t generation = 1u;
    WorldRecipe recipe;
    bool velocity_iterations_set = false;

    // The FINAL composed scene this world cooked (co-residence replicas included),
    // RETAINED so the sensor attach builds the per-env visual binding from one cook.
    std::unique_ptr<nuka::scene::SceneIR> scene;

    // Directory of the scene file this world loaded from (empty for in-memory built
    // scenes). Relative material-map / hdri paths resolve against it at render time.
    std::string scene_dir;

    // The batched camera sensor (lazily built by attach). Declared AFTER `world` so
    // it is destroyed BEFORE the World/backend drop. Null until a sensor is attached.
    std::unique_ptr<SensorAttachment> sensor;
    // Scene sensors were attached once, so every rebuild re-attaches the new scene's.
    bool scene_sensors = false;

    // The offline beauty render bridge (lazily built by the first render_beauty call).
    // Declared AFTER `world` so it (and the RT backend/scene it owns) tears down BEFORE
    // the World/backend drop. Null until render_beauty runs.
    std::unique_ptr<BeautyRender> beauty;

    // One render surface per cooked particle medium (cloth lattice faces, soft-tet
    // boundary faces), retained at world-create so a live beauty render rebuilds each
    // deforming surface from the live particle positions. Empty when no surface media.
    std::vector<nuka::scene::cook::MediaRenderSurface> particle_surfaces;

    DeviceRecord* device = nullptr;

    runtime::WorldStepOptions step_options;

    runtime::articulation::ArticulationHostState articulation_host;
    // Body of every cooked articulation link, articulation-concatenated (name lookup).
    std::vector<nuka::scene::BodyId> link_bodies;

    uint32_t simulated_step_count = 0u;

    // --- Sparse solver backend selection (v0.7 p01) -----------------------
    // Which SparseLinearSolver backend the diff-sim / general solver path uses.
    // Default 0 == NUKA_SOLVER_BACKEND_SELF_CG (the only shipping backend); the
    // reserved MINRES/GMRES values are rejected at the setter until their phases
    // land. Read at solver-construction time. A plain host scalar; no device state.

    uint32_t env_count = 1u;
    // Stage-1 control mode chosen at world creation. M9: only PDPosition is wired
    // onto the generic nk::World; non-PD modes (Torque/Velocity/ComputedTorque/
    // Osc/Actuator) are an M10 named gap (create rejects them with NOT_SUPPORTED).
    runtime::articulation::ControlMode control_mode =
        runtime::articulation::ControlMode::PDPosition;
    core::diagnostics::InvariantSampler invariant_sampler{
        core::diagnostics::InvariantConfig{
            true,
            1u,
            {},
            true,
            true,
        }
    };
    std::vector<core::diagnostics::InvariantSample> last_invariant_violations;
    std::vector<float> empty_float_storage;

    // The cooked terrain HeightField (the ONE grid physics rests feet on). Empty
    // when no heightfield was baked. The obs/spawn height sampler reads THIS grid
    // via the bilinear sampler, so obs and physics share one height definition.
    nuka::terrain::HeightField cooked_terrain;

    // Field observations own their output and stochastic history, independently of physical state.
    std::map<nuka_state_field_t, std::unique_ptr<sensor::Observation>> field_observations;

    // --- v0.5 p04 N2: per-episode domain randomization ----------------------
    // The DR descriptor (default disabled -> apply is a byte no-op, oracle safe).
    // A per-env multiplier/offset is sampled as a PURE FUNCTION of (seed, env_idx,
    // param) at apply time (no mutable sampled state to checkpoint), so the
    // diff-sim backward stays D1 byte-exact two-run with DR on.
    nuka::sensor::noise::DomainRandomizationConfig dr_config;
    // NOMINAL baseline, snapshotted ONCE on the first enabled apply so repeated
    // resets re-randomize AROUND nominal (idempotent) rather than compounding a
    // random walk. `dr_baseline_captured` guards the one-time snapshot.
    bool dr_baseline_captured = false;
    std::vector<float> dr_nominal_link_mass;       // per global link (kg)
    std::vector<float> dr_nominal_joint_armature;  // per global DOF
    float dr_nominal_gravity_z = 0.0f;
    // Nominal contact friction baseline. M9: the legacy batched contact step
    // params are gone, so the DR friction multiplier no longer has a host scalar
    // to poke (contact material lives on the nk Model material buckets); kept so
    // CaptureNominalBaseline + the friction sample compile and stay inert (M10
    // named gap — RL contact DR is rebuilt on the nk world at M10).
    float dr_nominal_friction = 0.0f;

    // Out-of-line so the unique_ptr<nk::World> member is destroyed where nk::World
    // is complete (world.cpp). Declared (not defaulted here) for the same reason
    // the SceneRecord uses out-of-line special members.
    WorldRecord();
    ~WorldRecord();
    WorldRecord(WorldRecord&&) noexcept;
    WorldRecord& operator=(WorldRecord&&) noexcept;
    WorldRecord(const WorldRecord&) = delete;
    WorldRecord& operator=(const WorldRecord&) = delete;
};

// --- M9 T4: the GENERIC authored-scene record (nuka_scene.h) ----------------
// Wraps ONE in-memory nuka::scene::SceneIR (the M2b facade). The scene-authoring
// C-ABI (c_abi/scene.cpp) loads/composes/edits/settles/saves this; the LATER
// world entry (World.create over Scene->CookToModel->nk::World, M9 T5) builds a
// world from the same in-memory SceneIR. The SceneIR is held by unique_ptr
// behind a forward declaration so this header stays free of scene_ir.hpp's
// include weight (the ctor/dtor are out-of-line in scene.cpp where SceneIR is
// complete). NOT a special grasp/union type -- it carries whatever was imported.
struct SceneRecord {
    std::unique_ptr<nuka::scene::SceneIR> scene;

    SceneRecord();
    ~SceneRecord();
    SceneRecord(SceneRecord&&) noexcept;
    SceneRecord& operator=(SceneRecord&&) noexcept;
    SceneRecord(const SceneRecord&) = delete;
    SceneRecord& operator=(const SceneRecord&) = delete;
};

// --- shared world-create helpers (defined in world.cpp) ---------------------
// The pieces nuka_world_create_from_scene assembles, factored so the built-scene
// create (c_abi/scene_builder.cpp) cooks the SAME way without a second world path.

// Validate the world desc + resolve the device/backend and control mode. When
// require_scene_path is true the desc MUST carry a scene_path (the file-load
// path); the built-scene path passes false (its scene comes from a handle).
nuka_result_t ValidateWorldDescAndDevice(
    nuka_device_handle device, const nuka_world_desc_t* desc,
    bool require_scene_path, DeviceRecord** out_device,
    runtime::articulation::ControlMode* out_mode);

// A recipe holding a validated desc with its string pointers dropped; entries set the rest.
WorldRecipe MakeWorldRecipe(const nuka_world_desc_t& desc);

// Cook `scene` with the recipe, build the live world and insert its record (the ONE
// create path). On failure returns the cook or build error and leaves *out null.
nuka_result_t CreateWorld(DeviceRecord* device, WorldRecipe recipe, nuka::scene::SceneIR&& scene,
                          std::string scene_dir, nuka_world_handle* out);

// Writes `scene` as UsdPhysics at `usd_path`; `report` takes its warnings one per line (world.cpp).
nuka_result_t ExportSceneUsd(const nuka::scene::SceneIR& scene, const char* usd_path, char* report, size_t cap,
                             size_t* out_len);

// The scene's cameras share one nonzero image size and its lidars one nonempty fan (sensor.cpp).
bool SceneSensorShapesAgree(const nuka::scene::SceneIR& scene);
// Replaces the record's sensors with the scene's authored cameras and lidars (defined in
// sensor.cpp), carrying render settings and imaging models from `previous`.
nuka_result_t AttachSceneSensors(WorldRecord& record, const SensorAttachment* previous,
                                 uint32_t* cameras, uint32_t* lidars);

// Lower the world's stored DR config into backend-independent GPU DR parameters.
phi::ApplyDomainRandomizationParams BuildDomainRandomizationParams(
    WorldRecord& record, const sensor::noise::DomainRandomizationConfig& cfg,
    bool advance_episode);

} // namespace nuka::c_abi
