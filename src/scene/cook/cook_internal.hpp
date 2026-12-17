#pragma once
// Internal declarations shared across the host scene-to-model cook modules.

#include <cstdint>
#include <vector>

#include "collision/mesh_surface_types.hpp"
#include "math/vec3.hpp"
#include "scene/cook/cook_to_model.hpp"
#include "scene/cooker.hpp"

namespace nuka::scene::cook::detail {

struct ProxyCollidableSpec {
    uint32_t owner_link = ~0u;
    uint32_t owner_body = ~0u;
    uint32_t owner_artic = ~0u;
    uint32_t shape_row = ~0u;
};

struct MeshBinding {
    collision::MeshSurfaceInfo info{};
    collision::MeshEdgeInfo edge_info{};
    uint32_t sample_offset = 0u;
    uint32_t sample_count = 0u;
    float radius = 0.0f;
    math::Vec3 extents{};
};

inline void ApplyGrainSkin(MediaRenderSurface& surface, const MediaRenderSkin& skin) {
    surface.grain_round = skin.grain_round;
    surface.grain_radius_jitter = skin.grain_radius_jitter;
    surface.grain_tint_jitter = skin.grain_tint_jitter;
}

// Budget helpers defined in cook_to_model.cpp.
void SetRowCapacity(nk::ModelCapacities& cap, uint64_t contact_rows);
uint32_t RigidContactBase(const nk::Model& model);

// Rigid, articulation, shape, and sensor cook defined in cook_scene_rigid.cpp.
bool ShapeCollides(const CookedBlob& blob, uint32_t shape);
CookToModelResult CookSceneRigid(const SceneIR& scene, int env_count,
                                 const CookSceneOptions& cook_options,
                                 bool enable_contacts);
void BuildArticulationDofMaps(nk::Model& model);

// Terrain, SDF, and mesh surface cook defined in cook_terrain.cpp.
uint32_t CookHullSamples(const CookedConvexGeometry& geo, uint32_t piece,
                         std::vector<float>& out);
void BindShapeMesh(const CookedBlob& blob, const nk::ModelShape& shape,
                   nk::Model::PairDrivenShape& row, uint32_t body,
                   std::vector<MeshBinding>& mesh_bindings, nk::Model& model);
void StageCookedSdfs(const CookedBlob& blob, nk::Model& model);
void PopulateMeshSourcesAndOgc(nk::Model& model, bool enable_contacts);

// VBD media cook helpers defined in cook_vbd_media.cpp.
void SetParticleOgcCapacity(nk::ModelCapacities& cap, uint32_t cloth_vertices);
void SetParticleSurfaceNeighbours(nk::Model::ModelParticles& mp, nk::ModelCapacities& cap);
void StageVertexBlocks(nk::Model& model, const VbdCookInput& in, uint32_t particle_base);
void AppendSoftMedium(VbdCookInput& dst, const VbdCookInput& src);
void AppendVbdRenderSurfaces(const std::vector<MediaRecord>& media, uint32_t& base,
                             std::vector<MediaRenderSurface>& surfaces);

// MPM media cook helpers defined in cook_mpm_media.cpp.
void AppendMpmRenderSurfaces(const std::vector<MediaRecord>& media, uint32_t& base,
                             std::vector<MediaRenderSurface>& surfaces);

}  // namespace nuka::scene::cook::detail
