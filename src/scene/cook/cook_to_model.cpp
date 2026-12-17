// Orchestrator for SceneIR-to-nk::Model cooking across rigid, terrain, VBD, and MPM modules.

#include "scene/cook/cook_internal.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

#include "nk/solve/nk_row.hpp"
#include "nk/solve/solver_contract.hpp"

namespace nuka::scene::cook {

namespace detail {

void SetRowCapacity(nk::ModelCapacities& cap, uint64_t contact_rows) {
    const uint64_t material_rows =
        static_cast<uint64_t>(cap.mpm_stress_cells_per_env) * nk::kMpmStressRowsPerCell;
    if (contact_rows > 0xFFFFFFFFull || material_rows > 0xFFFFFFFFull) {
        throw std::runtime_error("CookToModel: row capacity overflows u32");
    }
    nk::RowBandCounts counts{};
    counts.contact_rigid = static_cast<uint32_t>(contact_rows);
    counts.joint_limit = cap.joint_limit_rows_per_env;
    counts.joint_friction = cap.joint_friction_rows_per_env;
    counts.joint_drive = cap.joint_drive_rows_per_env;
    counts.bilateral_loop = cap.bilateral_loop_rows_per_env;
    counts.spatial_tendon = cap.spatial_tendon_rows_per_env;
    counts.material_stress = static_cast<uint32_t>(material_rows);
    nk::RowBandLayout layout{};
    if (!nk::ComputeRowBandLayout(counts, &layout)) {
        throw std::runtime_error("CookToModel: row capacity overflows u32");
    }
    cap.max_rows_per_env = layout.total_rows_per_env;
}

uint32_t RigidContactBase(const nk::Model& model) {
    const auto& cap = model.capacities;
    const uint64_t compact = cap.ParticleContactReserve(model.MpmParticlesPerEnv()) +
                             uint64_t{cap.ogc_contacts_per_env} + cap.mpm_contact_capacity_per_env;
    if (compact > cap.max_contacts_per_env)
        throw std::invalid_argument("contact capacity does not contain the material reserve");
    return cap.max_contacts_per_env - static_cast<uint32_t>(compact);
}

}  // namespace detail

void GrowContactBudgetForParticles(nk::ModelCapacities& cap, uint32_t rigid_base,
                                   uint32_t row_exempt) {
    if (row_exempt > cap.particles_per_env)
        throw std::runtime_error("CookToModel: grid particle slice exceeds its environment");
    const uint64_t reserve = cap.ParticleContactReserve(row_exempt);
    const uint64_t compact = reserve + cap.ogc_contacts_per_env +
                             cap.mpm_contact_capacity_per_env;
    const uint64_t total = static_cast<uint64_t>(rigid_base) + compact;
    const uint64_t rows =
        uint64_t{cap.rigid_contact_rows_per_env} +
        compact * nk::kPairDrivenParticleRowsPerSlot;
    if (total > 0xFFFFFFFFull || rows > 0xFFFFFFFFull) {
        throw std::runtime_error(
            "CookToModel: body<->particle contact budget overflows u32 "
            "(too many particles for the per-env contact slot block)");
    }
    cap.max_contacts_per_env = static_cast<uint32_t>(total);
    detail::SetRowCapacity(cap, rows);
    if (cap.mpm_grid_nodes_per_env > 0u || cap.ogc_contacts_per_env > 0u) {
        const uint32_t surfaces = cap.particle_surfaces_per_env > 0u ? cap.mpm_contact_capacity_per_env : 0u;
        const bool grid = cap.mpm_grid_nodes_per_env > 0u;
        const uint64_t endpoints = uint64_t{cap.OgcPointSlotCapacity()} * 2u +
            (grid ? nk::MpmPointEndpointCount(cap.particles_per_env, surfaces,
                                              cap.mpm_stress_cells_per_env) : 0u);
        const uint64_t terms = uint64_t{cap.OgcPointSlotCapacity()} * 6u +
            (grid ? nk::MpmPointEndpointTermCount(cap.particles_per_env, surfaces,
                                                  cap.mpm_stress_cells_per_env) : 0u);
        if (endpoints > std::numeric_limits<uint32_t>::max() || terms > std::numeric_limits<uint32_t>::max())
            throw std::invalid_argument("material contact endpoint capacity exceeds device indexing");
        cap.point_endpoints_per_env = static_cast<uint32_t>(endpoints);
        cap.point_endpoint_terms_per_env = static_cast<uint32_t>(terms);
    }
}

void SetOgcContactCapacity(nk::Model& model, uint32_t capacity) {
    const uint32_t rigid = detail::RigidContactBase(model);
    model.capacities.ogc_contacts_per_env = capacity;
    GrowContactBudgetForParticles(model.capacities, rigid, model.MpmParticlesPerEnv());
}

CookToModelResult CookToModel(const SceneIR& scene, int env_count) {
    return CookToModel(scene, env_count, CookToModelOptions{});
}

CookToModelResult CookToModel(const SceneIR& scene, int env_count,
                              const CookToModelOptions& options) {
    CookSceneOptions cook_options;
    cook_options.bake_sdf = options.bake_sdf;
    cook_options.general_single_hull = true;
    cook_options.bake_link_sdf = options.bake_link_sdf;
    cook_options.bake_fine_sdf = options.bake_fine_sdf;
    cook_options.fine_sdf_params = options.fine_sdf_params;
    CookToModelResult result =
        detail::CookSceneRigid(scene, env_count, cook_options, options.enable_contacts);
    nk::Model& model = result.model;
    model.contact_family = nk::ContactFamily::PairDriven;
    model.filter_cross_env = true;
    detail::BuildArticulationDofMaps(model);
    return result;
}

void ValidateMedia(const std::vector<MediaRecord>& media) {
    using Kind = MediaRecord::Kind;
    using Method = MediaRecord::Method;
    for (const MediaRecord& m : media) {
        bool legal = false;
        switch (m.kind) {
            case Kind::Cloth: legal = m.method == Method::Vbd; break;
            case Kind::SoftTet: legal = m.method == Method::MlsMpm || m.method == Method::Vbd; break;
            case Kind::Fluid: legal = m.method == Method::MlsMpm; break;
            case Kind::Granular: legal = m.method == Method::MlsMpm; break;
            case Kind::Cable: legal = m.method == Method::Vbd; break;
        }
        if (!legal) {
            throw std::runtime_error(
                "ValidateMedia: illegal medium (kind x method) -- cloth and cable solve "
                "as vertex blocks (vbd), tetrahedra as VBD or MLS-MPM, fluids and granular beds as MLS-MPM");
        }
        const float mk = m.mpm.model_kind;
        const bool dp_kind = mk > 3.5f && mk < 4.5f;
        if (dp_kind && m.kind != Kind::Granular) {
            throw std::runtime_error(
                "ValidateMedia: mpm model_kind 4 (Drucker-Prager) requires a "
                "Granular medium");
        }
        if (m.kind == Kind::Granular && mk != 0.0f && !dp_kind) {
            throw std::runtime_error(
                "ValidateMedia: a Granular medium is Drucker-Prager (mpm model_kind "
                "4 or unset); it cannot declare another constitutive");
        }
        if (!m.mpm_fills.empty() &&
            !(m.method == Method::MlsMpm &&
              (m.kind == Kind::Fluid || m.kind == Kind::Granular))) {
            throw std::runtime_error(
                "ValidateMedia: mpm_fills require a box MLS-MPM medium (fluid or granular)");
        }
        if (!m.cloth_regions.empty() && m.kind != Kind::Cloth)
            throw std::runtime_error("ValidateMedia: cloth_regions require a cloth medium");
        if (!m.tet_materials.empty() && !(m.kind == Kind::SoftTet && m.method == Method::Vbd))
            throw std::invalid_argument("tet_materials require a tetrahedral VBD medium");
        if (!m.mpm_materials.empty() && (m.method != Method::MlsMpm || m.baked.Empty()))
            throw std::invalid_argument("mpm_materials require a baked MLS-MPM particle medium");
        if (m.kind == Kind::Granular)
            for (const auto& material : m.mpm_materials)
                if (material.model_kind != 4.0f)
                    throw std::invalid_argument("Granular material table requires Drucker-Prager materials");
        if (m.method == Method::MlsMpm && !m.baked.Empty() && !m.mpm_fills.empty())
            throw std::invalid_argument("A baked particle medium cannot also sample box fills");
    }
}

// Co-resident [mpm | vertex blocks] cook: MPM occupies [0, n_mpm), VBD occupies [n_mpm, P).
void CookMpmVbd(nk::Model& model, uint32_t env_count, const MpmCookInput& mpm,
                const VbdCookInput& soft, float contact_d_min) {
    const uint32_t envs = env_count > 0 ? env_count : 1u;
    nk::ModelCapacities& cap = model.capacities;
    if (cap.env_count == 1u || cap.env_count == 0u) cap.env_count = envs;
    const uint32_t rigid_base = detail::RigidContactBase(model);

    const uint32_t n_mpm = static_cast<uint32_t>(mpm.positions.size());
    const uint32_t n_vbd = static_cast<uint32_t>(soft.positions.size());
    if (n_vbd == 0u) {
        CookMpmParticles(model, env_count, mpm);
        model.particles.pp_contact_d_min = contact_d_min;
        return;
    }
    if (n_mpm == 0u) {
        CookVbdParticles(model, env_count, soft);
        model.particles.pp_contact_d_min = contact_d_min;
        return;
    }

    CookMpmParticles(model, env_count, mpm);
    nk::Model::ModelParticles& mp = model.particles;

    nk::Model xtmp;
    CookVbdParticles(xtmp, env_count, soft);
    const nk::Model::ModelParticles& xp = xtmp.particles;
    mp.initial_pos.insert(mp.initial_pos.end(), xp.initial_pos.begin(), xp.initial_pos.end());
    mp.initial_vel.insert(mp.initial_vel.end(), xp.initial_vel.begin(), xp.initial_vel.end());
    mp.inv_mass.insert(mp.inv_mass.end(), xp.inv_mass.begin(), xp.inv_mass.end());
    for (uint32_t v : xp.aero_tri_verts) mp.aero_tri_verts.push_back(v + n_mpm);
    mp.aero_tri_area = xp.aero_tri_area;
    mp.aero_drag_normal = xp.aero_drag_normal;
    mp.aero_drag_tangent = xp.aero_drag_tangent;
    mp.aero_drag_max_dv = xp.aero_drag_max_dv;
    mp.half_thickness.insert(mp.half_thickness.end(), xp.half_thickness.begin(), xp.half_thickness.end());
    mp.self_half_thickness.insert(mp.self_half_thickness.end(), xp.self_half_thickness.begin(),
                                  xp.self_half_thickness.end());
    mp.friction.insert(mp.friction.end(), xp.friction.begin(), xp.friction.end());

    mp.surface_info = xp.surface_info;
    for (auto& info : mp.surface_info) info.vertex_offset += n_mpm;
    mp.surface_triangles = xp.surface_triangles;
    mp.surface_tree = xp.surface_tree;
    mp.surface_edge_info = xp.surface_edge_info;
    for (auto& info : mp.surface_edge_info) info.vertex_offset += n_mpm;
    mp.surface_edges = xp.surface_edges;
    mp.surface_edge_tree = xp.surface_edge_tree;
    mp.surface_triangle_edges = xp.surface_triangle_edges;
    mp.surface_triangle_vertex_owner = xp.surface_triangle_vertex_owner;
    mp.surface_thickness = xp.surface_thickness;
    mp.surface_self_thickness = xp.surface_self_thickness;
    mp.surface_self_contact = xp.surface_self_contact;
    cap.particle_surfaces_per_env = xtmp.capacities.particle_surfaces_per_env;
    cap.particle_surface_triangles = xtmp.capacities.particle_surface_triangles;
    cap.particle_surface_edges_per_env = xtmp.capacities.particle_surface_edges_per_env;
    cap.particle_surface_edge_nodes_per_env = xtmp.capacities.particle_surface_edge_nodes_per_env;
    cap.particle_surface_nodes_per_env = xtmp.capacities.particle_surface_nodes_per_env;
    cap.ogc_surface_reserve_per_env = xtmp.capacities.ogc_surface_reserve_per_env;

    mp.pp_contact_d_min = contact_d_min;
    mp.mode = nk::Model::ParticleMode::MpmVbd;
    mp.n_mpm_particles = n_mpm;
    cap.particles_per_env = n_mpm + n_vbd;
    detail::SetParticleSurfaceNeighbours(mp, cap);
    detail::SetParticleOgcCapacity(cap, n_vbd);
    cap.aero_tris_per_env = xtmp.capacities.aero_tris_per_env;
    detail::StageVertexBlocks(model, soft, n_mpm);
    GrowContactBudgetForParticles(cap, rigid_base, model.MpmParticlesPerEnv());
}

std::vector<MediaRenderSurface> BuildSceneMediaRenderSurfaces(
    const std::vector<MediaRecord>& media) {
    std::vector<MediaRenderSurface> surfaces;
    if (media.empty()) return surfaces;
    uint32_t base = 0u;
    detail::AppendMpmRenderSurfaces(media, base, surfaces);
    detail::AppendVbdRenderSurfaces(media, base, surfaces);
    return surfaces;
}

namespace {

float CrossContactDMin(const std::vector<MediaRecord>& media,
                       float particle_contact_radius) {
    float d_min = 2.0f * particle_contact_radius;
    if (d_min > 0.0f) return d_min;
    bool any_row_media = false;
    for (const MediaRecord& m : media) {
        if (m.method != MediaRecord::Method::MlsMpm) {
            any_row_media = true;
            break;
        }
    }
    for (const MediaRecord& m : media) {
        if (any_row_media && m.method == MediaRecord::Method::MlsMpm) continue;
        float sp = 0.0f;
        if (m.kind == MediaRecord::Kind::Cloth)
            sp = m.vbd.half_thickness > 0.0f ? 2.0f * m.vbd.half_thickness : m.cloth_grid.spacing;
        else if (m.kind == MediaRecord::Kind::SoftTet)
            sp = m.method == MediaRecord::Method::Vbd ? 2.0f * m.vbd.half_thickness : m.tet_sphere.cell_len;
        else if (m.kind == MediaRecord::Kind::Cable)
            sp = 2.0f * m.cable_line.radius;
        else
            sp = m.fluid_box.spacing;
        if (sp > 0.0f) d_min = (d_min > 0.0f) ? std::min(d_min, sp) : sp;
    }
    return d_min;
}

}  // namespace

void CookSceneMedia(nk::Model& model, uint32_t env_count,
                    const std::vector<MediaRecord>& media,
                    float particle_contact_radius) {
    if (media.empty()) return;
    ValidateMedia(media);

    bool have_mpm = false;
    for (const MediaRecord& m : media) {
        if (m.method == MediaRecord::Method::MlsMpm) have_mpm = true;
    }

    VbdCookInput soft;
    bool have_soft = false;
    for (const MediaRecord& m : media) {
        if (!IsVertexBlockMedium(m)) continue;
        detail::AppendSoftMedium(soft, m.kind == MediaRecord::Kind::Cloth ? BuildClothVertexBlockInput(m)
            : m.kind == MediaRecord::Kind::SoftTet ? BuildTetVertexBlockInput(m) : BuildCableVertexBlockInput(m));
        have_soft = true;
    }

    const float contact_d_min = CrossContactDMin(media, particle_contact_radius);
    if (have_mpm) {
        const auto mpm = BuildMpmInput(media);
        if (have_soft) {
            CookMpmVbd(model, env_count, mpm, soft, contact_d_min);
        } else {
            CookMpmParticles(model, env_count, mpm);
        }
        return;
    }
    if (!have_soft) return;
    CookVbdParticles(model, env_count, soft);
    model.particles.pp_contact_d_min = contact_d_min;
}

CookToModelResult CookSceneToModel(const SceneIR& scene, int env_count,
                                   const CookToModelOptions& options) {
    CookToModelResult result = CookToModel(scene, env_count, options);
    const uint32_t envs = env_count > 0 ? static_cast<uint32_t>(env_count) : 1u;
    CookSceneMedia(result.model, envs, scene.Media());
    return result;
}

}  // namespace nuka::scene::cook
