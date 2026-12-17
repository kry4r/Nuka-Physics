// Host cooking for MLS-MPM particles, grids, heterogeneous fills, and materials.

#include "scene/cook/cook_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "import/cooker/particle_volume_cooker.hpp"
#include "nk/material/hencky_j2.hpp"
#include "runtime/soft/tetmesh_topology.hpp"
#include "scene/asset/nka.hpp"

namespace nuka::scene::cook {

namespace {

struct MpmBoxFill {
    MediaRecord::FluidBox box;
    MediaMpmMaterial material;
    uint32_t render_material_id;
};

std::vector<MpmBoxFill> MpmBoxFills(const MediaRecord& media) {
    std::vector<MpmBoxFill> fills;
    fills.reserve(1u + media.mpm_fills.size());
    fills.push_back({media.fluid_box, media.mpm, media.render_material_id});
    for (const MediaRecord::MpmFill& f : media.mpm_fills) {
        fills.push_back({f.box, f.material,
                         f.render_material_id != kInvalidMaterial
                             ? f.render_material_id : media.render_material_id});
    }
    return fills;
}

uint32_t AppendMpmFillSurfaces(std::vector<MediaRenderSurface>& out,
                               const MediaRecord& media, uint32_t base) {
    uint32_t first = base;
    const size_t begin = out.size();
    for (const MpmBoxFill& f : MpmBoxFills(media)) {
        import::cooker::ParticleVolumeSpec spec;
        spec.min_corner = f.box.min;
        spec.max_corner = f.box.max;
        spec.spacing = f.box.spacing;
        const uint32_t cnt = import::cooker::ParticleBoxLatticeCounts(spec).total;
        if (cnt == 0u) continue;
        MediaRenderSurface s;
        s.particle_radius = 0.5f * f.box.spacing;
        if (media.kind != MediaRecord::Kind::Granular)
            s.surface_spacing = f.box.spacing;
        s.particle_first = first;
        s.particle_count = cnt;
        s.render_material_id = f.render_material_id;
        detail::ApplyGrainSkin(s, media.render_skin);
        if (out.size() > begin && s.surface_spacing > 0.0f &&
            out.back().surface_spacing == s.surface_spacing &&
            out.back().render_material_id == s.render_material_id &&
            out.back().particle_first + out.back().particle_count == first) {
            out.back().particle_count += cnt;
        } else {
            out.push_back(std::move(s));
        }
        first += cnt;
    }
    return first - base;
}

MpmMaterialInput MpmConstitutive(const MediaMpmMaterial& m) {
    MpmMaterialInput r;
    r.youngs = m.youngs;
    r.poisson = m.poisson;
    r.density = m.density;
    r.dp_friction = m.dp_friction;
    r.dp_cohesion = m.dp_cohesion;
    r.model_kind = m.model_kind;
    r.bulk_modulus = m.bulk_modulus;
    r.tait_gamma = m.tait_gamma;
    r.viscosity = m.viscosity;
    r.yield_stress = m.yield_stress;
    r.hardening_modulus = m.hardening_modulus;
    return r;
}

// Samples heterogeneous box sub-fills with per-fill materials onto a shared grid.
MpmCookInput BuildMpmInputFills(const MediaRecord& media) {
    MpmCookInput in;
    const MediaMpmMaterial& grid = media.mpm;
    bool have = false;
    math::Vec3 lo{0.0f, 0.0f, 0.0f}, hi{0.0f, 0.0f, 0.0f};
    for (const MpmBoxFill& f : MpmBoxFills(media)) {
        const MediaRecord::FluidBox& b = f.box;
        if (!(b.spacing > 0.0f && b.max.x > b.min.x && b.max.y > b.min.y &&
              b.max.z > b.min.z)) continue;
        const float density = (f.material.model_kind == nk::MpmMaterial::kHenckyJ2 ||
                               f.material.model_kind == nk::MpmMaterial::kHenckyElastic) ?
            f.material.density : (f.material.density > 0.0f ? f.material.density : 1000.0f);
        import::cooker::ParticleVolumeSpec spec;
        spec.min_corner = b.min;
        spec.max_corner = b.max;
        spec.spacing = b.spacing;
        spec.rest_density = density;
        spec.position_jitter = b.position_jitter;
        const std::vector<math::Vec3> pos = import::cooker::CookParticleBox(spec).positions;
        if (pos.empty()) continue;
        const uint32_t mid = static_cast<uint32_t>(in.materials.size());
        const float vol0 = b.spacing * b.spacing * b.spacing;
        const float inv_m = vol0 > 0.0f ? 1.0f / (density * vol0) : 0.0f;
        for (const math::Vec3& p : pos) {
            in.positions.push_back(p);
            in.velocities.push_back(math::Vec3::Zero());
            in.inv_mass.push_back(inv_m);
            in.vol0.push_back(vol0);
            in.material_id.push_back(mid);
        }
        MpmMaterialInput mi = MpmConstitutive(f.material);
        mi.density = density;
        mi.model_kind = media.kind == MediaRecord::Kind::Granular
                            ? 4.0f : f.material.model_kind;
        in.materials.push_back(mi);
        if (!have) {
            lo = b.min;
            hi = b.max;
            have = true;
        } else {
            lo = math::Vec3{std::min(lo.x, b.min.x), std::min(lo.y, b.min.y),
                            std::min(lo.z, b.min.z)};
            hi = math::Vec3{std::max(hi.x, b.max.x), std::max(hi.y, b.max.y),
                            std::max(hi.z, b.max.z)};
        }
    }
    in.dx = grid.dx;
    in.contact_capacity = grid.contact_capacity;
    in.substeps = grid.substeps;
    in.implicit_stress = grid.implicit_stress;
    in.floor_normal = grid.floor_normal;
    in.floor_d = grid.floor_d;
    in.floor_friction = grid.floor_friction;
    if (grid.dx > 0.0f && have) {
        const float margin = 4.0f * grid.dx;
        const float base_z = std::min(lo.z, grid.floor_d) - margin;
        const float top_z =
            hi.z + (hi.z - lo.z) + margin + std::max(0.0f, grid.loft_headroom);
        in.grid_origin = math::Vec3{lo.x - margin, lo.y - margin, base_z};
        auto cells = [&](float extent) {
            return static_cast<uint32_t>(std::ceil(extent / grid.dx)) + 1u;
        };
        in.grid_dims[0] = cells((hi.x - lo.x) + 2.0f * margin);
        in.grid_dims[1] = cells((hi.y - lo.y) + 2.0f * margin);
        in.grid_dims[2] = cells(top_z - base_z);
    }
    return in;
}

MpmCookInput BuildBakedMpmInput(const MediaRecord& media) {
    if (media.baked.fourcc != NkaTagPset()) throw std::invalid_argument("Baked MLS-MPM requires a PSET asset");
    const auto p = DecodeParticleSet(NkaFile::Open(media.baked.nka_path).LoadChunk(NkaTagPset(), media.baked.index));
    const auto& m = media.mpm;
    if (!(std::isfinite(m.dx) && m.dx > 0 && std::isfinite(m.loft_headroom) && m.loft_headroom >= 0 &&
          std::isfinite(m.floor_d) && std::isfinite(m.floor_friction) && m.floor_friction >= 0 &&
          std::isfinite(m.particle_radius) && m.particle_radius >= 0 && m.substeps > 0 &&
          std::isfinite(m.floor_normal.x) && std::isfinite(m.floor_normal.y) &&
          std::isfinite(m.floor_normal.z) && m.floor_normal.LengthSq() > 1e-12f &&
          std::isfinite(m.floor_normal.LengthSq())))
        throw std::invalid_argument("Baked MLS-MPM requires finite grid, floor and render parameters");
    MpmCookInput in;
    math::Vec3 lo{p.positions[0], p.positions[1], p.positions[2]}, hi = lo;
    for (size_t i = 0; i < p.positions.size(); i += 3) {
        const math::Vec3 x{p.positions[i], p.positions[i + 1], p.positions[i + 2]};
        in.positions.push_back(x);
        in.velocities.push_back(p.velocities.empty() ? math::Vec3{} :
            math::Vec3{p.velocities[i], p.velocities[i + 1], p.velocities[i + 2]});
        lo = {std::min(lo.x, x.x), std::min(lo.y, x.y), std::min(lo.z, x.z)};
        hi = {std::max(hi.x, x.x), std::max(hi.y, x.y), std::max(hi.z, x.z)};
    }
    in.inv_mass = p.inverse_masses;
    in.vol0 = p.rest_volumes;
    in.elastic_deformation = p.elastic_deformation;
    in.affine_velocity = p.affine_velocity;
    in.plastic_deformation = p.plastic_deformation;
    in.equivalent_plastic_strain = p.equivalent_plastic_strain;
    in.material = MpmConstitutive(m);
    if (media.kind == MediaRecord::Kind::Granular && media.mpm_materials.empty()) in.material.model_kind = 4;
    for (const auto& material : media.mpm_materials) in.materials.push_back(MpmConstitutive(material));
    in.material_id = p.material_ids;
    const size_t materials = std::max(size_t{1}, in.materials.size());
    for (uint32_t id : in.material_id)
        if (id >= materials)
            throw std::invalid_argument("PSET material ID exceeds the scene material table");
    if (!in.materials.empty() && in.material_id.empty()) in.material_id.assign(in.positions.size(), 0u);
    in.dx = m.dx;
    in.substeps = m.substeps;
    in.contact_capacity = m.contact_capacity;
    in.implicit_stress = m.implicit_stress;
    in.floor_normal = m.floor_normal;
    in.floor_d = m.floor_d;
    in.floor_friction = m.floor_friction;
    const bool explicit_grid = m.grid_dims[0] || m.grid_dims[1] || m.grid_dims[2];
    if (explicit_grid) {
        in.grid_origin = m.grid_origin;
        for (size_t i = 0; i < 3; ++i) in.grid_dims[i] = m.grid_dims[i];
    } else {
        const double margin = 4.0 * m.dx;
        const auto normal = m.floor_normal / m.floor_normal.Length();
        const double floor_z = normal.z > 0 ?
            (double(m.floor_d) - double(normal.x) * (normal.x >= 0 ? hi.x : lo.x) -
             double(normal.y) * (normal.y >= 0 ? hi.y : lo.y)) / normal.z : lo.z;
        const double base = std::min(double(lo.z), floor_z) - margin;
        const double top = double(hi.z) + (double(hi.z) - lo.z) + margin + m.loft_headroom;
        in.grid_origin = {float(lo.x - margin), float(lo.y - margin), float(base)};
        const double extents[3] = {double(hi.x) - lo.x + 2 * margin, double(hi.y) - lo.y + 2 * margin, top - base};
        for (size_t i = 0; i < 3; ++i) {
            const double nodes = std::ceil(extents[i] / m.dx) + 1;
            if (!(nodes >= nk::kMpmStencilWidth && nodes <= UINT32_MAX))
                throw std::invalid_argument("PSET grid extent exceeds index range");
            in.grid_dims[i] = uint32_t(nodes);
        }
    }
    const float origin[3] = {in.grid_origin.x, in.grid_origin.y, in.grid_origin.z};
    const float lower[3] = {lo.x, lo.y, lo.z}, upper[3] = {hi.x, hi.y, hi.z};
    for (size_t i = 0; i < 3; ++i)
        if (!(std::isfinite(origin[i]) && in.grid_dims[i] >= nk::kMpmStencilWidth &&
              double(lower[i]) >= double(origin[i]) + m.dx &&
              double(upper[i]) <= double(origin[i]) + double(m.dx) * (in.grid_dims[i] - 2u)))
            throw std::invalid_argument("PSET particles require one cell of grid padding on every side");
    return in;
}

}  // namespace

namespace detail {

void AppendMpmRenderSurfaces(const std::vector<MediaRecord>& media, uint32_t& base,
                             std::vector<MediaRenderSurface>& surfaces) {
    const auto tag = [&](size_t first, const MediaRecord& m) {
        for (size_t i = first; i < surfaces.size(); ++i) surfaces[i].medium = m.id;
    };
    for (const MediaRecord& m : media) {
        if (m.method != MediaRecord::Method::MlsMpm) continue;
        const size_t first = surfaces.size();
        if (!m.mpm_fills.empty()) {
            base += AppendMpmFillSurfaces(surfaces, m, base);
        } else {
            const uint32_t n_mpm = static_cast<uint32_t>(BuildMpmInput(m).positions.size());
            const float sp = !m.baked.Empty() ? 2.0f * (m.mpm.particle_radius > 0 ? m.mpm.particle_radius : 0.5f * m.mpm.dx)
                : m.kind == MediaRecord::Kind::SoftTet ? m.tet_sphere.cell_len : m.fluid_box.spacing;
            if (sp > 0.0f && n_mpm > 0u) {
                MediaRenderSurface s;
                s.particle_radius = 0.5f * sp;
                if (m.kind != MediaRecord::Kind::Granular)
                    s.surface_spacing = sp;
                s.particle_first = base;
                s.particle_count = n_mpm;
                s.render_material_id = m.render_material_id;
                ApplyGrainSkin(s, m.render_skin);
                surfaces.push_back(std::move(s));
            }
            base += n_mpm;
        }
        tag(first, m);
    }
}

}  // namespace detail

void CookMpmParticles(nk::Model& model, uint32_t env_count, const MpmCookInput& in) {
    const size_t input_count = in.positions.size();
    if (input_count > UINT32_MAX || (!in.velocities.empty() && in.velocities.size() != input_count) ||
        (!in.inv_mass.empty() && in.inv_mass.size() != input_count) || (!in.vol0.empty() && in.vol0.size() != input_count) ||
        (!in.material_id.empty() && in.material_id.size() != input_count) ||
        (!in.elastic_deformation.empty() && in.elastic_deformation.size() != 9u * input_count) ||
        (!in.affine_velocity.empty() && in.affine_velocity.size() != 9u * input_count) ||
        (!in.plastic_deformation.empty() && in.plastic_deformation.size() != 9u * input_count) ||
        (!in.equivalent_plastic_strain.empty() && in.equivalent_plastic_strain.size() != input_count))
        throw std::invalid_argument("CookMpmParticles: inconsistent initial particle streams");
    const uint32_t envs = env_count > 0 ? env_count : 1u;
    nk::ModelCapacities& cap = model.capacities;
    if (cap.env_count == 1u || cap.env_count == 0u) cap.env_count = envs;
    const uint32_t rigid_base = detail::RigidContactBase(model);
    if (!(std::isfinite(in.dx) && in.dx > 0.0f) || !std::isfinite(in.grid_origin.x) ||
        !std::isfinite(in.grid_origin.y) || !std::isfinite(in.grid_origin.z) || in.grid_dims[0] < nk::kMpmStencilWidth ||
        in.grid_dims[1] < nk::kMpmStencilWidth || in.grid_dims[2] < nk::kMpmStencilWidth) {
        throw std::runtime_error(
            "CookMpmParticles: an MLS-MPM medium needs a positive cell size dx and "
            "at least two nodes per grid axis");
    }

    nk::Model::ModelParticles& mp = model.particles;
    mp.mode = nk::Model::ParticleMode::Mpm;
    mp.surface_info.clear();
    mp.surface_triangles.clear();
    mp.surface_tree.clear();
    mp.surface_thickness.clear();
    mp.surface_self_thickness.clear();
    mp.surface_self_contact.clear();
    mp.surface_neighbour_offsets.clear();
    mp.surface_neighbours.clear();
    cap.particle_surfaces_per_env = 0u;
    cap.particle_surface_neighbours_per_env = 0u;
    cap.particle_surface_triangles = 0u;
    cap.particle_surface_nodes_per_env = 0u;
    cap.point_endpoints_per_env = 0u;
    cap.point_endpoint_terms_per_env = 0u;
    mp.initial_pos = in.positions;
    mp.initial_vel = in.velocities;
    mp.inv_mass = in.inv_mass;
    if (mp.initial_vel.size() != mp.initial_pos.size()) {
        mp.initial_vel.assign(mp.initial_pos.size(), math::Vec3::Zero());
    }
    if (mp.inv_mass.size() != mp.initial_pos.size()) {
        mp.inv_mass.assign(mp.initial_pos.size(), 1.0f);
    }
    const size_t n = mp.initial_pos.size();
    mp.initial_F.assign(n * 9u, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        mp.initial_F[i * 9u + 0u] = 1.0f;
        mp.initial_F[i * 9u + 4u] = 1.0f;
        mp.initial_F[i * 9u + 8u] = 1.0f;
    }
    if (!in.elastic_deformation.empty()) mp.initial_F = in.elastic_deformation;
    mp.initial_C = in.affine_velocity;
    mp.initial_plastic_F = in.plastic_deformation;
    mp.initial_equivalent_plastic_strain = in.equivalent_plastic_strain;
    mp.initial_vol0 = in.vol0;
    if (mp.initial_vol0.size() != n) mp.initial_vol0.assign(n, in.dx * in.dx * in.dx);
    mp.half_thickness.assign(n, 0.0f);
    mp.self_half_thickness.assign(n, 0.0f);
    mp.friction.assign(n, 0.0f);

    auto to_material = [](const MpmMaterialInput& mi) {
        nk::MpmMaterial m;
        m.youngs = mi.youngs;
        m.poisson = mi.poisson;
        m.density = mi.density;
        m.dp_friction = mi.dp_friction;
        m.dp_cohesion = mi.dp_cohesion;
        m.model_kind = mi.model_kind;
        m.bulk_modulus = mi.bulk_modulus;
        m.tait_gamma = mi.tait_gamma;
        m.viscosity = mi.viscosity;
        m.yield_stress = mi.yield_stress;
        m.hardening_modulus = mi.hardening_modulus;
        if (!nk::material::ValidMpmMaterial(m))
            throw std::invalid_argument("CookMpmParticles: unknown or invalid MPM material");
        return m;
    };
    if (in.materials.empty()) {
        for (uint32_t id : in.material_id)
            if (id != 0)
                throw std::invalid_argument("CookMpmParticles: homogeneous material requires particle material ID zero");
        mp.initial_material_id.assign(n, 0u);
        model.mpm_materials = {to_material(in.material)};
        cap.mpm_material_count = 1u;
    } else {
        model.mpm_materials.clear();
        model.mpm_materials.reserve(in.materials.size());
        for (const MpmMaterialInput& mi : in.materials) {
            model.mpm_materials.push_back(to_material(mi));
        }
        cap.mpm_material_count = static_cast<uint32_t>(in.materials.size());
        if (in.material_id.size() == n) mp.initial_material_id = in.material_id;
        else mp.initial_material_id.assign(n, 0u);
    }
    cap.mpm_plastic_state = std::any_of(model.mpm_materials.begin(), model.mpm_materials.end(),
        [](const nk::MpmMaterial& m) { return m.model_kind == nk::MpmMaterial::kHenckyJ2; });
    for (uint32_t id : mp.initial_material_id)
        if (id >= cap.mpm_material_count)
            throw std::invalid_argument("CookMpmParticles: particle material index is out of range");

    uint64_t nodes64 = 1;
    for (uint32_t dim : in.grid_dims) {
        if (dim > UINT32_MAX / (nk::kMpmLattices * nodes64))
            throw std::invalid_argument("CookMpmParticles: MPM grid node product exceeds device indexing");
        nodes64 *= dim;
    }
    cap.mpm_grid_nodes_per_env = static_cast<uint32_t>(nk::kMpmLattices * nodes64);
    cap.mpm_contact_capacity_per_env = in.contact_capacity != 0u ? in.contact_capacity :
        static_cast<uint32_t>(std::min(nodes64, uint64_t{nk::kMpmStencilNodes} * n));
    cap.mpm_stress_cells_per_env = in.implicit_stress ? static_cast<uint32_t>(n) : 0u;
    mp.mpm_grid_min = in.grid_origin;
    mp.mpm_grid_dims[0] = in.grid_dims[0];
    mp.mpm_grid_dims[1] = in.grid_dims[1];
    mp.mpm_grid_dims[2] = in.grid_dims[2];
    mp.mpm_cell_size = in.dx;
    mp.mpm_substeps = in.substeps == 0u ? 1u : in.substeps;
    const math::Vec3 fn = in.floor_normal;
    const float nlen = fn.Length();
    mp.mpm_floor_normal = nlen > 1e-6f ? fn * (1.0f / nlen) : math::Vec3{0.0f, 0.0f, 1.0f};
    mp.mpm_floor_d = in.floor_d;
    mp.mpm_floor_friction = in.floor_friction;

    cap.particles_per_env = static_cast<uint32_t>(n);
    GrowContactBudgetForParticles(cap, rigid_base, model.MpmParticlesPerEnv());
}

MpmCookInput BuildMpmInput(const MediaRecord& media) {
    if (!media.baked.Empty()) return BuildBakedMpmInput(media);
    if (!media.mpm_fills.empty()) return BuildMpmInputFills(media);
    MpmCookInput in;
    const MediaMpmMaterial& mp = media.mpm;
    const float density = (mp.model_kind == nk::MpmMaterial::kHenckyJ2 ||
                           mp.model_kind == nk::MpmMaterial::kHenckyElastic) ?
        mp.density : (mp.density > 0.0f ? mp.density : 1000.0f);
    math::Vec3 lo{0.0f, 0.0f, 0.0f}, hi{0.0f, 0.0f, 0.0f};
    float vol0 = 0.0f;

    if (media.kind == MediaRecord::Kind::Fluid ||
        media.kind == MediaRecord::Kind::Granular) {
        const MediaRecord::FluidBox& b = media.fluid_box;
        if (b.spacing > 0.0f && b.max.x > b.min.x && b.max.y > b.min.y &&
            b.max.z > b.min.z) {
            import::cooker::ParticleVolumeSpec spec;
            spec.min_corner = b.min;
            spec.max_corner = b.max;
            spec.spacing = b.spacing;
            spec.rest_density = density;
            spec.position_jitter = b.position_jitter;
            in.positions = import::cooker::CookParticleBox(spec).positions;
            vol0 = b.spacing * b.spacing * b.spacing;
            lo = b.min;
            hi = b.max;
        }
    } else {
        const MediaRecord::TetSphere& ts = media.tet_sphere;
        if (ts.radius > 0.0f && ts.cells >= 2u && ts.cell_len > 0.0f) {
            const runtime::soft::TetLattice lat = runtime::soft::BuildSphereTetLattice(
                math::Vec3{0.0f, 0.0f, 0.0f}, ts.radius, ts.cells, ts.cell_len);
            in.positions = lat.rest;
            for (math::Vec3& p : in.positions) p = p + ts.center;
            vol0 = ts.cell_len * ts.cell_len * ts.cell_len;
            lo = ts.center - math::Vec3{ts.radius, ts.radius, ts.radius};
            hi = ts.center + math::Vec3{ts.radius, ts.radius, ts.radius};
        }
    }
    const size_t n = in.positions.size();
    in.velocities.assign(n, math::Vec3::Zero());
    in.inv_mass.assign(n, vol0 > 0.0f ? 1.0f / (density * vol0) : 0.0f);
    in.vol0.assign(n, vol0);
    in.material = MpmConstitutive(mp);
    in.material.density = density;
    in.material.model_kind = media.kind == MediaRecord::Kind::Granular ? 4.0f : mp.model_kind;
    in.dx = mp.dx;
    in.contact_capacity = mp.contact_capacity;
    in.substeps = mp.substeps;
    in.implicit_stress = mp.implicit_stress;
    in.floor_normal = mp.floor_normal;
    in.floor_d = mp.floor_d;
    in.floor_friction = mp.floor_friction;
    if (mp.dx > 0.0f) {
        const float margin = 4.0f * mp.dx;
        const float base_z = std::min(lo.z, mp.floor_d) - margin;
        const float top_z =
            hi.z + (hi.z - lo.z) + margin + std::max(0.0f, mp.loft_headroom);
        in.grid_origin = math::Vec3{lo.x - margin, lo.y - margin, base_z};
        auto cells = [&](float extent) {
            return static_cast<uint32_t>(std::ceil(extent / mp.dx)) + 1u;
        };
        in.grid_dims[0] = cells((hi.x - lo.x) + 2.0f * margin);
        in.grid_dims[1] = cells((hi.y - lo.y) + 2.0f * margin);
        in.grid_dims[2] = cells(top_z - base_z);
    }
    return in;
}

MpmCookInput BuildMpmInput(const std::vector<MediaRecord>& media) {
    MpmCookInput combined;
    bool have = false;
    for (const auto& medium : media) {
        if (medium.method != MediaRecord::Method::MlsMpm) continue;
        auto next = BuildMpmInput(medium);
        if (!have) {
            combined = std::move(next);
            have = true;
            continue;
        }
        if (!(combined.dx > 0.0f) || next.dx != combined.dx ||
            next.floor_normal.x != combined.floor_normal.x ||
            next.floor_normal.y != combined.floor_normal.y ||
            next.floor_normal.z != combined.floor_normal.z ||
            next.floor_d != combined.floor_d || next.floor_friction != combined.floor_friction ||
            next.implicit_stress != combined.implicit_stress)
            throw std::runtime_error(
                "MLS-MPM media sharing a grid require matching dx, floor and pressure integration");
        const auto materialize = [](MpmCookInput& input) {
            if (input.materials.empty()) {
                input.materials.push_back(input.material);
                input.material_id.assign(input.positions.size(), 0u);
            }
        };
        materialize(combined);
        materialize(next);
        const size_t material_base = combined.materials.size();
        if (material_base + next.materials.size() > std::numeric_limits<uint32_t>::max() ||
            combined.positions.size() + next.positions.size() > std::numeric_limits<uint32_t>::max())
            throw std::length_error("MLS-MPM media exceed the model index capacity");
        for (uint32_t& id : next.material_id) id += static_cast<uint32_t>(material_base);
        const auto append = [](auto& destination, const auto& source) {
            destination.insert(destination.end(), source.begin(), source.end());
        };
        append(combined.positions, next.positions);
        append(combined.velocities, next.velocities);
        append(combined.inv_mass, next.inv_mass);
        append(combined.vol0, next.vol0);
        const auto append_state = [&](auto& destination, auto& source, size_t width, bool identity) {
            if (destination.empty() && source.empty()) return;
            const size_t previous = combined.positions.size() - next.positions.size();
            const auto fill = [width, identity](auto& stream, size_t count) {
                stream.assign(count * width, 0.0f);
                if (identity)
                    for (size_t i = 0; i < count; ++i)
                        stream[i * width] = stream[i * width + 4u] = stream[i * width + 8u] = 1.0f;
            };
            if (destination.empty()) fill(destination, previous);
            if (source.empty()) fill(source, next.positions.size());
            append(destination, source);
        };
        append_state(combined.elastic_deformation, next.elastic_deformation, 9u, true);
        append_state(combined.affine_velocity, next.affine_velocity, 9u, false);
        append_state(combined.plastic_deformation, next.plastic_deformation, 9u, true);
        append_state(combined.equivalent_plastic_strain, next.equivalent_plastic_strain, 1u, false);
        append(combined.materials, next.materials);
        append(combined.material_id, next.material_id);
        combined.substeps = std::max(combined.substeps, next.substeps);
        const uint64_t contacts = uint64_t{combined.contact_capacity} + next.contact_capacity;
        if (contacts > std::numeric_limits<uint32_t>::max())
            throw std::length_error("MLS-MPM contact capacity exceeds the model index capacity");
        combined.contact_capacity = combined.contact_capacity && next.contact_capacity
            ? static_cast<uint32_t>(contacts) : 0u;
        float* origin[] = {&combined.grid_origin.x, &combined.grid_origin.y, &combined.grid_origin.z};
        const float other[] = {next.grid_origin.x, next.grid_origin.y, next.grid_origin.z};
        for (uint32_t axis = 0u; axis < 3u; ++axis) {
            const double upper = std::max(
                double(*origin[axis]) + double(combined.dx) * (combined.grid_dims[axis] - 1u),
                double(other[axis]) + double(next.dx) * (next.grid_dims[axis] - 1u));
            *origin[axis] = std::min(*origin[axis], other[axis]);
            const double cells = std::ceil((upper - *origin[axis]) / combined.dx) + 1.0;
            if (!(cells > 0.0) || cells > std::numeric_limits<uint32_t>::max())
                throw std::length_error("MLS-MPM shared grid exceeds the model index capacity");
            combined.grid_dims[axis] = static_cast<uint32_t>(cells);
        }
    }
    return combined;
}

}  // namespace nuka::scene::cook
