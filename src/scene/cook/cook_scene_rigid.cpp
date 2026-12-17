// Host cooking for rigid bodies, articulations, contacts, drives, limits, and sensors.

#include "scene/cook/cook_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "nk/model/contact_capacity.hpp"
#include "nk/model/loop_closure.hpp"
#include "nk/model/spatial_tendon.hpp"
#include "runtime/articulation/articulation_cooker.hpp"
#include "runtime/articulation/articulation_state.hpp"
#include "scene/ecs/components.hpp"
#include "scene/graph/scene_graph.hpp"
#include "scene/terrain/terrain_field.hpp"

namespace nuka::scene::cook {

namespace {

// ExportObs layout: base pose (pos + quat) followed by per-link q and qdot.
constexpr uint32_t kObsBasePoseFloats = 7u;
constexpr uint32_t kObsChannelsPerLink = 2u;

// Resolves authored articulation initial conditions from ECS components or SceneIR maps.
bool ResolveAuthoredIC(const SceneIR& scene, uint32_t root_body, uint32_t link_count,
                       std::vector<float>& out_qpos, math::Transform& out_root) {
    const EntityId root_ent = root_body != ~uint32_t(0)
                                  ? scene.EntityOfBody(root_body)
                                  : kInvalidEntity;

    if (root_ent != kInvalidEntity) {
        if (const InitialStateComponent* ic =
                scene.Ecs().Get<InitialStateComponent>(root_ent)) {
            if (ic->qpos.size() == link_count) {
                out_qpos = ic->qpos;
                out_root = ic->root;
                return true;
            }
        }
    }

    const SceneInitialState& map = scene.InitialState();
    if (map.empty()) return false;

    std::string root_path;
    if (root_ent != kInvalidEntity) {
        if (const auto node = scene.Ecs().NodeOf(root_ent)) {
            root_path = scene.Tree().PathOf(node);
        }
    }
    if (!root_path.empty()) {
        if (const auto it = map.find(root_path); it != map.end() &&
                                                 it->second.qpos.size() == link_count) {
            out_qpos = it->second.qpos;
            out_root = it->second.root;
            return true;
        }
        for (const auto& [key, art_ic] : map) {
            if (art_ic.qpos.size() != link_count) continue;
            if (root_path.size() > key.size() &&
                root_path.compare(0, key.size(), key) == 0 &&
                root_path[key.size()] == '/') {
                out_qpos = art_ic.qpos;
                out_root = art_ic.root;
                return true;
            }
        }
    }
    if (map.size() == 1u && map.begin()->second.qpos.size() == link_count) {
        out_qpos = map.begin()->second.qpos;
        out_root = map.begin()->second.root;
        return true;
    }
    return false;
}

// Each cooked shape owns independently writable contact parameters.
uint32_t BucketFor(const CookedBlob& blob, uint32_t shape_row,
                   std::vector<nk::ModelMaterialBucket>& buckets) {
    nk::ContactProfileV1 profile;
    const auto& cp = blob.contact_params;
    profile.law_source = cp.law_sources[shape_row];
    profile.friction_spin = cp.friction_spin[shape_row];
    profile.friction_roll = cp.friction_roll[shape_row];
    profile.flags = blob.solver_options.refsafe ? nk::kContactProfileFlagRefsafe : 0u;
    if (shape_row < cp.frictions.size()) profile.mu1 = profile.mu2 = cp.frictions[shape_row];
    if (shape_row < cp.solref0.size()) profile.solref[0] = cp.solref0[shape_row];
    if (shape_row < cp.solref1.size()) profile.solref[1] = cp.solref1[shape_row];
    if (shape_row * 5u + 4u < cp.solimp.size())
        for (uint32_t i = 0u; i < 5u; ++i) profile.solimp[i] = cp.solimp[shape_row * 5u + i];
    if (shape_row < cp.solmix.size()) profile.solmix = cp.solmix[shape_row];
    if (shape_row < cp.margins.size()) profile.margin = cp.margins[shape_row];
    if (shape_row < cp.gaps.size()) profile.gap = cp.gaps[shape_row];
    if (shape_row < cp.priorities.size()) profile.priority = cp.priorities[shape_row];
    if (shape_row < cp.condims.size()) profile.condim = cp.condims[shape_row];

    nk::ModelMaterialBucket source(profile), row;
    if (!nk::CanonicalizeContactProfileForUpload(source, &row)) {
        throw std::runtime_error(
            "CookToModel: contact profile of shape row " + std::to_string(shape_row) + " (condim " +
            std::to_string(profile.condim) + ", friction " + std::to_string(profile.mu1) + ", margin " +
            std::to_string(profile.margin) + ", gap " + std::to_string(profile.gap) +
            ") requires finite values, nonnegative friction, condim 1/3, and nonnegative margin/gap");
    }
    buckets.push_back(row);
    return static_cast<uint32_t>(buckets.size() - 1u);
}

// Authored pair contact profile, adopting the MuJoCo law if either shape uses it.
uint32_t PairBucketFor(const CookedBlob& blob, const CookedExplicitPair& pair,
                       std::vector<nk::ModelMaterialBucket>& buckets,
                       std::vector<std::string>& names) {
    const auto& ids = blob.shapes.source_ids;
    const auto row1 = std::find(ids.begin(), ids.end(), pair.geom1);
    const auto row2 = std::find(ids.begin(), ids.end(), pair.geom2);
    if (row1 == ids.end() || row2 == ids.end())
        throw std::runtime_error("CookToModel: a contact pair names a shape without cooked collision rows");
    const auto& cp = blob.contact_params;
    const uint32_t a = static_cast<uint32_t>(row1 - ids.begin());
    const uint32_t b = static_cast<uint32_t>(row2 - ids.begin());
    const std::string name = cp.names[a] + "|" + cp.names[b];
    const MergedContactParams& p = pair.params;
    nk::ContactProfileV1 profile;
    profile.flags = blob.solver_options.refsafe ? nk::kContactProfileFlagRefsafe : 0u;
    profile.law_source = cp.law_sources[a] == constraint::LawSource::MuJoCo ? cp.law_sources[a] : cp.law_sources[b];
    profile.mu1 = p.mu1;
    profile.mu2 = p.mu2;
    profile.friction_spin = p.friction_spin;
    profile.friction_roll = p.friction_roll;
    for (uint32_t i = 0u; i < 2u; ++i) profile.solref[i] = p.solref[i];
    for (uint32_t i = 0u; i < 2u; ++i) profile.solreffriction[i] = p.solreffriction[i];
    for (uint32_t i = 0u; i < 5u; ++i) profile.solimp[i] = p.solimp[i];
    profile.margin = p.margin;
    profile.gap = p.gap;
    profile.condim = p.condim;
    nk::ModelMaterialBucket source(profile), row;
    if (!nk::CanonicalizeContactProfileForUpload(source, &row))
        throw std::runtime_error("CookToModel: contact pair " + name + " (condim " + std::to_string(p.condim) +
                                 ") requires finite values, nonnegative friction, condim 1/3, and nonnegative "
                                 "margin/gap");
    buckets.push_back(row);
    names.push_back(name);
    return static_cast<uint32_t>(buckets.size() - 1u);
}

// Cooks spatial/fixed tendons, wrap geoms, rest lengths, and tendon actuators into the model.
void CookSpatialTendons(const SceneIR& scene, const CookedBlob& blob, nk::Model& model) {
    if (scene.SpatialTendons().empty()) return;
    auto& cap = model.capacities;
    const auto resolve_body = [&](BodyId body_id, uint32_t& owner_kind, uint32_t& owner_index,
                                  uint32_t& link_index, math::Transform& rest_pose) {
        owner_kind = nk::kNkSideStatic;
        owner_index = ~uint32_t(0);
        link_index = ~uint32_t(0);
        rest_pose = math::Transform::Identity();
        if (body_id == kInvalidBody) return;
        if (body_id >= blob.body_count)
            throw std::runtime_error("CookSpatialTendons: site or wrap geom references invalid body");
        if (body_id < model.body_to_link.size() && model.body_to_link[body_id] != ~uint32_t(0)) {
            owner_kind = nk::kNkSideArtic;
            link_index = model.body_to_link[body_id];
            owner_index = body_id < model.body_to_articulation.size() ? model.body_to_articulation[body_id] : 0u;
            if (link_index < model.articulation.initial_link_pose.size())
                rest_pose = model.articulation.initial_link_pose[link_index];
            return;
        }
        if (body_id < blob.bodies.poses.size()) rest_pose = blob.bodies.poses[body_id];
        const bool is_static = body_id < blob.bodies.is_static.size() && blob.bodies.is_static[body_id] != 0u;
        if (!is_static) {
            owner_kind = nk::kNkSideRigid;
            owner_index = body_id;
        }
    };

    model.tendon_sites.clear();
    model.tendon_sites.reserve(scene.SiteCount());
    std::vector<math::Vec3> site_rest_world(scene.SiteCount());
    for (size_t i = 0; i < scene.SiteCount(); ++i) {
        const SiteRecord& s = scene.Sites()[i];
        nk::TendonSiteDesc desc{};
        math::Transform body_rest = math::Transform::Identity();
        resolve_body(s.body_id, desc.owner_kind, desc.owner_index, desc.link_index, body_rest);
        if (desc.owner_kind == nk::kNkSideStatic) {
            desc.local_pos = body_rest.TransformPoint(s.local_transform.position);
            site_rest_world[i] = desc.local_pos;
        } else {
            desc.local_pos = s.local_transform.position;
            site_rest_world[i] = body_rest.TransformPoint(s.local_transform.position);
        }
        model.tendon_sites.push_back(desc);
    }

    std::unordered_map<ShapeId, uint32_t> shape_to_wrap;
    std::vector<math::Transform> wrap_rest_world;
    auto intern_wrap_geom = [&](ShapeId shape_id) -> uint32_t {
        if (const auto it = shape_to_wrap.find(shape_id); it != shape_to_wrap.end()) return it->second;
        if (shape_id >= scene.ShapeCount())
            throw std::runtime_error("CookSpatialTendons: wrap geom ShapeId out of range");
        const CollisionShapeRecord& sh = scene.GetShape(shape_id);
        if (sh.type != ShapeType::Sphere && sh.type != ShapeType::Cylinder)
            throw std::runtime_error("CookSpatialTendons: wrap geom must be Sphere or Cylinder");
        if (!std::isfinite(sh.radius) || !(sh.radius > 0.0f))
            throw std::runtime_error("CookSpatialTendons: wrap geom radius must be finite and positive");
        nk::TendonWrapGeomDesc g{};
        g.geom_kind = sh.type == ShapeType::Sphere ? nk::kTendonWrapSphere : nk::kTendonWrapCylinder;
        math::Transform body_rest = math::Transform::Identity();
        resolve_body(sh.body_id, g.owner_kind, g.owner_index, g.link_index, body_rest);
        const math::Transform world_rest = body_rest * sh.local_transform;
        g.local_pose = g.owner_kind == nk::kNkSideStatic ? world_rest : sh.local_transform;
        g.radius = sh.radius;
        g.half_length = sh.half_height;
        const uint32_t idx = static_cast<uint32_t>(model.tendon_wrap_geoms.size());
        model.tendon_wrap_geoms.push_back(g);
        wrap_rest_world.push_back(world_rest);
        shape_to_wrap[shape_id] = idx;
        return idx;
    };

    uint32_t row_cursor = 0u;
    bool any_dual_artic = false;
    bool any_rigid = false;
    model.tendon_path_items.clear();
    model.tendon_descs.clear();
    model.tendon_descs.reserve(scene.SpatialTendonCount());

    for (const TendonRecord& rec : scene.SpatialTendons()) {
        nk::TendonDesc desc{};
        desc.kind = rec.kind == TendonKind::Spatial ? nk::kTendonKindSpatial : nk::kTendonKindFixed;
        desc.item_offset = static_cast<uint32_t>(model.tendon_path_items.size());
        desc.item_count = static_cast<uint32_t>(rec.items.size());

        auto register_owner = [&](uint32_t kind, uint32_t index) {
            if (kind == nk::kNkSideStatic) return;
            if (desc.owner_a_kind == kind && desc.owner_a_index == index) return;
            if (desc.owner_b_kind == kind && desc.owner_b_index == index) return;
            if (desc.owner_a_kind == nk::kNkSideStatic) {
                desc.owner_a_kind = kind;
                desc.owner_a_index = index;
            } else if (desc.owner_b_kind == nk::kNkSideStatic) {
                desc.owner_b_kind = kind;
                desc.owner_b_index = index;
            } else {
                throw std::runtime_error("CookSpatialTendons: tendon '" + rec.name +
                                         "' couples more than two dynamic owners");
            }
        };

        double rest_length = 0.0;
        if (rec.kind == TendonKind::Spatial) {
            bool has_prev = false;
            bool has_geom = false;
            nk::Vec3d prev_pos{};
            uint32_t pending_geom = nk::kInvalidTendonIndex;
            uint32_t pending_side = nk::kInvalidTendonIndex;
            double divisor = 1.0;

            for (const TendonPathItemRecord& src : rec.items) {
                nk::TendonPathItem item{};
                if (src.kind == TendonItemKind::Site) {
                    if (src.site_id >= model.tendon_sites.size())
                        throw std::runtime_error("CookSpatialTendons: site index out of range");
                    item.kind = nk::kTendonItemSite;
                    item.index = src.site_id;
                    const auto& sd = model.tendon_sites[src.site_id];
                    register_owner(sd.owner_kind, sd.owner_index);
                    const nk::Vec3d cur = nk::ToVec3d(site_rest_world[src.site_id]);
                    if (has_prev) {
                        const nk::TendonWrapGeomDesc* g = has_geom ? &model.tendon_wrap_geoms[pending_geom] : nullptr;
                        const bool has_side = has_geom && pending_side != nk::kInvalidTendonIndex;
                        const nk::Vec3d side_w = has_side ? nk::ToVec3d(site_rest_world[pending_side]) : nk::Vec3d{};
                        const nk::SpatialWrapResult seg = nk::EvalSpatialSegment(
                            prev_pos, cur, has_geom, has_geom ? g->geom_kind : 0u,
                            has_geom ? wrap_rest_world[pending_geom] : math::Transform::Identity(),
                            has_geom ? double(g->radius) : 0.0, has_side, side_w);
                        rest_length += seg.length / divisor;
                        has_geom = false;
                    }
                    prev_pos = cur;
                    has_prev = true;
                } else if (src.kind == TendonItemKind::Geom) {
                    if (!has_prev || has_geom)
                        throw std::runtime_error("CookSpatialTendons: wrap geom must lie between two sites");
                    const uint32_t gidx = intern_wrap_geom(src.shape_id);
                    item.kind = nk::kTendonItemGeom;
                    item.index = gidx;
                    item.side_site = src.side_site_id == kInvalidSite ? nk::kInvalidTendonIndex : src.side_site_id;
                    if (item.side_site != nk::kInvalidTendonIndex && item.side_site >= model.tendon_sites.size())
                        throw std::runtime_error("CookSpatialTendons: sidesite index out of range");
                    const auto& gd = model.tendon_wrap_geoms[gidx];
                    register_owner(gd.owner_kind, gd.owner_index);
                    pending_geom = gidx;
                    pending_side = item.side_site;
                    has_geom = true;
                } else if (src.kind == TendonItemKind::Pulley) {
                    if (!std::isfinite(src.coef) || !(src.coef > 0.0f))
                        throw std::runtime_error("CookSpatialTendons: pulley divisor must be positive");
                    item.kind = nk::kTendonItemPulley;
                    item.coef = src.coef;
                    divisor = double(src.coef);
                    has_prev = false;
                    has_geom = false;
                } else {
                    throw std::runtime_error("CookSpatialTendons: spatial tendon cannot contain joint item");
                }
                model.tendon_path_items.push_back(item);
            }
        } else {
            for (const TendonPathItemRecord& src : rec.items) {
                if (src.kind != TendonItemKind::Joint || src.joint_id >= scene.JointCount())
                    throw std::runtime_error("CookSpatialTendons: fixed tendon item must reference a valid joint");
                const JointRecord& jr = scene.GetJoint(src.joint_id);
                if (jr.type != JointType::Revolute && jr.type != JointType::Prismatic)
                    throw std::runtime_error("CookSpatialTendons: fixed tendon requires scalar joints");
                const uint32_t link = jr.child_body < model.body_to_link.size()
                    ? model.body_to_link[jr.child_body] : ~uint32_t(0);
                if (link == ~uint32_t(0))
                    throw std::runtime_error("CookSpatialTendons: fixed tendon joint is not in an articulation");
                const uint32_t artic = jr.child_body < model.body_to_articulation.size()
                    ? model.body_to_articulation[jr.child_body] : 0u;
                register_owner(nk::kNkSideArtic, artic);
                nk::TendonPathItem item{};
                item.kind = nk::kTendonItemJoint;
                item.index = link;
                item.coef = src.coef;
                model.tendon_path_items.push_back(item);
                const float q0 = link < model.articulation.initial_q.size() ? model.articulation.initial_q[link] : 0.0f;
                rest_length += double(src.coef) * double(q0);
            }
        }

        if (desc.owner_a_kind == nk::kNkSideRigid && desc.owner_b_kind == nk::kNkSideArtic) {
            std::swap(desc.owner_a_kind, desc.owner_b_kind);
            std::swap(desc.owner_a_index, desc.owner_b_index);
        }
        if (desc.owner_a_kind == nk::kNkSideArtic && desc.owner_b_kind == nk::kNkSideArtic) any_dual_artic = true;
        if (desc.owner_a_kind == nk::kNkSideRigid || desc.owner_b_kind == nk::kNkSideRigid) any_rigid = true;

        if (!std::isfinite(rec.stiffness) || rec.stiffness < 0.0f ||
            !std::isfinite(rec.damping) || rec.damping < 0.0f ||
            !std::isfinite(rec.frictionloss) || rec.frictionloss < 0.0f)
            throw std::runtime_error("CookSpatialTendons: invalid tendon compliance or frictionloss");

        desc.stiffness = rec.stiffness;
        desc.damping = rec.damping;
        desc.spring_length[0] = rec.spring_length[0] < 0.0f ? static_cast<float>(rest_length) : rec.spring_length[0];
        desc.spring_length[1] = rec.spring_length[1] < 0.0f ? static_cast<float>(rest_length) : rec.spring_length[1];
        if (!std::isfinite(desc.spring_length[0]) || !std::isfinite(desc.spring_length[1]) ||
            desc.spring_length[0] > desc.spring_length[1])
            throw std::runtime_error("CookSpatialTendons: invalid tendon springlength");

        desc.range[0] = rec.range[0];
        desc.range[1] = rec.range[1];
        desc.margin = rec.margin;
        desc.frictionloss = rec.frictionloss;
        for (int k = 0; k < 2; ++k) {
            desc.solref_limit[k] = rec.limit_reference.solref[k];
            desc.solref_friction[k] = rec.friction_reference.solref[k];
        }
        for (int k = 0; k < 5; ++k) {
            desc.solimp_limit[k] = rec.limit_reference.solimp[k];
            desc.solimp_friction[k] = rec.friction_reference.solimp[k];
        }

        const bool mujoco_law = rec.law_source == constraint::LawSource::MuJoCo;
        if (desc.stiffness > 0.0f || desc.damping > 0.0f) desc.flags |= nk::kTendonFlagHasElastic;
        if (rec.unilateral_spring) desc.flags |= nk::kTendonFlagUnilateralSpring;
        if (rec.limited) {
            if (!std::isfinite(desc.range[0]) || !std::isfinite(desc.range[1]) || desc.range[0] > desc.range[1])
                throw std::runtime_error("CookSpatialTendons: invalid tendon range");
            desc.flags |= nk::kTendonFlagLimited;
            if (mujoco_law) desc.flags |= nk::kTendonFlagMuJoCoLimit;
        }
        if (desc.frictionloss > 0.0f) {
            desc.flags |= nk::kTendonFlagHasFriction;
            if (mujoco_law) desc.flags |= nk::kTendonFlagMuJoCoFriction;
        }

        desc.row_offset = row_cursor;
        desc.row_count = nk::CountTendonPassiveRows(desc.flags);
        row_cursor += desc.row_count;
        model.tendon_descs.push_back(desc);
    }

    model.tendon_actuators.clear();
    model.initial_tendon_ctrl.clear();
    for (const ActuatorRecord& act : scene.Actuators()) {
        if (act.tendon_id == kInvalidTendon) continue;
        if (act.tendon_id >= model.tendon_descs.size())
            throw std::runtime_error("CookSpatialTendons: actuator references invalid tendon");
        nk::TendonActuatorDesc ad{};
        ad.tendon_index = act.tendon_id;
        ad.row_offset = row_cursor++;
        ad.gear = act.gear;
        if (act.type == ActuatorType::Position) {
            ad.mode = nk::kTendonActPosition;
            ad.kp = std::max(act.gain, 0.0f);
            ad.kv = std::isnan(act.damping) ? 0.0f : std::max(act.damping, 0.0f);
        } else if (act.type == ActuatorType::Velocity) {
            ad.mode = nk::kTendonActVelocity;
            ad.kv = std::isnan(act.damping) ? std::max(act.gain, 0.0f) : std::max(act.damping, 0.0f);
        } else {
            ad.mode = nk::kTendonActMotor;
            ad.kp = act.gain;
        }
        if (act.has_force_range) {
            ad.flags |= nk::kTendonActHasForceRange;
            ad.force_range[0] = act.force_range[0];
            ad.force_range[1] = act.force_range[1];
        } else if (act.force_limit > 0.0f) {
            ad.flags |= nk::kTendonActHasForceRange;
            ad.force_range[0] = -act.force_limit;
            ad.force_range[1] = act.force_limit;
        }
        if (act.has_ctrl_range) {
            ad.flags |= nk::kTendonActHasCtrlRange;
            ad.ctrl_range[0] = act.ctrl_range[0];
            ad.ctrl_range[1] = act.ctrl_range[1];
        }
        if (act.pull_only) ad.flags |= nk::kTendonActPullOnly;
        model.tendon_actuators.push_back(ad);
        model.initial_tendon_ctrl.push_back(0.0f);
    }

    cap.tendon_sites_count = static_cast<uint32_t>(model.tendon_sites.size());
    cap.tendon_wrap_geoms_count = static_cast<uint32_t>(model.tendon_wrap_geoms.size());
    cap.tendon_path_items_count = static_cast<uint32_t>(model.tendon_path_items.size());
    cap.spatial_tendons_per_env = static_cast<uint32_t>(model.tendon_descs.size());
    cap.tendon_actuators_per_env = static_cast<uint32_t>(model.tendon_actuators.size());
    cap.spatial_tendon_rows_per_env = row_cursor;
    cap.spatial_tendon_dual_artic = any_dual_artic;
    cap.spatial_tendon_has_rigid = any_rigid;
}

}  // namespace

namespace detail {

// A shape collides when its filter masks can match, or when an authored pair names it.
bool ShapeCollides(const CookedBlob& blob, uint32_t shape) {
    const uint32_t ct = shape < blob.contact_params.contypes.size()
                            ? blob.contact_params.contypes[shape] : 1u;
    const uint32_t ca = shape < blob.contact_params.conaffinities.size()
                            ? blob.contact_params.conaffinities[shape] : 1u;
    const ShapeId source = blob.shapes.source_ids[shape];
    return (ct != 0u) || (ca != 0u) ||
           std::any_of(blob.filter_policy.explicit_pairs.begin(), blob.filter_policy.explicit_pairs.end(),
                       [&](const CookedExplicitPair& pair) { return pair.geom1 == source || pair.geom2 == source; });
}

CookToModelResult CookSceneRigid(const SceneIR& scene, int env_count,
                                 const CookSceneOptions& cook_options,
                                 bool enable_contacts) {
    const uint32_t envs = env_count > 0 ? static_cast<uint32_t>(env_count) : 1u;

    const auto cooked_blob = std::make_shared<const CookedBlob>(CookScene(scene, cook_options));
    const CookedBlob& blob = *cooked_blob;

    const std::vector<runtime::articulation::ArticulationCookedTopology> arts =
        runtime::articulation::CookArticulations(blob);

    CookToModelResult result;
    result.blob = cooked_blob;
    nk::Model& model = result.model;
    model.solver_options = blob.solver_options;
    SceneMap& smap = result.scene_map;

    nk::ModelCapacities& cap = model.capacities;
    cap.env_count = envs;
    cap.bodies_per_env = blob.body_count;
    std::vector<MeshBinding> mesh_bindings(blob.convex_geometry.Count());

    std::vector<uint8_t> body_is_articulation_link(blob.body_count, 0u);
    std::vector<ProxyCollidableSpec> link_proxies;

    model.body_gravity_compensation = blob.bodies.gravity_compensation;
    for (float compensation : model.body_gravity_compensation)
        if (!std::isfinite(compensation))
            throw std::runtime_error("CookToModel: non-finite body gravity compensation");

    if (!arts.empty()) {
        namespace articulation = runtime::articulation;
        const articulation::ArticulationHostState host =
            articulation::BuildArticulationHostState(arts, blob.bodies);

        nk::ModelArticulation& m = model.articulation;
        m.link_count = host.TotalLinkCount();
        m.root_link = 0u;
        m.parent_link = host.parent_link;
        m.joint_axis = host.joint_axis;
        m.parent_offset = host.parent_offset;
        m.link_local_pose = host.link_local_pose;
        m.link_inertial_frame = host.link_inertial_frame;
        m.joint_damping = host.joint_damping;
        m.joint_armature = host.joint_armature;
        m.joint_actuator_gravity_compensation.assign(m.link_count, 0u);
        m.joint_frictionloss = host.joint_frictionloss;
        m.joint_stiffness = host.joint_stiffness;
        m.joint_spring_reference = host.joint_spring_reference;
        m.joint_law_source.resize(m.link_count, constraint::LawSource::None);
        m.joint_limit_reference.resize(m.link_count);
        m.joint_friction_reference.resize(m.link_count);
        m.joint_limit_margin.resize(m.link_count);
        m.joint_limit_lower.assign(m.link_count, 0.0f);
        m.joint_limit_upper.assign(m.link_count, 0.0f);
        m.joint_limit_flags.assign(m.link_count, 0u);
        std::vector<uint32_t> joint_link(blob.joint_count, ~0u);
        for (uint32_t link = 0; link < m.link_count; ++link) {
            const BodyId child = link < host.link_body.size()
                                     ? host.link_body[link] : kInvalidBody;
            for (uint32_t joint = 0; joint < blob.joint_count; ++joint) {
                if (joint >= blob.joints.child_bodies.size() ||
                    blob.joints.child_bodies[joint] != child) {
                    continue;
                }
                if (joint < blob.joints.lower_limits.size()) {
                    m.joint_limit_lower[link] = blob.joints.lower_limits[joint];
                }
                if (joint < blob.joints.upper_limits.size()) {
                    m.joint_limit_upper[link] = blob.joints.upper_limits[joint];
                }
                if (joint < blob.joints.limit_flags.size()) {
                    m.joint_limit_flags[link] = blob.joints.limit_flags[joint];
                }
                joint_link[joint] = link;
                if (joint < blob.joints.actuator_gravity_compensation.size())
                    m.joint_actuator_gravity_compensation[link] = blob.joints.actuator_gravity_compensation[joint];
                m.joint_law_source[link] = blob.joints.law_sources[joint];
                m.joint_limit_reference[link] = blob.joints.limit_references[joint];
                m.joint_friction_reference[link] = blob.joints.friction_references[joint];
                m.joint_limit_margin[link] = blob.joints.limit_margins[joint];
                break;
            }
        }
        for (uint32_t link = 0; link < m.link_count; ++link) {
            const uint8_t flags = m.joint_limit_flags[link];
            if (((flags & 1u) != 0u && !std::isfinite(m.joint_limit_lower[link])) ||
                ((flags & 2u) != 0u && !std::isfinite(m.joint_limit_upper[link])) ||
                ((flags & 3u) == 3u &&
                 m.joint_limit_lower[link] > m.joint_limit_upper[link])) {
                throw std::runtime_error("CookToModel: invalid authored joint limit");
            }
        }
        cap.joint_drive_rows_per_env = m.link_count;
        cap.joint_limit_rows_per_env =
            std::any_of(m.joint_limit_flags.begin(), m.joint_limit_flags.end(),
                        [](uint8_t flags) { return flags != 0u; })
                ? m.link_count * 2u : 0u;
        for (float friction : m.joint_frictionloss) {
            if (!std::isfinite(friction) || friction < 0.0f) {
                throw std::runtime_error("CookToModel: invalid joint frictionloss");
            }
        }
        cap.joint_friction_rows_per_env =
            std::any_of(m.joint_frictionloss.begin(), m.joint_frictionloss.end(),
                        [](float friction) { return friction > 0.0f; })
                ? m.link_count : 0u;
        m.mimic_source_link.assign(m.link_count, ~0u);
        m.mimic_multiplier.assign(m.link_count, 1.0f);
        m.mimic_offset.assign(m.link_count, 0.0f);
        for (uint32_t joint = 0u; joint < blob.joint_count; ++joint) {
            const JointId source = joint < blob.joints.mimic_sources.size()
                ? blob.joints.mimic_sources[joint] : kInvalidJoint;
            if (source == kInvalidJoint) continue;
            const uint32_t target_link = joint_link[joint];
            const uint32_t source_link = source < joint_link.size() ? joint_link[source] : ~0u;
            if (target_link >= m.link_count || source_link >= m.link_count ||
                target_link == source_link ||
                host.link_to_articulation[target_link] != host.link_to_articulation[source_link] ||
                (blob.joints.types[joint] != JointType::Revolute &&
                 blob.joints.types[joint] != JointType::Prismatic) ||
                (blob.joints.types[source] != JointType::Revolute &&
                 blob.joints.types[source] != JointType::Prismatic))
                throw std::runtime_error("CookToModel: invalid mimic joint topology");
            const float multiplier = blob.joints.mimic_multipliers[joint];
            const float offset = blob.joints.mimic_offsets[joint];
            if (!std::isfinite(multiplier) || !std::isfinite(offset))
                throw std::runtime_error("CookToModel: nonfinite mimic joint coefficient");
            m.mimic_source_link[target_link] = source_link;
            m.mimic_multiplier[target_link] = multiplier;
            m.mimic_offset[target_link] = offset;
        }
        for (uint32_t link = 0u; link < m.link_count; ++link) {
            uint32_t source = m.mimic_source_link[link];
            for (uint32_t hop = 0u; source < m.link_count; ++hop) {
                if (source == link || hop >= m.link_count)
                    throw std::runtime_error("CookToModel: cyclic mimic joint topology");
                source = m.mimic_source_link[source];
            }
        }
        cap.mimic_couplings_per_env = static_cast<uint32_t>(std::count_if(
            m.mimic_source_link.begin(), m.mimic_source_link.end(),
            [count = m.link_count](uint32_t source) { return source < count; }));
        m.initial_q = host.q;
        m.initial_link_pose = host.link_pose;
        m.base_pose = host.base_pose.empty() ? math::Transform::Identity()
                                             : host.base_pose.front();
        m.link_body = host.link_body;
        m.link_to_articulation = host.link_to_articulation;
        m.articulation_link_count = host.articulation_link_count;
        m.articulation_link_offset = host.articulation_link_offset;
        m.base_poses = host.base_pose;
        m.articulation_count =
            static_cast<uint32_t>(host.articulation_link_count.size());

        for (uint32_t lb : host.link_body) {
            if (lb < body_is_articulation_link.size()) {
                body_is_articulation_link[lb] = 1u;
            }
        }

        // Inverse body->link and body->articulation tables for contact ownership resolution.
        model.body_to_link.assign(cap.bodies_per_env, ~uint32_t(0));
        model.body_to_articulation.assign(cap.bodies_per_env, ~uint32_t(0));
        for (uint32_t l = 0; l < host.link_body.size(); ++l) {
            const uint32_t b = host.link_body[l];
            if (b >= cap.bodies_per_env) continue;
            model.body_to_link[b] = l;
            model.body_to_articulation[b] =
                l < host.link_to_articulation.size() ? host.link_to_articulation[l]
                                                     : 0u;
        }

        bool has_authored_ic = false;
        {
            const uint32_t root_body =
                m.root_link < host.link_body.size() ? host.link_body[m.root_link]
                                                    : ~uint32_t(0);
            std::vector<float> ic_qpos;
            math::Transform ic_root = math::Transform::Identity();
            if (ResolveAuthoredIC(scene, root_body, m.link_count, ic_qpos, ic_root)) {
                m.initial_q = ic_qpos;
                m.base_pose = ic_root;
                has_authored_ic = true;
            }
        }
        m.joint_type.reserve(host.joint_type.size());
        for (auto jt : host.joint_type) m.joint_type.push_back(static_cast<uint8_t>(jt));
        constexpr size_t kSpatialInertiaFloats =
            sizeof(host.link_inertia[0].I) / sizeof(float);
        m.link_inertia_spatial.resize(static_cast<size_t>(m.link_count) *
                                      kSpatialInertiaFloats);
        for (uint32_t l = 0; l < m.link_count; ++l) {
            for (size_t k = 0; k < kSpatialInertiaFloats; ++k) {
                m.link_inertia_spatial[static_cast<size_t>(l) * kSpatialInertiaFloats + k] =
                    host.link_inertia[l].I[k];
            }
        }

        auto joint_dof = [](articulation::ArticulationJointType jt) -> uint32_t {
            switch (jt) {
                case articulation::ArticulationJointType::Fixed: return 0u;
                case articulation::ArticulationJointType::FloatingBase: return 6u;
                case articulation::ArticulationJointType::Spherical: return 3u;
                default: return 1u;
            }
        };
        uint32_t max_dof = 0u;
        for (uint32_t ai = 0; ai < m.articulation_count; ++ai) {
            const uint32_t off = ai < host.articulation_link_offset.size()
                                     ? host.articulation_link_offset[ai] : 0u;
            const uint32_t cnt = ai < host.articulation_link_count.size()
                                     ? host.articulation_link_count[ai] : 0u;
            uint32_t dofs = 0u;
            for (uint32_t l = off; l < off + cnt && l < host.joint_type.size(); ++l) {
                dofs += joint_dof(host.joint_type[l]);
            }
            if (dofs > max_dof) max_dof = dofs;
        }
        m.dof_count = max_dof;
        cap.dofs_per_env = m.dof_count;
        cap.links_per_env = m.link_count;
        cap.articulations_per_env = m.articulation_count;

        for (uint32_t shape = 0; shape < blob.shapes.types.size(); ++shape) {
            if (blob.shapes.types[shape] != ShapeType::Sphere) {
                continue;
            }
            const BodyId body = shape < blob.shapes.body_ids.size()
                                    ? blob.shapes.body_ids[shape]
                                    : kInvalidBody;
            uint32_t calf_link = ~uint32_t(0);
            for (uint32_t link = 0; link < m.link_count; ++link) {
                if (host.link_body[link] == body) {
                    calf_link = link;
                    break;
                }
            }
            if (calf_link == ~uint32_t(0)) {
                continue;
            }
            nk::ModelFootShape foot;
            foot.calf_local_link = calf_link;
            foot.local_offset = shape < blob.shapes.local_transforms.size()
                                    ? blob.shapes.local_transforms[shape].position
                                    : math::Vec3::Zero();
            foot.radius = shape < blob.shapes.radii.size() ? blob.shapes.radii[shape]
                                                           : 0.0f;
            model.feet.push_back(foot);
        }

        // The first collision shape owns the link's collidable row; further shapes use proxies.
        m.link_geom_kind.assign(m.link_count, 0u);
        m.link_geom_params.assign(static_cast<size_t>(m.link_count) * 4u, 0.0f);
        m.link_geom_local.assign(m.link_count, math::Transform::Identity());
        for (uint32_t shape = 0; shape < blob.shapes.types.size(); ++shape) {
            const ShapeType st = blob.shapes.types[shape];
            if (!ShapeCollides(blob, shape)) {
                continue;
            }
            const BodyId body = shape < blob.shapes.body_ids.size()
                                    ? blob.shapes.body_ids[shape]
                                    : kInvalidBody;
            uint32_t owner_link = ~uint32_t(0);
            for (uint32_t link = 0; link < m.link_count; ++link) {
                if (host.link_body[link] == body) { owner_link = link; break; }
            }
            if (owner_link == ~uint32_t(0)) {
                continue;
            }
            if (m.link_geom_kind[owner_link] != 0u) {
                ProxyCollidableSpec px;
                px.owner_link = owner_link;
                px.owner_body = body;
                px.owner_artic = body < model.body_to_articulation.size()
                                     ? model.body_to_articulation[body]
                                     : ~uint32_t(0);
                px.shape_row = shape;
                link_proxies.push_back(px);
                continue;
            }
            m.link_geom_kind[owner_link] = static_cast<uint32_t>(st) + 1u;
            const float radius = shape < blob.shapes.radii.size()
                                     ? blob.shapes.radii[shape] : 0.0f;
            const float half_height = shape < blob.shapes.half_heights.size()
                                          ? blob.shapes.half_heights[shape] : 0.0f;
            const math::Vec3 he = shape < blob.shapes.half_extents.size()
                                      ? blob.shapes.half_extents[shape]
                                      : math::Vec3::Zero();
            const size_t b = static_cast<size_t>(owner_link) * 4u;
            if (st == ShapeType::Sphere) {
                m.link_geom_params[b + 0] = radius;
            } else if (st == ShapeType::Capsule || st == ShapeType::Cylinder) {
                m.link_geom_params[b + 0] = radius;
                m.link_geom_params[b + 1] = half_height;
            } else if (st == ShapeType::Box) {
                m.link_geom_params[b + 0] = he.x;
                m.link_geom_params[b + 1] = he.y;
                m.link_geom_params[b + 2] = he.z;
            }
            m.link_geom_local[owner_link] =
                shape < blob.shapes.local_transforms.size()
                    ? blob.shapes.local_transforms[shape]
                    : math::Transform::Identity();
        }

        // Hold drives target the authored initial stance or cooked rest configuration.
        nk::ModelHoldDrives& d = model.hold_drives;
        d.targets = has_authored_ic ? m.initial_q : host.q;
        d.stiffness.assign(m.link_count, 0.0f);
        d.damping.assign(m.link_count, 0.0f);
        d.force_limits.assign(m.link_count, 0.0f);
        d.joint_force_limits.assign(m.link_count, 0.0f);
        for (uint32_t act = 0; act < blob.actuator_count; ++act) {
            if (act >= blob.actuators.joint_ids.size() ||
                act >= blob.actuators.types.size()) {
                continue;
            }
            const JointId joint = blob.actuators.joint_ids[act];
            if (joint >= blob.joints.child_bodies.size()) {
                continue;
            }
            const BodyId child_body = blob.joints.child_bodies[joint];
            uint32_t link = ~uint32_t(0);
            for (uint32_t l = 0; l < m.link_count; ++l) {
                if (host.link_body[l] == child_body) {
                    link = l;
                    break;
                }
            }
            if (link == ~uint32_t(0) ||
                host.joint_type[link] == articulation::ArticulationJointType::Fixed) {
                continue;
            }
            const float gain = act < blob.actuators.gains.size()
                                   ? std::max(blob.actuators.gains[act], 0.0f)
                                   : 0.0f;
            const float force_limit = act < blob.actuators.force_limits.size()
                                          ? std::max(blob.actuators.force_limits[act], 0.0f)
                                          : 0.0f;
            const float damping = act < blob.actuators.dampings.size()
                                      ? blob.actuators.dampings[act]
                                      : std::numeric_limits<float>::quiet_NaN();
            if (blob.actuators.types[act] == ActuatorType::Position && gain > 0.0f) {
                d.stiffness[link] += gain;
                d.damping[link] += std::isnan(damping) ? 2.0f * std::sqrt(gain) : damping;
            } else if (blob.actuators.types[act] == ActuatorType::Velocity && !std::isnan(damping)) {
                d.damping[link] += damping;
            }
            if (force_limit > 0.0f) {
                d.force_limits[link] = std::max(d.force_limits[link], force_limit);
            }
            if (joint < blob.joints.actuator_force_limits.size()) {
                d.joint_force_limits[link] = std::max(blob.joints.actuator_force_limits[joint], 0.0f);
            }
        }

        for (uint32_t li = 0; li < host.link_body.size(); ++li) {
            const BodyId body = host.link_body[li];
            const EntityId ent = scene.EntityOfBody(body);
            if (ent != kInvalidEntity) {
                CookedRef ref;
                ref.body_row = body;
                ref.link_index = li;
                smap.Bind(ent, ref);
            }
        }
    }

    cap.obs_width = kObsBasePoseFloats + kObsChannelsPerLink * cap.links_per_env;

    // Shapes and material buckets.
    model.shapes.reserve(blob.shape_count);
    model.material_buckets.emplace_back(nk::ContactProfileV1{});
    model.contact_profile_shapes.emplace_back();
    std::vector<uint32_t> body_first_bucket(blob.body_count, 0u);
    std::vector<uint8_t> body_has_shape(blob.body_count, 0u);
    for (uint32_t s = 0; s < blob.shape_count; ++s) {
        nk::ModelShape sh;
        if (s < blob.shapes.types.size()) sh.kind = static_cast<uint8_t>(blob.shapes.types[s]);
        if (s < blob.shapes.body_ids.size()) sh.body_row = blob.shapes.body_ids[s];
        if (s < blob.shapes.local_transforms.size()) sh.local_transform = blob.shapes.local_transforms[s];
        if (s < blob.shapes.half_extents.size()) sh.half_extents = blob.shapes.half_extents[s];
        if (s < blob.shapes.radii.size()) sh.radius = blob.shapes.radii[s];
        if (s < blob.shapes.half_heights.size()) sh.half_height = blob.shapes.half_heights[s];
        if (s < blob.shapes.convex_geometry_indices.size())
            sh.convex_geometry_index = blob.shapes.convex_geometry_indices[s];
        if (s < blob.shapes.mesh_contact_modes.size())
            sh.mesh_contact_mode = blob.shapes.mesh_contact_modes[s];
        sh.material_bucket = BucketFor(blob, s, model.material_buckets);
        model.contact_profile_shapes.push_back(blob.contact_params.names[s]);
        model.shapes.push_back(sh);

        if (sh.body_row < blob.body_count && !body_has_shape[sh.body_row]) {
            body_has_shape[sh.body_row] = 1u;
            body_first_bucket[sh.body_row] = sh.material_bucket;
        }
    }
    std::vector<uint32_t> pair_buckets;
    for (const CookedExplicitPair& pair : blob.filter_policy.explicit_pairs)
        pair_buckets.push_back(PairBucketFor(blob, pair, model.material_buckets, model.contact_profile_shapes));

    // Bind each source shape entity to its first cooked shape row and piece span.
    {
        uint32_t cooked_cursor = 0;
        for (uint32_t src = 0; src < scene.ShapeCount(); ++src) {
            const EntityId ent = scene.EntityOfShape(src);
            uint32_t span = 1;
            if (cooked_cursor < model.shapes.size()) {
                const uint32_t body = model.shapes[cooked_cursor].body_row;
                while (cooked_cursor + span < model.shapes.size() &&
                       model.shapes[cooked_cursor + span].body_row == body) {
                    ++span;
                }
            }
            if (ent != kInvalidEntity && cooked_cursor < model.shapes.size()) {
                CookedRef ref;
                ref.shape_row = cooked_cursor;
                ref.body_row = model.shapes[cooked_cursor].body_row;
                ref.bp_group = span;
                smap.Bind(ent, ref);
            }
            cooked_cursor += span;
        }
    }

    model.body_material_bucket.assign(blob.body_count, 0u);
    for (uint32_t b = 0; b < blob.body_count; ++b) {
        model.body_material_bucket[b] = body_has_shape[b] ? body_first_bucket[b] : 0u;
    }
    cap.num_material_buckets = static_cast<uint32_t>(model.material_buckets.size());

    for (uint32_t b = 0; b < blob.body_count; ++b) {
        const EntityId ent = scene.EntityOfBody(b);
        if (ent == kInvalidEntity) continue;
        CookedRef ref;
        if (const CookedRef* existing = smap.RefOf(ent)) {
            ref = *existing;
        }
        ref.body_row = b;
        smap.Bind(ent, ref);
    }

    // Seed initial poses and inertia for non-link rigid and static bodies.
    {
        bool any_free_body = false;
        for (uint32_t b = 0; b < blob.body_count; ++b) {
            const bool is_link = b < body_is_articulation_link.size() &&
                                 body_is_articulation_link[b] != 0u;
            if (!is_link) {
                any_free_body = true;
                break;
            }
        }
        if (any_free_body) {
            model.body_init.assign(blob.body_count, nk::Model::BodyInit{});
            for (uint32_t b = 0; b < blob.body_count; ++b) {
                nk::Model::BodyInit& bi = model.body_init[b];
                if (b < blob.bodies.poses.size()) bi.pose = blob.bodies.poses[b];
                bi.linear_velocity = math::Vec3::Zero();
                bi.angular_velocity = math::Vec3::Zero();
                const bool is_link = b < body_is_articulation_link.size() &&
                                     body_is_articulation_link[b] != 0u;
                const bool is_static = b < blob.bodies.is_static.size() &&
                                       blob.bodies.is_static[b] != 0u;
                if (!is_link && b < blob.bodies.inertial_frames.size())
                    bi.inertial_frame = blob.bodies.inertial_frames[b];
                if (!is_link && !is_static) {
                    if (b < blob.bodies.inv_masses.size())
                        bi.inv_mass = blob.bodies.inv_masses[b];
                    if (b < blob.bodies.inv_inertias.size())
                        bi.inv_inertia = blob.bodies.inv_inertias[b];
                }
            }
        }
    }

    model.filter_cross_env = false;

    // Cook bilateral closed-loop constraints with canonical ordering and precomputed LCA.
    if (!scene.LoopConstraints().empty()) {
        auto finite_vec3 = [](const math::Vec3& v) {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        };
        auto finite_xform = [&](const math::Transform& tf) {
            return finite_vec3(tf.position) && std::isfinite(tf.rotation.w) &&
                   std::isfinite(tf.rotation.x) && std::isfinite(tf.rotation.y) &&
                   std::isfinite(tf.rotation.z);
        };
        struct ResolvedSide {
            uint32_t kind = nk::kNkSideStatic;
            uint32_t index = ~0u;
            uint32_t artic = ~0u;
            math::Transform frame = math::Transform::Identity();
            math::Vec3 axis{0.0f, 0.0f, 1.0f};
            math::Transform world_frame = math::Transform::Identity();
        };
        auto resolve_side = [&](BodyId body, const math::Transform& local_frame,
                                const math::Vec3& local_axis) -> ResolvedSide {
            ResolvedSide s;
            s.frame = local_frame;
            s.axis = local_axis;
            if (body == kInvalidBody) {
                s.world_frame = local_frame;
                return s;
            }
            if (body >= blob.body_count) {
                throw std::runtime_error("CookToModel: loop constraint references invalid body");
            }
            if (body < model.body_to_link.size() && model.body_to_link[body] != ~uint32_t(0)) {
                s.kind = nk::kNkSideArtic;
                s.index = model.body_to_link[body];
                s.artic = model.body_to_articulation[body];
                const math::Transform world_body =
                    s.index < model.articulation.initial_link_pose.size()
                        ? model.articulation.initial_link_pose[s.index]
                        : (body < blob.bodies.poses.size() ? blob.bodies.poses[body]
                                                           : math::Transform::Identity());
                s.world_frame = world_body * local_frame;
                return s;
            }
            const math::Transform world_body =
                body < blob.bodies.poses.size() ? blob.bodies.poses[body]
                                                : math::Transform::Identity();
            if (body < blob.bodies.is_static.size() && blob.bodies.is_static[body] != 0u) {
                s.kind = nk::kNkSideStatic;
                s.frame = world_body * local_frame;
                s.world_frame = s.frame;
                return s;
            }
            s.kind = nk::kNkSideRigid;
            s.index = body;
            s.world_frame = world_body * local_frame;
            return s;
        };
        auto compute_lca = [&](uint32_t art, uint32_t link_a, uint32_t link_b) -> uint32_t {
            const auto& ma = model.articulation;
            const uint32_t art_off = art < ma.articulation_link_offset.size()
                ? ma.articulation_link_offset[art] : 0u;
            const uint32_t art_cnt = art < ma.articulation_link_count.size()
                ? ma.articulation_link_count[art] : ma.link_count;
            if (link_a < art_off || link_b < art_off ||
                link_a >= art_off + art_cnt || link_b >= art_off + art_cnt) {
                throw std::runtime_error("CookToModel: intra-articulation loop link out of range");
            }
            std::vector<uint8_t> seen(art_cnt, 0u);
            uint32_t cur = link_a - art_off;
            for (uint32_t hop = 0u; cur < art_cnt && hop <= art_cnt; ++hop) {
                seen[cur] = 1u;
                const uint32_t p = ma.parent_link[art_off + cur];
                if (p == ~uint32_t(0)) break;
                cur = p;
            }
            cur = link_b - art_off;
            for (uint32_t hop = 0u; cur < art_cnt && hop <= art_cnt; ++hop) {
                if (seen[cur] != 0u) return cur;
                const uint32_t p = ma.parent_link[art_off + cur];
                if (p == ~uint32_t(0)) break;
                cur = p;
            }
            throw std::runtime_error("CookToModel: intra-articulation loop shares no ancestor");
        };

        struct CookedLoopEntry {
            nk::LoopConstraintDesc desc;
            uint32_t original_index = 0u;
        };
        std::vector<CookedLoopEntry> entries;
        entries.reserve(scene.LoopConstraints().size());

        for (uint32_t i = 0u; i < scene.LoopConstraints().size(); ++i) {
            const LoopConstraintRecord& lc = scene.LoopConstraints()[i];
            nk::LoopConstraintKind kind = nk::LoopConstraintKind::Connect;
            switch (lc.type) {
                case LoopConstraintType::Connect: kind = nk::LoopConstraintKind::Connect; break;
                case LoopConstraintType::DistanceRod: kind = nk::LoopConstraintKind::DistanceRod; break;
                case LoopConstraintType::Revolute: kind = nk::LoopConstraintKind::Revolute; break;
                case LoopConstraintType::Weld: kind = nk::LoopConstraintKind::Weld; break;
                default:
                    throw std::runtime_error("CookToModel: unsupported loop constraint type");
            }
            if (!finite_xform(lc.frame_a) || !finite_xform(lc.frame_b) ||
                !finite_vec3(lc.axis_a) || !finite_vec3(lc.axis_b) ||
                !std::isfinite(lc.rest_length) ||
                !std::isfinite(lc.torquescale) || !(lc.torquescale > 0.0f) ||
                !std::isfinite(lc.regularization) || lc.regularization < 0.0f ||
                !std::isfinite(lc.reference.solref[0]) || !std::isfinite(lc.reference.solref[1])) {
                throw std::runtime_error("CookToModel: invalid loop constraint parameter");
            }
            for (float v : lc.reference.solimp) {
                if (!std::isfinite(v))
                    throw std::runtime_error("CookToModel: non-finite loop constraint solimp");
            }
            math::Vec3 axis_a = lc.axis_a;
            math::Vec3 axis_b = lc.axis_b;
            if (kind == nk::LoopConstraintKind::Revolute) {
                const float len_a = axis_a.Length();
                const float len_b = axis_b.Length();
                if (!(len_a > 1.0e-6f) || !(len_b > 1.0e-6f))
                    throw std::runtime_error("CookToModel: revolute loop axis must be nonzero");
                axis_a = axis_a * (1.0f / len_a);
                axis_b = axis_b * (1.0f / len_b);
            } else {
                const float len_a = axis_a.Length();
                const float len_b = axis_b.Length();
                axis_a = len_a > 1.0e-6f ? (axis_a * (1.0f / len_a)) : math::Vec3{1.0f, 0.0f, 0.0f};
                axis_b = len_b > 1.0e-6f ? (axis_b * (1.0f / len_b)) : math::Vec3{1.0f, 0.0f, 0.0f};
            }

            ResolvedSide sa = resolve_side(lc.body_a, lc.frame_a, axis_a);
            ResolvedSide sb = resolve_side(lc.body_b, lc.frame_b, axis_b);
            if (lc.active) {
                if (sa.kind == nk::kNkSideStatic && sb.kind == nk::kNkSideStatic)
                    throw std::runtime_error("CookToModel: active loop constraint joins two static sides");
                if (sa.kind == sb.kind && sa.index == sb.index &&
                    (sa.kind != nk::kNkSideArtic || sa.artic == sb.artic))
                    throw std::runtime_error("CookToModel: active loop constraint self-attaches a body");
            }
            if ((sa.kind == nk::kNkSideStatic && sb.kind != nk::kNkSideStatic) ||
                (sa.kind == nk::kNkSideRigid && sb.kind == nk::kNkSideArtic)) {
                std::swap(sa, sb);
            }

            nk::LoopConstraintDesc desc{};
            desc.side_a_kind = sa.kind;
            desc.side_a_index = sa.index;
            desc.side_a_artic = sa.artic;
            desc.side_b_kind = sb.kind;
            desc.side_b_index = sb.index;
            desc.side_b_artic = sb.artic;
            if (sa.kind == nk::kNkSideArtic && sb.kind == nk::kNkSideArtic &&
                sa.artic == sb.artic) {
                desc.lca_local_link = compute_lca(sa.artic, sa.index, sb.index);
            }
            desc.type = static_cast<uint8_t>(kind);
            desc.row_count = static_cast<uint8_t>(nk::LoopConstraintRowCount(kind));
            desc.law_source = static_cast<uint8_t>(lc.law_source);
            desc.flags = lc.active ? nk::loop_flags::kActive : 0u;
            desc.frame_a = sa.frame;
            desc.frame_b = sb.frame;
            desc.axis_a = sa.axis;
            desc.axis_b = sb.axis;
            if (kind == nk::LoopConstraintKind::DistanceRod) {
                desc.rest_length = lc.rest_length < 0.0f
                    ? (sa.world_frame.position - sb.world_frame.position).Length()
                    : lc.rest_length;
            }
            desc.torquescale = lc.torquescale;
            desc.regularization = lc.regularization;
            desc.solref[0] = lc.reference.solref[0];
            desc.solref[1] = lc.reference.solref[1];
            for (uint32_t k = 0u; k < 5u; ++k) desc.solimp[k] = lc.reference.solimp[k];
            entries.push_back(CookedLoopEntry{desc, i});
        }

        std::sort(entries.begin(), entries.end(),
                  [](const CookedLoopEntry& x, const CookedLoopEntry& y) {
                      return std::tie(x.desc.side_a_kind, x.desc.side_a_artic, x.desc.side_a_index,
                                      x.desc.side_b_kind, x.desc.side_b_artic, x.desc.side_b_index,
                                      x.desc.type, x.original_index) <
                             std::tie(y.desc.side_a_kind, y.desc.side_a_artic, y.desc.side_a_index,
                                      y.desc.side_b_kind, y.desc.side_b_artic, y.desc.side_b_index,
                                      y.desc.type, y.original_index);
                  });

        uint64_t total_loop_rows = 0u;
        model.loop_constraints.clear();
        model.loop_constraints.reserve(entries.size());
        for (auto& entry : entries) {
            if (total_loop_rows + entry.desc.row_count > 0xFFFFFFFFull)
                throw std::runtime_error("CookToModel: bilateral loop rows overflow u32");
            entry.desc.row_offset = static_cast<uint32_t>(total_loop_rows);
            total_loop_rows += entry.desc.row_count;
            model.loop_constraints.push_back(entry.desc);
        }
        cap.bilateral_loop_count_per_env = static_cast<uint32_t>(model.loop_constraints.size());
        cap.bilateral_loop_rows_per_env = static_cast<uint32_t>(total_loop_rows);
    }

    if (!enable_contacts) {
        model.feet.clear();
        cap.max_contacts_per_env = 0u;
        SetRowCapacity(cap, 0u);
    }

    // Populate shape_table rows, mesh surfaces, cooked SDFs, and exclusion filters.
    cap.max_bodies_total = cap.bodies_per_env;
    std::vector<uint32_t> collidable_shape(cap.bodies_per_env, ~0u);
    {
        model.shape_table_rows.assign(cap.bodies_per_env, {});
        model.samp_ranges.assign(static_cast<size_t>(cap.bodies_per_env) * 2u, 0u);
        std::vector<uint32_t> body_shape(cap.bodies_per_env, ~0u);
        for (uint32_t i = 0; i < model.shapes.size(); ++i) {
            const uint32_t b = model.shapes[i].body_row;
            if (b >= cap.bodies_per_env || !ShapeCollides(blob, i)) continue;
            if (body_shape[b] == ~uint32_t(0)) body_shape[b] = i;
        }

        // Non-link bodies with multiple shapes or non-identity offsets delegate to proxy rows.
        std::vector<uint8_t> body_proxied(cap.bodies_per_env, 0u);
        {
            auto is_identity = [](const math::Transform& t) {
                return t.position.x == 0.0f && t.position.y == 0.0f &&
                       t.position.z == 0.0f && t.rotation.x == 0.0f &&
                       t.rotation.y == 0.0f && t.rotation.z == 0.0f &&
                       t.rotation.w == 1.0f;
            };
            std::vector<uint32_t> colliding_count(cap.bodies_per_env, 0u);
            for (uint32_t i = 0; i < model.shapes.size(); ++i) {
                const uint32_t b = model.shapes[i].body_row;
                if (b >= cap.bodies_per_env || !ShapeCollides(blob, i)) continue;
                const bool is_link = b < body_is_articulation_link.size() &&
                                     body_is_articulation_link[b] != 0u;
                if (is_link) continue;
                ++colliding_count[b];
                if (colliding_count[b] > 1u ||
                    !is_identity(model.shapes[i].local_transform)) {
                    body_proxied[b] = 1u;
                }
            }
            for (uint32_t i = 0; i < model.shapes.size(); ++i) {
                const uint32_t b = model.shapes[i].body_row;
                if (b >= cap.bodies_per_env || !ShapeCollides(blob, i)) continue;
                if (body_proxied[b] == 0u) continue;
                ProxyCollidableSpec px;
                px.owner_body = b;
                px.shape_row = i;
                link_proxies.push_back(px);
            }
        }

        for (uint32_t b = 0; b < cap.bodies_per_env; ++b) {
            const uint32_t s = body_shape[b];
            if (s == ~uint32_t(0)) {
                model.shape_table_rows[b].contype = 0u;
                model.shape_table_rows[b].conaffinity = 0u;
                continue;
            }
            const nk::ModelShape& sh = model.shapes[s];
            nk::Model::PairDrivenShape& row = model.shape_table_rows[sh.body_row];
            row.kind = sh.kind;
            row.mesh_contact_mode = sh.mesh_contact_mode;
            row.params[0] = sh.radius;
            row.params[1] = sh.half_height;
            row.params[2] = sh.half_extents.z;
            if (sh.kind == static_cast<uint8_t>(ShapeType::Box)) {
                row.params[0] = sh.half_extents.x;
                row.params[1] = sh.half_extents.y;
                row.params[2] = sh.half_extents.z;
            }
            BindShapeMesh(blob, sh, row, b, mesh_bindings, model);
            row.contype = s < blob.contact_params.contypes.size()
                              ? blob.contact_params.contypes[s] : 1u;
            row.conaffinity = s < blob.contact_params.conaffinities.size()
                                  ? blob.contact_params.conaffinities[s] : 1u;
            if (body_proxied[b] != 0u) {
                row.contype = 0u;
                row.conaffinity = 0u;
            }
            row.body_id = static_cast<int32_t>(sh.body_row);
            row.group = 0u;
            row.contact_profile_index = sh.material_bucket;
            if (body_proxied[b] == 0u) collidable_shape[sh.body_row] = s;
        }

        StageCookedSdfs(blob, model);

        model.excluded_pairs.clear();
        model.excluded_pairs.reserve(blob.filter_policy.excluded_body_pairs.size());
        for (const auto& p : blob.filter_policy.excluded_body_pairs) {
            const uint32_t lo = p.first < p.second ? p.first : p.second;
            const uint32_t hi = p.first < p.second ? p.second : p.first;
            if (lo >= cap.bodies_per_env || hi >= cap.bodies_per_env) {
                throw std::runtime_error(
                    "CookToModel: excluded body pair references a body row beyond "
                    "bodies_per_env (cook topology bug)");
            }
            model.excluded_pairs.push_back(
                (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi));
        }
        // Exclude direct joint-type loop partners from colliding at the closure hinge.
        for (const LoopConstraintRecord& lc : scene.LoopConstraints()) {
            if (!lc.active || lc.type == LoopConstraintType::DistanceRod) continue;
            if (lc.body_a < cap.bodies_per_env && lc.body_b < cap.bodies_per_env &&
                lc.body_a != lc.body_b) {
                const uint32_t lo = std::min(lc.body_a, lc.body_b);
                const uint32_t hi = std::max(lc.body_a, lc.body_b);
                model.excluded_pairs.push_back(
                    (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi));
            }
        }
        // Exclude static-static pairs so set dressing never consumes candidate slots.
        for (uint32_t i = 0; i + 1u < cap.bodies_per_env; ++i) {
            if (i >= blob.bodies.is_static.size() || !blob.bodies.is_static[i])
                continue;
            for (uint32_t j = i + 1u; j < cap.bodies_per_env; ++j) {
                if (j >= blob.bodies.is_static.size() || !blob.bodies.is_static[j])
                    continue;
                model.excluded_pairs.push_back(
                    (static_cast<uint64_t>(i) << 32) | static_cast<uint64_t>(j));
            }
        }
        std::sort(model.excluded_pairs.begin(), model.excluded_pairs.end());
        model.excluded_pairs.erase(
            std::unique(model.excluded_pairs.begin(), model.excluded_pairs.end()),
            model.excluded_pairs.end());
        cap.max_excluded_pairs = static_cast<uint32_t>(model.excluded_pairs.size());
        cap.max_hull_verts = static_cast<uint32_t>(model.hull_verts.size() / 3u);
    }

    if (!scene.Terrain().empty()) {
        ::nuka::terrain::HeightField hf = ::nuka::terrain::TerrainField(scene.Terrain().front());
        CookTerrainIntoModel(model, hf, cap.bodies_per_env);
        result.terrain = std::move(hf);
    }

    // Materialize appended proxy collidable rows for multi-shape links and bodies.
    if (!link_proxies.empty()) {
        const uint32_t base = cap.bodies_per_env;
        const uint32_t proxy_count = static_cast<uint32_t>(link_proxies.size());
        const uint64_t final_bodies64 = static_cast<uint64_t>(base) + proxy_count;
        if (final_bodies64 > 0xFFFFFFFFull) {
            throw std::runtime_error("CookToModel: proxy body count overflows u32");
        }
        const uint32_t final_bodies = static_cast<uint32_t>(final_bodies64);

        model.body_collidable_link.assign(final_bodies, ~uint32_t(0));
        model.body_collidable_local.assign(final_bodies, math::Transform::Identity());
        model.body_collidable_body.assign(final_bodies, ~uint32_t(0));
        model.body_to_link.resize(final_bodies, ~uint32_t(0));
        model.body_to_articulation.resize(final_bodies, ~uint32_t(0));
        std::vector<nk::Model::PairDrivenShape> trailing_static;
        if (model.shape_table_rows.size() > base) {
            trailing_static.assign(model.shape_table_rows.begin() + base,
                                   model.shape_table_rows.end());
        }
        model.shape_table_rows.resize(final_bodies);
        model.samp_ranges.resize(static_cast<size_t>(final_bodies) * 2u, 0u);
        if (!model.body_init.empty()) {
            model.body_init.resize(final_bodies, nk::Model::BodyInit{});
        }
        if (!model.body_material_bucket.empty()) {
            model.body_material_bucket.resize(final_bodies, 0u);
        }

        const std::vector<uint64_t> base_excludes = model.excluded_pairs;
        auto pair_key = [](uint32_t a, uint32_t b) {
            const uint32_t lo = a < b ? a : b, hi = a < b ? b : a;
            return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
        };
        auto add_exclude = [&](uint32_t a, uint32_t b) {
            model.excluded_pairs.push_back(pair_key(a, b));
        };
        std::vector<uint64_t> base_sorted = base_excludes;
        std::sort(base_sorted.begin(), base_sorted.end());

        for (uint32_t i = 0; i < proxy_count; ++i) {
            const ProxyCollidableSpec& px = link_proxies[i];
            const uint32_t row = base + i;
            const nk::ModelShape& sh = model.shapes[px.shape_row];

            nk::Model::PairDrivenShape prow;
            prow.kind = sh.kind;
            prow.mesh_contact_mode = sh.mesh_contact_mode;
            prow.params[0] = sh.radius;
            prow.params[1] = sh.half_height;
            prow.params[2] = sh.half_extents.z;
            if (sh.kind == static_cast<uint8_t>(ShapeType::Box)) {
                prow.params[0] = sh.half_extents.x;
                prow.params[1] = sh.half_extents.y;
                prow.params[2] = sh.half_extents.z;
            }
            prow.contype = px.shape_row < blob.contact_params.contypes.size()
                               ? blob.contact_params.contypes[px.shape_row] : 1u;
            prow.conaffinity = px.shape_row < blob.contact_params.conaffinities.size()
                                   ? blob.contact_params.conaffinities[px.shape_row] : 1u;
            prow.sdf_grid = ~0u;
            prow.body_id = static_cast<int32_t>(row);
            prow.group = 0u;
            prow.contact_profile_index = sh.material_bucket;
            BindShapeMesh(blob, sh, prow, row, mesh_bindings, model);
            model.shape_table_rows[row] = prow;

            model.body_to_link[row] = px.owner_link;
            model.body_to_articulation[row] = px.owner_artic;
            model.body_collidable_link[row] = px.owner_link;
            model.body_collidable_body[row] =
                (px.owner_link == ~uint32_t(0)) ? px.owner_body : ~uint32_t(0);
            model.body_collidable_local[row] = sh.local_transform;
            if (row < model.body_material_bucket.size()) {
                model.body_material_bucket[row] = sh.material_bucket;
            }
            if (row < model.body_init.size()) {
                model.body_init[row].inv_mass = 0.0f;
                model.body_init[row].inv_inertia = math::Vec3::Zero();
            }

            add_exclude(row, px.owner_body);
            for (uint64_t key : base_excludes) {
                const uint32_t lo = static_cast<uint32_t>(key >> 32);
                const uint32_t hi = static_cast<uint32_t>(key & 0xFFFFFFFFu);
                if (lo == px.owner_body) add_exclude(row, hi);
                else if (hi == px.owner_body) add_exclude(row, lo);
            }
            for (uint32_t j = 0; j < i; ++j) {
                const ProxyCollidableSpec& pj = link_proxies[j];
                if (pj.owner_body == px.owner_body ||
                    std::binary_search(base_sorted.begin(), base_sorted.end(),
                                       pair_key(px.owner_body, pj.owner_body))) {
                    add_exclude(row, base + j);
                }
            }
        }

        std::sort(model.excluded_pairs.begin(), model.excluded_pairs.end());
        model.excluded_pairs.erase(
            std::unique(model.excluded_pairs.begin(), model.excluded_pairs.end()),
            model.excluded_pairs.end());

        for (const auto& t : trailing_static) model.shape_table_rows.push_back(t);
        collidable_shape.resize(base);
        for (const ProxyCollidableSpec& px : link_proxies) collidable_shape.push_back(px.shape_row);

        cap.bodies_per_env = final_bodies;
        cap.max_bodies_total = static_cast<uint32_t>(model.shape_table_rows.size());
        cap.max_hull_verts = static_cast<uint32_t>(model.hull_verts.size() / 3u);
        cap.max_samp_points = static_cast<uint32_t>(model.samp_points.size() / 3u);
        cap.max_excluded_pairs = static_cast<uint32_t>(model.excluded_pairs.size());
    }

    // Resolve authored explicit contact pairs across collidable rows.
    collidable_shape.resize(model.shape_table_rows.size(), ~0u);
    model.collidable_names.resize(collidable_shape.size());
    for (size_t row = 0; row < collidable_shape.size(); ++row)
        if (collidable_shape[row] != ~0u)
            model.collidable_names[row] = blob.contact_params.names[collidable_shape[row]];
    {
        std::vector<std::pair<uint64_t, uint32_t>> pairs;
        const auto source_of = [&](uint32_t row) {
            return collidable_shape[row] == ~0u ? kInvalidShape : blob.shapes.source_ids[collidable_shape[row]];
        };
        for (size_t i = 0; i < blob.filter_policy.explicit_pairs.size(); ++i) {
            const CookedExplicitPair& ep = blob.filter_policy.explicit_pairs[i];
            for (uint32_t a = 0u; a < collidable_shape.size(); ++a) {
                if (source_of(a) != ep.geom1) continue;
                for (uint32_t b = 0u; b < collidable_shape.size(); ++b)
                    if (b != a && source_of(b) == ep.geom2)
                        pairs.emplace_back((uint64_t{std::min(a, b)} << 32u) | std::max(a, b), pair_buckets[i]);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        for (size_t i = 1; i < pairs.size(); ++i)
            if (pairs[i].first == pairs[i - 1u].first)
                throw std::runtime_error("CookToModel: two contact pairs name the same collidable rows");
        model.contact_pair_keys.clear();
        model.contact_pair_profiles.clear();
        for (const auto& [key, profile] : pairs) {
            model.contact_pair_keys.push_back(key);
            model.contact_pair_profiles.push_back(profile);
        }
        cap.max_contact_pairs = static_cast<uint32_t>(pairs.size());
    }

    CookSpatialTendons(scene, blob, model);

    const auto rigid_capacity = nk::ComputeRigidContactCapacity(model);
    const uint64_t rigid_pairs = enable_contacts ? rigid_capacity.CandidateCount() : 0u;
    const uint64_t rigid_rows = rigid_capacity.RowsForSlots(rigid_pairs);
    SetRowCapacity(cap, rigid_rows);
    cap.rigid_contact_rows_per_env = static_cast<uint32_t>(rigid_rows);
    cap.max_contacts_per_env = static_cast<uint32_t>(rigid_pairs);

    PopulateMeshSourcesAndOgc(model, enable_contacts);

    // Transcribe authored state sensors onto cooked links or rigid body rows.
    for (const auto& sensor : scene.Sensors()) {
        ::nuka::sensor::StateSensorDesc desc;
        switch (sensor.type) {
            case SensorType::Imu: desc.kind = ::nuka::sensor::StateSensorKind::Imu; break;
            case SensorType::FramePose: desc.kind = ::nuka::sensor::StateSensorKind::FramePose; break;
            case SensorType::JointState: desc.kind = ::nuka::sensor::StateSensorKind::JointState; break;
            case SensorType::LinearVelocity: desc.kind = ::nuka::sensor::StateSensorKind::LinearVelocity; break;
            case SensorType::ForceTorque: desc.kind = ::nuka::sensor::StateSensorKind::ForceTorque; break;
            case SensorType::Contact: desc.kind = ::nuka::sensor::StateSensorKind::Touch; break;
            case SensorType::Tactile: desc.kind = ::nuka::sensor::StateSensorKind::Tactile; break;
            default: continue;
        }
        desc.mount = static_cast<::nuka::sensor::StateSensorMount>(sensor.mount);
        desc.index = sensor.mount_index;
        if (sensor.joint_id != kInvalidJoint) {
            if (sensor.joint_id >= scene.JointCount()) throw std::runtime_error("sensor joint reference is invalid");
            desc.mount = ::nuka::sensor::StateSensorMount::Body;
            desc.index = scene.GetJoint(sensor.joint_id).child_body;
        }
        if (desc.mount == ::nuka::sensor::StateSensorMount::Body) {
            if (desc.index >= scene.RigidBodyCount()) throw std::runtime_error("sensor body reference is invalid");
            const auto* binding = smap.RefOf(scene.EntityOfBody(desc.index));
            if (!binding) throw std::runtime_error("sensor body has no cooked binding");
            if (binding->link_index != SceneMap::kNoRow) {
                desc.mount = ::nuka::sensor::StateSensorMount::Link;
                desc.index = binding->link_index;
            } else desc.index = binding->body_row;
        }
        desc.local_offset = sensor.local_offset;
        desc.tactile = sensor.tactile;
        desc.update_period = sensor.update_period;
        if (!std::isfinite(sensor.sample_rate_hz) || sensor.sample_rate_hz < 0.0f)
            throw std::runtime_error("sensor sample rate must be finite and nonnegative");
        desc.sample_period = sensor.sample_rate_hz > 0.0f ? 1.0 / sensor.sample_rate_hz : 0.0;
        model.state_sensors.push_back(desc);
    }
    return result;
}

// Builds per-articulation flat DOF -> (local link, component) lookup maps.
void BuildArticulationDofMaps(nk::Model& model) {
    namespace articulation = runtime::articulation;
    const nk::ModelArticulation& m = model.articulation;
    const uint32_t links_per_articulation =
        m.articulation_link_count.empty() ? m.link_count : m.articulation_link_count[0];
    model.dof_to_link.clear();
    model.dof_to_component.clear();
    for (uint32_t l = 0; l < links_per_articulation && l < m.joint_type.size(); ++l) {
        const articulation::ArticulationJointType jt =
            static_cast<articulation::ArticulationJointType>(m.joint_type[l]);
        const bool is_root_floating =
            (l == 0u) && (l < m.parent_link.size()) &&
            (m.parent_link[l] == ~uint32_t(0)) &&
            (jt == articulation::ArticulationJointType::FloatingBase);
        if (is_root_floating) {
            for (uint32_t b = 0; b < 6u; ++b) {
                model.dof_to_link.push_back(l);
                model.dof_to_component.push_back(b);
            }
            continue;
        }
        switch (jt) {
            case articulation::ArticulationJointType::Revolute:
            case articulation::ArticulationJointType::Prismatic:
                model.dof_to_link.push_back(l);
                model.dof_to_component.push_back(~uint32_t(0));
                break;
            case articulation::ArticulationJointType::Spherical:
                for (uint32_t b = 0; b < 3u; ++b) {
                    model.dof_to_link.push_back(l);
                    model.dof_to_component.push_back(b);
                }
                break;
            default:
                break;
        }
    }
}

}  // namespace detail

}  // namespace nuka::scene::cook
