#pragma once
// ---------------------------------------------------------------------------
// nuka::scene – Common enums and type aliases for scene representation
// ---------------------------------------------------------------------------

#include <cstdint>

namespace nuka::scene {

using BodyId   = uint32_t;
using JointId  = uint32_t;
using ShapeId  = uint32_t;
using SensorId = uint32_t;
using MaterialId = uint32_t;
using CameraId = uint32_t;
using LightId = uint32_t;
using ActuatorId = uint32_t;
using MediaId = uint32_t;
using TerrainId = uint32_t;
using ScriptId = uint32_t;
using LoopConstraintId = uint32_t;
using SiteId = uint32_t;
using TendonId = uint32_t;

constexpr BodyId  kInvalidBody  = ~uint32_t(0);
constexpr JointId kInvalidJoint = ~uint32_t(0);
constexpr ShapeId kInvalidShape = ~uint32_t(0);   // v0.8 C1b: <pair> geom sentinel
constexpr MaterialId kInvalidMaterial = ~uint32_t(0);
constexpr MediaId kInvalidMedia = ~uint32_t(0);
constexpr TerrainId kInvalidTerrain = ~uint32_t(0);
constexpr ScriptId kInvalidScript = ~uint32_t(0);
constexpr LoopConstraintId kInvalidLoopConstraint = ~uint32_t(0);

enum class LoopConstraintType : uint8_t {
    Connect = 0,
    DistanceRod = 1,
    Revolute = 3,
    Weld = 6
};
constexpr SiteId kInvalidSite = ~uint32_t(0);
constexpr TendonId kInvalidTendon = ~uint32_t(0);

enum class JointType : uint8_t {
    Revolute,
    Prismatic,
    Fixed,
    Spherical,
    Free
};

enum class ShapeType : uint8_t {
    Sphere,
    Capsule,
    Box,
    Plane,  // Infinite solid half-space local z <= 0; outward normal is +Z.
    ConvexHull,
    TriMesh,
    HeightField,
    Cylinder  // Flat-capped along local Z: radius, and half_height from the center to each cap.
};

// Unified sensor kind covering the Isaac Lab suite: analytic (Imu/Contact/
// ForceTorque/FramePose/JointState) and render (Camera/Depth/Lidar/RangeScan).
enum class SensorType : uint8_t {
    Imu,
    Contact,
    ForceTorque,
    FramePose,
    JointState,
    Camera,
    Depth,
    Lidar,
    RangeScan,
    LinearVelocity,
    Tactile
};

// Link/Body/Base select a live pose row; World uses local_offset as a world pose.
enum class MountFrame : uint8_t {
    Link,
    Body,
    Base,
    World
};

enum class LightType : uint8_t {
    Point,
    Directional,
    Spot,
    Area
};

enum class ActuatorType : uint8_t {
    Motor,
    Position,
    Velocity,
    Force
};

enum class TendonKind : uint8_t {
    Spatial,
    Fixed
};

enum class TendonItemKind : uint8_t {
    Site,
    Geom,
    Pulley,
    Joint
};

// Convex-decomposition intent authored on a (mesh) collision shape. Consumed
// by the cooker (V-HACD). Mirrors nuka::import::cooker::DecomposeMode but lives
// here so the scene IR / cooked blob carry it without depending on the cooker
// library's headers.
enum class DecomposeMode : uint8_t {
    Auto,   // preserve the authored surface representation
    Force,  // always run V-HACD
    Skip,   // preserve source vertices, triangles, and shape type
};

} // namespace nuka::scene
