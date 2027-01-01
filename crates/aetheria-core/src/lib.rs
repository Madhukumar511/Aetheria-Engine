pub mod camera;
pub mod input;
pub mod physics;
pub mod quality;
pub mod scene;
pub mod terrain_math;
pub mod time;
pub mod transform;

pub use camera::{Camera3D, Frustum};
pub use input::InputState;
pub use physics::{vehicle_grass_crush_zones, Collider2D, CollisionWorld, DebugLineVertex, GrassCrushZone};
pub use quality::{DynamicResolution, FixedTimestep, QualityPreset};
pub use scene::{Node, NodeId, NodeKind, SceneTree};
pub use terrain_math::{height_at, normal_at, path_x, river_x, smoothstep, terrain_color_at, terrain_weights_at, ARENA_CENTER, ARENA_RADIUS, LAKE_CENTER, SPAWN_POS, WATER_Y};
pub use time::{DayCycle, LightingState, TimePhase};
pub use transform::Transform3D;
