//! `aetheria-physics` — Engine physics crate wrapping `rapier3d` (Apache-2.0).
//!
//! Strict crate boundary: no Rapier types are re-exported or exposed in any
//! public signature. Game code (`aetheria-app`) interacts exclusively with
//! `glam` types and the structs defined here.
//!
//! Current milestone: **P1 — Character Controller**
//! - Terrain heightfield collider
//! - Building box colliders (rotated OBBs)
//! - Tree & boulder cylinder colliders
//! - Character capsule colliders (Wade, monsters, Nova)
//! - Ground check + snap, step offset (`<= 0.35m`), slope limit (`<= 45°`),
//!   wall slide, jump with gravity (`-9.8 m/s²`), coyote time (`0.10s`),
//!   landing detection, light-prop push vs heavy-object block, anti-tunnelling sweep
//! - Debug wireframe exporter (capsules, boxes, cylinders, contact points)

pub use aetheria_core::DebugLineVertex;
use aetheria_core::{height_at, normal_at, WATER_Y};
use glam::{Quat, Vec2, Vec3};
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};
use rapier3d::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

/// Semantic tag for simple colliders (used for gameplay rules & debug coloring).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColliderTag {
    Terrain,
    Building,
    Tree,
    Boulder,
    HeavyProp,
    LightProp,
    Character,
}

/// Pushability class for P1 character-vs-prop interaction (P2 upgrades Light props to dynamic rigid bodies).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropWeight {
    Static,
    Heavy,
    Light,
}

/// Opaque handle to a registered character capsule (no Rapier leak).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CharacterId(pub u32);

/// Opaque handle to a light pushable prop collider (no Rapier leak).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PropId(pub u32);

/// Tuning parameters for a capsule character controller.
#[derive(Debug, Clone, Copy)]
pub struct CharacterConfig {
    pub radius: f32,
    pub total_height: f32,
    pub step_offset: f32,
    pub max_slope_deg: f32,
    pub gravity: f32,
    pub jump_velocity: f32,
    pub coyote_time: f32,
    pub snap_to_ground: f32,
    pub push_strength: f32,
}

impl CharacterConfig {
    /// Wade default P1 tuning (capsule 0.42m radius x 1.76m tall).
    pub fn wade() -> Self {
        Self {
            radius: 0.42,
            total_height: 1.76,
            step_offset: 0.35,
            max_slope_deg: 45.0,
            gravity: -9.8,
            jump_velocity: 5.4,
            coyote_time: 0.10,
            snap_to_ground: 0.35,
            push_strength: 2.2,
        }
    }

    /// Nova NPC capsule (0.38m radius x 1.72m tall).
    pub fn nova() -> Self {
        Self {
            radius: 0.38,
            total_height: 1.72,
            ..Self::wade()
        }
    }

    /// Monster capsule sized proportionally to its rendered height.
    pub fn monster(height: f32, radius: f32) -> Self {
        Self {
            radius,
            total_height: height.max(radius * 2.0 + 0.1),
            step_offset: 0.35,
            max_slope_deg: 45.0,
            gravity: -9.8,
            jump_velocity: 5.0,
            coyote_time: 0.10,
            snap_to_ground: 0.35,
            push_strength: 3.0,
        }
    }

    #[inline]
    pub fn half_segment_height(&self) -> f32 {
        ((self.total_height - 2.0 * self.radius) * 0.5).max(0.05)
    }

    #[inline]
    pub fn center_offset_y(&self) -> f32 {
        self.total_height * 0.5
    }
}

/// Live runtime state of a character controller (feet position `pos`).
#[derive(Debug, Clone, Copy)]
pub struct CharacterState {
    pub pos: Vec3,
    pub vel: Vec3,
    pub grounded: bool,
    pub ground_normal: Vec3,
    pub ground_angle_deg: f32,
    pub coyote_timer: f32,
    pub just_landed: bool,
    pub impact_speed: f32,
    pub wall_hit: bool,
    pub wall_normal: Vec3,
    pub sliding_on_slope: bool,
    pub air_time: f32,
}

/// Output from one fixed-timestep character move tick.
#[derive(Debug, Clone, Copy)]
pub struct CharacterMoveOutput {
    pub pos: Vec3,
    pub vel: Vec3,
    pub grounded: bool,
    pub ground_normal: Vec3,
    pub ground_angle_deg: f32,
    pub just_landed: bool,
    pub impact_speed: f32,
    pub wall_hit: bool,
    pub sliding_on_slope: bool,
    pub pushed_prop: Option<(PropId, Vec3)>,
}

/// Per-frame physics telemetry for the `F3` overlay and `docs/performance.md`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PhysicsStats {
    pub step_ms: f32,
    pub active_bodies: usize,
    pub sleeping_bodies: usize,
    pub static_colliders: usize,
    pub character_count: usize,
    pub contact_points: usize,
}

/// Recorded contact point for debug visualization.
#[derive(Debug, Clone, Copy)]
pub struct ContactPoint {
    pub pos: Vec3,
    pub normal: Vec3,
    pub is_ground: bool,
}

struct CharEntry {
    cfg: CharacterConfig,
    state: CharacterState,
    rb_handle: RigidBodyHandle,
    col_handle: ColliderHandle,
}

struct DebugShapeRecord {
    kind: DebugShapeKind,
    tag: ColliderTag,
    center: Vec3,
    yaw: f32,
}

enum DebugShapeKind {
    Box { half: Vec3 },
    Cylinder { radius: f32, half_h: f32 },
}

struct PropEntry {
    col_handle: ColliderHandle,
    rb_handle: RigidBodyHandle,
    pos: Vec3,
    half: Vec3,
    yaw: f32,
    weight: PropWeight,
    debug_idx: usize,
}

#[inline]
fn to_rvec(v: Vec3) -> Vector {
    Vector::new(v.x, v.y, v.z)
}

#[inline]
fn from_rvec(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

#[inline]
fn yaw_to_rot(yaw: f32) -> Rotation {
    let q = Quat::from_rotation_y(yaw);
    Rotation::from_xyzw(q.x, q.y, q.z, q.w)
}

/// Engine physics world backed by Rapier3D (`0.36.1`, Apache-2.0).
pub struct PhysicsWorld {
    gravity: Vector,
    integration_params: IntegrationParameters,
    pipeline: PhysicsPipeline,
    islands: IslandManager,
    broad_phase: DefaultBroadPhase,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,

    use_terrain_fn: bool,
    characters: HashMap<u32, CharEntry>,
    next_char_id: u32,
    props: HashMap<u32, PropEntry>,
    next_prop_id: u32,
    debug_shapes: Vec<DebugShapeRecord>,
    last_contacts: Vec<ContactPoint>,
    collider_tags: HashMap<ColliderHandle, ColliderTag>,
    collider_props: HashMap<ColliderHandle, PropId>,
    /// Floor height clamping (e.g. `WATER_Y` or `-inf` for unit tests without lake).
    floor_clamp_y: f32,
    pub stats: PhysicsStats,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new_empty(-9.8, f32::NEG_INFINITY)
    }
}

impl PhysicsWorld {
    /// Creates an empty Rapier3D physics world (used directly by unit tests).
    pub fn new_empty(gravity_y: f32, floor_clamp_y: f32) -> Self {
        let mut integration_params = IntegrationParameters::default();
        integration_params.dt = 1.0 / 60.0;
        Self {
            gravity: Vector::new(0.0, gravity_y, 0.0),
            integration_params,
            pipeline: PhysicsPipeline::new(),
            islands: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            use_terrain_fn: false,
            characters: HashMap::new(),
            next_char_id: 1,
            props: HashMap::new(),
            next_prop_id: 1,
            debug_shapes: Vec::new(),
            last_contacts: Vec::with_capacity(64),
            collider_tags: HashMap::new(),
            collider_props: HashMap::new(),
            floor_clamp_y,
            stats: PhysicsStats::default(),
        }
    }

    /// Creates the Aetheria world backed by a Rapier `HeightField` matching `aetheria_core::height_at`.
    pub fn new_aetheria_terrain(half_extent: f32, cell_size: f32) -> Self {
        let mut world = Self::new_empty(-9.8, WATER_Y + 0.02);
        world.use_terrain_fn = true;
        let samples_per_side = ((half_extent * 2.0 / cell_size).round() as usize).max(2) + 1;
        // Build Rapier column-major Array2 HeightField (row = z, col = x)
        let mut data = Vec::with_capacity(samples_per_side * samples_per_side);
        for c in 0..samples_per_side {
            let x = -half_extent + (c as f32) * cell_size;
            for r in 0..samples_per_side {
                let z = -half_extent + (r as f32) * cell_size;
                data.push(height_at(x, z));
            }
        }
        let heights = rapier3d::parry::utils::Array2::new(samples_per_side, samples_per_side, data);
        let scale = Vector::new(half_extent * 2.0, 1.0, half_extent * 2.0);
        let col = ColliderBuilder::heightfield(heights, scale)
            .friction(0.85)
            .restitution(0.0)
            .build();
        let h = world.colliders.insert(col);
        world.collider_tags.insert(h, ColliderTag::Terrain);
        world.refresh_query_pipeline();
        world
    }

    #[inline]
    pub fn rapier_version() -> &'static str {
        "0.36.1"
    }

    /// Updates Rapier's broad-phase BVH and query structures cleanly via `PhysicsPipeline`.
    pub fn refresh_query_pipeline(&mut self) {
        self.pipeline.step(
            self.gravity,
            &self.integration_params,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &(),
            &(),
        );
        self.stats.static_colliders = self.colliders.len();
    }

    /// Add a static box collider (buildings, steps, ramps, walls).
    pub fn add_box_collider(&mut self, center: Vec3, half_extents: Vec3, yaw: f32, tag: ColliderTag) {
        let pos = Pose::from_parts(to_rvec(center), yaw_to_rot(yaw));
        let col = ColliderBuilder::cuboid(half_extents.x, half_extents.y, half_extents.z)
            .position(pos)
            .friction(0.75)
            .build();
        let h = self.colliders.insert(col);
        self.collider_tags.insert(h, tag);
        self.debug_shapes.push(DebugShapeRecord {
            kind: DebugShapeKind::Box { half: half_extents },
            tag,
            center,
            yaw,
        });
    }

    /// Add a tilted static box collider (useful for slope/ramp tests and bridges).
    pub fn add_tilted_box(&mut self, center: Vec3, half_extents: Vec3, rot: Quat, tag: ColliderTag) {
        let pos = Pose::from_parts(to_rvec(center), Rotation::from_xyzw(rot.x, rot.y, rot.z, rot.w));
        let col = ColliderBuilder::cuboid(half_extents.x, half_extents.y, half_extents.z)
            .position(pos)
            .friction(0.8)
            .build();
        let h = self.colliders.insert(col);
        self.collider_tags.insert(h, tag);
    }

    /// Add a static cylinder collider (tree trunks, boulders, pillars).
    pub fn add_cylinder_collider(&mut self, base_pos: Vec3, radius: f32, height: f32, tag: ColliderTag) {
        let half_h = (height * 0.5).max(0.1);
        let center = base_pos + Vec3::new(0.0, half_h, 0.0);
        let col = ColliderBuilder::cylinder(half_h, radius.max(0.05))
            .translation(to_rvec(center))
            .friction(0.7)
            .build();
        let h = self.colliders.insert(col);
        self.collider_tags.insert(h, tag);
        self.debug_shapes.push(DebugShapeRecord {
            kind: DebugShapeKind::Cylinder { radius, half_h },
            tag,
            center,
            yaw: 0.0,
        });
    }

    /// Add a simple prop collider (Light props can be smoothly pushed by characters in P1;
    /// Heavy props block movement solidly).
    pub fn add_prop_box(&mut self, base_pos: Vec3, half_extents: Vec3, yaw: f32, weight: PropWeight) -> PropId {
        let id = PropId(self.next_prop_id);
        self.next_prop_id += 1;
        let center = base_pos + Vec3::new(0.0, half_extents.y, 0.0);
        let rb = RigidBodyBuilder::kinematic_position_based()
            .translation(to_rvec(center))
            .rotation(Vector::new(0.0, yaw, 0.0))
            .build();
        let rbh = self.bodies.insert(rb);
        let col = ColliderBuilder::cuboid(half_extents.x, half_extents.y, half_extents.z)
            .friction(0.8)
            .build();
        let ch = self.colliders.insert_with_parent(col, rbh, &mut self.bodies);
        let tag = match weight {
            PropWeight::Light => ColliderTag::LightProp,
            PropWeight::Heavy | PropWeight::Static => ColliderTag::HeavyProp,
        };
        self.collider_tags.insert(ch, tag);
        self.collider_props.insert(ch, id);
        let debug_idx = self.debug_shapes.len();
        self.debug_shapes.push(DebugShapeRecord {
            kind: DebugShapeKind::Box { half: half_extents },
            tag,
            center,
            yaw,
        });
        self.props.insert(
            id.0,
            PropEntry {
                col_handle: ch,
                rb_handle: rbh,
                pos: base_pos,
                half: half_extents,
                yaw,
                weight,
                debug_idx,
            },
        );
        id
    }

    /// Register a character capsule collider (Wade, Nova, or monsters).
    pub fn add_character(&mut self, feet_pos: Vec3, cfg: CharacterConfig) -> CharacterId {
        let id = CharacterId(self.next_char_id);
        self.next_char_id += 1;
        let center = feet_pos + Vec3::new(0.0, cfg.center_offset_y(), 0.0);
        let rb = RigidBodyBuilder::kinematic_position_based()
            .translation(to_rvec(center))
            .build();
        let rbh = self.bodies.insert(rb);
        let col = ColliderBuilder::capsule_y(cfg.half_segment_height(), cfg.radius)
            .friction(0.0)
            .build();
        let ch = self.colliders.insert_with_parent(col, rbh, &mut self.bodies);
        self.collider_tags.insert(ch, ColliderTag::Character);
        self.characters.insert(
            id.0,
            CharEntry {
                cfg,
                state: CharacterState {
                    pos: feet_pos,
                    vel: Vec3::ZERO,
                    grounded: true,
                    ground_normal: Vec3::Y,
                    ground_angle_deg: 0.0,
                    coyote_timer: cfg.coyote_time,
                    just_landed: false,
                    impact_speed: 0.0,
                    wall_hit: false,
                    wall_normal: Vec3::ZERO,
                    sliding_on_slope: false,
                    air_time: 0.0,
                },
                rb_handle: rbh,
                col_handle: ch,
            },
        );
        id
    }

    pub fn character_state(&self, id: CharacterId) -> Option<CharacterState> {
        self.characters.get(&id.0).map(|c| c.state)
    }

    pub fn prop_position(&self, id: PropId) -> Option<Vec3> {
        self.props.get(&id.0).map(|p| p.pos)
    }

    pub fn teleport_character(&mut self, id: CharacterId, feet_pos: Vec3) {
        if let Some(ch) = self.characters.get_mut(&id.0) {
            ch.state.pos = feet_pos;
            ch.state.vel = Vec3::ZERO;
            ch.state.grounded = false;
            ch.state.coyote_timer = 0.0;
            ch.state.just_landed = false;
            ch.state.air_time = 0.0;
            if let Some(rb) = self.bodies.get_mut(ch.rb_handle) {
                rb.set_next_kinematic_position(Pose::translation(
                    feet_pos.x,
                    feet_pos.y + ch.cfg.center_offset_y(),
                    feet_pos.z,
                ));
                rb.set_position(
                    Pose::translation(
                        feet_pos.x,
                        feet_pos.y + ch.cfg.center_offset_y(),
                        feet_pos.z,
                    ),
                    true,
                );
            }
        }
    }

    /// Update a non-player kinematic character's capsule position (e.g., patrolling monsters).
    pub fn set_character_feet_pos(&mut self, id: CharacterId, feet_pos: Vec3) {
        if let Some(ch) = self.characters.get_mut(&id.0) {
            ch.state.pos = feet_pos;
            let cpos = Pose::translation(
                feet_pos.x,
                feet_pos.y + ch.cfg.center_offset_y(),
                feet_pos.z,
            );
            if let Some(rb) = self.bodies.get_mut(ch.rb_handle) {
                rb.set_position(cpos, true);
            }
        }
    }

    /// Step the Rapier broadphase/narrowphase (keeps kinematic positions & queries fresh).
    pub fn step_world(&mut self, dt: f32) {
        let t0 = Instant::now();
        self.integration_params.dt = dt.clamp(1.0 / 240.0, 1.0 / 20.0);
        self.pipeline.step(
            self.gravity,
            &self.integration_params,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &(),
            &(),
        );
        self.refresh_query_pipeline();
        let mut active = 0usize;
        let mut sleeping = 0usize;
        for (_, rb) in self.bodies.iter() {
            if rb.is_sleeping() {
                sleeping += 1;
            } else {
                active += 1;
            }
        }
        self.stats = PhysicsStats {
            step_ms: t0.elapsed().as_secs_f32() * 1000.0,
            active_bodies: active,
            sleeping_bodies: sleeping,
            static_colliders: self.colliders.len(),
            character_count: self.characters.len(),
            contact_points: self.last_contacts.len(),
        };
    }

    /// Move a character capsule with full P1 controller semantics:
    /// - Swept substepping (zero tunnelling at run/dodge speed)
    /// - Wall slide (cancels velocity into wall normal, keeps tangent)
    /// - Step offset (`<= 0.35m` steps/rocks climbed without jumping)
    /// - Slope limit (`<= 45°` walkable; slides downhill above)
    /// - Ground snap + coyote time (`0.10s`) + jump (`-9.8 m/s²`) + landing detection
    /// - Light prop pushing vs heavy/static blocking
    pub fn move_character(
        &mut self,
        id: CharacterId,
        desired_horiz_vel: Vec3,
        jump_pressed: bool,
        dt: f32,
    ) -> CharacterMoveOutput {
        let t0 = Instant::now();
        self.last_contacts.clear();
        let dt = dt.clamp(1.0 / 240.0, 0.05);

        let (cfg, mut state, rbh, ch) = {
            let entry = self.characters.get(&id.0).expect("Invalid CharacterId");
            (entry.cfg, entry.state, entry.rb_handle, entry.col_handle)
        };

        let was_grounded = state.grounded;
        let prev_vy = state.vel.y;

        // Refresh coyote timer
        if state.grounded {
            state.coyote_timer = cfg.coyote_time;
            state.air_time = 0.0;
        } else {
            state.coyote_timer = (state.coyote_timer - dt).max(0.0);
            state.air_time += dt;
        }

        // Jump (allows coyote time right after stepping off a ledge)
        let mut jumped_this_tick = false;
        if jump_pressed && state.coyote_timer > 0.0 {
            state.vel.y = cfg.jump_velocity;
            state.grounded = false;
            state.coyote_timer = 0.0;
            jumped_this_tick = true;
        }

        // Gravity (-9.8 m/s^2)
        if !state.grounded {
            state.vel.y += cfg.gravity * dt;
        } else if !jumped_this_tick {
            state.vel.y = -0.5; // slight downward stick for ground snapping on slopes
        }

        // Horizontal movement with slope slide if standing on > max_slope_deg
        let mut horiz_vel = Vec3::new(desired_horiz_vel.x, 0.0, desired_horiz_vel.z);
        let mut sliding_on_slope = false;
        if state.grounded && state.ground_angle_deg > cfg.max_slope_deg {
            let n = state.ground_normal;
            // Downhill tangent direction
            let downhill = Vec3::new(n.x, 0.0, n.z).normalize_or(Vec3::ZERO);
            // Cancel uphill input component
            let uphill_dot = horiz_vel.dot(-downhill);
            if uphill_dot > 0.0 {
                horiz_vel += downhill * uphill_dot;
            }
            // Add gravity-projected slide acceleration
            let sin_theta = state.ground_angle_deg.to_radians().sin();
            horiz_vel += downhill * (cfg.gravity.abs() * sin_theta * 0.65);
            sliding_on_slope = true;
        }
        state.vel.x = horiz_vel.x;
        state.vel.z = horiz_vel.z;

        let total_delta = state.vel * dt;

        // Build Rapier KinematicCharacterController configured to P1 spec
        let mut kcc = KinematicCharacterController::default();
        kcc.up = Vector::Y;
        kcc.offset = CharacterLength::Absolute(0.02);
        kcc.max_slope_climb_angle = cfg.max_slope_deg.to_radians();
        kcc.min_slope_slide_angle = cfg.max_slope_deg.to_radians();
        kcc.autostep = Some(CharacterAutostep {
            max_height: CharacterLength::Absolute(cfg.step_offset),
            min_width: CharacterLength::Absolute(0.18),
            include_dynamic_bodies: false,
        });
        kcc.snap_to_ground = if jumped_this_tick {
            None
        } else {
            Some(CharacterLength::Absolute(cfg.snap_to_ground))
        };

        // Substep long displacements (> 0.5 * radius) to guarantee zero tunnelling
        let horiz_len = Vec2::new(total_delta.x, total_delta.z).length();
        let max_sub = (cfg.radius * 0.5).max(0.12);
        let substeps = ((horiz_len / max_sub).ceil() as usize).clamp(1, 6);
        let sub_delta = total_delta / (substeps as f32);

        let shape = Capsule::new_y(cfg.half_segment_height(), cfg.radius);
        let filter = QueryFilter::default().exclude_rigid_body(rbh).exclude_collider(ch);

        let mut cur_center = to_rvec(state.pos + Vec3::new(0.0, cfg.center_offset_y(), 0.0));
        let mut any_grounded = false;
        let mut wall_hit = false;
        let mut wall_normal = Vec3::ZERO;
        let mut best_ground_n = Vec3::Y;
        let mut pushed_prop: Option<(PropId, Vec3)> = None;
        let mut kcc_collisions = Vec::new();

        for _ in 0..substeps {
            let cur_pos = Pose::from_translation(cur_center);
            kcc_collisions.clear();
            let qp = self.broad_phase.as_query_pipeline(
                self.narrow_phase.query_dispatcher(),
                &self.bodies,
                &self.colliders,
                filter,
            );
            let corr = kcc.move_shape(
                dt / substeps as f32,
                &qp,
                &shape,
                &cur_pos,
                to_rvec(sub_delta),
                |col| kcc_collisions.push(col),
            );
            cur_center += corr.translation;
            if !jumped_this_tick && corr.grounded {
                any_grounded = true;
            }
            if corr.is_sliding_down_slope {
                sliding_on_slope = true;
            }
            for col in &kcc_collisions {
                let n = from_rvec(col.hit.normal1).normalize_or(Vec3::Y);
                let cp = from_rvec(col.hit.witness1);
                let is_ground = n.y >= cfg.max_slope_deg.to_radians().cos();
                if self.last_contacts.len() < 48 {
                    self.last_contacts.push(ContactPoint {
                        pos: cp,
                        normal: n,
                        is_ground,
                    });
                }
                if let Some(&pid) = self.collider_props.get(&col.handle) {
                    if let Some(prop) = self.props.get(&pid.0) {
                        let hwish = Vec3::new(desired_horiz_vel.x, 0.0, desired_horiz_vel.z);
                        if prop.weight == PropWeight::Light && hwish.length_squared() > 0.04 {
                            let hdir = hwish.normalize();
                            let to_prop = Vec3::new(prop.pos.x - state.pos.x, 0.0, prop.pos.z - state.pos.z).normalize_or(hdir);
                            if hdir.dot(to_prop) > 0.25 {
                                pushed_prop = Some((pid, hdir * (cfg.push_strength * (dt / substeps as f32))));
                            }
                        }
                    }
                }
                if is_ground && !jumped_this_tick {
                    best_ground_n = n;
                    any_grounded = true;
                } else if n.y.abs() < 0.72 {
                    wall_hit = true;
                    wall_normal = Vec3::new(n.x, 0.0, n.z).normalize_or(Vec3::X);
                }
            }
        }

        // Also push any LightProp directly touching the capsule along desired horizontal direction
        // (Rapier's KCC skin offset stops the hero 0.02m short of a flush box on subsequent frames).
        let hwish = Vec3::new(desired_horiz_vel.x, 0.0, desired_horiz_vel.z);
        if pushed_prop.is_none() && hwish.length_squared() > 0.04 {
            let hdir = hwish.normalize();
            let feet_now = from_rvec(cur_center) - Vec3::new(0.0, cfg.center_offset_y(), 0.0);
            for (&pid_raw, prop) in &self.props {
                if prop.weight != PropWeight::Light {
                    continue;
                }
                let rel = Vec3::new(feet_now.x - prop.pos.x, 0.0, feet_now.z - prop.pos.z);
                let (s, c) = prop.yaw.sin_cos();
                let lx = rel.x * c - rel.z * s;
                let lz = rel.x * s + rel.z * c;
                let cx = lx.clamp(-prop.half.x, prop.half.x);
                let cz = lz.clamp(-prop.half.z, prop.half.z);
                let dist = ((lx - cx).powi(2) + (lz - cz).powi(2)).sqrt();
                let y_overlap = feet_now.y < prop.pos.y + prop.half.y * 2.0
                    && feet_now.y + cfg.total_height > prop.pos.y;
                if y_overlap && dist <= cfg.radius + 0.14 {
                    let to_prop = Vec3::new(prop.pos.x - feet_now.x, 0.0, prop.pos.z - feet_now.z).normalize_or(hdir);
                    if hdir.dot(to_prop) > 0.25 {
                        pushed_prop = Some((PropId(pid_raw), hdir * (cfg.push_strength * dt)));
                        break;
                    }
                }
            }
        }

        // Apply light prop push (grounded cleanly on terrain)
        if let Some((pid, delta_p)) = pushed_prop {
            self.push_light_prop(pid, delta_p);
        }

        let mut feet = from_rvec(cur_center) - Vec3::new(0.0, cfg.center_offset_y(), 0.0);

        // Analytical terrain heightfield guard guarantees Wade can never fall through terrain seams
        if self.use_terrain_fn {
            let gy = height_at(feet.x, feet.z).max(self.floor_clamp_y);
            if feet.y < gy {
                feet.y = gy;
                if !jumped_this_tick {
                    any_grounded = true;
                    best_ground_n = normal_at(feet.x, feet.z);
                }
            } else if !jumped_this_tick && feet.y - gy <= cfg.snap_to_ground && state.vel.y <= 0.0 {
                // Smooth downward slope snap so feet stay planted
                feet.y = gy;
                any_grounded = true;
                best_ground_n = normal_at(feet.x, feet.z);
            }
            // Clamp to world bounds
            feet.x = feet.x.clamp(-126.0, 126.0);
            feet.z = feet.z.clamp(-126.0, 126.0);
        } else if feet.y < self.floor_clamp_y {
            feet.y = self.floor_clamp_y;
            if !jumped_this_tick {
                any_grounded = true;
                best_ground_n = Vec3::Y;
            }
        }

        // Wall slide: strip velocity pointing into wall normal while preserving tangential slide
        if wall_hit {
            let vn = state.vel.dot(wall_normal);
            if vn < 0.0 {
                state.vel -= wall_normal * vn;
            }
        }

        // Ground angle & landing detection
        let ground_angle_deg = best_ground_n.y.clamp(-1.0, 1.0).acos().to_degrees();
        let just_landed = !was_grounded && any_grounded && !jumped_this_tick;
        let impact_speed = if just_landed { (-prev_vy).max(0.0) } else { 0.0 };
        if any_grounded && !jumped_this_tick {
            state.vel.y = 0.0;
        }

        // Update character Rapier body position
        let new_center = Pose::translation(feet.x, feet.y + cfg.center_offset_y(), feet.z);
        if let Some(rb) = self.bodies.get_mut(rbh) {
            rb.set_position(new_center, true);
        }
        self.refresh_query_pipeline();

        state.pos = feet;
        state.grounded = any_grounded;
        state.ground_normal = best_ground_n;
        state.ground_angle_deg = if any_grounded { ground_angle_deg } else { 0.0 };
        state.just_landed = just_landed;
        state.impact_speed = impact_speed;
        state.wall_hit = wall_hit;
        state.wall_normal = wall_normal;
        state.sliding_on_slope = sliding_on_slope;

        if let Some(entry) = self.characters.get_mut(&id.0) {
            entry.state = state;
        }

        self.stats.step_ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.stats.contact_points = self.last_contacts.len();
        self.stats.character_count = self.characters.len();

        CharacterMoveOutput {
            pos: state.pos,
            vel: state.vel,
            grounded: state.grounded,
            ground_normal: state.ground_normal,
            ground_angle_deg: state.ground_angle_deg,
            just_landed,
            impact_speed,
            wall_hit,
            sliding_on_slope,
            pushed_prop,
        }
    }

    fn push_light_prop(&mut self, pid: PropId, delta_xz: Vec3) {
        let Some(p) = self.props.get_mut(&pid.0) else {
            return;
        };
        if p.weight != PropWeight::Light {
            return;
        }
        let next_x = (p.pos.x + delta_xz.x).clamp(-124.0, 124.0);
        let next_z = (p.pos.z + delta_xz.z).clamp(-124.0, 124.0);
        let next_y = if self.use_terrain_fn {
            height_at(next_x, next_z).max(self.floor_clamp_y)
        } else {
            p.pos.y
        };
        p.pos = Vec3::new(next_x, next_y, next_z);
        let center = p.pos + Vec3::new(0.0, p.half.y, 0.0);
        if let Some(rb) = self.bodies.get_mut(p.rb_handle) {
            rb.set_position(Pose::from_parts(to_rvec(center), yaw_to_rot(p.yaw)), true);
        }
        if let Some(ds) = self.debug_shapes.get_mut(p.debug_idx) {
            ds.center = center;
        }
        let _ = p.col_handle;
    }

    /// Generate single-draw-call debug wireframe lines (capsules, boxes, cylinders, contact points).
    /// Returns vertices ONLY when debug view is toggled ON (zero cost when OFF).
    pub fn build_debug_lines(&self, focus: Vec3, max_dist: f32) -> Vec<DebugLineVertex> {
        let mut out = Vec::with_capacity(2048);
        let md2 = max_dist * max_dist;

        let push_line = |out: &mut Vec<DebugLineVertex>, a: Vec3, b: Vec3, c: [f32; 4]| {
            out.push(DebugLineVertex { pos: a.to_array(), color: c });
            out.push(DebugLineVertex { pos: b.to_array(), color: c });
        };

        // 1. Static boxes & cylinders within view radius
        for s in &self.debug_shapes {
            if (s.center - focus).length_squared() > md2 {
                continue;
            }
            let col = match s.tag {
                ColliderTag::Building => [0.22, 0.96, 0.42, 0.92],
                ColliderTag::Tree => [1.0, 0.62, 0.16, 0.88],
                ColliderTag::Boulder => [0.85, 0.72, 0.32, 0.85],
                ColliderTag::LightProp => [0.98, 0.96, 0.25, 0.95],
                _ => [0.55, 0.85, 0.95, 0.82],
            };
            match s.kind {
                DebugShapeKind::Box { half } => {
                    let q = Quat::from_rotation_y(s.yaw);
                    let corners = [
                        Vec3::new(-half.x, -half.y, -half.z),
                        Vec3::new(half.x, -half.y, -half.z),
                        Vec3::new(half.x, -half.y, half.z),
                        Vec3::new(-half.x, -half.y, half.z),
                        Vec3::new(-half.x, half.y, -half.z),
                        Vec3::new(half.x, half.y, -half.z),
                        Vec3::new(half.x, half.y, half.z),
                        Vec3::new(-half.x, half.y, half.z),
                    ]
                    .map(|p| s.center + q * p);
                    const EDGES: [(usize, usize); 12] = [
                        (0, 1), (1, 2), (2, 3), (3, 0),
                        (4, 5), (5, 6), (6, 7), (7, 4),
                        (0, 4), (1, 5), (2, 6), (3, 7),
                    ];
                    for (a, b) in EDGES {
                        push_line(&mut out, corners[a], corners[b], col);
                    }
                }
                DebugShapeKind::Cylinder { radius, half_h } => {
                    let segs = 12usize;
                    let bot_y = s.center.y - half_h;
                    let top_y = s.center.y + half_h;
                    for i in 0..segs {
                        let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
                        let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
                        let p0 = Vec3::new(s.center.x + a0.cos() * radius, 0.0, s.center.z + a0.sin() * radius);
                        let p1 = Vec3::new(s.center.x + a1.cos() * radius, 0.0, s.center.z + a1.sin() * radius);
                        push_line(&mut out, Vec3::new(p0.x, bot_y, p0.z), Vec3::new(p1.x, bot_y, p1.z), col);
                        push_line(&mut out, Vec3::new(p0.x, top_y, p0.z), Vec3::new(p1.x, top_y, p1.z), col);
                        if i % 3 == 0 {
                            push_line(&mut out, Vec3::new(p0.x, bot_y, p0.z), Vec3::new(p0.x, top_y, p0.z), col);
                        }
                    }
                }
            }
        }

        // 2. Character capsules (cyan = grounded, red-orange = airborne)
        for ch in self.characters.values() {
            if (ch.state.pos - focus).length_squared() > md2 {
                continue;
            }
            let r = ch.cfg.radius;
            let base = ch.state.pos;
            let lo_y = base.y + r;
            let hi_y = base.y + ch.cfg.total_height - r;
            let col = if ch.state.grounded {
                [0.18, 0.96, 1.0, 0.98]
            } else {
                [1.0, 0.35, 0.25, 0.98]
            };
            let segs = 12usize;
            for i in 0..segs {
                let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
                let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
                let dx0 = a0.cos() * r;
                let dz0 = a0.sin() * r;
                let dx1 = a1.cos() * r;
                let dz1 = a1.sin() * r;
                push_line(&mut out, Vec3::new(base.x + dx0, lo_y, base.z + dz0), Vec3::new(base.x + dx1, lo_y, base.z + dz1), col);
                push_line(&mut out, Vec3::new(base.x + dx0, hi_y, base.z + dz0), Vec3::new(base.x + dx1, hi_y, base.z + dz1), col);
                if i % 3 == 0 {
                    push_line(&mut out, Vec3::new(base.x + dx0, lo_y, base.z + dz0), Vec3::new(base.x + dx0, hi_y, base.z + dz0), col);
                }
            }
            // Hemisphere cap arcs
            for i in 0..6usize {
                let t0 = (i as f32 / 6.0) * std::f32::consts::PI;
                let t1 = ((i + 1) as f32 / 6.0) * std::f32::consts::PI;
                // X-Y arch top & bottom
                push_line(
                    &mut out,
                    Vec3::new(base.x + t0.cos() * r, hi_y + t0.sin() * r, base.z),
                    Vec3::new(base.x + t1.cos() * r, hi_y + t1.sin() * r, base.z),
                    col,
                );
                push_line(
                    &mut out,
                    Vec3::new(base.x + t0.cos() * r, lo_y - t0.sin() * r, base.z),
                    Vec3::new(base.x + t1.cos() * r, lo_y - t1.sin() * r, base.z),
                    col,
                );
                // Z-Y arch top & bottom
                push_line(
                    &mut out,
                    Vec3::new(base.x, hi_y + t0.sin() * r, base.z + t0.cos() * r),
                    Vec3::new(base.x, hi_y + t1.sin() * r, base.z + t1.cos() * r),
                    col,
                );
                push_line(
                    &mut out,
                    Vec3::new(base.x, lo_y - t0.sin() * r, base.z + t0.cos() * r),
                    Vec3::new(base.x, lo_y - t1.sin() * r, base.z + t1.cos() * r),
                    col,
                );
            }
        }

        // 3. Contact points & surface normals (yellow crosses + normal rays)
        for cp in &self.last_contacts {
            let col = if cp.is_ground {
                [1.0, 0.96, 0.20, 1.0]
            } else {
                [1.0, 0.22, 0.72, 1.0]
            };
            let s = 0.08;
            push_line(&mut out, cp.pos - Vec3::X * s, cp.pos + Vec3::X * s, col);
            push_line(&mut out, cp.pos - Vec3::Y * s, cp.pos + Vec3::Y * s, col);
            push_line(&mut out, cp.pos - Vec3::Z * s, cp.pos + Vec3::Z * s, col);
            push_line(&mut out, cp.pos, cp.pos + cp.normal * 0.45, col);
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_world() -> PhysicsWorld {
        let mut w = PhysicsWorld::new_empty(-9.8, f32::NEG_INFINITY);
        w.add_box_collider(Vec3::new(0.0, -0.5, 0.0), Vec3::new(100.0, 0.5, 100.0), 0.0, ColliderTag::Terrain);
        w.refresh_query_pipeline();
        w
    }

    #[test]
    fn capsule_wall_slide_preserves_tangent() {
        let mut w = flat_world();
        // Wall along Z=2 facing -Z
        w.add_box_collider(Vec3::new(0.0, 1.5, 2.5), Vec3::new(10.0, 1.5, 0.5), 0.0, ColliderTag::Building);
        w.refresh_query_pipeline();
        let hero = w.add_character(Vec3::new(0.0, 0.0, 0.5), CharacterConfig::wade());
        w.refresh_query_pipeline();
        // Walk diagonally into wall (+X and +Z)
        for _ in 0..90 {
            w.move_character(hero, Vec3::new(3.0, 0.0, 4.0), false, 1.0 / 60.0);
        }
        let st = w.character_state(hero).unwrap();
        assert!(st.pos.z <= 1.62, "Wade penetrated wall at z=2.0: z={}", st.pos.z);
        assert!(st.pos.x > 2.5, "Wall slide did not preserve +X tangent: x={}", st.pos.x);
        assert!(st.wall_hit, "Wall contact should be reported");
    }

    #[test]
    fn step_offset_climbs_035m_blocks_060m() {
        let mut w = flat_world();
        // 0.30m step (<= 0.35m step_offset) at z = -2..-4
        w.add_box_collider(Vec3::new(-4.0, 0.15, -3.0), Vec3::new(2.0, 0.15, 1.0), 0.0, ColliderTag::HeavyProp);
        // 0.60m ledge (> 0.35m step_offset) at z = -2..-4 on right side
        w.add_box_collider(Vec3::new(4.0, 0.30, -3.0), Vec3::new(2.0, 0.30, 1.0), 0.0, ColliderTag::HeavyProp);
        w.refresh_query_pipeline();

        let h_climb = w.add_character(Vec3::new(-4.0, 0.0, 0.0), CharacterConfig::wade());
        w.refresh_query_pipeline();
        for _ in 0..52 {
            w.move_character(h_climb, Vec3::new(0.0, 0.0, -3.1), false, 1.0 / 60.0);
        }
        let sc = w.character_state(h_climb).unwrap();
        assert!(sc.pos.y >= 0.25 && sc.pos.z < -2.0, "Should climb 0.30m step without jumping: pos={:?}", sc.pos);

        let h_block = w.add_character(Vec3::new(4.0, 0.0, 0.0), CharacterConfig::wade());
        for _ in 0..90 {
            w.move_character(h_block, Vec3::new(0.0, 0.0, -3.1), false, 1.0 / 60.0);
        }
        let sb = w.character_state(h_block).unwrap();
        assert!(sb.pos.y < 0.15 && sb.pos.z > -1.65, "Should NOT auto-climb 0.60m ledge: pos={:?}", sb.pos);
    }

    #[test]
    fn slope_limit_walks_30deg_slides_55deg() {
        let mut w = flat_world();
        // 30 deg walkable ramp (tilt around X so uphill is -Z)
        let ramp_ok = Quat::from_rotation_x(30.0_f32.to_radians());
        w.add_tilted_box(Vec3::new(-6.0, 1.0, -3.5), Vec3::new(2.0, 0.2, 4.0), ramp_ok, ColliderTag::Terrain);
        // 55 deg steep slope (> 45 deg limit)
        let ramp_steep = Quat::from_rotation_x(55.0_f32.to_radians());
        w.add_tilted_box(Vec3::new(6.0, 2.0, -2.5), Vec3::new(2.0, 0.2, 3.0), ramp_steep, ColliderTag::Terrain);
        w.refresh_query_pipeline();

        let h_ok = w.add_character(Vec3::new(-6.0, 0.0, 0.2), CharacterConfig::wade());
        for _ in 0..60 {
            w.move_character(h_ok, Vec3::new(0.0, 0.0, -3.1), false, 1.0 / 60.0);
        }
        let sok = w.character_state(h_ok).unwrap();
        assert!(sok.pos.y > 0.35, "Should walk smoothly up 30deg ramp: pos={:?}", sok.pos);

        let h_steep = w.add_character(Vec3::new(6.0, 2.8, -2.0), CharacterConfig::wade());
        for _ in 0..30 {
            w.move_character(h_steep, Vec3::ZERO, false, 1.0 / 60.0);
        }
        let sst = w.character_state(h_steep).unwrap();
        assert!(sst.pos.y < 2.2, "Character should slide down 55deg slope: pos={:?}", sst.pos);
    }

    #[test]
    fn jump_gravity_coyote_and_landing() {
        let mut w = flat_world();
        let hero = w.add_character(Vec3::ZERO, CharacterConfig::wade());
        // Ground settle
        let _ = w.move_character(hero, Vec3::ZERO, false, 1.0 / 60.0);
        // Trigger jump
        let out = w.move_character(hero, Vec3::ZERO, true, 1.0 / 60.0);
        assert!(!out.grounded, "Hero should be airborne after jump");
        let mut max_y = 0.0_f32;
        let mut landed = false;
        for _ in 0..120 {
            let step = w.move_character(hero, Vec3::ZERO, false, 1.0 / 60.0);
            max_y = max_y.max(step.pos.y);
            if step.just_landed {
                landed = true;
                break;
            }
        }
        // Theoretical apex with v0=5.4, g=-9.8 => v^2 / (2g) = 1.488m
        assert!(max_y > 1.25 && max_y < 1.75, "Jump apex unexpected for v=5.4 g=-9.8: {max_y}");
        assert!(landed, "Landing event should fire on touchdown");

        // Test coyote time: leave a raised ledge and jump after 0.06s (< 0.10s)
        let mut w2 = PhysicsWorld::new_empty(-9.8, f32::NEG_INFINITY);
        w2.add_box_collider(Vec3::new(0.0, 1.5, 0.0), Vec3::new(1.0, 0.5, 1.0), 0.0, ColliderTag::HeavyProp);
        w2.refresh_query_pipeline();
        let hc = w2.add_character(Vec3::new(0.0, 2.0, 0.8), CharacterConfig::wade());
        let _ = w2.move_character(hc, Vec3::ZERO, false, 1.0 / 60.0);
        // Walk off ledge until exact frame hero becomes airborne
        let mut left_ledge = false;
        for _ in 0..30 {
            let o = w2.move_character(hc, Vec3::new(0.0, 0.0, 5.0), false, 1.0 / 60.0);
            if !o.grounded {
                left_ledge = true;
                break;
            }
        }
        assert!(left_ledge, "Hero should walk off ledge");
        // Wait 3 frames (0.05s < 0.10s coyote) then jump
        let mut coyote_jumped = false;
        for i in 0..4 {
            let o = w2.move_character(hc, Vec3::ZERO, i == 2, 1.0 / 60.0);
            if i == 2 && o.vel.y > 4.5 {
                coyote_jumped = true;
            }
        }
        assert!(coyote_jumped, "Coyote time jump should fire within 0.10s of leaving ledge");
    }

    #[test]
    fn no_tunneling_at_run_and_dodge_speed() {
        let mut w = flat_world();
        // Thin 0.25m concrete wall at z = -2.0
        w.add_box_collider(Vec3::new(0.0, 1.5, -2.0), Vec3::new(6.0, 1.5, 0.125), 0.0, ColliderTag::Building);
        w.refresh_query_pipeline();
        let hero = w.add_character(Vec3::new(0.0, 0.0, -0.5), CharacterConfig::wade());
        // Sprint/dodge straight at wall at 10.5 m/s
        for _ in 0..60 {
            w.move_character(hero, Vec3::new(0.0, 0.0, -10.5), false, 1.0 / 60.0);
        }
        let st = w.character_state(hero).unwrap();
        assert!(st.pos.z >= -1.88, "Hero tunnelled through thin wall! z={}", st.pos.z);
    }

    #[test]
    fn terrain_heightfield_prevents_falling_through() {
        let mut w = PhysicsWorld::new_aetheria_terrain(136.0, 4.0);
        let sx = 0.0;
        let sz = 52.0;
        let hero = w.add_character(Vec3::new(sx, height_at(sx, sz) + 12.0, sz), CharacterConfig::wade());
        let mut landed = false;
        for _ in 0..240 {
            let o = w.move_character(hero, Vec3::ZERO, false, 1.0 / 60.0);
            if o.just_landed {
                landed = true;
                break;
            }
        }
        let st = w.character_state(hero).unwrap();
        let expected_y = height_at(sx, sz).max(WATER_Y + 0.02);
        assert!(landed, "Hero should land on terrain heightfield");
        assert!((st.pos.y - expected_y).abs() < 0.25, "Hero sunk/floated: y={} expected={}", st.pos.y, expected_y);
    }

    #[test]
    fn light_prop_pushed_heavy_object_blocks() {
        let mut w = flat_world();
        let light = w.add_prop_box(Vec3::new(0.0, 0.0, -2.0), Vec3::new(0.45, 0.45, 0.45), 0.0, PropWeight::Light);
        let heavy = w.add_prop_box(Vec3::new(4.0, 0.0, -2.0), Vec3::new(0.8, 0.8, 0.8), 0.0, PropWeight::Heavy);
        w.refresh_query_pipeline();

        let h1 = w.add_character(Vec3::new(0.0, 0.0, -0.5), CharacterConfig::wade());
        for _ in 0..60 {
            w.move_character(h1, Vec3::new(0.0, 0.0, -3.1), false, 1.0 / 60.0);
        }
        let lp = w.prop_position(light).unwrap();
        assert!(lp.z < -2.3, "Light crate should be pushed forward by Wade: z={}", lp.z);

        let h2 = w.add_character(Vec3::new(4.0, 0.0, -0.5), CharacterConfig::wade());
        for _ in 0..60 {
            w.move_character(h2, Vec3::new(0.0, 0.0, -3.1), false, 1.0 / 60.0);
        }
        let hp = w.prop_position(heavy).unwrap();
        assert!((hp.z - -2.0).abs() < 0.01, "Heavy object must NOT move: z={}", hp.z);
    }
}
