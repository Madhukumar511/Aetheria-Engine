use aetheria_assets::{
    auto_rig_49_bones, build_cone_shaft, build_grass_card_tuft, build_rock,
    build_splat_terrain_mesh, build_tree_impostor, build_tree_lod1, build_water_plane,
    decode_cooked_mesh, encode_cooked_mesh, load_glb_bytes, load_image_bytes,
    merge_same_material_primitives, model_xz_half_extents, normalize_and_ground_model, LoadedModel,
    LoadedTexture, RigArchetype, SkinData,
};
use aetheria_core::{
    height_at, normal_at, path_x, river_x, Camera3D, CollisionWorld, DayCycle, DynamicResolution,
    FixedTimestep, GrassCrushZone, InputState, LightingState, NodeId, NodeKind, QualityPreset,
    SceneTree, Transform3D, ARENA_CENTER, ARENA_RADIUS, LAKE_CENTER, SPAWN_POS, WATER_Y,
};
use aetheria_physics::{
    CharacterConfig, CharacterId, ColliderTag, PhysicsWorld, PropId, PropWeight,
};
use aetheria_render::{
    wgpu, DebugOverlay, DrawBatch, HudBuilder, HudSnapshot, InstanceRaw, Renderer, SkinUniforms,
    SkinnedBatch,
};
use glam::{Mat4, Quat, Vec2, Vec3};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const TIME_PRESETS: [f32; 7] = [17.6833, 19.6, 22.8, 6.2, 9.0, 12.6, 15.8];

#[cfg(target_os = "android")]
static ANDROID_APP: std::sync::OnceLock<android_activity::AndroidApp> = std::sync::OnceLock::new();

fn read_game_asset(rel_path: &str) -> Option<Vec<u8>> {
    #[cfg(target_os = "android")]
    {
        let app = ANDROID_APP.get()?;
        let cpath = std::ffi::CString::new(rel_path).ok()?;
        let mut asset = app.asset_manager().open(&cpath)?;
        return asset.buffer().ok().map(|b| b.to_vec());
    }
    #[cfg(not(target_os = "android"))]
    {
        let candidates = [
            format!("game_assets/{rel_path}"),
            format!("{}/../../game_assets/{rel_path}", env!("CARGO_MANIFEST_DIR")),
        ];
        for p in candidates {
            if let Ok(bytes) = std::fs::read(&p) {
                return Some(bytes);
            }
        }
        log::warn!("Missing desktop game asset: {rel_path}");
        None
    }
}

fn load_tex(rel_path: &str) -> Option<LoadedTexture> {
    let bytes = read_game_asset(rel_path)?;
    load_image_bytes(&bytes).map_err(|e| log::warn!("Tex decode {rel_path}: {e}")).ok()
}

fn load_static_glb(rel_path: &str, target_height: Option<f32>) -> Option<LoadedModel> {
    let bytes = read_game_asset(rel_path)?;
    match load_glb_bytes(&bytes) {
        Ok(mut m) => {
            if let Some(h) = target_height {
                normalize_and_ground_model(&mut m, h);
            }
            merge_same_material_primitives(&mut m);
            Some(m)
        }
        Err(e) => {
            log::warn!("GLB load failed for {rel_path}: {e}");
            None
        }
    }
}

#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as f32) / (u32::MAX as f32)
}

#[inline]
pub fn yaw_for_neg_z_forward(dir: Vec3) -> f32 {
    (-dir.x).atan2(-dir.z)
}

/// Static/instanced draw batch paired with pre-allocated CPU scratch buffer for zero-alloc frustum culling.
struct CulledBatch {
    batch: DrawBatch,
    all_instances: Vec<InstanceRaw>,
    scratch: Vec<InstanceRaw>,
    bound_radius: f32,
    base_cast_shadow: bool,
    min_dist: f32,
    max_dist_override: Option<f32>,
    is_grass: bool,
    is_static_important: bool,
}

impl CulledBatch {
    fn new(
        batch: DrawBatch,
        all_instances: Vec<InstanceRaw>,
        bound_radius: f32,
        base_cast_shadow: bool,
        min_dist: f32,
        max_dist_override: Option<f32>,
        is_grass: bool,
        is_static_important: bool,
    ) -> Self {
        let cap = all_instances.len().max(1);
        Self {
            batch,
            all_instances,
            scratch: Vec::with_capacity(cap),
            bound_radius,
            base_cast_shadow,
            min_dist,
            max_dist_override,
            is_grass,
            is_static_important,
        }
    }

    fn update_visibility(
        &mut self,
        queue: &wgpu::Queue,
        frustum: &aetheria_core::Frustum,
        cam_pos: Vec3,
        player_pos: Vec3,
        preset: QualityPreset,
    ) -> u32 {
        self.scratch.clear();
        let max_d = self.max_dist_override.unwrap_or_else(|| {
            if self.is_grass {
                preset.grass_distance()
            } else {
                preset.view_distance()
            }
        });
        let shadow_d = preset.shadow_distance();
        let max_keep = if self.is_grass {
            ((self.all_instances.len() as f32) * preset.grass_density()).round() as usize
        } else {
            self.all_instances.len()
        };

        let mut has_shadow_caster = false;
        for inst in self.all_instances.iter().take(max_keep) {
            let center = Vec3::new(inst.model[3][0], inst.model[3][1], inst.model[3][2]);
            let cam_d = (center - cam_pos).length();
            if cam_d < self.min_dist || cam_d > max_d + self.bound_radius {
                continue;
            }
            let player_d = (center - player_pos).length();
            let in_shadow_range = self.base_cast_shadow && player_d <= shadow_d + self.bound_radius;
            if in_shadow_range {
                has_shadow_caster = true;
            }
            if frustum.intersects_sphere(center + Vec3::new(0.0, self.bound_radius * 0.35, 0.0), self.bound_radius) {
                self.scratch.push(*inst);
            }
        }
        self.batch.cast_shadow = self.base_cast_shadow && (has_shadow_caster || self.is_static_important);
        self.batch.instances.update(queue, &self.scratch);
        self.scratch.len() as u32
    }
}

struct SkinnedActor {
    name: &'static str,
    batch_idx: usize,
    skin: SkinData,
    pos: Vec3,
    home: Vec3,
    yaw: f32,
    clip: &'static str,
    prev_clip: &'static str,
    anim_time: f32,
    prev_anim_time: f32,
    clip_blend: f32,
    patrol_radius: f32,
    patrol_speed: f32,
    height: f32,
    hp: f32,
    anim_tick_counter: u32,
    mats_scratch: [Mat4; 64],
}

fn push_model_culled(
    out: &mut Vec<CulledBatch>,
    renderer: &Renderer,
    label: &str,
    model: &LoadedModel,
    instances: Vec<InstanceRaw>,
    bound_radius: f32,
    cast_shadow: bool,
    min_dist: f32,
    max_dist_override: Option<f32>,
    is_static_important: bool,
) {
    for (pi, prim) in model.primitives.iter().enumerate() {
        let b = renderer.create_batch(
            &format!("{label}_{pi}"),
            &prim.mesh,
            &instances,
            prim.albedo_texture.as_ref(),
            prim.alpha_cutoff,
            prim.emissive,
            cast_shadow,
            prim.double_sided,
        );
        out.push(CulledBatch::new(
            b,
            instances.clone(),
            bound_radius,
            cast_shadow,
            min_dist,
            max_dist_override,
            false,
            is_static_important,
        ));
    }
}

struct TreeLodReport {
    species: &'static str,
    lod0_tris: usize,
    lod1_tris: usize,
    impostor_tris: usize,
}

struct WorldGpu {
    terrain: DrawBatch,
    terrain_bg: wgpu::BindGroup,
    water: DrawBatch,
    culled: Vec<CulledBatch>,
    gold_culled_idx: usize,
    grass_culled_idx: usize,
    skinned_batches: Vec<SkinnedBatch>,
    actors: Vec<SkinnedActor>, // [0] = Wade, [1] = Lava Golem, [2] = Frost Wyvern, [3] = Swamp Brute
    boss_batch_range: std::ops::Range<usize>,
    shafts: DrawBatch,
    shaft_anchors: Vec<(Vec3, f32, f32)>,
    colliders: CollisionWorld, // Grass exclusion zones only
    physics: PhysicsWorld,     // P1 Rapier3D character controller & world colliders
    hero_phys: CharacterId,
    actor_phys: Vec<CharacterId>,
    light_props: Vec<(PropId, usize, f32)>,
    tree_lod_report: Vec<TreeLodReport>,
}

pub struct AetheriaEngineApp {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    world: Option<WorldGpu>,

    scene: SceneTree,
    hero_node: NodeId,
    day: DayCycle,
    preset_idx: usize,
    quality: QualityPreset,
    dyn_res: DynamicResolution,
    fixed_step: FixedTimestep,
    show_debug: bool,
    show_colliders: bool,
    land_timer: f32,

    camera: Camera3D,
    input: InputState,

    player_pos: Vec3,
    player_vel: Vec3,
    player_vel_y: f32,
    player_yaw: f32,
    hero_hp: f32,
    stamina: f32,
    boss_hp: f32,
    boss_pos: Vec3,
    gold_positions: Vec<(Vec3, bool)>,
    gold_found: u32,

    attack_timer: f32,
    dodge_timer: f32,
    emote_timer: f32,
    blocking: bool,
    equipped: bool,
    sprint_toggle: bool,
    locked_on: bool,

    cam_yaw: f32,
    cam_pitch: f32,
    mouse_dragging: bool,
    last_mouse_pos: Option<Vec2>,

    start_time: Instant,
    last_frame: Instant,
    fps_accum: f32,
    fps_frames: u32,
    fps_display: f32,
    cpu_ms: f32,
    grass_drawn: u32,
    frame_counter: u64,
}

impl Default for AetheriaEngineApp {
    fn default() -> Self {
        let mut scene = SceneTree::new();
        let spawn_y = height_at(SPAWN_POS.x, SPAWN_POS.y);
        let hero_pos = Vec3::new(SPAWN_POS.x, spawn_y, SPAWN_POS.y);
        let boss_y = height_at(ARENA_CENTER.x, ARENA_CENTER.y);
        let boss_pos = Vec3::new(ARENA_CENTER.x, boss_y, ARENA_CENTER.y);

        let hero_node = scene.spawn("Wade", NodeKind::Character, Transform3D::from_pos(hero_pos));
        scene.spawn("ValleyTerrain", NodeKind::Mesh, Transform3D::IDENTITY);
        scene.spawn("RiverWater", NodeKind::Water, Transform3D::IDENTITY);
        scene.spawn("SunLight", NodeKind::DirectionalLight, Transform3D::IDENTITY);
        scene.spawn("ColossusBoss", NodeKind::Character, Transform3D::from_pos(boss_pos));

        let gold_pts = [
            (path_x(42.0), 42.0),
            (path_x(26.0) + 2.5, 26.0),
            (path_x(10.0) - 3.0, 10.0),
            (-16.0, 4.0),
            (-36.0, -2.0),
            (-54.0, -8.0),
            (-70.0, -10.0),
            (12.0, 62.0),
        ];
        let gold_positions = gold_pts
            .into_iter()
            .map(|(x, z)| (Vec3::new(x, height_at(x, z) + 0.65, z), false))
            .collect();

        let now = Instant::now();
        Self {
            window: None,
            renderer: None,
            world: None,
            scene,
            hero_node,
            day: DayCycle::default(),
            preset_idx: 0,
            quality: QualityPreset::Medium,
            dyn_res: DynamicResolution::new(QualityPreset::Medium.base_render_scale()),
            fixed_step: FixedTimestep::default(),
            show_debug: false,
            show_colliders: false,
            land_timer: 0.0, // OFF by default in release builds!
            camera: Camera3D::default(),
            input: InputState::default(),
            player_pos: hero_pos,
            player_vel: Vec3::ZERO,
            player_vel_y: 0.0,
            player_yaw: 1.57,
            hero_hp: 1.0,
            stamina: 1.0,
            boss_hp: 1.0,
            boss_pos,
            gold_positions,
            gold_found: 0,
            attack_timer: 0.0,
            dodge_timer: 0.0,
            emote_timer: 0.0,
            blocking: false,
            equipped: false,
            sprint_toggle: false,
            locked_on: false,
            cam_yaw: 1.57,
            cam_pitch: 0.16,
            mouse_dragging: false,
            last_mouse_pos: None,
            start_time: now,
            last_frame: now,
            fps_accum: 0.0,
            fps_frames: 0,
            fps_display: 60.0,
            cpu_ms: 0.0,
            grass_drawn: 0,
            frame_counter: 0,
        }
    }
}

impl AetheriaEngineApp {
    fn build_world(&self, renderer: &Renderer) -> WorldGpu {
        // 1. Real 5-layer Poly Haven 2K PBR terrain splatmap (cooked binary cache check on desktop!)
        let terrain_mesh = {
            let cache_path = "target/cooked/terrain_280_120.aeth";
            if let Ok(bin) = std::fs::read(cache_path) {
                decode_cooked_mesh(&bin).unwrap_or_else(|_| build_splat_terrain_mesh(280.0, 120))
            } else {
                let m = build_splat_terrain_mesh(280.0, 120);
                #[cfg(not(target_os = "android"))]
                {
                    let _ = std::fs::create_dir_all("target/cooked");
                    let _ = std::fs::write(cache_path, encode_cooked_mesh(&m));
                }
                m
            }
        };

        let t_grass = load_tex("textures/grass_albedo.jpg");
        let t_forest = load_tex("textures/forest_albedo.jpg");
        let t_dirt = load_tex("textures/dirt_albedo.jpg");
        let t_sand = load_tex("textures/sand_albedo.jpg");
        let t_cliff = load_tex("textures/cliff_albedo.jpg");
        let terrain_bg = renderer.create_terrain_bg(
            t_grass.as_ref(),
            t_forest.as_ref(),
            t_dirt.as_ref(),
            t_sand.as_ref(),
            t_cliff.as_ref(),
        );
        let terrain = renderer.create_batch(
            "terrain",
            &terrain_mesh,
            &[InstanceRaw::identity(0.92, 0.0, 0.05)],
            None,
            0.0,
            [0.0; 3],
            false,
            false,
        );

        let water = renderer.create_batch(
            "water",
            &build_water_plane(260.0, 40, WATER_Y),
            &[InstanceRaw::identity(0.12, 0.0, 0.45)],
            None,
            0.0,
            [0.0; 3],
            false,
            true,
        );

        let mut culled: Vec<CulledBatch> = Vec::new();
        let mut colliders = CollisionWorld::new();
        let mut physics = PhysicsWorld::new_aetheria_terrain(136.0, 2.0);
        let mut light_props: Vec<(PropId, usize, f32)> = Vec::new();
        let mut actor_phys: Vec<CharacterId> = Vec::new();
        let mut shaft_anchors = Vec::with_capacity(18);
        let mut tree_lod_report = Vec::new();
        let mut seed: u32 = 0xAE7E_11A1;
        let mut next_f = || {
            seed = seed.wrapping_add(0x9E37_79B9);
            hash_u32(seed)
        };

        // 2. Multi-species instanced forest with LOD0 (full GLB), LOD1 (~54 tris), and billboard impostor (4 tris)
        let tree_specs = [
            ("Oak", "models/tree-oak.glb", 10.5, 28, 0.14, [0.22, 0.34, 0.12, 1.0]),
            ("Pine", "models/tree-pine.glb", 12.2, 40, 0.10, [0.10, 0.24, 0.11, 1.0]),
            ("Maple", "models/tree-maple.glb", 9.6, 18, 0.16, [0.46, 0.24, 0.12, 1.0]),
            ("Birch", "models/tree-birch.glb", 10.2, 16, 0.16, [0.34, 0.40, 0.16, 1.0]),
            ("Cherry", "models/tree-cherry.glb", 8.8, 10, 0.16, [0.68, 0.44, 0.48, 1.0]),
            ("Willow", "models/tree-willow.glb", 9.4, 10, 0.18, [0.24, 0.36, 0.16, 1.0]),
        ];
        let lod0_d = self.quality.lod0_dist();
        let lod1_d = self.quality.lod1_dist();

        for (species, path, h, target_count, sway, lod_col) in tree_specs {
            let Some(model) = load_static_glb(path, Some(h)) else {
                continue;
            };
            let lod0_tris: usize = model.primitives.iter().map(|p| p.mesh.indices.len() / 3).sum();
            let lod1_mesh = build_tree_lod1(h, lod_col);
            let lod1_tris = lod1_mesh.indices.len() / 3;
            let imp_mesh = build_tree_impostor(h, lod_col);
            let imp_tris = imp_mesh.indices.len() / 3;
            tree_lod_report.push(TreeLodReport {
                species,
                lod0_tris,
                lod1_tris,
                impostor_tris: imp_tris,
            });

            let mut insts = Vec::with_capacity(target_count);
            let mut tries = 0;
            while insts.len() < target_count && tries < target_count * 12 {
                tries += 1;
                let x = (next_f() - 0.5) * 235.0;
                let z = (next_f() - 0.5) * 235.0;
                let y = height_at(x, z);
                if y < WATER_Y + 0.45
                    || (x - river_x(z)).abs() < 8.5
                    || (Vec2::new(x, z) - LAKE_CENTER).length() < 34.0
                    || (Vec2::new(x, z) - SPAWN_POS).length() < 11.5
                    || (Vec2::new(x, z) - ARENA_CENTER).length() < ARENA_RADIUS + 4.0
                    || normal_at(x, z).y < 0.72
                {
                    continue;
                }
                let s = 0.82 + next_f() * 0.58;
                let m = Mat4::from_scale_rotation_translation(
                    Vec3::splat(s),
                    Quat::from_rotation_y(next_f() * std::f32::consts::TAU),
                    Vec3::new(x, y - 0.18, z),
                );
                let v = 0.88 + next_f() * 0.24;
                insts.push(InstanceRaw::from_mat(m, [v, v * 0.99, v * 0.95, 1.0], 0.78, 0.0, 0.42, sway));
                colliders.add_circle(Vec2::new(x, z), 0.72 * s, false);
                physics.add_cylinder_collider(Vec3::new(x, y - 0.2, z), 0.72 * s, h * s * 0.72, ColliderTag::Tree);
                if shaft_anchors.len() < 18 && (Vec2::new(x, z) - SPAWN_POS).length() < 62.0 {
                    shaft_anchors.push((Vec3::new(x, y + h * s * 0.78, z), 21.0, 2.8 + next_f() * 1.4));
                }
            }

            // LOD0 (near full detail + shadow caster)
            push_model_culled(
                &mut culled,
                renderer,
                &format!("{species}_lod0"),
                &model,
                insts.clone(),
                h * 0.55,
                true,
                0.0,
                Some(lod0_d),
                false,
            );
            // LOD1 (mid distance, no shadow cost)
            let b_lod1 = renderer.create_batch(
                &format!("{species}_lod1"),
                &lod1_mesh,
                &insts,
                None,
                0.0,
                [0.0; 3],
                false,
                false,
            );
            culled.push(CulledBatch::new(b_lod1, insts.clone(), h * 0.55, false, lod0_d, Some(lod1_d), false, false));
            // Billboard Impostor (far horizon, 4 tris, no shadow cost)
            let b_imp = renderer.create_batch(
                &format!("{species}_imp"),
                &imp_mesh,
                &insts,
                None,
                0.0,
                [0.0; 3],
                false,
                true,
            );
            culled.push(CulledBatch::new(b_imp, insts, h * 0.55, false, lod1_d, None, false, false));
        }

        // Hero Oak overlooking spawn clearing
        if let Some(hero_oak) = load_static_glb("models/hero-oak.glb", Some(12.5)) {
            let hx = 10.5;
            let hz = 34.0;
            let m = Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_y(0.6),
                Vec3::new(hx, height_at(hx, hz) - 0.2, hz),
            );
            push_model_culled(
                &mut culled,
                renderer,
                "hero_oak",
                &hero_oak,
                vec![InstanceRaw::from_mat(m, [1.0; 4], 0.78, 0.0, 0.45, 0.12)],
                7.5,
                true,
                0.0,
                None,
                true,
            );
            colliders.add_circle(Vec2::new(hx, hz), 1.15, true);
            physics.add_cylinder_collider(Vec3::new(hx, height_at(hx, hz) - 0.2, hz), 1.15, 9.0, ColliderTag::Tree);
            shaft_anchors.push((Vec3::new(hx, height_at(hx, hz) + 10.0, hz), 22.0, 3.6));
        }

        while shaft_anchors.len() < 16 {
            let i = shaft_anchors.len() as f32;
            let ang = i * 0.52;
            let r = 12.0 + (i % 4.0) * 11.0;
            let x = SPAWN_POS.x + ang.cos() * r;
            let z = SPAWN_POS.y - 12.0 + ang.sin() * r;
            shaft_anchors.push((Vec3::new(x, height_at(x, z) + 12.0, z), 22.0, 3.2));
        }

        // 3. Frontier buildings (exact GLB OBBs block actors AND grass!)
        let buildings = [
            ("cabin", "models/cabin.glb", 5.8, -14.0, 44.0, 0.45),
            ("barn", "models/barn.glb", 8.2, -26.0, 56.0, 1.3),
            ("house", "models/house.glb", 6.8, -18.0, 26.0, -0.3),
            ("church", "models/church.glb", 11.5, -42.0, 38.0, 0.9),
            ("storefront", "models/storefront.glb", 6.6, 11.0, 46.0, -1.45),
        ];
        for (lbl, path, h, bx, bz, yaw) in buildings {
            if let Some(model) = load_static_glb(path, Some(h)) {
                let (hx, hz) = model_xz_half_extents(&model);
                let by = height_at(bx, bz) - 0.15;
                let m = Mat4::from_scale_rotation_translation(
                    Vec3::ONE,
                    Quat::from_rotation_y(yaw),
                    Vec3::new(bx, by, bz),
                );
                push_model_culled(
                    &mut culled,
                    renderer,
                    lbl,
                    &model,
                    vec![InstanceRaw::from_mat(m, [1.0; 4], 0.80, 0.05, 0.25, 0.0)],
                    hx.max(hz) + 2.0,
                    true,
                    0.0,
                    None,
                    true,
                );
                colliders.add_obb(Vec2::new(bx, bz), Vec2::new(hx * 0.92, hz * 0.92), yaw, true);
                physics.add_box_collider(
                    Vec3::new(bx, by + h * 0.45, bz),
                    Vec3::new(hx * 0.92, h * 0.45, hz * 0.92),
                    yaw,
                    ColliderTag::Building,
                );
            }
        }

        // 4. Boulders & props (no tiny prop shadow draws to keep shadow draw budget lean!)
        if let Some(boulder) = load_static_glb("models/prop-boulder.glb", Some(2.2)) {
            let (bhx, bhz) = model_xz_half_extents(&boulder);
            let base_r = bhx.max(bhz);
            let mut rocks = Vec::with_capacity(64);
            for _ in 0..120 {
                if rocks.len() >= 64 {
                    break;
                }
                let x = (next_f() - 0.5) * 210.0;
                let z = (next_f() - 0.5) * 210.0;
                let y = height_at(x, z);
                if y < WATER_Y - 0.3 || (Vec2::new(x, z) - SPAWN_POS).length() < 8.0 {
                    continue;
                }
                let s = 0.65 + next_f() * 1.4;
                let m = Mat4::from_scale_rotation_translation(
                    Vec3::new(s * 1.15, s * 0.85, s),
                    Quat::from_rotation_y(next_f() * std::f32::consts::TAU),
                    Vec3::new(x, y - 0.25, z),
                );
                let v = 0.36 + next_f() * 0.18;
                rocks.push(InstanceRaw::from_mat(m, [v, v * 0.95, v * 0.88, 1.0], 0.90, 0.02, 0.12, 0.0));
                colliders.add_circle(Vec2::new(x, z), base_r * s * 0.90, true);
                physics.add_cylinder_collider(Vec3::new(x, y - 0.25, z), base_r * s * 0.85, 2.0 * s, ColliderTag::Boulder);
            }
            push_model_culled(&mut culled, renderer, "boulder", &boulder, rocks, 3.0, false, 0.0, None, false);
        }

        let prop_placements = [
            ("sign", "models/prop-signpost.glb", 2.2, path_x(44.0) + 2.4, 44.0, -0.4, PropWeight::Heavy),
            ("lantern", "models/prop-lantern.glb", 2.1, -11.5, 43.0, 0.0, PropWeight::Heavy),
            ("barrel", "models/prop-barrel.glb", 1.1, -11.0, 45.2, 0.5, PropWeight::Light),
            ("crate", "models/prop-crate.glb", 1.0, -3.2, 48.8, 0.2, PropWeight::Light),
            ("fence", "models/prop-fence.glb", 1.4, -7.2, 46.0, 0.3, PropWeight::Heavy),
        ];
        for (lbl, path, h, px, pz, yaw, weight) in prop_placements {
            if let Some(m_glb) = load_static_glb(path, Some(h)) {
                let (hx, hz) = model_xz_half_extents(&m_glb);
                let py = height_at(px, pz) - 0.05;
                let m = Mat4::from_scale_rotation_translation(
                    Vec3::ONE,
                    Quat::from_rotation_y(yaw),
                    Vec3::new(px, py, pz),
                );
                let idx = culled.len();
                push_model_culled(
                    &mut culled,
                    renderer,
                    lbl,
                    &m_glb,
                    vec![InstanceRaw::from_mat(m, [1.0; 4], 0.78, 0.08, 0.30, 0.0)],
                    hx.max(hz) + 1.0,
                    false,
                    0.0,
                    Some(85.0),
                    false,
                );
                colliders.add_obb(Vec2::new(px, pz), Vec2::new(hx * 0.95, hz * 0.95), yaw, weight != PropWeight::Light);
                let pid = physics.add_prop_box(
                    Vec3::new(px, py, pz),
                    Vec3::new((hx * 0.95).max(0.25), h * 0.5, (hz * 0.95).max(0.25)),
                    yaw,
                    weight,
                );
                if weight == PropWeight::Light {
                    light_props.push((pid, idx, yaw));
                }
            }
        }

        // 5. Horse & Nova (solid colliders + grass excluded!)
        if let Some(horse) = load_static_glb("models/horse.glb", Some(2.15)) {
            let (hx_e, hz_e) = model_xz_half_extents(&horse);
            let hx = 4.6;
            let hz = 47.0;
            let hyaw = -2.1;
            let hy = height_at(hx, hz) - 0.02;
            let m = Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_y(hyaw),
                Vec3::new(hx, hy, hz),
            );
            push_model_culled(
                &mut culled,
                renderer,
                "horse",
                &horse,
                vec![InstanceRaw::from_mat(m, [1.0; 4], 0.68, 0.0, 0.45, 0.0)],
                2.5,
                true,
                0.0,
                None,
                true,
            );
            colliders.add_obb(Vec2::new(hx, hz), Vec2::new(hx_e * 0.85, hz_e * 0.85), hyaw, true);
            physics.add_box_collider(
                Vec3::new(hx, hy + 0.95, hz),
                Vec3::new(hx_e * 0.82, 0.95, hz_e * 0.82),
                hyaw,
                ColliderTag::HeavyProp,
            );
        }
        if let Some(nova) = load_static_glb("models/nova.glb", Some(1.72)) {
            let nx = -5.4;
            let nz = 48.2;
            let ny = height_at(nx, nz);
            let m = Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_y(1.1),
                Vec3::new(nx, ny, nz),
            );
            push_model_culled(
                &mut culled,
                renderer,
                "nova",
                &nova,
                vec![InstanceRaw::from_mat(m, [1.0; 4], 0.74, 0.05, 0.42, 0.0)],
                1.5,
                true,
                0.0,
                Some(95.0),
                false,
            );
            colliders.add_circle(Vec2::new(nx, nz), 0.55, false);
            let _nova_phys = physics.add_character(Vec3::new(nx, ny, nz), CharacterConfig::nova());
        }

        // 6. Boss Golem in the Boss Arena
        let boss_start = culled.len();
        if let Some(boss) = load_static_glb("models/boss.glb", Some(11.5)) {
            let m = Mat4::from_scale_rotation_translation(Vec3::ONE, Quat::from_rotation_y(1.2), self.boss_pos);
            push_model_culled(
                &mut culled,
                renderer,
                "boss",
                &boss,
                vec![InstanceRaw::from_mat(m, [1.05, 0.96, 0.92, 1.0], 0.72, 0.14, 0.55, 0.0)],
                8.0,
                true,
                0.0,
                None,
                true,
            );
        }
        let boss_end = culled.len();
        colliders.add_circle(Vec2::new(self.boss_pos.x, self.boss_pos.z), 2.4, true);
        physics.add_cylinder_collider(self.boss_pos, 2.4, 10.5, ColliderTag::Character);

        // 7. 8 Glowing Gold Nuggets (opaque emissive — zero full-screen transparent overdraw!)
        let gold_culled_idx = culled.len();
        let gold_inst: Vec<InstanceRaw> = self
            .gold_positions
            .iter()
            .map(|(p, _)| {
                let m = Mat4::from_scale_rotation_translation(Vec3::splat(0.44), Quat::IDENTITY, *p);
                InstanceRaw::from_mat(m, [1.0, 0.88, 0.28, 1.0], 0.22, 0.92, 0.85, 0.0)
            })
            .collect();
        let b_gold = renderer.create_batch(
            "gold_nuggets",
            &build_rock(),
            &gold_inst,
            None,
            0.0,
            [0.85, 0.58, 0.08],
            false,
            false,
        );
        culled.push(CulledBatch::new(b_gold, gold_inst, 0.9, false, 0.0, Some(90.0), false, false));

        // 8. Alpha-Cutout Instanced Meadow Grass (5,200 tufts base, 1 draw call, distance-culled & density-scaled!)
        let grass_tex = load_tex("textures/grass_tuft.png");
        let mut grass_inst = Vec::with_capacity(5200);
        for i in 0..8400 {
            if grass_inst.len() >= 5200 {
                break;
            }
            let (x, z) = if i < 6600 {
                let ang = next_f() * std::f32::consts::TAU;
                let rad = next_f().sqrt() * 42.0;
                (SPAWN_POS.x + ang.cos() * rad, SPAWN_POS.y - 6.0 + ang.sin() * rad)
            } else {
                ((next_f() - 0.5) * 180.0, (next_f() - 0.5) * 180.0)
            };
            let y = height_at(x, z);
            if y < WATER_Y + 0.06 || normal_at(x, z).y < 0.78 || colliders.blocks_grass(Vec2::new(x, z), 0.45) {
                continue;
            }
            let path_d = (x - path_x(z)).abs();
            let h_scale = if path_d < 1.3 { 0.42 + next_f() * 0.25 } else { 0.80 + next_f() * 0.65 };
            let w_scale = 0.92 + next_f() * 0.70;
            let m = Mat4::from_scale_rotation_translation(
                Vec3::new(w_scale, h_scale, w_scale),
                Quat::from_rotation_y(next_f() * std::f32::consts::TAU),
                Vec3::new(x, y - 0.06, z),
            );
            let warm = next_f();
            let tint = [0.54 + warm * 0.36, 0.66 + warm * 0.24, 0.34 + warm * 0.14, 0.0];
            grass_inst.push(InstanceRaw::from_mat(m, tint, 0.78, 0.0, 0.34, 0.28));
        }
        let grass_culled_idx = culled.len();
        let b_grass = renderer.create_batch(
            "meadow_grass",
            &build_grass_card_tuft(),
            &grass_inst,
            grass_tex.as_ref(),
            0.38,
            [0.0; 3],
            false, // Grass never casts shadows!
            true,
        );
        culled.push(CulledBatch::new(b_grass, grass_inst, 1.1, false, 0.0, None, true, false));

        // 9. NEW 49-bone Rigged Wade (`wade-hero-apose.glb`) + 3 NEW 49-bone Monsters!
        let mut skinned_batches = Vec::new();
        let mut actors = Vec::new();
        let mut hero_phys = None;
        let actor_specs = [
            ("Wade", "models/wade-hero-apose.glb", 1.76, RigArchetype::HeroHumanoid, SPAWN_POS.x, SPAWN_POS.y, 0.0, 0.0),
            ("LavaGolem", "models/lava-golem-apose.glb", 4.20, RigArchetype::HeavyBrute, -28.0, 22.0, 4.5, 0.45),
            ("FrostWyvern", "models/frost-wyvern-apose.glb", 3.60, RigArchetype::WingedWyvern, -30.0, 74.0, 6.0, 0.75),
            ("SwampBrute", "models/swamp-brute-apose.glb", 2.85, RigArchetype::HeavyBrute, 18.0, 64.0, 4.0, 0.55),
        ];
        for (name, path, h, arch, ax, az, patrol_r, patrol_spd) in actor_specs {
            if let Some(mut m) = load_static_glb(path, Some(h)) {
                normalize_and_ground_model(&mut m, h);
                let rigged = auto_rig_49_bones(&m, h, arch);
                if let Some(prim) = rigged.primitives.first() {
                    let batch_idx = skinned_batches.len();
                    skinned_batches.push(renderer.create_skinned_batch(name, prim));
                    let ay = if arch == RigArchetype::WingedWyvern {
                        height_at(ax, az) + 1.8
                    } else {
                        height_at(ax, az)
                    };
                    let home = Vec3::new(ax, ay, az);
                    let cid = if name == "Wade" {
                        let id = physics.add_character(home, CharacterConfig::wade());
                        hero_phys = Some(id);
                        id
                    } else {
                        colliders.add_circle(Vec2::new(ax, az), h * 0.28, false);
                        physics.add_character(home, CharacterConfig::monster(h, h * 0.25))
                    };
                    actor_phys.push(cid);
                    actors.push(SkinnedActor {
                        name,
                        batch_idx,
                        skin: rigged.skin,
                        pos: home,
                        home,
                        yaw: 1.57,
                        clip: "idle",
                        prev_clip: "idle",
                        anim_time: 0.0,
                        prev_anim_time: 0.0,
                        clip_blend: 1.0,
                        patrol_radius: patrol_r,
                        patrol_speed: patrol_spd,
                        height: h,
                        hp: 1.0,
                        anim_tick_counter: 0,
                        mats_scratch: [Mat4::IDENTITY; 64],
                    });
                    log::info!("Rigged {name} (49 bones, clips: idle/walk/run/attack)");
                }
            }
        }
        let hero_phys = hero_phys.unwrap_or_else(|| {
            physics.add_character(self.player_pos, CharacterConfig::wade())
        });
        physics.refresh_query_pipeline();

        let shaft_init: Vec<InstanceRaw> = shaft_anchors.iter().map(|_| InstanceRaw::identity(1.0, 0.0, 0.0)).collect();
        let shafts = renderer.create_batch("shafts", &build_cone_shaft(10), &shaft_init, None, 0.0, [0.0; 3], false, true);

        for r in &tree_lod_report {
            log::info!("LOD {} => LOD0={} tris, LOD1={} tris, Impostor={} tris", r.species, r.lod0_tris, r.lod1_tris, r.impostor_tris);
        }
        log::info!(
            "P1 PhysicsWorld ready: rapier3d={}, colliders={}, characters={}, light_props={}",
            PhysicsWorld::rapier_version(),
            physics.stats.static_colliders,
            actor_phys.len(),
            light_props.len(),
        );

        WorldGpu {
            terrain,
            terrain_bg,
            water,
            culled,
            gold_culled_idx,
            grass_culled_idx,
            skinned_batches,
            actors,
            boss_batch_range: boss_start..boss_end,
            shafts,
            shaft_anchors,
            colliders,
            physics,
            hero_phys,
            actor_phys,
            light_props,
            tree_lod_report,
        }
    }

    fn cycle_time_preset(&mut self) {
        self.preset_idx = (self.preset_idx + 1) % TIME_PRESETS.len();
        self.day.set_hours(TIME_PRESETS[self.preset_idx]);
    }

    fn cycle_quality(&mut self) {
        self.quality = self.quality.next();
        self.dyn_res.scale = self.quality.base_render_scale();
        if let Some(r) = self.renderer.as_mut() {
            r.shadow_extent = self.quality.shadow_distance();
        }
        log::info!("Quality preset -> {}", self.quality.label());
    }

    fn trigger_attack(&mut self, heavy: bool) {
        if self.stamina < 0.12 {
            return;
        }
        self.attack_timer = if heavy { 0.42 } else { 0.26 };
        self.stamina = (self.stamina - if heavy { 0.24 } else { 0.10 }).max(0.0);
        let fwd = Quat::from_rotation_y(self.player_yaw) * Vec3::NEG_Z;
        self.player_pos += fwd * if heavy { 1.9 } else { 1.1 };

        if self.boss_hp > 0.0 && (self.player_pos - self.boss_pos).length() < 11.5 {
            self.boss_hp = (self.boss_hp - if heavy { 0.16 } else { 0.07 }).max(0.0);
        }
        if let Some(w) = self.world.as_mut() {
            for a in w.actors.iter_mut().skip(1) {
                if a.hp > 0.0 && (self.player_pos - a.pos).length() < 6.5 {
                    a.hp = (a.hp - if heavy { 0.35 } else { 0.18 }).max(0.0);
                }
            }
        }
    }

    fn reset_hero(&mut self) {
        let y = height_at(SPAWN_POS.x, SPAWN_POS.y);
        self.player_pos = Vec3::new(SPAWN_POS.x, y, SPAWN_POS.y);
        self.player_vel = Vec3::ZERO;
        self.player_vel_y = 0.0;
        self.land_timer = 0.0;
        if let Some(w) = self.world.as_mut() {
            w.physics.teleport_character(w.hero_phys, self.player_pos);
        }
        self.hero_hp = 1.0;
        self.stamina = 1.0;
        self.boss_hp = 1.0;
        self.locked_on = false;
    }

    fn handle_hud_touch(&mut self, pos: Vec2, w: f32, h: f32) -> bool {
        let sc = (h / 540.0).clamp(0.78, 1.85);
        // Tap FPS badge toggles performance overlay
        if (pos.x - 52.0 * sc).abs() < 42.0 * sc && (pos.y - 94.0 * sc).abs() < 16.0 * sc {
            self.show_debug = !self.show_debug;
            return true;
        }
        // Time pill next to minimap
        let map_r = 44.0 * sc;
        let map_cx = w - map_r - 12.0 * sc;
        let t_cx = map_cx - map_r - 58.0 * sc;
        let t_cy = 34.0 * sc;
        if (pos.x - t_cx).abs() < 60.0 * sc && (pos.y - t_cy).abs() < 26.0 * sc {
            self.cycle_time_preset();
            return true;
        }
        let btn_r = 25.0 * sc;
        let gap_x = 56.0 * sc;
        let gap_y = 56.0 * sc;
        let col_r = w - 34.0 * sc;
        let row_b = h - 40.0 * sc;
        // Row 1 (bot): RUN, TALK, ATK
        if (pos - Vec2::new(col_r, row_b)).length() < 34.0 * sc {
            self.trigger_attack(false);
            return true;
        }
        if (pos - Vec2::new(col_r - gap_x * 2.0, row_b)).length() < btn_r {
            // TALK / USE: collect nearest nugget within 4.5m or trigger friendly salute
            let mut picked = false;
            for (gp, collected) in &mut self.gold_positions {
                if !*collected && (*gp - self.player_pos).length() < 4.5 {
                    *collected = true;
                    self.gold_found += 1;
                    picked = true;
                }
            }
            if !picked {
                self.emote_timer = 0.9;
            }
            return true;
        }
        if (pos - Vec2::new(col_r - gap_x * 3.0, row_b)).length() < btn_r {
            self.sprint_toggle = !self.sprint_toggle;
            return true;
        }
        // Row 2 (mid): HEAVY, BLOCK, DODGE, JUMP
        if (pos - Vec2::new(col_r, row_b - gap_y)).length() < btn_r {
            self.input.jump_pressed = true;
            return true;
        }
        if (pos - Vec2::new(col_r - gap_x * 1.0, row_b - gap_y)).length() < btn_r {
            self.dodge_timer = 0.28;
            return true;
        }
        if (pos - Vec2::new(col_r - gap_x * 2.0, row_b - gap_y)).length() < btn_r {
            self.blocking = !self.blocking;
            return true;
        }
        if (pos - Vec2::new(col_r - gap_x * 3.0, row_b - gap_y)).length() < btn_r {
            self.trigger_attack(true);
            return true;
        }
        // Row 3 (top): EMOTE, EQUIP, LOCK, RESET
        if (pos - Vec2::new(col_r, row_b - gap_y * 2.0)).length() < btn_r {
            self.reset_hero();
            return true;
        }
        if (pos - Vec2::new(col_r - gap_x * 1.0, row_b - gap_y * 2.0)).length() < btn_r {
            self.locked_on = !self.locked_on;
            return true;
        }
        if (pos - Vec2::new(col_r - gap_x * 2.0, row_b - gap_y * 2.0)).length() < btn_r {
            self.equipped = !self.equipped;
            return true;
        }
        if (pos - Vec2::new(col_r - gap_x * 3.0, row_b - gap_y * 2.0)).length() < btn_r {
            self.emote_timer = 0.9;
            return true;
        }
        false
    }

    fn update_shaft_instances(
        shafts: &mut DrawBatch,
        anchors: &[(Vec3, f32, f32)],
        lighting: &LightingState,
        queue: &wgpu::Queue,
    ) {
        let dir = lighting.light_dir.normalize();
        let rot = Quat::from_rotation_arc(Vec3::Y, dir);
        let mut buf = Vec::with_capacity(anchors.len());
        for (top_pos, len, rad) in anchors {
            let base = *top_pos - dir * *len;
            let model = Mat4::from_scale_rotation_translation(Vec3::new(*rad, *len, *rad), rot, base);
            buf.push(InstanceRaw::from_mat(model, [1.0, 1.0, 1.0, 0.90], 1.0, 0.0, 0.0, 0.0));
        }
        shafts.instances.update(queue, &buf);
    }

    fn update_actors_and_cull(
        world: &mut WorldGpu,
        renderer: &Renderer,
        camera: &Camera3D,
        player_pos: Vec3,
        player_yaw: f32,
        hero_clip: &'static str,
        hero_speed: f32,
        attack_timer: f32,
        emote_timer: f32,
        equipped: bool,
        dt: f32,
        elapsed: f32,
        preset: QualityPreset,
        frame_counter: u64,
    ) -> u32 {
        let frustum = camera.frustum();
        renderer_shadow_setup_noop();

        let mut grass_drawn = 0;
        for (i, cb) in world.culled.iter_mut().enumerate() {
            let cnt = cb.update_visibility(&renderer.queue, &frustum, camera.position, player_pos, preset);
            if i == world.grass_culled_idx {
                grass_drawn = cnt;
            }
        }

        // Update 49-bone actors with smooth pose cross-fading & distance-scaled animation ticks
        for (ai, actor) in world.actors.iter_mut().enumerate() {
            let sb = &mut world.skinned_batches[actor.batch_idx];
            if ai == 0 {
                // Wade: velocity-matched stride cadence prevents foot skating at every speed!
                actor.pos = player_pos;
                actor.yaw = player_yaw;
                let desired = if attack_timer > 0.0 || emote_timer > 0.0 {
                    "attack"
                } else {
                    hero_clip
                };
                if desired != actor.clip {
                    actor.prev_clip = actor.clip;
                    actor.prev_anim_time = actor.anim_time;
                    actor.clip = desired;
                    actor.clip_blend = 0.0;
                }
                let anim_rate = match actor.clip {
                    "walk" => (hero_speed / 2.25).clamp(0.45, 1.45),
                    "run" => (hero_speed / 4.4).clamp(0.65, 1.40),
                    "attack" if emote_timer > 0.0 && attack_timer <= 0.0 => 0.62,
                    _ => 1.0,
                };
                actor.anim_time += dt * anim_rate;
                actor.prev_anim_time += dt;
                actor.clip_blend = (actor.clip_blend + dt / 0.18).min(1.0);
                sb.visible = true;
                sb.cast_shadow = true;
            } else {
                // Patrol monsters (Lava Golem, Frost Wyvern, Swamp Brute)
                let dist = (actor.pos - player_pos).length();
                sb.visible = actor.hp > 0.0 && dist < preset.view_distance() + actor.height;
                sb.cast_shadow = sb.visible && dist < preset.shadow_distance();
                if !sb.visible {
                    continue;
                }
                actor.anim_tick_counter = actor.anim_tick_counter.wrapping_add(1);
                let should_tick = if dist < 32.0 {
                    true
                } else if dist < 72.0 {
                    actor.anim_tick_counter % 4 == 0
                } else {
                    false
                };
                if should_tick {
                    let ang = elapsed * actor.patrol_speed * 0.24 + ai as f32 * 2.1;
                    let nx = actor.home.x + ang.cos() * actor.patrol_radius;
                    let nz = actor.home.z + ang.sin() * actor.patrol_radius;
                    let ny = if actor.name == "FrostWyvern" {
                        height_at(nx, nz) + 1.8 + (elapsed * 1.9).sin() * 0.55
                    } else {
                        height_at(nx, nz)
                    };
                    let move_dir = Vec3::new(nx - actor.pos.x, 0.0, nz - actor.pos.z).normalize_or(Vec3::NEG_Z);
                    actor.pos = Vec3::new(nx, ny, nz);
                    if let Some(&cid) = world.actor_phys.get(ai) {
                        world.physics.set_character_feet_pos(cid, actor.pos);
                    }
                    actor.yaw = yaw_for_neg_z_forward(move_dir);
                    let desired = if dist < 6.0 { "attack" } else { "walk" };
                    if desired != actor.clip {
                        actor.prev_clip = actor.clip;
                        actor.prev_anim_time = actor.anim_time;
                        actor.clip = desired;
                        actor.clip_blend = 0.0;
                    }
                    let step_dt = if dist < 32.0 { dt } else { dt * 4.0 };
                    actor.anim_time += step_dt * 0.85;
                    actor.prev_anim_time += step_dt * 0.85;
                    actor.clip_blend = (actor.clip_blend + step_dt / 0.22).min(1.0);
                } else if frame_counter > 2 {
                    continue;
                }
            }

            actor.skin.compute_blended_joint_matrices(
                actor.prev_clip,
                actor.prev_anim_time,
                actor.clip,
                actor.anim_time,
                actor.clip_blend,
                &mut actor.mats_scratch,
            );
            let mut bone_arr = [Mat4::IDENTITY.to_cols_array_2d(); 64];
            for (k, m) in actor.mats_scratch.iter().enumerate() {
                bone_arr[k] = m.to_cols_array_2d();
            }
            let model = Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_y(actor.yaw),
                actor.pos,
            );
            renderer.update_skinned_batch(
                sb,
                &SkinUniforms {
                    model: model.to_cols_array_2d(),
                    tint: if ai == 0 && attack_timer > 0.0 {
                        [1.18, 1.02, 0.84, 1.0]
                    } else if ai == 0 && equipped {
                        [1.04, 1.00, 0.94, 1.0]
                    } else {
                        [0.92, 0.90, 0.86, 1.0]
                    },
                    mat: [0.76, 0.04, if ai == 0 && equipped { 0.56 } else { 0.42 }, 0.0],
                    bones: bone_arr,
                },
            );
        }

        grass_drawn
    }

    fn step_and_render(&mut self) {
        let cpu_start = Instant::now();
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.001, 0.05);
        self.last_frame = now;
        let elapsed = (now - self.start_time).as_secs_f32();
        self.frame_counter += 1;

        self.fps_accum += dt;
        self.fps_frames += 1;
        if self.fps_accum >= 0.5 {
            self.fps_display = self.fps_frames as f32 / self.fps_accum;
            self.fps_accum = 0.0;
            self.fps_frames = 0;
        }
        self.dyn_res.update(dt * 1000.0, dt);

        // Fixed-timestep physics accumulator (1/60s, max 4 substeps — NO steps.max(1) so 120Hz phones run at exact 1x speed!)
        let (steps, _alpha) = self.fixed_step.accumulate(dt);
        for _ in 0..steps {
            let fdt = self.fixed_step.step_sec;
            if self.input.key_q {
                self.day.set_hours(self.day.hours - fdt * 2.2);
            }
            if self.input.key_e {
                self.day.set_hours(self.day.hours + fdt * 2.2);
            }
            self.day.tick(fdt);
            self.input.update_combined();

            let look = self.input.consume_look();
            if self.locked_on && self.boss_hp > 0.0 {
                let to_b = self.boss_pos - self.player_pos;
                self.cam_yaw = yaw_for_neg_z_forward(Vec3::new(to_b.x, 0.0, to_b.z).normalize_or(Vec3::NEG_Z));
            } else {
                self.cam_yaw -= look.x * 0.0052;
            }
            self.cam_pitch = (self.cam_pitch + look.y * 0.0040).clamp(-0.08, 0.92);

            let cam_fwd = Vec3::new(-self.cam_yaw.sin(), 0.0, -self.cam_yaw.cos());
            let cam_right = Vec3::new(self.cam_yaw.cos(), 0.0, -self.cam_yaw.sin());
            let wish_raw = cam_fwd * self.input.move_axis.y + cam_right * self.input.move_axis.x;
            let stick_mag = wish_raw.length().clamp(0.0, 1.0);
            let wish_dir = if stick_mag > 0.04 { wish_raw / stick_mag } else { Vec3::ZERO };

            let ground_y_pre = height_at(self.player_pos.x, self.player_pos.z).max(WATER_Y + 0.02);
            let grounded = (self.player_pos.y - ground_y_pre).abs() < 0.28;
            let in_water = self.player_pos.y < WATER_Y + 0.22;

            let sprinting_step = (self.input.sprint || self.sprint_toggle)
                && stick_mag > 0.15
                && !in_water
                && self.stamina > 0.04;
            if sprinting_step {
                self.stamina = (self.stamina - fdt * 0.17).max(0.0);
            } else {
                self.stamina = (self.stamina + fdt * 0.22).min(1.0);
            }

            // Original Aetheria: Twin Worlds speeds: 3.1 m/s walk, 6.7 m/s sprint, 10.5 m/s dodge
            let max_speed = if sprinting_step { 6.7 } else { 3.1 } * if in_water { 0.48 } else { 1.0 };
            let mut target_vel = wish_dir * (max_speed * stick_mag);
            if self.dodge_timer > 0.0 {
                self.dodge_timer = (self.dodge_timer - fdt).max(0.0);
                let ddir = if stick_mag > 0.05 { wish_dir } else { Quat::from_rotation_y(self.player_yaw) * Vec3::NEG_Z };
                target_vel = ddir * 10.5;
            }
            let accel = if grounded {
                if stick_mag > 0.05 { 11.0 } else { 14.0 }
            } else {
                3.2
            };
            let smoothed_vel = self.player_vel.lerp(target_vel, (accel * fdt).clamp(0.0, 1.0));
            let jump_now = self.input.consume_jump();
            if let Some(world) = self.world.as_mut() {
                let out = world.physics.move_character(world.hero_phys, smoothed_vel, jump_now, fdt);
                self.player_pos = out.pos;
                self.player_vel = Vec3::new(out.vel.x, 0.0, out.vel.z);
                self.player_vel_y = out.vel.y;
                if out.just_landed && out.impact_speed > 2.2 {
                    self.land_timer = 0.18;
                }
                if let Some((pid, _)) = out.pushed_prop {
                    if let Some(pp) = world.physics.prop_position(pid) {
                        for &(lpid, cidx, yaw) in &world.light_props {
                            if lpid == pid {
                                let m = Mat4::from_scale_rotation_translation(
                                    Vec3::ONE,
                                    Quat::from_rotation_y(yaw),
                                    Vec3::new(pp.x, pp.y - 0.05, pp.z),
                                );
                                if let Some(inst) = world.culled.get_mut(cidx).and_then(|cb| cb.all_instances.first_mut()) {
                                    *inst = InstanceRaw::from_mat(m, [1.0; 4], 0.78, 0.08, 0.30, 0.0);
                                }
                            }
                        }
                    }
                }
            } else {
                self.player_pos += target_vel * fdt;
            }

            if stick_mag > 0.06 {
                let target_yaw = yaw_for_neg_z_forward(wish_dir);
                let mut diff = (target_yaw - self.player_yaw).rem_euclid(std::f32::consts::TAU);
                if diff > std::f32::consts::PI {
                    diff -= std::f32::consts::TAU;
                }
                self.player_yaw += diff * (8.5 * fdt).min(1.0);
            }

            if self.input.consume_attack() {
                self.trigger_attack(false);
            }
            if self.attack_timer > 0.0 {
                self.attack_timer = (self.attack_timer - fdt).max(0.0);
            }
            if self.emote_timer > 0.0 {
                self.emote_timer = (self.emote_timer - fdt).max(0.0);
            }
            if self.land_timer > 0.0 {
                self.land_timer = (self.land_timer - fdt).max(0.0);
            }

            for (gp, collected) in &mut self.gold_positions {
                if !*collected && (*gp - self.player_pos).length() < 2.2 {
                    *collected = true;
                    self.gold_found += 1;
                }
            }
        }
        let hero_speed = Vec2::new(self.player_vel.x, self.player_vel.z).length();
        let sprinting = hero_speed > 4.2 && (self.input.sprint || self.sprint_toggle);
        let hero_clip = if hero_speed > 4.2 {
            "run"
        } else if hero_speed > 0.25 {
            "walk"
        } else {
            "idle"
        };

        if let Some(node) = self.scene.get_mut(self.hero_node) {
            node.transform.set_position(self.player_pos);
            node.transform.set_yaw(self.player_yaw);
        }
        self.scene.propagate_transforms();

        let dist = 5.4;
        let focus = self.player_pos + Vec3::new(0.0, 1.48, 0.0);
        let cp = self.cam_pitch.cos();
        let mut cam_pos = focus + Vec3::new(self.cam_yaw.sin() * cp * dist, self.cam_pitch.sin() * dist + 0.65, self.cam_yaw.cos() * cp * dist);
        let min_cam_y = height_at(cam_pos.x, cam_pos.z) + 0.85;
        if cam_pos.y < min_cam_y {
            cam_pos.y = min_cam_y;
        }
        self.camera.position = cam_pos;
        self.camera.target = focus;

        let lighting = self.day.sample();
        let (Some(renderer), Some(world)) = (self.renderer.as_mut(), self.world.as_mut()) else {
            return;
        };
        let (w, h) = renderer.size;
        self.camera.aspect = w as f32 / h.max(1) as f32;
        renderer.shadow_extent = self.quality.shadow_distance();

        // Update bobbing gold nuggets source array
        for (i, (p, taken)) in self.gold_positions.iter().enumerate() {
            let s = if *taken { 0.0 } else { 0.44 };
            let bob = (elapsed * 2.6 + i as f32).sin() * 0.16;
            let m = Mat4::from_scale_rotation_translation(Vec3::splat(s), Quat::from_rotation_y(elapsed * 1.8 + i as f32), Vec3::new(p.x, p.y + bob, p.z));
            world.culled[world.gold_culled_idx].all_instances[i] = InstanceRaw::from_mat(m, [1.0, 0.88, 0.28, 1.0], 0.22, 0.92, 0.85, 0.0);
        }

        // Frustum + LOD + shadow culling + distance-scaled 49-bone animation
        self.grass_drawn = Self::update_actors_and_cull(
            world,
            renderer,
            &self.camera,
            self.player_pos,
            self.player_yaw,
            hero_clip,
            hero_speed,
            self.attack_timer,
            self.emote_timer,
            self.equipped,
            dt,
            elapsed,
            self.quality,
            self.frame_counter,
        );
        Self::update_shaft_instances(&mut world.shafts, &world.shaft_anchors, &lighting, &renderer.queue);

        renderer.crush_zones = [
            GrassCrushZone::new(self.player_pos, 1.05),
            GrassCrushZone::new(Vec3::new(4.6, height_at(4.6, 47.0), 47.0), 1.65),
            GrassCrushZone::new(Vec3::new(-5.4, height_at(-5.4, 48.2), 48.2), 0.95),
            GrassCrushZone::new(self.boss_pos, 3.8),
        ];

        let mut hud = HudBuilder::new(w as f32, h as f32);
        hud.build_full_hud(
            &self.input,
            &lighting,
            &HudSnapshot {
                player_xz: Vec2::new(self.player_pos.x, self.player_pos.z),
                player_yaw: self.player_yaw,
                cam_yaw: self.cam_yaw,
                boss_hp: self.boss_hp,
                hero_hp: self.hero_hp,
                stamina: self.stamina,
                gold_found: self.gold_found,
                gold_total: self.gold_positions.len() as u32,
                locked_on: self.locked_on,
                sprinting,
                blocking: self.blocking,
                equipped: self.equipped,
                emote_active: self.emote_timer > 0.0,
                attack_flash: self.attack_timer,
                fps: self.fps_display,
            },
        );
        if self.show_debug {
            let st = renderer.last_stats;
            let ps = world.physics.stats;
            hud.build_debug_overlay(&DebugOverlay {
                preset_label: self.quality.label(),
                fps: self.fps_display,
                cpu_ms: self.cpu_ms,
                gpu_ms: st.gpu_ms,
                main_draw_calls: st.main_draw_calls,
                shadow_draw_calls: st.shadow_draw_calls,
                hud_draw_calls: st.hud_draw_calls,
                total_draw_calls: st.total_draw_calls,
                visible_triangles: st.visible_triangles,
                grass_instances: self.grass_drawn,
                render_scale: self.dyn_res.scale,
                physics_ms: ps.step_ms,
                active_bodies: ps.active_bodies,
                sleeping_bodies: ps.sleeping_bodies,
                colliders_on: self.show_colliders,
            });
        }
        renderer.upload_hud(&hud.vertices);
        if self.show_colliders {
            let lines = world.physics.build_debug_lines(self.player_pos, 58.0);
            renderer.upload_debug_lines(&lines);
        } else {
            renderer.upload_debug_lines(&[]);
        }

        let refs: Vec<&DrawBatch> = world.culled.iter().map(|c| &c.batch).collect();
        if let Err(err) = renderer.render_frame(
            &self.camera,
            &lighting,
            focus,
            elapsed,
            &world.terrain,
            &world.terrain_bg,
            &world.skinned_batches,
            &refs,
            &world.water,
            &world.shafts,
        ) {
            log::warn!("render_frame warning: {err}");
        }
        self.cpu_ms = cpu_start.elapsed().as_secs_f32() * 1000.0;
    }
}

#[inline]
fn renderer_shadow_setup_noop() {}

impl ApplicationHandler for AetheriaEngineApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let attrs = Window::default_attributes().with_title("Aetheria Engine (Rust + wgpu)");
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                log::error!("Failed to create window: {e}");
                return;
            }
        };
        if let Some(renderer) = self.renderer.as_mut() {
            if let Err(e) = renderer.replace_surface(window.clone()) {
                log::error!("Failed to replace surface: {e}");
            }
        } else {
            match Renderer::new(window.clone()) {
                Ok(mut renderer) => {
                    renderer.shadow_extent = self.quality.shadow_distance();
                    let world = self.build_world(&renderer);
                    self.world = Some(world);
                    self.renderer = Some(renderer);
                }
                Err(e) => {
                    log::error!("Failed to initialize wgpu Renderer: {e}");
                    return;
                }
            }
        }
        self.window = Some(window);
        self.last_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(sz) => {
                if let Some(r) = self.renderer.as_mut() {
                    r.resize(sz.width, sz.height);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::KeyW | KeyCode::ArrowUp => self.input.key_w = pressed,
                        KeyCode::KeyS | KeyCode::ArrowDown => self.input.key_s = pressed,
                        KeyCode::KeyA | KeyCode::ArrowLeft => self.input.key_a = pressed,
                        KeyCode::KeyD | KeyCode::ArrowRight => self.input.key_d = pressed,
                        KeyCode::KeyQ => self.input.key_q = pressed,
                        KeyCode::KeyE => self.input.key_e = pressed,
                        KeyCode::ShiftLeft | KeyCode::ShiftRight => self.input.key_shift = pressed,
                        KeyCode::Space if pressed => self.input.jump_pressed = true,
                        KeyCode::KeyF if pressed => self.trigger_attack(false),
                        KeyCode::KeyG if pressed => self.trigger_attack(true),
                        KeyCode::KeyL if pressed => self.locked_on = !self.locked_on,
                        KeyCode::KeyR if pressed => self.reset_hero(),
                        KeyCode::KeyT if pressed => self.cycle_time_preset(),
                        KeyCode::F3 if pressed => self.show_debug = !self.show_debug,
                        KeyCode::F4 if pressed => self.cycle_quality(),
                        KeyCode::F5 if pressed => self.show_colliders = !self.show_colliders,
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                self.mouse_dragging = state == ElementState::Pressed;
                if !self.mouse_dragging {
                    self.last_mouse_pos = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.mouse_dragging {
                    let cur = Vec2::new(position.x as f32, position.y as f32);
                    if let Some(prev) = self.last_mouse_pos {
                        self.input.look_delta += cur - prev;
                    }
                    self.last_mouse_pos = Some(cur);
                }
            }
            WindowEvent::Touch(touch) => {
                let sz = self.renderer.as_ref().map(|r| Vec2::new(r.size.0 as f32, r.size.1 as f32)).unwrap_or(Vec2::new(1280.0, 720.0));
                let pos = Vec2::new(touch.location.x as f32, touch.location.y as f32);
                match touch.phase {
                    TouchPhase::Started => {
                        if !self.handle_hud_touch(pos, sz.x, sz.y) {
                            let _ = self.input.on_touch_start(touch.id, pos, sz);
                        }
                    }
                    TouchPhase::Moved => self.input.on_touch_move(touch.id, pos),
                    TouchPhase::Ended | TouchPhase::Cancelled => self.input.on_touch_end(touch.id),
                }
            }
            WindowEvent::RedrawRequested => self.step_and_render(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

pub fn run_event_loop(event_loop: EventLoop<()>) {
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = AetheriaEngineApp::default();
    if let Err(e) = event_loop.run_app(&mut app) {
        log::error!("Event loop error: {e}");
    }
}

#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(app: android_activity::AndroidApp) {
    use winit::platform::android::EventLoopBuilderExtAndroid;
    let _ = ANDROID_APP.set(app.clone());
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("AetheriaEngine"),
    );
    log::info!("Starting Aetheria-Engine on Android (Rust + wgpu NativeActivity)");
    let event_loop = EventLoop::builder().with_android_app(app).build().expect("Failed to create Android EventLoop");
    run_event_loop(event_loop);
}

#[cfg(not(target_os = "android"))]
pub fn capture_proof_pack(out_dir: &str) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir failed: {e}"))?;
    let t0 = Instant::now();
    let mut renderer = Renderer::new_headless(1280, 580).map_err(|e| format!("headless init: {e}"))?;
    let mut app = AetheriaEngineApp::default();
    renderer.shadow_extent = app.quality.shadow_distance();
    let world = app.build_world(&renderer);
    let load_ms = t0.elapsed().as_millis();
    for r in &world.tree_lod_report {
        println!("LOD {} lod0={} lod1={} imp={}", r.species, r.lod0_tris, r.lod1_tris, r.impostor_tris);
    }
    app.world = Some(world);

    let capture_one = |app: &mut AetheriaEngineApp,
                       renderer: &mut Renderer,
                       cam_pos: Vec3,
                       cam_target: Vec3,
                       elapsed: f32,
                       hero_clip: &'static str,
                       filename: &str,
                       with_hud: bool,
                       with_overlay: bool|
     -> Result<aetheria_render::RenderStats, String> {
        let lighting = app.day.sample();
        app.camera.position = cam_pos;
        app.camera.target = cam_target;
        app.camera.aspect = renderer.size.0 as f32 / renderer.size.1.max(1) as f32;
        let cpu0 = Instant::now();
        let world = app.world.as_mut().unwrap();
        let grass_drawn = AetheriaEngineApp::update_actors_and_cull(
            world,
            renderer,
            &app.camera,
            app.player_pos,
            app.player_yaw,
            hero_clip,
            if hero_clip == "walk" { 3.1 } else { 0.0 },
            app.attack_timer,
            app.emote_timer,
            app.equipped,
            0.22,
            elapsed,
            app.quality,
            1,
        );
        AetheriaEngineApp::update_shaft_instances(&mut world.shafts, &world.shaft_anchors, &lighting, &renderer.queue);
        renderer.crush_zones = [
            GrassCrushZone::new(app.player_pos, 1.05),
            GrassCrushZone::new(Vec3::new(4.6, height_at(4.6, 47.0), 47.0), 1.65),
            GrassCrushZone::new(Vec3::new(-5.4, height_at(-5.4, 48.2), 48.2), 0.95),
            GrassCrushZone::new(app.boss_pos, 3.8),
        ];
        let cpu_ms = cpu0.elapsed().as_secs_f32() * 1000.0;

        if with_hud {
            let mut hud = HudBuilder::new(renderer.size.0 as f32, renderer.size.1 as f32);
            hud.build_full_hud(
                &app.input,
                &lighting,
                &HudSnapshot {
                    player_xz: Vec2::new(app.player_pos.x, app.player_pos.z),
                    player_yaw: app.player_yaw,
                    cam_yaw: app.cam_yaw,
                    boss_hp: app.boss_hp,
                    hero_hp: app.hero_hp,
                    stamina: app.stamina,
                    gold_found: app.gold_found,
                    gold_total: app.gold_positions.len() as u32,
                    locked_on: app.locked_on,
                    sprinting: app.sprint_toggle,
                    blocking: app.blocking,
                    equipped: app.equipped,
                    emote_active: app.emote_timer > 0.0,
                    attack_flash: app.attack_timer,
                    fps: 0.0,
                },
            );
            if with_overlay {
                let st = renderer.last_stats;
                let ps = world.physics.stats;
                hud.build_debug_overlay(&DebugOverlay {
                    preset_label: app.quality.label(),
                    fps: 0.0,
                    cpu_ms,
                    gpu_ms: st.gpu_ms,
                    main_draw_calls: st.main_draw_calls,
                    shadow_draw_calls: st.shadow_draw_calls,
                    hud_draw_calls: st.hud_draw_calls,
                    total_draw_calls: st.total_draw_calls,
                    visible_triangles: st.visible_triangles,
                    grass_instances: grass_drawn,
                    render_scale: app.dyn_res.scale,
                    physics_ms: ps.step_ms,
                    active_bodies: ps.active_bodies,
                    sleeping_bodies: ps.sleeping_bodies,
                    colliders_on: app.show_colliders,
                });
            }
            renderer.upload_hud(&hud.vertices);
        } else {
            renderer.upload_hud(&[]);
        }
        if app.show_colliders {
            let lines = world.physics.build_debug_lines(app.player_pos, 58.0);
            renderer.upload_debug_lines(&lines);
        } else {
            renderer.upload_debug_lines(&[]);
        }

        let refs: Vec<&DrawBatch> = world.culled.iter().map(|c| &c.batch).collect();
        let (rgba, stats) = renderer
            .render_to_rgba(
                &app.camera,
                &lighting,
                cam_target,
                elapsed,
                &world.terrain,
                &world.terrain_bg,
                &world.skinned_batches,
                &refs,
                &world.water,
                &world.shafts,
            )
            .map_err(|e| format!("render_to_rgba {filename}: {e}"))?;

        app.grass_drawn = grass_drawn;
        image::save_buffer(&format!("{out_dir}/{filename}"), &rgba, renderer.size.0, renderer.size.1, image::ColorType::Rgba8)
            .map_err(|e| format!("save {filename}: {e}"))?;
        Ok(stats)
    };

    // Warm-up pass so overlay screenshot displays real previous-frame stats!
    app.day.set_hours(17.6833);
    app.cam_yaw = 1.57;
    app.player_yaw = 1.57;
    let focus = app.player_pos + Vec3::new(0.0, 1.48, 0.0);
    let cp = 0.16_f32.cos();
    let cam_ref = focus + Vec3::new(1.57_f32.sin() * cp * 5.4, 0.16_f32.sin() * 5.4 + 0.65, 1.57_f32.cos() * cp * 5.4);
    let stats = capture_one(&mut app, &mut renderer, cam_ref, focus, 2.0, "idle", "01_reference_1741.png", true, false)?;
    let _ = capture_one(&mut app, &mut renderer, cam_ref, focus, 2.1, "idle", "01_reference_overlay.png", true, true)?;
    let ps_snap = app.world.as_ref().unwrap().physics.stats;
    println!(
        "STATS load_ms={load_ms} main_dc={} shadow_dc={} hud_dc={} total_dc={} visible_tris={} shadow_casters={} grass_drawn={} render_scale={:.2} phys_ms={:.3} active_bodies={} sleeping_bodies={} static_colliders={}",
        stats.main_draw_calls, stats.shadow_draw_calls, stats.hud_draw_calls, stats.total_draw_calls,
        stats.visible_triangles, stats.shadow_casters, app.grass_drawn, app.dyn_res.scale,
        ps_snap.step_ms, ps_snap.active_bodies, ps_snap.sleeping_bodies, ps_snap.static_colliders
    );

    // P1 proof shot: Debug collider wireframe ON (capsules, boxes, cylinders, contacts) + F3 overlay!
    app.show_colliders = true;
    let _ = capture_one(&mut app, &mut renderer, cam_ref + Vec3::new(2.0, 1.2, 2.5), focus, 2.2, "idle", "01_p1_colliders_debug.png", true, true)?;
    let dbg_dc = renderer.last_stats.total_draw_calls;
    println!("DEBUG_COLLIDERS_ON total_dc={dbg_dc} main_dc={}", renderer.last_stats.main_draw_calls);

    // P1 proof sequence: real fixed-timestep move_character walkthrough (meadow -> path -> crate push -> cabin wall slide -> jump + land!)
    let seq_dir = format!("{out_dir}/p1_seq");
    std::fs::create_dir_all(&seq_dir).map_err(|e| format!("mkdir p1_seq: {e}"))?;
    let mut seq_idx = 0usize;
    let mut step_and_save = |app: &mut AetheriaEngineApp,
                             renderer: &mut Renderer,
                             vel: Vec3,
                             jump: bool,
                             ticks: usize,
                             label: &str|
     -> Result<(), String> {
        for ti in 0..ticks {
            let out = {
                let w = app.world.as_mut().unwrap();
                let o = w.physics.move_character(w.hero_phys, vel, jump && ti == 0, 1.0 / 60.0);
                if let Some((pid, _)) = o.pushed_prop {
                    if let Some(pp) = w.physics.prop_position(pid) {
                        for &(lpid, cidx, yaw) in &w.light_props {
                            if lpid == pid {
                                let m = Mat4::from_scale_rotation_translation(
                                    Vec3::ONE,
                                    Quat::from_rotation_y(yaw),
                                    Vec3::new(pp.x, pp.y - 0.05, pp.z),
                                );
                                if let Some(inst) = w.culled.get_mut(cidx).and_then(|cb| cb.all_instances.first_mut()) {
                                    *inst = InstanceRaw::from_mat(m, [1.0; 4], 0.78, 0.08, 0.30, 0.0);
                                }
                            }
                        }
                    }
                }
                o
            };
            app.player_pos = out.pos;
            if vel.length_squared() > 0.04 {
                app.player_yaw = yaw_for_neg_z_forward(vel.normalize());
            }
            if ti % 10 == 0 || o_landed(out) {
                let clip = if !out.grounded {
                    "run"
                } else if vel.length() > 4.2 {
                    "run"
                } else if vel.length() > 0.25 {
                    "walk"
                } else {
                    "idle"
                };
                let f = app.player_pos + Vec3::new(0.0, 1.35, 0.0);
                let c = f + Vec3::new(4.2, 2.2, 5.4);
                let fname = format!("p1_seq/frame_{seq_idx:03}.png");
                let _ = capture_one(app, renderer, c, f, 2.5 + seq_idx as f32 * 0.14, clip, &fname, true, true)?;
                if ti % 20 == 0 || o_landed(out) {
                    println!("P1 [{label}] frame={seq_idx} pos=({:.2},{:.2},{:.2}) grounded={} wall={} landed={} phys_ms={:.3}",
                        out.pos.x, out.pos.y, out.pos.z, out.grounded, out.wall_hit, out.just_landed,
                        app.world.as_ref().unwrap().physics.stats.step_ms);
                }
                seq_idx += 1;
            }
        }
        Ok(())
    };
    fn o_landed(o: aetheria_physics::CharacterMoveOutput) -> bool {
        o.just_landed
    }
    // 1. Walk meadow -> path toward light crate (-3.2, 48.8)
    step_and_save(&mut app, &mut renderer, Vec3::new(-3.1, 0.0, 0.0), false, 45, "walk_path")?;
    // 2. Walk into crate & push it forward
    step_and_save(&mut app, &mut renderer, Vec3::new(-2.8, 0.0, -2.0), false, 50, "push_crate")?;
    // 3. Walk diagonally into cabin wall (wall slide!)
    step_and_save(&mut app, &mut renderer, Vec3::new(-4.8, 0.0, -2.4), false, 60, "wall_slide")?;
    // 4. Jump with gravity -9.8 & detect landing
    step_and_save(&mut app, &mut renderer, Vec3::new(2.0, 0.0, 1.5), true, 75, "jump_land")?;
    println!("P1_SEQ_DONE frames={seq_idx}");
    app.show_colliders = false;

    // 2. New 49-bone Wade close-up in walk pose
    let wade_p = app.player_pos;
    capture_one(&mut app, &mut renderer, wade_p + Vec3::new(-2.4, 1.35, 1.9), wade_p + Vec3::new(0.0, 1.0, 0.0), 2.8, "walk", "02_new_wade_49bone.png", false, false)?;

    // 3. All 3 new 49-bone monsters close-ups (unobstructed front 3/4 views using actor home + fixed idle time!)
    if let Some(w) = app.world.as_mut() {
        for a in w.actors.iter_mut().skip(1) {
            a.patrol_radius = 0.0;
            a.pos = a.home;
            a.yaw = 1.57;
        }
    }
    let monster_shots = [
        (1, 6.2_f32, 2.5_f32, 2.1_f32, "03_lava_golem_49bone.png"),
        (2, 6.6_f32, 2.0_f32, 1.8_f32, "04_frost_wyvern_49bone.png"),
        (3, 4.9_f32, 1.8_f32, 1.5_f32, "05_swamp_brute_49bone.png"),
    ];
    for (idx, dist, cam_h, tgt_h, fname) in monster_shots {
        if let Some(a) = app.world.as_ref().and_then(|w| w.actors.get(idx)) {
            let p = a.home;
            let fwd = Quat::from_rotation_y(a.yaw) * Vec3::NEG_Z;
            let right = Quat::from_rotation_y(a.yaw) * Vec3::X;
            let cam_p = p + fwd * dist + right * (dist * 0.25) + Vec3::new(0.0, cam_h, 0.0);
            capture_one(&mut app, &mut renderer, cam_p, p + Vec3::new(0.0, tgt_h, 0.0), 3.6, "idle", fname, false, false)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hero_yaw_aligns_neg_z_forward_with_movement() {
        let dirs = [Vec3::NEG_Z, Vec3::Z, Vec3::X, Vec3::NEG_X, Vec3::new(0.6, 0.0, -0.8).normalize()];
        for d in dirs {
            let yaw = yaw_for_neg_z_forward(d);
            let facing = Quat::from_rotation_y(yaw) * Vec3::NEG_Z;
            assert!(facing.dot(d) > 0.9999);
        }
    }
}
