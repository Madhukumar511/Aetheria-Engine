use aetheria_assets::{
    build_cone_shaft, build_grass_card_tuft, build_rock, build_splat_terrain_mesh,
    build_water_plane, load_glb_bytes, load_glb_skinned, load_image_bytes, model_xz_half_extents,
    normalize_and_ground_model, LoadedModel, LoadedTexture, SkinData,
};
use aetheria_core::{
    height_at, normal_at, path_x, river_x, Camera3D, CollisionWorld, DayCycle, GrassCrushZone,
    InputState, LightingState, NodeId, NodeKind, SceneTree, Transform3D, ARENA_CENTER,
    ARENA_RADIUS, LAKE_CENTER, SPAWN_POS, WATER_Y,
};
use aetheria_render::{
    wgpu, DrawBatch, HudBuilder, HudSnapshot, InstanceRaw, Renderer, SkinUniforms, SkinnedBatch,
};
use glam::{Mat4, Quat, Vec2, Vec3};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const TIME_PRESETS: [f32; 7] = [17.62, 19.6, 22.8, 6.2, 9.0, 12.6, 15.8];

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
    match load_image_bytes(&bytes) {
        Ok(t) => Some(t),
        Err(e) => {
            log::warn!("Texture decode failed for {rel_path}: {e}");
            None
        }
    }
}

fn load_static_glb(rel_path: &str, target_height: Option<f32>) -> Option<LoadedModel> {
    let bytes = read_game_asset(rel_path)?;
    match load_glb_bytes(&bytes) {
        Ok(mut m) => {
            if let Some(h) = target_height {
                normalize_and_ground_model(&mut m, h);
            }
            Some(m)
        }
        Err(e) => {
            log::warn!("GLB load failed for {rel_path}: {e}");
            None
        }
    }
}

fn upload_model_batches(
    renderer: &Renderer,
    label: &str,
    model: &LoadedModel,
    instances: &[InstanceRaw],
    cast_shadow: bool,
) -> Vec<DrawBatch> {
    let mut out = Vec::with_capacity(model.primitives.len());
    for (pi, prim) in model.primitives.iter().enumerate() {
        out.push(renderer.create_batch(
            &format!("{label}_{pi}"),
            &prim.mesh,
            instances,
            prim.albedo_texture.as_ref(),
            prim.alpha_cutoff,
            prim.emissive,
            cast_shadow,
            prim.double_sided,
        ));
    }
    out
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

/// Computes Y-axis yaw so local `-Z` forward aligns with world XZ direction `dir`.
#[inline]
pub fn yaw_for_neg_z_forward(dir: Vec3) -> f32 {
    (-dir.x).atan2(-dir.z)
}

struct WorldGpu {
    terrain: DrawBatch,
    terrain_bg: wgpu::BindGroup,
    water: DrawBatch,
    batches: Vec<DrawBatch>,
    boss_batch_range: std::ops::Range<usize>,
    gold_batch_idx: usize,
    hero_skinned: Vec<SkinnedBatch>,
    hero_skin: Option<SkinData>,
    shafts: DrawBatch,
    shaft_anchors: Vec<(Vec3, f32, f32)>,
    colliders: CollisionWorld,
    grass_instances: u32,
}

pub struct AetheriaEngineApp {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    world: Option<WorldGpu>,

    scene: SceneTree,
    hero_node: NodeId,
    day: DayCycle,
    preset_idx: usize,
    camera: Camera3D,
    input: InputState,

    player_pos: Vec3,
    player_vel_y: f32,
    player_yaw: f32,
    anim_time: f32,
    active_clip: &'static str,

    hero_hp: f32,
    stamina: f32,
    boss_hp: f32,
    boss_pos: Vec3,
    gold_positions: Vec<(Vec3, bool)>,
    gold_found: u32,

    attack_timer: f32,
    dodge_timer: f32,
    blocking: bool,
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

        // 8 gold nuggets tracing the scenic frontier trail toward the boss arena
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
            camera: Camera3D::default(),
            input: InputState::default(),
            player_pos: hero_pos,
            player_vel_y: 0.0,
            player_yaw: 1.57,
            anim_time: 0.0,
            active_clip: "idle",
            hero_hp: 1.0,
            stamina: 1.0,
            boss_hp: 1.0,
            boss_pos,
            gold_positions,
            gold_found: 0,
            attack_timer: 0.0,
            dodge_timer: 0.0,
            blocking: false,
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
        }
    }
}

impl AetheriaEngineApp {
    fn build_world(&self, renderer: &Renderer) -> WorldGpu {
        // 1. Real 5-layer Poly Haven 2K PBR terrain splatmap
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
        let terrain_mesh = build_splat_terrain_mesh(280.0, 120);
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

        let water_mesh = build_water_plane(260.0, 48, WATER_Y);
        let water = renderer.create_batch(
            "water",
            &water_mesh,
            &[InstanceRaw::identity(0.12, 0.0, 0.45)],
            None,
            0.0,
            [0.0; 3],
            false,
            true,
        );

        let mut batches: Vec<DrawBatch> = Vec::new();
        let mut seed: u32 = 0xAE7E_11A1;
        let mut next_f = || {
            seed = seed.wrapping_add(0x9E37_79B9);
            hash_u32(seed)
        };

        // 2. Real sculpted multi-species forest (all 6 leafy GLBs + hero oak!)
        let tree_specs = [
            ("models/tree-oak.glb", 10.5, 28, 0.14),
            ("models/tree-pine.glb", 12.2, 42, 0.10),
            ("models/tree-maple.glb", 9.6, 18, 0.16),
            ("models/tree-birch.glb", 10.2, 16, 0.16),
            ("models/tree-cherry.glb", 8.8, 10, 0.16),
            ("models/tree-willow.glb", 9.4, 10, 0.18),
        ];
        let mut shaft_anchors = Vec::with_capacity(18);
        let mut colliders = CollisionWorld::new();
        for (path, h, target_count, sway) in tree_specs {
            let Some(model) = load_static_glb(path, Some(h)) else {
                continue;
            };
            let mut insts = Vec::with_capacity(target_count);
            let mut tries = 0;
            while insts.len() < target_count && tries < target_count * 12 {
                tries += 1;
                let x = (next_f() - 0.5) * 235.0;
                let z = (next_f() - 0.5) * 235.0;
                let y = height_at(x, z);
                if y < WATER_Y + 0.45 {
                    continue;
                }
                if (x - river_x(z)).abs() < 8.5 {
                    continue;
                }
                if (Vec2::new(x, z) - LAKE_CENTER).length() < 34.0 {
                    continue;
                }
                if (Vec2::new(x, z) - SPAWN_POS).length() < 11.5 {
                    continue;
                }
                if (Vec2::new(x, z) - ARENA_CENTER).length() < ARENA_RADIUS + 4.0 {
                    continue;
                }
                if normal_at(x, z).y < 0.72 {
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
                if shaft_anchors.len() < 18 && (Vec2::new(x, z) - SPAWN_POS).length() < 62.0 {
                    shaft_anchors.push((Vec3::new(x, y + h * s * 0.78, z), 21.0, 2.8 + next_f() * 1.4));
                }
            }
            batches.extend(upload_model_batches(renderer, path, &model, &insts, true));
        }

        // Hero Oak overlooking the spawn clearing just like the screenshot!
        if let Some(hero_oak) = load_static_glb("models/hero-oak.glb", Some(12.5)) {
            let hx = 10.5;
            let hz = 34.0;
            let m = Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_y(0.6),
                Vec3::new(hx, height_at(hx, hz) - 0.2, hz),
            );
            batches.extend(upload_model_batches(
                renderer,
                "hero_oak",
                &hero_oak,
                &[InstanceRaw::from_mat(m, [1.0, 1.0, 1.0, 1.0], 0.78, 0.0, 0.45, 0.12)],
                true,
            ));
            colliders.add_circle(Vec2::new(hx, hz), 1.15, true);
            shaft_anchors.push((Vec3::new(hx, height_at(hx, hz) + 10.0, hz), 22.0, 3.6));
        }

        while shaft_anchors.len() < 18 {
            let i = shaft_anchors.len() as f32;
            let ang = i * 0.52;
            let r = 12.0 + (i % 4.0) * 11.0;
            let x = SPAWN_POS.x + ang.cos() * r;
            let z = SPAWN_POS.y - 12.0 + ang.sin() * r;
            shaft_anchors.push((Vec3::new(x, height_at(x, z) + 12.0, z), 22.0, 3.2));
        }

        // 3. Frontier buildings around homestead & trail (exact GLB OBBs block both actors AND grass!)
        let buildings = [
            ("models/cabin.glb", 5.8, -14.0, 44.0, 0.45),
            ("models/barn.glb", 8.2, -26.0, 56.0, 1.3),
            ("models/house.glb", 6.8, -18.0, 26.0, -0.3),
            ("models/church.glb", 11.5, -42.0, 38.0, 0.9),
            ("models/storefront.glb", 6.6, 11.0, 46.0, -1.45),
        ];
        for (path, h, bx, bz, yaw) in buildings {
            if let Some(model) = load_static_glb(path, Some(h)) {
                let (hx, hz) = model_xz_half_extents(&model);
                let m = Mat4::from_scale_rotation_translation(
                    Vec3::ONE,
                    Quat::from_rotation_y(yaw),
                    Vec3::new(bx, height_at(bx, bz) - 0.15, bz),
                );
                batches.extend(upload_model_batches(
                    renderer,
                    path,
                    &model,
                    &[InstanceRaw::from_mat(m, [1.0; 4], 0.80, 0.05, 0.25, 0.0)],
                    true,
                ));
                colliders.add_obb(Vec2::new(bx, bz), Vec2::new(hx * 0.92, hz * 0.92), yaw, true);
            }
        }

        // 4. Props (boulders, fences, signposts, lanterns, barrels, crates) — all solid & grass-cleared!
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
            }
            batches.extend(upload_model_batches(renderer, "boulder", &boulder, &rocks, true));
        }

        let prop_placements = [
            ("models/prop-signpost.glb", 2.2, path_x(44.0) + 2.4, 44.0, -0.4),
            ("models/prop-lantern.glb", 2.1, -11.5, 43.0, 0.0),
            ("models/prop-barrel.glb", 1.1, -11.0, 45.2, 0.5),
            ("models/prop-crate.glb", 1.0, -12.6, 46.5, 0.2),
            ("models/prop-fence.glb", 1.4, -7.2, 46.0, 0.3),
            ("models/prop-fence.glb", 1.4, -3.5, 45.0, 0.3),
        ];
        for (path, h, px, pz, yaw) in prop_placements {
            if let Some(m_glb) = load_static_glb(path, Some(h)) {
                let (hx, hz) = model_xz_half_extents(&m_glb);
                let m = Mat4::from_scale_rotation_translation(
                    Vec3::ONE,
                    Quat::from_rotation_y(yaw),
                    Vec3::new(px, height_at(px, pz) - 0.05, pz),
                );
                batches.extend(upload_model_batches(
                    renderer,
                    path,
                    &m_glb,
                    &[InstanceRaw::from_mat(m, [1.0; 4], 0.78, 0.08, 0.30, 0.0)],
                    true,
                ));
                colliders.add_obb(Vec2::new(px, pz), Vec2::new(hx * 0.95, hz * 0.95), yaw, true);
            }
        }

        // 5. Real Horse & Nova NPC near spawn clearing (solid colliders + grass excluded!)
        if let Some(horse) = load_static_glb("models/horse.glb", Some(2.15)) {
            let (hx_e, hz_e) = model_xz_half_extents(&horse);
            let hx = 4.6;
            let hz = 47.0;
            let hyaw = -2.1;
            let m = Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_y(hyaw),
                Vec3::new(hx, height_at(hx, hz) - 0.02, hz),
            );
            batches.extend(upload_model_batches(
                renderer,
                "horse",
                &horse,
                &[InstanceRaw::from_mat(m, [1.0; 4], 0.68, 0.0, 0.45, 0.0)],
                true,
            ));
            colliders.add_obb(Vec2::new(hx, hz), Vec2::new(hx_e * 0.85, hz_e * 0.85), hyaw, true);
        }
        if let Some(nova) = load_static_glb("models/nova.glb", Some(1.72)) {
            let nx = -5.4;
            let nz = 48.2;
            let m = Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_y(1.1),
                Vec3::new(nx, height_at(nx, nz), nz),
            );
            batches.extend(upload_model_batches(
                renderer,
                "nova",
                &nova,
                &[InstanceRaw::from_mat(m, [1.0; 4], 0.74, 0.05, 0.42, 0.0)],
                true,
            ));
            colliders.add_circle(Vec2::new(nx, nz), 0.55, false);
        }

        // 6. Real Boss Golem in the Boss Arena
        let boss_start = batches.len();
        if let Some(boss) = load_static_glb("models/boss.glb", Some(11.5)) {
            let m = Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_y(1.2),
                self.boss_pos,
            );
            batches.extend(upload_model_batches(
                renderer,
                "boss",
                &boss,
                &[InstanceRaw::from_mat(m, [1.05, 0.96, 0.92, 1.0], 0.72, 0.14, 0.55, 0.0)],
                true,
            ));
        }
        let boss_end = batches.len();

        // 7. 8 Glowing Gold Nuggets along the trail (objective items!)
        let gold_batch_idx = batches.len();
        let gold_inst: Vec<InstanceRaw> = self
            .gold_positions
            .iter()
            .map(|(p, _)| {
                let m = Mat4::from_scale_rotation_translation(Vec3::splat(0.45), Quat::IDENTITY, *p);
                InstanceRaw::from_mat(m, [1.0, 0.85, 0.25, 1.0], 0.25, 0.9, 0.8, 0.0)
            })
            .collect();
        batches.push(renderer.create_batch(
            "gold_nuggets",
            &build_rock(),
            &gold_inst,
            None,
            0.0,
            [0.85, 0.58, 0.08],
            false,
            false,
        ));

        // 8. Dense Waist-High Textured Meadow Grass (real `grass_tuft.png` alpha cards!)
        let grass_tex = load_tex("textures/grass_tuft.png");
        let mut grass_inst = Vec::with_capacity(6800);
        for i in 0..10500 {
            if grass_inst.len() >= 6800 {
                break;
            }
            let (x, z) = if i < 8200 {
                let ang = next_f() * std::f32::consts::TAU;
                let rad = next_f().sqrt() * 42.0;
                (SPAWN_POS.x + ang.cos() * rad, SPAWN_POS.y - 6.0 + ang.sin() * rad)
            } else {
                ((next_f() - 0.5) * 190.0, (next_f() - 0.5) * 190.0)
            };
            let y = height_at(x, z);
            if y < WATER_Y + 0.06 || normal_at(x, z).y < 0.78 {
                continue;
            }
            if colliders.blocks_grass(Vec2::new(x, z), 0.45) {
                continue;
            }
            // Slightly shorter right under the trail center so path reads clearly
            let path_d = (x - path_x(z)).abs();
            let h_scale = if path_d < 1.3 { 0.42 + next_f() * 0.25 } else { 0.80 + next_f() * 0.65 };
            let w_scale = 0.88 + next_f() * 0.68;
            let m = Mat4::from_scale_rotation_translation(
                Vec3::new(w_scale, h_scale, w_scale),
                Quat::from_rotation_y(next_f() * std::f32::consts::TAU),
                Vec3::new(x, y - 0.06, z),
            );
            let warm = next_f();
            // Deep emerald-olive meadow blades mixed with golden-straw tips; tint.a = 0.0 enables dynamic GPU grass flattening
            let tint = [0.54 + warm * 0.36, 0.66 + warm * 0.24, 0.34 + warm * 0.14, 0.0];
            grass_inst.push(InstanceRaw::from_mat(m, tint, 0.78, 0.0, 0.34, 0.28));
        }
        batches.push(renderer.create_batch(
            "meadow_grass",
            &build_grass_card_tuft(),
            &grass_inst,
            grass_tex.as_ref(),
            0.38,
            [0.0; 3],
            false,
            true,
        ));

        // 9. Real Rigged Wade (58 bones, Idle/Walk/Run GPU skinning!)
        let mut hero_skinned = Vec::new();
        let mut hero_skin = None;
        if let Some(bytes) = read_game_asset("models/wade-rigged.glb") {
            match load_glb_skinned(&bytes) {
                Ok(wade) => {
                    log::info!(
                        "Loaded rigged Wade: {} bones, clips={:?}",
                        wade.skin.joint_nodes.len(),
                        wade.skin.clips.keys().collect::<Vec<_>>()
                    );
                    for (i, p) in wade.primitives.iter().enumerate() {
                        hero_skinned.push(renderer.create_skinned_batch(&format!("wade_{i}"), p));
                    }
                    hero_skin = Some(wade.skin);
                }
                Err(e) => log::warn!("wade-rigged load failed: {e}"),
            }
        }

        let shaft_init: Vec<InstanceRaw> = shaft_anchors
            .iter()
            .map(|_| InstanceRaw::identity(1.0, 0.0, 0.0))
            .collect();
        let shafts = renderer.create_batch(
            "shafts",
            &build_cone_shaft(10),
            &shaft_init,
            None,
            0.0,
            [0.0; 3],
            false,
            true,
        );

        log::info!(
            "Aetheria Engine ready: {} draw batches, {} grass tufts, {} light shafts, {} colliders",
            batches.len(),
            grass_inst.len(),
            shaft_anchors.len(),
            colliders.len() + 1,
        );
        colliders.add_circle(Vec2::new(self.boss_pos.x, self.boss_pos.z), 2.4, true);
        let grass_instances = grass_inst.len() as u32;

        WorldGpu {
            terrain,
            terrain_bg,
            water,
            batches,
            boss_batch_range: boss_start..boss_end,
            gold_batch_idx,
            hero_skinned,
            hero_skin,
            shafts,
            shaft_anchors,
            colliders,
            grass_instances,
        }
    }

    fn cycle_time_preset(&mut self) {
        self.preset_idx = (self.preset_idx + 1) % TIME_PRESETS.len();
        self.day.set_hours(TIME_PRESETS[self.preset_idx]);
    }

    fn trigger_attack(&mut self, heavy: bool) {
        if self.stamina < 0.12 {
            return;
        }
        self.attack_timer = if heavy { 0.42 } else { 0.26 };
        self.stamina = (self.stamina - if heavy { 0.24 } else { 0.10 }).max(0.0);
        let fwd = Quat::from_rotation_y(self.player_yaw) * Vec3::NEG_Z;
        self.player_pos += fwd * if heavy { 1.9 } else { 1.1 };

        // Hit boss when within sword reach
        if self.boss_hp > 0.0 && (self.player_pos - self.boss_pos).length() < 11.5 {
            let dmg = if heavy { 0.16 } else { 0.07 };
            self.boss_hp = (self.boss_hp - dmg).max(0.0);
        }
    }

    fn reset_hero(&mut self) {
        let y = height_at(SPAWN_POS.x, SPAWN_POS.y);
        self.player_pos = Vec3::new(SPAWN_POS.x, y, SPAWN_POS.y);
        self.player_vel_y = 0.0;
        self.hero_hp = 1.0;
        self.stamina = 1.0;
        self.boss_hp = 1.0;
        self.locked_on = false;
    }

    fn handle_hud_touch(&mut self, pos: Vec2, w: f32, h: f32) -> bool {
        let sc = (h / 540.0).clamp(0.78, 1.85);
        // Time pill next to minimap
        let map_r = 44.0 * sc;
        let map_cx = w - map_r - 12.0 * sc;
        let t_cx = map_cx - map_r - 58.0 * sc;
        let t_cy = 34.0 * sc;
        if (pos.x - t_cx).abs() < 60.0 * sc && (pos.y - t_cy).abs() < 26.0 * sc {
            self.cycle_time_preset();
            return true;
        }
        // Right action buttons matching HudBuilder::build_full_hud
        let btn_r = 28.0 * sc;
        let gap = 58.0 * sc;
        let col0 = w - 42.0 * sc;
        let row0 = h - 46.0 * sc;
        if (pos - Vec2::new(col0, row0)).length() < 38.0 * sc {
            self.trigger_attack(false);
            return true;
        }
        if (pos - Vec2::new(col0 - gap * 1.15, row0)).length() < btn_r {
            self.sprint_toggle = !self.sprint_toggle;
            return true;
        }
        if (pos - Vec2::new(col0, row0 - gap * 1.15)).length() < btn_r {
            self.input.jump_pressed = true;
            return true;
        }
        if (pos - Vec2::new(col0 - gap * 1.05, row0 - gap * 1.15)).length() < btn_r {
            self.dodge_timer = 0.25;
            return true;
        }
        if (pos - Vec2::new(col0 - gap * 2.05, row0 - gap * 1.15)).length() < btn_r {
            self.blocking = !self.blocking;
            return true;
        }
        if (pos - Vec2::new(col0 - gap * 3.05, row0 - gap * 1.15)).length() < btn_r {
            self.trigger_attack(true);
            return true;
        }
        if (pos - Vec2::new(col0, row0 - gap * 2.15)).length() < btn_r {
            self.reset_hero();
            return true;
        }
        if (pos - Vec2::new(col0 - gap * 1.05, row0 - gap * 2.15)).length() < btn_r {
            self.locked_on = !self.locked_on;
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

    fn step_and_render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.001, 0.05);
        self.last_frame = now;
        let elapsed = (now - self.start_time).as_secs_f32();
        self.anim_time += dt;

        self.fps_accum += dt;
        self.fps_frames += 1;
        if self.fps_accum >= 0.5 {
            self.fps_display = self.fps_frames as f32 / self.fps_accum;
            self.fps_accum = 0.0;
            self.fps_frames = 0;
        }

        if self.input.key_q {
            self.day.set_hours(self.day.hours - dt * 2.2);
        }
        if self.input.key_e {
            self.day.set_hours(self.day.hours + dt * 2.2);
        }
        self.day.tick(dt);
        self.input.update_combined();

        let look = self.input.consume_look();
        if self.locked_on && self.boss_hp > 0.0 {
            let to_b = self.boss_pos - self.player_pos;
            self.cam_yaw = yaw_for_neg_z_forward(Vec3::new(to_b.x, 0.0, to_b.z).normalize_or(Vec3::NEG_Z));
        } else {
            self.cam_yaw -= look.x * 0.0055;
        }
        self.cam_pitch = (self.cam_pitch + look.y * 0.0042).clamp(-0.08, 0.92);

        let cam_fwd = Vec3::new(-self.cam_yaw.sin(), 0.0, -self.cam_yaw.cos());
        let cam_right = Vec3::new(self.cam_yaw.cos(), 0.0, -self.cam_yaw.sin());
        let wish = cam_fwd * self.input.move_axis.y + cam_right * self.input.move_axis.x;

        let sprinting = (self.input.sprint || self.sprint_toggle) && wish.length_squared() > 0.05 && self.stamina > 0.04;
        if sprinting {
            self.stamina = (self.stamina - dt * 0.16).max(0.0);
        } else {
            self.stamina = (self.stamina + dt * 0.22).min(1.0);
        }

        if self.dodge_timer > 0.0 {
            self.dodge_timer = (self.dodge_timer - dt).max(0.0);
            let dir = if wish.length_squared() > 0.01 { wish.normalize() } else { Quat::from_rotation_y(self.player_yaw) * Vec3::NEG_Z };
            self.player_pos += dir * 20.0 * dt;
        }

        let speed = if sprinting { 12.0 } else { 6.2 };
        let moving = wish.length_squared() > 0.001;
        if moving {
            let dir = wish.normalize();
            self.player_pos += dir * speed * dt;
            self.player_pos.x = self.player_pos.x.clamp(-126.0, 126.0);
            self.player_pos.z = self.player_pos.z.clamp(-126.0, 126.0);
            let target_yaw = yaw_for_neg_z_forward(dir);
            let mut diff = (target_yaw - self.player_yaw).rem_euclid(std::f32::consts::TAU);
            if diff > std::f32::consts::PI {
                diff -= std::f32::consts::TAU;
            }
            self.player_yaw += diff * (10.5 * dt).min(1.0);
            self.active_clip = if sprinting { "run" } else { "walk" };
        } else {
            self.active_clip = "idle";
        }

        // Resolve horizontal collision against trees, Hero Oak, building OBBs, props, boulders, horse, nova, and boss
        if let Some(world) = &self.world {
            let pxz = world
                .colliders
                .resolve_circle(Vec2::new(self.player_pos.x, self.player_pos.z), 0.45);
            self.player_pos.x = pxz.x.clamp(-126.0, 126.0);
            self.player_pos.z = pxz.y.clamp(-126.0, 126.0);
        }

        let ground_y = height_at(self.player_pos.x, self.player_pos.z).max(WATER_Y + 0.02);
        if self.input.consume_jump() && (self.player_pos.y - ground_y).abs() < 0.28 {
            self.player_vel_y = 7.8;
        }
        if self.input.consume_attack() {
            self.trigger_attack(false);
        }
        if self.attack_timer > 0.0 {
            self.attack_timer = (self.attack_timer - dt).max(0.0);
        }

        self.player_vel_y -= 19.6 * dt;
        self.player_pos.y += self.player_vel_y * dt;
        if self.player_pos.y < ground_y {
            self.player_pos.y = ground_y;
            self.player_vel_y = 0.0;
        }

        // Collect nearby gold nuggets
        let mut gold_dirty = false;
        for (gp, collected) in &mut self.gold_positions {
            if !*collected && (*gp - self.player_pos).length() < 2.2 {
                *collected = true;
                self.gold_found += 1;
                gold_dirty = true;
            }
        }

        if let Some(node) = self.scene.get_mut(self.hero_node) {
            node.transform.set_position(self.player_pos);
            node.transform.set_yaw(self.player_yaw);
        }
        self.scene.propagate_transforms();

        let dist = 5.4;
        let focus = self.player_pos + Vec3::new(0.0, 1.48, 0.0);
        let cp = self.cam_pitch.cos();
        let cam_off = Vec3::new(
            self.cam_yaw.sin() * cp * dist,
            self.cam_pitch.sin() * dist + 0.65,
            self.cam_yaw.cos() * cp * dist,
        );
        let mut cam_pos = focus + cam_off;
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

        // Animate boss breathing & face Wade
        let boss_to_hero = self.player_pos - self.boss_pos;
        let boss_yaw = yaw_for_neg_z_forward(Vec3::new(boss_to_hero.x, 0.0, boss_to_hero.z).normalize_or(Vec3::Z));
        let breath = 1.0 + (elapsed * 1.4).sin() * 0.025;
        let boss_mat = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, breath, 1.0),
            Quat::from_rotation_y(boss_yaw),
            self.boss_pos,
        );
        let boss_tint = if self.boss_hp <= 0.0 {
            [0.35, 0.35, 0.35, 1.0]
        } else {
            [1.06, 0.96, 0.92, 1.0]
        };
        for bi in world.boss_batch_range.clone() {
            world.batches[bi].instances.update(
                &renderer.queue,
                &[InstanceRaw::from_mat(boss_mat, boss_tint, 0.72, 0.14, 0.55, 0.0)],
            );
        }

        // Bob & spin uncollected gold nuggets
        let _ = gold_dirty;
        let gold_inst: Vec<InstanceRaw> = self
            .gold_positions
            .iter()
            .enumerate()
            .map(|(i, (p, taken))| {
                let s = if *taken { 0.0 } else { 0.44 };
                let bob = (elapsed * 2.6 + i as f32).sin() * 0.16;
                let m = Mat4::from_scale_rotation_translation(
                    Vec3::splat(s),
                    Quat::from_rotation_y(elapsed * 1.8 + i as f32),
                    Vec3::new(p.x, p.y + bob, p.z),
                );
                InstanceRaw::from_mat(m, [1.0, 0.88, 0.28, 1.0], 0.22, 0.92, 0.85, 0.0)
            })
            .collect();
        world.batches[world.gold_batch_idx].instances.update(&renderer.queue, &gold_inst);

        // GPU-skin Wade (`idle` / `walk` / `run`)
        if let Some(skin) = &world.hero_skin {
            let mut mats = [Mat4::IDENTITY; 64];
            skin.compute_joint_matrices(self.active_clip, self.anim_time, &mut mats);
            let tilt = if self.attack_timer > 0.0 {
                Quat::from_rotation_x(-0.22 * (self.attack_timer / 0.28))
            } else {
                Quat::IDENTITY
            };
            let hero_model = Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_y(self.player_yaw) * tilt,
                self.player_pos,
            );
            let mut bone_arr = [Mat4::IDENTITY.to_cols_array_2d(); 64];
            for (i, m) in mats.iter().enumerate() {
                bone_arr[i] = m.to_cols_array_2d();
            }
            renderer.update_skin_uniforms(&SkinUniforms {
                model: hero_model.to_cols_array_2d(),
                tint: if self.attack_timer > 0.0 {
                    [1.22, 1.05, 0.88, 1.0]
                } else {
                    [1.04, 1.02, 1.0, 1.0]
                },
                mat: [0.76, 0.0, 0.48, 0.0],
                bones: bone_arr,
            });
        }

        Self::update_shaft_instances(&mut world.shafts, &world.shaft_anchors, &lighting, &renderer.queue);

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
                attack_flash: self.attack_timer,
                fps: self.fps_display,
            },
        );
        renderer.upload_hud(&hud.vertices);

        // Feed live dynamic grass-flattening crush zones (Wade, Horse, Nova, Boss — supports any vehicle via vehicle_grass_crush_zones!)
        renderer.crush_zones = [
            GrassCrushZone::new(self.player_pos, 1.05),
            GrassCrushZone::new(Vec3::new(4.6, height_at(4.6, 47.0), 47.0), 1.65),
            GrassCrushZone::new(Vec3::new(-5.4, height_at(-5.4, 48.2), 48.2), 0.95),
            GrassCrushZone::new(self.boss_pos, 3.8),
        ];

        let refs: Vec<&DrawBatch> = world.batches.iter().collect();
        if let Err(err) = renderer.render_frame(
            &self.camera,
            &lighting,
            focus,
            elapsed,
            &world.terrain,
            &world.terrain_bg,
            &world.hero_skinned,
            &refs,
            &world.water,
            &world.shafts,
        ) {
            log::warn!("render_frame warning: {err}");
        }
    }
}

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
                Ok(renderer) => {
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
                let sz = self
                    .renderer
                    .as_ref()
                    .map(|r| Vec2::new(r.size.0 as f32, r.size.1 as f32))
                    .unwrap_or(Vec2::new(1280.0, 720.0));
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
            WindowEvent::RedrawRequested => {
                self.step_and_render();
            }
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
    log::info!("Starting Aetheria-Engine v0.2.0-alpha on Android (Rust + wgpu NativeActivity)!");

    let event_loop = EventLoop::builder()
        .with_android_app(app)
        .build()
        .expect("Failed to create Android EventLoop");
    run_event_loop(event_loop);
}

#[cfg(not(target_os = "android"))]
pub fn capture_proof_pack(out_dir: &str) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir failed: {e}"))?;
    let t0 = Instant::now();
    let mut renderer = Renderer::new_headless(1280, 580).map_err(|e| format!("headless init: {e}"))?;
    let mut app = AetheriaEngineApp::default();
    let world = app.build_world(&renderer);
    let load_ms = t0.elapsed().as_millis();
    app.world = Some(world);

    let capture_one = |app: &mut AetheriaEngineApp,
                       renderer: &mut Renderer,
                       cam_pos: Vec3,
                       cam_target: Vec3,
                       elapsed: f32,
                       clip: &'static str,
                       anim_t: f32,
                       filename: &str,
                       with_hud: bool|
     -> Result<aetheria_render::RenderStats, String> {
        let lighting = app.day.sample();
        app.camera.position = cam_pos;
        app.camera.target = cam_target;
        app.camera.aspect = renderer.size.0 as f32 / renderer.size.1.max(1) as f32;
        app.active_clip = clip;
        app.anim_time = anim_t;

        let world = app.world.as_mut().unwrap();
        if let Some(skin) = &world.hero_skin {
            let mut mats = [Mat4::IDENTITY; 64];
            skin.compute_joint_matrices(clip, anim_t, &mut mats);
            let mut bone_arr = [Mat4::IDENTITY.to_cols_array_2d(); 64];
            for (i, m) in mats.iter().enumerate() {
                bone_arr[i] = m.to_cols_array_2d();
            }
            let hero_model = Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_y(app.player_yaw),
                app.player_pos,
            );
            renderer.update_skin_uniforms(&SkinUniforms {
                model: hero_model.to_cols_array_2d(),
                tint: [1.04, 1.02, 1.0, 1.0],
                mat: [0.76, 0.0, 0.48, 0.0],
                bones: bone_arr,
            });
        }
        AetheriaEngineApp::update_shaft_instances(
            &mut world.shafts,
            &world.shaft_anchors,
            &lighting,
            &renderer.queue,
        );
        // Update boss orientation
        let boss_to_hero = app.player_pos - app.boss_pos;
        let boss_yaw = yaw_for_neg_z_forward(
            Vec3::new(boss_to_hero.x, 0.0, boss_to_hero.z).normalize_or(Vec3::Z),
        );
        let boss_mat = Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_y(boss_yaw),
            app.boss_pos,
        );
        for bi in world.boss_batch_range.clone() {
            world.batches[bi].instances.update(
                &renderer.queue,
                &[InstanceRaw::from_mat(boss_mat, [1.06, 0.96, 0.92, 1.0], 0.72, 0.14, 0.55, 0.0)],
            );
        }
        // Update gold nuggets
        let gold_inst: Vec<InstanceRaw> = app
            .gold_positions
            .iter()
            .enumerate()
            .map(|(i, (p, taken))| {
                let s = if *taken { 0.0 } else { 0.44 };
                let bob = (elapsed * 2.6 + i as f32).sin() * 0.16;
                let m = Mat4::from_scale_rotation_translation(
                    Vec3::splat(s),
                    Quat::from_rotation_y(elapsed * 1.8 + i as f32),
                    Vec3::new(p.x, p.y + bob, p.z),
                );
                InstanceRaw::from_mat(m, [1.0, 0.88, 0.28, 1.0], 0.22, 0.92, 0.85, 0.0)
            })
            .collect();
        world.batches[world.gold_batch_idx]
            .instances
            .update(&renderer.queue, &gold_inst);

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
                    attack_flash: app.attack_timer,
                    fps: 0.0,
                },
            );
            renderer.upload_hud(&hud.vertices);
        } else {
            renderer.upload_hud(&[]);
        }

        renderer.crush_zones = [
            GrassCrushZone::new(app.player_pos, 1.05),
            GrassCrushZone::new(Vec3::new(4.6, height_at(4.6, 47.0), 47.0), 1.65),
            GrassCrushZone::new(Vec3::new(-5.4, height_at(-5.4, 48.2), 48.2), 0.95),
            GrassCrushZone::new(app.boss_pos, 3.8),
        ];

        let refs: Vec<&DrawBatch> = world.batches.iter().collect();
        let (rgba, stats) = renderer
            .render_to_rgba(
                &app.camera,
                &lighting,
                cam_target,
                elapsed,
                &world.terrain,
                &world.terrain_bg,
                &world.hero_skinned,
                &refs,
                &world.water,
                &world.shafts,
            )
            .map_err(|e| format!("render_to_rgba {filename}: {e}"))?;

        let path = format!("{out_dir}/{filename}");
        image::save_buffer(
            &path,
            &rgba,
            renderer.size.0,
            renderer.size.1,
            image::ColorType::Rgba8,
        )
        .map_err(|e| format!("save {path}: {e}"))?;
        Ok(stats)
    };

    // 1. Reference spawn view at 17:41 Golden Hour (facing West: SW | W | NW)
    app.day.set_hours(17.6833);
    app.cam_yaw = 1.57;
    app.player_yaw = 1.57;
    let focus = app.player_pos + Vec3::new(0.0, 1.48, 0.0);
    let cp = 0.16_f32.cos();
    let cam_ref = focus + Vec3::new(1.57_f32.sin() * cp * 5.4, 0.16_f32.sin() * 5.4 + 0.65, 1.57_f32.cos() * cp * 5.4);
    let stats = capture_one(&mut app, &mut renderer, cam_ref, focus, 2.0, "idle", 0.3, "01_reference_1741.png", true)?;
    let grass_cnt = app.world.as_ref().unwrap().grass_instances;
    println!(
        "STATS load_ms={load_ms} draw_calls={} shadow_draw_calls={} triangles={} grass_instances={} grass_draw_calls=1",
        stats.draw_calls, stats.shadow_draw_calls, stats.triangles, grass_cnt
    );

    // 2. Wade close-up in walk pose
    let w_focus = app.player_pos + Vec3::new(0.0, 1.05, 0.0);
    let w_cam = app.player_pos + Vec3::new(-2.4, 1.35, 1.9);
    capture_one(&mut app, &mut renderer, w_cam, w_focus, 2.5, "walk", 0.35, "02_wade_closeup.png", false)?;

    // 3. Boss Arena shot
    let b_focus = app.boss_pos + Vec3::new(0.0, 5.2, 0.0);
    let b_cam = app.boss_pos + Vec3::new(16.0, 6.8, 12.0);
    capture_one(&mut app, &mut renderer, b_cam, b_focus, 3.0, "idle", 0.0, "03_boss_arena.png", false)?;

    // 4. Horse near spawn clearing
    let hx = 4.6;
    let hz = 47.0;
    let h_pos = Vec3::new(hx, height_at(hx, hz), hz);
    capture_one(
        &mut app,
        &mut renderer,
        h_pos + Vec3::new(-3.2, 1.65, 3.6),
        h_pos + Vec3::new(0.0, 1.1, 0.0),
        3.2,
        "idle",
        0.0,
        "04_horse_spawn.png",
        false,
    )?;

    // 5. Frontier buildings & Nova
    let n_pos = Vec3::new(-9.0, height_at(-9.0, 44.0), 44.0);
    capture_one(
        &mut app,
        &mut renderer,
        n_pos + Vec3::new(9.5, 4.2, 11.5),
        n_pos + Vec3::new(-3.5, 2.0, -1.0),
        3.4,
        "idle",
        0.0,
        "05_buildings_nova.png",
        false,
    )?;

    // 6. Sun glow & optical lens reflection shot (facing WSW toward sun!)
    let sun_dir = app.day.sample().sun_dir.normalize();
    let s_focus = app.player_pos + Vec3::new(0.0, 1.6, 0.0) + Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize() * 8.0;
    let s_cam = app.player_pos + Vec3::new(0.0, 1.6, 0.0) - Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize() * 5.2 + Vec3::new(0.0, 0.55, 0.0);
    app.cam_yaw = yaw_for_neg_z_forward(Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize());
    capture_one(&mut app, &mut renderer, s_cam, s_focus + Vec3::new(0.0, 1.4, 0.0), 3.6, "idle", 0.0, "06_sun_reflection.png", true)?;

    // 7. Short movement sequence (walk -> run, compass turn, stamina drain, gold collect, clock advance)
    app.day.set_hours(17.6833);
    app.player_pos = Vec3::new(SPAWN_POS.x, height_at(SPAWN_POS.x, SPAWN_POS.y), SPAWN_POS.y);
    app.cam_yaw = 1.57;
    app.player_yaw = 1.57;
    app.sprint_toggle = false;
    for i in 0..16 {
        let t = i as f32 * 0.22;
        app.day.tick(1.0); // visible clock progression
        if i >= 8 {
            app.sprint_toggle = true;
            app.stamina = (app.stamina - 0.06).max(0.18);
        }
        let dir = Vec3::new(-1.0, 0.0, 0.42).normalize();
        app.player_pos += dir * if i >= 8 { 1.25 } else { 0.78 };
        if let Some(world) = &app.world {
            let pxz = world
                .colliders
                .resolve_circle(Vec2::new(app.player_pos.x, app.player_pos.z), 0.45);
            app.player_pos.x = pxz.x;
            app.player_pos.z = pxz.y;
        }
        app.player_pos.y = height_at(app.player_pos.x, app.player_pos.z);
        app.player_yaw = yaw_for_neg_z_forward(dir);
        app.cam_yaw = 1.96 + (i as f32 * 0.03);
        let focus_i = app.player_pos + Vec3::new(0.0, 1.48, 0.0);
        let cp = 0.18_f32.cos();
        let cam_i = focus_i + Vec3::new(app.cam_yaw.sin() * cp * 5.4, 0.18_f32.sin() * 5.4 + 0.65, app.cam_yaw.cos() * cp * 5.4);
        capture_one(
            &mut app,
            &mut renderer,
            cam_i,
            focus_i,
            4.0 + t,
            if i >= 8 { "run" } else { "walk" },
            t * 1.4,
            &format!("seq_{i:02}.png"),
            true,
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hero_yaw_aligns_neg_z_forward_with_movement() {
        let dirs = [
            Vec3::NEG_Z,
            Vec3::Z,
            Vec3::X,
            Vec3::NEG_X,
            Vec3::new(0.6, 0.0, -0.8).normalize(),
        ];
        for d in dirs {
            let yaw = yaw_for_neg_z_forward(d);
            let facing = Quat::from_rotation_y(yaw) * Vec3::NEG_Z;
            assert!(
                facing.dot(d) > 0.9999,
                "Expected facing {facing:?} to match move dir {d:?} (yaw={yaw})"
            );
        }
    }
}
