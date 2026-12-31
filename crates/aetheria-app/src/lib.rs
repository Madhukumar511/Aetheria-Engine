use aetheria_assets::{
    build_capsule_hero, build_cone_shaft, build_grass_tuft, build_oak_tree, build_pine_tree,
    build_rock, build_terrain_mesh, build_water_plane,
};
use aetheria_core::{
    height_at, normal_at, river_x, Camera3D, DayCycle, InputState, LightingState, NodeId, NodeKind,
    SceneTree, Transform3D, ARENA_CENTER, ARENA_RADIUS, LAKE_CENTER, SPAWN_POS, WATER_Y,
};
use aetheria_render::{DrawBatch, HudBuilder, InstanceRaw, Renderer};
use glam::{Mat4, Quat, Vec2, Vec3};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const TIME_PRESETS: [f32; 7] = [17.62, 19.6, 22.8, 6.2, 9.0, 12.6, 15.8];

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
    water: DrawBatch,
    pines: DrawBatch,
    oaks: DrawBatch,
    grass: DrawBatch,
    rocks: DrawBatch,
    hero: DrawBatch,
    shafts: DrawBatch,
    shaft_anchors: Vec<(Vec3, f32, f32)>, // (top_pos, length, radius)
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
    attack_timer: f32,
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
        let hero_node = scene.spawn("Hero", NodeKind::Character, Transform3D::from_pos(hero_pos));
        scene.spawn("ValleyTerrain", NodeKind::Mesh, Transform3D::IDENTITY);
        scene.spawn("RiverWater", NodeKind::Water, Transform3D::IDENTITY);
        scene.spawn("SunLight", NodeKind::DirectionalLight, Transform3D::IDENTITY);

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
            player_yaw: 0.0,
            attack_timer: 0.0,
            cam_yaw: 0.0,
            cam_pitch: 0.28,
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
    fn build_world(renderer: &Renderer) -> WorldGpu {
        let terrain_mesh = build_terrain_mesh(280.0, 120);
        let terrain = renderer.create_batch(
            "terrain",
            &terrain_mesh,
            &[InstanceRaw::identity(0.92, 0.0, 0.08)],
            false,
            false,
        );

        let water_mesh = build_water_plane(260.0, 48, WATER_Y);
        let water = renderer.create_batch(
            "water",
            &water_mesh,
            &[InstanceRaw::identity(0.14, 0.0, 0.45)],
            false,
            true,
        );

        // Deterministic forest scattering avoiding river, lake, arena center, and spawn clearing
        let mut pine_inst = Vec::with_capacity(160);
        let mut oak_inst = Vec::with_capacity(64);
        let mut rock_inst = Vec::with_capacity(80);
        let mut grass_inst = Vec::with_capacity(2800);
        let mut shaft_anchors = Vec::with_capacity(18);

        let mut seed: u32 = 0xAE7E_11A1;
        let mut next_f = || {
            seed = seed.wrapping_add(0x9E37_79B9);
            hash_u32(seed)
        };

        for _ in 0..420 {
            if pine_inst.len() >= 145 && oak_inst.len() >= 55 {
                break;
            }
            let x = (next_f() - 0.5) * 235.0;
            let z = (next_f() - 0.5) * 235.0;
            let y = height_at(x, z);
            if y < WATER_Y + 0.55 {
                continue;
            }
            if (x - river_x(z)).abs() < 8.5 {
                continue;
            }
            if (Vec2::new(x, z) - LAKE_CENTER).length() < 34.0 {
                continue;
            }
            if (Vec2::new(x, z) - SPAWN_POS).length() < 14.0 {
                continue;
            }
            if (Vec2::new(x, z) - ARENA_CENTER).length() < ARENA_RADIUS + 4.0 {
                continue;
            }
            let n = normal_at(x, z);
            if n.y < 0.72 {
                continue;
            }
            let yaw = next_f() * std::f32::consts::TAU;
            let scale = 0.85 + next_f() * 0.65;
            let m = Mat4::from_scale_rotation_translation(
                Vec3::splat(scale),
                Quat::from_rotation_y(yaw),
                Vec3::new(x, y - 0.15, z),
            );
            let tint_v = 0.82 + next_f() * 0.34;
            let tint = [tint_v, tint_v * (0.94 + next_f() * 0.12), tint_v * 0.88, 1.0];

            if next_f() < 0.72 && pine_inst.len() < 145 {
                pine_inst.push(InstanceRaw::from_mat(m, tint, 0.78, 0.0, 0.35, 0.16));
                if shaft_anchors.len() < 18 && (Vec2::new(x, z) - SPAWN_POS).length() < 68.0 {
                    shaft_anchors.push((Vec3::new(x, y + 10.5 * scale, z), 20.0, 2.8 + next_f() * 1.4));
                }
            } else if oak_inst.len() < 55 {
                oak_inst.push(InstanceRaw::from_mat(m, tint, 0.76, 0.0, 0.42, 0.22));
            }
        }

        // Ensure hero meadow always gets dramatic golden/moonlight canopy shafts
        while shaft_anchors.len() < 18 {
            let i = shaft_anchors.len() as f32;
            let ang = i * 0.52;
            let r = 12.0 + (i % 4.0) * 11.0;
            let x = SPAWN_POS.x + ang.cos() * r;
            let z = SPAWN_POS.y - 10.0 + ang.sin() * r;
            shaft_anchors.push((Vec3::new(x, height_at(x, z) + 12.0, z), 22.0, 3.2));
        }

        // Rocks along slopes, riverbanks, and arena border
        for _ in 0..160 {
            if rock_inst.len() >= 76 {
                break;
            }
            let x = (next_f() - 0.5) * 220.0;
            let z = (next_f() - 0.5) * 220.0;
            let y = height_at(x, z);
            if y < WATER_Y - 0.4 {
                continue;
            }
            if (Vec2::new(x, z) - SPAWN_POS).length() < 9.0 {
                continue;
            }
            let sx = 0.6 + next_f() * 1.6;
            let sy = 0.5 + next_f() * 1.1;
            let sz = 0.6 + next_f() * 1.6;
            let m = Mat4::from_scale_rotation_translation(
                Vec3::new(sx, sy, sz),
                Quat::from_rotation_y(next_f() * std::f32::consts::TAU),
                Vec3::new(x, y - 0.2, z),
            );
            let v = 0.78 + next_f() * 0.36;
            rock_inst.push(InstanceRaw::from_mat(m, [v, v * 0.96, v * 0.90, 1.0], 0.86, 0.05, 0.20, 0.0));
        }

        // Lush swaying grass carpet concentrated around player valley + shorelines
        for i in 0..4200 {
            if grass_inst.len() >= 2600 {
                break;
            }
            let (x, z) = if i < 2600 {
                // High-density meadow around spawn & river view
                let ang = next_f() * std::f32::consts::TAU;
                let rad = next_f().sqrt() * 88.0;
                (SPAWN_POS.x + ang.cos() * rad, SPAWN_POS.y - 12.0 + ang.sin() * rad)
            } else {
                ((next_f() - 0.5) * 220.0, (next_f() - 0.5) * 220.0)
            };
            let y = height_at(x, z);
            if y < WATER_Y + 0.06 {
                continue;
            }
            if normal_at(x, z).y < 0.78 {
                continue;
            }
            let h_scale = 0.45 + next_f() * 0.68;
            let w_scale = 0.65 + next_f() * 0.55;
            let m = Mat4::from_scale_rotation_translation(
                Vec3::new(w_scale, h_scale, w_scale),
                Quat::from_rotation_y(next_f() * std::f32::consts::TAU),
                Vec3::new(x, y - 0.05, z),
            );
            let warm = next_f();
            let tint = [0.76 + warm * 0.42, 0.86 + warm * 0.22, 0.52 + warm * 0.16, 1.0];
            grass_inst.push(InstanceRaw::from_mat(m, tint, 0.70, 0.0, 0.52, 0.42));
        }

        let pines = renderer.create_batch("pines", &build_pine_tree(), &pine_inst, true, false);
        let oaks = renderer.create_batch("oaks", &build_oak_tree(), &oak_inst, true, false);
        let rocks = renderer.create_batch("rocks", &build_rock(), &rock_inst, true, false);
        let grass = renderer.create_batch("grass", &build_grass_tuft(), &grass_inst, false, true);
        let hero = renderer.create_batch(
            "hero",
            &build_capsule_hero(),
            &[InstanceRaw::identity(0.62, 0.08, 0.48)],
            true,
            false,
        );

        let shaft_init: Vec<InstanceRaw> = shaft_anchors
            .iter()
            .map(|_| InstanceRaw::identity(1.0, 0.0, 0.0))
            .collect();
        let shafts = renderer.create_batch("shafts", &build_cone_shaft(10), &shaft_init, false, true);

        log::info!(
            "Aetheria-Engine scene built: {} pines, {} oaks, {} rocks, {} grass tufts, {} light shafts",
            pine_inst.len(),
            oak_inst.len(),
            rock_inst.len(),
            grass_inst.len(),
            shaft_anchors.len()
        );

        WorldGpu {
            terrain,
            water,
            pines,
            oaks,
            grass,
            rocks,
            hero,
            shafts,
            shaft_anchors,
        }
    }

    fn cycle_time_preset(&mut self) {
        self.preset_idx = (self.preset_idx + 1) % TIME_PRESETS.len();
        self.day.set_hours(TIME_PRESETS[self.preset_idx]);
        let l = self.day.sample();
        log::info!("Time phase -> {} ({:.2}h)", l.phase.label(), l.hours);
    }

    fn update_shaft_instances(
        shafts: &mut DrawBatch,
        anchors: &[(Vec3, f32, f32)],
        lighting: &LightingState,
        queue: &aetheria_render::wgpu::Queue,
    ) {
        let dir = lighting.light_dir.normalize();
        // Cone mesh runs along +Y (y=0 base -> y=1 tip). Align local +Y with light_dir.
        let rot = Quat::from_rotation_arc(Vec3::Y, dir);
        let mut buf = Vec::with_capacity(anchors.len());
        for (top_pos, len, rad) in anchors {
            // Position base on ground side so cone stretches from below up into canopy toward sun/moon
            let base = *top_pos - dir * *len;
            let model = Mat4::from_scale_rotation_translation(Vec3::new(*rad, *len, *rad), rot, base);
            buf.push(InstanceRaw::from_mat(
                model,
                [1.0, 1.0, 1.0, 0.85],
                1.0,
                0.0,
                0.0,
                0.0,
            ));
        }
        shafts.instances.update(queue, &buf);
    }

    fn step_and_render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.001, 0.05);
        self.last_frame = now;
        let elapsed = (now - self.start_time).as_secs_f32();

        self.fps_accum += dt;
        self.fps_frames += 1;
        if self.fps_accum >= 0.5 {
            self.fps_display = self.fps_frames as f32 / self.fps_accum;
            self.fps_accum = 0.0;
            self.fps_frames = 0;
        }

        // Smooth time scrub with Q/E
        if self.input.key_q {
            self.day.set_hours(self.day.hours - dt * 2.2);
        }
        if self.input.key_e {
            self.day.set_hours(self.day.hours + dt * 2.2);
        }
        self.day.tick(dt);
        self.input.update_combined();

        let look = self.input.consume_look();
        self.cam_yaw -= look.x * 0.0055;
        self.cam_pitch = (self.cam_pitch + look.y * 0.0042).clamp(-0.08, 0.92);

        // Camera-relative horizontal basis matching `-Z` forward
        let cam_fwd = Vec3::new(-self.cam_yaw.sin(), 0.0, -self.cam_yaw.cos());
        let cam_right = Vec3::new(self.cam_yaw.cos(), 0.0, -self.cam_yaw.sin());
        let wish = cam_fwd * self.input.move_axis.y + cam_right * self.input.move_axis.x;

        let speed = if self.input.sprint { 14.5 } else { 7.8 };
        if wish.length_squared() > 0.001 {
            let dir = wish.normalize();
            self.player_pos += dir * speed * dt;
            // Clamp inside valley bounds
            self.player_pos.x = self.player_pos.x.clamp(-126.0, 126.0);
            self.player_pos.z = self.player_pos.z.clamp(-126.0, 126.0);

            let target_yaw = yaw_for_neg_z_forward(dir);
            let mut diff = (target_yaw - self.player_yaw).rem_euclid(std::f32::consts::TAU);
            if diff > std::f32::consts::PI {
                diff -= std::f32::consts::TAU;
            }
            self.player_yaw += diff * (10.5 * dt).min(1.0);
        }

        let ground_y = height_at(self.player_pos.x, self.player_pos.z).max(WATER_Y + 0.02);
        if self.input.consume_jump() && (self.player_pos.y - ground_y).abs() < 0.25 {
            self.player_vel_y = 7.6;
        }
        if self.input.consume_attack() {
            self.attack_timer = 0.28;
            self.player_pos += (Quat::from_rotation_y(self.player_yaw) * Vec3::NEG_Z) * 1.4;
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

        // Update Godot-inspired SceneTree transform hierarchy
        if let Some(node) = self.scene.get_mut(self.hero_node) {
            node.transform.set_position(self.player_pos);
            node.transform.set_yaw(self.player_yaw);
        }
        self.scene.propagate_transforms();

        // Orbit follow camera behind player with terrain collision clamp
        let dist = 7.8;
        let focus = self.player_pos + Vec3::new(0.0, 1.55, 0.0);
        let cp = self.cam_pitch.cos();
        let cam_off = Vec3::new(
            self.cam_yaw.sin() * cp * dist,
            self.cam_pitch.sin() * dist + 1.1,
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

        // Upload hero world matrix with subtle attack tilt pulse
        let tilt = if self.attack_timer > 0.0 {
            Quat::from_rotation_x(-0.24 * (self.attack_timer / 0.28))
        } else {
            Quat::IDENTITY
        };
        let hero_mat = Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_y(self.player_yaw) * tilt,
            self.player_pos,
        );
        world.hero.instances.update(
            &renderer.queue,
            &[InstanceRaw::from_mat(
                hero_mat,
                if self.attack_timer > 0.0 {
                    [1.22, 1.04, 0.85, 1.0]
                } else {
                    [1.0, 1.0, 1.0, 1.0]
                },
                0.62,
                0.08,
                0.48,
                0.0,
            )],
        );

        Self::update_shaft_instances(
            &mut world.shafts,
            &world.shaft_anchors,
            &lighting,
            &renderer.queue,
        );

        let mut hud = HudBuilder::new(w as f32, h as f32);
        hud.build_default_hud(&self.input, &lighting, self.fps_display);
        renderer.upload_hud(&hud.vertices);

        let opaque = [&world.terrain, &world.pines, &world.oaks, &world.rocks, &world.grass, &world.hero];
        if let Err(err) = renderer.render_frame(
            &self.camera,
            &lighting,
            focus,
            elapsed,
            &opaque,
            &world.water,
            &world.shafts,
        ) {
            log::warn!("render_frame warning: {err}");
        }
    }
}

impl ApplicationHandler for AetheriaEngineApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let attrs = Window::default_attributes()
            .with_title("Aetheria Engine (Rust + wgpu)");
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
                    let world = Self::build_world(&renderer);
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
                        KeyCode::KeyF if pressed => self.input.attack_pressed = true,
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
                        if let aetheria_core::input::TouchAction::CycleTime =
                            self.input.on_touch_start(touch.id, pos, sz)
                        {
                            self.cycle_time_preset();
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

    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("AetheriaEngine"),
    );
    log::info!("Starting Aetheria-Engine on Android (Rust + wgpu NativeActivity)!");

    let event_loop = EventLoop::builder()
        .with_android_app(app)
        .build()
        .expect("Failed to create Android EventLoop");
    run_event_loop(event_loop);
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
