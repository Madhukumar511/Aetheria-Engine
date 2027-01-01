use aetheria_core::{InputState, LightingState, ARENA_CENTER};
use bytemuck::{Pod, Zeroable};
use glam::Vec2;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct HudVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub params: [f32; 4], // x=radius, y=ring_thickness, z=softness, w=aspect
}

impl HudVertex {
    pub fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        const ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
            0 => Float32x2,
            1 => Float32x2,
            2 => Float32x4,
            3 => Float32x4,
        ];
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<HudVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTRS,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HudSnapshot {
    pub player_xz: Vec2,
    pub player_yaw: f32,
    pub cam_yaw: f32,
    pub boss_hp: f32,     // 0..1
    pub hero_hp: f32,     // 0..1
    pub stamina: f32,     // 0..1
    pub gold_found: u32,
    pub gold_total: u32,
    pub locked_on: bool,
    pub sprinting: bool,
    pub blocking: bool,
    pub equipped: bool,
    pub emote_active: bool,
    pub attack_flash: f32,
    pub fps: f32,
}

/// Compact 3x5 bitmap font for razor-sharp zero-WebView HUD labels on any phone DPI.
fn glyph_3x5(ch: char) -> [u8; 5] {
    match ch.to_ascii_uppercase() {
        'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
        'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
        'C' => [0b011, 0b100, 0b100, 0b100, 0b011],
        'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
        'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
        'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
        'G' => [0b011, 0b100, 0b101, 0b101, 0b011],
        'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
        'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
        'J' => [0b001, 0b001, 0b001, 0b101, 0b010],
        'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
        'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
        'M' => [0b101, 0b111, 0b111, 0b101, 0b101],
        'N' => [0b110, 0b101, 0b101, 0b101, 0b101],
        'O' => [0b010, 0b101, 0b101, 0b101, 0b010],
        'P' => [0b110, 0b101, 0b110, 0b100, 0b100],
        'Q' => [0b010, 0b101, 0b101, 0b111, 0b011],
        'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
        'S' => [0b011, 0b100, 0b010, 0b001, 0b110],
        'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
        'U' => [0b101, 0b101, 0b101, 0b101, 0b111],
        'V' => [0b101, 0b101, 0b101, 0b101, 0b010],
        'W' => [0b101, 0b101, 0b111, 0b111, 0b101],
        'X' => [0b101, 0b101, 0b010, 0b101, 0b101],
        'Y' => [0b101, 0b101, 0b010, 0b010, 0b010],
        'Z' => [0b111, 0b001, 0b010, 0b100, 0b111],
        '0' => [0b111, 0b101, 0b101, 0b101, 0b111],
        '1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        '2' => [0b111, 0b001, 0b111, 0b100, 0b111],
        '3' => [0b111, 0b001, 0b111, 0b001, 0b111],
        '4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        '5' => [0b111, 0b100, 0b111, 0b001, 0b111],
        '6' => [0b111, 0b100, 0b111, 0b101, 0b111],
        '7' => [0b111, 0b001, 0b010, 0b010, 0b010],
        '8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        '9' => [0b111, 0b101, 0b111, 0b001, 0b111],
        ':' => [0b000, 0b010, 0b000, 0b010, 0b000],
        '/' => [0b001, 0b001, 0b010, 0b100, 0b100],
        '-' => [0b000, 0b000, 0b111, 0b000, 0b000],
        _ => [0; 5],
    }
}

pub struct HudBuilder {
    pub vertices: Vec<HudVertex>,
    width: f32,
    height: f32,
}

impl HudBuilder {
    pub fn new(width: f32, height: f32) -> Self {
        Self {
            vertices: Vec::with_capacity(2048),
            width: width.max(1.0),
            height: height.max(1.0),
        }
    }

    fn px_to_ndc(&self, x: f32, y: f32) -> [f32; 2] {
        [(x / self.width) * 2.0 - 1.0, 1.0 - (y / self.height) * 2.0]
    }

    pub fn push_shape(
        &mut self,
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
        color: [f32; 4],
        radius: f32,
        ring_thickness: f32,
    ) {
        let hw = w * 0.5;
        let hh = h * 0.5;
        let p0 = self.px_to_ndc(cx - hw, cy + hh);
        let p1 = self.px_to_ndc(cx + hw, cy + hh);
        let p2 = self.px_to_ndc(cx + hw, cy - hh);
        let p3 = self.px_to_ndc(cx - hw, cy - hh);
        let params = [radius, ring_thickness, 0.025, w / h.max(1.0)];
        let v0 = HudVertex { pos: p0, uv: [0.0, 1.0], color, params };
        let v1 = HudVertex { pos: p1, uv: [1.0, 1.0], color, params };
        let v2 = HudVertex { pos: p2, uv: [1.0, 0.0], color, params };
        let v3 = HudVertex { pos: p3, uv: [0.0, 0.0], color, params };
        self.vertices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
    }

    pub fn push_circle(&mut self, cx: f32, cy: f32, r: f32, color: [f32; 4]) {
        self.push_shape(cx, cy, r * 2.0, r * 2.0, color, 0.5, 0.0);
    }

    pub fn push_ring(&mut self, cx: f32, cy: f32, r: f32, thickness: f32, color: [f32; 4]) {
        self.push_shape(cx, cy, r * 2.0, r * 2.0, color, 0.5, thickness);
    }

    pub fn push_text_centered(&mut self, cx: f32, cy: f32, text: &str, px: f32, color: [f32; 4]) {
        let count = text.chars().count() as f32;
        let total_w = (count * 4.0 - 1.0).max(0.0) * px;
        let start_x = cx - total_w * 0.5 + px * 0.5;
        let start_y = cy - 2.5 * px + px * 0.5;
        self.push_text_raw(start_x, start_y, text, px, color);
    }

    pub fn push_text_left(&mut self, left_x: f32, cy: f32, text: &str, px: f32, color: [f32; 4]) {
        self.push_text_raw(left_x, cy - 2.5 * px + px * 0.5, text, px, color);
    }

    fn push_text_raw(&mut self, mut x: f32, y: f32, text: &str, px: f32, color: [f32; 4]) {
        for ch in text.chars() {
            let rows = glyph_3x5(ch);
            for (ri, row) in rows.iter().enumerate() {
                for ci in 0..3 {
                    if (row >> (2 - ci)) & 1 == 1 {
                        self.push_shape(
                            x + ci as f32 * px,
                            y + ri as f32 * px,
                            px * 1.06,
                            px * 1.06,
                            color,
                            0.12,
                            0.0,
                        );
                    }
                }
            }
            x += 4.0 * px;
        }
    }

    /// Full Aetheria Twin Worlds native GPU HUD matching the reference screenshot layout.
    pub fn build_full_hud(&mut self, input: &InputState, lighting: &LightingState, s: &HudSnapshot) {
        let w = self.width;
        let h = self.height;
        let sc = (h / 540.0).clamp(0.78, 1.85);

        let gold = [0.95, 0.78, 0.40, 0.96];
        let ivory = [0.98, 0.95, 0.88, 0.98];
        let dark_bg = [0.03, 0.04, 0.05, 0.80];
        let btn_bg = [0.05, 0.06, 0.06, 0.76];
        let btn_ring = [0.88, 0.78, 0.56, 0.74];

        // 1. Top-left Objective Card + Boss distance + Gold counter
        let card_w = 216.0 * sc;
        let card_h = 62.0 * sc;
        let card_cx = 16.0 * sc + card_w * 0.5;
        let card_cy = 14.0 * sc + card_h * 0.5;
        self.push_shape(card_cx, card_cy, card_w, card_h, dark_bg, 0.14, 0.0);
        self.push_shape(card_cx, card_cy, card_w, card_h, [0.90, 0.76, 0.48, 0.25], 0.14, 0.03);
        self.push_text_left(26.0 * sc, 27.0 * sc, "OBJECTIVE", 2.0 * sc, gold);
        self.push_text_left(
            26.0 * sc,
            44.0 * sc,
            &format!("GOLD {}/{}", s.gold_found, s.gold_total),
            2.1 * sc,
            ivory,
        );
        let boss_delta = ARENA_CENTER - s.player_xz;
        let boss_dist = boss_delta.length().round() as i32;
        let bearing = (boss_delta.x.atan2(-boss_delta.y).to_degrees()).rem_euclid(360.0);
        let dir_lbl = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][(((bearing + 22.5) / 45.0).floor() as usize) % 8];
        self.push_text_left(
            26.0 * sc,
            61.0 * sc,
            &format!("BOSS {}M {}", boss_dist, dir_lbl),
            2.0 * sc,
            [0.36, 0.92, 0.62, 0.94],
        );

        // FPS pill just below objective card
        let fps_col = if s.fps >= 55.0 {
            [0.34, 0.92, 0.54, 0.94]
        } else if s.fps >= 30.0 {
            [0.98, 0.78, 0.30, 0.94]
        } else {
            [0.96, 0.36, 0.30, 0.94]
        };
        self.push_shape(52.0 * sc, 94.0 * sc, 72.0 * sc, 22.0 * sc, dark_bg, 0.35, 0.0);
        self.push_text_centered(
            52.0 * sc,
            94.0 * sc,
            &format!("{} FPS", s.fps.round() as i32),
            1.9 * sc,
            fps_col,
        );

        // 2. Top-center Compass ribbon (live heading from cam_yaw)
        let comp_w = 186.0 * sc;
        let comp_h = 22.0 * sc;
        let comp_cx = w * 0.5;
        let comp_cy = 24.0 * sc;
        self.push_shape(comp_cx, comp_cy, comp_w, comp_h, [0.08, 0.09, 0.10, 0.44], 0.32, 0.0);
        let dirs = [("N", 0.0_f32), ("NE", 45.0), ("E", 90.0), ("SE", 135.0), ("S", 180.0), ("SW", 225.0), ("W", 270.0), ("NW", 315.0)];
        let heading = (-s.cam_yaw).to_degrees().rem_euclid(360.0);
        for (lbl, deg) in dirs {
            let mut delta = (deg - heading + 540.0).rem_euclid(360.0) - 180.0;
            delta = delta.clamp(-180.0, 180.0);
            if delta.abs() < 68.0 {
                let lx = comp_cx + (delta / 68.0) * (comp_w * 0.44);
                let col = if delta.abs() < 12.0 { gold } else { [0.92, 0.90, 0.84, 0.72] };
                self.push_text_centered(lx, comp_cy, lbl, 1.9 * sc, col);
            }
        }

        // 3. Top-right Minimap circle + Time-of-Day clock pill
        let map_r = 44.0 * sc;
        let map_cx = w - map_r - 12.0 * sc;
        let map_cy = map_r + 12.0 * sc;
        self.push_circle(map_cx, map_cy, map_r, [0.16, 0.25, 0.12, 0.84]);
        // River streak on minimap
        self.push_shape(map_cx + 12.0 * sc, map_cy, 8.0 * sc, map_r * 1.45, [0.22, 0.48, 0.62, 0.70], 0.4, 0.0);
        // Lake dot
        self.push_circle(map_cx - 10.0 * sc, map_cy + 18.0 * sc, 10.0 * sc, [0.20, 0.44, 0.58, 0.72]);
        // Boss arena beacon
        let rel_boss = (ARENA_CENTER - s.player_xz) * 0.24 * sc;
        let bx = (map_cx + rel_boss.x).clamp(map_cx - map_r * 0.78, map_cx + map_r * 0.78);
        let by = (map_cy + rel_boss.y).clamp(map_cy - map_r * 0.78, map_cy + map_r * 0.78);
        self.push_circle(bx, by, 4.5 * sc, [0.98, 0.30, 0.24, 0.95]);
        // Player dot in center
        self.push_circle(map_cx, map_cy, 3.8 * sc, [1.0, 0.95, 0.72, 1.0]);
        // Gold compass ring around minimap
        self.push_ring(map_cx, map_cy, map_r, 0.055, gold);

        // Time pill to the left of minimap (tap region matches InputState)
        let hr = lighting.hours.floor() as u32 % 24;
        let mn = ((lighting.hours.fract()) * 60.0).round().min(59.0) as u32;
        let t_cx = map_cx - map_r - 58.0 * sc;
        let t_cy = 34.0 * sc;
        self.push_shape(t_cx, t_cy, 106.0 * sc, 36.0 * sc, dark_bg, 0.28, 0.0);
        self.push_text_centered(t_cx, t_cy - 6.0 * sc, &format!("{:02}:{:02}", hr, mn), 2.1 * sc, ivory);
        self.push_text_centered(t_cx, t_cy + 8.0 * sc, lighting.phase.label(), 1.45 * sc, gold);

        // 4. Bottom-center Boss/Power bar + Stamina + Health bars
        let bar_w = 190.0 * sc;
        let bx_c = w * 0.5;
        // Energy / Boss bar (magenta/violet glow just like screenshot!)
        self.push_shape(bx_c, h - 66.0 * sc, bar_w * 0.74, 8.0 * sc, [0.06, 0.04, 0.08, 0.72], 0.45, 0.0);
        let b_fill = (bar_w * 0.74 * s.boss_hp.clamp(0.02, 1.0)).max(6.0);
        self.push_shape(
            bx_c - bar_w * 0.37 + b_fill * 0.5,
            h - 66.0 * sc,
            b_fill,
            8.0 * sc,
            [0.95, 0.32, 0.88, 0.96],
            0.45,
            0.0,
        );
        self.push_text_centered(bx_c, h - 43.0 * sc, "STAMINA", 1.5 * sc, [0.95, 0.85, 0.58, 0.88]);
        // Stamina bar (amber)
        self.push_shape(bx_c, h - 30.0 * sc, bar_w, 6.0 * sc, [0.08, 0.07, 0.06, 0.76], 0.45, 0.0);
        let st_fill = (bar_w * s.stamina.clamp(0.02, 1.0)).max(4.0);
        self.push_shape(bx_c - bar_w * 0.5 + st_fill * 0.5, h - 30.0 * sc, st_fill, 6.0 * sc, [0.92, 0.66, 0.22, 0.96], 0.45, 0.0);
        // Health bar (crimson)
        self.push_shape(bx_c, h - 18.0 * sc, bar_w, 6.0 * sc, [0.08, 0.05, 0.05, 0.76], 0.45, 0.0);
        let hp_fill = (bar_w * s.hero_hp.clamp(0.02, 1.0)).max(4.0);
        self.push_shape(bx_c - bar_w * 0.5 + hp_fill * 0.5, h - 18.0 * sc, hp_fill, 6.0 * sc, [0.90, 0.24, 0.20, 0.96], 0.45, 0.0);

        // 5. Left Virtual Joystick
        let (jcx, jcy) = if input.joy_touch_id.is_some() {
            (input.joy_center.x, input.joy_center.y)
        } else {
            (86.0 * sc, h - 86.0 * sc)
        };
        self.push_circle(jcx, jcy, 52.0 * sc, [0.04, 0.05, 0.05, 0.28]);
        self.push_ring(jcx, jcy, 52.0 * sc, 0.04, [0.92, 0.86, 0.72, 0.52]);
        let kx = jcx + input.joy_vec.x * 32.0 * sc;
        let ky = jcy - input.joy_vec.y * 32.0 * sc;
        self.push_circle(kx, ky, 21.0 * sc, [0.46, 0.36, 0.22, 0.88]);
        self.push_ring(kx, ky, 21.0 * sc, 0.06, gold);

        // 6. Right Full Combat Action Grid (matches original Aetheria: Twin Worlds 3-row layout!)
        let btn_r = 23.0 * sc;
        let gap_x = 56.0 * sc;
        let gap_y = 56.0 * sc;
        let col_r = w - 34.0 * sc;
        let row_b = h - 40.0 * sc;

        let btns: [(&str, f32, f32, f32, bool); 11] = [
            // Row 3 (top)
            ("EMOTE", col_r - gap_x * 3.0, row_b - gap_y * 2.0, btn_r, s.emote_active),
            ("EQUIP", col_r - gap_x * 2.0, row_b - gap_y * 2.0, btn_r, s.equipped),
            ("LOCK", col_r - gap_x * 1.0, row_b - gap_y * 2.0, btn_r, s.locked_on),
            ("RESET", col_r, row_b - gap_y * 2.0, btn_r, false),
            // Row 2 (mid)
            ("HEAVY", col_r - gap_x * 3.0, row_b - gap_y * 1.0, btn_r, false),
            ("BLOCK", col_r - gap_x * 2.0, row_b - gap_y * 1.0, btn_r, s.blocking),
            ("DODGE", col_r - gap_x * 1.0, row_b - gap_y * 1.0, btn_r, false),
            ("JUMP", col_r, row_b - gap_y * 1.0, btn_r, false),
            // Row 1 (bot)
            ("RUN", col_r - gap_x * 3.0, row_b, btn_r, s.sprinting),
            ("TALK", col_r - gap_x * 2.0, row_b, btn_r, false),
            ("ATK", col_r, row_b, 30.0 * sc, s.attack_flash > 0.0),
        ];

        for (label, bx, by, r, active) in btns {
            let bg = if active { [0.36, 0.24, 0.08, 0.86] } else { btn_bg };
            let ring = if active || label == "ATK" { gold } else { btn_ring };
            let ring_t = if label == "ATK" { 0.08 } else { 0.055 };
            self.push_circle(bx, by, r, bg);
            self.push_ring(bx, by, r, ring_t, ring);
            let txt_px = if label == "ATK" { 2.0 * sc } else { 1.38 * sc };
            self.push_text_centered(bx, by, label, txt_px, if active { [1.0, 0.94, 0.72, 1.0] } else { ivory });
        }
    }

    /// Toggleable performance budget debug overlay (off by default in release builds; F3 on desktop).
    pub fn build_debug_overlay(&mut self, d: &DebugOverlay) {
        let sc = (self.height / 540.0).clamp(0.78, 1.85);
        let panel_w = 262.0 * sc;
        let panel_h = 140.0 * sc;
        let cx = 16.0 * sc + panel_w * 0.5;
        let cy = 114.0 * sc + panel_h * 0.5;
        self.push_shape(cx, cy, panel_w, panel_h, [0.02, 0.03, 0.05, 0.88], 0.08, 0.0);
        self.push_shape(cx, cy, panel_w, panel_h, [0.34, 0.90, 0.58, 0.45], 0.08, 0.02);

        let lx = 24.0 * sc;
        let px = 1.68 * sc;
        let ok = [0.36, 0.94, 0.58, 0.98];
        let warn = [0.98, 0.76, 0.28, 0.98];
        let bad = [0.98, 0.36, 0.30, 0.98];
        let ivory = [0.96, 0.94, 0.88, 0.96];

        let dc_col = if d.total_draw_calls <= 200 { ok } else { bad };
        let tri_col = if d.visible_triangles <= 1_000_000 { ok } else { warn };
        let gpu_txt = match d.gpu_ms {
            Some(ms) => format!("GPU {:.1}MS", ms),
            None => "GPU N/A".to_string(),
        };

        self.push_text_left(lx, 128.0 * sc, &format!("PERF {}", d.preset_label), px, [0.95, 0.78, 0.40, 0.98]);
        self.push_text_left(lx, 144.0 * sc, &format!("FPS {} CPU {:.1}MS", d.fps.round() as i32, d.cpu_ms), px, ivory);
        self.push_text_left(lx, 160.0 * sc, &gpu_txt, px, ivory);
        self.push_text_left(
            lx,
            176.0 * sc,
            &format!("DC M:{} S:{} H:{} T:{}", d.main_draw_calls, d.shadow_draw_calls, d.hud_draw_calls, d.total_draw_calls),
            px,
            dc_col,
        );
        self.push_text_left(lx, 192.0 * sc, &format!("TRIS {}K", d.visible_triangles / 1000), px, tri_col);
        self.push_text_left(lx, 208.0 * sc, &format!("GRASS {}", d.grass_instances), px, ivory);
        self.push_text_left(lx, 224.0 * sc, &format!("SCALE {:.2}", d.render_scale), px, ivory);
        self.push_text_left(
            lx,
            240.0 * sc,
            &format!("PHYS {:.2}MS A:{} S:{}", d.physics_ms, d.active_bodies, d.sleeping_bodies),
            px,
            if d.colliders_on { [0.22, 0.96, 1.0, 0.98] } else { ivory },
        );
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DebugOverlay {
    pub preset_label: &'static str,
    pub fps: f32,
    pub cpu_ms: f32,
    pub gpu_ms: Option<f32>,
    pub main_draw_calls: u32,
    pub shadow_draw_calls: u32,
    pub hud_draw_calls: u32,
    pub total_draw_calls: u32,
    pub visible_triangles: u64,
    pub grass_instances: u32,
    pub render_scale: f32,
    pub physics_ms: f32,
    pub active_bodies: usize,
    pub sleeping_bodies: usize,
    pub colliders_on: bool,
}
