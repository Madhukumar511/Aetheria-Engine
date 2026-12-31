use aetheria_core::{InputState, LightingState};
use bytemuck::{Pod, Zeroable};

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

pub struct HudBuilder {
    pub vertices: Vec<HudVertex>,
    width: f32,
    height: f32,
}

impl HudBuilder {
    pub fn new(width: f32, height: f32) -> Self {
        Self {
            vertices: Vec::with_capacity(96),
            width: width.max(1.0),
            height: height.max(1.0),
        }
    }

    fn px_to_ndc(&self, x: f32, y: f32) -> [f32; 2] {
        let nx = (x / self.width) * 2.0 - 1.0;
        let ny = 1.0 - (y / self.height) * 2.0;
        [nx, ny]
    }

    /// Push a screen-pixel rounded rect/circle/ring centered at (cx, cy).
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
        let aspect = w / h.max(1.0);
        let params = [radius, ring_thickness, 0.02, aspect];
        let v0 = HudVertex { pos: p0, uv: [0.0, 1.0], color, params };
        let v1 = HudVertex { pos: p1, uv: [1.0, 1.0], color, params };
        let v2 = HudVertex { pos: p2, uv: [1.0, 0.0], color, params };
        let v3 = HudVertex { pos: p3, uv: [0.0, 0.0], color, params };
        self.vertices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
    }

    pub fn push_circle(&mut self, cx: f32, cy: f32, radius_px: f32, color: [f32; 4]) {
        self.push_shape(cx, cy, radius_px * 2.0, radius_px * 2.0, color, 0.5, 0.0);
    }

    pub fn push_ring(&mut self, cx: f32, cy: f32, radius_px: f32, thickness: f32, color: [f32; 4]) {
        self.push_shape(cx, cy, radius_px * 2.0, radius_px * 2.0, color, 0.5, thickness);
    }

    /// Build sleek minimal native GPU HUD matching the touch hitboxes in `aetheria_core::InputState`.
    pub fn build_default_hud(&mut self, input: &InputState, lighting: &LightingState, fps: f32) {
        let w = self.width;
        let h = self.height;

        // Top-right time-of-day pill button (matches InputState hit region: x > w-165, y < 86)
        let pill_cx = w - 92.0;
        let pill_cy = 44.0;
        self.push_shape(pill_cx, pill_cy, 138.0, 44.0, [0.04, 0.05, 0.07, 0.55], 0.48, 0.0);
        self.push_shape(pill_cx, pill_cy, 138.0, 44.0, [0.95, 0.80, 0.52, 0.36], 0.48, 0.06);
        // Sun/moon indicator dot inside pill
        let orb_col = if lighting.is_day {
            [1.0, 0.78, 0.38, 0.95]
        } else {
            [0.62, 0.80, 1.0, 0.95]
        };
        self.push_circle(pill_cx - 44.0, pill_cy, 10.0, orb_col);
        // 24h daylight progress bar inside pill
        let bar_w = 68.0;
        let frac = (lighting.hours / 24.0).clamp(0.0, 1.0);
        self.push_shape(pill_cx + 16.0, pill_cy, bar_w, 6.0, [1.0, 1.0, 1.0, 0.16], 0.45, 0.0);
        self.push_shape(
            pill_cx + 16.0 - bar_w * 0.5 + (bar_w * frac) * 0.5,
            pill_cy,
            (bar_w * frac).max(6.0),
            6.0,
            orb_col,
            0.45,
            0.0,
        );

        // Top-left minimal FPS health bar (green >= 55, amber >= 30, coral < 30)
        let fps_frac = (fps / 120.0).clamp(0.08, 1.0);
        let fps_col = if fps >= 55.0 {
            [0.32, 0.90, 0.54, 0.92]
        } else if fps >= 30.0 {
            [0.98, 0.76, 0.28, 0.92]
        } else {
            [0.96, 0.36, 0.30, 0.92]
        };
        self.push_shape(72.0, 34.0, 108.0, 18.0, [0.04, 0.05, 0.07, 0.48], 0.45, 0.0);
        self.push_shape(
            26.0 + (92.0 * fps_frac) * 0.5,
            34.0,
            92.0 * fps_frac,
            6.0,
            fps_col,
            0.45,
            0.0,
        );

        // Left virtual joystick (shows actively where player touches, else soft resting ring)
        let (jcx, jcy) = if input.joy_touch_id.is_some() {
            (input.joy_center.x, input.joy_center.y)
        } else {
            (116.0, h - 114.0)
        };
        let active_a = if input.joy_touch_id.is_some() { 0.45 } else { 0.20 };
        self.push_circle(jcx, jcy, 62.0, [0.05, 0.06, 0.09, active_a * 0.55]);
        self.push_ring(jcx, jcy, 62.0, 0.055, [0.95, 0.92, 0.85, active_a]);
        let kx = jcx + input.joy_vec.x * 38.0;
        let ky = jcy - input.joy_vec.y * 38.0;
        self.push_circle(kx, ky, 24.0, [0.96, 0.88, 0.70, active_a + 0.28]);

        // Bottom-right Jump button (matches InputState: (w-175, h-105), r=46)
        let jx = w - 175.0;
        let jy = h - 105.0;
        self.push_circle(jx, jy, 36.0, [0.06, 0.08, 0.11, 0.48]);
        self.push_ring(jx, jy, 36.0, 0.07, [0.78, 0.88, 1.0, 0.58]);
        self.push_circle(jx, jy - 4.0, 8.0, [0.85, 0.92, 1.0, 0.82]);

        // Bottom-right Attack / Strike button (matches InputState: (w-86, h-105), r=52)
        let ax = w - 86.0;
        let ay = h - 105.0;
        self.push_circle(ax, ay, 42.0, [0.22, 0.09, 0.06, 0.54]);
        self.push_ring(ax, ay, 42.0, 0.075, [0.98, 0.68, 0.36, 0.75]);
        self.push_circle(ax, ay, 12.0, [1.0, 0.74, 0.40, 0.85]);
    }
}
