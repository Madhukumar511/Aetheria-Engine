use aetheria_core::{height_at, normal_at, terrain_color_at};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::f32::consts::TAU;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RawVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct RawMesh {
    pub vertices: Vec<RawVertex>,
    pub indices: Vec<u32>,
}

impl RawMesh {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push_quad_ccw(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        n: Vec3,
        uv0: [f32; 2],
        uv1: [f32; 2],
        uv2: [f32; 2],
        uv3: [f32; 2],
        color: [f32; 4],
    ) {
        let base = self.vertices.len() as u32;
        self.vertices.push(RawVertex { position: p0.to_array(), normal: n.to_array(), uv: uv0, color });
        self.vertices.push(RawVertex { position: p1.to_array(), normal: n.to_array(), uv: uv1, color });
        self.vertices.push(RawVertex { position: p2.to_array(), normal: n.to_array(), uv: uv2, color });
        self.vertices.push(RawVertex { position: p3.to_array(), normal: n.to_array(), uv: uv3, color });
        self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    fn add_cylinder(&mut self, r_bot: f32, r_top: f32, height: f32, y_off: f32, segs: u32, color: [f32; 4]) {
        let base = self.vertices.len() as u32;
        for i in 0..=segs {
            let u = i as f32 / segs as f32;
            let ang = u * TAU;
            let (s, c) = ang.sin_cos();
            let slope = (r_bot - r_top) / height.max(0.01);
            let n = Vec3::new(c, slope, s).normalize().to_array();
            self.vertices.push(RawVertex {
                position: [c * r_bot, y_off, s * r_bot],
                normal: n,
                uv: [u, 0.0],
                color,
            });
            self.vertices.push(RawVertex {
                position: [c * r_top, y_off + height, s * r_top],
                normal: n,
                uv: [u, 1.0],
                color,
            });
        }
        // CCW outward winding for right-handed Y-up
        for i in 0..segs {
            let a = base + i * 2;
            let b = a + 1;
            let c = a + 2;
            let d = a + 3;
            self.indices.extend_from_slice(&[a, b, c, c, b, d]);
        }
    }
}

/// Rolling valley terrain mesh with **verified counter-clockwise upward-facing winding**.
/// (v00 -> v01 -> v10 cross product = (+Z) x (+X) = +Y!)
pub fn build_terrain_mesh(size: f32, res: u32) -> RawMesh {
    let half = size * 0.5;
    let step = size / res as f32;
    let mut m = RawMesh::new();

    for gz in 0..=res {
        for gx in 0..=res {
            let x = -half + gx as f32 * step;
            let z = -half + gz as f32 * step;
            let y = height_at(x, z);
            let n = normal_at(x, z);
            let col = terrain_color_at(x, z, y, n);
            m.vertices.push(RawVertex {
                position: [x, y, z],
                normal: n.to_array(),
                uv: [x * 0.12, z * 0.12],
                color: col,
            });
        }
    }

    let stride = res + 1;
    for gz in 0..res {
        for gx in 0..res {
            let i00 = gz * stride + gx;
            let i10 = i00 + 1;
            let i01 = (gz + 1) * stride + gx;
            let i11 = i01 + 1;
            // CCW viewed from +Y above: (i01 - i00) x (i10 - i00) = (+Z) x (+X) = +Y!
            m.indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
    m
}

/// Terrain mesh whose vertex `color` stores `[dirt, forest, sand, cliff]` biome weights for PBR splatting.
pub fn build_splat_terrain_mesh(size: f32, res: u32) -> RawMesh {
    let half = size * 0.5;
    let step = size / res as f32;
    let mut m = RawMesh::new();

    for gz in 0..=res {
        for gx in 0..=res {
            let x = -half + gx as f32 * step;
            let z = -half + gz as f32 * step;
            let y = height_at(x, z);
            let n = normal_at(x, z);
            let w = aetheria_core::terrain_weights_at(x, z, y, n);
            m.vertices.push(RawVertex {
                position: [x, y, z],
                normal: n.to_array(),
                uv: [x * 0.14, z * 0.14],
                color: w,
            });
        }
    }

    let stride = res + 1;
    for gz in 0..res {
        for gx in 0..res {
            let i00 = gz * stride + gx;
            let i10 = i00 + 1;
            let i01 = (gz + 1) * stride + gx;
            let i11 = i01 + 1;
            m.indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
    m
}

pub fn build_water_plane(size: f32, res: u32, y_level: f32) -> RawMesh {
    let half = size * 0.5;
    let step = size / res as f32;
    let mut m = RawMesh::new();
    for gz in 0..=res {
        for gx in 0..=res {
            let x = -half + gx as f32 * step;
            let z = -half + gz as f32 * step;
            m.vertices.push(RawVertex {
                position: [x, y_level, z],
                normal: [0.0, 1.0, 0.0],
                uv: [gx as f32 / res as f32, gz as f32 / res as f32],
                color: [1.0, 1.0, 1.0, 1.0],
            });
        }
    }
    let stride = res + 1;
    for gz in 0..res {
        for gx in 0..res {
            let i00 = gz * stride + gx;
            let i10 = i00 + 1;
            let i01 = (gz + 1) * stride + gx;
            let i11 = i01 + 1;
            m.indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
    m
}

/// Multi-tier tapered pine tree (real bark + layered dark emerald needle whorls).
pub fn build_pine_tree() -> RawMesh {
    let mut m = RawMesh::new();
    m.add_cylinder(0.32, 0.14, 4.4, -0.2, 8, [0.22, 0.15, 0.10, 1.0]);
    let layers = [
        (2.4, 2.35, 0.25, 3.0),
        (3.8, 1.95, 0.20, 2.9),
        (5.2, 1.50, 0.14, 2.7),
        (6.6, 1.05, 0.06, 2.5),
    ];
    for (idx, (y, rb, rt, h)) in layers.iter().enumerate() {
        let g = 0.20 + idx as f32 * 0.04;
        m.add_cylinder(*rb, *rt, *h, *y, 9, [0.09, g, 0.10, 1.0]);
    }
    m
}

/// Sculpted broadleaf oak tree with spreading canopy tiers.
pub fn build_oak_tree() -> RawMesh {
    let mut m = RawMesh::new();
    m.add_cylinder(0.38, 0.20, 3.8, -0.2, 9, [0.24, 0.17, 0.11, 1.0]);
    let tiers = [
        (2.9, 2.2, 2.8, 1.6, [0.16, 0.26, 0.11, 1.0]),
        (4.1, 2.9, 2.3, 1.8, [0.20, 0.32, 0.13, 1.0]),
        (5.4, 2.3, 0.6, 1.7, [0.24, 0.36, 0.14, 1.0]),
    ];
    for (y, rb, rt, h, col) in tiers {
        m.add_cylinder(rb, rt, h, y, 10, col);
    }
    m
}

/// Tapered volumetric light shaft cone (origin at base y=0, extends up to y=1).
pub fn build_cone_shaft(segs: u32) -> RawMesh {
    let mut m = RawMesh::new();
    m.add_cylinder(0.95, 0.18, 1.0, 0.0, segs, [1.0, 1.0, 1.0, 1.0]);
    m
}

/// Crossed 3-plane grass & shoreline reed star tuft (6 tris, lush from every angle).
pub fn build_grass_tuft() -> RawMesh {
    let mut m = RawMesh::new();
    for k in 0..3 {
        let ang = k as f32 * std::f32::consts::PI / 3.0;
        let rx = ang.cos() * 0.52;
        let rz = ang.sin() * 0.52;
        let tip = Vec3::new(0.0, 1.0, 0.0);
        let p0 = Vec3::new(-rx, 0.0, -rz);
        let p1 = Vec3::new(rx, 0.0, rz);
        let p2 = Vec3::new(rx * 0.45, 1.05, rz * 0.45);
        let p3 = Vec3::new(-rx * 0.45, 1.05, -rz * 0.45);
        m.push_quad_ccw(
            p0,
            p1,
            p2,
            p3,
            tip,
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.36, 0.38, 0.16, 1.0],
        );
    }
    m
}

/// Crossed 3-plane alpha-cutout grass card tuft mapped to `grass_tuft.png` (v=1 roots, v=0 tips).
pub fn build_grass_card_tuft() -> RawMesh {
    let mut m = RawMesh::new();
    for k in 0..3 {
        let ang = k as f32 * std::f32::consts::PI / 3.0;
        let rx = ang.cos() * 0.68;
        let rz = ang.sin() * 0.68;
        let p0 = Vec3::new(-rx, 0.0, -rz);
        let p1 = Vec3::new(rx, 0.0, rz);
        let p2 = Vec3::new(rx, 1.15, rz);
        let p3 = Vec3::new(-rx, 1.15, -rz);
        m.push_quad_ccw(
            p0,
            p1,
            p2,
            p3,
            Vec3::new(0.0, 0.92, 0.0).normalize(),
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        );
    }
    m
}

pub fn build_rock() -> RawMesh {
    let mut m = RawMesh::new();
    m.add_cylinder(1.0, 0.65, 0.75, -0.1, 7, [0.34, 0.31, 0.27, 1.0]);
    m.add_cylinder(0.65, 0.15, 0.45, 0.65, 7, [0.38, 0.35, 0.30, 1.0]);
    m
}

/// Crisp frontier-style hero placeholder facing **-Z forward** (matches `Transform3D::forward()`!).
pub fn build_capsule_hero() -> RawMesh {
    let mut m = RawMesh::new();
    // Boots
    m.add_cylinder(0.18, 0.16, 0.45, 0.0, 8, [0.16, 0.11, 0.08, 1.0]);
    // Coat torso
    m.add_cylinder(0.28, 0.24, 0.92, 0.42, 10, [0.30, 0.18, 0.11, 1.0]);
    // Head
    m.add_cylinder(0.16, 0.15, 0.28, 1.35, 10, [0.76, 0.58, 0.44, 1.0]);
    // Hat brim + crown
    m.add_cylinder(0.38, 0.34, 0.05, 1.58, 12, [0.14, 0.10, 0.08, 1.0]);
    m.add_cylinder(0.18, 0.15, 0.16, 1.63, 10, [0.16, 0.11, 0.08, 1.0]);
    // Rear leather pack / rolled cloak on +Z (back)
    m.push_quad_ccw(
        Vec3::new(-0.18, 0.72, 0.34),
        Vec3::new(0.18, 0.72, 0.34),
        Vec3::new(0.18, 1.24, 0.30),
        Vec3::new(-0.18, 1.24, 0.30),
        Vec3::Z,
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.24, 0.14, 0.09, 1.0],
    );
    // Warm crimson scarf tail trailing slightly on +Z
    m.push_quad_ccw(
        Vec3::new(-0.08, 0.90, 0.38),
        Vec3::new(0.08, 0.90, 0.38),
        Vec3::new(0.06, 1.32, 0.28),
        Vec3::new(-0.06, 1.32, 0.28),
        Vec3::Z,
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.68, 0.16, 0.14, 1.0],
    );
    // Brass belt buckle on -Z (front)
    m.push_quad_ccw(
        Vec3::new(0.07, 0.68, -0.29),
        Vec3::new(-0.07, 0.68, -0.29),
        Vec3::new(-0.07, 0.78, -0.29),
        Vec3::new(0.07, 0.78, -0.29),
        Vec3::NEG_Z,
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.92, 0.76, 0.32, 1.0],
    );
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_triangles_have_upward_geometric_winding() {
        let m = build_terrain_mesh(120.0, 24);
        for tri in m.indices.chunks_exact(3) {
            let a = Vec3::from_array(m.vertices[tri[0] as usize].position);
            let b = Vec3::from_array(m.vertices[tri[1] as usize].position);
            let c = Vec3::from_array(m.vertices[tri[2] as usize].position);
            let geo_n = (b - a).cross(c - a);
            assert!(
                geo_n.y > 0.0,
                "Inverted terrain triangle winding! geo_n={geo_n:?} tri={tri:?}"
            );
        }
    }
}
