use glam::{Vec2, Vec3};

pub const WATER_Y: f32 = -0.15;
pub const LAKE_CENTER: Vec2 = Vec2::new(-36.0, 96.0);
pub const ARENA_CENTER: Vec2 = Vec2::new(-88.0, -12.0);
pub const ARENA_RADIUS: f32 = 24.0;
pub const SPAWN_POS: Vec2 = Vec2::new(0.0, 52.0);

#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn river_x(z: f32) -> f32 {
    22.0 + (z * 0.018).sin() * 18.0 + (z * 0.043).sin() * 6.0
}

#[inline]
pub fn path_x(z: f32) -> f32 {
    (z * 0.024).sin() * 10.0
}

pub fn height_at(x: f32, z: f32) -> f32 {
    let mut h = 2.6_f32;
    h += (x * 0.019 + 0.4).sin() * (z * 0.016 - 0.2).cos() * 3.8;
    h += (x * 0.043 - z * 0.031).sin() * 1.45;
    h += (x * 0.088 + z * 0.072).cos() * 0.48;

    // Gentle mountain rim around outer valley
    let rad = (x * x + z * z).sqrt();
    let rim = ((rad - 110.0) / 110.0).clamp(0.0, 1.0);
    h += rim * rim * 26.0;

    // Flatten spawn meadow
    let sd = (Vec2::new(x, z) - SPAWN_POS).length();
    let sf = 1.0 - smoothstep(10.0, 26.0, sd);
    h = h + (2.2 - h) * (sf * 0.85);

    // Flatten boss arena
    let ad = (Vec2::new(x, z) - ARENA_CENTER).length();
    let af = 1.0 - smoothstep(ARENA_RADIUS - 4.0, ARENA_RADIUS + 12.0, ad);
    h = h + (3.0 - h) * af;

    // Carve winding river bed
    let rd = (x - river_x(z)).abs();
    let r_carve = 1.0 - smoothstep(4.2, 13.5, rd);
    h = h + (-2.2 - h) * r_carve;

    // Carve lake basin
    let ld = (Vec2::new(x, z) - LAKE_CENTER).length();
    let l_carve = 1.0 - smoothstep(24.0, 42.0, ld);
    h = h + (-2.6 - h) * l_carve;

    h
}

/// Exact upward-pointing analytic gradient normal (guaranteed `y > 0.0`).
pub fn normal_at(x: f32, z: f32) -> Vec3 {
    let e = 0.5;
    let h_l = height_at(x - e, z);
    let h_r = height_at(x + e, z);
    let h_d = height_at(x, z - e);
    let h_u = height_at(x, z + e);
    Vec3::new(h_l - h_r, 2.0 * e, h_d - h_u).normalize()
}

/// Compute biome vertex color matching RDR2 golden-hour meadow, pine floor, trail, shore, and cliff.
pub fn terrain_color_at(x: f32, z: f32, h: f32, n: Vec3) -> [f32; 4] {
    let slope = (1.0 - n.y.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let rock_w = smoothstep(0.18, 0.42, slope);

    let rd = (x - river_x(z)).abs();
    let ld = (Vec2::new(x, z) - LAKE_CENTER).length();
    let shore_w = (1.0 - smoothstep(4.8, 11.5, rd))
        .max(1.0 - smoothstep(30.0, 42.0, ld))
        .max(1.0 - smoothstep(-0.2, 1.1, h));

    let forest_n = (x * 0.032).sin() * (z * 0.028).cos() * 0.5 + 0.5;
    let forest_w = smoothstep(0.52, 0.78, forest_n) * (1.0 - shore_w) * (1.0 - rock_w);

    let path_d = (x - path_x(z)).abs();
    let dirt_w = (1.0 - smoothstep(1.8, 4.2, path_d)) * (1.0 - rock_w) * (1.0 - shore_w);

    let grass = Vec3::new(0.24, 0.27, 0.12);
    let forest = Vec3::new(0.14, 0.18, 0.09);
    let dirt = Vec3::new(0.32, 0.24, 0.16);
    let sand = Vec3::new(0.46, 0.39, 0.28);
    let cliff = Vec3::new(0.28, 0.26, 0.23);

    let c = grass
        .lerp(forest, forest_w * 0.8)
        .lerp(dirt, dirt_w * 0.88)
        .lerp(sand, shore_w * 0.92)
        .lerp(cliff, rock_w);

    [c.x, c.y, c.z, 1.0]
}

/// Biome splat weights `[dirt, forest, sand, cliff]` (grass = 1 - sum) for PBR terrain textures.
pub fn terrain_weights_at(x: f32, z: f32, h: f32, n: Vec3) -> [f32; 4] {
    let slope = (1.0 - n.y.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let rock_w = smoothstep(0.18, 0.42, slope);

    let rd = (x - river_x(z)).abs();
    let ld = (Vec2::new(x, z) - LAKE_CENTER).length();
    let shore_w = (1.0 - smoothstep(4.8, 11.5, rd))
        .max(1.0 - smoothstep(30.0, 42.0, ld))
        .max(1.0 - smoothstep(-0.2, 1.1, h));

    let forest_n = (x * 0.032).sin() * (z * 0.028).cos() * 0.5 + 0.5;
    let forest_w = smoothstep(0.50, 0.78, forest_n) * (1.0 - shore_w) * (1.0 - rock_w);

    let path_d = (x - path_x(z)).abs();
    let dirt_w = (1.0 - smoothstep(1.8, 4.4, path_d)) * (1.0 - rock_w) * (1.0 - shore_w);

    [dirt_w, forest_w, shore_w, rock_w]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_normals_always_point_upward() {
        for z in (-120..=120).step_by(12) {
            for x in (-120..=120).step_by(12) {
                let n = normal_at(x as f32, z as f32);
                assert!(n.y > 0.05, "Normal pointed down at ({x},{z}): {n:?}");
            }
        }
    }
}
