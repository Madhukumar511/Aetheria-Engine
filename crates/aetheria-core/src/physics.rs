use glam::{Vec2, Vec3};

/// Reusable 2D XZ solid collider for trees, boulders, props, buildings, vehicles, and actors.
#[derive(Debug, Clone, Copy)]
pub enum Collider2D {
    Circle { center: Vec2, radius: f32 },
    /// Oriented bounding box rotated by `yaw` (radians around +Y, matching `Transform3D`).
    Obb {
        center: Vec2,
        half_extents: Vec2,
        yaw: f32,
    },
}

impl Collider2D {
    /// Returns true if a circle at `pos` with `radius` overlaps this solid collider.
    pub fn overlaps_circle(&self, pos: Vec2, radius: f32) -> bool {
        match *self {
            Self::Circle { center, radius: r } => (pos - center).length_squared() < (r + radius) * (r + radius),
            Self::Obb { center, half_extents, yaw } => {
                let (s, c) = yaw.sin_cos();
                let rel = pos - center;
                // Transform world offset into OBB local frame (inverse of Y-axis rotation)
                let local = Vec2::new(rel.x * c - rel.y * s, rel.x * s + rel.y * c);
                let closest = local.clamp(-half_extents, half_extents);
                (local - closest).length_squared() < radius * radius
            }
        }
    }

    /// Push a circle at `pos` (with `radius`) cleanly outside this collider.
    pub fn push_out_circle(&self, pos: Vec2, radius: f32) -> Vec2 {
        match *self {
            Self::Circle { center, radius: r } => {
                let delta = pos - center;
                let min_d = r + radius;
                let d2 = delta.length_squared();
                if d2 < min_d * min_d {
                    let d = d2.sqrt();
                    let n = if d > 1e-4 { delta / d } else { Vec2::X };
                    center + n * min_d
                } else {
                    pos
                }
            }
            Self::Obb { center, half_extents, yaw } => {
                let (s, c) = yaw.sin_cos();
                let rel = pos - center;
                // World -> local (inverse Y rotation: x' = x*c - z*s, z' = x*s + z*c)
                let local = Vec2::new(rel.x * c - rel.y * s, rel.x * s + rel.y * c);
                let closest = local.clamp(-half_extents, half_extents);
                let diff = local - closest;
                let d2 = diff.length_squared();

                let new_local = if d2 > 1e-6 {
                    if d2 < radius * radius {
                        closest + diff.normalize() * radius
                    } else {
                        return pos;
                    }
                } else {
                    // Center is strictly inside OBB: eject along shallowest axis
                    let px = half_extents.x - local.x.abs();
                    let pz = half_extents.y - local.y.abs();
                    if px < pz {
                        let sign = if local.x >= 0.0 { 1.0 } else { -1.0 };
                        Vec2::new(sign * (half_extents.x + radius), local.y)
                    } else {
                        let sign = if local.y >= 0.0 { 1.0 } else { -1.0 };
                        Vec2::new(local.x, sign * (half_extents.y + radius))
                    }
                };

                // Local -> world (forward Y rotation: x = lx*c + lz*s, z = -lx*s + lz*c)
                let world_rel = Vec2::new(
                    new_local.x * c + new_local.y * s,
                    -new_local.x * s + new_local.y * c,
                );
                center + world_rel
            }
        }
    }
}

/// Reusable dynamic grass-flattening sphere (keeps grass blades outside vehicles, actors, and wheels).
#[derive(Debug, Clone, Copy, Default)]
pub struct GrassCrushZone {
    pub center: Vec3,
    pub radius: f32,
}

impl GrassCrushZone {
    pub fn new(center: Vec3, radius: f32) -> Self {
        Self { center, radius }
    }

    pub fn to_array(self) -> [f32; 4] {
        [self.center.x, self.center.y, self.center.z, self.radius]
    }
}

/// Shared colored line vertex for single-draw-call wireframe debug rendering (`LineList`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DebugLineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

/// Build 2–3 overlapping crush spheres along a vehicle/car chassis so no grass ever enters the cabin or hood.
pub fn vehicle_grass_crush_zones(center: Vec3, yaw: f32, half_length: f32, half_width: f32) -> [GrassCrushZone; 2] {
    let fwd = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
    let off = (half_length * 0.55).max(0.5);
    let rad = (half_width + 0.65).max(1.2);
    [
        GrassCrushZone::new(center + fwd * off, rad),
        GrassCrushZone::new(center - fwd * off, rad),
    ]
}

/// Engine-level XZ collision world preventing entities from passing through solid models and buildings.
#[derive(Debug, Default, Clone)]
pub struct CollisionWorld {
    colliders: Vec<Collider2D>,
    /// Indices of solid structures/buildings/vehicles where static grass should never spawn.
    no_grass_indices: Vec<usize>,
}

impl CollisionWorld {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_circle(&mut self, center: Vec2, radius: f32, block_grass: bool) {
        let idx = self.colliders.len();
        self.colliders.push(Collider2D::Circle { center, radius });
        if block_grass {
            self.no_grass_indices.push(idx);
        }
    }

    pub fn add_obb(&mut self, center: Vec2, half_extents: Vec2, yaw: f32, block_grass: bool) {
        let idx = self.colliders.len();
        self.colliders.push(Collider2D::Obb {
            center,
            half_extents,
            yaw,
        });
        if block_grass {
            self.no_grass_indices.push(idx);
        }
    }

    pub fn len(&self) -> usize {
        self.colliders.len()
    }

    pub fn is_empty(&self) -> bool {
        self.colliders.is_empty()
    }

    /// Returns true if a point sits inside or near any grass-excluding structure/vehicle footprint.
    pub fn blocks_grass(&self, pos: Vec2, pad: f32) -> bool {
        self.no_grass_indices
            .iter()
            .any(|&i| self.colliders[i].overlaps_circle(pos, pad))
    }

    /// Resolve horizontal penetration with multiple iterations so corners and tight gaps stay solid.
    pub fn resolve_circle(&self, mut pos: Vec2, radius: f32) -> Vec2 {
        for _ in 0..3 {
            let mut moved = false;
            for c in &self.colliders {
                let next = c.push_out_circle(pos, radius);
                if (next - pos).length_squared() > 1e-8 {
                    pos = next;
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circle_and_rotated_obb_block_penetration() {
        let mut world = CollisionWorld::new();
        // Tree trunk at (10, 0) radius 1.0
        world.add_circle(Vec2::new(10.0, 0.0), 1.0, false);
        // Building OBB at (0, 0) half=(4, 2) rotated 45 deg
        let yaw = std::f32::consts::FRAC_PI_4;
        world.add_obb(Vec2::ZERO, Vec2::new(4.0, 2.0), yaw, true);

        // Try to walk directly into tree center
        let r_tree = world.resolve_circle(Vec2::new(10.2, 0.1), 0.45);
        assert!((r_tree - Vec2::new(10.0, 0.0)).length() >= 1.44);

        // Try to walk directly into rotated building interior
        let r_bldg = world.resolve_circle(Vec2::new(0.4, 0.2), 0.45);
        assert!(!world.blocks_grass(r_bldg, 0.40), "Actor remained stuck inside building OBB: {r_bldg:?}");
        assert!(world.blocks_grass(Vec2::ZERO, 0.1), "Building footprint should block grass spawning");
        assert!(!world.blocks_grass(Vec2::new(10.0, 0.0), 0.1), "Small tree trunk shouldn't clear surrounding grass");
    }

    #[test]
    fn vehicle_crush_zones_cover_chassis_length() {
        let zones = vehicle_grass_crush_zones(Vec3::new(0.0, 0.0, 0.0), 0.0, 2.4, 1.0);
        assert!(zones[0].center.z < -1.0);
        assert!(zones[1].center.z > 1.0);
        assert!(zones[0].radius >= 1.6);
    }
}
