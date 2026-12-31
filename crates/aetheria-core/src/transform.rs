use glam::{Mat4, Quat, Vec3};

/// Local TRS transform with dirty-flag world matrix caching (Godot Node3D-style).
#[derive(Debug, Clone, Copy)]
pub struct Transform3D {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub local_matrix: Mat4,
    pub world_matrix: Mat4,
    pub dirty: bool,
}

impl Default for Transform3D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform3D {
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        local_matrix: Mat4::IDENTITY,
        world_matrix: Mat4::IDENTITY,
        dirty: false,
    };

    pub fn from_pos(position: Vec3) -> Self {
        let mut t = Self::IDENTITY;
        t.position = position;
        t.dirty = true;
        t
    }

    pub fn from_pos_rot_scale(position: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            position,
            rotation,
            scale,
            local_matrix: Mat4::from_scale_rotation_translation(scale, rotation, position),
            world_matrix: Mat4::from_scale_rotation_translation(scale, rotation, position),
            dirty: false,
        }
    }

    pub fn set_position(&mut self, pos: Vec3) {
        self.position = pos;
        self.dirty = true;
    }

    pub fn set_yaw(&mut self, yaw_rad: f32) {
        self.rotation = Quat::from_rotation_y(yaw_rad);
        self.dirty = true;
    }

    pub fn set_scale(&mut self, scale: Vec3) {
        self.scale = scale;
        self.dirty = true;
    }

    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }

    pub fn recompute_local(&mut self) {
        if self.dirty {
            self.local_matrix =
                Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position);
            self.dirty = false;
        }
    }
}
