//! Aetheria game content/logic for the native rebuild.
//! Engine crates stay reusable: no Wade/boss/quest names belong there.
//! Values mirror game_data/*.toml translated from Twin-Worlds HEAD 155b42e.

pub mod lighting {
    pub const DEFAULT_TIME_HOURS: f32 = 17.55;
    pub const SUN_COLOR: [f32; 3] = [0.965, 0.812, 0.573];
    pub const SUN_INTENSITY_BASE: f32 = 2.85;
    pub const SUN_PHONE_MULTIPLIER: f32 = 1.15;
    pub const HEMI_PHONE_MULTIPLIER: f32 = 0.8;
    pub const FOG_NEAR_GOLDEN: f32 = 118.0;
    pub const FOG_FAR_GOLDEN: f32 = 740.0;
    pub const EXPOSURE_MIN_PHONE: f32 = 0.60;
    pub const EXPOSURE_MAX_PHONE: f32 = 0.80;
    pub const SHADOW_BIAS: f32 = -0.00042;
    pub const SHADOW_NORMAL_BIAS: f32 = 0.032;
}

pub mod hero {
    pub const WALK_SPEED: f32 = 3.1;
    pub const SPRINT_SPEED: f32 = 6.7;
    pub const CROUCH_SPEED: f32 = 1.7;
    pub const SWIM_SPEED: f32 = 2.25;
    pub const WATER_SPEED_FACTOR: f32 = 0.48;
    pub const CAPSULE_RADIUS: f32 = 0.42;
    pub const CAPSULE_HEIGHT: f32 = 1.76;
    pub const STEP_OFFSET: f32 = 0.35;
    pub const MAX_SLOPE_DEG: f32 = 45.0;
    pub const JUMP_VELOCITY: f32 = 7.7;
    pub const JUMP_BUFFER_S: f32 = 0.16;
    pub const COYOTE_S: f32 = 0.12;
}

pub mod world {
    pub const SPAWN_WADE: [f32; 2] = [0.0, 58.0];
    pub const SPAWN_CAR: [f32; 2] = [4.8, 50.2];
    pub const SPAWN_HORSE: [f32; 2] = [-9.2, 52.8];
    pub const BOSS_ARENA: [f32; 2] = [-132.0, -2.0];
    pub const BOSS_ARENA_RADIUS: f32 = 34.0;
    pub const BOSS_HP: u32 = 1200;
    pub const GOLD_NUGGETS: u32 = 8;
    pub const WATER_LEVEL: f32 = -0.22;
}

pub mod controls {
    pub const JOYSTICK_DEADZONE: f32 = 0.12;
    pub const JOYSTICK_CURVE_EXPONENT: f32 = 1.32;
    pub const GAMEPAD_DEADZONE: f32 = 0.14;
}

#[cfg(test)]
mod tests {
    #[test]
    fn spawn_car_horse_not_overlapping() {
        let dx = super::world::SPAWN_CAR[0] - super::world::SPAWN_HORSE[0];
        let dz = super::world::SPAWN_CAR[1] - super::world::SPAWN_HORSE[1];
        assert!((dx * dx + dz * dz).sqrt() > 10.0);
    }
}
