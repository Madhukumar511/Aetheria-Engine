/// Reusable mobile/desktop rendering quality presets controlling grass, shadows, view distance, and render scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityPreset {
    Low,
    Medium,
    High,
}

impl Default for QualityPreset {
    fn default() -> Self {
        Self::Medium
    }
}

impl QualityPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "LOW",
            Self::Medium => "MED",
            Self::High => "HIGH",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Low => Self::Medium,
            Self::Medium => Self::High,
            Self::High => Self::Low,
        }
    }

    pub fn grass_density(self) -> f32 {
        match self {
            Self::Low => 0.38,
            Self::Medium => 0.88,
            Self::High => 1.0,
        }
    }

    pub fn grass_distance(self) -> f32 {
        match self {
            Self::Low => 28.0,
            Self::Medium => 56.0,
            Self::High => 70.0,
        }
    }

    pub fn shadow_map_size(self) -> u32 {
        match self {
            Self::Low => 1024,
            Self::Medium => 1024,
            Self::High => 2048,
        }
    }

    pub fn shadow_distance(self) -> f32 {
        match self {
            Self::Low => 38.0,
            Self::Medium => 56.0,
            Self::High => 82.0,
        }
    }

    pub fn view_distance(self) -> f32 {
        match self {
            Self::Low => 115.0,
            Self::Medium => 170.0,
            Self::High => 230.0,
        }
    }

    pub fn base_render_scale(self) -> f32 {
        match self {
            Self::Low => 0.72,
            Self::Medium => 0.88,
            Self::High => 1.0,
        }
    }

    pub fn lod0_dist(self) -> f32 {
        match self {
            Self::Low => 48.0,
            Self::Medium => 78.0,
            Self::High => 110.0,
        }
    }

    pub fn lod1_dist(self) -> f32 {
        match self {
            Self::Low => 92.0,
            Self::Medium => 132.0,
            Self::High => 170.0,
        }
    }
}

/// Auto-adjusting dynamic resolution controller targeting 16.6ms (60 FPS) within [0.70, 1.00].
#[derive(Debug, Clone)]
pub struct DynamicResolution {
    pub scale: f32,
    pub target_ms: f32,
    smoothed_ms: f32,
    cooldown: f32,
}

impl Default for DynamicResolution {
    fn default() -> Self {
        Self::new(0.88)
    }
}

impl DynamicResolution {
    pub fn new(initial: f32) -> Self {
        Self {
            scale: initial.clamp(0.70, 1.0),
            target_ms: 16.6,
            smoothed_ms: 16.6,
            cooldown: 0.0,
        }
    }

    pub fn update(&mut self, frame_ms: f32, dt: f32) -> f32 {
        self.smoothed_ms = self.smoothed_ms * 0.9 + frame_ms.clamp(1.0, 120.0) * 0.1;
        self.cooldown = (self.cooldown - dt).max(0.0);
        if self.cooldown <= 0.0 {
            if self.smoothed_ms > self.target_ms * 1.18 && self.scale > 0.70 {
                self.scale = (self.scale - 0.05).max(0.70);
                self.cooldown = 0.6;
            } else if self.smoothed_ms < self.target_ms * 0.78 && self.scale < 1.0 {
                self.scale = (self.scale + 0.04).min(1.0);
                self.cooldown = 0.9;
            }
        }
        self.scale
    }
}

/// Fixed-timestep physics accumulator with max substep clamp and interpolation alpha.
#[derive(Debug, Clone)]
pub struct FixedTimestep {
    pub step_sec: f32,
    accumulator: f32,
    max_substeps: u32,
}

impl Default for FixedTimestep {
    fn default() -> Self {
        Self {
            step_sec: 1.0 / 60.0,
            accumulator: 0.0,
            max_substeps: 4,
        }
    }
}

impl FixedTimestep {
    pub fn accumulate(&mut self, dt: f32) -> (u32, f32) {
        self.accumulator += dt.clamp(0.0, 0.1);
        let mut steps = 0;
        while self.accumulator >= self.step_sec && steps < self.max_substeps {
            self.accumulator -= self.step_sec;
            steps += 1;
        }
        if steps == self.max_substeps {
            self.accumulator = self.accumulator.min(self.step_sec * 0.5);
        }
        (steps, (self.accumulator / self.step_sec).clamp(0.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_res_stays_clamped_and_adapts() {
        let mut dr = DynamicResolution::new(0.9);
        for _ in 0..80 {
            dr.update(32.0, 0.1);
        }
        assert!(dr.scale >= 0.70 && dr.scale < 0.9);
        for _ in 0..120 {
            dr.update(8.0, 0.1);
        }
        assert!(dr.scale <= 1.0 && dr.scale > 0.75);
    }

    #[test]
    fn fixed_timestep_clamps_spiral_of_death() {
        let mut ft = FixedTimestep::default();
        let (steps, alpha) = ft.accumulate(0.5);
        assert_eq!(steps, 4);
        assert!((0.0..=1.0).contains(&alpha));
    }
}
