use crate::terrain_math::smoothstep;
use glam::Vec3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimePhase {
    Night,
    Dawn,
    Morning,
    Midday,
    Afternoon,
    GoldenHour,
    Dusk,
}

impl TimePhase {
    pub fn label(self) -> &'static str {
        match self {
            Self::Night => "NIGHT",
            Self::Dawn => "DAWN",
            Self::Morning => "MORNING",
            Self::Midday => "MIDDAY",
            Self::Afternoon => "AFTERNOON",
            Self::GoldenHour => "GOLDEN HOUR",
            Self::Dusk => "DUSK",
        }
    }
}

/// Complete physical lighting snapshot shared across sky, PBR, shadow, water, and shafts.
#[derive(Debug, Clone, Copy)]
pub struct LightingState {
    pub hours: f32,
    pub phase: TimePhase,
    pub is_day: bool,
    pub day_factor: f32,
    pub golden_factor: f32,
    pub sun_dir: Vec3,
    pub moon_dir: Vec3,
    pub light_dir: Vec3,
    pub light_color: Vec3,
    pub light_intensity: f32,
    pub sky_top: Vec3,
    pub sky_horizon: Vec3,
    pub ground_bounce: Vec3,
    pub hemi_intensity: f32,
    pub fog_color: Vec3,
    pub fog_density: f32,
    pub shaft_color: Vec3,
    pub shaft_opacity: f32,
    pub exposure: f32,
}

/// Dynamic 24-hour atmosphere matching moody RDR2 golden-hour and silver-blue moonlight.
#[derive(Debug, Clone)]
pub struct DayCycle {
    pub hours: f32,
    pub auto_speed: f32, // hours per second (0 = paused)
}

impl Default for DayCycle {
    fn default() -> Self {
        Self {
            hours: 17.6833, // 17:41 Golden Hour matching reference screenshot
            auto_speed: 1.0 / 60.0, // 1 in-game minute per real second
        }
    }
}

impl DayCycle {
    pub fn tick(&mut self, dt: f32) {
        if self.auto_speed != 0.0 {
            self.hours = (self.hours + dt * self.auto_speed).rem_euclid(24.0);
        }
    }

    pub fn set_hours(&mut self, h: f32) {
        self.hours = h.rem_euclid(24.0);
    }

    pub fn phase(&self) -> TimePhase {
        let h = self.hours;
        if h < 5.0 {
            TimePhase::Night
        } else if h < 7.0 {
            TimePhase::Dawn
        } else if h < 11.0 {
            TimePhase::Morning
        } else if h < 14.0 {
            TimePhase::Midday
        } else if h < 17.2 {
            TimePhase::Afternoon
        } else if h < 19.4 {
            TimePhase::GoldenHour
        } else if h < 21.0 {
            TimePhase::Dusk
        } else {
            TimePhase::Night
        }
    }

    pub fn sample(&self) -> LightingState {
        let h = self.hours;
        let a = (h - 6.0) / 13.0 * std::f32::consts::PI;
        let sun_dir = Vec3::new(a.cos() * 0.86, a.sin() * 1.08 - 0.05, 0.44).normalize();
        let moon_dir = Vec3::new(
            -sun_dir.x * 0.9,
            (sun_dir.y.abs() * 0.72 + 0.30).max(0.28),
            -sun_dir.z * 0.9,
        )
        .normalize();

        let is_day = sun_dir.y > -0.04;
        let light_dir = if is_day { sun_dir } else { moon_dir };
        let day_f = smoothstep(-0.08, 0.28, sun_dir.y);
        let dawn = smoothstep(5.0, 6.2, h) * (1.0 - smoothstep(7.2, 8.8, h));
        let dusk = smoothstep(0.46, 0.03, (sun_dir.y - 0.06).abs())
            * if sun_dir.y > -0.22 { 1.0 } else { 0.0 }
            * (1.0 - dawn * 0.7);
        let twi = smoothstep(18.8, 19.9, h) * (1.0 - smoothstep(20.6, 21.8, h));
        let gold = dusk.max(dawn * 0.75);

        let (light_color, light_intensity) = if is_day {
            let warm = Vec3::new(1.0, 0.62, 0.28)
                .lerp(Vec3::new(1.0, 0.94, 0.84), smoothstep(0.08, 0.58, sun_dir.y))
                .lerp(Vec3::new(0.98, 0.68, 0.52), dawn * 0.65);
            let inten = (2.35 + 0.55 * day_f + 0.50 * gold) * smoothstep(-0.04, 0.18, sun_dir.y);
            (warm, inten)
        } else {
            (Vec3::new(0.60, 0.77, 1.0), 0.85)
        };

        let sky_top = Vec3::new(0.04, 0.08, 0.16)
            .lerp(Vec3::new(0.18, 0.34, 0.54), day_f)
            .lerp(Vec3::new(0.24, 0.32, 0.44), dusk * 0.62)
            .lerp(Vec3::new(0.22, 0.20, 0.36), twi * 0.62);

        let sky_horizon = Vec3::new(0.07, 0.12, 0.22)
            .lerp(Vec3::new(0.54, 0.60, 0.64), day_f)
            .lerp(Vec3::new(0.78, 0.54, 0.32), dusk * 0.76)
            .lerp(Vec3::new(0.76, 0.52, 0.44), dawn * 0.70)
            .lerp(Vec3::new(0.34, 0.26, 0.38), twi * 0.64);

        let ground_bounce = Vec3::new(0.06, 0.09, 0.14).lerp(Vec3::new(0.16, 0.14, 0.10), day_f);
        let fog_density = (0.0076 * (1.0 - day_f) + 0.0028 * day_f).max(0.0028) + gold * 0.0028;
        let hemi_intensity = 0.22 + 0.28 * day_f;
        let shaft_color = if is_day {
            light_color
        } else {
            Vec3::new(0.58, 0.78, 1.0)
        };
        let shaft_opacity = if is_day { 0.15 + gold * 0.16 } else { 0.18 };
        let exposure = (0.72 + (1.0 - day_f) * 0.10 + gold * 0.02).clamp(0.68, 0.88);

        LightingState {
            hours: h,
            phase: self.phase(),
            is_day,
            day_factor: day_f,
            golden_factor: gold,
            sun_dir,
            moon_dir,
            light_dir,
            light_color,
            light_intensity,
            sky_top,
            sky_horizon,
            ground_bounce,
            hemi_intensity,
            fog_color: sky_horizon,
            fog_density,
            shaft_color,
            shaft_opacity,
            exposure,
        }
    }
}
