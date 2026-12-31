use glam::Vec2;

/// Unified input state for desktop (WASD/mouse) and Android multi-touch (joystick + right drag).
#[derive(Debug, Default, Clone)]
pub struct InputState {
    pub move_axis: Vec2,     // x: right, y: forward (-1..1)
    pub look_delta: Vec2,    // accumulated screen pixel drag
    pub sprint: bool,
    pub jump_pressed: bool,
    pub attack_pressed: bool,
    pub key_w: bool,
    pub key_s: bool,
    pub key_a: bool,
    pub key_d: bool,
    pub key_q: bool,
    pub key_e: bool,
    pub key_shift: bool,
    pub joy_vec: Vec2,
    pub joy_touch_id: Option<u64>,
    pub joy_center: Vec2,
    pub look_touch_id: Option<u64>,
    pub last_look_pos: Vec2,
    pub viewport_size: Vec2,
}

impl InputState {
    pub fn on_touch_start(&mut self, id: u64, pos: Vec2, screen_size: Vec2) -> TouchAction {
        self.viewport_size = screen_size;
        let w = screen_size.x.max(1.0);
        let h = screen_size.y.max(1.0);

        // Top-right time cycle button
        if pos.x > w - 165.0 && pos.y < 86.0 {
            return TouchAction::CycleTime;
        }
        // Bottom-right Jump button
        if (pos - Vec2::new(w - 175.0, h - 105.0)).length() < 46.0 {
            self.jump_pressed = true;
            return TouchAction::Button;
        }
        // Bottom-right Attack button
        if (pos - Vec2::new(w - 86.0, h - 105.0)).length() < 52.0 {
            self.attack_pressed = true;
            return TouchAction::Button;
        }
        // Left-side virtual joystick
        if pos.x < w * 0.44 && pos.y > h * 0.30 && self.joy_touch_id.is_none() {
            self.joy_touch_id = Some(id);
            self.joy_center = pos;
            self.joy_vec = Vec2::ZERO;
            return TouchAction::Joystick;
        }
        // Right-side camera drag
        if self.look_touch_id.is_none() {
            self.look_touch_id = Some(id);
            self.last_look_pos = pos;
            return TouchAction::Camera;
        }
        TouchAction::None
    }

    pub fn on_touch_move(&mut self, id: u64, pos: Vec2) {
        if self.joy_touch_id == Some(id) {
            let max_r = 72.0;
            let mut off = pos - self.joy_center;
            if off.length() > max_r {
                off = off.normalize() * max_r;
            }
            self.joy_vec = Vec2::new(off.x / max_r, -off.y / max_r);
        } else if self.look_touch_id == Some(id) {
            self.look_delta += pos - self.last_look_pos;
            self.last_look_pos = pos;
        }
    }

    pub fn on_touch_end(&mut self, id: u64) {
        if self.joy_touch_id == Some(id) {
            self.joy_touch_id = None;
            self.joy_vec = Vec2::ZERO;
        } else if self.look_touch_id == Some(id) {
            self.look_touch_id = None;
        }
    }

    pub fn update_combined(&mut self) {
        let mut kb = Vec2::ZERO;
        if self.key_d {
            kb.x += 1.0;
        }
        if self.key_a {
            kb.x -= 1.0;
        }
        if self.key_w {
            kb.y += 1.0;
        }
        if self.key_s {
            kb.y -= 1.0;
        }
        if kb.length_squared() > 1.0 {
            kb = kb.normalize();
        }
        self.move_axis = if self.joy_vec.length_squared() > 0.0025 {
            self.joy_vec
        } else {
            kb
        };
        self.sprint = self.key_shift || self.joy_vec.length() > 0.85;
    }

    pub fn consume_look(&mut self) -> Vec2 {
        let d = self.look_delta;
        self.look_delta = Vec2::ZERO;
        d
    }

    pub fn consume_jump(&mut self) -> bool {
        let j = self.jump_pressed;
        self.jump_pressed = false;
        j
    }

    pub fn consume_attack(&mut self) -> bool {
        let a = self.attack_pressed;
        self.attack_pressed = false;
        a
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchAction {
    None,
    Joystick,
    Camera,
    Button,
    CycleTime,
}
