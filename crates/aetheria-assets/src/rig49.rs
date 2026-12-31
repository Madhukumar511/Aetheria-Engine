use crate::gltf_loader::{
    AnimChannel, AnimClip, AnimOutput, LoadedModel, LoadedSkinnedModel, NodeTRS, SkinData,
    SkinnedPrimitive, SkinnedVertex,
};
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;
use std::f32::consts::TAU;

pub const RIG_BONE_COUNT: usize = 49;

/// Creature archetype controlling A-pose weight regions and procedural clip motion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigArchetype {
    HeroHumanoid,
    HeavyBrute,
    WingedWyvern,
}

// 49-bone humanoid/creature skeleton layout (indices 0..49).
const B_ROOT: usize = 0;
const B_HIPS: usize = 1;
const B_SPINE1: usize = 2;
const B_SPINE2: usize = 3;
const B_CHEST: usize = 4;
const B_NECK: usize = 5;
const B_HEAD: usize = 6;
const B_HEAD_TIP: usize = 7;

const B_L_CLAV: usize = 8;
const B_L_UPARM: usize = 9;
const B_L_FOREARM: usize = 10;
const B_L_HAND: usize = 11;
const B_L_FINGERS: [usize; 4] = [12, 13, 14, 15]; // 4 finger/claw groups

const B_R_CLAV: usize = 16;
const B_R_UPARM: usize = 17;
const B_R_FOREARM: usize = 18;
const B_R_HAND: usize = 19;
const B_R_FINGERS: [usize; 4] = [20, 21, 22, 23];

const B_L_THIGH: usize = 24;
const B_L_SHIN: usize = 25;
const B_L_FOOT: usize = 26;
const B_L_TOE: usize = 27;

const B_R_THIGH: usize = 28;
const B_R_SHIN: usize = 29;
const B_R_FOOT: usize = 30;
const B_R_TOE: usize = 31;

// Secondary/tail/wing/cloak/plate chains (indices 32..49 -> total 49 bones!)
const B_TAIL: [usize; 5] = [32, 33, 34, 35, 36];
const B_L_WING: [usize; 4] = [37, 38, 39, 40];
const B_R_WING: [usize; 4] = [41, 42, 43, 44];
const B_CLOAK_L: usize = 45;
const B_CLOAK_R: usize = 46;
const B_JAW: usize = 47;
const B_WEAPON_R: usize = 48;

fn build_49_bone_rest(height: f32, half_w: f32, arch: RigArchetype) -> (Vec<Option<usize>>, Vec<Vec3>) {
    let mut parents: Vec<Option<usize>> = vec![None; RIG_BONE_COUNT];
    let mut world_pos: Vec<Vec3> = vec![Vec3::ZERO; RIG_BONE_COUNT];

    let s = height;
    let shoulder_x = match arch {
        RigArchetype::WingedWyvern => half_w * 0.34,
        RigArchetype::HeavyBrute => half_w * 0.42,
        RigArchetype::HeroHumanoid => half_w * 0.32,
    };
    let hip_x = half_w * 0.16;
    let hip_y = s * 0.50;
    let chest_y = s * 0.72;
    let sh_y = s * 0.79;

    // Core spine
    parents[B_ROOT] = None;
    world_pos[B_ROOT] = Vec3::ZERO;
    parents[B_HIPS] = Some(B_ROOT);
    world_pos[B_HIPS] = Vec3::new(0.0, hip_y, 0.0);
    parents[B_SPINE1] = Some(B_HIPS);
    world_pos[B_SPINE1] = Vec3::new(0.0, s * 0.58, 0.0);
    parents[B_SPINE2] = Some(B_SPINE1);
    world_pos[B_SPINE2] = Vec3::new(0.0, s * 0.65, 0.0);
    parents[B_CHEST] = Some(B_SPINE2);
    world_pos[B_CHEST] = Vec3::new(0.0, chest_y, 0.0);
    parents[B_NECK] = Some(B_CHEST);
    world_pos[B_NECK] = Vec3::new(0.0, s * 0.83, 0.0);
    parents[B_HEAD] = Some(B_NECK);
    world_pos[B_HEAD] = Vec3::new(0.0, s * 0.90, 0.0);
    parents[B_HEAD_TIP] = Some(B_HEAD);
    world_pos[B_HEAD_TIP] = Vec3::new(0.0, s * 0.99, 0.0);

    // Left arm (-X in character -Z-forward space)
    parents[B_L_CLAV] = Some(B_CHEST);
    world_pos[B_L_CLAV] = Vec3::new(-shoulder_x * 0.5, sh_y, 0.0);
    parents[B_L_UPARM] = Some(B_L_CLAV);
    world_pos[B_L_UPARM] = Vec3::new(-shoulder_x, sh_y - s * 0.02, 0.0);
    parents[B_L_FOREARM] = Some(B_L_UPARM);
    world_pos[B_L_FOREARM] = Vec3::new(-half_w * 0.62, s * 0.63, 0.0);
    parents[B_L_HAND] = Some(B_L_FOREARM);
    world_pos[B_L_HAND] = Vec3::new(-half_w * 0.86, s * 0.49, 0.0);
    for (k, &fi) in B_L_FINGERS.iter().enumerate() {
        parents[fi] = Some(B_L_HAND);
        world_pos[fi] = world_pos[B_L_HAND] + Vec3::new(-0.04 * s, -0.02 * s, (k as f32 - 1.5) * 0.012 * s);
    }

    // Right arm (+X)
    parents[B_R_CLAV] = Some(B_CHEST);
    world_pos[B_R_CLAV] = Vec3::new(shoulder_x * 0.5, sh_y, 0.0);
    parents[B_R_UPARM] = Some(B_R_CLAV);
    world_pos[B_R_UPARM] = Vec3::new(shoulder_x, sh_y - s * 0.02, 0.0);
    parents[B_R_FOREARM] = Some(B_R_UPARM);
    world_pos[B_R_FOREARM] = Vec3::new(half_w * 0.62, s * 0.63, 0.0);
    parents[B_R_HAND] = Some(B_R_FOREARM);
    world_pos[B_R_HAND] = Vec3::new(half_w * 0.86, s * 0.49, 0.0);
    for (k, &fi) in B_R_FINGERS.iter().enumerate() {
        parents[fi] = Some(B_R_HAND);
        world_pos[fi] = world_pos[B_R_HAND] + Vec3::new(0.04 * s, -0.02 * s, (k as f32 - 1.5) * 0.012 * s);
    }

    // Legs
    parents[B_L_THIGH] = Some(B_HIPS);
    world_pos[B_L_THIGH] = Vec3::new(-hip_x, hip_y - s * 0.02, 0.0);
    parents[B_L_SHIN] = Some(B_L_THIGH);
    world_pos[B_L_SHIN] = Vec3::new(-hip_x * 1.05, s * 0.27, 0.0);
    parents[B_L_FOOT] = Some(B_L_SHIN);
    world_pos[B_L_FOOT] = Vec3::new(-hip_x * 1.1, s * 0.06, 0.0);
    parents[B_L_TOE] = Some(B_L_FOOT);
    world_pos[B_L_TOE] = Vec3::new(-hip_x * 1.1, s * 0.02, -0.08 * s);

    parents[B_R_THIGH] = Some(B_HIPS);
    world_pos[B_R_THIGH] = Vec3::new(hip_x, hip_y - s * 0.02, 0.0);
    parents[B_R_SHIN] = Some(B_R_THIGH);
    world_pos[B_R_SHIN] = Vec3::new(hip_x * 1.05, s * 0.27, 0.0);
    parents[B_R_FOOT] = Some(B_R_SHIN);
    world_pos[B_R_FOOT] = Vec3::new(hip_x * 1.1, s * 0.06, 0.0);
    parents[B_R_TOE] = Some(B_R_FOOT);
    world_pos[B_R_TOE] = Vec3::new(hip_x * 1.1, s * 0.02, -0.08 * s);

    // Tail chain (+Z behind creature)
    let mut prev = B_HIPS;
    for (k, &ti) in B_TAIL.iter().enumerate() {
        parents[ti] = Some(prev);
        world_pos[ti] = Vec3::new(0.0, hip_y - k as f32 * 0.04 * s, (k + 1) as f32 * 0.08 * s);
        prev = ti;
    }

    // Wings (used prominently on WingedWyvern)
    let mut prev_l = B_CHEST;
    let mut prev_r = B_CHEST;
    for k in 0..4 {
        let f = (k + 1) as f32;
        parents[B_L_WING[k]] = Some(prev_l);
        world_pos[B_L_WING[k]] = Vec3::new(-shoulder_x - f * half_w * 0.19, chest_y + f * 0.04 * s, 0.06 * s);
        prev_l = B_L_WING[k];

        parents[B_R_WING[k]] = Some(prev_r);
        world_pos[B_R_WING[k]] = Vec3::new(shoulder_x + f * half_w * 0.19, chest_y + f * 0.04 * s, 0.06 * s);
        prev_r = B_R_WING[k];
    }

    parents[B_CLOAK_L] = Some(B_HIPS);
    world_pos[B_CLOAK_L] = Vec3::new(-hip_x * 1.2, s * 0.34, 0.08 * s);
    parents[B_CLOAK_R] = Some(B_HIPS);
    world_pos[B_CLOAK_R] = Vec3::new(hip_x * 1.2, s * 0.34, 0.08 * s);
    parents[B_JAW] = Some(B_HEAD);
    world_pos[B_JAW] = Vec3::new(0.0, s * 0.86, -0.06 * s);
    parents[B_WEAPON_R] = Some(B_R_HAND);
    world_pos[B_WEAPON_R] = world_pos[B_R_HAND] + Vec3::new(0.0, -0.02 * s, -0.08 * s);

    (parents, world_pos)
}

fn dist_to_segment(p: Vec3, a: Vec3, b: Vec3) -> (f32, f32) {
    let ab = b - a;
    let len2 = ab.length_squared().max(1e-6);
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    let closest = a + ab * t;
    ((p - closest).length(), t)
}

fn assign_vertex_weights(pos: Vec3, height: f32, half_w: f32, arch: RigArchetype) -> ([u32; 4], [f32; 4]) {
    let h = height.max(0.01);
    let yn = (pos.y / h).clamp(0.0, 1.0);
    let ax = pos.x.abs();
    let is_left = pos.x < 0.0;

    // Diagonal A-pose arm axis keeps wide duster coats / tunics anchored to torso & thighs!
    let (sh_x, sh_y, hand_x, hand_y, arm_r, arm_min_y, arm_max_z) = match arch {
        RigArchetype::HeroHumanoid => (0.145 * h, 0.77 * h, half_w * 0.90, 0.48 * h, 0.088 * h, 0.43, 0.16 * h),
        RigArchetype::HeavyBrute => (0.20 * h, 0.76 * h, half_w * 0.95, 0.36 * h, 0.18 * h, 0.30, 0.24 * h),
        RigArchetype::WingedWyvern => (0.17 * h, 0.72 * h, half_w * 0.44, 0.46 * h, 0.11 * h, 0.43, 0.16 * h),
    };
    let sh_pt = Vec3::new(sh_x, sh_y, 0.0);
    let hand_pt = Vec3::new(hand_x, hand_y, 0.0);
    let ap = Vec3::new(ax, pos.y, pos.z);
    let (arm_dist, arm_t) = dist_to_segment(ap, sh_pt, hand_pt);
    let min_arm_x = sh_x + (hand_x - sh_x) * ((sh_y - pos.y) / (sh_y - hand_y).max(0.01)).clamp(0.0, 1.0);

    let (b0, b1, t) = if arch == RigArchetype::WingedWyvern && ax > half_w * 0.36 && yn > 0.56 {
        // Upper wing membrane & leading spar only (lower arms stay attached to torso!)
        let wt = ((ax - half_w * 0.36) / (half_w * 0.64).max(0.05)).clamp(0.0, 1.0);
        let chain = if is_left { B_L_WING } else { B_R_WING };
        let seg = (wt * 3.0).floor() as usize;
        let frac = (wt * 3.0).fract();
        (chain[seg.min(3)], chain[(seg + 1).min(3)], frac)
    } else if arch == RigArchetype::WingedWyvern && pos.z < -0.14 * h && yn < 0.56 {
        // Wyvern swept-back tail binds cleanly to B_TAIL instead of tearing with the legs!
        let tt = ((-pos.z - 0.14 * h) / (0.28 * h)).clamp(0.0, 1.0);
        let seg = (tt * 4.0).floor() as usize;
        let frac = (tt * 4.0).fract();
        (B_TAIL[seg.min(4)], B_TAIL[(seg + 1).min(4)], frac)
    } else if yn > 0.83 {
        let f = ((yn - 0.83) / 0.17).clamp(0.0, 1.0);
        (B_NECK, B_HEAD, f)
    } else if arch != RigArchetype::WingedWyvern
        && yn > arm_min_y
        && yn < 0.81
        && ax > min_arm_x - arm_r * 0.55
        && arm_dist < arm_r
        && pos.z.abs() < arm_max_z
    {
        // Clean diagonal A-pose arms only — coat tails/skirts fall safely to torso/thighs below!
        if is_left {
            if arm_t < 0.46 {
                (B_L_UPARM, B_L_FOREARM, arm_t / 0.46)
            } else {
                (B_L_FOREARM, B_L_HAND, ((arm_t - 0.46) / 0.54).clamp(0.0, 1.0))
            }
        } else if arm_t < 0.46 {
            (B_R_UPARM, B_R_FOREARM, arm_t / 0.46)
        } else {
            (B_R_FOREARM, B_R_HAND, ((arm_t - 0.46) / 0.54).clamp(0.0, 1.0))
        }
    } else if yn < 0.48 {
        // Legs partitioned cleanly left/right; wide outer coat hem gently blends with hips
        let (thigh, shin, foot) = if is_left {
            (B_L_THIGH, B_L_SHIN, B_L_FOOT)
        } else {
            (B_R_THIGH, B_R_SHIN, B_R_FOOT)
        };
        if arch == RigArchetype::HeroHumanoid && ax > 0.16 * h && yn > 0.24 {
            let ct = ((yn - 0.24) / 0.24).clamp(0.0, 1.0);
            (if is_left { B_CLOAK_L } else { B_CLOAK_R }, B_HIPS, ct)
        } else if yn > 0.28 {
            let hip_mix = ((yn - 0.36) / 0.12).clamp(0.0, 1.0);
            (thigh, B_HIPS, hip_mix * 0.72)
        } else if yn > 0.08 {
            (shin, foot, ((0.28 - yn) / 0.20).clamp(0.0, 1.0))
        } else {
            (foot, foot, 0.0)
        }
    } else if yn > 0.68 {
        (B_SPINE2, B_CHEST, ((yn - 0.68) / 0.15).clamp(0.0, 1.0))
    } else {
        (B_HIPS, B_SPINE1, ((yn - 0.48) / 0.20).clamp(0.0, 1.0))
    };

    let w1 = t.clamp(0.0, 1.0);
    let w0 = 1.0 - w1;
    ([b0 as u32, b1 as u32, 0, 0], [w0, w1, 0.0, 0.0])
}

fn rot_channel(node_index: usize, times: Vec<f32>, quats: Vec<Quat>) -> AnimChannel {
    AnimChannel {
        node_index,
        times,
        output: AnimOutput::Rotation(quats),
    }
}

fn trans_channel(node_index: usize, times: Vec<f32>, rest: Vec3, offsets: Vec<Vec3>) -> AnimChannel {
    AnimChannel {
        node_index,
        times,
        output: AnimOutput::Translation(offsets.into_iter().map(|o| rest + o).collect()),
    }
}

fn make_clips(rest_trs: &[NodeTRS], height: f32, arch: RigArchetype) -> HashMap<String, AnimClip> {
    let n = 12usize;
    let make_times = |dur: f32| (0..=n).map(|i| dur * i as f32 / n as f32).collect::<Vec<f32>>();
    let mut clips = HashMap::new();

    // Base arm-down relaxation so A-pose characters NEVER look frozen in A-pose!
    let relax_z = match arch {
        RigArchetype::WingedWyvern => 0.14_f32,
        RigArchetype::HeavyBrute => 0.36_f32,
        RigArchetype::HeroHumanoid => 0.38_f32,
    };

    // --- IDLE ---
    {
        let dur = 2.4;
        let times = make_times(dur);
        let mut ch = Vec::new();
        let breath: Vec<Quat> = (0..=n).map(|i| {
            let p = i as f32 / n as f32 * TAU;
            Quat::from_rotation_x(p.sin() * 0.035)
        }).collect();
        ch.push(rot_channel(B_CHEST, times.clone(), breath));
        let head_q: Vec<Quat> = (0..=n).map(|i| {
            let p = i as f32 / n as f32 * TAU;
            Quat::from_rotation_y((p * 0.5).sin() * 0.07) * Quat::from_rotation_x(p.cos() * 0.02)
        }).collect();
        ch.push(rot_channel(B_HEAD, times.clone(), head_q));
        let l_arm: Vec<Quat> = (0..=n).map(|i| {
            let p = i as f32 / n as f32 * TAU;
            Quat::from_rotation_z(relax_z + p.sin() * 0.025)
        }).collect();
        let r_arm: Vec<Quat> = (0..=n).map(|i| {
            let p = i as f32 / n as f32 * TAU;
            Quat::from_rotation_z(-relax_z - p.sin() * 0.025)
        }).collect();
        ch.push(rot_channel(B_L_UPARM, times.clone(), l_arm));
        ch.push(rot_channel(B_R_UPARM, times.clone(), r_arm));
        let bob: Vec<Vec3> = (0..=n).map(|i| {
            let p = i as f32 / n as f32 * TAU;
            Vec3::new(0.0, p.sin() * height * 0.012, 0.0)
        }).collect();
        ch.push(trans_channel(B_HIPS, times.clone(), rest_trs[B_HIPS].translation, bob));
        if arch == RigArchetype::WingedWyvern {
            let lw: Vec<Quat> = (0..=n).map(|i| Quat::from_rotation_z((i as f32 / n as f32 * TAU).sin() * 0.22)).collect();
            let rw: Vec<Quat> = (0..=n).map(|i| Quat::from_rotation_z(-(i as f32 / n as f32 * TAU).sin() * 0.22)).collect();
            ch.push(rot_channel(B_L_WING[0], times.clone(), lw));
            ch.push(rot_channel(B_R_WING[0], times.clone(), rw));
            for (k, &tb) in B_TAIL.iter().enumerate() {
                let phase_off = k as f32 * 0.45;
                ch.push(rot_channel(
                    tb,
                    times.clone(),
                    (0..=n).map(|i| Quat::from_rotation_y((i as f32 / n as f32 * TAU + phase_off).sin() * 0.08)).collect(),
                ));
            }
        }
        clips.insert("idle".to_string(), AnimClip { name: "idle".to_string(), duration: dur, channels: ch });
    }

    // --- WALK & RUN ---
    for (name, dur, leg_amp, arm_amp, lean_x, bob_amp) in [
        ("walk", 0.96_f32, 0.36_f32, 0.26_f32, 0.04_f32, 0.022_f32),
        ("run", 0.62_f32, 0.62_f32, 0.46_f32, 0.14_f32, 0.042_f32),
    ] {
        let times = make_times(dur);
        let mut ch = Vec::new();
        let phase = |i: usize| i as f32 / n as f32 * TAU;
        ch.push(rot_channel(B_L_THIGH, times.clone(), (0..=n).map(|i| Quat::from_rotation_x(phase(i).sin() * leg_amp)).collect()));
        ch.push(rot_channel(B_R_THIGH, times.clone(), (0..=n).map(|i| Quat::from_rotation_x(-phase(i).sin() * leg_amp)).collect()));
        ch.push(rot_channel(B_L_SHIN, times.clone(), (0..=n).map(|i| Quat::from_rotation_x((-phase(i).sin()).max(0.0) * leg_amp * 0.65)).collect()));
        ch.push(rot_channel(B_R_SHIN, times.clone(), (0..=n).map(|i| Quat::from_rotation_x((phase(i).sin()).max(0.0) * leg_amp * 0.65)).collect()));
        ch.push(rot_channel(B_L_UPARM, times.clone(), (0..=n).map(|i| Quat::from_rotation_z(relax_z) * Quat::from_rotation_x(-phase(i).sin() * arm_amp)).collect()));
        ch.push(rot_channel(B_R_UPARM, times.clone(), (0..=n).map(|i| Quat::from_rotation_z(-relax_z) * Quat::from_rotation_x(phase(i).sin() * arm_amp)).collect()));
        ch.push(rot_channel(B_CHEST, times.clone(), (0..=n).map(|i| Quat::from_rotation_x(lean_x) * Quat::from_rotation_y(phase(i).sin() * 0.07)).collect()));
        ch.push(trans_channel(B_HIPS, times.clone(), rest_trs[B_HIPS].translation, (0..=n).map(|i| Vec3::new(0.0, (phase(i) * 2.0).sin().abs() * height * bob_amp, 0.0)).collect()));
        if arch == RigArchetype::WingedWyvern {
            ch.push(rot_channel(B_L_WING[0], times.clone(), (0..=n).map(|i| Quat::from_rotation_z(phase(i).sin() * 0.45)).collect()));
            ch.push(rot_channel(B_R_WING[0], times.clone(), (0..=n).map(|i| Quat::from_rotation_z(-phase(i).sin() * 0.45)).collect()));
            for (k, &tb) in B_TAIL.iter().enumerate() {
                let phase_off = k as f32 * 0.5;
                ch.push(rot_channel(
                    tb,
                    times.clone(),
                    (0..=n).map(|i| Quat::from_rotation_y((phase(i) + phase_off).sin() * 0.12)).collect(),
                ));
            }
        }
        clips.insert(name.to_string(), AnimClip { name: name.to_string(), duration: dur, channels: ch });
    }

    // --- ATTACK ---
    {
        let dur = 0.75;
        let times = make_times(dur);
        let mut ch = Vec::new();
        let swing = |f: f32| -> f32 {
            if f < 0.35 {
                // Wind up
                -(f / 0.35) * 1.15
            } else if f < 0.60 {
                // Fast cleave forward
                -1.15 + ((f - 0.35) / 0.25) * 2.25
            } else {
                // Recover
                1.10 * (1.0 - (f - 0.60) / 0.40)
            }
        };
        ch.push(rot_channel(B_R_UPARM, times.clone(), (0..=n).map(|i| {
            let f = i as f32 / n as f32;
            Quat::from_rotation_z(-relax_z * 0.6) * Quat::from_rotation_x(swing(f))
        }).collect()));
        ch.push(rot_channel(B_L_UPARM, times.clone(), (0..=n).map(|i| {
            let f = i as f32 / n as f32;
            Quat::from_rotation_z(relax_z) * Quat::from_rotation_x(-swing(f) * 0.35)
        }).collect()));
        ch.push(rot_channel(B_CHEST, times.clone(), (0..=n).map(|i| {
            let f = i as f32 / n as f32;
            Quat::from_rotation_y(-swing(f) * 0.32) * Quat::from_rotation_x(0.10)
        }).collect()));
        clips.insert("attack".to_string(), AnimClip { name: "attack".to_string(), duration: dur, channels: ch });
    }

    clips
}

/// Automatically rig any normalized upright A-pose GLB model with a 49-bone skeleton and 4 animations
/// (`idle`, `walk`, `run`, `attack`) for GPU skeletal skinning.
pub fn auto_rig_49_bones(model: &LoadedModel, height: f32, arch: RigArchetype) -> LoadedSkinnedModel {
    let mut max_x = 0.25_f32;
    for prim in &model.primitives {
        for v in &prim.mesh.vertices {
            max_x = max_x.max(v.position[0].abs());
        }
    }

    let (parents, world_pos) = build_49_bone_rest(height, max_x, arch);
    let mut rest_trs = Vec::with_capacity(RIG_BONE_COUNT);
    let mut inverse_bind = Vec::with_capacity(RIG_BONE_COUNT);
    for i in 0..RIG_BONE_COUNT {
        let local_t = if let Some(p) = parents[i] {
            world_pos[i] - world_pos[p]
        } else {
            world_pos[i]
        };
        rest_trs.push(NodeTRS {
            translation: local_t,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        });
        inverse_bind.push(Mat4::from_translation(-world_pos[i]));
    }

    let clips = make_clips(&rest_trs, height, arch);
    let primitives = model
        .primitives
        .iter()
        .map(|p| {
            let vertices: Vec<SkinnedVertex> = p
                .mesh
                .vertices
                .iter()
                .map(|v| {
                    let pos = Vec3::from_array(v.position);
                    let (joints, weights) = assign_vertex_weights(pos, height, max_x, arch);
                    SkinnedVertex {
                        position: v.position,
                        normal: v.normal,
                        uv: v.uv,
                        color: v.color,
                        joints,
                        weights,
                    }
                })
                .collect();
            SkinnedPrimitive {
                vertices,
                indices: p.mesh.indices.clone(),
                base_color: p.base_color,
                roughness: p.roughness,
                metallic: p.metallic,
                double_sided: true,
                albedo_texture: p.albedo_texture.clone(),
            }
        })
        .collect();

    LoadedSkinnedModel {
        primitives,
        skin: SkinData {
            node_count: RIG_BONE_COUNT,
            parents,
            rest_trs,
            joint_nodes: (0..RIG_BONE_COUNT).collect(),
            inverse_bind,
            clips,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gltf_loader::{load_glb_bytes, normalize_and_ground_model};

    #[test]
    fn new_apose_hero_and_3_monsters_rig_to_49_bones() {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../game_assets/models");
        let cases = [
            ("wade-hero-apose.glb", 1.76, RigArchetype::HeroHumanoid),
            ("lava-golem-apose.glb", 4.20, RigArchetype::HeavyBrute),
            ("frost-wyvern-apose.glb", 3.60, RigArchetype::WingedWyvern),
            ("swamp-brute-apose.glb", 2.85, RigArchetype::HeavyBrute),
        ];
        for (name, h, arch) in cases {
            let bytes = std::fs::read(format!("{base}/{name}")).expect(name);
            let mut m = load_glb_bytes(&bytes).expect(name);
            normalize_and_ground_model(&mut m, h);
            let rigged = auto_rig_49_bones(&m, h, arch);
            assert_eq!(rigged.skin.joint_nodes.len(), 49, "{name} bone count");
            for clip in ["idle", "walk", "run", "attack"] {
                assert!(rigged.skin.clips.contains_key(clip), "{name} missing {clip}");
            }
            let mut mats = [Mat4::IDENTITY; 64];
            rigged.skin.compute_joint_matrices("walk", 0.25, &mut mats);
            assert!(mats[B_L_UPARM].is_finite());
        }
    }
}
