use crate::procedural::{RawMesh, RawVertex};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use gltf::Gltf;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct LoadedTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct LoadedPrimitive {
    pub mesh: RawMesh,
    pub base_color: [f32; 4],
    pub emissive: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub alpha_cutoff: f32, // > 0.0 means AlphaMode::Mask cutout
    pub double_sided: bool,
    pub albedo_texture: Option<LoadedTexture>,
}

#[derive(Debug, Clone)]
pub struct LoadedModel {
    pub primitives: Vec<LoadedPrimitive>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SkinnedVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct SkinnedPrimitive {
    pub vertices: Vec<SkinnedVertex>,
    pub indices: Vec<u32>,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub double_sided: bool,
    pub albedo_texture: Option<LoadedTexture>,
}

#[derive(Debug, Clone, Copy)]
pub struct NodeTRS {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl NodeTRS {
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

#[derive(Debug, Clone)]
pub enum AnimOutput {
    Translation(Vec<Vec3>),
    Rotation(Vec<Quat>),
    Scale(Vec<Vec3>),
}

#[derive(Debug, Clone)]
pub struct AnimChannel {
    pub node_index: usize,
    pub times: Vec<f32>,
    pub output: AnimOutput,
}

#[derive(Debug, Clone)]
pub struct AnimClip {
    pub name: String,
    pub duration: f32,
    pub channels: Vec<AnimChannel>,
}

#[derive(Debug, Clone)]
pub struct SkinData {
    pub node_count: usize,
    pub parents: Vec<Option<usize>>,
    pub rest_trs: Vec<NodeTRS>,
    pub joint_nodes: Vec<usize>,
    pub inverse_bind: Vec<Mat4>,
    pub clips: HashMap<String, AnimClip>,
}

impl SkinData {
    fn sample_local_pose(&self, clip_name: &str, time_sec: f32) -> Vec<NodeTRS> {
        let mut local = self.rest_trs.clone();
        if let Some(clip) = self.clips.get(clip_name) {
            let t = if clip.duration > 1e-4 {
                time_sec.rem_euclid(clip.duration)
            } else {
                0.0
            };
            for ch in &clip.channels {
                if ch.node_index >= local.len() || ch.times.is_empty() {
                    continue;
                }
                let (i0, i1, frac) = find_keyframe(&ch.times, t);
                match &ch.output {
                    AnimOutput::Translation(vals) => {
                        local[ch.node_index].translation = vals[i0].lerp(vals[i1], frac);
                    }
                    AnimOutput::Rotation(vals) => {
                        let a = vals[i0].normalize();
                        let mut b = vals[i1].normalize();
                        if a.dot(b) < 0.0 {
                            b = -b;
                        }
                        local[ch.node_index].rotation = a.slerp(b, frac).normalize();
                    }
                    AnimOutput::Scale(vals) => {
                        local[ch.node_index].scale = vals[i0].lerp(vals[i1], frac);
                    }
                }
            }
        }
        local
    }

    fn write_joint_matrices(&self, local: &[NodeTRS], out_mats: &mut [Mat4]) {
        // Compute world matrices with memoized parent recursion (handles arbitrary node ordering).
        let mut world: Vec<Option<Mat4>> = vec![None; self.node_count];
        for i in 0..self.node_count {
            eval_node_world(i, local, &self.parents, &mut world);
        }

        let count = out_mats.len().min(self.joint_nodes.len());
        for j in 0..count {
            let ni = self.joint_nodes[j];
            let wm = world[ni].unwrap_or(Mat4::IDENTITY);
            let ibm = self.inverse_bind.get(j).copied().unwrap_or(Mat4::IDENTITY);
            out_mats[j] = wm * ibm;
        }
        for m in &mut out_mats[count..] {
            *m = Mat4::IDENTITY;
        }
    }

    /// Sample named clip at `time_sec` (looping) and write up to `out_mats.len()` skinning matrices.
    pub fn compute_joint_matrices(&self, clip_name: &str, time_sec: f32, out_mats: &mut [Mat4]) {
        let local = self.sample_local_pose(clip_name, time_sec);
        self.write_joint_matrices(&local, out_mats);
    }

    /// Smoothly cross-fade between `clip_a` (`time_a`) and `clip_b` (`time_b`) by `blend` in `[0, 1]`.
    pub fn compute_blended_joint_matrices(
        &self,
        clip_a: &str,
        time_a: f32,
        clip_b: &str,
        time_b: f32,
        blend: f32,
        out_mats: &mut [Mat4],
    ) {
        let b_w = blend.clamp(0.0, 1.0);
        if b_w >= 0.999 || clip_a == clip_b {
            self.compute_joint_matrices(clip_b, time_b, out_mats);
            return;
        }
        if b_w <= 0.001 {
            self.compute_joint_matrices(clip_a, time_a, out_mats);
            return;
        }
        let mut pose_a = self.sample_local_pose(clip_a, time_a);
        let pose_b = self.sample_local_pose(clip_b, time_b);
        for (a, b) in pose_a.iter_mut().zip(pose_b.iter()) {
            a.translation = a.translation.lerp(b.translation, b_w);
            let qa = a.rotation.normalize();
            let mut qb = b.rotation.normalize();
            if qa.dot(qb) < 0.0 {
                qb = -qb;
            }
            a.rotation = qa.slerp(qb, b_w).normalize();
            a.scale = a.scale.lerp(b.scale, b_w);
        }
        self.write_joint_matrices(&pose_a, out_mats);
    }
}

fn eval_node_world(
    idx: usize,
    local: &[NodeTRS],
    parents: &[Option<usize>],
    cache: &mut [Option<Mat4>],
) -> Mat4 {
    if let Some(m) = cache[idx] {
        return m;
    }
    let lm = local[idx].to_mat4();
    let wm = if let Some(p) = parents[idx] {
        eval_node_world(p, local, parents, cache) * lm
    } else {
        lm
    };
    cache[idx] = Some(wm);
    wm
}

fn find_keyframe(times: &[f32], t: f32) -> (usize, usize, f32) {
    if times.len() <= 1 || t <= times[0] {
        return (0, 0, 0.0);
    }
    let last = times.len() - 1;
    if t >= times[last] {
        return (last, last, 0.0);
    }
    let mut lo = 0;
    let mut hi = last;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if times[mid] <= t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let dt = (times[hi] - times[lo]).max(1e-6);
    (lo, hi, ((t - times[lo]) / dt).clamp(0.0, 1.0))
}

#[derive(Debug, Clone)]
pub struct LoadedSkinnedModel {
    pub primitives: Vec<SkinnedPrimitive>,
    pub skin: SkinData,
}

/// Decode standalone PNG/JPEG/WebP image bytes into RGBA8.
pub fn load_image_bytes(bytes: &[u8]) -> Result<LoadedTexture, String> {
    let im = image::load_from_memory(bytes).map_err(|e| format!("Image decode error: {e}"))?;
    let rgba = im.to_rgba8();
    Ok(LoadedTexture {
        width: rgba.width(),
        height: rgba.height(),
        rgba: rgba.into_raw(),
    })
}

fn decode_gltf_textures(gltf: &Gltf, blob: &[u8]) -> Vec<Option<LoadedTexture>> {
    let mut textures = Vec::new();
    for img in gltf.images() {
        let decoded = match img.source() {
            gltf::image::Source::View { view, .. } => {
                let start = view.offset();
                let end = start + view.length();
                if end <= blob.len() {
                    image::load_from_memory(&blob[start..end]).ok().map(|im| {
                        let rgba = im.to_rgba8();
                        LoadedTexture {
                            width: rgba.width(),
                            height: rgba.height(),
                            rgba: rgba.into_raw(),
                        }
                    })
                } else {
                    None
                }
            }
            gltf::image::Source::Uri { .. } => None,
        };
        textures.push(decoded);
    }
    textures
}

fn node_local_mat(node: &gltf::Node) -> Mat4 {
    let (t, r, s) = node.transform().decomposed();
    Mat4::from_scale_rotation_translation(
        Vec3::from_array(s),
        Quat::from_xyzw(r[0], r[1], r[2], r[3]),
        Vec3::from_array(t),
    )
}

fn collect_static_nodes(
    node: &gltf::Node,
    parent_mat: Mat4,
    blob: &[u8],
    textures: &[Option<LoadedTexture>],
    out: &mut Vec<LoadedPrimitive>,
) {
    let world = parent_mat * node_local_mat(node);
    let norm_mat = world.inverse().transpose();

    if let Some(mesh) = node.mesh() {
        for prim in mesh.primitives() {
            let reader = prim.reader(|_buf| Some(blob));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let pos_vec: Vec<[f32; 3]> = positions.collect();
            let norm_vec: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|n| n.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; pos_vec.len()]);
            let uv_vec: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|t| t.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; pos_vec.len()]);
            let indices: Vec<u32> = reader
                .read_indices()
                .map(|i| i.into_u32().collect())
                .unwrap_or_else(|| (0..pos_vec.len() as u32).collect());

            let mat = prim.material();
            let pbr = mat.pbr_metallic_roughness();
            let base_color = pbr.base_color_factor();
            let emissive = mat.emissive_factor();
            let roughness = pbr.roughness_factor();
            let metallic = pbr.metallic_factor();
            let alpha_cutoff = match mat.alpha_mode() {
                gltf::material::AlphaMode::Mask => mat.alpha_cutoff().unwrap_or(0.42),
                _ => 0.0,
            };
            let double_sided = mat.double_sided() || alpha_cutoff > 0.0;
            let albedo_texture = pbr
                .base_color_texture()
                .and_then(|info| textures.get(info.texture().source().index()).cloned().flatten());

            let vertices: Vec<RawVertex> = pos_vec
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let wp = world.transform_point3(Vec3::from_array(*p));
                    let wn = norm_mat
                        .transform_vector3(Vec3::from_array(*norm_vec.get(i).unwrap_or(&[0.0, 1.0, 0.0])))
                        .normalize_or(Vec3::Y);
                    RawVertex {
                        position: wp.to_array(),
                        normal: wn.to_array(),
                        uv: *uv_vec.get(i).unwrap_or(&[0.0, 0.0]),
                        color: base_color,
                    }
                })
                .collect();

            out.push(LoadedPrimitive {
                mesh: RawMesh { vertices, indices },
                base_color,
                emissive,
                roughness,
                metallic,
                alpha_cutoff,
                double_sided,
                albedo_texture,
            });
        }
    }

    for child in node.children() {
        collect_static_nodes(&child, world, blob, textures, out);
    }
}

/// Fast glTF 2.0 / GLB loader applying node hierarchy transforms and preserving alpha-cutout & PBR textures.
pub fn load_glb_bytes(bytes: &[u8]) -> Result<LoadedModel, String> {
    let gltf = Gltf::from_slice(bytes).map_err(|e| format!("glTF parse error: {e}"))?;
    let blob = gltf.blob.as_deref().unwrap_or(&[]);
    let textures = decode_gltf_textures(&gltf, blob);

    let mut primitives = Vec::new();
    if let Some(scene) = gltf.default_scene().or_else(|| gltf.scenes().next()) {
        for node in scene.nodes() {
            collect_static_nodes(&node, Mat4::IDENTITY, blob, &textures, &mut primitives);
        }
    } else {
        for node in gltf.nodes() {
            collect_static_nodes(&node, Mat4::IDENTITY, blob, &textures, &mut primitives);
        }
    }

    Ok(LoadedModel { primitives })
}

/// Center X/Z around 0, sit bottom flush at Y=0, and uniformly scale to `target_height`.
pub fn normalize_and_ground_model(model: &mut LoadedModel, target_height: f32) {
    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for prim in &model.primitives {
        for v in &prim.mesh.vertices {
            let p = Vec3::from_array(v.position);
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
    }
    if !min_p.is_finite() || !max_p.is_finite() {
        return;
    }
    let h = (max_p.y - min_p.y).max(1e-4);
    let scale = target_height / h;
    let center_x = (min_p.x + max_p.x) * 0.5;
    let center_z = (min_p.z + max_p.z) * 0.5;
    let min_y = min_p.y;
    for prim in &mut model.primitives {
        for v in &mut prim.mesh.vertices {
            v.position = [
                (v.position[0] - center_x) * scale,
                (v.position[1] - min_y) * scale,
                (v.position[2] - center_z) * scale,
            ];
        }
    }
}

/// Returns `(half_x, half_z)` horizontal bounding extents of a normalized/grounded model.
pub fn model_xz_half_extents(model: &LoadedModel) -> (f32, f32) {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for prim in &model.primitives {
        for v in &prim.mesh.vertices {
            min_x = min_x.min(v.position[0]);
            max_x = max_x.max(v.position[0]);
            min_z = min_z.min(v.position[2]);
            max_z = max_z.max(v.position[2]);
        }
    }
    if !min_x.is_finite() || !min_z.is_finite() {
        return (0.5, 0.5);
    }
    (((max_x - min_x) * 0.5).max(0.25), ((max_z - min_z) * 0.5).max(0.25))
}

/// Collapse untextured primitives sharing `(double_sided, alpha_cutoff, emissive)` into single draw calls.
/// Vertex colors already hold each primitive's baked `base_color_factor`, so appearance is preserved identically.
pub fn merge_same_material_primitives(model: &mut LoadedModel) {
    let mut groups: Vec<(bool, u32, [u32; 3], usize)> = Vec::new();
    let mut merged: Vec<LoadedPrimitive> = Vec::with_capacity(model.primitives.len());

    for prim in model.primitives.drain(..) {
        if prim.albedo_texture.is_some() {
            merged.push(prim);
            continue;
        }
        let key = (
            prim.double_sided,
            prim.alpha_cutoff.to_bits(),
            [
                prim.emissive[0].to_bits(),
                prim.emissive[1].to_bits(),
                prim.emissive[2].to_bits(),
            ],
        );
        if let Some(&(_, _, _, dst_idx)) = groups.iter().find(|g| (g.0, g.1, g.2) == key) {
            let dst = &mut merged[dst_idx];
            let base = dst.mesh.vertices.len() as u32;
            dst.mesh.vertices.extend(prim.mesh.vertices);
            dst.mesh.indices.extend(prim.mesh.indices.into_iter().map(|i| i + base));
        } else {
            let idx = merged.len();
            groups.push((key.0, key.1, key.2, idx));
            merged.push(prim);
        }
    }

    model.primitives = merged;
}

/// Load a rigged glTF 2.0 / GLB character with bones, inverse bind matrices, and animation clips.
pub fn load_glb_skinned(bytes: &[u8]) -> Result<LoadedSkinnedModel, String> {
    let gltf = Gltf::from_slice(bytes).map_err(|e| format!("glTF parse error: {e}"))?;
    let blob = gltf.blob.as_deref().unwrap_or(&[]);
    let textures = decode_gltf_textures(&gltf, blob);

    let node_count = gltf.nodes().len();
    let mut parents = vec![None; node_count];
    let mut rest_trs = Vec::with_capacity(node_count);
    for node in gltf.nodes() {
        let (t, r, s) = node.transform().decomposed();
        rest_trs.push(NodeTRS {
            translation: Vec3::from_array(t),
            rotation: Quat::from_xyzw(r[0], r[1], r[2], r[3]).normalize(),
            scale: Vec3::from_array(s),
        });
        for ch in node.children() {
            parents[ch.index()] = Some(node.index());
        }
    }

    let skin = gltf.skins().next().ok_or("No skin found in GLB")?;
    let joint_nodes: Vec<usize> = skin.joints().map(|j| j.index()).collect();
    let sr = skin.reader(|_buf| Some(blob));
    let inverse_bind: Vec<Mat4> = sr
        .read_inverse_bind_matrices()
        .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
        .unwrap_or_else(|| vec![Mat4::IDENTITY; joint_nodes.len()]);

    let mut clips = HashMap::new();
    for anim in gltf.animations() {
        let mut duration = 0.0_f32;
        let mut channels = Vec::new();
        for ch in anim.channels() {
            let reader = ch.reader(|_buf| Some(blob));
            let Some(inputs) = reader.read_inputs() else {
                continue;
            };
            let times: Vec<f32> = inputs.collect();
            if let Some(&last) = times.last() {
                duration = duration.max(last);
            }
            let Some(outputs) = reader.read_outputs() else {
                continue;
            };
            let output = match outputs {
                gltf::animation::util::ReadOutputs::Translations(it) => {
                    AnimOutput::Translation(it.map(Vec3::from_array).collect())
                }
                gltf::animation::util::ReadOutputs::Rotations(it) => {
                    AnimOutput::Rotation(it.into_f32().map(|r| Quat::from_xyzw(r[0], r[1], r[2], r[3])).collect())
                }
                gltf::animation::util::ReadOutputs::Scales(it) => {
                    AnimOutput::Scale(it.map(Vec3::from_array).collect())
                }
                gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => continue,
            };
            channels.push(AnimChannel {
                node_index: ch.target().node().index(),
                times,
                output,
            });
        }
        let key = anim.name().unwrap_or("default").to_lowercase();
        clips.insert(
            key.clone(),
            AnimClip {
                name: key,
                duration,
                channels,
            },
        );
    }

    let mut primitives = Vec::new();
    for mesh in gltf.meshes() {
        for prim in mesh.primitives() {
            let reader = prim.reader(|_buf| Some(blob));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let pos_vec: Vec<[f32; 3]> = positions.collect();
            let norm_vec: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|n| n.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; pos_vec.len()]);
            let uv_vec: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|t| t.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; pos_vec.len()]);
            let joints_vec: Vec<[u16; 4]> = reader
                .read_joints(0)
                .map(|j| j.into_u16().collect())
                .unwrap_or_else(|| vec![[0, 0, 0, 0]; pos_vec.len()]);
            let weights_vec: Vec<[f32; 4]> = reader
                .read_weights(0)
                .map(|w| w.into_f32().collect())
                .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; pos_vec.len()]);
            let indices: Vec<u32> = reader
                .read_indices()
                .map(|i| i.into_u32().collect())
                .unwrap_or_else(|| (0..pos_vec.len() as u32).collect());

            let mat = prim.material();
            let pbr = mat.pbr_metallic_roughness();
            let base_color = pbr.base_color_factor();
            let roughness = pbr.roughness_factor();
            let metallic = pbr.metallic_factor();
            let double_sided = mat.double_sided();
            let albedo_texture = pbr
                .base_color_texture()
                .and_then(|info| textures.get(info.texture().source().index()).cloned().flatten());

            let vertices: Vec<SkinnedVertex> = pos_vec
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let j = joints_vec.get(i).copied().unwrap_or([0; 4]);
                    let w = weights_vec.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
                    let wsum = (w[0] + w[1] + w[2] + w[3]).max(1e-6);
                    SkinnedVertex {
                        position: *p,
                        normal: *norm_vec.get(i).unwrap_or(&[0.0, 1.0, 0.0]),
                        uv: *uv_vec.get(i).unwrap_or(&[0.0, 0.0]),
                        color: base_color,
                        joints: [j[0] as u32, j[1] as u32, j[2] as u32, j[3] as u32],
                        weights: [w[0] / wsum, w[1] / wsum, w[2] / wsum, w[3] / wsum],
                    }
                })
                .collect();

            primitives.push(SkinnedPrimitive {
                vertices,
                indices,
                base_color,
                roughness,
                metallic,
                double_sided,
                albedo_texture,
            });
        }
    }

    Ok(LoadedSkinnedModel {
        primitives,
        skin: SkinData {
            node_count,
            parents,
            rest_trs,
            joint_nodes,
            inverse_bind,
            clips,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_game_glbs_load_cleanly() {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../game_assets/models");
        for name in [
            "wade-hero-apose.glb",
            "lava-golem-apose.glb",
            "frost-wyvern-apose.glb",
            "swamp-brute-apose.glb",
            "boss.glb",
            "horse.glb",
            "nova.glb",
            "tree-oak.glb",
            "tree-pine.glb",
            "hero-oak.glb",
            "cabin.glb",
        ] {
            let b = std::fs::read(format!("{base}/{name}")).expect(name);
            let m = load_glb_bytes(&b).expect(name);
            assert!(!m.primitives.is_empty(), "{name} had no primitives");
        }
    }
}
