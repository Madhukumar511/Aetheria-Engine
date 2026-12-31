use crate::procedural::{RawMesh, RawVertex};
use gltf::Gltf;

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
    pub roughness: f32,
    pub metallic: f32,
    pub albedo_texture: Option<LoadedTexture>,
}

#[derive(Debug, Clone)]
pub struct LoadedModel {
    pub primitives: Vec<LoadedPrimitive>,
}

/// Fast glTF 2.0 / GLB loader supporting embedded PNG/JPEG/WebP textures and standard attributes.
pub fn load_glb_bytes(bytes: &[u8]) -> Result<LoadedModel, String> {
    let gltf = Gltf::from_slice(bytes).map_err(|e| format!("glTF parse error: {e}"))?;
    let blob = gltf.blob.as_deref().unwrap_or(&[]);

    // Decode embedded images up front once
    let mut textures: Vec<Option<LoadedTexture>> = Vec::new();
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
            let indices: Vec<u32> = reader
                .read_indices()
                .map(|i| i.into_u32().collect())
                .unwrap_or_else(|| (0..pos_vec.len() as u32).collect());

            let mat = prim.material();
            let pbr = mat.pbr_metallic_roughness();
            let base_color = pbr.base_color_factor();
            let roughness = pbr.roughness_factor();
            let metallic = pbr.metallic_factor();
            let albedo_texture = pbr
                .base_color_texture()
                .and_then(|info| textures.get(info.texture().source().index()).cloned().flatten());

            let vertices: Vec<RawVertex> = pos_vec
                .iter()
                .enumerate()
                .map(|(i, p)| RawVertex {
                    position: *p,
                    normal: *norm_vec.get(i).unwrap_or(&[0.0, 1.0, 0.0]),
                    uv: *uv_vec.get(i).unwrap_or(&[0.0, 0.0]),
                    color: base_color,
                })
                .collect();

            primitives.push(LoadedPrimitive {
                mesh: RawMesh { vertices, indices },
                base_color,
                roughness,
                metallic,
                albedo_texture,
            });
        }
    }

    Ok(LoadedModel { primitives })
}
