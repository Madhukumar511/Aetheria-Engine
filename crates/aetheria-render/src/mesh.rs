use aetheria_assets::{LoadedTexture, RawMesh, RawVertex, SkinnedVertex};
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GlobalUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub light_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub light_dir: [f32; 4],
    pub light_color: [f32; 4],
    pub sky_top: [f32; 4],
    pub sky_horizon: [f32; 4],
    pub ground_bounce: [f32; 4],
    pub fog_color: [f32; 4],
    pub shaft_color: [f32; 4],
    pub params: [f32; 4],
    pub sun_dir: [f32; 4],
    pub moon_dir: [f32; 4],
    pub crush: [[f32; 4]; 4], // xyz = world pos, w = radius (grass-flattening zones for cars/actors)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MaterialParams {
    pub params: [f32; 4], // x = alpha_cutoff, yzw = emissive rgb
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SkinUniforms {
    pub model: [[f32; 4]; 4],
    pub tint: [f32; 4],
    pub mat: [f32; 4], // x=rough, y=metal, z=rim, w=unused
    pub bones: [[[f32; 4]; 4]; 64],
}

impl Default for SkinUniforms {
    fn default() -> Self {
        Self {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            tint: [1.0; 4],
            mat: [0.76, 0.0, 0.45, 0.0],
            bones: [Mat4::IDENTITY.to_cols_array_2d(); 64],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct InstanceRaw {
    pub model: [[f32; 4]; 4],
    pub tint: [f32; 4],     // rgb = albedo multiply, a = shaft alpha / extra
    pub material: [f32; 4], // x = roughness, y = metallic, z = rim_strength, w = wind_sway
}

impl InstanceRaw {
    pub fn identity(roughness: f32, metallic: f32, rim: f32) -> Self {
        Self {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            tint: [1.0, 1.0, 1.0, 1.0],
            material: [roughness, metallic, rim, 0.0],
        }
    }

    pub fn from_mat(
        model: Mat4,
        tint: [f32; 4],
        roughness: f32,
        metallic: f32,
        rim: f32,
        sway: f32,
    ) -> Self {
        Self {
            model: model.to_cols_array_2d(),
            tint,
            material: [roughness, metallic, rim, sway],
        }
    }

    pub fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        const ATTRS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
            4 => Float32x4,
            5 => Float32x4,
            6 => Float32x4,
            7 => Float32x4,
            8 => Float32x4,
            9 => Float32x4,
        ];
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceRaw>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &ATTRS,
        }
    }
}

pub fn raw_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<RawVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

pub fn skinned_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
        4 => Uint32x4,
        5 => Float32x4,
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<SkinnedVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

pub struct GpuMesh {
    pub vertex_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    pub index_count: u32,
}

impl GpuMesh {
    pub fn from_raw(device: &wgpu::Device, label: &str, raw: &RawMesh) -> Self {
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_vb")),
            contents: bytemuck::cast_slice(&raw.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_ib")),
            contents: bytemuck::cast_slice(&raw.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            vertex_buf,
            index_buf,
            index_count: raw.indices.len() as u32,
        }
    }

    pub fn from_skinned(
        device: &wgpu::Device,
        label: &str,
        vertices: &[SkinnedVertex],
        indices: &[u32],
    ) -> Self {
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_svb")),
            contents: bytemuck::cast_slice(vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_sib")),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            vertex_buf,
            index_buf,
            index_count: indices.len() as u32,
        }
    }
}

fn downsample_rgba_2x(src: &[u8], w: u32, h: u32) -> (Vec<u8>, u32, u32) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        for x in 0..nw {
            let x0 = (x * 2).min(w - 1);
            let x1 = (x * 2 + 1).min(w - 1);
            let y0 = (y * 2).min(h - 1);
            let y1 = (y * 2 + 1).min(h - 1);
            let idx = |px: u32, py: u32| ((py * w + px) * 4) as usize;
            let p00 = idx(x0, y0);
            let p10 = idx(x1, y0);
            let p01 = idx(x0, y1);
            let p11 = idx(x1, y1);
            let out = ((y * nw + x) * 4) as usize;
            for c in 0..4 {
                let sum = src[p00 + c] as u32
                    + src[p10 + c] as u32
                    + src[p01 + c] as u32
                    + src[p11 + c] as u32;
                dst[out + c] = (sum / 4) as u8;
            }
        }
    }
    (dst, nw, nh)
}

pub fn upload_rgba_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    tex: &LoadedTexture,
) -> wgpu::TextureView {
    let base_w = tex.width.max(1);
    let base_h = tex.height.max(1);
    let mip_count = base_w.max(base_h).ilog2() + 1;
    let size = wgpu::Extent3d {
        width: base_w,
        height: base_h,
        depth_or_array_layers: 1,
    };
    let gpu_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let mut cur_w = base_w;
    let mut cur_h = base_h;
    let mut cur_data = if base_w == tex.width && base_h == tex.height {
        None
    } else {
        Some(vec![255u8; (base_w * base_h * 4) as usize])
    };
    for level in 0..mip_count {
        let bytes = cur_data.as_deref().unwrap_or(&tex.rgba);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &gpu_tex,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * cur_w),
                rows_per_image: Some(cur_h),
            },
            wgpu::Extent3d {
                width: cur_w,
                height: cur_h,
                depth_or_array_layers: 1,
            },
        );
        if level + 1 < mip_count {
            let (next, nw, nh) = downsample_rgba_2x(bytes, cur_w, cur_h);
            cur_data = Some(next);
            cur_w = nw;
            cur_h = nh;
        }
    }
    gpu_tex.create_view(&wgpu::TextureViewDescriptor::default())
}

pub struct InstanceBuffer {
    pub buffer: wgpu::Buffer,
    pub count: u32,
    pub capacity: u32,
}

impl InstanceBuffer {
    pub fn new(device: &wgpu::Device, label: &str, instances: &[InstanceRaw]) -> Self {
        let count = instances.len() as u32;
        let bytes = if instances.is_empty() {
            bytemuck::cast_slice(&[InstanceRaw::identity(0.8, 0.0, 0.0)]).to_vec()
        } else {
            bytemuck::cast_slice(instances).to_vec()
        };
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            buffer,
            count,
            capacity: count.max(1),
        }
    }

    pub fn update(&mut self, queue: &wgpu::Queue, instances: &[InstanceRaw]) {
        let n = (instances.len() as u32).min(self.capacity);
        if n > 0 {
            queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&instances[..n as usize]));
        }
        self.count = n;
    }
}

pub struct DrawBatch {
    pub mesh: GpuMesh,
    pub instances: InstanceBuffer,
    pub material_bg: wgpu::BindGroup,
    pub alpha_cutoff: f32,
    pub cast_shadow: bool,
    pub double_sided: bool,
}

pub struct SkinnedBatch {
    pub mesh: GpuMesh,
    pub material_bg: wgpu::BindGroup,
    pub skin_buf: wgpu::Buffer,
    pub skin_bg: wgpu::BindGroup,
    pub double_sided: bool,
    pub cast_shadow: bool,
    pub visible: bool,
}
