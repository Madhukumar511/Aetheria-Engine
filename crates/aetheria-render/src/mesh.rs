use aetheria_assets::{RawMesh, RawVertex};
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
    pub cast_shadow: bool,
    pub double_sided: bool,
}
