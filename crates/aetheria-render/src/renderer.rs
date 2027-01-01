use crate::hud::HudVertex;
use crate::mesh::{
    raw_vertex_layout, skinned_vertex_layout, upload_rgba_texture, DrawBatch, GlobalUniforms,
    GpuMesh, InstanceBuffer, InstanceRaw, MaterialParams, SkinUniforms, SkinnedBatch,
};
use aetheria_assets::{LoadedTexture, RawMesh, SkinnedPrimitive};
use aetheria_core::{Camera3D, DebugLineVertex, GrassCrushZone, LightingState, WATER_Y};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use wgpu::util::DeviceExt;
use winit::window::Window;

pub const SHADOW_MAP_SIZE: u32 = 2048;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const MAX_HUD_VERTS: usize = 16384;
const MAX_DEBUG_LINE_VERTS: usize = 16384;

#[derive(Debug, Default, Clone, Copy)]
pub struct RenderStats {
    pub main_draw_calls: u32,
    pub shadow_draw_calls: u32,
    pub hud_draw_calls: u32,
    pub total_draw_calls: u32,
    pub visible_triangles: u64,
    pub shadow_casters: u32,
    pub gpu_ms: Option<f32>,
}

#[derive(Debug)]
pub enum RenderError {
    CreateSurface(String),
    AdapterNotFound,
    RequestDevice(String),
    SurfaceLost,
    OutOfMemory,
    ReadbackFailed(String),
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RenderError {}

pub struct Renderer {
    instance: wgpu::Instance,
    surface: Option<wgpu::Surface<'static>>,
    config: Option<wgpu::SurfaceConfiguration>,
    target_format: wgpu::TextureFormat,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub size: (u32, u32),
    pub last_stats: RenderStats,
    pub crush_zones: [GrassCrushZone; 4],
    pub shadow_extent: f32,

    depth_view: wgpu::TextureView,
    shadow_view: wgpu::TextureView,

    global_buf: wgpu::Buffer,
    global_bg: wgpu::BindGroup,
    shadow_bg: wgpu::BindGroup,
    material_bgl: wgpu::BindGroupLayout,
    terrain_bgl: wgpu::BindGroupLayout,
    skin_bgl: wgpu::BindGroupLayout,
    linear_sampler: wgpu::Sampler,
    white_tex_view: wgpu::TextureView,

    skin_buf: wgpu::Buffer,
    skin_bg: wgpu::BindGroup,

    shadow_pipe_solid: wgpu::RenderPipeline,
    shadow_pipe_double: wgpu::RenderPipeline,
    shadow_alpha_pipe: wgpu::RenderPipeline,
    shadow_skinned_pipe: wgpu::RenderPipeline,
    sky_pipe: wgpu::RenderPipeline,
    terrain_pipe: wgpu::RenderPipeline,
    pbr_pipe_solid: wgpu::RenderPipeline,
    pbr_pipe_double: wgpu::RenderPipeline,
    skinned_pbr_pipe: wgpu::RenderPipeline,
    water_pipe: wgpu::RenderPipeline,
    shaft_pipe: wgpu::RenderPipeline,
    lens_flare_pipe: wgpu::RenderPipeline,
    hud_pipe: wgpu::RenderPipeline,
    hud_vb: wgpu::Buffer,
    hud_vert_count: u32,
    debug_line_pipe: wgpu::RenderPipeline,
    debug_line_vb: wgpu::Buffer,
    debug_line_count: u32,
}

impl Renderer {
    pub fn new(window: Arc<Window>) -> Result<Self, RenderError> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let backends = if cfg!(target_os = "android") {
            wgpu::Backends::VULKAN | wgpu::Backends::GL
        } else {
            wgpu::Backends::all()
        };
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let surface = instance
            .create_surface(window)
            .map_err(|e| RenderError::CreateSurface(e.to_string()))?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or(RenderError::AdapterNotFound)?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = [
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::Immediate,
            wgpu::PresentMode::AutoNoVsync,
            wgpu::PresentMode::Fifo,
        ]
        .into_iter()
        .find(|m| caps.present_modes.contains(m))
        .unwrap_or(wgpu::PresentMode::Fifo);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };

        Self::init_with_adapter(instance, adapter, Some(surface), Some(config), format, width, height)
    }

    /// Create an offscreen/headless renderer (used for automated parity screenshots and CI rendering).
    pub fn new_headless(width: u32, height: u32) -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        })
        .ok_or(RenderError::AdapterNotFound)?;

        Self::init_with_adapter(
            instance,
            adapter,
            None,
            None,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            width.max(1),
            height.max(1),
        )
    }

    fn init_with_adapter(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        surface: Option<wgpu::Surface<'static>>,
        config: Option<wgpu::SurfaceConfiguration>,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<Self, RenderError> {
        log::info!(
            "Aetheria-Engine GPU adapter: {:?} ({:?})",
            adapter.get_info().name,
            adapter.get_info().backend
        );

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("aetheria_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| RenderError::RequestDevice(e.to_string()))?;

        if let (Some(surf), Some(cfg)) = (&surface, &config) {
            surf.configure(&device, cfg);
        }

        let depth_view = Self::create_depth_view(&device, width, height);
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow_map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let white_tex_view = upload_rgba_texture(
            &device,
            &queue,
            "white_fallback",
            &LoadedTexture {
                width: 1,
                height: 1,
                rgba: vec![255, 255, 255, 255],
            },
        );

        let init_uniform = GlobalUniforms {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0; 4],
            light_dir: [0.0, 1.0, 0.0, 1.0],
            light_color: [1.0; 4],
            sky_top: [0.2, 0.4, 0.6, 1.0],
            sky_horizon: [0.7, 0.7, 0.6, 0.5],
            ground_bounce: [0.2, 0.18, 0.15, 0.6],
            fog_color: [0.7, 0.7, 0.6, 0.005],
            shaft_color: [1.0, 0.85, 0.6, 0.25],
            params: [0.9, 0.5, 0.0, 1.0],
            sun_dir: [0.4, 0.6, 0.4, WATER_Y],
            moon_dir: [-0.4, 0.5, -0.4, 0.0020],
            crush: [[0.0; 4]; 4],
        };
        let global_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("global_uniforms"),
            contents: bytemuck::bytes_of(&init_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("global_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("global_bg"),
            layout: &global_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: global_buf.as_entire_binding(),
            }],
        });

        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow_bg"),
            layout: &shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let material_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let terrain_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain_bgl"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let skin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("skin_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let skin_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skin_uniforms"),
            contents: bytemuck::bytes_of(&SkinUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let skin_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skin_bg"),
            layout: &skin_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: skin_buf.as_entire_binding(),
            }],
        });

        let shadow_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow_pipe_layout"),
            bind_group_layouts: &[&global_bgl],
            push_constant_ranges: &[],
        });
        let shadow_alpha_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow_alpha_layout"),
            bind_group_layouts: &[&global_bgl, &material_bgl],
            push_constant_ranges: &[],
        });
        let shadow_skin_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow_skin_layout"),
            bind_group_layouts: &[&global_bgl, &skin_bgl],
            push_constant_ranges: &[],
        });
        let terrain_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain_pipe_layout"),
            bind_group_layouts: &[&global_bgl, &shadow_bgl, &terrain_bgl],
            push_constant_ranges: &[],
        });
        let pbr_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pbr_pipe_layout"),
            bind_group_layouts: &[&global_bgl, &shadow_bgl, &material_bgl],
            push_constant_ranges: &[],
        });
        let skinned_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("skinned_pipe_layout"),
            bind_group_layouts: &[&global_bgl, &shadow_bgl, &material_bgl, &skin_bgl],
            push_constant_ranges: &[],
        });
        let water_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water_pipe_layout"),
            bind_group_layouts: &[&global_bgl, &shadow_bgl],
            push_constant_ranges: &[],
        });
        let hud_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hud_pipe_layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });

        let shadow_mod = Self::load_shader(&device, "shadow", include_str!("shaders/shadow.wgsl"));
        let shadow_alpha_mod = Self::load_shader(&device, "shadow_alpha", include_str!("shaders/shadow_alpha.wgsl"));
        let shadow_skin_mod = Self::load_shader(&device, "shadow_skin", include_str!("shaders/shadow_skinned.wgsl"));
        let sky_mod = Self::load_shader(&device, "sky", include_str!("shaders/sky.wgsl"));
        let terrain_mod = Self::load_shader(&device, "terrain", include_str!("shaders/terrain.wgsl"));
        let pbr_mod = Self::load_shader(&device, "pbr", include_str!("shaders/pbr.wgsl"));
        let skinned_mod = Self::load_shader(&device, "skinned_pbr", include_str!("shaders/skinned_pbr.wgsl"));
        let water_mod = Self::load_shader(&device, "water", include_str!("shaders/water.wgsl"));
        let shaft_mod = Self::load_shader(&device, "shaft", include_str!("shaders/shaft.wgsl"));
        let flare_mod = Self::load_shader(&device, "lens_flare", include_str!("shaders/lens_flare.wgsl"));
        let hud_mod = Self::load_shader(&device, "hud", include_str!("shaders/hud.wgsl"));

        let vbufs = [raw_vertex_layout(), InstanceRaw::vertex_layout()];
        let svbufs = [skinned_vertex_layout()];
        let depth_shadow = Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 1.8,
                clamp: 0.0,
            },
        });

        let make_shadow_pipe = |label: &str, cull: Option<wgpu::Face>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&shadow_pipe_layout),
                vertex: wgpu::VertexState {
                    module: &shadow_mod,
                    entry_point: Some("vs_main"),
                    buffers: &vbufs,
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: depth_shadow.clone(),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let shadow_pipe_solid = make_shadow_pipe("shadow_solid", Some(wgpu::Face::Back));
        let shadow_pipe_double = make_shadow_pipe("shadow_double", None);

        let shadow_alpha_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow_alpha"),
            layout: Some(&shadow_alpha_layout),
            vertex: wgpu::VertexState {
                module: &shadow_alpha_mod,
                entry_point: Some("vs_main"),
                buffers: &vbufs,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shadow_alpha_mod,
                entry_point: Some("fs_main"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_shadow.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let shadow_skinned_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow_skinned"),
            layout: Some(&shadow_skin_layout),
            vertex: wgpu::VertexState {
                module: &shadow_skin_mod,
                entry_point: Some("vs_main"),
                buffers: &svbufs,
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: depth_shadow,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let sky_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky_pipe"),
            layout: Some(&shadow_pipe_layout),
            vertex: wgpu::VertexState {
                module: &sky_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let terrain_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain_pipe"),
            layout: Some(&terrain_pipe_layout),
            vertex: wgpu::VertexState {
                module: &terrain_mod,
                entry_point: Some("vs_main"),
                buffers: &vbufs,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &terrain_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let make_pbr_pipe = |label: &str, cull: Option<wgpu::Face>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pbr_pipe_layout),
                vertex: wgpu::VertexState {
                    module: &pbr_mod,
                    entry_point: Some("vs_main"),
                    buffers: &vbufs,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &pbr_mod,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let pbr_pipe_solid = make_pbr_pipe("pbr_solid", Some(wgpu::Face::Back));
        let pbr_pipe_double = make_pbr_pipe("pbr_double", None);

        let skinned_pbr_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("skinned_pbr_pipe"),
            layout: Some(&skinned_pipe_layout),
            vertex: wgpu::VertexState {
                module: &skinned_mod,
                entry_point: Some("vs_main"),
                buffers: &svbufs,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &skinned_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let water_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("water_pipe"),
            layout: Some(&water_pipe_layout),
            vertex: wgpu::VertexState {
                module: &water_mod,
                entry_point: Some("vs_main"),
                buffers: &vbufs,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &water_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let additive_blend = Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        });

        let shaft_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shaft_pipe"),
            layout: Some(&shadow_pipe_layout),
            vertex: wgpu::VertexState {
                module: &shaft_mod,
                entry_point: Some("vs_main"),
                buffers: &vbufs,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shaft_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: additive_blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let lens_flare_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lens_flare_pipe"),
            layout: Some(&shadow_pipe_layout),
            vertex: wgpu::VertexState {
                module: &flare_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &flare_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: additive_blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let hud_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hud_pipe"),
            layout: Some(&hud_pipe_layout),
            vertex: wgpu::VertexState {
                module: &hud_mod,
                entry_point: Some("vs_main"),
                buffers: &[HudVertex::vertex_layout()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &hud_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let hud_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hud_vb"),
            size: (MAX_HUD_VERTS * std::mem::size_of::<HudVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let debug_line_mod = Self::load_shader(&device, "debug_lines", include_str!("shaders/debug_lines.wgsl"));
        let debug_line_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("debug_line_layout"),
            bind_group_layouts: &[&global_bgl],
            push_constant_ranges: &[],
        });
        const DEBUG_LINE_ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x4,
        ];
        let debug_line_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("debug_line_pipe"),
            layout: Some(&debug_line_layout),
            vertex: wgpu::VertexState {
                module: &debug_line_mod,
                entry_point: Some("vs_main"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<DebugLineVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &DEBUG_LINE_ATTRS,
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &debug_line_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let debug_line_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debug_line_vb"),
            size: (MAX_DEBUG_LINE_VERTS * std::mem::size_of::<DebugLineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            instance,
            surface,
            config,
            target_format: format,
            device,
            queue,
            size: (width, height),
            last_stats: RenderStats::default(),
            crush_zones: [GrassCrushZone::default(); 4],
            shadow_extent: 56.0,
            depth_view,
            shadow_view,
            global_buf,
            global_bg,
            shadow_bg,
            material_bgl,
            terrain_bgl,
            skin_bgl,
            linear_sampler,
            white_tex_view,
            skin_buf,
            skin_bg,
            shadow_pipe_solid,
            shadow_pipe_double,
            shadow_alpha_pipe,
            shadow_skinned_pipe,
            sky_pipe,
            terrain_pipe,
            pbr_pipe_solid,
            pbr_pipe_double,
            skinned_pbr_pipe,
            water_pipe,
            shaft_pipe,
            lens_flare_pipe,
            hud_pipe,
            hud_vb,
            hud_vert_count: 0,
            debug_line_pipe,
            debug_line_vb,
            debug_line_count: 0,
        })
    }

    pub fn replace_surface(&mut self, window: Arc<Window>) -> Result<(), RenderError> {
        let surface = self
            .instance
            .create_surface(window.clone())
            .map_err(|e| RenderError::CreateSurface(e.to_string()))?;
        let size = window.inner_size();
        self.surface = Some(surface);
        self.resize(size.width.max(1), size.height.max(1));
        Ok(())
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.size = (width, height);
        if let (Some(surf), Some(cfg)) = (&self.surface, &mut self.config) {
            cfg.width = width;
            cfg.height = height;
            surf.configure(&self.device, cfg);
        }
        self.depth_view = Self::create_depth_view(&self.device, width, height);
    }

    pub fn create_material_bg(
        &self,
        label: &str,
        albedo: Option<&LoadedTexture>,
        alpha_cutoff: f32,
        emissive: [f32; 3],
    ) -> wgpu::BindGroup {
        let view = if let Some(tex) = albedo {
            upload_rgba_texture(&self.device, &self.queue, &format!("{label}_tex"), tex)
        } else {
            self.white_tex_view.clone()
        };
        let params = MaterialParams {
            params: [alpha_cutoff, emissive[0], emissive[1], emissive[2]],
        };
        let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_matu")),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}_mbg")),
            layout: &self.material_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf.as_entire_binding(),
                },
            ],
        })
    }

    pub fn create_terrain_bg(
        &self,
        grass: Option<&LoadedTexture>,
        forest: Option<&LoadedTexture>,
        dirt: Option<&LoadedTexture>,
        sand: Option<&LoadedTexture>,
        cliff: Option<&LoadedTexture>,
    ) -> wgpu::BindGroup {
        let up = |name: &str, t: Option<&LoadedTexture>| {
            t.map(|im| upload_rgba_texture(&self.device, &self.queue, name, im))
                .unwrap_or_else(|| self.white_tex_view.clone())
        };
        let v0 = up("t_grass", grass);
        let v1 = up("t_forest", forest);
        let v2 = up("t_dirt", dirt);
        let v3 = up("t_sand", sand);
        let v4 = up("t_cliff", cliff);
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain_bg"),
            layout: &self.terrain_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&v0) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&v1) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&v2) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&v3) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&v4) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
            ],
        })
    }

    pub fn create_batch(
        &self,
        label: &str,
        raw: &RawMesh,
        instances: &[InstanceRaw],
        albedo: Option<&LoadedTexture>,
        alpha_cutoff: f32,
        emissive: [f32; 3],
        cast_shadow: bool,
        double_sided: bool,
    ) -> DrawBatch {
        DrawBatch {
            mesh: GpuMesh::from_raw(&self.device, label, raw),
            instances: InstanceBuffer::new(&self.device, &format!("{label}_inst"), instances),
            material_bg: self.create_material_bg(label, albedo, alpha_cutoff, emissive),
            alpha_cutoff,
            cast_shadow,
            double_sided,
        }
    }

    pub fn create_batch_with_bg(
        &self,
        label: &str,
        raw: &RawMesh,
        instances: &[InstanceRaw],
        material_bg: wgpu::BindGroup,
        alpha_cutoff: f32,
        cast_shadow: bool,
        double_sided: bool,
    ) -> DrawBatch {
        DrawBatch {
            mesh: GpuMesh::from_raw(&self.device, label, raw),
            instances: InstanceBuffer::new(&self.device, &format!("{label}_inst"), instances),
            material_bg,
            alpha_cutoff,
            cast_shadow,
            double_sided,
        }
    }

    pub fn create_skinned_batch(&self, label: &str, prim: &SkinnedPrimitive) -> SkinnedBatch {
        let skin_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_skin_u")),
            contents: bytemuck::bytes_of(&SkinUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let skin_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}_skin_bg")),
            layout: &self.skin_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: skin_buf.as_entire_binding(),
            }],
        });
        SkinnedBatch {
            mesh: GpuMesh::from_skinned(&self.device, label, &prim.vertices, &prim.indices),
            material_bg: self.create_material_bg(label, prim.albedo_texture.as_ref(), 0.0, [0.0; 3]),
            skin_buf,
            skin_bg,
            double_sided: prim.double_sided,
            cast_shadow: true,
            visible: true,
        }
    }

    pub fn update_skinned_batch(&self, sb: &SkinnedBatch, skin: &SkinUniforms) {
        self.queue.write_buffer(&sb.skin_buf, 0, bytemuck::bytes_of(skin));
    }

    pub fn update_skin_uniforms(&self, skin: &SkinUniforms) {
        self.queue.write_buffer(&self.skin_buf, 0, bytemuck::bytes_of(skin));
    }

    pub fn upload_hud(&mut self, verts: &[HudVertex]) {
        let n = verts.len().min(MAX_HUD_VERTS);
        if n > 0 {
            self.queue.write_buffer(&self.hud_vb, 0, bytemuck::cast_slice(&verts[..n]));
        }
        self.hud_vert_count = n as u32;
    }

    /// Uploads collider wireframe line vertices (pass empty slice when debug view is OFF).
    pub fn upload_debug_lines(&mut self, verts: &[DebugLineVertex]) {
        let n = verts.len().min(MAX_DEBUG_LINE_VERTS);
        if n > 0 {
            self.queue.write_buffer(&self.debug_line_vb, 0, bytemuck::cast_slice(&verts[..n]));
        }
        self.debug_line_count = n as u32;
    }

    fn compute_light_vp(focus: Vec3, light_dir: Vec3, extent: f32) -> Mat4 {
        let texel_world = (extent * 2.0) / SHADOW_MAP_SIZE as f32;
        let l = light_dir.normalize();
        let up = if l.y.abs() > 0.96 { Vec3::Z } else { Vec3::Y };
        let light_view_raw = Mat4::look_at_rh(focus + l * 95.0, focus, up);
        let mut focus_ls = light_view_raw.transform_point3(focus);
        focus_ls.x = (focus_ls.x / texel_world).floor() * texel_world;
        focus_ls.y = (focus_ls.y / texel_world).floor() * texel_world;
        let snapped_focus = light_view_raw.inverse().transform_point3(focus_ls);
        let light_view = Mat4::look_at_rh(snapped_focus + l * 95.0, snapped_focus, up);
        let light_proj = Mat4::orthographic_rh(-extent, extent, -extent, extent, 1.0, 220.0);
        light_proj * light_view
    }

    #[allow(clippy::too_many_arguments)]
    fn record_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        camera: &Camera3D,
        lighting: &LightingState,
        focus: Vec3,
        time_sec: f32,
        terrain_batch: &DrawBatch,
        terrain_bg: &wgpu::BindGroup,
        skinned_batches: &[SkinnedBatch],
        opaque_batches: &[&DrawBatch],
        water_batch: &DrawBatch,
        shaft_batch: &DrawBatch,
    ) -> RenderStats {
        let vp = camera.view_proj();
        let inv_vp = vp.inverse();
        let light_vp = Self::compute_light_vp(focus, lighting.light_dir, self.shadow_extent);

        let globals = GlobalUniforms {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            camera_pos: [camera.position.x, camera.position.y, camera.position.z, time_sec],
            light_dir: [
                lighting.light_dir.x,
                lighting.light_dir.y,
                lighting.light_dir.z,
                if lighting.is_day { 1.0 } else { 0.0 },
            ],
            light_color: [
                lighting.light_color.x,
                lighting.light_color.y,
                lighting.light_color.z,
                lighting.light_intensity,
            ],
            sky_top: [lighting.sky_top.x, lighting.sky_top.y, lighting.sky_top.z, lighting.day_factor],
            sky_horizon: [lighting.sky_horizon.x, lighting.sky_horizon.y, lighting.sky_horizon.z, lighting.golden_factor],
            ground_bounce: [lighting.ground_bounce.x, lighting.ground_bounce.y, lighting.ground_bounce.z, lighting.hemi_intensity],
            fog_color: [lighting.fog_color.x, lighting.fog_color.y, lighting.fog_color.z, lighting.fog_density],
            shaft_color: [lighting.shaft_color.x, lighting.shaft_color.y, lighting.shaft_color.z, lighting.shaft_opacity],
            params: [lighting.exposure, lighting.sun_dir.y, lighting.moon_dir.y, 1.0],
            sun_dir: [lighting.sun_dir.x, lighting.sun_dir.y, lighting.sun_dir.z, WATER_Y],
            moon_dir: [lighting.moon_dir.x, lighting.moon_dir.y, lighting.moon_dir.z, 0.0022],
            crush: [
                self.crush_zones[0].to_array(),
                self.crush_zones[1].to_array(),
                self.crush_zones[2].to_array(),
                self.crush_zones[3].to_array(),
            ],
        };
        self.queue.write_buffer(&self.global_buf, 0, bytemuck::bytes_of(&globals));

        let mut stats = RenderStats::default();

        // Pass 1: Tight Directional Shadow Depth Pass (near/important casters only — zero grass!)
        {
            let mut sp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            sp.set_bind_group(0, &self.global_bg, &[]);
            for batch in opaque_batches {
                if !batch.cast_shadow || batch.instances.count == 0 {
                    continue;
                }
                if batch.alpha_cutoff > 0.001 {
                    sp.set_pipeline(&self.shadow_alpha_pipe);
                    sp.set_bind_group(1, &batch.material_bg, &[]);
                } else {
                    sp.set_pipeline(if batch.double_sided {
                        &self.shadow_pipe_double
                    } else {
                        &self.shadow_pipe_solid
                    });
                }
                sp.set_vertex_buffer(0, batch.mesh.vertex_buf.slice(..));
                sp.set_vertex_buffer(1, batch.instances.buffer.slice(..));
                sp.set_index_buffer(batch.mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                sp.draw_indexed(0..batch.mesh.index_count, 0, 0..batch.instances.count);
                stats.shadow_draw_calls += 1;
                stats.shadow_casters += batch.instances.count;
            }
            if !skinned_batches.is_empty() {
                sp.set_pipeline(&self.shadow_skinned_pipe);
                sp.set_bind_group(0, &self.global_bg, &[]);
                for sb in skinned_batches {
                    if !sb.visible || !sb.cast_shadow {
                        continue;
                    }
                    sp.set_bind_group(1, &sb.skin_bg, &[]);
                    sp.set_vertex_buffer(0, sb.mesh.vertex_buf.slice(..));
                    sp.set_index_buffer(sb.mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    sp.draw_indexed(0..sb.mesh.index_count, 0, 0..1);
                    stats.shadow_draw_calls += 1;
                    stats.shadow_casters += 1;
                }
            }
        }

        // Pass 2: Main Frame
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: lighting.sky_horizon.x as f64,
                            g: lighting.sky_horizon.y as f64,
                            b: lighting.sky_horizon.z as f64,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // Sky
            rp.set_pipeline(&self.sky_pipe);
            rp.set_bind_group(0, &self.global_bg, &[]);
            rp.draw(0..3, 0..1);
            stats.main_draw_calls += 1;
            stats.visible_triangles += 1;

            // Terrain
            rp.set_pipeline(&self.terrain_pipe);
            rp.set_bind_group(0, &self.global_bg, &[]);
            rp.set_bind_group(1, &self.shadow_bg, &[]);
            rp.set_bind_group(2, terrain_bg, &[]);
            rp.set_vertex_buffer(0, terrain_batch.mesh.vertex_buf.slice(..));
            rp.set_vertex_buffer(1, terrain_batch.instances.buffer.slice(..));
            rp.set_index_buffer(terrain_batch.mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..terrain_batch.mesh.index_count, 0, 0..1);
            stats.main_draw_calls += 1;
            stats.visible_triangles += (terrain_batch.mesh.index_count / 3) as u64;

            // Opaque + alpha-cutout instanced meshes
            rp.set_bind_group(0, &self.global_bg, &[]);
            rp.set_bind_group(1, &self.shadow_bg, &[]);
            for batch in opaque_batches {
                if batch.instances.count == 0 {
                    continue;
                }
                rp.set_pipeline(if batch.double_sided || batch.alpha_cutoff > 0.001 {
                    &self.pbr_pipe_double
                } else {
                    &self.pbr_pipe_solid
                });
                rp.set_bind_group(2, &batch.material_bg, &[]);
                rp.set_vertex_buffer(0, batch.mesh.vertex_buf.slice(..));
                rp.set_vertex_buffer(1, batch.instances.buffer.slice(..));
                rp.set_index_buffer(batch.mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..batch.mesh.index_count, 0, 0..batch.instances.count);
                stats.main_draw_calls += 1;
                stats.visible_triangles += (batch.mesh.index_count / 3) as u64 * batch.instances.count as u64;
            }

            // Rigged 49-bone characters (new Wade + Lava Golem + Frost Wyvern + Swamp Brute)
            if !skinned_batches.is_empty() {
                rp.set_pipeline(&self.skinned_pbr_pipe);
                rp.set_bind_group(0, &self.global_bg, &[]);
                rp.set_bind_group(1, &self.shadow_bg, &[]);
                for sb in skinned_batches {
                    if !sb.visible {
                        continue;
                    }
                    rp.set_bind_group(2, &sb.material_bg, &[]);
                    rp.set_bind_group(3, &sb.skin_bg, &[]);
                    rp.set_vertex_buffer(0, sb.mesh.vertex_buf.slice(..));
                    rp.set_index_buffer(sb.mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..sb.mesh.index_count, 0, 0..1);
                    stats.main_draw_calls += 1;
                    stats.visible_triangles += (sb.mesh.index_count / 3) as u64;
                }
            }

            // Fresnel water
            if water_batch.instances.count > 0 {
                rp.set_pipeline(&self.water_pipe);
                rp.set_bind_group(0, &self.global_bg, &[]);
                rp.set_bind_group(1, &self.shadow_bg, &[]);
                rp.set_vertex_buffer(0, water_batch.mesh.vertex_buf.slice(..));
                rp.set_vertex_buffer(1, water_batch.instances.buffer.slice(..));
                rp.set_index_buffer(water_batch.mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..water_batch.mesh.index_count, 0, 0..water_batch.instances.count);
                stats.main_draw_calls += 1;
                stats.visible_triangles += (water_batch.mesh.index_count / 3) as u64 * water_batch.instances.count as u64;
            }

            // Volumetric Fresnel light shafts
            if shaft_batch.instances.count > 0 {
                rp.set_pipeline(&self.shaft_pipe);
                rp.set_bind_group(0, &self.global_bg, &[]);
                rp.set_vertex_buffer(0, shaft_batch.mesh.vertex_buf.slice(..));
                rp.set_vertex_buffer(1, shaft_batch.instances.buffer.slice(..));
                rp.set_index_buffer(shaft_batch.mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..shaft_batch.mesh.index_count, 0, 0..shaft_batch.instances.count);
                stats.main_draw_calls += 1;
                stats.visible_triangles += (shaft_batch.mesh.index_count / 3) as u64 * shaft_batch.instances.count as u64;
            }

            // Atmospheric sun bloom & optical lens reflection flare
            rp.set_pipeline(&self.lens_flare_pipe);
            rp.set_bind_group(0, &self.global_bg, &[]);
            rp.draw(0..3, 0..1);
            stats.main_draw_calls += 1;
            stats.visible_triangles += 1;

            // Optional P1 physics collider debug wireframe (OFF by default -> +0 DC in normal play)
            if self.debug_line_count > 0 {
                rp.set_pipeline(&self.debug_line_pipe);
                rp.set_bind_group(0, &self.global_bg, &[]);
                rp.set_vertex_buffer(0, self.debug_line_vb.slice(..));
                rp.draw(0..self.debug_line_count, 0..1);
                stats.main_draw_calls += 1;
            }

            // Zero-WebView Native GPU HUD
            if self.hud_vert_count > 0 {
                rp.set_pipeline(&self.hud_pipe);
                rp.set_vertex_buffer(0, self.hud_vb.slice(..));
                rp.draw(0..self.hud_vert_count, 0..1);
                stats.hud_draw_calls += 1;
                stats.visible_triangles += (self.hud_vert_count / 3) as u64;
            }
        }

        stats.total_draw_calls = stats.main_draw_calls + stats.shadow_draw_calls + stats.hud_draw_calls;
        self.last_stats = stats;
        stats
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        camera: &Camera3D,
        lighting: &LightingState,
        focus: Vec3,
        time_sec: f32,
        terrain_batch: &DrawBatch,
        terrain_bg: &wgpu::BindGroup,
        skinned_batches: &[SkinnedBatch],
        opaque_batches: &[&DrawBatch],
        water_batch: &DrawBatch,
        shaft_batch: &DrawBatch,
    ) -> Result<(), RenderError> {
        let output = match self.surface.as_ref().ok_or(RenderError::SurfaceLost)?.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.resize(self.size.0, self.size.1);
                return Err(RenderError::SurfaceLost);
            }
            Err(wgpu::SurfaceError::OutOfMemory) => return Err(RenderError::OutOfMemory),
            Err(_) => return Err(RenderError::SurfaceLost),
        };
        let color_view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame_enc"),
        });
        self.record_frame(
            &mut encoder,
            &color_view,
            camera,
            lighting,
            focus,
            time_sec,
            terrain_batch,
            terrain_bg,
            skinned_batches,
            opaque_batches,
            water_batch,
            shaft_batch,
        );
        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();
        Ok(())
    }

    /// Render a single frame to an offscreen RGBA8 buffer (used for real GPU screenshot proofs).
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_rgba(
        &mut self,
        camera: &Camera3D,
        lighting: &LightingState,
        focus: Vec3,
        time_sec: f32,
        terrain_batch: &DrawBatch,
        terrain_bg: &wgpu::BindGroup,
        skinned_batches: &[SkinnedBatch],
        opaque_batches: &[&DrawBatch],
        water_batch: &DrawBatch,
        shaft_batch: &DrawBatch,
    ) -> Result<(Vec<u8>, RenderStats), RenderError> {
        let (w, h) = self.size;
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_color"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bytes_per_pixel = 4u32;
        let unpadded = w * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = (unpadded + align - 1) / align * align;

        let read_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen_read"),
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("offscreen_enc"),
        });
        let stats = self.record_frame(
            &mut encoder,
            &color_view,
            camera,
            lighting,
            focus,
            time_sec,
            terrain_batch,
            terrain_bg,
            skinned_batches,
            opaque_batches,
            water_batch,
            shaft_batch,
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &read_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| RenderError::ReadbackFailed(e.to_string()))?
            .map_err(|e| RenderError::ReadbackFailed(e.to_string()))?;

        let mapped = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((unpadded * h) as usize);
        for row in 0..h {
            let start = (row * padded) as usize;
            rgba.extend_from_slice(&mapped[start..start + unpadded as usize]);
        }
        drop(mapped);
        read_buf.unmap();
        Ok((rgba, stats))
    }

    fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("main_depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    }

    fn load_shader(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ShaderModule {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        })
    }
}
