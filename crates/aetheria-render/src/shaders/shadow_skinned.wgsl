struct GlobalUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    light_dir: vec4<f32>,
    light_color: vec4<f32>,
    sky_top: vec4<f32>,
    sky_horizon: vec4<f32>,
    ground_bounce: vec4<f32>,
    fog_color: vec4<f32>,
    shaft_color: vec4<f32>,
    params: vec4<f32>,
    sun_dir: vec4<f32>,
    moon_dir: vec4<f32>,
};

struct SkinUniforms {
    model: mat4x4<f32>,
    tint: vec4<f32>,
    mat: vec4<f32>,
    bones: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0)
var<uniform> u: GlobalUniforms;

@group(1) @binding(0)
var<uniform> skin: SkinUniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> @builtin(position) vec4<f32> {
    let skin_mat = skin.bones[in.joints.x] * in.weights.x
        + skin.bones[in.joints.y] * in.weights.y
        + skin.bones[in.joints.z] * in.weights.z
        + skin.bones[in.joints.w] * in.weights.w;
    let wp = (skin.model * skin_mat) * vec4<f32>(in.pos, 1.0);
    return u.light_view_proj * wp;
}
