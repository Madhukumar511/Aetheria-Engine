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

@group(0) @binding(0)
var<uniform> u: GlobalUniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) m0: vec4<f32>,
    @location(5) m1: vec4<f32>,
    @location(6) m2: vec4<f32>,
    @location(7) m3: vec4<f32>,
    @location(8) tint: vec4<f32>,
    @location(9) mat: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    var p = in.pos;
    // Match wind sway in shadow caster so tree/foliage shadows move naturally
    let sway_amp = in.mat.w;
    if (sway_amp > 0.001) {
        let t = u.camera_pos.w;
        let phase = model[3].x * 0.21 + model[3].z * 0.17;
        let h_fac = clamp(p.y * 0.22, 0.0, 1.0);
        p.x += sin(t * 1.45 + phase) * sway_amp * h_fac * u.params.w;
        p.z += cos(t * 1.18 + phase * 1.3) * sway_amp * 0.65 * h_fac * u.params.w;
    }
    let world_pos = model * vec4<f32>(p, 1.0);
    return u.light_view_proj * world_pos;
}
