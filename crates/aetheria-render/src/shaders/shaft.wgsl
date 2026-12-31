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

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) alpha_mul: f32,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let wp = model * vec4<f32>(in.pos, 1.0);
    let norm_mat = mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz);
    var out: VsOut;
    out.clip_pos = u.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = normalize(norm_mat * in.normal);
    out.uv = in.uv;
    out.alpha_mul = in.tint.a;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let n = normalize(in.world_normal);
    // Soft silhouette edge fade so cones NEVER show hard geometry edges
    let fres = pow(abs(dot(n, v)), 2.2);
    // Taper softly at top (origin in canopy) and bottom (ground splash)
    let len_fade = smoothstep(0.0, 0.24, in.uv.y) * (1.0 - smoothstep(0.72, 1.0, in.uv.y));
    // Drifting dust-mote shimmer streaks along the shaft
    let t = u.camera_pos.w;
    let streaks = 0.72 + 0.28 * sin(in.uv.x * 18.85 + in.uv.y * 5.0 - t * 0.45);
    let dist_fade = smoothstep(2.5, 11.0, length(u.camera_pos.xyz - in.world_pos));
    let strength = u.shaft_color.w * fres * len_fade * streaks * dist_fade * in.alpha_mul;
    return vec4<f32>(u.shaft_color.rgb * strength, strength);
}
