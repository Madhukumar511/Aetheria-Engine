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

@group(1) @binding(0)
var shadow_map: texture_depth_2d;

@group(1) @binding(1)
var shadow_sampler: sampler_comparison;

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
    @location(1) light_pos: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    var p = in.pos;
    let t = u.camera_pos.w;
    let wp_base = model * vec4<f32>(p, 1.0);
    // Gentle animated lake/river swells
    let wave = sin(wp_base.x * 0.24 + t * 1.1) * 0.035
        + cos(wp_base.z * 0.19 - t * 0.85) * 0.03;
    p.y += wave;
    let wp = model * vec4<f32>(p, 1.0);

    var out: VsOut;
    out.clip_pos = u.view_proj * wp;
    out.world_pos = wp.xyz;
    out.light_pos = u.light_view_proj * wp;
    return out;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_shadow(light_pos: vec4<f32>) -> f32 {
    let proj = light_pos.xyz / max(light_pos.w, 1e-5);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998) {
        return 1.0;
    }
    return textureSampleCompare(shadow_map, shadow_sampler, uv, proj.z - 0.001);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let t = u.camera_pos.w;
    let p = in.world_pos.xz;
    // Dual-octave analytic ripple normal
    let r1x = cos(p.x * 0.95 + t * 1.35 + p.y * 0.42) * 0.055;
    let r1z = sin(p.y * 1.12 - t * 1.05 + p.x * 0.31) * 0.055;
    let r2x = cos(p.x * 2.1 - t * 1.9 - p.y * 1.2) * 0.025;
    let r2z = sin(p.y * 2.3 + t * 1.65 + p.x * 0.9) * 0.025;
    let n = normalize(vec3<f32>(-(r1x + r2x), 1.0, -(r1z + r2z)));

    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let refl = reflect(-v, n);
    let l = normalize(u.light_dir.xyz);
    let h = normalize(l + v);

    let ndotv = max(dot(n, v), 0.001);
    let fresnel = clamp(0.04 + 0.92 * pow(1.0 - ndotv, 4.2), 0.04, 0.94);

    // Analytic sky + cloud reflection mirror
    let sky_r = mix(u.sky_horizon.rgb, u.sky_top.rgb, pow(clamp(refl.y, 0.0, 1.0), 0.72));
    let sun_refl = pow(max(dot(refl, l), 0.0), 220.0) * 3.8 * u.light_color.w;
    let soft_refl = pow(max(dot(refl, l), 0.0), 18.0) * 0.35 * u.light_color.w;
    let spec_h = pow(max(dot(n, h), 0.0), 180.0) * 1.2;

    let deep_col = vec3<f32>(0.03, 0.08, 0.11) * (0.42 + 0.58 * u.sky_top.w);
    let shadow = 0.45 + 0.55 * sample_shadow(in.light_pos);

    var col = mix(deep_col, sky_r * 1.05, fresnel)
        + u.light_color.rgb * (sun_refl + soft_refl + spec_h) * shadow;

    // Distance fog matching terrain & sky
    let dist = length(u.camera_pos.xyz - in.world_pos);
    let d_fog = dist * u.fog_color.w;
    let fog_amt = clamp(1.0 - exp(-(d_fog * d_fog)), 0.0, 0.96);
    col = mix(col, u.fog_color.rgb, fog_amt);

    let mapped = aces_tonemap(col * u.params.x);
    let alpha = clamp(0.76 + fresnel * 0.22, 0.76, 0.96);
    return vec4<f32>(mapped, alpha);
}
