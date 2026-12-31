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

@group(2) @binding(0)
var tex_grass: texture_2d<f32>;
@group(2) @binding(1)
var tex_forest: texture_2d<f32>;
@group(2) @binding(2)
var tex_dirt: texture_2d<f32>;
@group(2) @binding(3)
var tex_sand: texture_2d<f32>;
@group(2) @binding(4)
var tex_cliff: texture_2d<f32>;
@group(2) @binding(5)
var t_sampler: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) weights: vec4<f32>, // x=dirt, y=forest, z=sand, w=cliff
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
    @location(2) weights: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) light_pos: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let wp = model * vec4<f32>(in.pos, 1.0);
    var out: VsOut;
    out.clip_pos = u.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = normalize((mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz)) * in.normal);
    out.weights = in.weights;
    out.uv = in.uv;
    out.light_pos = u.light_view_proj * wp;
    return out;
}

fn sample_shadow_pcf(light_pos: vec4<f32>, n_dot_l: f32) -> f32 {
    let proj = light_pos.xyz / max(light_pos.w, 1e-5);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }
    let bias = max(u.moon_dir.w * (1.0 - n_dot_l), 0.0006);
    let texel = 1.0 / 2048.0;
    var sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            sum += textureSampleCompare(shadow_map, shadow_sampler, uv + vec2<f32>(f32(x), f32(y)) * texel * 1.15, depth - bias);
        }
    }
    return sum / 9.0;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let g = textureSample(tex_grass, t_sampler, uv).rgb;
    let f = textureSample(tex_forest, t_sampler, uv * 0.85).rgb;
    let d = textureSample(tex_dirt, t_sampler, uv * 1.15).rgb;
    let s = textureSample(tex_sand, t_sampler, uv * 1.25).rgb;
    let c = textureSample(tex_cliff, t_sampler, uv * 0.72).rgb;

    var albedo = g;
    albedo = mix(albedo, f, in.weights.y * 0.85);
    albedo = mix(albedo, d, in.weights.x * 0.92);
    albedo = mix(albedo, s, in.weights.z * 0.92);
    albedo = mix(albedo, c, in.weights.w);

    // Subtle macro tonal breakup so distant meadows look organic, never tiled
    let macro_n = 0.90 + 0.16 * sin(in.world_pos.x * 0.055) * cos(in.world_pos.z * 0.048);
    albedo *= macro_n;

    let n = normalize(in.world_normal);
    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let l = normalize(u.light_dir.xyz);
    let n_dot_l = max(dot(n, l), 0.0);
    let shadow = sample_shadow_pcf(in.light_pos, n_dot_l);

    let direct = albedo * n_dot_l * u.light_color.rgb * u.light_color.w * shadow;
    let hemi_mix = n.y * 0.5 + 0.5;
    let hemi_col = mix(u.ground_bounce.rgb, mix(u.sky_horizon.rgb, u.sky_top.rgb, 0.45), hemi_mix);
    let ambient = albedo * hemi_col * u.ground_bounce.w;

    var color = ambient + direct;

    let dist = length(u.camera_pos.xyz - in.world_pos);
    let d_fog = dist * u.fog_color.w;
    let h_falloff = exp(-max(in.world_pos.y - 1.5, 0.0) * 0.045);
    let fog_amt = clamp(1.0 - exp(-(d_fog * d_fog) * (0.65 + 0.55 * h_falloff)), 0.0, 0.96);
    let sun_scatter = pow(max(dot(-v, l), 0.0), 5.0) * 0.42 * u.sky_horizon.w;
    let fog_col = mix(u.fog_color.rgb, u.light_color.rgb, clamp(sun_scatter, 0.0, 0.55));
    color = mix(color, fog_col, fog_amt);

    return vec4<f32>(aces_tonemap(color * u.params.x), 1.0);
}
