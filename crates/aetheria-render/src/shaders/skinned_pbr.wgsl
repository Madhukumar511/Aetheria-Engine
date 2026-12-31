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

struct MaterialParams {
    params: vec4<f32>, // x = alpha_cutoff, yzw = emissive rgb
};

struct SkinUniforms {
    model: mat4x4<f32>,
    tint: vec4<f32>,
    mat: vec4<f32>, // x=rough, y=metal, z=rim, w=unused
    bones: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0)
var<uniform> u: GlobalUniforms;

@group(1) @binding(0)
var shadow_map: texture_depth_2d;
@group(1) @binding(1)
var shadow_sampler: sampler_comparison;

@group(2) @binding(0)
var albedo_tex: texture_2d<f32>;
@group(2) @binding(1)
var albedo_sampler: sampler;
@group(2) @binding(2)
var<uniform> mat_u: MaterialParams;

@group(3) @binding(0)
var<uniform> skin: SkinUniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) light_pos: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let skin_mat = skin.bones[in.joints.x] * in.weights.x
        + skin.bones[in.joints.y] * in.weights.y
        + skin.bones[in.joints.z] * in.weights.z
        + skin.bones[in.joints.w] * in.weights.w;
    let m = skin.model * skin_mat;
    let wp = m * vec4<f32>(in.pos, 1.0);
    let wn = normalize((mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz)) * in.normal);

    var out: VsOut;
    out.clip_pos = u.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = wn;
    out.color = in.color.rgb * skin.tint.rgb;
    out.uv = in.uv;
    out.light_pos = u.light_view_proj * wp;
    return out;
}

@vertex
fn vs_shadow(in: VsIn) -> @builtin(position) vec4<f32> {
    let skin_mat = skin.bones[in.joints.x] * in.weights.x
        + skin.bones[in.joints.y] * in.weights.y
        + skin.bones[in.joints.z] * in.weights.z
        + skin.bones[in.joints.w] * in.weights.w;
    let wp = (skin.model * skin_mat) * vec4<f32>(in.pos, 1.0);
    return u.light_view_proj * wp;
}

fn sample_shadow_pcf(light_pos: vec4<f32>, n_dot_l: f32) -> f32 {
    let proj = light_pos.xyz / max(light_pos.w, 1e-5);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }
    let bias = max(u.moon_dir.w * (1.0 - n_dot_l), 0.0005);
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
    let texel = textureSample(albedo_tex, albedo_sampler, in.uv);
    let n = normalize(in.world_normal);
    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let l = normalize(u.light_dir.xyz);
    let h = normalize(l + v);

    let rough = clamp(skin.mat.x, 0.08, 1.0);
    let metal = clamp(skin.mat.y, 0.0, 1.0);
    let rim_str = skin.mat.z;

    let albedo = texel.rgb * in.color;
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 0.001);
    let n_dot_h = max(dot(n, h), 0.0);
    let shadow = sample_shadow_pcf(in.light_pos, n_dot_l);

    let f0 = mix(vec3<f32>(0.04), albedo, metal);
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - n_dot_v, 5.0);
    let shininess = mix(96.0, 6.0, rough * rough);
    let spec_pow = (shininess + 8.0) / (8.0 * 3.14159265) * pow(n_dot_h, shininess);
    let spec = fresnel * spec_pow * n_dot_l * (1.0 - rough * 0.65);

    let direct_rad = u.light_color.rgb * u.light_color.w;
    let direct = (albedo * (1.0 - metal) * n_dot_l + spec * 0.52) * direct_rad * (0.14 + 0.86 * shadow);
    let cool_shade = mix(vec3<f32>(0.22, 0.28, 0.34), u.sky_top.rgb, 0.5);
    let hemi_col = mix(u.ground_bounce.rgb * 0.82, mix(u.sky_horizon.rgb, cool_shade, 0.55), n.y * 0.5 + 0.5);
    let ambient = albedo * hemi_col * u.ground_bounce.w * 0.78;
    let rim = pow(1.0 - n_dot_v, 2.8) * rim_str * (0.30 + 0.70 * max(dot(v, -l), 0.0));
    let rim_col = mix(u.sky_horizon.rgb, u.light_color.rgb, 0.72) * rim * (0.28 + 0.72 * shadow);

    let r_vec = reflect(-v, n);
    let r_sky = mix(u.sky_horizon.rgb, u.sky_top.rgb, pow(clamp(r_vec.y, 0.0, 1.0), 0.55));
    let r_env = mix(u.ground_bounce.rgb, r_sky, smoothstep(-0.12, 0.14, r_vec.y))
        + u.light_color.rgb * pow(max(dot(r_vec, l), 0.0), mix(48.0, 6.0, rough)) * (1.0 - rough) * 0.55;
    let env_refl = r_env * (0.04 + metal * 0.55 + (1.0 - rough) * 0.18) * (0.35 + 0.65 * shadow);

    var color = ambient + direct + rim_col + env_refl + mat_u.params.yzw;
    let dist = length(u.camera_pos.xyz - in.world_pos);
    let d_fog = dist * u.fog_color.w;
    let fog_amt = clamp(1.0 - exp(-(d_fog * d_fog)), 0.0, 0.96);
    color = mix(color, u.fog_color.rgb, fog_amt);

    // Teal-shadow / warm-highlight split color grade (from uploaded dboss shader)
    let lum = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    color *= mix(vec3<f32>(0.92, 1.03, 1.08), vec3<f32>(1.06, 1.0, 0.92), smoothstep(0.04, 0.85, lum));

    return vec4<f32>(aces_tonemap(color * u.params.x), 1.0);
}
