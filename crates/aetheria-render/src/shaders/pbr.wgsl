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
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) mat: vec4<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) light_pos: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    var p = in.pos;
    let sway_amp = in.mat.w;
    if (sway_amp > 0.001) {
        let t = u.camera_pos.w;
        let phase = model[3].x * 0.21 + model[3].z * 0.17;
        let h_fac = clamp(p.y * 0.22, 0.0, 1.0);
        p.x += sin(t * 1.45 + phase) * sway_amp * h_fac * u.params.w;
        p.z += cos(t * 1.18 + phase * 1.3) * sway_amp * 0.65 * h_fac * u.params.w;
    }

    let wp = model * vec4<f32>(p, 1.0);
    let norm_mat = mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz);
    let wn = normalize(norm_mat * in.normal);

    var out: VsOut;
    out.clip_pos = u.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = wn;
    out.color = in.color.rgb * in.tint.rgb;
    out.mat = in.mat;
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

    // Slope-scaled bias prevents shadow acne on rolling hills while keeping crisp contact shadows
    let bias = max(u.moon_dir.w * (1.0 - n_dot_l), 0.0005);
    let texel = 1.0 / 2048.0;
    var sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let off = vec2<f32>(f32(x), f32(y)) * texel * 1.15;
            sum += textureSampleCompare(shadow_map, shadow_sampler, uv + off, depth - bias);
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

fn micro_detail(uv: vec2<f32>) -> f32 {
    let g = sin(uv.x * 7.3) * cos(uv.y * 7.9) * 0.5 + sin((uv.x + uv.y) * 14.1) * 0.5;
    return 0.94 + g * 0.06;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let l = normalize(u.light_dir.xyz);
    let h = normalize(l + v);

    let rough = clamp(in.mat.x, 0.08, 1.0);
    let metal = clamp(in.mat.y, 0.0, 1.0);
    let rim_str = in.mat.z;

    // Slight procedural micro-variation so terrain/bark never look plastic
    let albedo = in.color * micro_detail(in.uv);

    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 0.001);
    let n_dot_h = max(dot(n, h), 0.0);
    let shadow = sample_shadow_pcf(in.light_pos, n_dot_l);

    // Wrapped translucency for backlit trees/grass (soft rim light through foliage)
    let is_foliage = in.mat.w > 0.001;
    let wrap = select(0.0, 0.32, is_foliage);
    let diff_term = max((dot(n, l) + wrap) / (1.0 + wrap), 0.0);
    let back_scatter = select(0.0, pow(max(dot(v, -l), 0.0), 3.0) * 0.42, is_foliage);

    // GGX-approximated PBR specular
    let f0 = mix(vec3<f32>(0.04), albedo, metal);
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - n_dot_v, 5.0);
    let shininess = mix(96.0, 6.0, rough * rough);
    let spec_pow = (shininess + 8.0) / (8.0 * 3.14159265) * pow(n_dot_h, shininess);
    let spec = fresnel * spec_pow * n_dot_l * (1.0 - rough * 0.65);

    // Direct sun/moon lighting strictly shaded opposite light source
    let direct_rad = u.light_color.rgb * u.light_color.w;
    let diffuse_albedo = albedo * (1.0 - metal);
    let direct = (diffuse_albedo * diff_term + spec * 0.45) * direct_rad * shadow
        + albedo * u.light_color.rgb * back_scatter * (0.35 + 0.65 * shadow);

    // Hemisphere ambient (sky zenith above, warm ground bounce below)
    let hemi_mix = n.y * 0.5 + 0.5;
    let hemi_col = mix(u.ground_bounce.rgb, mix(u.sky_horizon.rgb, u.sky_top.rgb, 0.45), hemi_mix);
    let ambient = albedo * hemi_col * u.ground_bounce.w;

    // Grazing Fresnel rim sheen (matches sunlit foliage & coat highlights in reference photos)
    let rim = pow(1.0 - n_dot_v, 3.2) * rim_str * (0.3 + 0.7 * max(dot(v, -l), 0.0));
    let rim_col = mix(u.sky_horizon.rgb, u.light_color.rgb, 0.55) * rim * (0.28 + 0.72 * shadow);

    var color = ambient + direct + rim_col;

    // Exponential squared distance + gentle valley height fog hides far horizon smoothly
    let dist = length(u.camera_pos.xyz - in.world_pos);
    let d_fog = dist * u.fog_color.w;
    let h_falloff = exp(-max(in.world_pos.y - 1.5, 0.0) * 0.045);
    let fog_amt = clamp(1.0 - exp(-(d_fog * d_fog) * (0.65 + 0.55 * h_falloff)), 0.0, 0.96);

    // In-scattering glow when looking toward the sun/moon through mist
    let sun_scatter = pow(max(dot(-v, l), 0.0), 5.0) * 0.42 * u.sky_horizon.w;
    let fog_col = mix(u.fog_color.rgb, u.light_color.rgb, clamp(sun_scatter, 0.0, 0.55));
    color = mix(color, fog_col, fog_amt);

    // ACES Filmic tonemapping (swapchain sRGB view converts linear -> sRGB automatically)
    let mapped = aces_tonemap(color * u.params.x);
    return vec4<f32>(mapped, 1.0);
}
