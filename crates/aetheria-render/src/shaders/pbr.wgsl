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
    crush: array<vec4<f32>, 4>,
};

struct MaterialParams {
    params: vec4<f32>, // x = alpha_cutoff, yzw = emissive rgb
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
    let h_fac = clamp(p.y * 0.45, 0.0, 1.0);
    if (sway_amp > 0.001) {
        let t = u.camera_pos.w;
        let phase = model[3].x * 0.21 + model[3].z * 0.17;
        p.x += sin(t * 1.45 + phase) * sway_amp * h_fac * u.params.w;
        p.z += cos(t * 1.18 + phase * 1.3) * sway_amp * 0.65 * h_fac * u.params.w;
    }

    var wp = model * vec4<f32>(p, 1.0);

    // Dynamic grass flattening & outward parting (tint.a < 0.5 marks grass cards only — trees untouched!)
    if (in.tint.a < 0.5) {
        let root_xz = model[3].xz;
        var squash = 0.0;
        var push_xz = vec2<f32>(0.0, 0.0);
        for (var k = 0; k < 4; k++) {
            let cz = u.crush[k];
            if (cz.w > 0.05) {
                let diff = root_xz - cz.xz;
                let dist = length(diff);
                let f = 1.0 - smoothstep(cz.w * 0.25, cz.w * 1.15, dist);
                squash = max(squash, f);
                if (dist > 0.001) {
                    push_xz += (diff / dist) * f * 0.72 * h_fac;
                }
            }
        }
        if (squash > 0.001) {
            let base_y = model[3].y;
            wp.y = mix(wp.y, base_y + 0.02, clamp(squash * 0.96, 0.0, 0.96));
            wp.x += push_xz.x;
            wp.z += push_xz.y;
        }
    }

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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel = textureSample(albedo_tex, albedo_sampler, in.uv);
    let cutoff = mat_u.params.x;
    if (cutoff > 0.001 && texel.a < cutoff) {
        discard;
    }

    let n = normalize(in.world_normal);
    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let l = normalize(u.light_dir.xyz);
    let h = normalize(l + v);

    let rough = clamp(in.mat.x, 0.08, 1.0);
    let metal = clamp(in.mat.y, 0.0, 1.0);
    let rim_str = in.mat.z;

    let is_foliage = in.mat.w > 0.001 || cutoff > 0.001;
    var grass_tint = vec3<f32>(1.0);
    if (is_foliage) {
        let tip = clamp(1.0 - in.uv.y, 0.0, 1.0);
        // Cool deep blue-green grass bases fading into sunlit golden-wheat tips!
        grass_tint = mix(vec3<f32>(0.50, 0.62, 0.68), vec3<f32>(1.14, 1.02, 0.74), smoothstep(0.10, 0.92, tip));
    }
    let albedo = texel.rgb * in.color * grass_tint;
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 0.001);
    let n_dot_h = max(dot(n, h), 0.0);
    let shadow = sample_shadow_pcf(in.light_pos, n_dot_l);

    let wrap = select(0.0, 0.36, is_foliage);
    let diff_term = max((dot(n, l) + wrap) / (1.0 + wrap), 0.0);
    let back_scatter = select(0.0, pow(max(dot(v, -l), 0.0), 2.8) * 0.48, is_foliage);

    let f0 = mix(vec3<f32>(0.04), albedo, metal);
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - n_dot_v, 5.0);
    let shininess = mix(96.0, 6.0, rough * rough);
    let spec_pow = (shininess + 8.0) / (8.0 * 3.14159265) * pow(n_dot_h, shininess);
    let spec = fresnel * spec_pow * n_dot_l * (1.0 - rough * 0.65);

    let direct_rad = u.light_color.rgb * u.light_color.w;
    let diffuse_albedo = albedo * (1.0 - metal);
    let direct = (diffuse_albedo * diff_term + spec * 0.48) * direct_rad * shadow
        + albedo * u.light_color.rgb * back_scatter * (0.34 + 0.66 * shadow);

    let hemi_mix = n.y * 0.5 + 0.5;
    let hemi_col = mix(u.ground_bounce.rgb, mix(u.sky_horizon.rgb, u.sky_top.rgb, 0.48), hemi_mix);
    let ambient = albedo * hemi_col * u.ground_bounce.w * 0.90;

    let rim = pow(1.0 - n_dot_v, 3.0) * rim_str * (0.32 + 0.68 * max(dot(v, -l), 0.0));
    let rim_col = mix(u.sky_horizon.rgb, u.light_color.rgb, 0.58) * rim * (0.30 + 0.70 * shadow);

    // Analytical sky/horizon/sun environment reflection (zero cubemap hitch)
    let r_vec = reflect(-v, n);
    let r_sky = mix(u.sky_horizon.rgb, u.sky_top.rgb, pow(clamp(r_vec.y, 0.0, 1.0), 0.55));
    let r_env = mix(u.ground_bounce.rgb, r_sky, smoothstep(-0.12, 0.14, r_vec.y))
        + u.light_color.rgb * pow(max(dot(r_vec, l), 0.0), mix(48.0, 6.0, rough)) * (1.0 - rough) * 0.55;
    let env_str = (0.06 + metal * 0.58 + (1.0 - rough) * 0.24) * (0.45 + 0.55 * fresnel.r);
    let env_refl = r_env * env_str * (0.35 + 0.65 * shadow);

    var color = ambient + direct + rim_col + env_refl + mat_u.params.yzw;

    let dist = length(u.camera_pos.xyz - in.world_pos);
    let d_fog = dist * u.fog_color.w;
    let h_falloff = exp(-max(in.world_pos.y - 1.5, 0.0) * 0.045);
    let fog_amt = clamp(1.0 - exp(-(d_fog * d_fog) * (0.65 + 0.55 * h_falloff)), 0.0, 0.96);
    let sun_scatter = pow(max(dot(-v, l), 0.0), 5.0) * 0.42 * u.sky_horizon.w;
    let fog_col = mix(u.fog_color.rgb, u.light_color.rgb, clamp(sun_scatter, 0.0, 0.55));
    color = mix(color, fog_col, fog_amt);

    // Teal-shadow / warm-highlight split color grade (from uploaded dboss shader)
    let lum = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    color *= mix(vec3<f32>(0.92, 1.03, 1.08), vec3<f32>(1.06, 1.0, 0.92), smoothstep(0.04, 0.85, lum));

    let mapped = aces_tonemap(color * u.params.x);
    return vec4<f32>(mapped, 1.0);
}
