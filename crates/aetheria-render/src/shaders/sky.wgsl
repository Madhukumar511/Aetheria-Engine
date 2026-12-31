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

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    // Fullscreen triangle
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[idx];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.9999, 1.0);
    out.ndc = p;
    return out;
}

fn hash21(p_in: vec2<f32>) -> f32 {
    var p = fract(p_in * vec2<f32>(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let sm = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, sm.x), mix(c, d, sm.x), sm.y);
}

fn fbm(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 4; i++) {
        val += amp * noise2(p);
        p = p * 2.04 + vec2<f32>(11.7, 7.3);
        amp *= 0.5;
    }
    return val;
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
    let near_p = u.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far_p = u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let world_near = near_p.xyz / near_p.w;
    let world_far = far_p.xyz / far_p.w;
    let dir = normalize(world_far - world_near);

    let day_f = u.sky_top.w;
    let gold_f = u.sky_horizon.w;
    let elev = clamp(dir.y, -0.25, 1.0);

    // Sky dome gradient matching uploaded lighting reference (rich zenith + amber horizon)
    let horiz_blend = pow(clamp(elev, 0.0, 1.0), 0.55);
    var col = mix(u.sky_horizon.rgb, u.sky_top.rgb, horiz_blend);

    // Subtle below-horizon bounce so distant seam is invisible
    if (elev < 0.0) {
        col = mix(u.sky_horizon.rgb, u.ground_bounce.rgb, clamp(-elev * 2.6, 0.0, 1.0));
    }

    let sun_dir = normalize(u.sun_dir.xyz);
    let moon_dir = normalize(u.moon_dir.xyz);
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let moon_dot = max(dot(dir, moon_dir), 0.0);

    // Crisp sun disc + corona (from uploaded dboss sky shader)
    let sun_vis = clamp(sun_dir.y * 3.2 + 0.42, 0.0, 1.0) * smoothstep(-0.08, 0.05, sun_dir.y);
    let sun_col = mix(vec3<f32>(1.0, 0.95, 0.81), vec3<f32>(1.0, 0.48, 0.18), gold_f * 0.9);
    col += sun_col * (pow(sun_dot, 18.0) * 0.34 + pow(sun_dot, 160.0) * 0.85) * sun_vis;
    col += sun_col * smoothstep(0.9993, 0.99975, sun_dot) * 2.4 * sun_vis;

    // Crisp silver-blue moon disk and halo at night/dusk
    let night_vis = 1.0 - day_f;
    let moon_halo = pow(moon_dot, 22.0) * 0.30 * night_vis;
    let moon_disk = smoothstep(0.9990, 0.9995, moon_dot) * 1.15 * night_vis;
    col += vec3<f32>(0.55, 0.74, 1.0) * moon_halo + vec3<f32>(0.88, 0.94, 1.0) * moon_disk;

    // Stars at night (above horizon)
    if (night_vis > 0.15 && dir.y > 0.04) {
        let star_uv = dir.xz / (dir.y + 0.18) * 34.0;
        let star_n = hash21(floor(star_uv));
        if (star_n > 0.992) {
            let twinkle = 0.7 + 0.3 * sin(u.camera_pos.w * 2.2 + star_n * 190.0);
            col += vec3<f32>(0.85, 0.91, 1.0) * (star_n - 0.992) * 90.0 * night_vis * smoothstep(0.04, 0.28, dir.y) * twinkle;
        }
    }

    // Drifting layered FBM volumetric-style clouds
    if (dir.y > 0.02) {
        let t = u.camera_pos.w * 0.012;
        let cuv = dir.xz / (dir.y + 0.16) * 1.65 + vec2<f32>(t, t * 0.35);
        let d1 = fbm(cuv);
        let d2 = fbm(cuv * 2.1 - vec2<f32>(t * 0.8, 0.0));
        let cov = smoothstep(0.46, 0.78, d1 * 0.72 + d2 * 0.38);
        let horiz_fade = smoothstep(0.02, 0.22, dir.y);
        let cloud_lit = mix(
            vec3<f32>(0.16, 0.22, 0.30),
            u.sky_horizon.rgb * 1.15 + u.light_color.rgb * 0.28,
            day_f
        );
        let rim = pow(sun_dot, 5.0) * sun_vis * 0.48 + pow(moon_dot, 6.0) * night_vis * 0.22;
        let cloud_col = cloud_lit + u.light_color.rgb * rim * (1.0 - cov * 0.4);
        col = mix(col, cloud_col, cov * horiz_fade * 0.72);
    }

    // Match aerial horizon fog softly
    let toned = aces_tonemap(col * u.params.x);
    return vec4<f32>(toned, 1.0);
}
