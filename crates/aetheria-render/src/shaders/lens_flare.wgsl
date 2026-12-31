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
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[idx];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

fn soft_disc(p: vec2<f32>, center: vec2<f32>, radius: f32, aspect: f32) -> f32 {
    let d = vec2<f32>((p.x - center.x) * aspect, p.y - center.y);
    let dist = length(d) / max(radius, 0.001);
    return exp(-dist * dist * 2.2);
}

fn soft_ring(p: vec2<f32>, center: vec2<f32>, radius: f32, width: f32, aspect: f32) -> f32 {
    let d = vec2<f32>((p.x - center.x) * aspect, p.y - center.y);
    let dist = abs(length(d) - radius) / max(width, 0.001);
    return exp(-dist * dist * 2.5);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Only render optical glare when sun is above horizon and generally in front of camera
    let sun_dir = normalize(u.sun_dir.xyz);
    let day_vis = smoothstep(-0.04, 0.14, sun_dir.y);
    if (day_vis < 0.01) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let sun_world = u.camera_pos.xyz + sun_dir * 260.0;
    let sun_clip = u.view_proj * vec4<f32>(sun_world, 1.0);
    if (sun_clip.w <= 0.05) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let sun_ndc = sun_clip.xy / sun_clip.w;
    // Fade smoothly when sun moves outside view frustum
    let edge_dist = max(abs(sun_ndc.x), abs(sun_ndc.y));
    let on_screen = 1.0 - smoothstep(0.85, 1.55, edge_dist);
    if (on_screen < 0.01) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    // Derive exact viewport aspect ratio from inv_view_proj without changing GlobalUniforms ABI
    let rp = u.inv_view_proj * vec4<f32>(1.0, 0.0, 0.5, 1.0);
    let up = u.inv_view_proj * vec4<f32>(0.0, 1.0, 0.5, 1.0);
    let cp = u.inv_view_proj * vec4<f32>(0.0, 0.0, 0.5, 1.0);
    let dx = length(rp.xyz / rp.w - cp.xyz / cp.w);
    let dy = max(length(up.xyz / up.w - cp.xyz / cp.w), 0.0001);
    let aspect = clamp(dx / dy, 0.5, 3.0);
    let p = in.ndc;

    // 1. Dual-falloff sun halo (from uploaded dboss lighting code)
    let d_sun = vec2<f32>((p.x - sun_ndc.x) * aspect, p.y - sun_ndc.y) * 0.5;
    let dist = length(d_sun);
    let ray_tint = mix(vec3<f32>(1.0, 0.94, 0.82), vec3<f32>(1.0, 0.58, 0.28), u.sky_horizon.w);
    let halo = exp(-dist * 5.2) * 0.28 + exp(-dist * 18.0) * 0.46;
    var col = ray_tint * halo;

    // 2. 4-ring chromatic lens reflection ghosts along screen center axis
    let to_center = -sun_ndc;
    for (var i = 1; i <= 4; i++) {
        let fi = f32(i);
        let gp = sun_ndc + to_center * (fi * 0.42);
        let gd = length(vec2<f32>((p.x - gp.x) * aspect, p.y - gp.y) * 0.5);
        let ring = smoothstep(0.055, 0.0, abs(gd - (0.035 + fi * 0.018)));
        var gc = vec3<f32>(0.75, 0.45, 1.0);
        if (i == 1) {
            gc = vec3<f32>(0.35, 0.65, 1.0);
        } else if (i == 2) {
            gc = vec3<f32>(1.0, 0.55, 0.25);
        } else if (i == 3) {
            gc = vec3<f32>(0.40, 1.0, 0.75);
        }
        col += gc * ring * 0.16;
    }

    // Soft central emerald/violet flare glow to match reference photo
    let g_core = soft_disc(p, sun_ndc + to_center * 1.12, 0.24, aspect) * 0.10;
    col += mix(vec3<f32>(0.34, 0.88, 0.74), vec3<f32>(0.68, 0.42, 0.94), 0.35) * g_core;

    let strength = day_vis * on_screen * (0.76 + 0.24 * u.sky_horizon.w);
    col *= strength;
    return vec4<f32>(col, 0.0);
}
