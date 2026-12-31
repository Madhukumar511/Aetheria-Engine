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

    // 1. Soft atmospheric sun bloom/veil hugging the sun direction (controlled, no white blowout)
    let bloom_core = soft_disc(p, sun_ndc, 0.28, aspect) * 0.22;
    let bloom_wide = soft_disc(p, sun_ndc, 0.66, aspect) * 0.09;
    let veil_col = mix(vec3<f32>(1.0, 0.86, 0.64), u.light_color.rgb, 0.45);
    var col = veil_col * (bloom_core + bloom_wide);

    // 2. Chromatic optical lens reflection ghosts (teal/emerald core + soft violet/magenta rim)
    let axis = -sun_ndc;
    let g1 = soft_disc(p, sun_ndc + axis * 0.62, 0.10, aspect) * 0.13;
    let g2 = soft_disc(p, sun_ndc + axis * 1.12, 0.26, aspect) * 0.16;
    let g2_ring = soft_ring(p, sun_ndc + axis * 1.12, 0.27, 0.055, aspect) * 0.095;
    let g3 = soft_disc(p, sun_ndc + axis * 1.48, 0.36, aspect) * 0.12;
    let g4 = soft_ring(p, sun_ndc + axis * 1.68, 0.42, 0.095, aspect) * 0.10;
    let g5 = soft_disc(p, sun_ndc + axis * 0.30, 0.055, aspect) * 0.14;

    col += vec3<f32>(1.0, 0.82, 0.56) * g5;
    col += vec3<f32>(0.34, 0.88, 0.74) * (g1 + g2 * 0.92);
    col += vec3<f32>(0.48, 0.84, 0.98) * g2_ring;
    col += vec3<f32>(0.30, 0.80, 0.62) * g3 * 0.68;
    col += vec3<f32>(0.68, 0.42, 0.94) * (g4 + g3 * 0.52);

    let strength = day_vis * on_screen * (0.78 + 0.22 * u.sky_horizon.w);
    col *= strength;
    return vec4<f32>(col, 0.0);
}
