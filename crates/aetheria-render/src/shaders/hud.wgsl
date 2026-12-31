struct VsIn {
    @location(0) pos: vec2<f32>,      // NDC (-1..1)
    @location(1) uv: vec2<f32>,       // Local quad UV (0..1)
    @location(2) color: vec4<f32>,    // RGBA linear
    @location(3) params: vec4<f32>,   // x = radius (0..0.5), y = ring_thickness (0 = filled), z = softness, w = aspect
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    out.params = in.params;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let p = (in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(in.params.w, 1.0);
    let half_ext = vec2<f32>(0.5 * in.params.w, 0.5);
    let r = in.params.x;
    let q = abs(p) - (half_ext - vec2<f32>(r, r));
    let sdf = length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
    let soft = max(in.params.z, 0.01);

    var cov = 1.0 - smoothstep(-soft, soft, sdf);
    let ring = in.params.y;
    if (ring > 0.001) {
        let inner = 1.0 - smoothstep(-soft, soft, sdf + ring);
        cov = clamp(cov - inner, 0.0, 1.0);
    }
    let a = in.color.a * cov;
    if (a < 0.004) {
        discard;
    }
    return vec4<f32>(in.color.rgb * a, a);
}
