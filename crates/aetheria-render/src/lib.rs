pub mod hud;
pub mod mesh;
pub mod renderer;

pub use hud::{DebugOverlay, HudBuilder, HudSnapshot, HudVertex};
pub use mesh::{
    DrawBatch, GlobalUniforms, GpuMesh, InstanceBuffer, InstanceRaw, MaterialParams, SkinUniforms,
    SkinnedBatch,
};
pub use renderer::{RenderError, RenderStats, Renderer, SHADOW_MAP_SIZE};
pub use wgpu;

#[cfg(test)]
mod tests {
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    #[test]
    fn all_wgsl_shaders_parse_and_validate() {
        let shaders = [
            ("shadow.wgsl", include_str!("shaders/shadow.wgsl")),
            ("shadow_alpha.wgsl", include_str!("shaders/shadow_alpha.wgsl")),
            ("shadow_skinned.wgsl", include_str!("shaders/shadow_skinned.wgsl")),
            ("sky.wgsl", include_str!("shaders/sky.wgsl")),
            ("terrain.wgsl", include_str!("shaders/terrain.wgsl")),
            ("pbr.wgsl", include_str!("shaders/pbr.wgsl")),
            ("skinned_pbr.wgsl", include_str!("shaders/skinned_pbr.wgsl")),
            ("water.wgsl", include_str!("shaders/water.wgsl")),
            ("shaft.wgsl", include_str!("shaders/shaft.wgsl")),
            ("lens_flare.wgsl", include_str!("shaders/lens_flare.wgsl")),
            ("debug_lines.wgsl", include_str!("shaders/debug_lines.wgsl")),
            ("hud.wgsl", include_str!("shaders/hud.wgsl")),
        ];
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
        for (name, src) in shaders {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse error in {name}:\n{}", e.emit_to_string(src)));
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL validation error in {name}:\n{e:?}"));
        }
    }
}
