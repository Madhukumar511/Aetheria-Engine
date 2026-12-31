pub mod hud;
pub mod mesh;
pub mod renderer;

pub use hud::{HudBuilder, HudVertex};
pub use mesh::{DrawBatch, GlobalUniforms, GpuMesh, InstanceBuffer, InstanceRaw};
pub use renderer::{RenderError, Renderer, SHADOW_MAP_SIZE};
pub use wgpu;

#[cfg(test)]
mod tests {
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    #[test]
    fn all_wgsl_shaders_parse_and_validate() {
        let shaders = [
            ("shadow.wgsl", include_str!("shaders/shadow.wgsl")),
            ("sky.wgsl", include_str!("shaders/sky.wgsl")),
            ("pbr.wgsl", include_str!("shaders/pbr.wgsl")),
            ("water.wgsl", include_str!("shaders/water.wgsl")),
            ("shaft.wgsl", include_str!("shaders/shaft.wgsl")),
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
