pub mod gltf_loader;
pub mod procedural;

pub use gltf_loader::{load_glb_bytes, LoadedModel, LoadedPrimitive, LoadedTexture};
pub use procedural::{
    build_capsule_hero, build_cone_shaft, build_grass_tuft, build_oak_tree, build_pine_tree,
    build_rock, build_terrain_mesh, build_water_plane, RawMesh, RawVertex,
};
