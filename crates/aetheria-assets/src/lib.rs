pub mod cooked;
pub mod gltf_loader;
pub mod procedural;
pub mod rig49;

pub use cooked::{decode_cooked_mesh, encode_cooked_mesh};
pub use gltf_loader::{
    load_glb_bytes, load_glb_skinned, load_image_bytes, merge_same_material_primitives,
    model_xz_half_extents, normalize_and_ground_model, AnimChannel, AnimClip, AnimOutput,
    LoadedModel, LoadedPrimitive, LoadedSkinnedModel, LoadedTexture, NodeTRS, SkinData,
    SkinnedPrimitive, SkinnedVertex,
};
pub use procedural::{
    build_capsule_hero, build_cone_shaft, build_grass_card_tuft, build_grass_tuft, build_oak_tree,
    build_pine_tree, build_rock, build_splat_terrain_mesh, build_terrain_mesh, build_tree_impostor,
    build_tree_lod1, build_water_plane, RawMesh, RawVertex,
};
pub use rig49::{auto_rig_49_bones, RigArchetype, RIG_BONE_COUNT};
