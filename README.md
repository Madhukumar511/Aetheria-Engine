# Aetheria Engine

A custom **Rust + `wgpu` (Vulkan / GLES3)** native 3D game engine built for lean Android APK sizes, zero garbage-collection pauses, and zero WebView overhead.

## Workspace Architecture

| Crate | Purpose |
| --- | --- |
| [`crates/aetheria-core`](crates/aetheria-core) | Reusable generational `SceneTree`, dirty-flag `Transform3D` (`-Z` forward), `Camera3D` + 6-plane `Frustum`, `CollisionWorld` (`Circle` + rotated `Obb` + grass exclusion + `GrassCrushZone` / `vehicle_grass_crush_zones`), `DayCycle` lighting moods, unified desktop/touch `InputState`, and terrain math. |
| [`crates/aetheria-assets`](crates/aetheria-assets) | Reusable glTF 2.0 / GLB loader (`load_glb_bytes`, `load_glb_skinned`, `model_xz_half_extents`, `normalize_and_ground_model`), PNG/JPEG/WebP decoder, and verified CCW upward-wound procedural meshes. |
| [`crates/aetheria-render`](crates/aetheria-render) | Reusable `wgpu 24` renderer with 2048px texel-snapped 3×3 PCF shadows (including alpha-cutout foliage & skinned shadows), atmospheric Rayleigh/Mie sky + FBM clouds + sun/moon/stars, 5-layer mipmapped terrain splatmap, PBR + backlit foliage + dynamic GPU grass flattening/parting, 64-bone skeletal skinning, Fresnel water, volumetric light shafts, optical sun bloom & chromatic lens reflection (`lens_flare.wgsl`), native SDF GPU HUD, and headless offscreen RGBA capture. |
| [`crates/aetheria-app`](crates/aetheria-app) | Shared `winit 0.30` desktop binary (`aetheria-desktop`, supports `--capture <dir>`) and pure native Android `NativeActivity` shared library (`libaetheria_app.so`). *(Currently hosts Aetheria world setup and gameplay logic; splitting reusable engine runner vs game crate is pending parity approval.)* |

## Asset Size Summary

- **`game_assets/models/`:** `24.22 MB` (25 GLBs; `wade-hero-apose.glb`, `lava-golem-apose.glb`, `frost-wyvern-apose.glb`, and `swamp-brute-apose.glb` replace deleted `wade-rigged.glb`, all `1024×1024` JPEG textures rigged to 49 bones)
- **`game_assets/textures/`:** `5.94 MB` (5 Poly Haven 2K terrain albedos + `grass_tuft.png` 1024×1024 RGBA)
- **Total `game_assets/`:** **`30.16 MB`** (`31,628,239 bytes`, zero SHA256 duplicates; see [`ATTRIBUTION.md`](ATTRIBUTION.md) and [`docs/performance.md`](docs/performance.md))

## Build & Run Commands

### Unit Tests & Desktop Build
```bash
cargo test --workspace
cargo run --release -p aetheria-app --bin aetheria-desktop
```

### Headless Proof Screenshot Capture (Linux w/ Mesa software GL)
```bash
LIBGL_ALWAYS_SOFTWARE=1 WGPU_BACKEND=gl xvfb-run -a -s "-screen 0 1280x720x24" \
  ./target/release/aetheria-desktop --capture proof_captures
```

### Native Android APK (Zero Gradle)
Requires Android SDK 35, NDK 27, `aarch64-linux-android` Rust target, and `cargo-ndk`:
```bash
rustup target add aarch64-linux-android
./android/build-apk.sh AetheriaEngine-arm64.apk
```

## Controls
- **Desktop:** `WASD` / Arrows move, `Shift` sprint, `Space` jump, `F` light attack, `G` heavy attack, `L` lock-on boss, `R` reset, `T` cycle time mood, `Q`/`E` scrub 24h clock, `F3` toggle perf overlay (OFF by default), `F4` cycle quality preset (`LOW`/`MED`/`HIGH`), mouse drag orbit camera.
- **Android touch:** Left drag joystick, right drag orbit camera, top-right clock pill cycles time mood, tap FPS badge to toggle perf overlay, right cluster buttons: `ATK`, `RUN`, `JUMP`, `DODGE`, `BLOCK`, `HEAVY`, `RESET`, `LOCK`.

## Performance & Known Issues
- Reference meadow scene (`Medium` preset, `docs/performance.md`): **`185` total draw calls** (`103` main + `81` shadow + `1` HUD), **`328,246` visible triangles**, **`1,567` grass tufts** in 1 draw call, **`1,818 ms`** desktop load time.
- **Real-phone Android performance (FPS, 1% low, peak RAM over 5 min, load time) is UNVERIFIED** (no physical Android phone in this environment).
- GPU texture compression (KTX2 / ASTC / ETC2 for 2K terrain textures) and `TIMESTAMP_QUERY` GPU ms readout are not yet enabled (**FAIL** in [`docs/performance.md`](docs/performance.md)).
- Barn door X-brace and house siding show minor coplanar Z-fighting stripes from source GLB geometry; water uses sine-wave ripples that band at grazing angles.
- `EMOTE`, `EQUIP`, and `TALK/USE` are not implemented and omitted from the active HUD button cluster.
- No sword mesh is attached to Wade's weapon bone yet; `aetheria-app` currently combines app bootstrapping and Aetheria game logic.
- Audio, skeletal cross-fade blending (currently hard-switches clips), and a playable driving vehicle are not yet wired into `aetheria-app` (the reusable `vehicle_grass_crush_zones` and `Obb` collider APIs are already built and unit-tested).
- Third-party model licenses for GLB files and `grass_tuft.png` need verification before any public release (see [`ATTRIBUTION.md`](ATTRIBUTION.md)).
