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

- **`game_assets/models/`:** `22.23 MB` (22 GLBs; `boss.glb`, `horse.glb`, and `wade-rigged.glb` textures downscaled to `1024×1024`; `oak-leaves` embedded into `hero-oak.glb`)
- **`game_assets/textures/`:** `5.94 MB` (5 Poly Haven 2K terrain albedos + `grass_tuft.png` 1024×1024 RGBA)
- **Total `game_assets/`:** **`28.17 MB`** (`29,542,495 bytes`, zero SHA256 duplicates; see [`ATTRIBUTION.md`](ATTRIBUTION.md))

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
- **Desktop:** `WASD` / Arrows move, `Shift` sprint, `Space` jump, `F` light attack, `G` heavy attack, `L` lock-on boss, `R` reset, `T` cycle time mood, `Q`/`E` scrub 24h clock, mouse drag orbit camera.
- **Android touch:** Left drag joystick, right drag orbit camera, top-right clock pill cycles time mood, right cluster buttons: `ATK`, `RUN`, `JUMP`, `DODGE`, `BLOCK`, `HEAVY`, `RESET`, `LOCK`.

## Known Issues
- Real-phone Android GPU performance (average FPS, 1% low, RAM over 5 minutes) is **UNVERIFIED** (no physical Android device in this environment).
- Total drawn triangles (`~1.22M` with `6,800` grass tufts + 124 high-poly trees) and `168` draw calls (`160` shadow calls) have not yet been LOD-trimmed or frustum-culled for mid-range mobile GPUs.
- Barn door X-brace and house siding show minor coplanar Z-fighting stripes from source GLB geometry.
- Water surface uses sine-wave ripples that produce subtle parallel banding at grazing angles.
- `EMOTE`, `EQUIP`, and `TALK/USE` are not implemented and omitted from the active HUD button cluster.
- No sword mesh is attached to Wade's hand bone yet; `aetheria-app` currently combines app bootstrapping and Aetheria game logic.
- Audio, real skeletal cross-fade blending (currently snaps between `idle`/`walk`/`run`), and a playable driving vehicle are not yet wired into `aetheria-app` (the reusable `vehicle_grass_crush_zones` and `Obb` collider APIs are already built and unit-tested).
- Third-party model licenses for GLB files and `grass_tuft.png` need verification before any public release (see [`ATTRIBUTION.md`](ATTRIBUTION.md)).
