# Aetheria Engine

A custom **Rust + `wgpu` (Vulkan / GLES3)** native 3D game engine inspired by Godot 4's best architectural ideas — built for ultra-smooth mobile frame rates, lean APK sizes, zero garbage-collection pauses, and zero WebView overhead.

## Workspace Architecture

| Crate | Purpose |
| --- | --- |
| [`crates/aetheria-core`](crates/aetheria-core) | Godot-inspired generational `SceneTree`, dirty-flag `Transform3D` hierarchy (`-Z` forward), right-handed `Camera3D` + 6-plane `Frustum` culling, 24h `DayCycle` lighting moods, unified desktop/touch `InputState`, and deterministic valley terrain math. |
| [`crates/aetheria-assets`](crates/aetheria-assets) | glTF 2.0 / GLB loader (`load_glb_bytes`) with embedded PNG/JPEG/WebP textures, plus procedural meshes with **verified CCW upward terrain winding** and `-Z` forward character orientation. |
| [`crates/aetheria-render`](crates/aetheria-render) | `wgpu 24` renderer with 2048px texel-snapped 3×3 PCF directional shadows, procedural Rayleigh/Mie sky + FBM clouds + sun/moon/stars, PBR + backlit foliage + Fresnel rim sheen + aerial valley fog, Fresnel reflective water, additive 3D volumetric light shafts, and zero-WebView SDF GPU HUD. |
| [`crates/aetheria-app`](crates/aetheria-app) | Shared `winit 0.30` app runner compiling to both a desktop binary (`aetheria-desktop`) and a pure native Android `NativeActivity` shared library (`libaetheria_app.so`). |

## Correctness Guarantees (Unit-Tested)

1. **No see-through ground:** `build_terrain_mesh` enforces CCW upward-facing triangle winding (`geo_n.y > 0.0` asserted in tests).
2. **No backwards walking:** `Transform3D::forward()`, `build_capsule_hero()`, and `yaw_for_neg_z_forward()` all share `-Z` forward (unit-tested across cardinal and diagonal directions).
3. **Android shader compatibility:** All WGSL `smoothstep(edge0, edge1, x)` calls strictly maintain `edge0 < edge1`, and vertex instancing avoids storage buffers for Vulkan + GLES3 portability.

## Building & Running

### Unit Tests & Desktop Build
```bash
cargo test --workspace
cargo run --release -p aetheria-app
```

**Desktop controls:** `WASD` / Arrows move, `Shift` sprint, `Space` jump, `F` strike, mouse drag orbit, `T` cycle time mood, `Q`/`E` scrub 24h clock.

### Native Android APK (Zero Gradle)
Requires Android SDK 35, NDK 27, `aarch64-linux-android` Rust target, and `cargo-ndk`:
```bash
rustup target add aarch64-linux-android
./android/build-apk.sh AetheriaEngine-arm64.apk
```
Pushing to `main` automatically runs tests, builds/signs the APK, and publishes the release via [`.github/workflows/android-apk.yml`](.github/workflows/android-apk.yml).
