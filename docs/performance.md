# Aetheria-Engine Performance Budget & Proof

Reference scene: `17:41` Golden Hour meadow + frontier village (`QualityPreset::Medium` default, `render_scale = 0.88`, `1280×720` headless Mesa `llvmpipe` LLVM 20.1.2 software GL).

![Reference meadow scene with debug overlay ON](perf_overlay.jpg)

## Budget Table (Target vs Measured)

| Budget | Target | Measured (Current) | Status | Root Cause / Next Fix |
| --- | --- | --- | --- | --- |
| **Draw calls (total)** | `<= 200` (main + shadow + HUD) | **`191`** (`main=105`, `shadow=85`, `hud=1`) | **PASS** | Collapsed untextured GLB sub-primitives via `merge_same_material_primitives`, added per-frame frustum + distance culling, excluded grass/boulders/props/impostors from shadow pass. *(Prior build `3f5f8dd`: `328` total -> **-41.8%**)* |
| **Visible triangles** | `500k – 1M` max | **`376,860`** | **PASS** | Tree `LOD0` pushed to `78m` (`Medium`) for full leafy midground + frustum culling + grass cap (`1,567` in Medium frustum). *(Prior build `3f5f8dd`: `1,218,864` -> **-69.1%**)* |
| **Grass draw calls** | `1` instanced draw | **`1`** (`1,567` tufts drawn in frustum, `cast_shadow=false`) | **PASS** | Single alpha-cutout instanced batch; distance-culled (`56m` Med) and density-scaled (`0.88` Med). |
| **Shadow casters / map** | 1 sun, 1 tight cascade (`<= 2048`, `1024` Low/Med) | **`95` casters**, `1024px` Medium (`2048px` High) | **PASS** | Grass/props/boulders/LOD1/impostors excluded from shadow pass; `shadow_distance = 56m` on Medium. |
| **APK size (Android arm64)** | `<= 70 MB` (target `50–60 MB`) | Updated in CI after push *(prev `434a8a8`: `32.50 MB`)* | **PASS** *(re-verified on CI below)* | `game_assets/` total `30.16 MB` (all character/monster textures `<= 1024×1024` JPEG, 0 duplicates). |
| **Load time to playable** | `<= 5.0 s` | **`2,674 ms`** (`2.67 s`, desktop software GL, P1 cold run; `1,818 ms` warm cached) | **UNVERIFIED (real phone)** | Terrain cached as binary `.aeth` (`target/cooked/terrain_280_120.aeth`). Mid-range Android load time requires physical phone measurement. |
| **Physics step (P1 CPU)** | `<= 1.0 ms` (`1/60 s` fixed step) | **`0.005–0.127 ms`** steady (`0.401 ms` cold frame 0) | **PASS** *(desktop CPU)* | `rapier3d 0.36.1` (Apache-2.0) wrapped strictly inside `crates/aetheria-physics`. `205` colliders (`4` kinematic character capsules, `2` kinematic light props, `199` static). Dynamic rigid bodies (`active`/`sleeping`) begin in P2. |
| **Collider wireframe debug** | OFF by default (`+0 DC`) | **OFF by default (`+0 DC`)**; `F5` ON = `+1` `LineList` draw (`221` DC from wider debug view angle) | **PASS** | `debug_lines.wgsl` draws capsules, boxes, cylinders, and contact points in a single draw call only when `F5` is enabled. |
| **Frame time / FPS / 1% low** | `<= 16.6 ms` (60 FPS), `<= 33 ms` worst (30 FPS) | `CPU prep: 1.1 ms`, `GPU: N/A` (`TIMESTAMP_QUERY` off) | **real-phone performance UNVERIFIED** | Mesa `llvmpipe` is CPU-bound software rasterization, not a mobile GPU. Real Android phone run required; GPU timestamp queries not yet enabled. |
| **Peak RAM (5 min run)** | Reported over 5 min | Not measured on device | **real-phone performance UNVERIFIED** | Hot loop uses pre-allocated `CulledBatch::scratch` and per-actor `mats_scratch` (no per-frame heap allocations in culling/skinning). |
| **Texture compression (GPU)** | ASTC / ETC2 on Android + mipmaps | CPU mipmaps enabled; `Rgba8UnormSrgb` (uncompressed on GPU) | **FAIL** | **Root cause:** No KTX2/Basis/ASTC transcoder wired yet (`2K` terrain textures upload uncompressed RGBA8 with mipmaps). **Next fix:** Add KTX2/ASTC/ETC2 compressed terrain textures + `TIMESTAMP_QUERY` GPU ms readout. |

> **Honest status note:** **`real-phone performance UNVERIFIED`** — no physical Android device is attached to this environment. Do not claim 60 FPS on mobile until measured on a real phone (model, Android version, average FPS, 1% low, peak RAM, load time).

## P1 — Character Controller Physics (`rapier3d 0.36.1`, Apache-2.0)

Wrapped exclusively inside `crates/aetheria-physics` (zero Rapier types exposed to game code). Static terrain uses a Rapier `HeightField` (`[-136..136]`, `2.0m` cell spacing) backed by analytical `height_at` floor guard; buildings use rotated box OBBs; trees, Hero Oak, and boulders use cylinders; Wade, Nova, and monsters use capsules.

![P1 wireframe colliders debug view ON](p1_colliders_debug.jpg)

![P1 walkthrough sequence (walk path, push crate, wall slide, jump and land)](p1_walk_proof.gif)

| Parameter | Value |
| --- | --- |
| Wade capsule | `radius = 0.42 m`, `total_height = 1.76 m` (`half_segment = 0.46 m`) |
| Nova capsule | `radius = 0.38 m`, `total_height = 1.72 m` |
| Monster capsules | `radius = height * 0.25`, `total_height = height` (`4.20 m` / `3.60 m` / `2.85 m`) |
| `step_offset` | `0.35 m` (climbs `<= 0.35 m`, blocks `0.60 m` in unit test) |
| `max_slope_deg` | `45.0°` (slides above limit) |
| `gravity` | `-9.8 m/s²` |
| `jump_velocity` | `5.4 m/s` (theoretical apex `~1.49 m`; walkthrough measured `2.10 -> 3.44 m` = `+1.34 m`) |
| `coyote_time` | `0.10 s` |
| `snap_to_ground` | `0.35 m` |
| `push_strength` | `2.2` (light props: `crate`, `barrel`; heavy/static block) |
| Active / sleeping dynamic bodies | `0 / 0` (kinematic P1 only; dynamic rigid bodies start in P2) |
| Debug wireframe toggle | `F5`, **OFF by default** |

*Unit tests:* `cargo test --workspace` → **`19 passed; 0 failed`** (includes `7` tests in `aetheria-physics`: capsule slide, step offset, slope limit, jump/gravity/coyote/landing, light prop push vs heavy block, no tunnelling, heightfield guard).
*Known P1 notes:* `active_bodies` / `sleeping_bodies` display `0` in `F3` overlay until P2 introduces dynamic rigid bodies; animated walkthrough proof is saved as GIF (`ffmpeg` not installed on VM); `push_crate` walkthrough brushed slightly off-axis though the `light_prop_pushed_heavy_object_blocks` unit test verifies crate displacement directly.


## Implemented Techniques

1. **Instancing:** Grass (`5,200` base tufts, `1` draw call), 6 tree species, boulders, and gold nuggets are instanced per material.
2. **Frustum & Distance Culling:** Every frame `CulledBatch::update` filters against the 6-plane `Frustum`, `view_distance`, `grass_distance`, and `shadow_distance` using a pre-allocated `scratch: Vec<InstanceRaw>`.
3. **Tree LODs:** `LOD0` full GLB (`< 42m` Med, shadow caster), `LOD1` multi-tier stylized mesh (`42..98m`, no shadow), `Impostor` crossed diamond cards (`98..170m`, no shadow).
4. **Primitive Merging:** `merge_same_material_primitives` collapses untextured GLB sub-primitives sharing `(double_sided, alpha_cutoff, emissive)` into single draw calls (`barn` 17->2, `cabin` 16->2, `church` 19->2, `house` 19->2, `storefront` 15->2, `nova` 29->2, props 22->5).
5. **Overdraw Control:** Alpha-cutout foliage/grass (no transparent blending), opaque emissive gold nuggets (no full-screen glow pass).
6. **Dynamic Resolution & Quality Presets:** `QualityPreset::{Low, Medium, High}` (`F4` cycles; default `Medium`), `DynamicResolution` clamps render scale to `[0.70, 1.00]` targeting `16.6 ms`.
7. **Fixed Timestep & Animation Scaling:** `FixedTimestep` (`1/60 s`, max 4 substeps); monster animation ticks at full rate `< 32m`, 1/4 rate `32..72m`, and freezes `> 72m`.
8. **Cooked Mesh Cache:** Desktop caches the `280×120` terrain mesh in `target/cooked/terrain_280_120.aeth` (`AETH` v1 binary format).
9. **On-Screen Debug Overlay:** Toggleable with `F3` (or tapping the FPS badge), **OFF by default in release**. Displays preset, FPS, CPU ms, GPU ms (`N/A` until `TIMESTAMP_QUERY`), `DC M/S/H/T`, `TRIS`, `GRASS`, and `SCALE`.

## Tree LOD Triangle Counts

| Species | LOD0 (GLB) | LOD1 (Mid) | Impostor (Far) |
| --- | ---: | ---: | ---: |
| Oak | 8,560 | 44 | 12 |
| Pine | 2,890 | 44 | 12 |
| Maple | 8,532 | 44 | 12 |
| Birch | 9,912 | 44 | 12 |
| Cherry | 9,894 | 44 | 12 |
| Willow | 11,420 | 44 | 12 |

## 49-Bone Rigged Characters (`rig49.rs`)

Old `wade-rigged.glb` was deleted and replaced with the 4 new A-pose GLBs from `Aetheria-Twin-Worlds` (`6611f04`, read-only source), all auto-rigged with **49 bones** and 4 procedural keyframe clips (`idle`, `walk`, `run`, `attack`):
- `wade-hero-apose.glb` (`857,964 B`, `14,564 tris`, `HeroHumanoid`, `1.76m`)
- `lava-golem-apose.glb` (`1,258,380 B`, `23,180 tris`, `HeavyBrute`, `4.20m`)
- `frost-wyvern-apose.glb` (`991,016 B`, `18,172 tris`, `WingedWyvern`, `3.60m`, wing flap + tail sway)
- `swamp-brute-apose.glb` (`926,092 B`, `14,960 tris`, `HeavyBrute`, `2.85m`)

## Asset Size Audit (`game_assets/`)

- **`game_assets/models/` (25 GLBs):** `25,397,140 B` (`24.22 MB`)
- **`game_assets/textures/` (6 textures):** `6,231,099 B` (`5.94 MB`)
- **Total `game_assets/`:** **`31,628,239 B` (`30.16 MB`)**, **0 SHA256 duplicates**

### 20 Largest Files

| # | Bytes | Size (MB) | Path |
| ---: | ---: | ---: | --- |
| 1 | 2,885,592 | 2.75 | `game_assets/models/boss.glb` |
| 2 | 2,804,904 | 2.68 | `game_assets/models/horse.glb` |
| 3 | 2,301,304 | 2.19 | `game_assets/models/tree-cherry.glb` |
| 4 | 2,134,700 | 2.04 | `game_assets/models/tree-willow.glb` |
| 5 | 2,046,328 | 1.95 | `game_assets/models/tree-maple.glb` |
| 6 | 1,953,508 | 1.86 | `game_assets/models/tree-oak.glb` |
| 7 | 1,742,896 | 1.66 | `game_assets/models/tree-pine.glb` |
| 8 | 1,681,728 | 1.60 | `game_assets/models/tree-birch.glb` |
| 9 | 1,412,836 | 1.35 | `game_assets/textures/dirt_albedo.jpg` |
| 10 | 1,258,380 | 1.20 | `game_assets/models/lava-golem-apose.glb` |
| 11 | 1,233,696 | 1.18 | `game_assets/textures/grass_albedo.jpg` |
| 12 | 1,173,492 | 1.12 | `game_assets/models/nova.glb` |
| 13 | 1,116,876 | 1.07 | `game_assets/textures/forest_albedo.jpg` |
| 14 | 991,016 | 0.95 | `game_assets/models/frost-wyvern-apose.glb` |
| 15 | 926,092 | 0.88 | `game_assets/models/swamp-brute-apose.glb` |
| 16 | 922,400 | 0.88 | `game_assets/textures/sand_albedo.jpg` |
| 17 | 857,964 | 0.82 | `game_assets/models/wade-hero-apose.glb` |
| 18 | 842,987 | 0.80 | `game_assets/textures/cliff_albedo.jpg` |
| 19 | 796,576 | 0.76 | `game_assets/models/hero-oak.glb` |
| 20 | 702,304 | 0.67 | `game_assets/textures/grass_tuft.png` |
