# Asset Attribution & Licenses

## Engine & Code
- `Aetheria-Engine` source code: **MIT License** (see `Cargo.toml`).

## Physics Middleware
- **`rapier3d` `0.36.1`** (wrapped strictly inside `crates/aetheria-physics`; zero Rapier types exposed to game code)
  - License: **Apache-2.0**
  - Author: Dimforge (`https://rapier.rs`, `https://github.com/dimforge/rapier`)
  - Used in P1 for terrain `HeightField`, building box colliders, tree/boulder cylinder colliders, character capsule colliders, `KinematicCharacterController`, and wireframe collider debug export.
  - APK size delta: recorded after CI build in `docs/performance.md`.

## Terrain PBR Textures (Poly Haven — CC0 1.0)
Source: [Poly Haven](https://polyhaven.com/textures) — **CC0 1.0 Universal (Public Domain Dedication)**. Re-encoded as 2048×2048 JPEGs with runtime mipmap generation enabled:
- `game_assets/textures/grass_albedo.jpg`
- `game_assets/textures/forest_albedo.jpg`
- `game_assets/textures/dirt_albedo.jpg`
- `game_assets/textures/sand_albedo.jpg`
- `game_assets/textures/cliff_albedo.jpg`

*(Exact individual Poly Haven asset slug URLs were not recorded in the original `Aetheria-Twin-Worlds` repo metadata; flagged for manual slug verification before public distribution.)*

## Foliage Texture & GLB Models
Copied from the original `Aetheria-Twin-Worlds` repository (read-only reference).
- `game_assets/textures/grass_tuft.png` — 1024×1024 RGBA grass tuft card (origin: `Aetheria-Twin-Worlds/assets/textures/grass_tuft.png`; license metadata not specified in source repo — verify before commercial/public release).
- `game_assets/models/wade-hero-apose.glb` — A-pose protagonist (`1024×1024` JPEG textures, rigged to 49 bones at runtime via `rig49.rs`; replaces deleted `wade-rigged.glb`; origin: `Aetheria-Twin-Worlds@6611f04`).
- `game_assets/models/lava-golem-apose.glb` — A-pose lava golem (`1024×1024` JPEG textures, rigged to 49 bones at runtime via `rig49.rs`; origin: `Aetheria-Twin-Worlds@6611f04`).
- `game_assets/models/frost-wyvern-apose.glb` — A-pose frost wyvern (`1024×1024` JPEG textures, rigged to 49 bones at runtime via `rig49.rs`; origin: `Aetheria-Twin-Worlds@6611f04`).
- `game_assets/models/swamp-brute-apose.glb` — A-pose swamp brute (`1024×1024` JPEG textures, rigged to 49 bones at runtime via `rig49.rs`; origin: `Aetheria-Twin-Worlds@6611f04`).
- `game_assets/models/boss.glb` — colossus boss, unused quantized `TANGENT` stripped, embedded textures resized to `1024×1024` (origin: `Aetheria-Twin-Worlds`).
- `game_assets/models/horse.glb` — horse, unused quantized `TANGENT` stripped, embedded textures resized to `1024×1024` (origin: `Aetheria-Twin-Worlds`).
- `game_assets/models/nova.glb` — companion NPC (`1024×1024` textures, origin: `Aetheria-Twin-Worlds`).
- `game_assets/models/tree-oak.glb`, `tree-pine.glb`, `tree-maple.glb`, `tree-birch.glb`, `tree-cherry.glb`, `tree-willow.glb`, `hero-oak.glb` — sculpted trees (`oak-leaves.webp` converted & embedded as `1024×1024` JPEG inside `hero-oak.glb`; origin: `Aetheria-Twin-Worlds`).
- `game_assets/models/cabin.glb`, `barn.glb`, `house.glb`, `church.glb`, `storefront.glb` — frontier buildings (origin: `Aetheria-Twin-Worlds`).
- `game_assets/models/prop-barrel.glb`, `prop-boulder.glb`, `prop-crate.glb`, `prop-fence.glb`, `prop-lantern.glb`, `prop-signpost.glb` — environment props (origin: `Aetheria-Twin-Worlds`).

> **Action required before any public/store release:** `Aetheria-Twin-Worlds` does not contain explicit per-model license files for the GLB assets or `grass_tuft.png`. Confirm original creator rights/licenses before distributing outside private testing.
