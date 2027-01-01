# Aetheria-Engine rebuild — reusable transfer from Twin-Worlds

Source read-only: Madhukumar511/Aetheria-Twin-Worlds HEAD 155b42e. Target: Madhukumar511/Aetheria-Engine HEAD aa0786a. Do not modify Twin-Worlds.

## Safety first
1. Create backup branch/tag in Aetheria-Engine: `backup-before-rebuild-2027-01-01` at aa0786a. Verify it exists before any delete.
2. Work on branch `rebuild-from-twin-worlds`, PR/commit per milestone, proof build+screenshot each.

## Copy directly (assets/data)
- assets/models: wade-rigged.glb (58 joints/22 clips), boss/lava-golem/frost-wyvern/swamp-brute (49 joints/8 clips), trees x7+hero-oak, buildings x5, props x6, nova, supercar/supercar-gt. Total models 35.92MiB, select rigged+needed only.
- assets/maps 8 JSON 0.26MiB: land/heightmap/biomes/placement/frontier/boss-arena/city/car-circuit.
- assets/textures: PBR 1K phone set 5.75MB + normal/ORM, grass_tuft; 2K only high tier. Do not copy both sets blindly.
- MODELS.md, attribution/licences.
- No audio files exist; procedural WebAudio reimplement native.
- Do NOT copy resources/ HD duplicates, three.min.js, JS as-is, android WebView, unrigged wade.glb/horse.glb statues (89k/87k tris, decimate/rig first).

## Delete from Engine (after backup)
- *-apose.glb x4, old boss.glb, old horse/hero-oak differing versions, duplicate aetheria-core/physics.rs (Rapier crate is physics), rig49.rs after baked clips verified in engine, stale proof GIF/JPG, README 120 FPS claim, old duplicated world/game logic in aetheria-app replaced by data-driven game crate.
- Keep Rust skeleton: wgpu renderer/shaders, Rapier aetheria-physics+KCC, gltf_loader (add normal/ORM), quality governor, Android build, Cargo workspace.

## Translate logic to Rust/WGSL (values, not JS copy)
Lighting: sun 0xf6cf92 intensity (2.85+noon*0.5+dusk*0.65) phone x1.15, hemi phone x0.8, fog near95-215 far540-1260 golden118/740, ACES+teal/warm grade exposure0.60-0.80, envIntensity0.38-1.02, PCFSoft bias-0.00042 normalBias0.032, Preetham rayleigh2.55-3.25 turbidity1.9-2.4 mieG0.82-0.87, default time17.55 golden. atmosphere.js height-fog/AO/shafts is dead code in Twin-Worlds, transfer as design, wire fresh post pass, retune grade stacking.
Physics: walk3.1 sprint6.7 crouch1.7 swim2.25/3.1 water x0.48, collider r0.36 (retune KCC r0.42/h1.76/step0.35/slope45/coyote0.10), jump vy7.7+speed*0.2 buffer0.16 coyote0.12, water level-0.22 deep ground<-0.32 swim<-1.05, horse walk2.3 trot5.6 canter8.8 gallop15.6, car OBB hw1.0 hd2.4 presets maxSpeed33-44 grip road8.5 offroad4.6 water2.2, dynamic colliders every step.
World: spawn Wade(0,58) car(4.8,50.2) horse(-9.2,52.8), Dustfall(-40,-14), city(145,95), boss arena(-132,-2)r34 HP1200, lake(-66,112), 8 gold nuggets.
Controls: WASD Shift Space E, pointerId camera, joystick deadzone+expo^1.32+rim sprint, thumb arc; implement best-controls spec natively (floating joystick, vehicle pedals, settings/mirror).
Water/vegetation/HUD: Gerstner+Fresnel+foam+reflection256px/3f WGSL, grass carpet instancing+wake, objective/minimap/compass HUD.

## Milestones proof each
M1 backup+delete old+copy assets/maps, cargo test, asset table sizes/no duplicates.
M2 terrain from map JSON + lighting parity screenshot golden spawn vs Twin-Worlds.
M3 Wade rigged clips + Rapier controller values, video walk/run/jump/collision car/horse.
M4 bosses baked clips, arena, combat timings.
M5 water/grass/atmosphere post, FPS avg/1%low phone or UNVERIFIED, APK MB, draw calls/tris.
No perfect/smooth claims without device proof.

## Status 2027-01-01
- Backup branch backup-before-rebuild-2027-01-01 at aa0786a created.
- Rebuild branch rebuild-from-twin-worlds: M1 data 94d168b; deleted frost-wyvern-apose, lava-golem-apose, swamp-brute-apose, wade-hero-apose, old boss.glb (HEAD badca93).
- Binary GLB/texture copy cannot go through Muse GitHub push_files (UTF-8 only): Antigravity/local git copies rigged GLBs + maps + PBR 1K from Twin-Worlds read-only, verifies SHA256, then Rust translation milestones M2-M5.
