# Lighting Reference

> Note: Lighting values below were extracted from the rejected Godot build (`Aetheria-Twin-Worlds` read-only reference) before removing all remaining references from `Aetheria-Engine`.

## Default Time of Day
- **Golden Hour default:** `17.62` hours (~`17:37`–`17:41`)
- **Phases:**
  - `Night`: `h < 5.0 || h >= 21.0`
  - `Dawn`: `5.0 <= h < 7.0`
  - `Morning`: `7.0 <= h < 11.0`
  - `Midday`: `11.0 <= h < 14.0`
  - `Afternoon`: `14.0 <= h < 17.2`
  - `Golden Hour`: `17.2 <= h < 19.4`
  - `Dusk`: `19.4 <= h < 21.0`

## Sun / Moon Direction & Direct Light
- **Arc parameter:** `a = (h - 6.0) / 13.0 * PI`
- **Sun direction:** `normalize(vec3(cos(a) * 0.86, sin(a) * 1.08 - 0.05, 0.44))`
- **Moon direction:** `normalize(vec3(-sun.x * 0.9, max(0.28, abs(sun.y) * 0.7 + 0.32), -sun.z * 0.9))`
- **Day threshold:** `is_day = sun.y > -0.04`
- **Sun colour (day):**
  - Low/warm golden: `rgb(0.95, 0.66, 0.35)`
  - High midday: `rgb(1.00, 0.96, 0.88)` (lerped by `smoothstep(0.08, 0.58, sun.y)`)
  - Dawn tint: `rgb(0.97, 0.72, 0.60)` (blended by `dawn * 0.65`)
- **Sun intensity (day):** `(1.65 + 0.45 * day_f + 0.35 * gold) * smoothstep(-0.04, 0.18, sun.y)`
- **Moon colour (night):** `rgb(0.61, 0.76, 0.96)`
- **Moon intensity (night):** `0.72`

## Sky & Hemisphere Ambient
- **Sky gradient curves:** `sky_curve = 0.22`, `ground_curve = 0.14`, `sun_angle_max = 18.0 deg`, `sun_curve = 0.16`
- **Zenith colour (`top_col`):**
  - Night base: `rgb(0.05, 0.09, 0.16)`
  - Day target: `rgb(0.32, 0.48, 0.62)`
  - Dusk blend (`dusk * 0.62`): `rgb(0.40, 0.44, 0.45)`
  - Twilight blend (`twi * 0.58`): `rgb(0.38, 0.34, 0.44)`
- **Horizon colour (`hor_col`):**
  - Night base: `rgb(0.08, 0.13, 0.21)`
  - Day target: `rgb(0.72, 0.76, 0.74)`
  - Dusk blend (`dusk * 0.72`): `rgb(0.84, 0.72, 0.56)`
  - Dawn blend (`dawn * 0.68`): `rgb(0.84, 0.64, 0.58)`
  - Twilight blend (`twi * 0.62`): `rgb(0.44, 0.36, 0.44)`
- **Ground bottom colour:** `lerp(rgb(0.08, 0.09, 0.07), rgb(0.28, 0.25, 0.20), day_f)`
- **Ambient / hemisphere source:** Sky ambient, energy `lerp(0.38, 0.78, day_f)`

## Fog
- **Mode:** Exponential
- **Colour:** matches `hor_col`
- **Density:** `lerp(lerp(0.0082, 0.0038, day_f), 0.0076, gold)`
- **Aerial perspective:** `0.72`, **Sky affect:** `0.35`

## Tone Mapping, Exposure & Glow
- **Tone mapper:** ACES Filmic
- **Exposure:** `lerp(0.92, 0.82, day_f) + gold * 0.06` (base `0.88`)
- **Glow / Bloom:** intensity `0.35`, strength `0.65`, bloom `0.12`, HDR threshold `1.05`

## Volumetric Light Shafts
- **Day beam colour:** matches sun colour; opacity `0.20 + gold * 0.16`
- **Night beam colour:** `rgb(0.60, 0.78, 1.00)`; opacity `0.18`

## Shadows
- **Splits:** 2-split parallel directional shadow map (current Rust renderer uses single texel-snapped `2048x2048` 3x3 PCF ortho map)
- **Max distance:** `120.0 m`
- **Depth bias:** `0.04` (engine-specific; Rust ortho bias is `0.0022` slope-scaled)
- **Normal bias:** `1.4`
