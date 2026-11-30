# Worm's Garden Adventure 3D

A playable 3D conversion of the supplied 2D maze game, written in Python with **pygame-ce + NumPy** and rendered by a **hand-written software rasterizer** — no OpenGL, no Pygame 3D helpers, no Blender assets. The maze stays cell based (same depth-first topology as the 2D original), but the world is built from real meshes and rasterized triangle by triangle into a Z-buffered framebuffer.

![Gameplay](worm_garden_3d/screenshots/portal_start.png)

## Highlights

- **Own render pipeline** — 4×4 view matrix, perspective **and** orthographic projection, near-plane clipping, Sutherland–Hodgman 2D clip, edge-function rasterizer with a 1/z depth buffer, all vectorised with NumPy and hot loops compiled by Numba.
- **Texture pipeline** — seven seamlessly tileable 256 × 256 materials generated procedurally with Pillow, world-space UVs, 4-level box-filtered **mip chain**, per-triangle LOD selection, bilinear magnification and perspective-correct UV interpolation.
- **Screen-space fog** from the depth buffer in a single NumPy pass (perspective only — depth carries no distance in orthographic mode).
- **Animated low-poly cast** — a six-segment worm whose body follows the stored trail by arc length, patrolling crows with flapping wings, apples and gate crystals that bob and turn on their own clocks.
- **Game rules reworked for 3D** — three apples (two silver, one gold), three lives with 1.5 s of invulnerability after a hit, an always-open exit gate, and a clear bonus that scales with how many apples you carried.

| Start gate | Gameplay | Finish gate |
| --- | --- | --- |
| ![start](worm_garden_3d/screenshots/portal_start.png) | ![play](worm_garden_3d/screenshots/lives_hud.png) | ![finish](worm_garden_3d/screenshots/portal_finish.png) |

## Run

```powershell
python -m pip install numpy pillow pygame-ce numba
cd worm_garden_3d
python main.py
```

Numba compiles the triangle rasterizer and is strongly recommended; without it the pure-NumPy fallback is much slower. Developed against Python 3.14, NumPy 2.x, Pillow 13, pygame-ce 2.5 and Numba 0.68.

### Controls

| Input | Action |
| --- | --- |
| W / S | Move forward / backward relative to the camera |
| A / D | Strafe left / right |
| Mouse | Look around |
| Mouse wheel | Zoom |
| Space | Jump |
| 1 / 2 / 3 | Follow, top-down, first-person camera |
| P | Switch perspective / orthographic |
| Tab | Toggle minimap |
| T / F | Bilinear vs nearest sampling; fog on/off |
| F1 / F3 | Wireframe / depth-buffer debug view |
| F5 / F8 | Render quality preset / adaptive quality |
| F2 / R / M | Screenshot / restart / release mouse |
| H / Esc | Help / quit |

## Project layout

```
worm_garden_3d/
  main.py          Pygame event loop, input, screenshots
  game.py          rules, level generation, movement, hazards, scoring
  maze.py          depth-first maze, cell topology
  geometry.py      mesh builder, box/sphere/cone/disc/quads, instancing
  mathx.py         vector and 4x4 matrix helpers
  camera.py        follow camera with wall raycast, view basis
  renderer.py      projection, clipping, rasterizer, mip/bilinear, fog
  raster_fast.py   Numba triangle kernel (NumPy fallback included)
  textures.py      procedural, seamlessly tiling materials
  view.py          display surface, HUD composition, upscaling
  ui.py            HUD, hearts, apples, minimap, help overlay
  tests/           headless behaviour tests (23 checks, all passing)
  screenshots/     captures used in the report
  report_figs/     figures generated for the report
  report/          the technical report (EN + ZH)
  build_report.py, build_report_zh.py, make_report_figs.py
```

## Tests

```powershell
cd worm_garden_3d
python tests/test_movement.py
```

23 headless checks drive the real `App` with synthetic key events and assert final positions, life counts, hazard behaviour and scoring — all passing.

## Technical report

`worm_garden_3d/report/Worm_Garden_3D_Report.docx` (English) and `Worm_Garden_3D_Report_ZH.docx` (Chinese) document the conversion: coordinate mapping, the camera and both projections with worked examples, the rasterizer and depth buffer, lighting and the texture pipeline, the gameplay changes, the two graphics extensions, and measured performance. Both are regenerated from source with `build_report.py` / `build_report_zh.py`.

## Assets

All geometry is generated in code at startup and every texture is drawn procedurally with Pillow — the repository contains no external models, textures or sound files. Runtime dependencies: NumPy, Pillow, pygame-ce, Numba.
