# Worm's Garden Adventure 3D

A playable Pygame and NumPy conversion of the supplied 2D maze game. The maze remains cell based; the scene is built from 3D meshes and rendered by the project's own software rasterizer.

## Run

From this folder, install the runtime dependencies and start the game:

```powershell
python -m pip install numpy pillow pygame-ce numba
python main.py
```

Numba compiles the triangle rasterizer and is strongly recommended for playable frame rates; it is optional, but the pure Python fallback is much slower. The game was smoke-run with Python 3.14.7, NumPy 2.5.3, Pillow 13.0.0, pygame-ce 2.5.8, and Numba 0.68.1. `pygame` may be used instead of `pygame-ce` if it is already installed in the environment.

## Controls

| Input | Action |
| --- | --- |
| W / Up | Move forward in the camera's horizontal facing direction |
| S / Down | Move backward, opposite the camera |
| A / Left | Move left relative to the camera |
| D / Right | Move right relative to the camera |
| Mouse movement | Look around; W/S follow the camera's horizontal facing direction |
| Mouse wheel | Zoom |
| Space | Jump |
| 1 / 2 / 3 | Follow, top-down, and first-person cameras |
| P | Switch perspective and orthographic projection |
| Tab | Toggle minimap |
| T / F | Bilinear/nearest texture sampling; fog on/off |
| F1 / F3 | Wireframe / depth debug views |
| F5 / F8 | Change render quality / toggle adaptive quality |
| M | Release or recapture the mouse; while captured, the pointer stays in the game window |
| F2 | Save a screenshot |
| R | Restart the run |
| H / Esc | Help / close help or quit |
| Left mouse button | Launch a firework at the ground point under the cursor |

Grab the apples and reach the golden gate to advance — the gate is always open, so the three apples (two silver, one gold) only change your bonus. Falling into a water puddle or being clipped by a crow costs one of your three lives; a hit grants 1.5 s of invulnerability and the worm blinks while it lasts. Losing the last life returns the worm to the start with a fresh set of lives. The worm is kept inside the garden boundary; if loaded outside it, the next movement returns it to the entrance.

WASD movement follows the camera's horizontal facing direction, so turning the view west makes W move west. Looking up or down does not send movement into the air. Touching a wall does not change the camera or held keys; only movement into the wall is blocked, and any open component can continue along the passage. The 0.16-unit body radius keeps the worm from passing through walls.

## Graphics and gameplay

- World axes are X east, Y up, Z south; one maze cell is one world unit.
- The original depth-first maze topology and cell connectivity drive both wall geometry and collision.
- NumPy implements camera transforms, projection, triangle rasterization, a depth buffer, perspective-correct texture mapping, lighting, and fog. Pillow creates the materials used by the scene.
- Fog and bilinear texture filtering are graphics extensions. The game also includes an animated worm/birds/apples, jump physics, collision effects, and 3D particles.
- Render resolution follows the window aspect ratio. Use F5 to choose FAST, BALANCED, HIGH, or NATIVE quality.

## Performance note

On the development machine, after Numba's first-run compilation, a 30-frame headless capture at BALANCED quality (688 × 430 internal resolution) reached about 38 frames per second. Performance varies with the machine and camera view. The on-screen HUD reports the live render cost and resolution.

## Source layout

- `main.py` — Pygame event loop and input
- `game.py`, `maze.py`, `particles.py` — rules, level generation, movement, and effects
- `geometry.py`, `mathx.py`, `camera.py` — meshes, transforms, and projections
- `renderer.py`, `textures.py`, `view.py` — software rendering, Pillow materials, and display
- `ui.py` — HUD, minimap, and controls overlay
- `screenshots/` — development captures and generated texture previews

The original 2D source is in the parent project folder as `Start2Dto3D.py`.
