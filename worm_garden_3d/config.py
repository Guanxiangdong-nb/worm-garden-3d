"""Global configuration for Worm's Garden Adventure 3D.

World convention (documented in the README and report):
    X = east, Y = up, Z = south.
One world unit == one maze cell (the original game used CELL = 50 px).
All lengths/velocities taken from the 2D source are divided by 50.
"""

# ---------------------------------------------------------------- window
WINDOW_TITLE = "Worm's Garden Adventure 3D"
WINDOW_W = 1280
WINDOW_H = 800
TARGET_FPS = 60

# Internal render-resolution presets: (label, target vertical pixels).
# Width is derived from the live window aspect ratio.
QUALITY_PRESETS = [
    ("FAST", 330),
    ("BALANCED", 430),
    ("HIGH", 560),
    ("NATIVE", WINDOW_H),
]
DEFAULT_QUALITY = 1

# ---------------------------------------------------------------- world
CELL = 1.0                 # one maze cell = one world unit
ORIGIN_WORLD = (0.0, 0.0)  # old ORIGIN_X/ORIGIN_Y mapped to world (0,0)

WALL_H = 0.78              # 0.75 in the handbook, a touch taller for comfort
WALL_T = 8.0 / 50.0        # 0.16 world units (original WALL_THICKNESS = 8 px)

BALL_R = 11.0 / 50.0       # 0.22
PLAYER_COLLISION_R = 0.16  # smaller X/Z body collider; lets the worm graze walls
BALL_SPEED = 230.0 / 50.0  # 4.6 world units / s
ENEMY_R = 10.0 / 50.0      # 0.20
ENEMY_SPEED = 75.0 / 50.0  # 1.5 world units / s

JUMP_SPEED = 3.2           # world units / s
GRAVITY = 10.0             # world units / s^2
GROUND_Y = BALL_R          # resting centre height of the worm head

# Legacy hold duration retained for compatibility; A/D are movement-only now.
TURN_HOLD = 0.22
# TURN_RATE (rad/s) sets how fast the drawn body follows its heading.
TURN_RATE = 10.0

WATER_RADIUS = 13.0 / 50.0 # 0.26 (original WATER_HOLE_RADIUS = 13 px)
WATER_HOLE_COUNT = 9
TOTAL_MEDALS = 3
SILVER_VALUE = 50
GOLD_VALUE = 100

# ---------------------------------------------------------------- health
START_LIVES = 3            # hits the worm can take before the level restarts
INVULN_TIME = 1.5          # seconds of shield after a hit
APPLE_BONUS = 150          # clear bonus per apple carried to the gate
PERFECT_BONUS = 150        # extra bonus for arriving with every apple

APPLE_HEIGHT = 0.30
APPLE_RADIUS = 0.22
APPLE_COLLECT = BALL_R + 0.30

BIRD_HEIGHT = 0.62
BIRD_RADIUS = 0.22

# ---------------------------------------------------------------- maze
COLS = 23
ROWS = 15
START_CELL = (0, ROWS // 2)
FINISH_CELL = (COLS - 1, ROWS // 2)

# ---------------------------------------------------------------- camera
FOV_Y = 62.0               # degrees, perspective
NEAR = 0.08
ORTHO_VIEW_HEIGHT = 9.0    # world units visible vertically in ortho mode
MOUSE_SENS = 0.0026
PITCH_MIN = -0.45
PITCH_MAX = 1.30

# ---------------------------------------------------------------- lighting / atmosphere
LIGHT_DIR = (0.42, 0.86, 0.30)      # direction FROM surface TOWARD the sun
AMBIENT = 0.30
DIFFUSE = 0.70
FOG_COLOR = (128, 172, 196)         # hazy blue-green horizon
FOG_START = 5.0
FOG_END = 13.0
SKY_TOP = (92, 150, 214)
SKY_BOTTOM = (188, 216, 226)

# ---------------------------------------------------------------- gameplay
MAX_PARTICLES = 260
SPARK_INTERVAL = 0.045
RESPAWN_FLASH = 0.55

# ---------------------------------------------------------------- colours (RGB)
COL_WORM = (104, 196, 72)
COL_WORM_DARK = (52, 128, 44)
COL_WORM_BELLY = (176, 226, 140)
COL_SILVER = (214, 52, 58)
COL_GOLD = (250, 190, 34)
COL_BIRD = (38, 38, 52)
COL_BIRD_WING = (72, 74, 96)
COL_BEAK = (248, 176, 40)
COL_WATER = (40, 132, 196)
COL_START = (46, 214, 96)
COL_FINISH = (250, 226, 120)
COL_WHITE = (255, 255, 255)
