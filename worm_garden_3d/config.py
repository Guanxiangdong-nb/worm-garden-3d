"""Global configuration for Worm's Garden Adventure 3D.

World convention (documented in the README and report):
    X = east, Y = up, Z = south.
One world unit == one maze cell (the original game used CELL = 50 px).
All lengths/velocities taken from the 2D source are divided by 50.
"""

# 所有可调参数集中在此，游戏逻辑只读取 / all tunables live here, logic only reads
# ---------------------------------------------------------------- window / 窗口
WINDOW_TITLE = "Worm's Garden Adventure 3D"
WINDOW_W = 1280
WINDOW_H = 800
TARGET_FPS = 60

# 内部渲染分辨率预设：标签与目标纵向像素 / Internal render-resolution presets: (label, target vertical pixels).
# 宽度由实时窗口宽高比推导 / Width is derived from the live window aspect ratio.
# 画质档位：先定纵向像素，宽度由窗口比例推导 / presets fix vertical pixels, width follows aspect
QUALITY_PRESETS = [
    ("FAST", 330),
    ("BALANCED", 430),
    ("HIGH", 560),
    ("NATIVE", WINDOW_H),
]
DEFAULT_QUALITY = 1

# ---------------------------------------------------------------- world / 世界
# 世界单位换算：一个迷宫格等于一个世界单位 / one maze cell equals one world unit
CELL = 1.0                 # 一格即一个世界单位 / one maze cell = one world unit
ORIGIN_WORLD = (0.0, 0.0)  # 旧 ORIGIN_X/ORIGIN_Y 映射到世界 (0,0) / old ORIGIN_X/ORIGIN_Y mapped to world (0,0)

WALL_H = 0.78              # 手册里是 0.75，稍加高更舒适 / 0.75 in the handbook, a touch taller for comfort
WALL_T = 8.0 / 50.0        # 0.16 世界单位（原墙厚 8 px） / 0.16 world units (original WALL_THICKNESS = 8 px)

# 尺寸与速度沿用 2D 数值除以 50 的换算 / legacy sizes and speeds divided by 50
BALL_R = 11.0 / 50.0       # 头部球体半径 0.22 / 0.22
PLAYER_COLLISION_R = 0.16  # 更小的 X/Z 碰撞体，可贴墙擦过 / smaller X/Z body collider; lets the worm graze walls
BALL_SPEED = 230.0 / 50.0  # 4.6 世界单位/秒 / 4.6 world units / s
ENEMY_R = 10.0 / 50.0      # 乌鸦半径 0.20 / 0.20
ENEMY_SPEED = 75.0 / 50.0  # 1.5 世界单位/秒 / 1.5 world units / s

# 跳跃初速与重力共同决定真实跳跃高度 / jump speed and gravity set the arc
JUMP_SPEED = 3.2           # 世界单位/秒 / world units / s
GRAVITY = 10.0             # 世界单位/秒² / world units / s^2
GROUND_Y = BALL_R          # 蠕虫头静止时的中心高度 / resting centre height of the worm head

# 旧版转向保持时长仅保留兼容；A/D 已改为纯移动 / legacy turn hold kept for compatibility
# 旧计时参数仅为兼容保留 / Legacy hold duration retained for compatibility; A/D are movement-only now.
TURN_HOLD = 0.22
# TURN_RATE（弧度/秒）决定绘制身体跟随朝向的速度 / TURN_RATE (rad/s) sets how fast the drawn body follows its heading.
TURN_RATE = 10.0

WATER_RADIUS = 13.0 / 50.0 # 0.26（原水坑半径 13 px） / 0.26 (original WATER_HOLE_RADIUS = 13 px)
WATER_HOLE_COUNT = 9
TOTAL_MEDALS = 3
SILVER_VALUE = 50
GOLD_VALUE = 100

# ---------------------------------------------------------------- health / 生命
START_LIVES = 3            # 关卡重开前可承受的撞击次数 / hits the worm can take before the level restarts
# 受伤后的无敌时间、过关奖励与生命数 / shield time, clear bonuses and lives
INVULN_TIME = 1.5          # 受击后护盾持续秒数 / seconds of shield after a hit
APPLE_BONUS = 150          # 每枚带到门的苹果奖励 / clear bonus per apple carried to the gate
PERFECT_BONUS = 150        # 集齐所有苹果到门的额外奖励 / extra bonus for arriving with every apple

# 苹果与乌鸦的悬浮高度和碰撞半径 / float heights and radii for apples and crows
APPLE_HEIGHT = 0.30
APPLE_RADIUS = 0.22
APPLE_COLLECT = BALL_R + 0.30

BIRD_HEIGHT = 0.62
BIRD_RADIUS = 0.22

# ---------------------------------------------------------------- maze / 迷宫
# 迷宫尺寸固定，起终点位于中间行两端 / fixed maze size, gates at both ends of the middle row
COLS = 23
ROWS = 15
START_CELL = (0, ROWS // 2)
FINISH_CELL = (COLS - 1, ROWS // 2)

# ---------------------------------------------------------------- camera / 相机
# 透视相机参数与鼠标视角限制 / perspective camera and look limits
FOV_Y = 62.0               # 透视视场角（度） / degrees, perspective
NEAR = 0.08
ORTHO_VIEW_HEIGHT = 9.0    # 正交模式下纵向可见的世界单位 / world units visible vertically in ortho mode
MOUSE_SENS = 0.0026
PITCH_MIN = -0.45
PITCH_MAX = 1.30

# ---------------------------------------------------------------- lighting / atmosphere 光照与雾
# 光照方向是指向太阳的向量，另有雾与天空渐变 / light vector points at the sun, plus fog and sky ramp
LIGHT_DIR = (0.42, 0.86, 0.30)      # 方向由表面指向太阳 / direction FROM surface TOWARD the sun
AMBIENT = 0.30
DIFFUSE = 0.70
FOG_COLOR = (128, 172, 196)         # 雾蒙蒙的蓝绿地平线 / hazy blue-green horizon
FOG_START = 5.0
FOG_END = 13.0
SKY_TOP = (92, 150, 214)
SKY_BOTTOM = (188, 216, 226)

# ---------------------------------------------------------------- gameplay / 玩法
# 粒子预算与受伤/重生闪白时长 / particle budget and flash timings
MAX_PARTICLES = 260
SPARK_INTERVAL = 0.045
RESPAWN_FLASH = 0.55

# ---------------------------------------------------------------- colours (RGB) / 调色板
# 调色板供参考，多数颜色在几何体里直接给出 / palette is reference only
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
