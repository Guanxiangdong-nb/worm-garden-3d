"""Gameplay: worm movement, jumping, apples, birds, water, levels, particles.

Rules:
  * three apples per level (two silver = 50, one gold = 100),
  * the exit is always open: every apple carried to the gate pays a clear
    bonus, so collecting more apples means a better score,
  * water and crows cost one of three lives; only losing the last life sends
    the worm back to the start,
  * reaching the exit regenerates the maze and increments the level,
  * R restarts score and level.

New in 3D: real gravity-driven jump height, height-aware hazard tests, a
slithering worm body that follows a trail, and 3D particles.
"""
from __future__ import annotations

import math
import random

import numpy as np

import config
import mathx
from geometry import MeshBuilder, DynBatch, empty_geometry
from maze import Maze, cell_center_3d
from particles import Particles
from textures import TEX_IDS


# 一局游戏的全部状态与规则：关卡、玩家、危险物、粒子 / whole-run state and rules
class Game:
    # 构造时只建模板和首关，之后由 update 推进 / ctor builds templates and level one
    def __init__(self, seed=None, cols=config.COLS, rows=config.ROWS):
        self.seed = seed
        self.rng = random.Random(seed)
        self.cols = cols
        self.rows = rows
        # 起点和终点固定在中间行的左右两端 / gates sit at both ends of the middle row
        self.start_cell = (0, rows // 2)
        self.finish_cell = (cols - 1, rows // 2)
        # 运行时状态：计时、分数、生命与震屏强度 / runtime state: timers, score, lives, shake
        self.particles = Particles()
        self.time = 0.0
        self.score = 0
        self.level = 1
        self.collected = 0
        self.lives = config.START_LIVES
        self.invuln = 0.0
        self.level_time = 0.0
        self.message = ""
        self.message_timer = 0.0
        self.flash = 0.0
        self.shake = 0.0
        # 静态网格与蠕虫尾迹缓存 / static mesh buffer and worm trail
        self.static = empty_geometry()
        self.trail = []
        # 玩家状态：位置、竖直速度、朝向与平滑绘制朝向 / player position, fall speed, two yaws
        self.player = {
            "x": 0.5, "z": 0.5, "y": config.GROUND_Y, "vy": 0.0,
            "yaw": math.pi * 0.5,   # 行走朝向 / heading the worm walks along
            "view_yaw": math.pi * 0.5,   # 平滑绘制的朝向 / smoothly drawn heading
            "grounded": True, "moving": False,
        }
        self.apples = []
        self.birds = []
        self.water = []
        # 首帧镜头直接对位，避免从原点飞过来 / snap the camera on the first frame
        self.camera_focus_snap = True
        self._build_templates()
        self.generate_level(first=True)

    # ------------------------------------------------------------------ level / 关卡
    # 重置并生成一关：迷宫、水坑、苹果、乌鸦与静态网格 / reset and build one whole level
    def generate_level(self, first=False):
        self.maze = Maze(self.cols, self.rows, self.start_cell, self.finish_cell,
                         self.rng)
        # 每关清零拾取数、生命与特效计时 / clear pickups, lives and effect timers
        self.collected = 0
        self.lives = config.START_LIVES
        self.invuln = 0.0
        self.level_time = 0.0
        self.particles.clear()
        # 先放水坑，苹果和乌鸦随后避开它 / water first, apples and crows avoid it
        self._place_water()
        self._place_apples()
        self._place_birds()
        self._reset_player(snap=True)
        self.static = self._build_static()
        # 开场提示与闪白复位 / intro message and flash reset
        self.message = "Level %d - grab apples, then reach the gate!" % self.level
        self.message_timer = 3.0
        self.flash = 0.0

    # R 键：分数与关卡全部归零重开 / R key: reset score and level
    def restart_run(self):
        self.score = 0
        self.level = 1
        self.generate_level()

    # 过关后关卡号加一并发新迷宫 / advance the level counter and rebuild
    def next_level(self):
        self.level += 1
        self.generate_level()

    # ------------------------------------------------------------- placement / 摆放
    # 列出未占用的格子并打乱，供随机摆放使用 / list free cells in shuffled order
    def _cells_without(self, blocked):
        cells = [(c, r) for r in range(self.rows) for c in range(self.cols)
                 if (c, r) not in blocked]
        self.rng.shuffle(cells)
        return cells

    # 在远离两端的空格里随机挖水坑 / scatter puddles in cells away from both gates
    def _place_water(self):
        blocked = {self.start_cell, self.finish_cell}
        # 起终点周围留出安全半径 / keep a safe radius around both gates
        keep = 1 if self.cols < 6 else 2
        for c, r in list(blocked):
            for dc in range(-keep, keep + 1):
                for dr in range(-keep, keep + 1):
                    blocked.add((c + dc, r + dr))
        # 取固定数量的空格建水坑，记录中心与相位 / take N free cells, store centre and phase
        cells = self._cells_without(blocked)[:config.WATER_HOLE_COUNT]
        self.water = []
        for (c, r) in cells:
            self.water.append({
                "cell": (c, r),
                "x": c + 0.5, "z": r + 0.5,
                "phase": self.rng.uniform(0, 6.283),
            })

    # 放置两银一金共三枚苹果，避开水面与两端 / place three apples, avoiding water and gates
    def _place_apples(self):
        water_cells = {w["cell"] for w in self.water}
        blocked = {self.start_cell, self.finish_cell} | water_cells
        cells = self._cells_without(blocked)
        # 两枚银苹果加一枚金苹果，奖励不同 / two silver apples plus one gold
        rewards = ["silver"] * (config.TOTAL_MEDALS - 1) + ["gold"]
        self.apples = []
        for i, kind in enumerate(rewards):
            c, r = cells[i]
            self.apples.append({
                "cell": (c, r), "kind": kind,
                "value": config.SILVER_VALUE if kind == "silver" else config.GOLD_VALUE,
                "x": c + 0.5, "z": r + 0.5,
                "phase": self.rng.uniform(0, 6.283),
                "collected": False,
            })

    # 放置沿迷宫邻格巡逻的乌鸦 / place crows that patrol maze neighbours
    def _place_birds(self):
        # 乌鸦数量随迷宫面积缩放，最多三只 / crow count scales with area, capped at three
        count = min(3, max(1, (self.cols * self.rows) // 90))
        water_cells = {w["cell"] for w in self.water}
        blocked = {self.start_cell, self.finish_cell} | water_cells
        cells = self._cells_without(blocked)
        # 每只乌鸦记录所在格、来路与目标邻格 / each crow keeps cell, previous cell, target
        self.birds = []
        for i in range(count):
            cell = cells[i]
            neighbours = self.maze.available_neighbours(cell)
            target = self.rng.choice(neighbours) if neighbours else cell
            self.birds.append({
                "cell": cell, "previous": cell, "target": target,
                "x": cell[0] + 0.5, "z": cell[1] + 0.5,
                "speed": config.ENEMY_SPEED * self.rng.uniform(0.8, 1.35),
                "phase": self.rng.uniform(0, 6.283),
            })

    # ------------------------------------------------------------- templates / 模板
    # 预建局部坐标模板网格，每帧由 DynBatch 复用 / local-space templates reused every frame
    def _build_templates(self):
        """Local-space meshes reused every frame by DynBatch."""
        # 通用低模球体：身体节段与苹果等 / low-poly sphere for body segments and props
        b = MeshBuilder()
        b.add_sphere((0.0, 0.0, 0.0), 1.0, color=(1.0, 1.0, 1.0),
                     bands=5, segments=10)
        self.tpl_sphere = b.finalize()

        b = MeshBuilder()
        b.add_sphere((0.0, 0.0, 0.0), 1.0, color=(1.0, 1.0, 1.0),
                     bands=8, segments=10)
        # 分段更密的球体用作蠕虫头 / denser sphere used for the head
        self.tpl_head = b.finalize()

        b = MeshBuilder()
        b.add_sphere((0.0, 0.0, 0.0), 1.0, color=(1.0, 1.0, 1.0),
                     bands=3, segments=8)
        # 超低模球体专门画眼睛 / very low-poly sphere for the eyes
        self.tpl_sphere_low = b.finalize()

        b = MeshBuilder()
        # 柔和带纹理的接触阴影：草地纹理稍压暗 / A soft, textured contact shadow: grass texture darkened just enough
        # 看起来像阴影而不是黑洞 / to read as shade instead of a flat black hole.
        b.add_disc((0.0, 0.0, 0.0), 1.0, tex=TEX_IDS["grass"],
                   color=(0.78, 0.83, 0.74), segments=16, y=0.0, uv_scale=0.36)
        self.tpl_shadow = b.finalize()

        # 苹果、乌鸦身体与翅膀分别建模板 / apple, bird body and wing templates
        self.tpl_apple = {False: self._apple_template(False),
                          True: self._apple_template(True)}
        self.tpl_bird_body = self._bird_body_template()
        self.tpl_wing = self._bird_wing_template()

    # 苹果模板：果身、果蒂、叶片，金苹果加高光 / apple mesh with stem, leaf and gold cap
    def _apple_template(self, gold):
        body = (1.0, 0.24, 0.24) if not gold else (1.0, 0.76, 0.14)
        b = MeshBuilder()
        b.add_sphere((0.0, 0.0, 0.0), 0.175, color=body, bands=4, segments=8,
                     squash=(1.0, 0.96, 1.0))
        b.add_sphere((0.0, 0.135, 0.0), 0.075, color=body, bands=3, segments=7,
                     squash=(1.0, 0.55, 1.0))
        b.add_cylinder((0.0, 0.16, 0.0), 0.014, 0.07, color=(0.36, 0.24, 0.12),
                       segments=5, top=False)
        b.add_quad((0.01, 0.21, 0.0), (0.12, 0.235, 0.03),
                   (0.14, 0.245, 0.09), (0.03, 0.22, 0.06),
                   ((0, 0), (1, 0), (1, 1), (0, 1)), (0.42, 0.72, 0.30),
                   normal_hint=(0, 1, 0))
        # 金苹果顶端加一颗小亮点区分 / gold apples get a small highlight
        if gold:
            b.add_sphere((0.0, 0.25, 0.0), 0.035, color=(1.0, 0.98, 0.8),
                         bands=2, segments=5)
        return b.finalize()

    # 乌鸦身体模板：躯干、抬头、双眼、尖喙与尾羽 / crow body: torso, head, eyes, beak, tail
    def _bird_body_template(self):
        b = MeshBuilder()
        # 圆润的炭黑身体、抬头、双眼与朝前的喙 / A rounded charcoal body, raised head, visible eyes and forward beak.
        body = (0.10, 0.11, 0.15)
        b.add_sphere((0.0, 0.0, 0.0), 0.18, color=body,
                     bands=4, segments=10, squash=(0.95, 0.82, 1.35))
        b.add_sphere((0.0, 0.105, 0.19), 0.095, color=(0.12, 0.13, 0.18),
                     bands=3, segments=9)
        for side in (-1.0, 1.0):
            b.add_sphere((side * 0.062, 0.140, 0.252), 0.030,
                         color=(0.96, 0.91, 0.72), bands=3, segments=7)
            b.add_sphere((side * 0.064, 0.141, 0.274), 0.014,
                         color=(0.035, 0.035, 0.045), bands=2, segments=6)
        b.add_cone((0.0, 0.075, 0.255), 0.042, 0.13,
                   color=(0.98, 0.70, 0.18), segments=5, direction=(0, 0, 1))
        # 扁平尾羽让乌鸦飞行时轮廓清晰 / Flat tail feathers give the bird a readable silhouette in flight.
        b.add_cone((0.0, 0.015, -0.20), 0.075, 0.17,
                   color=(0.11, 0.12, 0.17), segments=4, direction=(0, 0, -1))
        return b.finalize()

    # 单侧翅膀模板，动画时绕 Z 轴摆动 / one wing template, rotated about Z when flapping
    def _bird_wing_template(self):
        b = MeshBuilder()
        b.add_sphere((0.0, 0.0, 0.0), 1.0, color=(0.18, 0.19, 0.25),
                     bands=3, segments=8, squash=(1.0, 0.50, 0.68))
        return b.finalize()

    # ------------------------------------------------------------- static mesh / 静态网格
    # 每关重建静态网格：草地、围墙、门、水坑与装饰 / rebuild all static geometry for the level
    def _build_static(self):
        b = MeshBuilder()
        rng = random.Random((self.seed or 0) * 7919 + self.level * 131 + 17)
        grass = TEX_IDS["grass"]
        stone = TEX_IDS["stone"]
        moss = TEX_IDS["moss"]
        dirt = TEX_IDS["dirt"]
        water = TEX_IDS["water"]
        checker = TEX_IDS["checker"]

        # 草坪向外延伸，镜头看不到硬边 / Extend the lawn beyond the maze so the camera never sees a hard edge.
        lawn = [(-12, -12, self.cols + 12, 0), (-12, self.rows, self.cols + 12, self.rows + 12),
                (-12, 0, 0, self.rows), (self.cols, 0, self.cols + 12, self.rows)]
        for (x0, z0, x1, z1) in lawn:
            b.add_flat_quad(float(x0), float(z0), float(x1), float(z1), y=-0.02,
                            tex=grass, chunk=(x0 // 2, z0 // 2), uv_scale=0.5)
        # 每块草坪贴片限制在一格内 / Keep each lawn tile inside one maze cell. This avoids huge, nearly
        # 避免又大又斜的地面三角形，纹理坐标保持稳定 / edge-on floor triangles while keeping texture coordinates stable.
        for r in range(self.rows):
            for c in range(self.cols):
                b.add_flat_quad(float(c), float(r), float(c + 1), float(r + 1),
                                y=0.0, tex=grass,
                                chunk=(c // 2, r // 2), uv_scale=0.5)

        # 迷宫外圈的低矮泥边 / low dirt kerb around the maze
        b.add_box((self.cols * 0.5, 0.04, -0.12), (self.cols + 0.6, 0.08, 0.24),
                  tex_side=dirt, tex_top=moss, chunk=(-1, -1))
        b.add_box((self.cols * 0.5, 0.04, self.rows + 0.12),
                  (self.cols + 0.6, 0.08, 0.24),
                  tex_side=dirt, tex_top=moss, chunk=(-1, -1))
        b.add_box((-0.12, 0.04, self.rows * 0.5), (0.24, 0.08, self.rows + 0.6),
                  tex_side=dirt, tex_top=moss, chunk=(-1, -1))
        b.add_box((self.cols + 0.12, 0.04, self.rows * 0.5),
                  (0.24, 0.08, self.rows + 0.6),
                  tex_side=dirt, tex_top=moss, chunk=(-1, -1))

        # 墙体只画可见的五面，省掉永远看不到的底面 / skip the never-visible bottom face
        faces = ("px", "nx", "py", "pz", "nz")   # 无底面：永远看不到 / no bottom face: never visible
        # 把迷宫生成的每个墙盒转成网格 / emit every wall box the maze produced
        for (mn, mx) in self.maze.wall_boxes:
            centre = ((mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5,
                      (mn[2] + mx[2]) * 0.5)
            size = (mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2])
            chunk = (int(centre[0] // 2), int(centre[2] // 2))
            b.add_box(centre, size, tex_side=stone, tex_top=moss,
                      chunk=chunk, uv_scale=1.0, only_faces=faces)

        # 起终点铺棋盘格地砖并画光环 / checker pads plus sigil rings at both ends
        sc = cell_center_3d(*self.start_cell)
        fc = cell_center_3d(*self.finish_cell)
        b.add_flat_quad(sc[0] - 0.44, sc[2] - 0.44, sc[0] + 0.44, sc[2] + 0.44,
                        y=0.012, tex=checker,
                        chunk=(0, self.start_cell[1] // 2), uv_scale=1.0)
        b.add_flat_quad(fc[0] - 0.44, fc[2] - 0.44, fc[0] + 0.44, fc[2] + 0.44,
                        y=0.012, tex=checker,
                        chunk=(self.cols // 2, self.finish_cell[1] // 2),
                        uv_scale=1.0)

        self._sigil_ring(b, sc[0], sc[2], (0.35, 0.95, 0.45))
        self._sigil_ring(b, fc[0], fc[2], (1.0, 0.86, 0.30))
        # 两端各立一座装饰门，不参与碰撞 / decorative gates, no collision
        self._gate(b, 0.08, sc[2], stone, moss, (0.35, 0.95, 0.45))
        self._gate(b, self.cols - 0.08, fc[2], stone, moss, (1.0, 0.86, 0.30),
                   tall=True)

        # 水坑：一圈泥边加一张水纹理圆盘 / puddle: dirt rim plus a water-textured disc
        for w in self.water:
            c, r = w["cell"]
            chunk = (c // 2, r // 2)
            b.add_disc((w["x"], 0.0, w["z"]), 0.40, tex=dirt, chunk=chunk,
                       segments=10, y=0.006, uv_scale=1.0)
            b.add_disc((w["x"], 0.0, w["z"]), 0.315, tex=water, chunk=chunk,
                       segments=10, y=0.016, uv_scale=1.6)

        # 最后撒上花草，静态网格收尾 / scatter flowers and mushrooms to finish
        self._decorate(b, rng, grass, dirt)
        return b.finalize()

    # 起终点门：基座、柱身、符文、横梁与吊灯全部是装饰 / ornate gate, purely decorative
    def _gate(self, b, x, z, stone, moss, tint, tall=False):
        """An ornate waystone portal framing the first and the last cell.

        Everything here is decorative: nothing is added to wall_boxes, so the
        walkable corridor and the collision response stay exactly as they were.
        The follow camera looks down about 32 degrees, so the beam sits near
        1.4 m to stay inside the frame while the towers rise just above it.
        """
        # 终点门略高，横梁与柱顶随之调整 / the finish gate is slightly taller
        trunk = 1.28 if tall else 1.22
        shaft_top = 0.32 + trunk
        lintel_y = 1.46 if tall else 1.40
        chunk = (int(x // 2), int(z // 2))
        glow = tuple(min(1.0, c * 1.16) for c in tint)
        bright = tuple(0.45 + 0.55 * c for c in tint)
        beam_col = tuple(0.55 + 0.45 * c for c in tint)
        trim = (0.52, 0.56, 0.48)

        # 左右两根门柱：基座、柱身、符文环与顶饰 / two pillars: plinth, shaft, runes and finial
        for dz in (-0.74, 0.74):
            tz = z + dz
            # 阶梯基座、线脚与柱身 / stepped plinth, base moulding and shaft
            b.add_box((x, 0.15, tz), (0.52, 0.30, 0.52),
                      tex_side=stone, tex_top=moss, chunk=chunk, uv_scale=1.0)
            b.add_box((x, 0.38, tz), (0.42, 0.16, 0.42),
                      tex_side=stone, tex_top=moss, chunk=chunk, uv_scale=1.0)
            b.add_box((x, 0.47, tz), (0.34, 0.06, 0.34),
                      tex_side=stone, tex_top=stone, chunk=chunk,
                      uv_scale=1.0, color=trim)
            b.add_box((x, 0.32 + trunk * 0.5, tz), (0.30, trunk, 0.30),
                      tex_side=stone, tex_top=moss, chunk=chunk, uv_scale=1.0)
            # 两圈细亮符文环绕柱身 / two thin lit rune bands wrap the shaft
            for yy in (0.78, 1.16):
                b.add_box((x, yy, tz), (0.325, 0.045, 0.325),
                          tex_side=stone, chunk=chunk, uv_scale=1.0,
                          color=glow)
            # 柱头：线脚、顶板与戴冠的光球 / capital: moulding, abacus and a crowned light orb
            b.add_box((x, shaft_top - 0.09, tz), (0.36, 0.06, 0.36),
                      tex_side=stone, tex_top=stone, chunk=chunk,
                      uv_scale=1.0, color=trim)
            b.add_box((x, shaft_top - 0.01, tz), (0.42, 0.10, 0.42),
                      tex_side=stone, tex_top=moss, chunk=chunk,
                      uv_scale=1.0, color=tint)
            b.add_sphere((x, shaft_top + 0.12, tz), 0.115, color=bright,
                         chunk=chunk, bands=3, segments=7)
            b.add_cone((x, shaft_top + 0.18, tz), 0.085, 0.22,
                       color=glow, chunk=chunk, segments=5)
            # 一道细亮光脉沿柱身两面向上 / a narrow glowing vein runs up both faces of the shaft
            for side, nx in ((-1.0, (-1, 0, 0)), (1.0, (1, 0, 0))):
                fx = x + side * 0.152
                b.add_quad((fx, 0.52, tz + 0.026), (fx, 0.52, tz - 0.026),
                           (fx, shaft_top - 0.20, tz - 0.026),
                           (fx, shaft_top - 0.20, tz + 0.026),
                           color=glow, chunk=chunk, normal_hint=nx)

        # 带拱心石光球与光晕的线脚横梁 / moulded lintel with a keystone orb and a glowing halo
        b.add_box((x, lintel_y, z), (0.34, 0.24, 1.96),
                  tex_side=stone, tex_top=stone, chunk=chunk, uv_scale=1.0,
                  color=beam_col)
        for dy in (0.145, -0.145):
            b.add_box((x, lintel_y + dy, z), (0.40, 0.06, 2.00),
                      tex_side=stone, tex_top=stone, chunk=chunk,
                      uv_scale=1.0, color=trim)
        # 横梁两端的角托 / corner brackets under the beam ends
        for dz in (-0.62, 0.62):
            b.add_box((x, lintel_y - 0.20, z + dz), (0.30, 0.10, 0.22),
                      tex_side=stone, tex_top=stone, chunk=chunk,
                      uv_scale=1.0, color=trim)
        b.add_sphere((x - 0.17, lintel_y, z), 0.115, color=bright,
                     chunk=chunk, bands=4, segments=8)
        # 横梁侧面的光晕圆环逐段拼成 / halo ring on the beam face built segment by segment
        segs, r0, r1, hx = 16, 0.19, 0.215, x - 0.19
        for j in range(segs):
            a0 = 2.0 * math.pi * j / segs
            a1 = 2.0 * math.pi * (j + 1) / segs
            b.add_quad(
                (hx, lintel_y + math.sin(a0) * r0, z + math.cos(a0) * r0),
                (hx, lintel_y + math.sin(a0) * r1, z + math.cos(a0) * r1),
                (hx, lintel_y + math.sin(a1) * r1, z + math.cos(a1) * r1),
                (hx, lintel_y + math.sin(a1) * r0, z + math.cos(a1) * r0),
                color=glow, chunk=chunk, normal_hint=(-1, 0, 0))
        # 横梁下悬挂的灯笼 / hanging lanterns under the beam
        for dz in (-0.52, 0.52):
            b.add_box((x, lintel_y - 0.22, z + dz), (0.02, 0.09, 0.02),
                      tex_side=stone, chunk=chunk, uv_scale=1.0, color=trim)
            b.add_sphere((x, lintel_y - 0.30, z + dz), 0.055, color=bright,
                         chunk=chunk, bands=3, segments=6)
        # 横梁两面各刻一排符文 / a row of carved runes on both faces of the beam
        for side, nx in ((-1.0, (-1, 0, 0)), (1.0, (1, 0, 0))):
            fx = x + side * 0.176
            for dz in (-0.66, -0.40, 0.40, 0.66):
                b.add_quad((fx, lintel_y - 0.05, z + dz + 0.05),
                           (fx, lintel_y - 0.05, z + dz - 0.05),
                           (fx, lintel_y + 0.05, z + dz - 0.05),
                           (fx, lintel_y + 0.05, z + dz + 0.05),
                           color=glow, chunk=chunk, normal_hint=nx)

    # 起点/终点地砖上的发光符文圆环 / glowing rune ring painted on the pad
    def _sigil_ring(self, b, x, z, tint):
        """A thin glowing circle painted on the checkerboard pad."""
        # 用 20 段四边形拼出细圆环 / build the thin ring from 20 quads
        segs, r0, r1 = 20, 0.348, 0.380
        chunk = (int(x // 2), int(z // 2))
        for j in range(segs):
            a0 = 2.0 * math.pi * j / segs
            a1 = 2.0 * math.pi * (j + 1) / segs
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            b.add_quad((x + c0 * r0, 0.018, z + s0 * r0),
                       (x + c0 * r1, 0.018, z + s0 * r1),
                       (x + c1 * r1, 0.018, z + s1 * r1),
                       (x + c1 * r0, 0.018, z + s1 * r0),
                       color=tint, chunk=chunk, normal_hint=(0, 1, 0))
        # 四道短径向刻痕把圆环变成符文圈 / four short radial ticks turn the hoop into a rune circle
        for k in range(4):
            a = 0.5 * math.pi * k
            ca, sa = math.cos(a), math.sin(a)
            b.add_quad((x + ca * 0.394, 0.019, z + sa * 0.394),
                       (x + ca * 0.394 - sa * 0.024, 0.019, z + sa * 0.394 + ca * 0.024),
                       (x + ca * 0.432 - sa * 0.024, 0.019, z + sa * 0.432 + ca * 0.024),
                       (x + ca * 0.432, 0.019, z + sa * 0.432),
                       color=tint, chunk=chunk, normal_hint=(0, 1, 0))

    # 靠墙随机点缀小花与蘑菇 / sprinkle flowers and mushrooms along the walls
    def _decorate(self, b, rng, grass, dirt):
        """A few tiny flowers and mushrooms hugging the walls."""
        for r in range(self.rows):
            for c in range(self.cols):
                # 约一成格子会长出装饰物 / roughly one cell in ten gets decor
                if rng.random() > 0.10:
                    continue
                chunk = (c // 2, r // 2)
                side = rng.choice(["N", "S", "E", "W"])
                ox = {"N": 0.0, "S": 0.0, "E": 0.32, "W": -0.32}[side]
                oz = {"N": -0.32, "S": 0.32, "E": 0.0, "W": 0.0}[side]
                x = c + 0.5 + ox + rng.uniform(-0.1, 0.1)
                z = r + 0.5 + oz + rng.uniform(-0.1, 0.1)
                # 六成是花，其余是蘑菇 / sixty percent flowers, the rest mushrooms
                if rng.random() < 0.6:
                    petal = rng.choice([(1.0, 0.9, 0.35), (1.0, 0.55, 0.75),
                                        (0.95, 0.95, 1.0)])
                    # 圆片花瓣加细茎 / petal disc on a thin stem
                    b.add_disc((x, 0.0, z), 0.035, color=petal, chunk=chunk,
                               segments=3, y=0.16, uv_scale=1.0)
                    b.add_cylinder((x, 0.0, z), 0.008, 0.15, color=(0.35, 0.62, 0.3),
                                   chunk=chunk, segments=3, top=False)
                else:
                    b.add_sphere((x, 0.06, z), 0.05, color=(0.86, 0.3, 0.28),
                                 chunk=chunk, bands=1, segments=4,
                                 squash=(1.5, 0.8, 1.5))
                    b.add_cylinder((x, 0.0, z), 0.015, 0.05,
                                   color=(0.93, 0.9, 0.82), chunk=chunk,
                                   segments=3, top=False)

    # ------------------------------------------------------------- movement / 移动
    # 圆与墙盒的 2D 碰撞检测，同时把玩家关在草坪内 / circle-vs-box test, player kept on the lawn
    def _collides(self, x, z, radius=config.PLAYER_COLLISION_R):
        # 起点门与终点门都在迷宫边界上 / The start and finish gates sit on the maze perimeter. Keep the worm
        # 把玩家限制在草坪内，敞开的门不会成为逃逸缺口 / inside the playable lawn so neither open gate becomes an escape gap.
        if (x < radius or x > self.cols - radius or
                z < radius or z > self.rows - radius):
            return True
        # 取所有墙盒的最近点，比较平方距离 / nearest point on each wall box, compare squared distance
        mn, mx = self.maze.box_min, self.maze.box_max
        nx = np.clip(x, mn[:, 0], mx[:, 0])
        nz = np.clip(z, mn[:, 2], mx[:, 2])
        d2 = (x - nx) ** 2 + (z - nz) ** 2
        return bool((d2 < radius * radius).any())

    # 分步移动并沿墙滑动，避免斜向卡死或穿墙 / stepped move that slides along walls
    def _move(self, dx, dz):
        """Move freely in X/Z, sliding along a wall without crossing it.

        Try the full step first. If a wall blocks a diagonal step, accept each
        unblocked axis separately. This keeps movement parallel to walls while
        the circle-vs-box check still prevents any wall penetration.
        """
        p = self.player
        r = config.PLAYER_COLLISION_R
        # 单步位移过大时拆成小步，防止穿透 / split big steps so walls cannot be tunnelled
        steps = max(1, int(math.ceil(max(abs(dx), abs(dz)) / 0.07)))
        sx, sz = dx / steps, dz / steps
        for _ in range(steps):
            nx, nz = p["x"] + sx, p["z"] + sz
            if not self._collides(nx, nz, r):
                p["x"], p["z"] = nx, nz
                continue

            # 斜向被挡时改为逐轴尝试，实现贴墙滑动 / when blocked, try each axis to slide
            moved = False
            if sx and not self._collides(nx, p["z"], r):
                p["x"] = nx
                moved = True
            if sz and not self._collides(p["x"], nz, r):
                p["z"] = nz
                moved = True
            if not moved:
                break

    # 把玩家放回起点并清空竖直速度 / put the worm back on the start cell
    def _reset_player(self, snap=False):
        p = self.player
        c = cell_center_3d(*self.start_cell)
        p["x"], p["z"] = float(c[0]), float(c[2])
        p["y"] = config.GROUND_Y
        p["vy"] = 0.0
        p["yaw"] = math.pi * 0.5
        p["view_yaw"] = math.pi * 0.5
        p["grounded"] = True
        # 尾迹预填三点，避免身体从远处追过来 / seed the trail so the body does not snap
        self.trail = [(p["x"], p["y"], p["z"])] * 3
        if snap:
            self.camera_focus_snap = True

    # 受伤入口：扣命、给无敌时间与反馈，返回是否继续原地 / take a hit, return whether play continues
    def hurt(self, reason, splash=None):
        """Lose one life. True means play continues where the worm stands."""
        if self.invuln > 0.0:
            return False
        if splash is not None:
            self.particles.splash(splash, self.rng)
        # 扣一条命并立即进入短暂无敌 / lose a life and start the shield
        self.lives -= 1
        self.invuln = config.INVULN_TIME
        self.shake = 0.22
        if self.lives > 0:
            self.flash = max(self.flash, 0.16)
            self.message = "%s  %d %s left." % (
                reason, self.lives, "life" if self.lives == 1 else "lives")
            self.message_timer = 2.2
            return True
        # 最后一条命：只有这一刻蠕虫回到起点 / Last life gone: this is the only moment the worm returns to the start.
        self.lives = config.START_LIVES
        self._reset_player()
        self.flash = config.RESPAWN_FLASH
        self.shake = 0.30
        self.message = "Out of lives - back to the start!"
        self.message_timer = 2.8
        return False

    # 无条件重生：回起点、闪白并显示原因 / force a respawn at the start with a flash
    def respawn(self, reason="", splash=None):
        if splash is not None:
            self.particles.splash(splash, self.rng)
        # 位置复位后播放重生闪白与轻震屏 / reset position, then flash and shake
        self._reset_player()
        self.flash = config.RESPAWN_FLASH
        self.shake = 0.25
        if reason:
            self.message = reason
            self.message_timer = 2.2

    # ------------------------------------------------------------- update / 每帧更新
    # 每帧主循环：计时、移动、跳跃、危险物、拾取与过关 / per-frame gameplay tick
    def update(self, dt, move_dir, jump):
        dt = min(dt, 0.05)
        self.time += dt
        self.level_time += dt
        # 提示、闪白、震屏与无敌计时逐帧衰减 / decay message, flash, shake and shield timers
        if self.message_timer > 0:
            self.message_timer -= dt
        if self.flash > 0:
            self.flash = max(0.0, self.flash - dt)
        if self.shake > 0:
            self.shake = max(0.0, self.shake - dt)
        if self.invuln > 0:
            self.invuln = max(0.0, self.invuln - dt)

        # 下面处理本帧的转向、移动与跳跃 / steering, motion and jump for this frame
        p = self.player
        # 双眼平滑转向操控方向 / The eyes turn toward the steering heading smoothly. Mouse look is
        # 鼠标视角独立，贴墙只改位置不改朝向 / separate, and wall contact only changes position, not the heading.
        p["view_yaw"] = self._approach_angle(p["view_yaw"], p["yaw"],
                                             config.TURN_RATE * dt)

        # 归一化输入方向，斜向不会更快 / normalise input so diagonals are not faster
        mx, mz = float(move_dir[0]), float(move_dir[1])
        length = math.hypot(mx, mz)
        p["moving"] = length > 1e-4
        if p["moving"]:
            # 绘制朝向跟随玩家操控方向 / The drawn heading follows the direction the player steers, so
            # 眼睛与小地图箭头指向前进方向 / the eyes and the minimap arrow point where the worm is going.
            p["yaw"] = math.atan2(mx, -mz)
            # 斜向输入（W+平移）被限制为行走速度 / Diagonal input (W + strafe) is clamped to walking speed.
            if length > 1.0:
                mx, mz = mx / length, mz / length
            step = config.BALL_SPEED * dt
            self._move(mx * step, mz * step)
            if self.rng.random() < dt * 12.0:
                self.particles.spark((p["x"], p["y"], p["z"]), self.rng)

        # 只有着地时才能起跳，之后按重力积分下落 / jump only when grounded, then integrate gravity
        if jump and p["grounded"]:
            p["vy"] = config.JUMP_SPEED
            p["grounded"] = False
        if not p["grounded"]:
            p["vy"] -= config.GRAVITY * dt
            p["y"] += p["vy"] * dt
            if p["y"] <= config.GROUND_Y:
                p["y"] = config.GROUND_Y
                p["vy"] = 0.0
                p["grounded"] = True

        # 位置有明显变化才追加尾迹点，长度设上限 / append a trail point only on real movement
        if not self.trail or (abs(p["x"] - self.trail[-1][0]) +
                              abs(p["z"] - self.trail[-1][2]) > 0.012):
            self.trail.append((p["x"], p["y"], p["z"]))
            if len(self.trail) > 320:
                del self.trail[:len(self.trail) - 320]

        # 危险物、拾取、过关判定，最后更新粒子 / hazards, pickups, finish check, then particles
        self._update_birds(dt)
        self._update_water()
        self._update_apples()
        self._check_finish()
        self.particles.update(dt)

    # 乌鸦在相邻格之间逐格飞行并检测与玩家的 3D 距离 / crows hop between cells and test 3D distance
    def _update_birds(self, dt):
        p = self.player
        for b in self.birds:
            # 朝目标格中心匀速前进，到达后换下一个邻格 / fly to the target cell, then pick a new neighbour
            tx = b["target"][0] + 0.5
            tz = b["target"][1] + 0.5
            dx, dz = tx - b["x"], tz - b["z"]
            dist = math.hypot(dx, dz)
            step = b["speed"] * dt
            if dist <= step or dist < 1e-4:
                b["x"], b["z"] = tx, tz
                b["previous"] = b["cell"]
                b["cell"] = b["target"]
                # 到达后换一个不同于来路的邻格 / pick a neighbour other than the previous cell
                neighbours = self.maze.available_neighbours(b["cell"])
                if neighbours:
                    options = [n for n in neighbours if n != b["previous"]] or neighbours
                    b["target"] = self.rng.choice(options)
            else:
                b["x"] += dx / dist * step
                b["z"] += dz / dist * step
            # 用含高度的距离判定，跳起也能躲开 / height-aware test so a jump can dodge a crow
            bx, by, bz = self.bird_position(b)
            d = math.sqrt((bx - p["x"]) ** 2 + (by - p["y"]) ** 2 +
                          (bz - p["z"]) ** 2)
            if d < config.BALL_R + config.BIRD_RADIUS:
                self.hurt("A crow clipped you!")
                return

    # 角度插值：把差值折进 -π..π 后限步 / angle lerp that wraps the delta into -pi..pi
    @staticmethod
    def _approach_angle(current, target, max_step):
        """Move `current` toward `target` by at most `max_step` radians."""
        # 归一化角度差，保证转向走最短一侧 / shortest-way wrap of the angular delta
        diff = (target - current + math.pi) % (2 * math.pi) - math.pi
        if abs(diff) <= max_step:
            return target % (2 * math.pi)
        return (current + math.copysign(max_step, diff)) % (2 * math.pi)

    # 乌鸦世界坐标：固定高度加轻微上下浮动 / crow world position with a small bob
    def bird_position(self, b):
        by = config.BIRD_HEIGHT + 0.05 * math.sin(self.time * 3.1 + b["phase"])
        return (b["x"], by, b["z"])

    # 水坑判定：只有脚低于水面才落水 / puddles only hurt when the feet are low enough
    def _update_water(self):
        p = self.player
        # 玩家脚底高度，跳得够高即可越过 / worm feet height; jumping clear is safe
        feet = p["y"] - config.BALL_R
        if feet >= 0.30:
            return
        # 逐个水坑做平面距离判定 / planar distance test against each puddle
        for w in self.water:
            d = math.hypot(p["x"] - w["x"], p["z"] - w["z"])
            if d < config.BALL_R + 0.30:
                if not self.hurt("Splash! The worm fell in the water.",
                                 splash=(w["x"], 0.02, w["z"])):
                    return
                # 沿走进水坑的路线退回 / Step back out of the puddle the way the worm walked in, so
                # 免得站在水里时无敌时间耗尽 / the shield cannot expire while it is still standing in water.
                # 沿来时足迹退回到安全位置 / retreat to a safe point along the walked trail
                spot = self._escape_spot(w["x"], w["z"])
                if spot is not None:
                    p["x"], p["z"] = spot
                return

    # 从尾迹中倒着找离水坑足够远且不撞墙的点 / scan the trail backwards for a safe spot
    def _escape_spot(self, hx, hz):
        """A walked-through spot far enough from a puddle centre to be safe."""
        # 由近及远检查尾迹，跳过仍在危险半径内的点 / nearest-first scan, skipping too-close points
        for tx, ty, tz in reversed(self.trail):
            if math.hypot(tx - hx, tz - hz) > config.BALL_R + 0.34:
                if not self._collides(tx, tz):
                    return (tx, tz)
        return None

    # 苹果世界坐标：绕 Y 轴上下浮动 / apple world position with a gentle bob
    def apple_position(self, a):
        return (a["x"], config.APPLE_HEIGHT + 0.05 * math.sin(
            2 * math.pi * 1.5 * self.time + a["phase"]), a["z"])

    # 拾取检测：进入半径即计分并爆粒子 / pickup test: collect, score and burst particles
    def _update_apples(self):
        p = self.player
        # 已拾取的苹果直接跳过 / skip apples already collected
        for a in self.apples:
            if a["collected"]:
                continue
            ax, ay, az = self.apple_position(a)
            d = math.sqrt((ax - p["x"]) ** 2 + (ay - p["y"]) ** 2 +
                          (az - p["z"]) ** 2)
            # 3D 距离进入拾取半径即收集 / within the pickup radius means collected
            if d < config.APPLE_COLLECT:
                a["collected"] = True
                self.score += a["value"]
                self.collected += 1
                self.particles.apple_burst((ax, ay, az), a["kind"] == "gold", self.rng)
                if self.collected < config.TOTAL_MEDALS:
                    self.message = "Apple collected!  %d/%d" % (
                        self.collected, config.TOTAL_MEDALS)
                else:
                    self.message = "All apples collected!  Head for the gate!"
                self.message_timer = 2.6

    # 到达终点格中心附近即过关 / reaching the goal cell clears the level
    def _check_finish(self):
        p = self.player
        goal = cell_center_3d(*self.finish_cell)
        d = math.hypot(p["x"] - goal[0], p["z"] - goal[2])
        # 只比较平面距离，跳过门顶也无妨 / planar distance only, jumping does not matter
        if d < 0.52:
            self._level_complete()

    # 过关结算：烟花、苹果奖励并进入下一关 / clear flow: fireworks, bonus, next level
    def _level_complete(self):
        goal = cell_center_3d(*self.finish_cell)
        for i in range(3):
            self.particles.firework(
                (goal[0] + (i - 1) * 0.6, 1.1 + i * 0.35,
                 goal[2] + (i - 1) * 0.3), self.rng)
        # 带走的苹果越多奖励越高，集齐再加成 / bonus scales with apples carried, perfect adds extra
        apples = self.collected
        bonus = config.APPLE_BONUS * apples
        if apples >= config.TOTAL_MEDALS:
            bonus += config.PERFECT_BONUS
        self.score += bonus
        cleared = self.level
        self.next_level()
        self.message = "Level %d cleared - %d/%d apples, bonus +%d!" % (
            cleared, apples, config.TOTAL_MEDALS, bonus)
        self.message_timer = 3.4

    # ------------------------------------------------------------- geometry / 几何
    # 相机注视点略高于玩家头部 / camera target slightly above the worm
    def camera_focus(self):
        p = self.player
        return np.array([p["x"], p["y"] + 0.30, p["z"]])

    # 每帧动态几何：蠕虫身体与眼睛、苹果、乌鸦与门饰 / per-frame dynamic meshes
    def dynamic_geometry(self):
        batch = DynBatch()
        t = self.time
        p = self.player

        # 受伤反馈：护盾期间蠕虫闪烁 / Damage feedback: the worm blinks while its shield is up.
        blink = 1.0
        if self.invuln > 0.0 and int(t * 16.0) % 2 == 0:
            blink = 0.42

        # 蠕虫影子与沿尾迹的身体节段 / worm shadow + body segments following the trail
        batch.add(self.tpl_shadow, mathx.translation(p["x"], 0.009, p["z"])
                  @ mathx.scale(0.19, 1.0, 0.19))
        # 身体六节球体，沿尾迹按弧长取样，帧率无关 / six segments sampled by arc length
        n = 6
        step = 0.085
        head = (p["x"], p["y"], p["z"])
        # 沿尾迹按弧长回退取样：固定点数在掉帧时 / Walk back along the trail by arc length: a fixed number of trail
        # 会把身体拉得过散 / points would spread the body far apart whenever the frame rate drops.
        body = [head]
        idx = len(self.trail) - 1
        acc = 0.0
        for k in range(1, n):
            # 从头部沿尾迹等弧长回溯取点 / walk back from the head at equal arc length
            target = k * step
            while idx > 0 and acc < target:
                a = self.trail[idx]
                b = self.trail[idx - 1]
                acc += math.hypot(a[0] - b[0], a[2] - b[2])
                idx -= 1
            body.append(self.trail[idx] if self.trail else head)
        # 逐节摆放球体，半径递减并带摆动 / place each sphere with taper and sway
        for k in range(n):
            base = body[k]
            pos = base
            if k > 0:
                a = body[k - 1]
                dx = a[0] - base[0]
                dz = a[2] - base[2]
                ln = math.hypot(dx, dz)
                if ln > 1e-5:
                    px, pz = -dz / ln, dx / ln
                    off = math.sin(t * 7.0 - k * 0.85) * 0.045 * (k / n)
                    pos = (base[0] + px * off,
                           base[1] + 0.012 * math.sin(t * 5.0 - k),
                           base[2] + pz * off)
            # 头节最粗，向尾部渐细 / head is widest, tapering to the tail
            r = 0.163 if k == 0 else 0.140 * (1.0 - 0.55 * (k / (n - 1)))
            col = (0.42, 0.78, 0.30) if k % 2 == 0 else (0.36, 0.70, 0.26)
            if blink < 1.0:
                col = (col[0] * blink, col[1] * blink, col[2] * blink)
            tpl = self.tpl_head if k == 0 else self.tpl_sphere
            batch.add(tpl,
                      mathx.translation(pos[0], pos[1] - 0.021, pos[2])
                      @ mathx.scale(r, r * 0.94, r), scale=col)

        # 眼睛 / eyes
        # 用平滑朝向的前/右基向量放双眼，瞳孔略前移 / eyes on the smoothed forward-right frame
        vyaw = p.get("view_yaw", p["yaw"])
        fx, fz = math.sin(vyaw), -math.cos(vyaw)
        rx, rz = math.cos(vyaw), math.sin(vyaw)
        # 两侧各放眼球与瞳孔 / eyeball and pupil on each side
        for s in (-1.0, 1.0):
            hy = p["y"] - 0.021
            ex = p["x"] + fx * 0.132 + rx * 0.066 * s
            ez = p["z"] + fz * 0.132 + rz * 0.066 * s
            batch.add(self.tpl_sphere_low,
                      mathx.translation(ex, hy + 0.062, ez)
                      @ mathx.scale(0.037), scale=(0.98, 0.98, 0.95))
            batch.add(self.tpl_sphere_low,
                      mathx.translation(ex + fx * 0.021, hy + 0.065,
                                        ez + fz * 0.021)
                      @ mathx.scale(0.0185), scale=(0.06, 0.07, 0.09))

        # 未拾取的苹果：贴地影子加本体 / uncollected apples: contact shadow plus fruit
        for a in self.apples:
            if a["collected"]:
                continue
            ax, ay, az = self.apple_position(a)
            batch.add(self.tpl_shadow, mathx.translation(ax, 0.008, az)
                      @ mathx.scale(0.13, 1.0, 0.13))
            batch.add(self.tpl_apple[a["kind"] == "gold"],
                      mathx.translation(ax, ay, az))

        # 乌鸦朝向目标格，双翅按正弦扇动 / crows yaw toward the target, wings flap sinusoidally
        for bird in self.birds:
            bx, by, bz = self.bird_position(bird)
            dx = bird["target"][0] + 0.5 - bx
            dz = bird["target"][1] + 0.5 - bz
            yaw = math.atan2(dx, dz)
            flap = 0.38 * math.sin(t * 12.0 + bird["phase"])
            batch.add(self.tpl_shadow, mathx.translation(bx, 0.010, bz)
                      @ mathx.scale(0.14, 1.0, 0.14))
            base = mathx.translation(bx, by, bz) @ mathx.rotation_y(yaw)
            batch.add(self.tpl_bird_body, base)
            for s in (-1.0, 1.0):
                wing = (base
                        @ mathx.translation(s * 0.155, 0.03, -0.012)
                        @ mathx.rotation_z(-flap * s)
                        @ mathx.scale(0.20, 0.085, 0.125))
                batch.add(self.tpl_wing, wing)

        return batch.build()
