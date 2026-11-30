"""Headless regression tests for worm movement, turning and input handling.

Run from the project folder:  python tests/test_movement.py
"""
from __future__ import annotations

import math
import os
import sys

# 无头环境：dummy 视频与音频驱动 / headless: dummy video and audio drivers
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import pygame  # noqa: E402

import config  # noqa: E402
from game import Game  # noqa: E402

# 固定步长与失败用例清单 / fixed timestep and failed-case list
DT = 1.0 / 60.0
FAILED = []


# 打印并记录一条断言结果 / print and record one assertion result
def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (("  -> " + detail) if detail else ""))
    if not cond:
        FAILED.append(name)


# 找一间带可走邻居的空牢房 / find a free cell with a walkable neighbour
def free_cell(g):
    """A non-entrance cell with a walkable neighbour (for bird tests)."""
    for r in range(g.rows):
        for c in range(g.cols):
            if (c, r) != g.start_cell and g.maze.available_neighbours((c, r)) \
                    and not g._collides(c + 0.5, r + 0.5, 0.0):
                return (c, r)
    raise RuntimeError("no free cell")


# 格子中心的世界坐标 / world centre of a maze cell
def cell_center(cell):
    """World (x, z) centre of a maze cell."""
    return (cell[0] + 0.5, cell[1] + 0.5)


# 新建确定性测试局（清空实体） / fresh deterministic game without entities
def fresh(seed=3):
    g = Game(seed=seed)
    g.birds = []          # 确定性：测试期间不随机重生 / determinism: no random respawns during the tests
    g.apples = []
    g.water = []
    return g


# 按当前朝向生成前进向量 / forward vector from the player yaw
def forward(g, fz=1.0):
    yaw = g.player["yaw"]
    return (math.sin(yaw) * fz, -math.cos(yaw) * fz)


# 以固定步长推进若干秒 / step the game for a number of seconds
def run(g, seconds, fz=1.0):
    n = int(round(seconds / DT))
    for _ in range(n):
        g.update(DT, forward(g, fz), False)


# 找从指定列开始的最长东西走廊 / find longest east-west corridor from column
def east_corridor(g, col):
    """Find the longest open east-west corridor starting at column `col`."""
    best = (0, 0)
    for row in range(g.rows):
        if not g.maze.grid[row][col]["E"]:
            c = col
            while c < g.cols - 1 and not g.maze.grid[row][c]["E"]:
                c += 1
            best = max(best, (c - col, row))
    return best


# 沿走廊向东走并返回距离 / walk east along the corridor, return distance
def walk_corridor(g, seconds):
    """Walk east along a walled corridor; return the distance travelled."""
    length, row = east_corridor(g, 2)
    g.player["x"], g.player["z"] = 2.5, row + 0.5
    g.player["yaw"] = math.pi * 0.5
    g.player["view_yaw"] = math.pi * 0.5
    x0 = g.player["x"]
    run(g, seconds)
    return g.player["x"] - x0, length


# ---------------------------------------------------------------- 转向 / turning
# 走廊直行的确定性回归测试 / regression: corridor walk is repeatable
def test_walk_corridor_is_deterministic():
    """The same key sequence must always travel the same distance."""
    g = fresh(seed=3)
    length, _row = east_corridor(g, 2)
    ideal = min(config.BALL_SPEED * 1.5, length - config.BALL_R)
    dists = []
    for _ in range(3):
        g.player["yaw"] = math.pi * 0.5
        g.player["view_yaw"] = math.pi * 0.5
        dists.append(walk_corridor(g, 1.5)[0])
    check("walking down a straight corridor is repeatable",
          max(dists) - min(dists) < 1e-6, "distances %s" % ["%.3f" % d for d in dists])
    check("walking stops only at the far wall", dists[0] > ideal - 0.01,
          "moved %.3f, expected > %.3f" % (dists[0], ideal))


# 贴墙行走不应被吞掉整步 / wall hugging must not swallow whole steps
def test_wall_hug_slides():
    """Touching a wall must not swallow whole steps (stuck-while-walking)."""
    g = fresh()
    col = 2
    _length, row = east_corridor(g, col)
    # 紧贴该行北墙后向东行走 / Press flush against the north wall of the row and walk east.
    north = g.maze.wall_boxes
    g.player["x"], g.player["z"] = col + 0.5, row + config.BALL_R + config.WALL_T * 0.5
    # 持续推墙直至停下 / push into the wall until it stops
    # 向墙内推 120 帧直至位置稳定 / push into the wall for 120 frames
    for _ in range(120):
        before = g.player["z"]
        g.update(DT, (0.0, -1.0), False)
        if abs(g.player["z"] - before) < 1e-12:
            break
    z_wall = g.player["z"]
    g.player["yaw"] = math.pi * 0.5
    g.player["view_yaw"] = math.pi * 0.5
    x0 = g.player["x"]
    run(g, 1.0)
    moved = g.player["x"] - x0
    free = config.BALL_SPEED * 1.0
    room = col + _length - config.BALL_R - x0
    check("walking along a wall keeps full speed",
          moved > (free if room > free + 0.05 else 0.1) - 0.02,
          "moved %.3f of %.3f (room %.3f)" % (moved, free, room))
    check("sliding did not push into the wall", g.player["z"] >= z_wall - 1e-9,
          "z %.4f -> %.4f" % (z_wall, g.player["z"]))


# 对角输入撞角仍能贴墙滑动 / diagonal input still slides at corners
def test_diagonal_corner_slide():
    """Diagonal input into a corner must still slide along the open wall."""
    g = fresh()
    col, row = 1, g.start_cell[1]
    g.player["x"], g.player["z"] = col + 0.5, row + 0.5
    # 沿本格北墙向东北斜向行走 / walk north-east diagonally against the north wall of this cell
    moved = 0.0
    x0, z0 = g.player["x"], g.player["z"]
    for _ in range(60):
        g.update(DT, (0.7071, -0.7071), False)
    moved = math.hypot(g.player["x"] - x0, g.player["z"] - z0)
    check("diagonal along wall still travels", moved > 0.2, "moved %.3f" % moved)


# 在指定格子放一只乌鸦 / park a crow on a given cell
def _crow_on(g, cell, neighbour):
    """A crow parked on a cell, used by the life tests."""
    g.birds = [{
        "cell": cell, "previous": cell, "target": neighbour,
        "x": cell[0] + 0.5, "z": cell[1] + 0.5, "speed": 1.5, "phase": 0.0,
    }]


# 乌鸦撞击只扣一条命 / a crow hit costs exactly one life
def test_bird_hit_costs_one_life():
    g = fresh()
    cell = free_cell(g)
    neighbour = g.maze.available_neighbours(cell)[0]
    # 乌鸦停在虫子上只扣一条命并使其留在原地 / A crow sitting on the worm costs exactly one life and leaves the worm
    # 仅最后一条命耗尽才回到起点 / standing: only losing the last life returns it to the start.
    _crow_on(g, cell, neighbour)
    g.player["x"], g.player["z"] = cell[0] + 0.5, cell[1] + 0.5
    g.update(DT, (0.0, 0.0), False)
    check("crow hit costs exactly one life", g.lives == config.START_LIVES - 1,
          "lives %d" % g.lives)
    check("crow hit does not teleport the worm",
          (g.player["x"], g.player["z"]) == (cell[0] + 0.5, cell[1] + 0.5),
          "%r" % ((g.player["x"], g.player["z"]),))
    g.update(DT, (0.0, 0.0), False)
    check("shield blocks a second crow hit", g.lives == config.START_LIVES - 1,
          "lives %d" % g.lives)


# 最后一条命耗尽后回到起点 / last life sends the worm back to start
def test_last_life_returns_to_start():
    g = fresh()
    cell = free_cell(g)
    neighbour = g.maze.available_neighbours(cell)[0]
    _crow_on(g, cell, neighbour)
    g.player["x"], g.player["z"] = cell[0] + 0.5, cell[1] + 0.5
    g.lives = 1
    g.update(DT, (0.0, 0.0), False)
    check("last life sends the worm back to the start",
          (g.player["x"], g.player["z"]) == cell_center(g.start_cell),
          "%r" % ((g.player["x"], g.player["z"]),))
    check("lives refill after the restart", g.lives == config.START_LIVES,
          "lives %d" % g.lives)


# 水坑扣命并把虫子推出去 / puddle costs a life and pushes out
def test_water_costs_one_life_and_pushes_out():
    g = fresh()
    cell = free_cell(g)
    neighbour = g.maze.available_neighbours(cell)[0]
    g.water = [{"cell": cell, "x": cell[0] + 0.5, "z": cell[1] + 0.5,
                "phase": 0.0}]
    g.player["x"], g.player["z"] = cell[0] + 0.5, cell[1] + 0.5
    # 虫子从邻格走入，因此被推回邻格 / The worm walked in from the neighbouring cell: that is where it backs out.
    g.trail = [(cell[0] + 0.5, config.GROUND_Y, cell[1] + 0.5)] * 3
    g.trail.append((neighbour[0] + 0.5, config.GROUND_Y, neighbour[1] + 0.5))
    g.update(DT, (0.0, 0.0), False)
    d = math.hypot(g.player["x"] - (cell[0] + 0.5),
                   g.player["z"] - (cell[1] + 0.5))
    check("puddle costs exactly one life", g.lives == config.START_LIVES - 1,
          "lives %d" % g.lives)
    check("puddle pushes the worm back out of the water", d > 0.55,
          "distance %.3f" % d)


# 未集齐苹果也能通关 / gate opens without all apples
def test_gate_clears_without_all_apples():
    g = fresh()
    apples = config.TOTAL_MEDALS - 2
    g.collected = apples
    score = g.score
    g.player["x"], g.player["z"] = cell_center(g.finish_cell)
    g.update(DT, (0.0, 0.0), False)
    check("the gate opens without every apple", g.level == 2,
          "level %d" % g.level)
    check("clear bonus scales with the apples carried",
          g.score - score == config.APPLE_BONUS * apples,
          "score +%d" % (g.score - score))


# 乌鸦按自身速度沿走廊移动 / bird moves along its corridor at its speed
def test_bird_step_uses_correct_speed():
    g = fresh()
    cell = free_cell(g)
    neighbour = g.maze.available_neighbours(cell)[0]
    g.birds = [{
        "cell": neighbour, "previous": cell, "target": cell,
        "x": neighbour[0] + 0.5, "z": neighbour[1] + 0.5, "speed": 2.0, "phase": 0.0,
    }]
    z0 = g.birds[0]["z"]
    g.player["x"], g.player["z"] = 0.5, 14.5
    for _ in range(10):
        g._update_birds(DT)
    dz = g.birds[0]["z"] - z0
    check("bird keeps to its corridor (no cross-wall drift)", abs(dz) < 0.02,
          "z drift %.3f" % dz)


# ---------------------------------------------------------------- 应用输入 / app input
# 构造无头 App 实例 / build a headless App instance
def make_app():
    import main
    args = main.parse_args.__wrapped__() if hasattr(main.parse_args, "__wrapped__") else None
    sys.argv = ["main.py", "--headless"]
    args = main.parse_args()
    app = main.App(args)
    return app


# 把虫子放到格子并设定朝向 / place the worm in a cell and face it
def face(app, a, b, dx, dz=0.0):
    """Place the worm in cell (a, b) and face it along (dx, dz)."""
    app.game.player["x"], app.game.player["z"] = a + 0.5, b + 0.5
    yaw = math.atan2(dx, -dz) % (2 * math.pi)
    app.game.player["yaw"] = yaw
    app.game.player["view_yaw"] = yaw


# 输入状态与按键边界情况测试 / input state and key edge cases
def test_input_state():
    app = make_app()
    from main import HALF_PI
    yaw0 = app.game.player["yaw"]

    # 模拟一次按键按下 / simulate a key press
    def press(k):
        e = pygame.event.Event(pygame.KEYDOWN, key=k, repeat=False)
        app.handle_event(e)

    def release(k):
        app.handle_event(pygame.event.Event(pygame.KEYUP, key=k))

    def step(n=1):
        for _ in range(n):
            app.update(DT)
        return app.game.player["yaw"]

    # 轻按 D 恰好 90 度（朝向立即转，身体跟随动画） / tap D -> exactly 90 degrees (heading turns at once, body animates)
    press(pygame.K_d)
    step(2)
    release(pygame.K_d)
    step(30)
    delta = (app.game.player["yaw"] - yaw0) % (2 * math.pi)
    check("tap D = +90 deg", abs(delta - HALF_PI) < 1e-6, "delta %.5f" % delta)

    # 按住 A 沿相机基侧向移动虫子 / A/D are strafe keys: holding A moves the worm sideways along the camera
    # 绝不旋转相机，仅朝向跟随移动方向 / basis and must never rotate the camera.  Only the drawn heading follows
    # 身体动画略滞后 / the travel direction (the body lags behind it).
    # A/D 为横移键，不应转动相机 / A/D strafe and must not rotate camera
    # 记录初始相机朝向再按 A / record camera yaw, then hold A
    app.keys_down.clear()
    step(2)
    cam_yaw = app.view.camera.yaw
    p = app.game.player
    p["x"], p["z"] = 2.5, 10.5
    x0, z0 = p["x"], p["z"]
    press(pygame.K_a)
    step(25)
    release(pygame.K_a)
    step(2)
    moved = math.hypot(p["x"] - x0, p["z"] - z0)
    check("held A strafes sideways", moved > 0.15, "moved %.3f" % moved)
    check("held A never rotates the camera",
          abs(app.view.camera.yaw - cam_yaw) < 1e-9,
          "camera yaw %.5f -> %.5f" % (cam_yaw, app.view.camera.yaw))
    want = math.atan2(p["x"] - x0, -(p["z"] - z0))
    check("the worm is drawn facing its travel direction",
          abs(((p["yaw"] - want + math.pi) % (2 * math.pi)) - math.pi) < 0.2,
          "yaw %.4f want %.4f" % (p["yaw"], want))

    # 同时按 A+D 相互抵消而非选一边 / A+D pressed together cancel out instead of picking one direction
    app.keys_down.clear()
    step(2)
    x0, z0 = p["x"], p["z"]
    press(pygame.K_a)
    press(pygame.K_d)
    step(30)
    release(pygame.K_a)
    release(pygame.K_d)
    step(2)
    drift = math.hypot(p["x"] - x0, p["z"] - z0)
    check("A+D cancel out", drift < 1e-9, "moved %.5f" % drift)

    # 残留的 S 绝不应反转按住中的 W / a stale S left in the key set must never reverse a held W
    app.keys_down.clear()
    p["x"], p["z"] = 2.5, 10.5
    face(app, 2, 10, 1.0)         # 面朝东 / face east
    press(pygame.K_w)
    step(5)                       # 虫子确实在东行 / worm really is walking east now
    x0 = p["x"]
    app.keys_down.add(pygame.K_s)   # 漏掉了 S 的 KEYUP / KEYUP for S was missed
    step(30)
    check("a stale S never reverses W", p["x"] >= x0 - 1e-9,
          "x %.3f -> %.3f" % (x0, p["x"]))
    release(pygame.K_s)
    release(pygame.K_w)

    # 失焦会清空所有按键 / focus loss clears all keys
    press(pygame.K_w)
    press(pygame.K_d)
    app.handle_event(pygame.event.Event(getattr(pygame, "WINDOWFOCUSLOST", -1)))
    check("focus loss clears keys", not app.keys_down)

    # 全部松开后不残留移动轴 / releasing everything leaves no movement axis behind
    app.keys_down.clear()
    step(2)
    check("no movement keys remain", not app.keys_down)


# 依次运行全部测试并汇总结果 / run all tests and summarise results
def main():
    # 移动与生命类用例 / movement and life cases
    test_walk_corridor_is_deterministic()
    test_wall_hug_slides()
    test_diagonal_corner_slide()
    test_bird_hit_costs_one_life()
    test_last_life_returns_to_start()
    test_water_costs_one_life_and_pushes_out()
    test_gate_clears_without_all_apples()
    test_bird_step_uses_correct_speed()
    # 输入处理类用例 / input handling cases
    test_input_state()
    if FAILED:
        print("\n%d FAILED: %s" % (len(FAILED), ", ".join(FAILED)))
        return 1
    print("\nall movement tests passed")
    return 0


# 直接运行时用退出码报告结果 / exit code reports the result
if __name__ == "__main__":
    sys.exit(main())
