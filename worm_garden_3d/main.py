"""Worm's Garden Adventure 3D - entry point.

Run:  python main.py
"""
from __future__ import annotations

# 导入标准库、第三方与项目模块 / imports: stdlib, third party, project
import argparse
import math
import os
import random
import sys
import time

import numpy as np
import pygame

import config
from game import Game
from view import View
from camera import MODES

HELP_TEXT = "W/S forward/back | A/D left/right | mouse look | wheel zoom | space jump | P projection"

HALF_PI = math.pi * 0.5
JUMP_BUFFER = 0.12          # 跳跃输入记忆时长 / seconds a jump press is remembered
MAX_CATCHUP_STEPS = 5       # 每帧最多固定更新步数 / fixed update steps per rendered frame


# 判断按键集合中是否有任一键 / true if any of the given keys is held
def held(keys, *codes):
    """True if any of `codes` is in `keys`.

    Resolved through the set itself instead of ``code in keys`` so that a
    key tester (stub) can be handed in place of the real key set.
    """
    return any(keys.__contains__(c) for c in codes)


# 查询系统判定为按下的键 / ask the OS which keys are physically down
def physical_down(*codes):
    """True if the OS reports one of `codes` as physically held right now.

    Used only as a tie-breaker when the logical key set holds both directions
    at once (one of them a phantom from a missed KEYUP).
    """
    try:
        pressed = pygame.key.get_pressed()
    except (pygame.error, AttributeError):
        return False
    try:
        return any(pressed[c] for c in codes)
    except (IndexError, TypeError, KeyError):
        return False


# 应用外壳：窗口、输入、主循环与截图 / app shell: window, input, loop
class App:
    # 初始化 pygame、游戏、视图与输入状态 / set up pygame, game, view and input
    def __init__(self, args):
        if args.headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        # 无头模式使用 dummy 视频驱动 / headless uses the dummy video driver
        pygame.init()
        pygame.display.set_caption(config.WINDOW_TITLE)
        self.args = args
        # 核心对象：游戏状态、视图与时钟 / core objects: game, view and clock
        self.game = Game(seed=args.seed)
        self.view = View(self.game, quality=args.quality)
        self.view.auto_quality = not args.no_auto
        self.clock = pygame.time.Clock()
        self.running = True
        # 跳跃缓冲与鼠标捕获标志 / jump buffer and mouse capture flags
        self.jump_requested = False
        self.jump_grace = 0.0
        self.keys_down = set()
        self.mouse_captured = False
        self.capture_mouse(True)
        self.mouse_wanted = True
        self.shots = 0
        # 每帧移动向量与帧耗时统计 / per-frame move vector and frame stats
        self.move_dir = np.zeros(2, dtype=np.float64)
        self.frame_times = []
        self.stats = {"min_fps": 999, "frames": 0, "sum_ms": 0.0, "max_ms": 0.0}

    # ------------------------------------------------------------------ 输入 / input
    # 开关相对鼠标模式并抓住指针 / toggle relative mouse mode and grab
    def capture_mouse(self, on):
        self.mouse_captured = bool(on)
        try:
            pygame.mouse.set_relative_mode(self.mouse_captured)
        except Exception:
            pass
        # 相对模式隐藏并回中指针，显式抓取事件 / Relative mode hides/re-centres the pointer; an explicit event grab
        # 在 Windows 上也限制在游戏窗口内 / keeps it confined to the game window on Windows as well.
        pygame.event.set_grab(self.mouse_captured)
        pygame.mouse.set_visible(not self.mouse_captured)

    # 分发 pygame 事件到输入与视图 / dispatch pygame events to input and view
    def handle_event(self, e):
        if e.type == pygame.QUIT:
            self.running = False
        elif e.type == pygame.KEYDOWN:
            # 重复按键重新登记：若曾漏掉 KEYUP（窗口 / Repeats re-add the key: if a KEYUP was ever missed (window
            # 切换焦点、Alt-Tab 等）下次按下即恢复 / focus change, Alt-Tab, ...) the next press recovers the state.
            self.keys_down.add(e.key)
            if not getattr(e, "repeat", False):
                self.handle_key(e)
        elif e.type == pygame.KEYUP:
            self.keys_down.discard(e.key)
        elif e.type in (getattr(pygame, "WINDOWFOCUSLOST", -1),
                        getattr(pygame, "WINDOWFOCUSGAINED", -2)):
            # 同时重置边沿触发输入；否则失焦时的抬起事件 / Reset edge-triggered input too; otherwise a key-up delivered
            # 会留下幽灵按键，抵消仍按下的反向键 / while unfocused leaves a phantom "held" key that cancels the
            # 使虫子卡在原地 / still held opposite key and the worm freezes in place.
            self.keys_down.clear()
            if self.mouse_captured and not self.mouse_wanted:
                self.capture_mouse(False)
        elif e.type == pygame.VIDEORESIZE:
            self.view.resize(e.w, e.h)
        elif e.type == pygame.MOUSEMOTION:
            if self.mouse_captured:
                self.view.camera.look(e.rel[0], e.rel[1])  # 相对移动转视角 / relative mouse look
        elif e.type == pygame.MOUSEWHEEL:
            self.view.camera.zoom_by(e.y)
        elif e.type == pygame.MOUSEBUTTONDOWN:
            if e.button == 1:
                self.spawn_firework_at_mouse(e.pos)

    # 处理一次性按键动作 / handle one-shot key actions
    def handle_key(self, e):
        k = e.key
        cam = self.view.camera
        r = self.view.renderer
        # Esc 先关帮助层再退出 / Esc closes help first, then quits
        if k == pygame.K_ESCAPE:
            if self.view.hud.help_on:
                self.view.hud.help_on = False
            else:
                self.running = False
        elif k == pygame.K_h:
            self.view.hud.help_on = not self.view.hud.help_on
        elif k == pygame.K_TAB:
            self.view.hud.minimap_on = not self.view.hud.minimap_on
        elif k == pygame.K_p:
            cam.toggle_projection()
        # 相机模式与渲染开关 / camera modes and render toggles
        elif k in (pygame.K_1, pygame.K_2, pygame.K_3):
            cam.set_mode(MODES[(k - pygame.K_1)])
        elif k == pygame.K_t:
            r.bilinear = not r.bilinear
        elif k == pygame.K_f:
            r.fog = not r.fog
        elif k == pygame.K_F1:
            r.wireframe = not r.wireframe
        elif k == pygame.K_F3:
            r.depth_view = not r.depth_view
        # 画质轮换、截图与重开 / cycle quality, screenshot and restart
        elif k == pygame.K_F5:
            self.view.set_quality((self.view.quality + 1) % len(config.QUALITY_PRESETS))
        elif k == pygame.K_F2:
            self.take_screenshot()
        elif k == pygame.K_r:
            self.game.restart_run()
        elif k == pygame.K_m:
            self.capture_mouse(not self.mouse_captured)
            self.mouse_wanted = self.mouse_captured
        # 记下跳跃请求并开始缓冲 / record jump request, start buffer
        elif k == pygame.K_SPACE:
            self.jump_requested = True
            self.jump_grace = JUMP_BUFFER
        elif k == pygame.K_F8:
            self.view.auto_quality = not self.view.auto_quality

    # 保存带时间戳的截图并提示 / save timestamped screenshot and notify
    def take_screenshot(self):
        os.makedirs(self.args.shot_dir, exist_ok=True)
        name = time.strftime("shot_%Y%m%d_%H%M%S") + "_%02d.png" % self.shots
        self.shots += 1
        path = os.path.join(self.args.shot_dir, name)
        self.view.save_screenshot(path)
        self.game.message = "Screenshot saved: " + name
        self.game.message_timer = 2.5
        print("[screenshot]", path)

    # 鼠标点击射线落地处放烟花 / spawn fireworks where the mouse ray hits
    def spawn_firework_at_mouse(self, pos):
        cam = self.view.camera
        w, h = self.view.window.get_size()
        origin, direction = cam.screen_ray(pos[0], pos[1], w, h)
        if abs(direction[1]) < 1e-5:
            return
        t = -origin[1] / direction[1]  # 射线与地面求交 / ray/ground intersection
        if t <= 0 or t > 60:
            return
        p = origin + direction * t
        self.game.particles.firework((p[0], 1.1, p[2]), self.game.rng)
        print("[firework] at", np.round(p, 2))

    # ------------------------------------------------------------------ 更新 / update
    # 读取单个轴的按键并消解冲突 / read one axis and resolve conflicts
    def _key_axis(self, positive_codes, negative_codes):
        """Read one movement axis and recover from a stale key-up event."""
        positive = held(self.keys_down, *positive_codes)
        negative = held(self.keys_down, *negative_codes)
        if positive != negative:
            return 1.0 if positive else -1.0
        if not positive:
            return 0.0
        # 若两方向都被判定按下，询问 Windows 实际状态 / If both directions appear held, ask Windows which is physically
        # 避免漏掉的抬起事件反转或取消移动 / down so a missed key-up cannot reverse or cancel movement.
        positive = physical_down(*positive_codes)
        negative = physical_down(*negative_codes)
        if positive == negative:
            return 0.0
        return 1.0 if positive else -1.0

    # 按相机朝向生成地面移动向量 / ground move vector relative to camera
    def _movement_direction(self):
        """Build horizontal movement relative to the camera's current view."""
        forward = self._key_axis((pygame.K_w, pygame.K_UP),
                                 (pygame.K_s, pygame.K_DOWN))
        sideways = self._key_axis((pygame.K_d, pygame.K_RIGHT),
                                  (pygame.K_a, pygame.K_LEFT))
        camera = self.view.camera
        view_forward = camera.forward_direction_ground()
        view_right = camera.right_direction_ground()
        return (float(view_forward[0] * forward + view_right[0] * sideways),
                float(view_forward[2] * forward + view_right[2] * sideways))

    # 推进一帧游戏逻辑与跳跃缓冲 / advance one frame of game logic
    def update(self, dt):
        # 相机决定地面移动基向量；碰撞只改位置 / The camera sets the ground-plane movement basis; collision only
        # 绝不改变相机朝向或按键状态 / changes position, never the camera heading or the held keys.
        self.move_dir = self._movement_direction()
        jump = self.jump_requested or self.jump_grace > 0.0
        self.jump_requested = False
        self.game.update(dt, self.move_dir, jump)

        if not self.game.player["grounded"]:
            # 仅真正离地的跳跃才消耗缓冲 / Only a jump that actually left the ground consumes the buffer.
            self.jump_grace = 0.0
        elif self.jump_grace > 0.0:
            self.jump_grace = max(0.0, self.jump_grace - dt)

        if getattr(self.game, "camera_focus_snap", False):
            self.view.camera.target = self.game.camera_focus()
            self.game.camera_focus_snap = False

    # 主循环：固定步长更新后渲染 / main loop: fixed-step update, then render
    def run(self):
        last = time.perf_counter()
        accumulator = 0.0
        fixed_dt = 1.0 / 60.0  # 固定 60 Hz 物理步长 / fixed 60 Hz physics step
        while self.running:
            for e in pygame.event.get():
                self.handle_event(e)
            dt = min(0.25, max(0.0005, time.perf_counter() - last))
            last = time.perf_counter()
            accumulator += dt
            steps = 0
            while accumulator >= fixed_dt:
                self.update(fixed_dt)
                accumulator -= fixed_dt
                steps += 1
                if steps >= MAX_CATCHUP_STEPS:
                    # 慢帧或窗口卡顿不得让虫子穿墙快进 / A slow frame (or a stalled window) must not fast-forward
                    # 直接丢弃积压步数 / the worm through a wall; drop the backlog instead.
                    accumulator = 0.0
                    break
            self.view.frame(dt)
            pygame.display.flip()
            self.clock.tick(config.TARGET_FPS)
            self.stats["frames"] += 1
        pygame.quit()


# 解析命令行参数 / parse command-line arguments
def parse_args():
    p = argparse.ArgumentParser(description="Worm's Garden Adventure 3D")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--quality", type=int, default=config.DEFAULT_QUALITY)
    p.add_argument("--no-auto", action="store_true", help="disable adaptive quality")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--shot-dir", default="screenshots")
    p.add_argument("--frames", type=int, default=0, help="run N frames then exit (testing)")
    p.add_argument("--shot", default="", help="save a screenshot after N frames")
    return p.parse_args()


# 入口：普通主循环或限定帧数模式 / entry: normal loop or frame-limited mode
def main():
    args = parse_args()
    app = App(args)
    # --frames 模式：跑固定帧数后退出 / --frames mode: run N frames then quit
    # 限帧模式：逐帧处理事件并渲染 / frame-limited mode: pump events, update, draw
    if args.frames:
        last = time.perf_counter()
        for i in range(args.frames):
            for e in pygame.event.get():
                app.handle_event(e)
            now = time.perf_counter()
            dt = min(0.05, max(0.0005, now - last))
            last = now
            app.update(dt)
            app.view.frame(dt)
            pygame.display.flip()
        ms = app.view.last_frame_ms
        print("frames", args.frames, "last frame ms %.1f" % ms,
              "render ms %.1f" % app.view.renderer.stats["ms"],
              "tris", app.view.renderer.stats["tris"],
              "fps %.1f" % (1000.0 / max(0.001, ms)))
        if args.shot:
            os.makedirs(os.path.dirname(args.shot) or ".", exist_ok=True)
            app.view.save_screenshot(args.shot)
            print("saved", args.shot)
        pygame.quit()
        return
    app.run()


if __name__ == "__main__":
    main()
