"""Worm's Garden Adventure 3D - entry point.

Run:  python main.py
"""
from __future__ import annotations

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
JUMP_BUFFER = 0.12          # seconds a jump press is remembered
MAX_CATCHUP_STEPS = 5       # fixed update steps per rendered frame


def held(keys, *codes):
    """True if any of `codes` is in `keys`.

    Resolved through the set itself instead of ``code in keys`` so that a
    key tester (stub) can be handed in place of the real key set.
    """
    return any(keys.__contains__(c) for c in codes)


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


class App:
    def __init__(self, args):
        if args.headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        pygame.display.set_caption(config.WINDOW_TITLE)
        self.args = args
        self.game = Game(seed=args.seed)
        self.view = View(self.game, quality=args.quality)
        self.view.auto_quality = not args.no_auto
        self.clock = pygame.time.Clock()
        self.running = True
        self.jump_requested = False
        self.jump_grace = 0.0
        self.keys_down = set()
        self.mouse_captured = False
        self.capture_mouse(True)
        self.mouse_wanted = True
        self.shots = 0
        self.move_dir = np.zeros(2, dtype=np.float64)
        self.frame_times = []
        self.stats = {"min_fps": 999, "frames": 0, "sum_ms": 0.0, "max_ms": 0.0}

    # ------------------------------------------------------------------ input
    def capture_mouse(self, on):
        self.mouse_captured = bool(on)
        try:
            pygame.mouse.set_relative_mode(self.mouse_captured)
        except Exception:
            pass
        # Relative mode hides/re-centres the pointer; an explicit event grab
        # keeps it confined to the game window on Windows as well.
        pygame.event.set_grab(self.mouse_captured)
        pygame.mouse.set_visible(not self.mouse_captured)

    def handle_event(self, e):
        if e.type == pygame.QUIT:
            self.running = False
        elif e.type == pygame.KEYDOWN:
            # Repeats re-add the key: if a KEYUP was ever missed (window
            # focus change, Alt-Tab, ...) the next press recovers the state.
            self.keys_down.add(e.key)
            if not getattr(e, "repeat", False):
                self.handle_key(e)
        elif e.type == pygame.KEYUP:
            self.keys_down.discard(e.key)
        elif e.type in (getattr(pygame, "WINDOWFOCUSLOST", -1),
                        getattr(pygame, "WINDOWFOCUSGAINED", -2)):
            # Reset edge-triggered input too; otherwise a key-up delivered
            # while unfocused leaves a phantom "held" key that cancels the
            # still held opposite key and the worm freezes in place.
            self.keys_down.clear()
            if self.mouse_captured and not self.mouse_wanted:
                self.capture_mouse(False)
        elif e.type == pygame.VIDEORESIZE:
            self.view.resize(e.w, e.h)
        elif e.type == pygame.MOUSEMOTION:
            if self.mouse_captured:
                self.view.camera.look(e.rel[0], e.rel[1])
        elif e.type == pygame.MOUSEWHEEL:
            self.view.camera.zoom_by(e.y)
        elif e.type == pygame.MOUSEBUTTONDOWN:
            if e.button == 1:
                self.spawn_firework_at_mouse(e.pos)

    def handle_key(self, e):
        k = e.key
        cam = self.view.camera
        r = self.view.renderer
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
        elif k == pygame.K_F5:
            self.view.set_quality((self.view.quality + 1) % len(config.QUALITY_PRESETS))
        elif k == pygame.K_F2:
            self.take_screenshot()
        elif k == pygame.K_r:
            self.game.restart_run()
        elif k == pygame.K_m:
            self.capture_mouse(not self.mouse_captured)
            self.mouse_wanted = self.mouse_captured
        elif k == pygame.K_SPACE:
            self.jump_requested = True
            self.jump_grace = JUMP_BUFFER
        elif k == pygame.K_F8:
            self.view.auto_quality = not self.view.auto_quality

    def take_screenshot(self):
        os.makedirs(self.args.shot_dir, exist_ok=True)
        name = time.strftime("shot_%Y%m%d_%H%M%S") + "_%02d.png" % self.shots
        self.shots += 1
        path = os.path.join(self.args.shot_dir, name)
        self.view.save_screenshot(path)
        self.game.message = "Screenshot saved: " + name
        self.game.message_timer = 2.5
        print("[screenshot]", path)

    def spawn_firework_at_mouse(self, pos):
        cam = self.view.camera
        w, h = self.view.window.get_size()
        origin, direction = cam.screen_ray(pos[0], pos[1], w, h)
        if abs(direction[1]) < 1e-5:
            return
        t = -origin[1] / direction[1]
        if t <= 0 or t > 60:
            return
        p = origin + direction * t
        self.game.particles.firework((p[0], 1.1, p[2]), self.game.rng)
        print("[firework] at", np.round(p, 2))

    # ------------------------------------------------------------------ update
    def _key_axis(self, positive_codes, negative_codes):
        """Read one movement axis and recover from a stale key-up event."""
        positive = held(self.keys_down, *positive_codes)
        negative = held(self.keys_down, *negative_codes)
        if positive != negative:
            return 1.0 if positive else -1.0
        if not positive:
            return 0.0
        # If both directions appear held, ask Windows which is physically
        # down so a missed key-up cannot reverse or cancel movement.
        positive = physical_down(*positive_codes)
        negative = physical_down(*negative_codes)
        if positive == negative:
            return 0.0
        return 1.0 if positive else -1.0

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

    def update(self, dt):
        # The camera sets the ground-plane movement basis; collision only
        # changes position, never the camera heading or the held keys.
        self.move_dir = self._movement_direction()
        jump = self.jump_requested or self.jump_grace > 0.0
        self.jump_requested = False
        self.game.update(dt, self.move_dir, jump)

        if not self.game.player["grounded"]:
            # Only a jump that actually left the ground consumes the buffer.
            self.jump_grace = 0.0
        elif self.jump_grace > 0.0:
            self.jump_grace = max(0.0, self.jump_grace - dt)

        if getattr(self.game, "camera_focus_snap", False):
            self.view.camera.target = self.game.camera_focus()
            self.game.camera_focus_snap = False

    def run(self):
        last = time.perf_counter()
        accumulator = 0.0
        fixed_dt = 1.0 / 60.0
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
                    # A slow frame (or a stalled window) must not fast-forward
                    # the worm through a wall; drop the backlog instead.
                    accumulator = 0.0
                    break
            self.view.frame(dt)
            pygame.display.flip()
            self.clock.tick(config.TARGET_FPS)
            self.stats["frames"] += 1
        pygame.quit()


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


def main():
    args = parse_args()
    app = App(args)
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
