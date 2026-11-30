"""View: connect game state, software renderer, scaling and the Pygame HUD.

Used both by the interactive main loop and by the screenshot tour.
"""
# 视图依赖：NumPy、pygame 与各子模块 / view deps: NumPy, pygame, submodules
from __future__ import annotations

import math
import time

import numpy as np
import pygame

import config
# 子模块：相机、渲染器、纹理与 HUD / submodules: camera, renderer, textures, HUD
from camera import Camera, MODE_FPS
from renderer import Renderer
from textures import make_all, TEX_IDS
from ui import Hud


# 依据窗口与目标高度算出内部渲染分辨率 / derive internal render size
def buffer_size(win_w, win_h, target_h):
    target_h = int(min(1600, max(160, int(target_h))))  # 限制高度范围 / clamp height
    target_w = int(round(win_w * target_h / max(1, win_h)))  # 按宽高比换算 / width from aspect
    target_w = int(min(2200, max(160, target_w)))
    return target_w, target_h


# 视图层：相机、渲染器、缩放与 HUD / view layer: camera, renderer, scaling, HUD
class View:
    # 建立窗口、纹理、相机与渲染器 / build window, textures, camera, renderer
    def __init__(self, game, window=(config.WINDOW_W, config.WINDOW_H),
                 quality=config.DEFAULT_QUALITY, caption=config.WINDOW_TITLE):
        pygame.display.set_caption(caption)
        # 窗口与内部渲染缓冲 / window and internal render buffer
        self.window = pygame.display.set_mode(window, pygame.RESIZABLE)
        self.textures = make_all()
        self.tex_ids = dict(TEX_IDS)
        # 游戏状态与相机 / game state and camera
        self.game = game
        self.quality = int(quality)
        self.camera = Camera()
        self.camera.target = game.camera_focus()
        self.hud = Hud(game)
        # 平滑缩放与显示开关 / smoothing and display flags
        self.smooth = True
        self.particles_on = True
        self.pixel_scale = 1.0
        # 按当前画质建立渲染器 / create the renderer for current quality
        rw, rh = buffer_size(*self.window.get_size(),
                             config.QUALITY_PRESETS[self.quality][1])
        self.renderer = Renderer(rw, rh, self.textures, self.tex_ids)
        # 帧耗时历史与自适应画质 / frame time history and auto quality
        self.fps_hist = []
        self.last_frame_ms = 0.0
        self.auto_quality = True

    # ------------------------------------------------------------------ 初始化 / setup
    # 切换画质档位并重建缓冲 / switch quality preset and resize buffers
    def set_quality(self, idx):
        self.quality = max(0, min(len(config.QUALITY_PRESETS) - 1, int(idx)))
        self._resize_buffers()

    @property
    # 当前画质名称 / current quality label
    def quality_label(self):
        return config.QUALITY_PRESETS[self.quality][0]

    # 按窗口大小重建渲染缓冲 / rebuild render buffers for the window
    def _resize_buffers(self):
        w, h = self.window.get_size()
        rw, rh = buffer_size(w, h, config.QUALITY_PRESETS[self.quality][1])
        self.renderer.resize(rw, rh)

    # 响应窗口缩放 / react to window resize
    def resize(self, w, h):
        self.window = pygame.display.set_mode((max(480, w), max(320, h)),
                                              pygame.RESIZABLE)
        self._resize_buffers()

    # 切换透视与正交投影 / toggle perspective and orthographic projection
    def toggle_projection(self):
        self.camera.toggle_projection()

    # ------------------------------------------------------------------ 帧渲染 / frame
    # 渲染一帧：相机、场景、缩放与 HUD / render one frame: camera, scene, scale, HUD
    def frame(self, dt, extra=None):
        t0 = time.perf_counter()
        g = self.game
        cam = self.camera
        cam.update(g.camera_focus(), dt, g.maze.box_min, g.maze.box_max)

        r = self.renderer
        # 渲染 3D 场景到离屏缓冲 / render 3D scene into the offscreen buffer
        r.begin(cam, dt)
        r.draw_static(g.static)
        r.draw_dynamic(g.dynamic_geometry())
        cbuf = r.end()
        if r.depth_view:
            cbuf = r.make_depth_image()

        # 缓冲转成 pygame 表面并缩放到窗口 / convert buffer to surface and scale
        rw, rh = r.w, r.h
        win_w, win_h = self.window.get_size()
        rgb = np.ascontiguousarray(cbuf, dtype=np.uint8)
        frame = pygame.image.frombuffer(rgb.tobytes(), (rw, rh), "RGB")
        if (rw, rh) != (win_w, win_h):
            frame = (pygame.transform.smoothscale(frame, (win_w, win_h))
                     if self.smooth else pygame.transform.scale(frame, (win_w, win_h)))
        self.window.blit(frame, (0, 0))

        # 叠加雾、光照、线框与粒子 / overlay fog, lighting, wireframe, particles
        if r.fog and not r.depth_view:
            self._draw_fog(rw, rh, win_w / rw, win_h / rh)
        if getattr(r, "_flat_keys", None):
            for k in r._flat_keys:
                self.window.blit(r._surf(k), (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        if r.wireframe:
            self._draw_wireframe(win_w, win_h, rw, rh)
        if self.particles_on:
            self._draw_particles(win_w, win_h, rw, rh)

        # 记录帧耗时并自适应调整画质 / measure frame time, adapt quality
        self.last_frame_ms = (time.perf_counter() - t0) * 1000.0
        # 保留最近 40 帧求平均 / keep the last 40 frames for an average
        self.fps_hist.append(self.last_frame_ms)
        if len(self.fps_hist) > 40:
            self.fps_hist.pop(0)
        # 平均帧时长换算 FPS / average frame time to FPS
        avg = sum(self.fps_hist) / len(self.fps_hist)
        fps = 1000.0 / avg if avg > 0 else 0.0

        if self.auto_quality and len(self.fps_hist) >= 40:
            if avg > 36.0:
                if self.quality > 0:
                    self.set_quality(self.quality - 1)
                else:
                    self.renderer.bilinear = False
                self.fps_hist.clear()
            elif avg < 18.0 and self.quality < config.DEFAULT_QUALITY:
                self.set_quality(self.quality + 1)
                self.fps_hist.clear()

        # 汇总 HUD 信息并交给 UI / gather HUD info and hand it to UI
        info = {
            "fps": int(round(fps)),
            "ms": r.stats["ms"],
            "tris": r.stats["tris"],
            "rw": rw, "rh": rh,
            "perspective": cam.perspective,
            "camera_mode": cam.mode,
            "quality": self.quality_label,
            "fog": r.fog,
            "bilinear": r.bilinear,
            "wireframe": r.wireframe,
            "depth_view": r.depth_view,
            # 第一人称标记与自动画质 / first-person flag and auto quality
            "first_person": cam.mode == MODE_FPS,
            "auto": self.auto_quality,
            "frame_ms": self.last_frame_ms,
        }
        # 合并外部附加字段再绘制 / merge extra fields before drawing
        if extra:
            info.update(extra)
        self.hud.draw(self.window, g, info)
        return self.window

    # ------------------------------------------------------------------ 叠加层 / overlays
    # 世界坐标投影到像素坐标加深度 / project world point to pixel and depth
    def _project(self, world, rw, rh):
        cam = self.camera
        m = cam.view
        v = np.array([world[0], world[1], world[2], 1.0])
        c = m @ v  # 视图变换 / view transform
        if c[2] <= cam.near:  # 近裁剪 / near clip
            return None
        kind, k, cx, cy = cam.projection_params(rw, rh)
        if kind == "persp":
            return (cx + k * c[0] / c[2], cy - k * c[1] / c[2], c[2])
        return (cx + k * c[0], cy - k * c[1], c[2])

    # 粒子投影到屏幕并做 Z-buffer 遮挡 / project particles with Z-buffer test
    def _draw_particles(self, win_w, win_h, rw, rh):
        g = self.game
        r = self.renderer
        if not g.particles.items:
            return
        sx = win_w / rw
        sy = win_h / rh
        zb = r.zbuf  # 深度缓冲 / depth buffer
        kind, k, cx, cy = self.camera.projection_params(rw, rh)
        for p in g.particles.items:
            proj = self._project(p["pos"], rw, rh)
            if proj is None:
                continue
            px, py, z = proj
            if not (0 <= px < rw and 0 <= py < rh):
                continue
            if z >= zb[int(py), int(px)] + 0.02:
                continue
            # 随寿命淡出 / fade with remaining life
            alpha = max(0.0, min(1.0, p["life"] / p["max_life"]))
            if kind == "persp":
                radius = p["size"] * (k / z) / 22.0
            else:
                radius = p["size"] * (k / 45.0) * 0.6
            radius = max(1, min(10, radius))
            col = tuple(int(c * (0.35 + 0.65 * alpha)) for c in p["colour"])
            ix, iy = int(px * sx), int(py * sy)
            ir = int(radius * sx)
            # 仅大颗庆祝火花带柔光晕 / Only big celebration sparks get a soft halo; the walking dust
            # 行走尘土保持清晰小点 / stays a crisp, small dot so it never washes out the view.
            if p["size"] >= 1.5 and ir >= 3:
                glow = pygame.Surface((ir * 3, ir * 3), pygame.SRCALPHA)
                pygame.draw.circle(glow, (*col, 46), (ir * 3 // 2, ir * 3 // 2),
                                   ir * 2)
                self.window.blit(glow, (ix - ir * 3 // 2, iy - ir * 3 // 2),
                                 special_flags=pygame.BLEND_RGBA_ADD)
            # 画实心小点 / draw the solid dot
            pygame.draw.circle(self.window, col, (ix, iy), max(1, ir))

    # 把雾层平滑放大后叠加 / upscale and blit the fog layer
    def _draw_fog(self, rw, rh, sx, sy):
        fc = getattr(self.renderer, "_fog_layer", None)
        if fc is None:
            return
        surf = pygame.transform.smoothscale(fc, (int(rw * sx), int(rh * sy)))
        self.window.blit(surf, (0, 0))

    # 把线框按窗口比例放大绘制 / draw wireframe scaled to the window
    def _draw_wireframe(self, win_w, win_h, rw, rh):
        r = self.renderer
        sx = win_w / rw
        sy = win_h / rh
        for (a, b, c, shade) in r.lines:
            col = (int(90 + 165 * shade), int(160 + 90 * shade), int(110 + 120 * shade))
            pts = [(a[0] * sx, a[1] * sy), (b[0] * sx, b[1] * sy), (c[0] * sx, c[1] * sy)]
            pygame.draw.polygon(self.window, col, pts, 1)

    # 把当前窗口存成图片 / save the current window to an image
    def save_screenshot(self, path):
        pygame.image.save(self.window, path)
        return path
