"""Orbit / follow camera with mouse look and both projections.

The camera never changes maze data.  It only builds a world -> camera matrix
and a projection.  Mouse movement changes yaw/pitch (view only); WASD moves
the worm (world only) -- the two input paths are kept completely separate.
"""
from __future__ import annotations

import math

import numpy as np

import config
from mathx import (camera_basis, ray_aabb_distance, view_matrix,
                   focal_pixels)

MODE_FOLLOW = "FOLLOW"
MODE_TOP = "TOP-DOWN"
MODE_FPS = "FIRST-PERSON"
MODES = (MODE_FOLLOW, MODE_TOP, MODE_FPS)

PRESET = {
    MODE_FOLLOW: dict(distance=2.5, pitch=0.46, height=0.30),
    MODE_TOP: dict(distance=10.5, pitch=1.12, height=0.25),
    MODE_FPS: dict(distance=0.02, pitch=0.12, height=0.14),
}


class Camera:
    def __init__(self):
        # Face east from the checkerboard start point, into the maze.
        self.yaw = math.pi * 0.5
        self.pitch = 0.50         # positive looks down
        self.distance = 2.5
        self.zoom = 1.0           # mouse-wheel factor
        self.mode = MODE_FOLLOW
        self.perspective = True
        self.fov_y = config.FOV_Y
        self.near = config.NEAR
        self.ortho_height = config.ORTHO_VIEW_HEIGHT
        self.target = np.array([0.5, 0.35, 7.5])
        self.eye = self.target + np.array([0.0, 3.0, 3.0])
        self.forward = np.array([0.0, 0.0, 1.0])
        self.right = np.array([1.0, 0.0, 0.0])
        self.up = np.array([0.0, 1.0, 0.0])
        self.view = np.eye(4)

    # --------------------------------------------------------------- input
    def look(self, dx, dy):
        self.yaw += dx * config.MOUSE_SENS
        self.pitch = min(config.PITCH_MAX,
                         max(config.PITCH_MIN, self.pitch + dy * config.MOUSE_SENS))

    def zoom_by(self, wheel):
        self.zoom = min(1.8, max(0.35, self.zoom * (0.9 ** wheel)))

    def set_mode(self, mode):
        if mode not in PRESET:
            return
        self.mode = mode
        preset = PRESET[mode]
        self.distance = preset["distance"]
        self.pitch = preset["pitch"]

    def toggle_projection(self):
        self.perspective = not self.perspective

    # --------------------------------------------------------------- update
    def update(self, focus, dt, wall_min=None, wall_max=None):
        """Smoothly follow focus and rebuild the view matrix.

        A ray is cast from the focus point toward the desired eye; if a wall
        prism is hit the camera is pulled in so it never ends up inside or
        behind a wall (this removes the classic third-person wall clipping).
        """
        k = 1.0 - math.exp(-14.0 * dt) if dt > 0 else 1.0
        self.target = self.target + (np.asarray(focus, dtype=np.float64) - self.target) * k

        preset = PRESET[self.mode]
        dist = self.distance * self.zoom
        if self.mode == MODE_FPS:
            eye = self.target + np.array([0.0, preset["height"], 0.0])
            look_dir = self.view_direction()
            self.eye = eye
            fwd = look_dir
        else:
            dist = max(0.35, dist)
            v = self.view_direction()
            desired = self.target - v * dist
            desired[1] += preset["height"]
            if wall_min is not None and len(wall_min):
                d = desired - self.target
                length = float(np.linalg.norm(d))
                if length > 1e-5:
                    direction = d / length
                    t, hit = ray_aabb_distance(self.target, direction,
                                               wall_min, wall_max, max_t=length)
                    if bool(hit.any()):
                        t_hit = float(t[hit].min())
                        if t_hit < length:
                            length = max(0.35, t_hit - 0.12)
                            desired = self.target + direction * length
            desired[1] = max(0.16, desired[1])
            self.eye = desired
            fwd = self.target - self.eye

        if float(np.linalg.norm(fwd)) < 1e-6:
            fwd = np.array([0.0, 0.0, -1.0])
        self.view = view_matrix(self.eye, self.eye + fwd)
        self.right, self.up, self.forward = camera_basis(self.eye, self.eye + fwd)

    # --------------------------------------------------------------- helpers
    def forward_direction_ground(self):
        return np.array([math.sin(self.yaw), 0.0, -math.cos(self.yaw)])

    def right_direction_ground(self):
        return np.array([math.cos(self.yaw), 0.0, math.sin(self.yaw)])

    def view_direction(self):
        cp = math.cos(self.pitch)
        return np.array([math.sin(self.yaw) * cp,
                         -math.sin(self.pitch),
                         -math.cos(self.yaw) * cp])

    def projection_params(self, width, height):
        if self.perspective:
            focal = focal_pixels(height, self.fov_y)
            return ("persp", focal, width * 0.5, height * 0.5)
        ppu = height / (self.ortho_height * self.zoom)
        return ("ortho", ppu, width * 0.5, height * 0.5)

    def project(self, cam_xyz, width, height):
        kind, k, cx, cy = self.projection_params(width, height)
        x, y, z = cam_xyz
        if z <= self.near:
            return None
        if kind == "persp":
            return (cx + k * x / z, cy - k * y / z, z)
        return (cx + k * x, cy - k * y, z)

    def screen_ray(self, px, py, width, height):
        """Return (origin, direction) of a world ray through a screen pixel."""
        kind, k, cx, cy = self.projection_params(width, height)
        if kind == "persp":
            x = (px - cx) / k
            y = -(py - cy) / k
            d = self.right * x + self.up * y + self.forward
            return self.eye.copy(), d / np.linalg.norm(d)
        x = (px - cx) / k
        y = -(py - cy) / k
        origin = self.eye + self.right * x + self.up * y
        return origin, self.forward.copy()
