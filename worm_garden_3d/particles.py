"""3D particle system: sparks, splashes, firework bursts.

Every particle has a world position and velocity.  The renderer projects the
position and the depth buffer decides whether the spark is hidden by a wall.
"""
# 粒子系统：尘土、水花与烟花特效 / particles: dust, splash and fireworks
from __future__ import annotations

import math
import random

import numpy as np

import config


# 粒子池：位置/速度/寿命/颜色 / particle pool with pos, vel, life, colour
class Particles:
    # 粒子列表 / list of live particles
    def __init__(self):
        self.items = []

    # 清空全部粒子 / drop every particle
    def clear(self):
        self.items.clear()

    # 新增粒子，超过上限则淘汰最旧 / add a particle and evict the oldest at cap
    def add(self, pos, vel, life, size, colour, gravity=9.0, drag=0.7):
        if len(self.items) >= config.MAX_PARTICLES:  # 达到上限 / at the cap
            self.items.pop(0)
        self.items.append({
            "pos": np.asarray(pos, dtype=np.float64).copy(),
            "vel": np.asarray(vel, dtype=np.float64).copy(),
            "life": float(life),
            "max_life": float(life),
            "size": float(size),
            "colour": tuple(colour),
            "gravity": float(gravity),
            "drag": float(drag),
        })

    # ------------------------------------------------------------- 发射器 / emitters
    # 虫子踢起的尘土小喷团 / small dust puff kicked up by the worm
    def spark(self, pos, rng: random.Random):
        """A small puff of dust kicked up by the worm, not a firework."""
        # 随机水平方向与初速 / random heading and speed
        ang = rng.uniform(0, 2 * math.pi)
        spd = rng.uniform(0.10, 0.45)
        self.add((pos[0] + math.cos(ang) * 0.06, pos[1] - 0.16,
                  pos[2] + math.sin(ang) * 0.06),
                 (math.cos(ang) * spd, rng.uniform(0.12, 0.42),
                  math.sin(ang) * spd),
                 rng.uniform(0.16, 0.30), rng.uniform(0.45, 0.75),
                 rng.choice([(226, 232, 206), (206, 220, 184),
                             (236, 226, 194)]),
                 gravity=1.1, drag=1.8)

    # 水花：一圈向上散射的液滴 / water splash fan
    def splash(self, pos, rng: random.Random):
        for _ in range(14):
            ang = rng.uniform(0, 2 * math.pi)
            spd = rng.uniform(0.8, 2.6)
            self.add((pos[0], 0.16, pos[2]),
                     (math.cos(ang) * spd, rng.uniform(1.6, 3.2), math.sin(ang) * spd),
                     rng.uniform(0.3, 0.6), rng.uniform(1.2, 2.6),
                     rng.choice([(146, 214, 255), (86, 170, 230), (220, 245, 255)]),
                     gravity=9.0)

    # 苹果爆裂粒子，金色为奖励 / apple burst, gold for the bonus
    def apple_burst(self, pos, gold, rng: random.Random):
        base = (255, 206, 60) if gold else (255, 96, 96)  # 主色 / primary tint
        for _ in range(26):
            ang = rng.uniform(0, 2 * math.pi)
            spd = rng.uniform(0.6, 2.4)
            self.add(pos, (math.cos(ang) * spd, rng.uniform(0.6, 2.8), math.sin(ang) * spd),
                     rng.uniform(0.4, 0.9), rng.uniform(1.4, 3.2),
                     base if rng.random() < 0.7 else (255, 245, 190), gravity=4.0)

    # 球形烟花爆发 / spherical firework burst
    def firework(self, pos, rng: random.Random):
        colours = [(40, 150, 255), (255, 84, 150), (176, 84, 255),
                   (255, 214, 80), (110, 255, 190)]
        colour = rng.choice(colours)  # 随机选主色 / pick a primary colour
        for _ in range(60):
            # 球面方向与径向速度 / spherical direction and speed
            theta = rng.uniform(0, math.pi)
            phi = rng.uniform(0, 2 * math.pi)
            spd = rng.uniform(1.2, 3.6)
            vel = (math.sin(theta) * math.cos(phi) * spd,
                   math.cos(theta) * spd * 0.85,
                   math.sin(theta) * math.sin(phi) * spd)
            self.add(pos, vel, rng.uniform(0.7, 1.3), rng.uniform(1.6, 3.4),
                     colour if rng.random() < 0.75 else (255, 255, 255), gravity=2.2)

    # ------------------------------------------------------------- 更新 / update
    # 积分运动、地面反弹并剔除死亡粒子 / integrate, bounce and cull
    def update(self, dt):
        alive = []
        for p in self.items:
            # 重力与空气阻力 / gravity and drag
            p["vel"][1] -= p["gravity"] * dt
            p["vel"] *= max(0.0, 1.0 - p["drag"] * dt)
            p["pos"] += p["vel"] * dt
            # 触地反弹并损耗能量 / bounce off the floor with energy loss
            if p["pos"][1] < 0.02:
                p["pos"][1] = 0.02
                p["vel"][1] *= -0.25
                p["vel"][0] *= 0.6
                p["vel"][2] *= 0.6
            # 寿命耗尽即移除 / drop once life runs out
            p["life"] -= dt
            if p["life"] > 0:
                alive.append(p)
        self.items = alive
