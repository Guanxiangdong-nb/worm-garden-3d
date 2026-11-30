"""3D particle system: sparks, splashes, firework bursts.

Every particle has a world position and velocity.  The renderer projects the
position and the depth buffer decides whether the spark is hidden by a wall.
"""
from __future__ import annotations

import math
import random

import numpy as np

import config


class Particles:
    def __init__(self):
        self.items = []

    def clear(self):
        self.items.clear()

    def add(self, pos, vel, life, size, colour, gravity=9.0, drag=0.7):
        if len(self.items) >= config.MAX_PARTICLES:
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

    # ------------------------------------------------------------- emitters
    def spark(self, pos, rng: random.Random):
        """A small puff of dust kicked up by the worm, not a firework."""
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

    def splash(self, pos, rng: random.Random):
        for _ in range(14):
            ang = rng.uniform(0, 2 * math.pi)
            spd = rng.uniform(0.8, 2.6)
            self.add((pos[0], 0.16, pos[2]),
                     (math.cos(ang) * spd, rng.uniform(1.6, 3.2), math.sin(ang) * spd),
                     rng.uniform(0.3, 0.6), rng.uniform(1.2, 2.6),
                     rng.choice([(146, 214, 255), (86, 170, 230), (220, 245, 255)]),
                     gravity=9.0)

    def apple_burst(self, pos, gold, rng: random.Random):
        base = (255, 206, 60) if gold else (255, 96, 96)
        for _ in range(26):
            ang = rng.uniform(0, 2 * math.pi)
            spd = rng.uniform(0.6, 2.4)
            self.add(pos, (math.cos(ang) * spd, rng.uniform(0.6, 2.8), math.sin(ang) * spd),
                     rng.uniform(0.4, 0.9), rng.uniform(1.4, 3.2),
                     base if rng.random() < 0.7 else (255, 245, 190), gravity=4.0)

    def firework(self, pos, rng: random.Random):
        colours = [(40, 150, 255), (255, 84, 150), (176, 84, 255),
                   (255, 214, 80), (110, 255, 190)]
        colour = rng.choice(colours)
        for _ in range(60):
            theta = rng.uniform(0, math.pi)
            phi = rng.uniform(0, 2 * math.pi)
            spd = rng.uniform(1.2, 3.6)
            vel = (math.sin(theta) * math.cos(phi) * spd,
                   math.cos(theta) * spd * 0.85,
                   math.sin(theta) * math.sin(phi) * spd)
            self.add(pos, vel, rng.uniform(0.7, 1.3), rng.uniform(1.6, 3.4),
                     colour if rng.random() < 0.75 else (255, 255, 255), gravity=2.2)

    # ------------------------------------------------------------- update
    def update(self, dt):
        alive = []
        for p in self.items:
            p["vel"][1] -= p["gravity"] * dt
            p["vel"] *= max(0.0, 1.0 - p["drag"] * dt)
            p["pos"] += p["vel"] * dt
            if p["pos"][1] < 0.02:
                p["pos"][1] = 0.02
                p["vel"][1] *= -0.25
                p["vel"][0] *= 0.6
                p["vel"][2] *= 0.6
            p["life"] -= dt
            if p["life"] > 0:
                alive.append(p)
        self.items = alive
