"""Vectorised particle system (NumPy + OpenCV only).

All particles live in fixed-size arrays that are used as a ring buffer, so
emitting, updating and drawing thousands of particles stays cheap.
Rendering is additive: crisp 1-3 px cores plus a soft glow.
"""

from __future__ import annotations

import cv2
import numpy as np

CYAN = np.array([255, 215, 90], np.float32)    # BGR
VIOLET = np.array([255, 110, 190], np.float32)  # BGR
WHITE = np.array([255, 255, 255], np.float32)


class ParticleSystem:
    def __init__(self, shape, capacity: int = 2600):
        self.h, self.w = shape[:2]
        self.cap = capacity
        self.pos = np.zeros((capacity, 2), np.float32)
        self.vel = np.zeros((capacity, 2), np.float32)
        self.life = np.zeros(capacity, np.float32)
        self.max_life = np.ones(capacity, np.float32)
        self.size = np.ones(capacity, np.int8)
        self.color = np.zeros((capacity, 3), np.float32)
        self.cursor = 0
        self.enabled = True
        self.rng = np.random.default_rng()

    # ------------------------------------------------------------------ #
    def clear(self):
        self.life[:] = 0

    @property
    def count(self) -> int:
        return int((self.life > 0).sum())

    def stochastic_count(self, rate_per_second: float, dt: float) -> int:
        """Turn a rate into an integer count without losing fractions."""
        x = rate_per_second * dt
        return int(x) + (1 if self.rng.random() < x - int(x) else 0)

    # ------------------------------------------------------------------ #
    def emit(self, points: np.ndarray, count: int, centroid=None,
             speed=(25.0, 110.0), life=(0.7, 1.8), wind=(35.0, -55.0)):
        """Spawn `count` particles at random positions taken from `points`.

        Particles drift away from `centroid` (if given), are carried by `wind`
        (pixels/second) and fade out over their lifetime.
        """
        if points is None or len(points) == 0 or count <= 0:
            return
        count = min(count, self.cap)
        rng = self.rng
        idx = (self.cursor + np.arange(count)) % self.cap
        self.cursor = int((self.cursor + count) % self.cap)

        start = points[rng.integers(0, len(points), count)].astype(np.float32)
        start += rng.normal(0, 1.5, (count, 2)).astype(np.float32)

        if centroid is not None:
            d = start - np.asarray(centroid, np.float32)
            d /= (np.linalg.norm(d, axis=1, keepdims=True) + 1e-3)
        else:
            ang = rng.uniform(0, 2 * np.pi, count)
            d = np.stack([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32)

        spd = rng.uniform(speed[0], speed[1], (count, 1)).astype(np.float32)
        vel = d * spd * 0.6 + rng.normal(0, 22, (count, 2)).astype(np.float32)
        vel += np.array(wind, np.float32)

        t = rng.random((count, 1)).astype(np.float32)
        col = CYAN * (1 - t) + VIOLET * t
        white = rng.random(count) < 0.18
        col[white] = WHITE

        life_v = rng.uniform(life[0], life[1], count).astype(np.float32)

        self.pos[idx] = start
        self.vel[idx] = vel
        self.life[idx] = life_v
        self.max_life[idx] = life_v
        self.size[idx] = rng.choice([1, 2, 3], size=count, p=[0.55, 0.33, 0.12])
        self.color[idx] = col

    # ------------------------------------------------------------------ #
    def update(self, dt: float):
        alive = self.life > 0
        if not alive.any():
            return
        self.vel[alive] += self.rng.normal(0, 70, (int(alive.sum()), 2)).astype(np.float32) * dt
        self.vel[alive, 1] -= 18.0 * dt            # gentle upward lift
        self.vel[alive] *= max(0.0, 1.0 - 0.55 * dt)  # drag
        self.pos[alive] += self.vel[alive] * dt
        self.life[alive] -= dt

    # ------------------------------------------------------------------ #
    def render(self, frame: np.ndarray) -> np.ndarray:
        """Additively draw particles (and glow) onto `frame` in place."""
        alive = np.nonzero(self.life > 0)[0]
        if alive.size == 0:
            return frame
        h, w = frame.shape[:2]

        p = self.pos[alive]
        x = p[:, 0].astype(np.int32)
        y = p[:, 1].astype(np.int32)
        t = self.life[alive] / self.max_life[alive]
        intensity = np.clip(t * 1.7, 0.0, 1.0)
        col = (self.color[alive] * intensity[:, None]).astype(np.uint8)
        sz = self.size[alive]

        layer = np.zeros((h, w, 3), np.uint8)
        for dy in range(3):
            for dx in range(3):
                sel = sz > max(dx, dy)
                if not sel.any():
                    continue
                xx, yy = x[sel] + dx, y[sel] + dy
                ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
                layer[yy[ok], xx[ok]] = col[sel][ok]

        cv2.add(frame, layer, dst=frame)

        # Soft glow computed at quarter resolution (cheap).
        small = cv2.resize(layer, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        small = cv2.convertScaleAbs(small, alpha=10.0)
        small = cv2.GaussianBlur(small, (0, 0), 1.4)
        glow = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.add(frame, glow, dst=frame)
        return frame
