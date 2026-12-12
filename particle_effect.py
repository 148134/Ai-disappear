"""Vectorised particle system (NumPy + OpenCV only).

All particles live in fixed-size arrays that are used as a ring buffer, so
emitting, updating and drawing thousands of particles stays cheap.
Rendering is additive: crisp 1-3 px cores plus a soft glow.
"""

from __future__ import annotations

import cv2
import numpy as np

EMBER_RED = np.array([35, 45, 255], np.float32)      # BGR
EMBER_ORANGE = np.array([30, 140, 255], np.float32)  # BGR
EMBER_HOT = np.array([190, 215, 255], np.float32)    # BGR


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
        col = EMBER_RED * (1 - t) + EMBER_ORANGE * t
        white = rng.random(count) < 0.18
        col[white] = EMBER_HOT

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


# --------------------------------------------------------------------------- #
class CrowSwarm:
    """Black crows that burst out of the dissolving body and fly away.

    Each crow is three small polygons (body + two flapping wings) that point in
    their direction of flight. They are drawn into a small mask over the area
    they cover and multiplied onto the frame, so they look like dark silhouettes.
    """

    def __init__(self, shape, capacity: int = 220):
        self.h, self.w = shape[:2]
        self.cap = capacity
        self.pos = np.zeros((capacity, 2), np.float32)
        self.vel = np.zeros((capacity, 2), np.float32)
        self.life = np.zeros(capacity, np.float32)
        self.max_life = np.ones(capacity, np.float32)
        self.size = np.ones(capacity, np.float32)
        self.phase = np.zeros(capacity, np.float32)
        self.hz = np.ones(capacity, np.float32)
        self.turn = np.zeros(capacity, np.float32)
        self.cursor = 0
        self.rng = np.random.default_rng()
        self._scale = self.w / 960.0

    def clear(self):
        self.life[:] = 0

    @property
    def count(self) -> int:
        return int((self.life > 0).sum())

    def stochastic_count(self, rate_per_second: float, dt: float) -> int:
        x = rate_per_second * dt
        return int(x) + (1 if self.rng.random() < x - int(x) else 0)

    def emit(self, points, count: int, centroid=None):
        if points is None or len(points) == 0 or count <= 0:
            return
        count = min(count, self.cap)
        rng = self.rng
        idx = (self.cursor + np.arange(count)) % self.cap
        self.cursor = int((self.cursor + count) % self.cap)
        start = points[rng.integers(0, len(points), count)].astype(np.float32)

        if centroid is not None:
            d = start - np.asarray(centroid, np.float32)
            ang = np.arctan2(d[:, 1], d[:, 0])
        else:
            ang = rng.uniform(0, 2 * np.pi, count)
        ang = ang + rng.normal(0, 0.6, count)           # scatter around "outward"
        spd = rng.uniform(110, 300, count) * self._scale
        vel = np.stack([np.cos(ang), np.sin(ang)], axis=1) * spd[:, None]
        vel[:, 1] -= 70 * self._scale                    # crows rise as they leave

        life = rng.uniform(1.6, 3.0, count).astype(np.float32)
        self.pos[idx] = start
        self.vel[idx] = vel.astype(np.float32)
        self.life[idx] = life
        self.max_life[idx] = life
        self.size[idx] = rng.uniform(7, 16, count) * self._scale
        self.phase[idx] = rng.uniform(0, 2 * np.pi, count)
        self.hz[idx] = rng.uniform(8, 13, count)
        self.turn[idx] = rng.normal(0, 0.9, count)

    def update(self, dt: float):
        a = self.life > 0
        n = int(a.sum())
        if n == 0:
            return
        v = self.vel[a]
        th = self.turn[a] * dt                           # gentle curved flight
        c, s = np.cos(th), np.sin(th)
        vx = v[:, 0] * c - v[:, 1] * s
        vy = v[:, 0] * s + v[:, 1] * c
        v = np.stack([vx, vy], axis=1) * (1.0 + 0.30 * dt)  # speed up as they flee
        self.vel[a] = v
        self.pos[a] += v * dt
        self.life[a] -= dt
        self.phase[a] += 2 * np.pi * self.hz[a] * dt

    def render(self, frame: np.ndarray) -> np.ndarray:
        alive = np.nonzero(self.life > 0)[0]
        if alive.size == 0:
            return frame
        H, W = frame.shape[:2]
        pos = self.pos[alive]
        vel = self.vel[alive]
        s = self.size[alive][:, None, None]
        heading = np.arctan2(vel[:, 1], vel[:, 0])
        flap = (0.5 + 0.5 * np.sin(self.phase[alive]))[:, None]  # 0..1
        age = self.max_life[alive] - self.life[alive]
        alpha = (np.clip(self.life[alive] / self.max_life[alive] * 2.2, 0, 1)
                 * np.clip(age / 0.10, 0, 1))
        s = s * (0.55 + 0.45 * np.clip(self.life[alive] / self.max_life[alive] * 1.5, 0, 1))[:, None, None]

        n = alive.size
        body = np.broadcast_to(np.array([[1.0, 0.0], [0.15, 0.20], [-0.95, 0.0], [0.15, -0.20]],
                                        np.float32), (n, 4, 2))
        span = 0.30 + 0.95 * flap                                   # wing tip distance
        tip_y = np.broadcast_to(span, (n, 1))
        zeros = np.zeros((n, 1), np.float32)

        def wing(sign):
            return np.stack([
                np.concatenate([zeros + 0.45, sign * (zeros + 0.08)], axis=1),
                np.concatenate([zeros - 0.40, sign * tip_y], axis=1),
                np.concatenate([zeros - 0.60, sign * (zeros + 0.08)], axis=1),
            ], axis=1)

        c, sn = np.cos(heading)[:, None], np.sin(heading)[:, None]

        def place(poly):
            x = poly[..., 0] * c - poly[..., 1] * sn
            y = poly[..., 0] * sn + poly[..., 1] * c
            return np.stack([x, y], axis=-1) * s + pos[:, None, :]

        shapes = [place(body), place(wing(+1.0)), place(wing(-1.0))]
        allpts = np.concatenate([sh.reshape(-1, 2) for sh in shapes])
        x0 = max(int(allpts[:, 0].min()) - 3, 0)
        y0 = max(int(allpts[:, 1].min()) - 3, 0)
        x1 = min(int(allpts[:, 0].max()) + 4, W)
        y1 = min(int(allpts[:, 1].max()) + 4, H)
        if x1 <= x0 or y1 <= y0:
            return frame

        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        off = np.array([x0, y0], np.float32)
        for i in range(n):
            val = int(alpha[i] * 255)
            if val <= 0:
                continue
            for sh in shapes:
                cv2.fillConvexPoly(mask, np.round(sh[i] - off).astype(np.int32), val, cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (3, 3), 0)
        inv = cv2.bitwise_not(cv2.convertScaleAbs(mask, alpha=0.95))
        roi = frame[y0:y1, x0:x1]
        cv2.multiply(roi, cv2.merge([inv, inv, inv]), dst=roi, scale=1.0 / 255.0)
        return frame


# --------------------------------------------------------------------------- #
def draw_sharingan(frame: np.ndarray, center, radius: float, angle: float, alpha: float) -> None:
    """Draw a three-tomoe Sharingan (with red glow) over an eye, in place."""
    if alpha < 0.02 or radius < 2.5:
        return
    H, W = frame.shape[:2]
    R = float(radius)
    half = int(R * 2.4) + 1
    cx, cy = int(round(center[0])), int(round(center[1]))
    x0, y0 = cx - half, cy - half
    S = 2 * half + 1
    gx0, gy0, gx1, gy1 = max(x0, 0), max(y0, 0), min(x0 + S, W), min(y0 + S, H)
    if gx1 <= gx0 or gy1 <= gy0:
        return

    K = 4                                  # supersampling for smooth edges
    P = S * K
    c = (P // 2, P // 2)
    r = R * K
    ci = lambda v: int(round(v))           # noqa: E731
    disc = np.zeros((P, P, 3), np.uint8)
    cover = np.zeros((P, P), np.uint8)
    cv2.circle(cover, c, ci(r), 255, -1, cv2.LINE_AA)
    cv2.circle(disc, c, ci(r), (20, 15, 150), -1, cv2.LINE_AA)           # dark red rim
    cv2.circle(disc, c, ci(r * 0.92), (35, 35, 235), -1, cv2.LINE_AA)    # bright red iris
    cv2.circle(disc, c, ci(r), (0, 0, 0), max(1, ci(r * 0.07)), cv2.LINE_AA)
    ring = r * 0.62
    cv2.circle(disc, c, ci(ring), (0, 0, 0), max(1, ci(r * 0.05)), cv2.LINE_AA)
    cv2.circle(disc, c, ci(r * 0.20), (0, 0, 0), -1, cv2.LINE_AA)        # pupil
    head = r * 0.16
    for k in range(3):                                                     # three tomoe
        th = angle + k * 2.0 * np.pi / 3.0
        hc = (c[0] + ring * np.cos(th), c[1] + ring * np.sin(th))
        cv2.circle(disc, (ci(hc[0]), ci(hc[1])), ci(head), (0, 0, 0), -1, cv2.LINE_AA)
        ts = np.linspace(0.0, 1.0, 10)
        ang = th + ts * 0.95
        wd = head * (1.0 - ts) ** 0.8
        outer = np.stack([c[0] + (ring + wd) * np.cos(ang), c[1] + (ring + wd) * np.sin(ang)], axis=1)
        inner = np.stack([c[0] + (ring - wd) * np.cos(ang), c[1] + (ring - wd) * np.sin(ang)], axis=1)
        poly = np.concatenate([outer, inner[::-1]]).astype(np.int32)
        cv2.fillPoly(disc, [poly], (0, 0, 0), cv2.LINE_AA)

    disc = cv2.resize(disc, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32)
    cov = cv2.resize(cover, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    glow = cv2.GaussianBlur(cov, (0, 0), R * 0.5)

    sl = (slice(gy0 - y0, gy1 - y0), slice(gx0 - x0, gx1 - x0))
    roi = frame[gy0:gy1, gx0:gx1].astype(np.float32)
    roi += glow[sl][..., None] * np.array([25, 35, 255], np.float32) * (0.8 * alpha)
    a = (cov[sl] * alpha)[..., None]
    roi = roi * (1.0 - a) + disc[sl] * a
    frame[gy0:gy1, gx0:gx1] = np.clip(roi, 0, 255).astype(np.uint8)
