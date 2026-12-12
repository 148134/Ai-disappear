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
    """Animated crow silhouettes with articulated, feathered wings."""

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
        ang += rng.normal(0, 0.48, count)
        spd = rng.uniform(85, 235, count) * self._scale
        vel = np.stack([np.cos(ang), np.sin(ang)], axis=1) * spd[:, None]
        vel[:, 1] -= 48 * self._scale

        life = rng.uniform(2.0, 3.8, count).astype(np.float32)
        self.pos[idx] = start
        self.vel[idx] = vel.astype(np.float32)
        self.life[idx] = life
        self.max_life[idx] = life
        self.size[idx] = rng.uniform(10, 21, count) * self._scale
        self.phase[idx] = rng.uniform(0, 2 * np.pi, count)
        self.hz[idx] = rng.uniform(3.2, 5.2, count)
        self.turn[idx] = rng.normal(0, 0.48, count)

    def update(self, dt: float):
        alive = self.life > 0
        if not alive.any():
            return
        v = self.vel[alive]
        turn = self.turn[alive] * dt
        c, sn = np.cos(turn), np.sin(turn)
        vx = v[:, 0] * c - v[:, 1] * sn
        vy = v[:, 0] * sn + v[:, 1] * c
        v = np.stack([vx, vy], axis=1)
        v[:, 1] += 9.0 * dt  # subtle gravity; wing motion supplies lift
        self.vel[alive] = v
        self.pos[alive] += v * dt
        self.life[alive] -= dt
        self.phase[alive] += 2 * np.pi * self.hz[alive] * dt

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Draw small, feathered crows with a beak, tail and flapping wings."""
        alive = np.nonzero(self.life > 0)[0]
        if alive.size == 0:
            return frame

        H, W = frame.shape[:2]
        for i in alive:
            x, y = self.pos[i]
            if x < -30 or x >= W + 30 or y < -30 or y >= H + 30:
                continue

            age = self.max_life[i] - self.life[i]
            fade_in = np.clip(age / 0.12, 0.0, 1.0)
            fade_out = np.clip(self.life[i] / 0.35, 0.0, 1.0)
            alpha = float(min(fade_in, fade_out))
            if alpha <= 0.01:
                continue

            size = float(self.size[i])
            heading = float(np.arctan2(self.vel[i, 1], self.vel[i, 0]))
            flap = float(np.sin(self.phase[i]))
            # Wing span changes continuously between a raised and a swept-down pose.
            spread = 0.52 + 0.48 * abs(flap)
            wing_drop = flap * 0.62

            # Local coordinates: +X is the beak/flight direction, +/-Y are the wings.
            body = np.array([
                [1.05, 0.00], [0.56, 0.16], [-0.48, 0.19],
                [-0.92, 0.05], [-0.48, -0.16], [0.56, -0.13]
            ], np.float32) * size
            head = np.array([[0.88, -0.02]], np.float32) * size
            beak = np.array([[1.02, -0.045], [1.42, 0.0], [1.02, 0.045]], np.float32) * size
            tail = np.array([
                [-0.55, -0.07], [-1.38, -0.42], [-1.18, -0.04],
                [-1.40, 0.35], [-0.52, 0.12]
            ], np.float32) * size

            # Each wing has individual pointed primaries instead of a plain triangle.
            wing_top = np.array([
                [0.34, -0.08], [0.02, -0.48], [-0.18, -0.92],
                [-0.30, -1.42], [-0.42, -1.12], [-0.48, -1.58],
                [-0.62, -1.22], [-0.72, -1.52], [-0.78, -1.05],
                [-1.02, -1.30], [-0.92, -0.82], [-1.16, -0.96],
                [-0.92, -0.42], [-0.52, -0.14]
            ], np.float32)
            wing_bottom = wing_top.copy()
            wing_bottom[:, 1] *= -1.0

            # Fold the wings toward the body at the bottom of each flap.
            wing_top[:, 1] *= spread
            wing_bottom[:, 1] *= spread
            wing_top[:, 0] += wing_drop * np.abs(wing_top[:, 1]) * 0.22
            wing_bottom[:, 0] -= wing_drop * np.abs(wing_bottom[:, 1]) * 0.22
            wing_top *= size
            wing_bottom *= size

            c, sn = np.cos(heading), np.sin(heading)
            rotation = np.array([[c, -sn], [sn, c]], np.float32)

            def transform(poly):
                return np.round(poly @ rotation.T + np.array([x, y], np.float32)).astype(np.int32)

            # Draw rear wing first, then body/head/beak, then the nearer wing.
            polys = [
                (transform(wing_bottom), (8, 9, 13)),
                (transform(tail), (7, 8, 12)),
                (transform(body), (10, 11, 17)),
                (transform(head), (13, 14, 20)),
                (transform(beak), (24, 25, 31)),
                (transform(wing_top), (6, 7, 11)),
            ]
            overlay = frame.copy()
            for poly, color in polys:
                cv2.fillPoly(overlay, [poly], color, cv2.LINE_AA)

            # Fine feather separations and a slight shoulder highlight give the bird shape.
            shoulder = transform(np.array([[-0.05, -0.12], [-0.42, -0.48]], np.float32) * size)
            cv2.line(overlay, tuple(shoulder[0]), tuple(shoulder[1]),
                     (22, 23, 29), max(1, int(size * 0.055)), cv2.LINE_AA)
            feather_points = np.array([
                [-0.48, -0.62], [-0.62, -0.78], [-0.76, -0.94]
            ], np.float32) * size
            feather_points = transform(feather_points)
            for pt in feather_points:
                cv2.line(overlay, tuple(transform(np.array([[-0.20, -0.28]], np.float32) * size)[0]),
                         tuple(pt), (17, 18, 23), 1, cv2.LINE_AA)

            if alpha < 0.999:
                roi = frame
                cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)
            else:
                frame[:] = overlay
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
