"""Background capture and the disappearing / reappearing effect.

BackgroundCapturer
    Waits until the scene is truly empty and still (no person, no hands, no
    face, no motion) for a few seconds, then averages a burst of frames into a
    clean background plate.

DisappearanceEffect
    Replaces the person with that plate using the segmentation mask. The person
    does not fade uniformly: a noisy "dissolve" map sweeps from head to feet, so
    the body disintegrates piece by piece with a glowing front. Extras that make
    it look natural:
      * the mask used for removal is grown a few pixels and peak-held for a few
        frames, hiding segmentation fringes and flicker,
      * the background plate is brightness-matched to the live camera, so
        auto-exposure changes don't expose a visible "patch",
      * the silhouette gets a glowing outline while the effect is active.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from segmentation import smoothstep

GLOW_CYAN = np.array([30, 30, 230], np.float32)    # crimson silhouette rim (BGR)
GLOW_WARM = np.array([40, 120, 255], np.float32)   # orange-red embers on the dissolve front (BGR)


# --------------------------------------------------------------------------- #
class BackgroundCapturer:
    def __init__(self, stable_seconds: float = 3.0, samples: int = 20,
                 max_person_area: float = 0.003, motion_threshold: float = 2.5):
        self.stable_seconds = stable_seconds
        self.samples = samples
        self.max_person_area = max_person_area
        self.motion_threshold = motion_threshold
        self.restart()

    def restart(self):
        self.background = None
        self.done = False
        self._stable_since = None
        self._prev_gray = None
        self._accum = None
        self._count = 0
        self.progress = 0.0
        self.message = "Please step out of the camera view"

    def force_capture(self, frame: np.ndarray):
        """Take the current frame as background immediately (key B while scanning)."""
        self.background = frame.copy()
        self.done = True
        self.progress = 1.0

    def update(self, frame: np.ndarray, person_area: float, person_present: bool, now: float):
        if self.done:
            return
        small = cv2.resize(frame, (160, max(1, int(160 * frame.shape[0] / frame.shape[1]))))
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        motion = 255.0 if self._prev_gray is None else float(np.abs(gray - self._prev_gray).mean())
        self._prev_gray = gray

        empty = person_area < self.max_person_area and not person_present
        if not empty:
            self._reset_stability("Please step out of the camera view")
            return
        if motion > self.motion_threshold:
            self._reset_stability("Hold still... the scene is moving")
            return

        if self._stable_since is None:
            self._stable_since = now
        elapsed = now - self._stable_since
        if elapsed < self.stable_seconds:
            self.progress = 0.85 * elapsed / self.stable_seconds
            self.message = f"Empty scene detected - capturing in {self.stable_seconds - elapsed:.1f}s"
            return

        # Stable long enough: average a short burst of frames.
        if self._accum is None:
            self._accum = np.zeros(frame.shape, np.float32)
        cv2.accumulate(frame, self._accum)
        self._count += 1
        self.progress = 0.85 + 0.15 * self._count / self.samples
        self.message = "Capturing background..."
        if self._count >= self.samples:
            self.background = (self._accum / self._count).astype(np.uint8)
            self.done = True
            self.progress = 1.0

    def _reset_stability(self, message: str):
        self._stable_since = None
        self._accum = None
        self._count = 0
        self.progress = 0.0
        self.message = message


# --------------------------------------------------------------------------- #
class DisappearanceEffect:
    EDGE_WIDTH = 0.18        # softness of the dissolve front (fraction of the sweep)
    CHARGE_SECONDS = 2.0     # genjutsu build-up before the body starts to dissolve
    RED_FADE_SECONDS = 1.4   # how long the red world takes to fade after you vanish

    def __init__(self, vanish_seconds: float = 2.8, restore_seconds: float = 1.6):
        self.vanish_seconds = vanish_seconds
        self.restore_seconds = restore_seconds
        self.progress = 0.0   # linear 0 (visible) .. 1 (invisible)
        self.target = 0.0
        self.paused = False
        self.background = None

        self.charging = False    # genjutsu phase: scene turns dim red, eyes -> Sharingan
        self.charge_t = 0.0
        self.red = 0.0           # 0..1 strength of the red atmosphere
        self.eye_amount = 0.0    # 0..1 how Sharingan the eyes are
        self._clock = 0.0
        self._vig = None
        self._alpha_half = None

        self._bg_small = None
        self._gain = np.ones(3, np.float32)
        self._noise = None
        self._hold = None
        self._y_range = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._mask_half = None
        self._front_half = None

    # -- control --------------------------------------------------------- #
    @property
    def has_background(self) -> bool:
        return self.background is not None

    def set_background(self, bg: np.ndarray):
        self.background = bg.copy()
        h, w = bg.shape[:2]
        self._bg_small = cv2.resize(bg, (max(1, w // 8), max(1, h // 8)),
                                    interpolation=cv2.INTER_AREA).astype(np.float32)
        self._gain[:] = 1.0
        self.progress = self.target = 0.0
        self.charging = False
        self.charge_t = self.red = self.eye_amount = 0.0
        self._hold = None

    def disappear(self):
        """Start the sequence: red genjutsu -> Sharingan -> body turns into crows."""
        if not self.has_background:
            return
        self.paused = False
        if self.charging or self.target == 1.0:
            return
        self.charging = True
        self.charge_t = 0.0

    def reappear(self):
        if self.has_background:
            self.paused = False
            self.charging = False
            self.charge_t = 0.0
            self.target = 0.0

    def toggle_pause(self):
        self.paused = not self.paused

    @property
    def moving(self) -> bool:
        return (not self.paused) and abs(self.progress - self.target) > 1e-4

    @property
    def visual_progress(self) -> float:
        p = self.progress
        return p * p * (3.0 - 2.0 * p)  # ease in/out

    @property
    def display_percent(self) -> int:
        if self.charging:
            return int(100 * min(self.charge_t / self.CHARGE_SECONDS, 1.0))
        return int(100 * self.progress)

    @property
    def status(self) -> str:
        if self.charging:
            return "GENJUTSU"
        if self.progress <= 0.001 and self.target == 0.0:
            return "VISIBLE"
        if self.progress >= 0.999 and self.target == 1.0:
            return "INVISIBLE"
        return "VANISHING" if self.target > self.progress else "REAPPEARING"

    def update(self, dt: float):
        if self.paused:
            return
        self._clock += dt
        if self.charging:
            self.charge_t += dt
            if self.charge_t >= self.CHARGE_SECONDS:
                self.charging = False
                self.target = 1.0

        # Red world: ramps up during the charge, stays while the body dissolves,
        # then fades away once you are gone (or as soon as you reappear).
        red_target = 1.0 if (self.charging or (self.target == 1.0 and self.progress < 0.92)) else 0.0
        if red_target > self.red:
            self.red = min(red_target, self.red + dt / (0.9 * self.CHARGE_SECONDS))
        else:
            self.red = max(red_target, self.red - dt / self.RED_FADE_SECONDS)
        x = min(max((self.red - 0.30) / 0.45, 0.0), 1.0)
        self.eye_amount = x * x * (3.0 - 2.0 * x)

        if self.target > self.progress:
            self.progress = min(self.target, self.progress + dt / self.vanish_seconds)
        elif self.target < self.progress:
            self.progress = max(self.target, self.progress - dt / self.restore_seconds)

    def person_alpha_at(self, x: float, y: float) -> float:
        """How much of the person has been removed at pixel (x, y) (0 = still there)."""
        if self._alpha_half is None:
            return 0.0
        hh, hw = self._alpha_half.shape
        xi = int(min(max(x * 0.5, 0), hw - 1))
        yi = int(min(max(y * 0.5, 0), hh - 1))
        return float(self._alpha_half[yi, xi])

    # -- internals ------------------------------------------------------- #
    # All mask maths runs at HALF resolution (masks are soft anyway); only the
    # final alpha and glow are upsampled for the full-resolution blend.
    def _ensure_buffers(self, hh: int, hw: int):
        if self._noise is not None and self._noise.shape == (hh, hw):
            return
        rng = np.random.default_rng(1234)

        def layer(cell):
            n = rng.random((hh // cell + 2, hw // cell + 2)).astype(np.float32)
            return cv2.resize(n, (hw, hh), interpolation=cv2.INTER_CUBIC)

        noise = 0.6 * layer(20) + 0.3 * layer(7) + 0.1 * layer(3)
        noise -= noise.min()
        noise /= (noise.max() + 1e-6)
        self._noise = noise.astype(np.float32)
        self._hold = None

    def _update_gain(self, frame: np.ndarray, mask_half: np.ndarray):
        """Track the brightness difference between live camera and the plate."""
        sh, sw = self._bg_small.shape[:2]
        fs = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        ms = cv2.resize(mask_half, (sw, sh), interpolation=cv2.INTER_AREA)
        ms = cv2.dilate(ms, np.ones((5, 5), np.uint8))
        region = ms < 0.02
        if region.sum() < 0.08 * region.size:
            return
        target = (fs[region].mean(axis=0) + 2.0) / (self._bg_small[region].mean(axis=0) + 2.0)
        target = np.clip(target, 0.5, 2.0)
        self._gain += 0.08 * (target - self._gain)

    def _matched_background(self) -> np.ndarray:
        lut = np.clip(np.arange(256, dtype=np.float32)[:, None] * self._gain[None, :], 0, 255)
        return cv2.LUT(self.background, lut.astype(np.uint8).reshape(256, 1, 3))

    # -- main compositing ------------------------------------------------ #
    def compose(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Frame with the person (partly) replaced by the background, plus the
        dim-red genjutsu atmosphere. `mask` should be half the frame size."""
        out = self._compose_person(frame, mask)
        if self.has_background and self.red > 0.002:
            out = self._atmosphere(out)
        return out

    def _atmosphere(self, img: np.ndarray) -> np.ndarray:
        """Dim, red-tinted world with a dark vignette (never modifies `img`)."""
        h, w = img.shape[:2]
        r = float(np.clip(self.red * (1.0 + 0.05 * math.sin(self._clock * 7.0)), 0.0, 1.0))
        gain = np.array([1.0 - 0.70 * r, 1.0 - 0.78 * r, 1.0 - 0.30 * r], np.float32)  # B, G, R
        add = np.array([0.0, 0.0, 16.0 * r], np.float32)
        lut = np.clip(np.arange(256, dtype=np.float32)[:, None] * gain[None, :] + add[None, :], 0, 255)
        out = cv2.LUT(img, lut.astype(np.uint8).reshape(256, 1, 3))

        qh, qw = max(h // 4, 2), max(w // 4, 2)
        if self._vig is None or self._vig.shape != (qh, qw):
            ys = np.linspace(-1, 1, qh, dtype=np.float32)[:, None]
            xs = np.linspace(-1, 1, qw, dtype=np.float32)[None, :]
            self._vig = np.clip((xs * xs + ys * ys) / 2.0, 0, 1)
        v8 = ((1.0 - 0.65 * r * self._vig) * 255).astype(np.uint8)
        v8 = cv2.resize(v8, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.multiply(out, cv2.merge([v8, v8, v8]), dst=out, scale=1.0 / 255.0)
        return out

    def _compose_person(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if not self.has_background:
            return frame
        h, w = frame.shape[:2]
        hh, hw = h // 2, w // 2
        if mask.shape != (hh, hw):
            mask = cv2.resize(mask, (hw, hh), interpolation=cv2.INTER_LINEAR)
        if self.background.shape[:2] != (h, w):
            self.set_background(cv2.resize(self.background, (w, h)))
        self._ensure_buffers(hh, hw)
        self._update_gain(frame, mask)

        if self._hold is None or self._hold.shape != mask.shape:
            self._hold = mask.copy()
        else:
            # Peak-hold: holes in the mask close quickly, shrinking is gradual.
            np.maximum(mask, self._hold * 0.72, out=self._hold)

        p = self.visual_progress
        if p <= 0.0005:
            np.copyto(self._hold, mask)
            # While charging, keep the silhouette so embers can gather around the body.
            self._mask_half = self._hold if self.charging else None
            self._front_half = None
            self._alpha_half = None
            return frame

        removal = self._hold
        grown = cv2.dilate(removal, self._kernel)
        grown = cv2.GaussianBlur(grown, (0, 0), 1.25)

        # Smoothed vertical extent of the person -> the sweep runs head to feet.
        rows = np.nonzero(removal.max(axis=1) > 0.5)[0]
        if rows.size >= 2:
            yr = np.array([rows[0], rows[-1]], np.float32)
            self._y_range = yr if self._y_range is None else self._y_range + 0.2 * (yr - self._y_range)
        y0, y1 = (0.0, float(hh)) if self._y_range is None else self._y_range
        ramp = np.clip((np.arange(hh, dtype=np.float32) - y0) / max(y1 - y0, 1.0), 0.0, 1.0)
        t = 0.6 * ramp[:, None] + 0.4 * self._noise            # when each pixel dissolves

        W = self.EDGE_WIDTH
        removed = smoothstep((p * (1.0 + W) - t) / W)           # 0 = still there, 1 = gone
        alpha_half = (grown * removed).astype(np.float32)
        self._alpha_half = alpha_half
        alpha = cv2.resize(alpha_half, (w, h), interpolation=cv2.INTER_LINEAR)

        out = cv2.blendLinear(frame, self._matched_background(), 1.0 - alpha, alpha)

        # ---- glow layers (half resolution) ---------------------------------
        front_half = (4.0 * removed * (1.0 - removed) * grown).astype(np.float32)
        self._mask_half, self._front_half = removal, front_half

        glow = np.clip(cv2.GaussianBlur(front_half, (0, 0), 2.5) * 0.9, 0, 1)[..., None] * GLOW_WARM * 0.75

        strength = 4.0 * p * (1.0 - p)                          # rim only mid-transition, 0 when gone
        halo = cv2.GaussianBlur(removal, (0, 0), 5)
        band = np.clip(np.abs(halo - removal) * 2.2, 0, 1)
        glow += (band * strength)[..., None] * GLOW_CYAN

        glow_u8 = np.clip(glow, 0, 255).astype(np.uint8)
        cv2.add(out, cv2.resize(glow_u8, (w, h), interpolation=cv2.INTER_LINEAR), dst=out)
        return out

    # -- particle emitters ------------------------------------------------ #
    def sample_emitters(self, n_edge: int, n_front: int):
        """Random points on the silhouette edge and on the dissolve front.

        Returns (edge_pts, front_pts, centroid) in full-resolution pixels.
        """
        empty = np.zeros((0, 2), np.float32)
        if self._mask_half is None:
            return empty, empty, None
        rng = np.random.default_rng()
        binm = (self._mask_half > 0.5).astype(np.uint8)
        if binm.sum() < 20:
            return empty, empty, None

        edge = binm - cv2.erode(binm, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(edge)
        edge_pts = empty
        if xs.size:
            pick = rng.integers(0, xs.size, min(n_edge, xs.size))
            edge_pts = np.stack([xs[pick], ys[pick]], axis=1).astype(np.float32) * 2.0

        front_pts = empty
        if self._front_half is not None:
            fy, fx = np.nonzero((self._front_half > 0.25) & (binm > 0))
            if fx.size:
                pick = rng.integers(0, fx.size, min(n_front, fx.size))
                front_pts = np.stack([fx[pick], fy[pick]], axis=1).astype(np.float32) * 2.0

        m = cv2.moments(binm, binaryImage=True)
        centroid = (m["m10"] / m["m00"] * 2.0, m["m01"] / m["m00"] * 2.0)
        return edge_pts, front_pts, centroid
