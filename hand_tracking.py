"""Hand landmark tracking, nose location and gesture recognition.

Uses the MediaPipe *Tasks* API (HandLandmarker + FaceDetector). Model files are
downloaded once into ./models on first run.

Gestures
--------
SEAL       index + middle fingers together at the nose    -> disappear (Itachi style)
OPEN_PALM  all four fingers extended                      -> reappear
FIST       no fingers extended                            -> pause effects
PEACE      index + middle extended, ring + pinky curled   -> toggle particles
POINT      index only (not at the nose)                   -> no action
"""

from __future__ import annotations

import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_DIR = Path(__file__).resolve().parent / "models"

HAND_MODEL_FILE = "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
FACE_MODEL_FILE = "blaze_face_short_range.tflite"
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                  "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# A fingertip must be within this fraction of the face width from the nose.
SEAL_TOUCH_RATIO = 0.40

ACTION_GESTURES = ("SEAL", "OPEN_PALM", "FIST", "PEACE")
_PRIORITY = ["SEAL", "PEACE", "OPEN_PALM", "FIST", "POINT"]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def load_model_bytes(filename: str, url: str) -> bytes:
    """Return model bytes, downloading the file into ./models on first use."""
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / filename
    if not path.exists() or path.stat().st_size == 0:
        print(f"[models] Downloading {filename} ...")
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out)
            tmp.replace(path)
        except Exception as exc:  # noqa: BLE001
            if tmp.exists():
                tmp.unlink()
            raise RuntimeError(
                f"Could not download {filename}.\n  URL: {url}\n  Reason: {exc}\n"
                f"Download it manually and place it in: {MODEL_DIR}"
            ) from exc
    return path.read_bytes()


def make_mp_image(frame_bgr: np.ndarray) -> mp.Image:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


# --------------------------------------------------------------------------- #
# Gesture classification
# --------------------------------------------------------------------------- #
def _dist(a, b) -> float:
    return float(np.linalg.norm(a - b))


def _extension_ratio(pts, tip, pip) -> float:
    """>1 means the fingertip is farther from the wrist than its middle joint."""
    return _dist(pts[tip], pts[0]) / (_dist(pts[pip], pts[0]) + 1e-6)


def classify_gesture(pts: np.ndarray, nose=None, face_width=None) -> str | None:
    index_r = _extension_ratio(pts, 8, 6)
    middle_r = _extension_ratio(pts, 12, 10)
    index = index_r > 1.12
    middle = middle_r > 1.12
    ring = _extension_ratio(pts, 16, 14) > 1.12
    pinky = _extension_ratio(pts, 20, 18) > 1.12
    others_curled = not (middle or ring or pinky)

    # Seal: index + middle extended, ring + pinky curled, fingertips at the nose.
    # Checked first (and slightly forgiving on extension, since the fingers point
    # along the face and are a little foreshortened).
    if nose is not None and face_width and not ring and not pinky \
            and index_r > 1.0 and middle_r > 1.0:
        mid = (pts[8] + pts[12]) * 0.5
        d = min(_dist(pts[8], nose), _dist(pts[12], nose), _dist(mid, nose))
        if d < SEAL_TOUCH_RATIO * face_width:
            return "SEAL"

    if index and others_curled:
        return "POINT"
    if index and middle and not ring and not pinky:
        return "PEACE"
    n_four = int(index) + int(middle) + int(ring) + int(pinky)
    if n_four == 4:
        return "OPEN_PALM"
    if n_four == 0:
        return "FIST"
    return None


def dominant_gesture(hands: list["Hand"]) -> str | None:
    found = {h.gesture for h in hands if h.gesture}
    for g in _PRIORITY:
        if g in found:
            return g
    return None


class GestureStabilizer:
    """Fires an action once a gesture was held continuously for `hold_seconds`.

    The gesture must be released (or changed) before it can fire again, so a
    held fist toggles pause exactly once instead of flickering.
    """

    def __init__(self, hold_seconds: float = 0.6, dropout_grace: float = 0.3):
        self.hold = hold_seconds
        self.grace = dropout_grace
        self._cand = None
        self._start = 0.0
        self._last_seen = 0.0
        self._fired = False
        self.progress = 0.0

    def update(self, gesture: str | None, now: float):
        """Returns (fired_gesture_or_None, hold_progress 0..1)."""
        actionable = gesture if gesture in ACTION_GESTURES else None
        if actionable is None:
            if self._cand is not None and now - self._last_seen > self.grace:
                self._cand, self._fired, self.progress = None, False, 0.0
            return None, self.progress

        self._last_seen = now
        if actionable != self._cand:
            self._cand, self._start, self._fired = actionable, now, False
        elapsed = now - self._start
        self.progress = min(elapsed / self.hold, 1.0)
        if elapsed >= self.hold and not self._fired:
            self._fired = True
            return actionable, 1.0
        return None, self.progress

    @property
    def candidate(self):
        return self._cand


# --------------------------------------------------------------------------- #
# Trackers
# --------------------------------------------------------------------------- #
@dataclass
class Hand:
    points: np.ndarray  # (21, 2) pixel coordinates
    gesture: str | None


class HandTracker:
    def __init__(self, max_hands: int = 2):
        base = mp_python.BaseOptions(
            model_asset_buffer=load_model_bytes(HAND_MODEL_FILE, HAND_MODEL_URL))
        options = vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, mp_image: mp.Image, ts_ms: int, nose=None, face_width=None) -> list[Hand]:
        w, h = mp_image.width, mp_image.height
        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        hands = []
        for lms in result.hand_landmarks:
            pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)
            hands.append(Hand(pts, classify_gesture(pts, nose, face_width)))
        return hands

    @staticmethod
    def draw(frame: np.ndarray, hands: list[Hand]) -> None:
        for hand in hands:
            p = hand.points.astype(int)
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, tuple(p[a]), tuple(p[b]), (0, 0, 0), 4, cv2.LINE_AA)
                cv2.line(frame, tuple(p[a]), tuple(p[b]), (140, 255, 80), 2, cv2.LINE_AA)
            for i, (x, y) in enumerate(p):
                tip = i in (4, 8, 12, 16, 20)
                cv2.circle(frame, (x, y), 5 if tip else 3, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 4 if tip else 2, (60, 200, 255) if tip else (255, 255, 255),
                           -1, cv2.LINE_AA)


class NoseLocator:
    """Finds the nose tip with MediaPipe's BlazeFace detector.

    When a finger covers the nose the detector can briefly lose the face, so
    the last known position is remembered for `memory_seconds`.
    """

    def __init__(self, memory_seconds: float = 1.0):
        base = mp_python.BaseOptions(
            model_asset_buffer=load_model_bytes(FACE_MODEL_FILE, FACE_MODEL_URL))
        options = vision.FaceDetectorOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=0.5,
        )
        self._detector = vision.FaceDetector.create_from_options(options)
        self.memory = memory_seconds
        self._nose = None
        self._face_w = None
        self.eyes = None  # (2, 2) smoothed eye centres in pixels
        self._last_seen = -1e9

    def locate(self, mp_image: mp.Image, ts_ms: int, now: float):
        """Returns (nose_xy | None, face_width | None, face_visible_now)."""
        w, h = mp_image.width, mp_image.height
        result = self._detector.detect_for_video(mp_image, ts_ms)
        best = None
        for det in result.detections:
            if best is None or det.bounding_box.width > best.bounding_box.width:
                best = det

        visible = best is not None and len(best.keypoints) > 2
        if visible:
            kp = best.keypoints[2]  # 0 R-eye, 1 L-eye, 2 nose tip, 3 mouth, 4/5 ears
            nose = np.array([kp.x * w, kp.y * h], dtype=np.float32)
            face_w = float(best.bounding_box.width)
            eyes = np.array([[best.keypoints[i].x * w, best.keypoints[i].y * h] for i in (0, 1)],
                            dtype=np.float32)
            if self._nose is None or now - self._last_seen > self.memory:
                self._nose, self._face_w, self.eyes = nose, face_w, eyes
            else:
                self._nose = 0.6 * nose + 0.4 * self._nose
                self._face_w = 0.6 * face_w + 0.4 * self._face_w
                self.eyes = 0.6 * eyes + 0.4 * self.eyes
            self._last_seen = now

        if self._nose is not None and now - self._last_seen <= self.memory:
            return self._nose, self._face_w, visible
        return None, None, visible
