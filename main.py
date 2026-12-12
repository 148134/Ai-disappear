"""AI Gesture Camera - Disappearing Effect.

Run:  python main.py

Keys:  B background   D disappear   R reappear   P pause   T particles   Q quit
"""

from __future__ import annotations

import sys
import time

import cv2
import numpy as np

from camera import Camera, CameraError
from disappearance import BackgroundCapturer, DisappearanceEffect
from hand_tracking import (GestureStabilizer, HandTracker, NoseLocator,
                           dominant_gesture, make_mp_image)
from particle_effect import ParticleSystem
from segmentation import PersonSegmenter

# ----------------------------- configuration ------------------------------ #
CAMERA_INDEX = 0
PROCESS_WIDTH = 640          # lower (e.g. 640) if the frame rate is too low
GESTURE_HOLD_SECONDS = 0.6   # how long a gesture must be held to trigger
WINDOW = "AI Gesture Camera"
FONT = cv2.FONT_HERSHEY_SIMPLEX

GESTURE_LABELS = {
    "SILENCE": "SILENCE (finger on nose)",
    "OPEN_PALM": "OPEN PALM",
    "FIST": "CLOSED FIST",
    "PEACE": "PEACE SIGN",
    "POINT": "POINTING",
}


# ------------------------------- drawing ---------------------------------- #
def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def centered_text(img, text, y, scale=0.9, color=(255, 255, 255), thick=2):
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, thick)
    put_text(img, text, ((img.shape[1] - tw) // 2, y), scale, color, thick)


def darken_rect(img, x0, y0, x1, y1, factor=0.4):
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * factor).astype(np.uint8)


def progress_bar(img, x, y, w, h, value, color):
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), -1)
    cv2.rectangle(img, (x, y), (x + int(w * np.clip(value, 0, 1)), y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 1)


def draw_scanning_overlay(img, capturer: BackgroundCapturer):
    h, w = img.shape[:2]
    darken_rect(img, 0, 0, w, h, 0.55)
    centered_text(img, "STEP OUT OF THE CAMERA VIEW", h // 2 - 50, 1.1, (80, 220, 255), 3)
    centered_text(img, capturer.message, h // 2, 0.8)
    bar_w = int(w * 0.5)
    progress_bar(img, (w - bar_w) // 2, h // 2 + 30, bar_w, 18, capturer.progress, (90, 215, 255))
    centered_text(img, "Keep the camera still and the scene empty. Press B to capture right now.",
                  h // 2 + 85, 0.55, (210, 210, 210), 1)


def draw_hud(img, mode, effect, gesture, hold_progress, particles, fps, toast):
    h, w = img.shape[:2]
    darken_rect(img, 8, 8, 330, 136, 0.35)
    put_text(img, f"MODE: {mode}", (18, 30), 0.55, (160, 255, 160))
    if mode == "LIVE":
        state = f"{effect.status} {int(effect.progress * 100)}%"
        if effect.paused:
            state = f"PAUSED ({state})"
        put_text(img, f"EFFECT: {state}", (18, 54), 0.55, (90, 215, 255))
    label = GESTURE_LABELS.get(gesture, "none")
    put_text(img, f"GESTURE: {label}", (18, 78), 0.55)
    progress_bar(img, 18, 88, 200, 8, hold_progress, (90, 255, 160))
    put_text(img, f"PARTICLES: {'ON' if particles.enabled else 'OFF'} ({particles.count})",
             (18, 116), 0.55)
    put_text(img, f"{fps:4.1f} FPS", (w - 100, 24), 0.55, (200, 200, 200))

    darken_rect(img, 0, h - 52, w, h, 0.35)
    put_text(img, "Finger on nose: vanish | Open palm: reappear | Fist: pause | Peace: particles",
             (14, h - 32), 0.5, (230, 230, 230))
    put_text(img, "B background  D vanish  R reappear  P pause  T particles  Q quit",
             (14, h - 10), 0.5, (150, 220, 255))

    if toast:
        centered_text(img, toast, 56 if h < 300 else 90, 0.9, (120, 255, 200), 2)


# --------------------------------- main ----------------------------------- #
def main() -> int:
    try:
        cam = Camera(CAMERA_INDEX, process_width=PROCESS_WIDTH)
    except CameraError as exc:
        print(f"[error] {exc}")
        return 1

    first = None
    for _ in range(30):
        first = cam.read()
        if first is not None:
            break
    if first is None:
        print("[error] The camera opened but no frames were received.")
        return 1
    h, w = first.shape[:2]

    print("[init] Loading MediaPipe models (first run downloads them) ...")
    try:
        nose_locator = NoseLocator()
        hand_tracker = HandTracker()
        segmenter = PersonSegmenter()
    except RuntimeError as exc:
        print(f"[error] {exc}")
        cam.release()
        return 1

    capturer = BackgroundCapturer()
    effect = DisappearanceEffect()
    particles = ParticleSystem((h, w))
    stabilizer = GestureStabilizer(GESTURE_HOLD_SECONDS)

    mode = "SCANNING"
    toast, toast_until = "", 0.0
    flash_until = 0.0
    fps = 0.0
    t0 = time.monotonic()
    last_time = t0
    last_ts = -1
    failures = 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, w, h)

    def show_toast(text, seconds=1.6):
        nonlocal toast, toast_until
        toast, toast_until = text, time.monotonic() + seconds

    def start_scan():
        nonlocal mode
        capturer.restart()
        segmenter.reset()
        particles.clear()
        effect.progress = effect.target = 0.0
        effect.paused = False
        mode = "SCANNING"

    def finish_scan():
        nonlocal mode, flash_until
        effect.set_background(capturer.background)
        mode = "LIVE"
        flash_until = time.monotonic() + 0.8
        show_toast("Background captured!", 2.0)

    def do_disappear():
        if mode != "LIVE":
            show_toast("Capture the background first")
            return
        effect.disappear()
        show_toast("Disappearing...")

    def do_reappear():
        if mode != "LIVE":
            return
        effect.reappear()
        show_toast("Reappearing...")

    def do_pause():
        if mode != "LIVE":
            return
        effect.toggle_pause()
        show_toast("Effects PAUSED" if effect.paused else "Effects RESUMED")

    def do_particles():
        particles.enabled = not particles.enabled
        show_toast(f"Particles {'ON' if particles.enabled else 'OFF'}")

    print("[ready] Step out of view so the empty background can be captured. Press Q to quit.")

    while True:
        frame = cam.read()
        if frame is None:
            failures += 1
            if failures > 60:
                print("[error] Lost the camera feed.")
                break
            continue
        failures = 0

        now = time.monotonic()
        dt = min(now - last_time, 0.1)
        last_time = now
        fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-3)) if fps else 1.0 / max(dt, 1e-3)
        ts = max(last_ts + 1, int((now - t0) * 1000))
        last_ts = ts

        # ---- computer vision ------------------------------------------------
        mp_image = make_mp_image(frame)
        mask = segmenter.segment(frame, ts)
        nose, face_w, face_visible = nose_locator.locate(mp_image, ts, now)
        hands = hand_tracker.detect(mp_image, ts, nose, face_w)
        gesture = dominant_gesture(hands)
        fired, hold_progress = stabilizer.update(gesture, now)

        # ---- gesture actions ------------------------------------------------
        if fired and mode == "LIVE":
            if fired == "SILENCE":
                do_disappear()
            elif fired == "OPEN_PALM":
                do_reappear()
            elif fired == "FIST":
                do_pause()
            elif fired == "PEACE":
                do_particles()

        # ---- scene ----------------------------------------------------------
        if mode == "SCANNING":
            capturer.update(frame, segmenter.area_fraction, face_visible or bool(hands), now)
            out = frame
            if capturer.done:
                finish_scan()
        else:
            effect.update(dt)
            out = effect.compose(frame, mask)

            if particles.enabled and not effect.paused:
                if effect.moving:
                    edge_pts, front_pts, centroid = effect.sample_emitters(80, 220)
                    particles.emit(front_pts, particles.stochastic_count(600, dt), centroid)
                    particles.emit(edge_pts, particles.stochastic_count(260, dt), centroid)
                elif effect.progress > 0.98:  # fully invisible: faint floating shimmer
                    edge_pts, _, centroid = effect.sample_emitters(60, 0)
                    particles.emit(edge_pts, particles.stochastic_count(110, dt), centroid,
                                   speed=(8, 40), life=(1.2, 2.6), wind=(10, -35))
            if not effect.paused:
                particles.update(dt)
            particles.render(out)

        # ---- overlays -------------------------------------------------------
        if out is frame:
            out = frame.copy()
        hand_tracker.draw(out, hands)
        if nose is not None:
            c = (int(nose[0]), int(nose[1]))
            cv2.circle(out, c, 4, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(out, c, 3, (255, 160, 60), -1, cv2.LINE_AA)

        if mode == "SCANNING":
            draw_scanning_overlay(out, capturer)
        if now < flash_until:
            a = (flash_until - now) / 0.8
            cv2.addWeighted(out, 1.0 - 0.6 * a, np.full_like(out, 255), 0.6 * a, 0, out)

        shown_toast = toast if now < toast_until else ""
        draw_hud(out, mode, effect, gesture, hold_progress if stabilizer.candidate else 0.0,
                 particles, fps, shown_toast)

        cv2.imshow(WINDOW, out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("b"), ord("B")):
            if mode == "SCANNING":
                capturer.force_capture(frame)
                finish_scan()
            else:
                start_scan()
                show_toast("Step out of view to recapture", 2.0)
        elif key in (ord("d"), ord("D")):
            do_disappear()
        elif key in (ord("r"), ord("R")):
            do_reappear()
        elif key in (ord("p"), ord("P")):
            do_pause()
        elif key in (ord("t"), ord("T")):
            do_particles()

    cam.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
