"""AI Gesture Camera - Disappearing Effect.

Run:  python main.py

Keys:  B background   D disappear   R reappear   P pause   T particles   F perf   Q quit
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import cv2
import numpy as np

from camera import Camera, CameraError
from disappearance import BackgroundCapturer, DisappearanceEffect
from hand_tracking import (GestureStabilizer, HandTracker, NoseLocator,
                           dominant_gesture, make_mp_image)
from particle_effect import CrowSwarm, ParticleSystem, draw_sharingan
from segmentation import PersonSegmenter

# ----------------------------- configuration ------------------------------ #
CAMERA_INDEX = 0
PROCESS_WIDTH = 960          # lower (e.g. 640) if the frame rate is too low
GESTURE_HOLD_SECONDS = 0.6   # how long a gesture must be held to trigger
SEGMENTATION_MODEL = "fast"  # "fast" (light model) or "accurate" (better edges, much slower)
FACE_EVERY_N_FRAMES = 2      # nose/face detection is cheap but doesn't need every frame
WINDOW = "AI Gesture Camera"
FONT = cv2.FONT_HERSHEY_SIMPLEX

GESTURE_LABELS = {
    "SEAL": "SEAL (2 fingers on nose)",
    "OPEN_PALM": "OPEN PALM",
    "FIST": "CLOSED FIST",
    "PEACE": "PEACE SIGN",
    "POINT": "POINTING",
}


# ------------------------------- profiling -------------------------------- #
class Timings:
    """Exponential moving average of per-stage times in milliseconds."""

    def __init__(self):
        self.ms = {}

    def add(self, name, value):
        old = self.ms.get(name)
        self.ms[name] = value if old is None else 0.9 * old + 0.1 * value

    def get(self, name):
        return self.ms.get(name, 0.0)


def draw_timings(img, t: Timings, source_fps: float):
    h, w = img.shape[:2]
    rows = [
        ("camera wait", t.get("camera wait")),
        ("segmentation*", t.get("segment")),
        ("hands + face", t.get("hands")),
        ("model wait", t.get("model wait")),
        ("compose", t.get("compose")),
        ("particles", t.get("particles")),
        ("draw + show", t.get("show")),
    ]
    work = (max(t.get("segment"), t.get("hands")) + t.get("compose")
            + t.get("particles") + t.get("show"))
    stages = {
        "AI models": max(t.get("segment"), t.get("hands")),
        "compose": t.get("compose"),
        "particles": t.get("particles"),
        "draw + show": t.get("show"),
    }
    if t.get("camera wait") > max(12.0, 0.5 * work):
        verdict = f"CAMERA-limited ({source_fps:.0f} fps source)"
    else:
        verdict = f"slowest: {max(stages, key=stages.get)}"

    x0, y0 = w - 262, 34
    darken_rect(img, x0 - 8, y0 - 6, w - 8, y0 + 18 * (len(rows) + 3), 0.35)
    put_text(img, "PERFORMANCE (F)", (x0, y0 + 10), 0.45, (160, 255, 160))
    put_text(img, f"camera source  {source_fps:5.1f} fps", (x0, y0 + 28), 0.45, (200, 200, 200))
    for i, (name, val) in enumerate(rows):
        put_text(img, f"{name:<14}{val:6.1f} ms", (x0, y0 + 46 + 18 * i), 0.45)
    put_text(img, verdict, (x0, y0 + 46 + 18 * len(rows)), 0.45, (90, 215, 255))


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
        state = f"{effect.status} {effect.display_percent}%"
        if effect.paused:
            state = f"PAUSED ({state})"
        put_text(img, f"EFFECT: {state}", (18, 54), 0.55, (90, 215, 255))
    label = GESTURE_LABELS.get(gesture, "none")
    put_text(img, f"GESTURE: {label}", (18, 78), 0.55)
    progress_bar(img, 18, 88, 200, 8, hold_progress, (90, 255, 160))
    put_text(img, f"PARTICLES: {'ON' if particles.enabled else 'OFF'} ({particles.count})",
             (18, 116), 0.55)
    put_text(img, f"{fps:4.1f} FPS", (w - 100, 24), 0.55, (200, 255, 200))

    darken_rect(img, 0, h - 52, w, h, 0.35)
    put_text(img, "2 fingers on nose: vanish | Open palm: reappear | Fist: pause | Peace: particles",
             (14, h - 32), 0.5, (230, 230, 230))
    put_text(img, "B background  D vanish  R reappear  P pause  T particles  F perf  Q quit",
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
        segmenter = PersonSegmenter(SEGMENTATION_MODEL)
    except RuntimeError as exc:
        print(f"[error] {exc}")
        cam.release()
        return 1

    capturer = BackgroundCapturer()
    effect = DisappearanceEffect()
    particles = ParticleSystem((h, w))
    swarm = CrowSwarm((h, w))
    stabilizer = GestureStabilizer(GESTURE_HOLD_SECONDS)

    pool = ThreadPoolExecutor(max_workers=1)  # segmentation runs beside hand/face tracking
    timings = Timings()
    show_perf = True
    frame_idx = 0
    nose_state = (None, None, False)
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

    def run_segmentation(frame, ts):
        t = perf_counter()
        mask = segmenter.segment(frame, ts, out_size=(w // 2, h // 2))
        return mask, (perf_counter() - t) * 1000.0

    def show_toast(text, seconds=1.6):
        nonlocal toast, toast_until
        toast, toast_until = text, time.monotonic() + seconds

    def start_scan():
        nonlocal mode
        capturer.restart()
        segmenter.reset()
        particles.clear()
        swarm.clear()
        effect.progress = effect.target = 0.0
        effect.charging = False
        effect.red = effect.eye_amount = 0.0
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
        show_toast("Genjutsu...")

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
        t_cam = perf_counter()
        frame = cam.read()
        timings.add("camera wait", (perf_counter() - t_cam) * 1000.0)
        if frame is None:
            failures += 1
            if failures > 5:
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

        # ---- computer vision: segmentation (worker thread) || face + hands ---
        mp_image = make_mp_image(frame)
        seg_future = pool.submit(run_segmentation, frame, ts)

        t_h = perf_counter()
        if frame_idx % FACE_EVERY_N_FRAMES == 0:
            nose_state = nose_locator.locate(mp_image, ts, now)
        frame_idx += 1
        nose, face_w, face_visible = nose_state
        hands = hand_tracker.detect(mp_image, ts, nose, face_w)
        timings.add("hands", (perf_counter() - t_h) * 1000.0)

        t_w = perf_counter()
        mask, seg_ms = seg_future.result()
        timings.add("segment", seg_ms)
        timings.add("model wait", (perf_counter() - t_w) * 1000.0)

        if not segmenter.calibrated:
            nose_half = None if (nose is None or not face_visible) else (nose[0] * 0.5, nose[1] * 0.5)
            segmenter.calibrate(mask, nose_half, face_visible or bool(hands))

        gesture = dominant_gesture(hands)
        fired, hold_progress = stabilizer.update(gesture, now)

        # ---- gesture actions ------------------------------------------------
        if fired and mode == "LIVE":
            if fired == "SEAL":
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
            t_c = perf_counter()
            out = effect.compose(frame, mask)
            timings.add("compose", (perf_counter() - t_c) * 1000.0)
            t_p = perf_counter()

            # Sharingan eyes: drawn over the dimmed scene, fading as the head dissolves.
            if (effect.eye_amount > 0.01 and nose is not None and face_w
                    and nose_locator.eyes is not None):
                spin = now * (3.0 + 6.0 * effect.eye_amount)
                for eye in nose_locator.eyes:
                    a_eye = effect.eye_amount * (1.0 - effect.person_alpha_at(eye[0], eye[1]))
                    draw_sharingan(out, eye, 0.065 * face_w, spin, a_eye)

            if particles.enabled and not effect.paused:
                if effect.charging:       # red embers gather around the body
                    k = effect.charge_t / effect.CHARGE_SECONDS
                    edge_pts, _, centroid = effect.sample_emitters(80, 0)
                    particles.emit(edge_pts, particles.stochastic_count(40 + 260 * k, dt), centroid,
                                   speed=(10, 60), life=(0.6, 1.4), wind=(0, -70))
                elif effect.moving:
                    edge_pts, front_pts, centroid = effect.sample_emitters(80, 220)
                    particles.emit(front_pts, particles.stochastic_count(500, dt), centroid)
                    particles.emit(edge_pts, particles.stochastic_count(180, dt), centroid)
                    if effect.target == 1.0:  # body bursts into crows
                        swarm.emit(front_pts, swarm.stochastic_count(85, dt), centroid)
            if not effect.paused:
                particles.update(dt)
                swarm.update(dt)
            particles.render(out)
            swarm.render(out)
            timings.add("particles", (perf_counter() - t_p) * 1000.0)

        # ---- overlays -------------------------------------------------------
        t_s = perf_counter()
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
        if show_perf:
            draw_timings(out, timings, cam.source_fps)

        cv2.imshow(WINDOW, out)
        key = cv2.waitKey(1) & 0xFF
        timings.add("show", (perf_counter() - t_s) * 1000.0)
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
        elif key in (ord("f"), ord("F")):
            show_perf = not show_perf

    pool.shutdown(wait=False)
    cam.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
