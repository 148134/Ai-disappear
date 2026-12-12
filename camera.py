"""Webcam access.

A background thread grabs frames continuously (mirror + downsize happen there
too), so the main loop never blocks on the camera driver and always gets the
newest frame. `source_fps` reports how fast the camera really delivers frames.
"""

from __future__ import annotations

import sys
import threading
import time

import cv2


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(self, index: int = 0, request_size=(1280, 720), process_width: int = 960):
        self.process_width = process_width
        self.cap = self._open(index, request_size)
        for _ in range(5):  # let auto-exposure settle a little
            self.cap.read()

        self.source_fps = 0.0
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._last_seq = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _backends():
        if sys.platform.startswith("win"):
            return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        return [cv2.CAP_ANY]

    def _open(self, index, request_size):
        indices = [index] + [i for i in range(4) if i != index]
        for idx in indices:
            for backend in self._backends():
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, request_size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, request_size[1])
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, frame = cap.read()
                if ok and frame is not None:
                    print(f"[camera] Opened camera {idx} "
                          f"({frame.shape[1]}x{frame.shape[0]}) backend={backend}")
                    return cap
                cap.release()
        raise CameraError(
            "No webcam could be opened. Close other apps that use the camera "
            "(Teams, Zoom, browser tabs) and check Windows camera privacy settings."
        )

    def _loop(self):
        last = time.perf_counter()
        while self._running:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if w > self.process_width:
                frame = cv2.resize(frame, (self.process_width, int(round(h * self.process_width / w))),
                                   interpolation=cv2.INTER_AREA)
            now = time.perf_counter()
            inst = 1.0 / max(now - last, 1e-4)
            last = now
            self.source_fps = inst if self.source_fps == 0 else 0.9 * self.source_fps + 0.1 * inst
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout: float = 1.0):
        """Block until a NEW frame is available and return it (None on timeout)."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._last_seq or not self._running, timeout)
            if self._seq == self._last_seq:
                return None
            self._last_seq = self._seq
            return self._frame

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()
