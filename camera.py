"""Webcam access.

Opens the first working camera (DirectShow first on Windows, which starts fast
and supports MJPG/720p), mirrors the image so it behaves like a mirror, and
downsizes it to a width that is cheap enough for real-time processing.
"""

from __future__ import annotations

import sys

import cv2


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(self, index: int = 0, request_size=(1280, 720), process_width: int = 960):
        self.process_width = process_width
        self.cap = self._open(index, request_size)
        for _ in range(5):  # let auto-exposure settle a little
            self.cap.read()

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

    def read(self):
        """Return a mirrored BGR frame (or None if the grab failed)."""
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        if w > self.process_width:
            new_h = int(round(h * self.process_width / w))
            frame = cv2.resize(frame, (self.process_width, new_h), interpolation=cv2.INTER_AREA)
        return frame

    def release(self):
        self.cap.release()
