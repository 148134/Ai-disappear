"""Human segmentation with MediaPipe ImageSegmenter (selfie multiclass model).

The model outputs one confidence mask per class (background, hair, body-skin,
face-skin, clothes, accessories). The person is simply "not background".

To keep the mask stable (no flicker, no stray blobs) it is:
  1. segmented on a downscaled frame (fast),
  2. blended over time with a motion-adaptive filter,
  3. contrast-stretched into a soft edge,
  4. cleaned of tiny disconnected blobs,
  5. upscaled and lightly blurred.
"""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from hand_tracking import load_model_bytes, make_mp_image

MODEL_FILE = "selfie_multiclass_256x256.tflite"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite")


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class PersonSegmenter:
    def __init__(self, input_width: int = 256, min_blob_fraction: float = 0.004):
        base = mp_python.BaseOptions(model_asset_buffer=load_model_bytes(MODEL_FILE, MODEL_URL))
        options = vision.ImageSegmenterOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self.input_width = input_width
        self.min_blob_fraction = min_blob_fraction
        self._prev = None
        self._kernel = np.ones((5, 5), np.uint8)
        self.area_fraction = 0.0  # share of the frame covered by the person

    def reset(self):
        self._prev = None

    def segment(self, frame_bgr: np.ndarray, ts_ms: int) -> np.ndarray:
        """Return a float32 mask (H, W) in [0, 1]: 1 = person."""
        h, w = frame_bgr.shape[:2]
        iw = self.input_width
        ih = int(round(iw * h / w))
        small = cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_AREA)

        result = self._segmenter.segment_for_video(make_mp_image(small), ts_ms)
        masks = result.confidence_masks
        first = np.squeeze(masks[0].numpy_view())
        person = (1.0 - first) if len(masks) > 1 else first
        person = person.astype(np.float32)
        if person.shape != (ih, iw):
            person = cv2.resize(person, (iw, ih), interpolation=cv2.INTER_LINEAR)

        # Motion-adaptive temporal smoothing: calm areas are averaged heavily
        # (no flicker), areas that really change follow the new mask quickly.
        if self._prev is None:
            self._prev = person.copy()
        else:
            alpha = np.clip(0.30 + 2.0 * np.abs(person - self._prev), 0.0, 1.0)
            self._prev += alpha * (person - self._prev)
        smooth = self._prev

        soft = smoothstep((smooth - 0.35) / 0.30)

        # Remove small disconnected blobs (noise, background clutter).
        binary = (soft > 0.5).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if n > 1:
            keep_ids = stats[:, cv2.CC_STAT_AREA] >= self.min_blob_fraction * ih * iw
            keep_ids[0] = False
            keep = keep_ids[labels].astype(np.uint8)
            keep = cv2.dilate(keep, self._kernel)
            soft = soft * keep
            self.area_fraction = float((keep_ids[labels]).mean())
        else:
            soft = soft * 0.0
            self.area_fraction = 0.0

        mask = cv2.resize(soft, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.5)
        return mask.astype(np.float32, copy=False)
