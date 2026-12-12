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

MODELS = {
    # Small and fast (a few ms on most CPUs). Output orientation is auto-calibrated.
    "fast": ("selfie_segmenter.tflite",
             "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_segmenter/float16/latest/selfie_segmenter.tflite"),
    # Better edges, but ~10x slower on many laptops.
    "accurate": ("selfie_multiclass_256x256.tflite",
                 "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                 "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"),
}


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class PersonSegmenter:
    def __init__(self, model: str = "fast", input_width: int = 256, min_blob_fraction: float = 0.004):
        self.model = model
        filename, url = MODELS[model]
        base = mp_python.BaseOptions(model_asset_buffer=load_model_bytes(filename, url))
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

        # The light model's mask polarity is verified at runtime (see calibrate()).
        self.invert = False
        self.calibrated = model != "fast"
        self._vote = 0
        self._saturated_frames = 0

    def reset(self):
        self._prev = None

    def segment(self, frame_bgr: np.ndarray, ts_ms: int, out_size=None) -> np.ndarray:
        """Return a float32 mask in [0, 1] (1 = person) of size out_size=(w, h).

        Defaults to the frame size. Asking for a smaller mask is faster."""
        h, w = frame_bgr.shape[:2]
        iw = self.input_width
        ih = int(round(iw * h / w))
        small = cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_AREA)

        result = self._segmenter.segment_for_video(make_mp_image(small), ts_ms)
        masks = result.confidence_masks
        first = np.squeeze(masks[0].numpy_view())
        person = (1.0 - first) if len(masks) > 1 else first
        person = person.astype(np.float32)
        if self.invert:
            person = 1.0 - person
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

        ow, oh = out_size if out_size else (w, h)
        mask = cv2.resize(soft, (ow, oh), interpolation=cv2.INTER_LINEAR)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.0 if ow < w else 1.5)
        return mask.astype(np.float32, copy=False)

    # ------------------------------------------------------------------ #
    def calibrate(self, mask: np.ndarray, nose_xy, person_visible: bool):
        """Make sure 1 really means "person" for the light model.

        * A detected face means a person is there, so the mask at the nose must be
          high. If it is low several times in a row, the polarity is flipped.
        * Fallback: if the whole frame is "person" for ~2 s while no face or hand is
          visible, the polarity is flipped as well.

        `mask` and `nose_xy` must use the same coordinate system (same resolution).
        """
        if self.calibrated:
            return
        flipped = False
        if nose_xy is not None:
            x, y = int(nose_xy[0]), int(nose_xy[1])
            h, w = mask.shape
            if 2 <= x < w - 2 and 2 <= y < h - 2:
                v = float(mask[y - 2:y + 3, x - 2:x + 3].mean())
                if v > 0.7:
                    self._vote += 1
                elif v < 0.3:
                    self._vote -= 1
                if self._vote >= 8:
                    self.calibrated = True
                    print("[segmentation] mask orientation verified")
                elif self._vote <= -8:
                    flipped = True
        if not person_visible and self.area_fraction > 0.9:
            self._saturated_frames += 1
            if self._saturated_frames > 60:
                flipped = True
        else:
            self._saturated_frames = 0
        if flipped:
            self.invert = not self.invert
            self.calibrated = True
            self._prev = None
            self._vote = 0
            self._saturated_frames = 0
            print(f"[segmentation] mask orientation corrected (invert={self.invert})")
