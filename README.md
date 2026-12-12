# AI Gesture Camera - Disappearing Effect

A real-time computer-vision experiment in pure Python. It opens your webcam in an
OpenCV window, tracks your hands, segments your body and makes you disappear
(revealing the real, previously captured background) with a particle
disintegration effect.

## Setup (Windows)

```powershell
cd AI_Gesture_Camera
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

On first run three small MediaPipe models (~15 MB total) are downloaded into `models/`.
If the download fails, the error prints the URL; save the file into `models/` manually.

## How to use

1. Start `main.py` and **step out of the camera view**. Keep the camera still.
   After ~3 s of an empty, still scene the background is captured automatically
   (press `B` to capture immediately).
2. Walk back into the frame.
3. Put your **index finger on your nose** and hold for ~0.6 s - you dissolve from head to feet.
4. Show an **open palm** to come back.

| Gesture | Action |
|---|---|
| Index finger touching nose | Disappear |
| Open palm | Reappear |
| Closed fist | Pause / resume effects |
| Peace sign | Toggle particles |

| Key | Action |
|---|---|
| `B` | Capture background (while scanning: capture now; otherwise: re-scan) |
| `D` | Disappear |
| `R` | Reappear |
| `P` | Pause / resume effects |
| `T` | Toggle particles |
| `Q` / `Esc` | Quit |

A gesture must be held continuously for 0.6 s and released before it can fire again.

## Files

| File | Responsibility |
|---|---|
| `main.py` | Main loop, HUD, keyboard + gesture actions |
| `camera.py` | Webcam opening, mirroring, resizing |
| `hand_tracking.py` | Hand landmarks, nose location, gesture classification, hold-time stabilizer, model download |
| `segmentation.py` | Person segmentation mask with temporal smoothing and blob cleanup |
| `disappearance.py` | Background capture + dissolve/reappear compositing, glow, exposure matching |
| `particle_effect.py` | Vectorised particle system |

## Tips for a convincing result

* Mount or prop the camera so it cannot move after the background is captured.
* Even lighting helps; if your webcam allows it, turn off auto-exposure / auto-focus.
* Don't leave anything in the scene that moves (curtains, screens, pets).
* Frame rate too low? Lower `PROCESS_WIDTH` in `main.py` (e.g. 640).
* Wrong camera? Change `CAMERA_INDEX` in `main.py`.
* Nose gesture too strict or too loose? Adjust `NOSE_TOUCH_RATIO` in `hand_tracking.py`.
* `cv2.imshow` errors: you may have both `opencv-python` and `opencv-contrib-python`
  installed. Run `pip uninstall opencv-python opencv-contrib-python -y` then
  `pip install opencv-contrib-python`.
