# PTZ Tracker Pro

Auto-tracking for Panasonic AW-series PTZ cameras (built against the **AW-UE150**;
the AW HTTP protocol is shared across AW-HE/UE models). It keeps a subject centered
in frame by closing a loop: **video → detect subject → measure offset from center →
PID controller → pan/tilt/zoom speed commands** back to the camera.

## How it fits a real rig

- **Control** is over the camera's IP/control LAN — the same network your web GUI and
  AW-RP150 use. ptztrack sends `aw_ptz` / `aw_cam` HTTP commands; no extra wiring.
- **Video for tracking** (this build, "Option B"): take a feed off your **SDI router
  to a capture card** on the PC. The video source is pluggable, so RTSP/NDI/file can
  be added later.

> **Coexistence with the AW-RP150:** the camera is last-command-wins, so the RP150 and
> ptztrack will fight if both drive at once. Tracking can be suspended at runtime
> (`loop.enabled = False`) — a manual-override hook to wire to the RP150 is on the
> roadmap below.

## Quick start — no hardware needed

The simulator runs the full pipeline against a synthetic, closed-loop "world" (the
subject moves in frame in response to the camera's own pan/tilt), so you can see and
tune tracking with nothing plugged in:

```bash
python -m ptztrack sim --steps 200
```

You'll see the subject's horizontal offset converge toward 0 as the controller
centers it (the `#` marker walks toward the center `|`).

## Run against a real camera

```bash
cp config.example.toml config.toml      # set camera host, capture device, detector
pip install -e .                        # numpy, opencv-python, httpx
python -m ptztrack run --config config.toml
```

### Presets

Scene-tuned configs live in `presets/`. For a single presenter walking a stage:

```bash
cp presets/stage_presenter.toml config.toml   # set camera.host + video.device
python -m ptztrack run --config config.toml
# preview the tuning with no hardware:
python -m ptztrack sim --config presets/stage_presenter.toml
```

This preset favors broadcast-smooth motion: pan carries a small integral term so the
camera doesn't trail a walking subject, tilt is gentle with a wide dead-zone (standing
height barely changes), moves are slew-limited, and `largest`-box selection keeps the
lock on the on-stage presenter rather than a stray audience head.

### Detector on a CPU-only machine (no NVIDIA GPU)

Default is the built-in OpenCV **HOG** person detector — zero extra install, runs on
CPU. For better accuracy you can still use **YOLO** on CPU (`pip install -e ".[yolo]"`,
pulls in CPU torch); it's slower per frame, so keep `detect.scale_width` set. Detection
runs on a frame downscaled to `scale_width` (default 640) and boxes are mapped back to
full resolution — the biggest CPU speedup, with no loss in locating the subject's
center. Detection needn't hit full FPS: the control loop holds between detections.

## AW protocol notes (verified against the Interface Specification)

- Combined pan/tilt speed: `#PTS<pan><tilt>`, each `01`–`99`, **`50` = stop**.
- Zoom speed: `#Z<nn>` (`01` wide … `50` stop … `99` tele).
- URL: `http://<ip>/cgi-bin/aw_ptz?cmd=%23PTS5050&res=1` (`#` → `%23`).
- The head needs **≥ 40 ms between commands** and no HTTP keep-alive; the client
  enforces both and only transmits on change (with a periodic refresh).

## Architecture

```
video source ─▶ detector ─▶ target select ─▶ FrameError ─▶ controller ─▶ camera
 (capture/        (yolo/      (largest/        (offset from   (PID +       (aw http /
  synthetic)       hog/        most_central/    center)        deadzone,    mock)
                   blob)       locked)                         slew, clamp)
```

Each stage is swappable via `config.toml`. The control law (`track/controller.py`) and
the AW encoder (`camera/aw.py`) are pure and unit-tested; `tests/test_closed_loop.py`
proves the whole loop converges with no hardware.

## Roadmap

- Manual-override integration (auto-pause when the RP150 sends manual moves).
- Live preview window with the target box + center reticle.
- RTSP / NDI video sources alongside the capture card.
- Zoom-to-size framing and smoothing presets per scene.

## Tests

```bash
pip install -e ".[dev]" && pytest
```
