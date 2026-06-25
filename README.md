# PTZ Tracker Pro

[![CI](https://github.com/eoinlane98/PTZ-Tracker-Pro/actions/workflows/ci.yml/badge.svg)](https://github.com/eoinlane98/PTZ-Tracker-Pro/actions/workflows/ci.yml)

Auto-tracking for Panasonic AW-series PTZ cameras (built against the **AW-UE150**;
the AW HTTP protocol is shared across AW-HE/UE models). It keeps a subject centered
in frame by closing a loop: **video → detect subject → measure offset from center →
PID controller → pan/tilt/zoom speed commands** back to the camera.

## Demos

**Tracking real footage — before → after** (left: raw clip; right: the live tracker
overlay with detection box, aim reticle, framing guide, and pan/tilt/zoom meters):

Keynote speaker walking across a stage (static wide shot). The yellow **ZONE** box is
the tracking region — foreground audience members are outside it, so the lock stays on
the on-stage presenter:

![Keynote speaker on a stage, before and after tracking](docs/demos/stage_before_after.gif)

Busy 4K desk close-up:

![Desk close-up clip, before and after tracking](docs/demos/desk_before_after.gif)

**Live preview overlay** (built-in simulator — target box, center reticle, lead-shifted
aim marker, velocity arrow, the zoom-to-size framing guide, and pan/tilt/zoom meters):

![Live tracker preview](docs/demos/preview_sim.gif)

<sub>Stage clip: free stock footage from
[Pexels](https://www.pexels.com/video/engaging-business-presentation-by-a-speaker-34917491/)
(free for commercial use). Desk clip is the author's own. Regenerate with
`python tools/make_demos.py --stage <clip> --desk <clip>`; static stills live in
`docs/screenshots/` (`python tools/make_screenshots.py`).</sub>

## Features

- **Closed-loop PTZ tracking** — keeps the subject centered (or lead-framed) via PID
  pan/tilt/zoom over the AW HTTP protocol.
- **Speed-adaptive tracking** — velocity feedforward drives the camera faster as the
  presenter speeds up and eases as they slow, instead of always lagging behind.
- **Smoothing + prediction** — an alpha-beta filter smooths jittery detection boxes and
  predicts the subject between detections, so detection can run slower than the control
  loop (CPU-friendly) and brief occlusions are coasted through (`track.detect_hz`).
- **Lead framing** — biases the aim point in the direction of travel so a walking
  subject has room ahead of them (`track.lead_gain`).
- **Tracking zone** — restrict tracking to a stage region (`track.roi`) and/or drop
  too-close detections (`track.max_box_height`), so foreground **audience members don't
  steal the lock** from the on-stage presenter.
- **Pan/tilt soft limits** — never drive past configured bounds (`track.pan_limits` /
  `track.tilt_limits`); the camera eases to a smooth stop near a limit and can still
  move back toward center. Keeps the shot from panning off-stage.
- **Zoom-to-size auto-zoom** — holds the subject at a constant fraction of frame height
  by driving zoom, so framing stays consistent as they move toward/away from the camera
  (`controller.target_size`; off by default). The preview draws the target-framing guide.
- **Manual-override auto-pause** — detects when the camera is driven from the AW-RP150
  (or web GUI) by watching its reported position, and suspends tracking until manual
  input stops (`track.override_enabled`). No fighting over the head.
- **Live preview window** — `--preview`: overlay with target box, reticle, aim point,
  velocity arrow, and pan/tilt meters. Hotkeys: `q` quit, `space`/`m` toggle pause.
- **Runs with no hardware** — built-in closed-loop simulator for development/tuning.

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
python -m ptztrack run --config config.toml --preview   # live overlay window
# preview the tuning with no hardware:
python -m ptztrack sim --config presets/stage_presenter.toml --preview
```

This preset favors broadcast-smooth motion: pan carries a small integral term so the
camera doesn't trail a walking subject, tilt is gentle with a wide dead-zone (standing
height barely changes), moves are slew-limited, and `largest`-box selection keeps the
lock on the on-stage presenter rather than a stray audience head.

### Evaluate detection on a video file (no camera)

Run the real detector + tracker over a recorded clip and get an annotated video plus
metrics — the way to validate the **detection** half without hardware:

```bash
pip install -e ".[yolo]"     # YOLO strongly recommended over HOG for real footage
python -m ptztrack eval --input clip.mov --output annotated.mp4 --detector yolo
```

It downscales (even 4K) to a working width, runs detection every frame, and reports
detection rate, active-track rate (higher — the filter predicts through gaps),
processing fps, and motion smoothness.

**Compare model sizes** to pick the recall/speed sweet spot for your scene:

```bash
python -m ptztrack eval --input clip.mov --compare   # sweeps yolov8 n / s / m
```

Findings on free stock test clips (CPU, no GPU):

| clip | yolov8n | yolov8s | yolov8m |
|---|---|---|---|
| keynote speaker, static wide stage shot | 100% @ 18 fps | 100% @ 9 fps | 100% @ 4 fps |
| busy 4K desk close-up | ~65% @ 15 fps | — | — |
| (HOG, any real footage) | ~3% | | |

Takeaway: **use YOLO** (HOG is a zero-install fallback only), and on a clear single
subject **yolov8n is plenty** — it hits 100% at real-time on CPU, so the larger models
just cost speed. Step up to `s`/`m` only when `n`'s detection rate drops on harder scenes.

**With the tracking zone** (`track.roi`) excluding the foreground audience, re-running
the sweep on the stage clip gives *presenter-specific* numbers:

| model | presenter detect% | track% | fps |
|---|---|---|---|
| yolov8n | 100% | 100% | 17 |
| yolov8s | 100% | 100% | 8 |
| yolov8m | 100% | 100% | 4 |

So on this clip **yolov8n + the zone holds the presenter 100% of frames at real-time** —
no need for a bigger model. (HOG, the zero-install fallback, manages ~67% detection /
~95% track here thanks to the prediction filter, but YOLO is the clear choice.)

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

- RTSP / NDI video sources alongside the capture card.
- Re-ID so the lock survives the subject being fully occluded and reappearing.
- On-camera verification + tuning of the manual-override position thresholds.

## Tests

```bash
pip install -e ".[dev]" && pytest
```
