"""Generate the demo GIFs shown in the README.

GitHub renders animated GIFs inline (it won't autoplay committed .mp4 files), so the
"before -> after" tracking demos and the live-preview clip are produced as optimized
GIFs here.

  python tools/make_demos.py --stage path/to/stage.mp4 --desk path/to/clip.mov

Each real-footage GIF is a side-by-side: raw frame (BEFORE) | tracker overlay (AFTER).
The preview GIF is rendered from the built-in simulator (no input needed). Source
clips are not committed (large / licensing) — the generated GIFs are.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image

from ptztrack.camera.mock import MockCamera
from ptztrack.cli import build_detector
from ptztrack.config import Config, load
from ptztrack.detect.synthetic import ColorBlobDetector
from ptztrack.track.controller import TrackController
from ptztrack.track.loop import TrackingLoop
from ptztrack.ui.preview import draw_overlay
from ptztrack.video.capture import OpenCVCapture
from ptztrack.video.resize import ResizingSource

OUT = "docs/demos"
PANEL_W = 320          # width of each side-by-side panel
OUT_FPS = 10
MAX_FRAMES = 50        # cap GIF length for file size
GIF_COLORS = 96        # palette size — fewer colors = much smaller GIF


def _save_gif(frames_rgb: list[np.ndarray], path: str) -> None:
    # quantize to a fixed palette to keep the GIF small
    imgs = [Image.fromarray(f).quantize(colors=GIF_COLORS, method=Image.FASTOCTREE)
            for f in frames_rgb]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / OUT_FPS), loop=0, optimize=True)
    print(f"wrote {path} ({os.path.getsize(path) // 1024} KB, {len(imgs)} frames)")


def _label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
    return img


def before_after_gif(input_path: str, out_path: str, cfg: Config,
                     target_size: float = 0.0) -> None:
    cfg.detect.backend = "yolo"        # real detector for real footage
    cfg.detect.scale_width = 640
    roi = tuple(cfg.track.roi)
    roi = None if roi == (0.0, 0.0, 1.0, 1.0) else roi
    inner = OpenCVCapture(input_path)
    fps = inner.fps or 24.0
    source = ResizingSource(inner, 960)
    loop = TrackingLoop(
        source, build_detector(cfg), TrackController(replace(cfg.controller,
                                                             target_size=target_size)),
        MockCamera(), aim_x=cfg.track.aim_x, aim_y=cfg.track.aim_y,
        target_mode=cfg.track.target_mode, detect_hz=0.0,
        filter_alpha=cfg.track.filter_alpha, filter_beta=cfg.track.filter_beta,
        roi=roi, max_box_height=cfg.track.max_box_height,
    )
    stride = max(1, round(fps / OUT_FPS))
    ph = round(PANEL_W * source.height / source.width)
    ph -= ph % 2
    frames, i = [], 0
    while len(frames) < MAX_FRAMES:
        res = loop.run_once(now=i / fps)
        if res.frame is None:
            break
        if i % stride == 0:
            raw = _label(cv2.resize(res.frame, (PANEL_W, ph)), "BEFORE")
            ann = _label(cv2.resize(draw_overlay(res.frame, res, None, target_size, roi),
                                    (PANEL_W, ph)), "AFTER (tracking)")
            divider = np.full((ph, 3, 3), 255, np.uint8)
            combo = np.hstack([raw, divider, ann])
            frames.append(cv2.cvtColor(combo, cv2.COLOR_BGR2RGB))
        i += 1
    source.close()
    _save_gif(frames, out_path)


def preview_gif(out_path: str) -> None:
    cfg = load("presets/stage_presenter.toml")
    target_size = 0.55
    t = [0.0]
    clock = lambda: t[0]  # noqa: E731
    cam = MockCamera(clock=clock)
    world = SyntheticWorldImport(cam)
    loop = TrackingLoop(
        world, ColorBlobDetector(),
        TrackController(replace(cfg.controller, target_size=target_size)), cam,
        aim_x=cfg.track.aim_x, aim_y=cfg.track.aim_y, target_mode="largest",
        lead_gain=cfg.track.lead_gain, filter_alpha=cfg.track.filter_alpha,
        filter_beta=cfg.track.filter_beta, clock=clock,
    )
    frames = []
    dt = 1.0 / 20.0
    for i in range(MAX_FRAMES * 2):
        t[0] = i * dt
        res = loop.run_once()
        if i % 2 == 0 and res.frame is not None:
            img = draw_overlay(res.frame, res, 20.0, target_size)
            h = round(PANEL_W * 2 * res.frame.shape[0] / res.frame.shape[1])
            frames.append(cv2.cvtColor(cv2.resize(img, (PANEL_W * 2, h)),
                                       cv2.COLOR_BGR2RGB))
    _save_gif(frames, out_path)


def SyntheticWorldImport(cam):
    from ptztrack.video.synthetic import SyntheticWorld
    return SyntheticWorld(cam, 1280, 720, subject_speed=0.05)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", help="stage/presenter clip path")
    ap.add_argument("--desk", help="second clip path")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    preview_gif(f"{OUT}/preview_sim.gif")
    if args.stage and os.path.exists(args.stage):
        # stage clip has foreground audience -> use the preset's tracking zone
        before_after_gif(args.stage, f"{OUT}/stage_before_after.gif",
                         load("presets/stage_presenter.toml"))
    if args.desk and os.path.exists(args.desk):
        before_after_gif(args.desk, f"{OUT}/desk_before_after.gif", Config())


if __name__ == "__main__":
    main()
