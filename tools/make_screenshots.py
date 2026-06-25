"""Render annotated screenshots of PTZ Tracker Pro running (no hardware, no display).

Runs the closed-loop simulator with the stage-presenter preset and writes a few
frames through the live preview overlay to docs/screenshots/. Re-run after UI changes:

    python tools/make_screenshots.py
"""

from __future__ import annotations

import os
from dataclasses import replace

import cv2

from ptztrack.camera.mock import MockCamera
from ptztrack.config import load
from ptztrack.detect.synthetic import ColorBlobDetector
from ptztrack.track.controller import TrackController
from ptztrack.track.loop import TrackingLoop
from ptztrack.ui.preview import draw_overlay
from ptztrack.video.synthetic import SyntheticWorld

OUT = "docs/screenshots"
TARGET_SIZE = 0.55  # enable zoom-to-size so the framing guide + zoom meter show


def _loop(cfg, clock):
    cam = MockCamera(clock=clock)
    world = SyntheticWorld(cam, 1280, 720, subject_speed=0.05)
    controller_cfg = replace(cfg.controller, target_size=TARGET_SIZE)
    return TrackingLoop(
        world, ColorBlobDetector(), TrackController(controller_cfg), cam,
        aim_x=cfg.track.aim_x, aim_y=cfg.track.aim_y, target_mode=cfg.track.target_mode,
        lost_grace_s=cfg.track.lost_grace_s, lead_gain=cfg.track.lead_gain,
        filter_alpha=cfg.track.filter_alpha, filter_beta=cfg.track.filter_beta,
        clock=clock,
    )


def main() -> None:
    cfg = load("presets/stage_presenter.toml")
    t = [0.0]
    clock = lambda: t[0]  # noqa: E731
    loop = _loop(cfg, clock)

    dt = 0.05
    results = []
    for i in range(120):
        t[0] = i * dt
        results.append(loop.run_once())

    os.makedirs(OUT, exist_ok=True)
    early, tracking = results[6], results[64]
    manual = replace(tracking, manual=True)

    def shot(name, res, fps):
        cv2.imwrite(f"{OUT}/{name}", draw_overlay(res.frame, res, fps, TARGET_SIZE))

    shot("01-acquiring.png", early, 28.0)
    shot("02-tracking.png", tracking, 30.0)
    shot("03-manual-override.png", manual, 30.0)
    print(f"wrote {OUT}/01-acquiring.png, 02-tracking.png, 03-manual-override.png")


if __name__ == "__main__":
    main()
