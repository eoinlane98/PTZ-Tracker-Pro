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


def main() -> None:
    cfg = load("presets/stage_presenter.toml")
    t = [0.0]
    clock = lambda: t[0]  # noqa: E731
    cam = MockCamera(clock=clock)
    world = SyntheticWorld(cam, 1280, 720, subject_speed=0.05)
    loop = TrackingLoop(
        world, ColorBlobDetector(), TrackController(cfg.controller), cam,
        aim_x=cfg.track.aim_x, aim_y=cfg.track.aim_y, target_mode=cfg.track.target_mode,
        lost_grace_s=cfg.track.lost_grace_s, lead_gain=cfg.track.lead_gain,
        filter_alpha=cfg.track.filter_alpha, filter_beta=cfg.track.filter_beta,
        clock=clock,
    )

    dt = 0.05
    results = []
    for i in range(120):
        t[0] = i * dt
        results.append(loop.run_once())

    os.makedirs(OUT, exist_ok=True)
    early, tracking = results[6], results[64]
    manual = replace(tracking, manual=True)

    cv2.imwrite(f"{OUT}/01-acquiring.png", draw_overlay(early.frame, early, 28.0))
    cv2.imwrite(f"{OUT}/02-tracking.png", draw_overlay(tracking.frame, tracking, 30.0))
    cv2.imwrite(f"{OUT}/03-manual-override.png", draw_overlay(manual.frame, manual, 30.0))
    print(f"wrote {OUT}/01-acquiring.png, 02-tracking.png, 03-manual-override.png")


if __name__ == "__main__":
    main()
