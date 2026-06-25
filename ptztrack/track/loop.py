"""The tracking loop: wire a video source, detector, controller, and camera together.

Each step: read a frame -> detect subjects -> pick/keep the target -> measure its
offset from the aim point -> PID -> drive the camera. When the subject is lost we
hold the last command briefly (grace), then slew to a stop. ``run_once`` is a single
deterministic step (used by tests and by ``run``'s rate-limited loop), with an
injectable clock so the control timing is testable without real time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ..models import Box, FrameError, PanTiltZoom
from .controller import TrackController
from .select import keep_lock, pick_target


@dataclass
class StepResult:
    target: Box | None
    command: PanTiltZoom
    found: bool


class TrackingLoop:
    def __init__(self, source, detector, controller: TrackController, camera, *,
                 aim_x: float = 0.5, aim_y: float = 0.45,
                 target_mode: str = "most_central", lost_grace_s: float = 0.6,
                 clock=time.monotonic) -> None:
        self.source = source
        self.detector = detector
        self.controller = controller
        self.camera = camera
        self.aim_x = aim_x
        self.aim_y = aim_y
        self.target_mode = target_mode
        self.lost_grace_s = lost_grace_s
        self.clock = clock
        self.enabled = True          # set False to suspend driving (manual override)

        self._locked: Box | None = None
        self._last_seen: float | None = None
        self._last_step: float | None = None

    def _select(self, boxes: list[Box], fw: int, fh: int) -> Box | None:
        if self.target_mode == "locked" and self._locked is not None:
            cont = keep_lock(self._locked, boxes)
            if cont is not None:
                return cont
        return pick_target(boxes, fw, fh, mode=self.target_mode,
                           aim_x=self.aim_x, aim_y=self.aim_y)

    def run_once(self, now: float | None = None) -> StepResult:
        now = self.clock() if now is None else now
        dt = 0.0 if self._last_step is None else max(0.0, now - self._last_step)
        self._last_step = now

        frame = self.source.read()
        boxes: list[Box] = [] if frame is None else self.detector.detect(frame)
        fw, fh = self.source.width, self.source.height
        target = self._select(boxes, fw, fh)

        if target is not None:
            self._locked = target
            self._last_seen = now
            err = FrameError.from_box(target, fw, fh, self.aim_x, self.aim_y)
            cmd = self.controller.update(err, dt)
        else:
            # subject lost: hold within the grace window, then coast to a stop
            within_grace = (
                self._last_seen is not None
                and (now - self._last_seen) <= self.lost_grace_s
            )
            cmd = self.controller._last if within_grace else self.controller.coast_to_stop()
            if not within_grace:
                self._locked = None

        if self.enabled:
            self.camera.drive(cmd)
        return StepResult(target=target, command=cmd, found=target is not None)

    def run(self, hz: float = 20.0, max_steps: int | None = None,
            on_step=None) -> None:
        period = 1.0 / hz if hz > 0 else 0.0
        steps = 0
        try:
            while max_steps is None or steps < max_steps:
                t0 = time.monotonic()
                result = self.run_once()
                if on_step is not None:
                    on_step(result)
                steps += 1
                if period:
                    slack = period - (time.monotonic() - t0)
                    if slack > 0:
                        time.sleep(slack)
        finally:
            self.camera.stop()
