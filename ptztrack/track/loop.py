"""The tracking loop: wire a video source, detector, controller, and camera together.

Each step: read a frame -> detect subjects -> pick/keep the target -> estimate its
velocity -> bias the aim point for lead framing -> measure offset from the aim ->
PID + velocity feedforward -> drive the camera. When the subject is lost we hold the
last command briefly (grace), then slew to a stop. When a manual override is active
(operator on the AW-RP150) we send nothing and let the human drive. ``run_once`` is a
single deterministic step with an injectable clock, so timing is testable without
real time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ..models import Box, FrameError, PanTiltZoom
from .controller import TrackController
from .select import keep_lock, pick_target
from .velocity import VelocityEstimator


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


@dataclass
class StepResult:
    target: Box | None
    command: PanTiltZoom
    found: bool
    manual: bool = False
    frame: object = None
    velocity: tuple[float, float] = (0.0, 0.0)
    aim: tuple[float, float] = (0.5, 0.5)


class TrackingLoop:
    def __init__(self, source, detector, controller: TrackController, camera, *,
                 aim_x: float = 0.5, aim_y: float = 0.45,
                 target_mode: str = "most_central", lost_grace_s: float = 0.6,
                 lead_gain: float = 0.0, vel_smoothing: float = 0.4,
                 override=None, clock=time.monotonic) -> None:
        self.source = source
        self.detector = detector
        self.controller = controller
        self.camera = camera
        self.aim_x = aim_x
        self.aim_y = aim_y
        self.target_mode = target_mode
        self.lost_grace_s = lost_grace_s
        self.lead_gain = lead_gain
        self.override = override          # OverrideMonitor | None
        self.clock = clock
        self.enabled = True              # explicit pause (e.g. preview hotkey)

        self.velocity = VelocityEstimator(vel_smoothing)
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

    def _suspend(self) -> None:
        """Clear control state so tracking resumes smoothly after a pause/override."""
        self.controller.reset()
        self.velocity.reset()
        self._locked = None

    def run_once(self, now: float | None = None) -> StepResult:
        now = self.clock() if now is None else now
        dt = 0.0 if self._last_step is None else max(0.0, now - self._last_step)
        self._last_step = now

        # manual-override detection (operator on the RP150) — poll on its own cadence
        manual = False
        if self.override is not None:
            manual = self.override.observe(now, self.controller._last)

        frame = self.source.read()
        boxes: list[Box] = [] if frame is None else self.detector.detect(frame)
        fw, fh = self.source.width, self.source.height
        target = self._select(boxes, fw, fh)

        # Suspended: a human is driving (override) or we're explicitly paused.
        # Send nothing — fighting the operator is exactly what we must avoid.
        if manual or not self.enabled:
            self._suspend()
            return StepResult(target=target, command=PanTiltZoom(0.0, 0.0, 0.0),
                              found=target is not None, manual=manual, frame=frame,
                              aim=(self.aim_x, self.aim_y))

        vx = vy = 0.0
        aim_x, aim_y = self.aim_x, self.aim_y
        if target is not None:
            self._locked = target
            self._last_seen = now
            vx, vy = self.velocity.update(target.cx / fw, target.cy / fh, now)
            # lead framing: place the subject behind its direction of travel so there
            # is room ahead (moving right -> sit left of center -> lower aim_x).
            aim_x = _clamp(self.aim_x - self.lead_gain * vx, 0.15, 0.85)
            aim_y = _clamp(self.aim_y - self.lead_gain * vy, 0.15, 0.85)
            err = FrameError.from_box(target, fw, fh, aim_x, aim_y)
            cmd = self.controller.update(err, dt, vel=(vx, vy))
        else:
            within_grace = (
                self._last_seen is not None
                and (now - self._last_seen) <= self.lost_grace_s
            )
            if within_grace:
                cmd = self.controller._last
            else:
                cmd = self.controller.coast_to_stop()
                self.velocity.reset()
                self._locked = None

        self.camera.drive(cmd)
        return StepResult(target=target, command=cmd, found=target is not None,
                          manual=False, frame=frame, velocity=(vx, vy),
                          aim=(aim_x, aim_y))

    def run(self, hz: float = 20.0, max_steps: int | None = None, on_step=None) -> None:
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
