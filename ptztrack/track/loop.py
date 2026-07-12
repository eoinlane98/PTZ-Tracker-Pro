"""The tracking loop: wire a video source, detector, controller, and camera together.

Each control step: read a frame, run detection *if due* (detection can run slower
than the control loop), feed any detection into the alpha-beta filter, then take the
filter's smoothed/predicted subject estimate, bias the aim for lead framing, and drive
the camera (PID + velocity feedforward). Between detections the filter predicts the
subject forward, so control stays smooth at full rate and brief occlusions are coasted
through. A manual override (operator on the RP150) suspends driving entirely.

``run_once`` is a single deterministic step with an injectable clock — testable with
no camera, video, or wall clock.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ..models import Box, FrameError, PanTiltZoom
from .controller import TrackController
from .filter import AlphaBetaTracker
from .limits import soft_limit
from .select import filter_candidates, keep_lock, pick_target


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


@dataclass
class StepResult:
    target: Box | None          # smoothed/predicted subject box fed to the controller
    command: PanTiltZoom
    found: bool                 # do we currently have an active track?
    manual: bool = False
    frame: object = None
    velocity: tuple[float, float] = (0.0, 0.0)
    aim: tuple[float, float] = (0.5, 0.5)
    detected: bool = False      # was a fresh detection made on this step?


class TrackingLoop:
    def __init__(self, source, detector, controller: TrackController, camera, *,
                 aim_x: float = 0.5, aim_y: float = 0.45, headroom: float = 0.0,
                 target_mode: str = "most_central", group_max_gap: float = 0.5,
                 lost_grace_s: float = 0.6,
                 lead_gain: float = 0.0, detect_hz: float = 0.0,
                 filter_alpha: float = 0.5, filter_beta: float = 0.2,
                 roi: tuple[float, float, float, float] | None = None,
                 max_box_height: float = 0.0,
                 pan_limits: tuple[float, float] = (-1.0, 1.0),
                 tilt_limits: tuple[float, float] = (-1.0, 1.0),
                 limit_margin: float = 0.15,
                 limit_pan_rate: float = 0.6, limit_tilt_rate: float = 0.5,
                 override=None, clock=time.monotonic) -> None:
        self.source = source
        self.detector = detector
        self.controller = controller
        self.camera = camera
        self.aim_x = aim_x
        self.aim_y = aim_y
        self.target_mode = target_mode
        self.group_max_gap = group_max_gap
        self.headroom = headroom
        self.lost_grace_s = lost_grace_s
        self.lead_gain = lead_gain
        self.roi = roi
        self.max_box_height = max_box_height
        self.pan_limits = pan_limits
        self.tilt_limits = tilt_limits
        self.limit_margin = limit_margin
        self.limit_pan_rate = limit_pan_rate
        self.limit_tilt_rate = limit_tilt_rate
        self._limits_active = pan_limits != (-1.0, 1.0) or tilt_limits != (-1.0, 1.0)
        self._est_pan = 0.0   # normalized position estimate for soft limits
        self._est_tilt = 0.0
        self.override = override
        self.clock = clock
        self.enabled = True
        self._detect_period = 1.0 / detect_hz if detect_hz > 0 else 0.0

        self.filter = AlphaBetaTracker(filter_alpha, filter_beta)
        self._locked: Box | None = None
        self._last_seen: float | None = None
        self._last_detect_t: float | None = None
        self._last_size: tuple[float, float, float] = (0.0, 0.0, 1.0)
        self._last_step: float | None = None

    def _select(self, boxes: list[Box], fw: int, fh: int) -> Box | None:
        if self.target_mode == "locked" and self._locked is not None:
            cont = keep_lock(self._locked, boxes)
            if cont is not None:
                return cont
        return pick_target(boxes, fw, fh, mode=self.target_mode,
                           aim_x=self.aim_x, aim_y=self.aim_y,
                           group_max_gap=self.group_max_gap)

    def _suspend(self) -> None:
        self.controller.reset()
        self.filter.reset()
        self._locked = None

    def _drive(self, cmd: PanTiltZoom, dt: float) -> PanTiltZoom:
        """Apply pan/tilt soft limits, send to the camera, and update the position
        estimate. Returns the (possibly limited) command actually sent."""
        if self._limits_active:
            cmd = soft_limit(cmd, self._est_pan, self._est_tilt,
                             self.pan_limits, self.tilt_limits, self.limit_margin)
            self._est_pan = _clamp(self._est_pan + cmd.pan * self.limit_pan_rate * dt,
                                   -1.0, 1.0)
            self._est_tilt = _clamp(self._est_tilt + cmd.tilt * self.limit_tilt_rate * dt,
                                    -1.0, 1.0)
        self.camera.drive(cmd)
        return cmd

    def _detection_due(self, now: float) -> bool:
        return (self._detect_period <= 0.0 or self._last_detect_t is None
                or (now - self._last_detect_t) >= self._detect_period)

    def run_once(self, now: float | None = None) -> StepResult:
        now = self.clock() if now is None else now
        dt = 0.0 if self._last_step is None else max(0.0, now - self._last_step)
        self._last_step = now

        manual = self.override.observe(now, self.controller._last) if self.override else False
        frame = self.source.read()
        fw, fh = self.source.width, self.source.height

        # Run detection only when due (lets it run slower than the control loop).
        detected: Box | None = None
        if frame is not None and self._detection_due(now):
            boxes = filter_candidates(self.detector.detect(frame), fw, fh,
                                      roi=self.roi, max_h=self.max_box_height)
            detected = self._select(boxes, fw, fh)
            if detected is not None:
                dt_det = dt if self._last_detect_t is None else max(1e-3, now - self._last_detect_t)
                self.filter.update(detected.cx / fw, detected.cy / fh, dt_det)
                self._last_seen = now
                self._last_size = (detected.w, detected.h, detected.score)
                self._locked = detected
            self._last_detect_t = now

        # Suspended: human is driving (override) or explicitly paused — send nothing.
        if manual or not self.enabled:
            self._suspend()
            return StepResult(target=None, command=PanTiltZoom(0.0, 0.0, 0.0),
                              found=False, manual=manual, frame=frame,
                              aim=(self.aim_x, self.aim_y), detected=detected is not None)

        # Predict the estimate forward every control step (smooth between detections).
        self.filter.predict(dt)
        have_track = (
            self.filter.initialized and self._last_seen is not None
            and (now - self._last_seen) <= self.lost_grace_s
        )

        if have_track:
            px, py = self.filter.estimate()
            w, h, score = self._last_size
            est = Box(px * fw - w / 2, py * fh - h / 2, w, h, score)
            vx, vy = self.filter.velocity()
            # Headroom mode: put the subject's HEAD a fixed distance below the top of
            # frame, so the aim point follows their size. A fixed aim_y centres the
            # *box*, so headroom drifts as the subject grows or shrinks (walking
            # downstage, or auto-zoom resizing them); deriving it from the box height
            # holds the gap above their head constant.
            base_y = (self.headroom + (h / fh) / 2.0) if self.headroom > 0.0 else self.aim_y
            aim_x = _clamp(self.aim_x - self.lead_gain * vx, 0.15, 0.85)
            aim_y = _clamp(base_y - self.lead_gain * vy, 0.15, 0.85)
            cmd = self.controller.update(
                FrameError.from_box(est, fw, fh, aim_x, aim_y), dt, vel=(vx, vy))
            cmd = self._drive(cmd, dt)
            return StepResult(target=est, command=cmd, found=True, frame=frame,
                              velocity=(vx, vy), aim=(aim_x, aim_y),
                              detected=detected is not None)

        # Lost beyond the grace window: coast to a stop and clear the track.
        cmd = self.controller.coast_to_stop()
        self.filter.reset()
        self._locked = None
        cmd = self._drive(cmd, dt)
        return StepResult(target=None, command=cmd, found=False, frame=frame,
                          aim=(self.aim_x, self.aim_y), detected=detected is not None)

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
