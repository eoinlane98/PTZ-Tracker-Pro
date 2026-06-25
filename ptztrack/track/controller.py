"""The control law: turn a subject's offset-from-center into a PTZ drive command.

A subject sitting to the right of frame center produces a positive horizontal error
``ex``; the camera must pan right (positive pan) to re-center it — so the mapping is
sign-preserving. Each axis runs an independent PID controller. A dead-zone around
center prevents hunting/jitter when the subject is "close enough", and the output is
clamped and slew-limited so the camera moves smoothly rather than snapping.

All pure Python and deterministic given the dt you pass in — unit-testable with no
camera, video, or wall-clock dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import FrameError, PanTiltZoom


@dataclass
class PID:
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    i_clamp: float = 1.0  # clamp the integral term to avoid windup

    _i: float = field(default=0.0, init=False)
    _prev: float | None = field(default=None, init=False)

    def reset(self) -> None:
        self._i = 0.0
        self._prev = None

    def step(self, error: float, dt: float) -> float:
        if dt <= 0:
            dt = 1e-3
        self._i += error * dt
        self._i = max(-self.i_clamp, min(self.i_clamp, self._i))
        d = 0.0 if self._prev is None else (error - self._prev) / dt
        self._prev = error
        return self.kp * error + self.ki * self._i + self.kd * d


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


@dataclass
class ControllerConfig:
    # dead-zone half-width per axis (fraction of half-frame, i.e. error units)
    deadzone_x: float = 0.06
    deadzone_y: float = 0.06
    max_pan: float = 0.8          # cap normalized drive (leave headroom under 1.0)
    max_tilt: float = 0.7
    max_slew: float = 0.15        # max change in normalized drive per call (smoothing)
    # PID gains per axis
    pan_kp: float = 1.4
    pan_ki: float = 0.0
    pan_kd: float = 0.15
    tilt_kp: float = 1.2
    tilt_ki: float = 0.0
    tilt_kd: float = 0.12
    # optional zoom-to-size control (disabled when target_size <= 0)
    target_size: float = 0.0     # desired subject height as fraction of frame
    size_deadzone: float = 0.08
    zoom_kp: float = 1.0
    max_zoom: float = 0.5


class TrackController:
    """Stateful per-axis controller. Feed it a FrameError, get a PanTiltZoom."""

    def __init__(self, cfg: ControllerConfig | None = None) -> None:
        self.cfg = cfg or ControllerConfig()
        self._pan = PID(self.cfg.pan_kp, self.cfg.pan_ki, self.cfg.pan_kd)
        self._tilt = PID(self.cfg.tilt_kp, self.cfg.tilt_ki, self.cfg.tilt_kd)
        self._zoom = PID(self.cfg.zoom_kp)
        self._last = PanTiltZoom(0.0, 0.0, 0.0)

    def reset(self) -> None:
        self._pan.reset()
        self._tilt.reset()
        self._zoom.reset()
        self._last = PanTiltZoom(0.0, 0.0, 0.0)

    def _axis(self, error: float, deadzone: float, pid: PID, dt: float,
              max_drive: float) -> float:
        if abs(error) <= deadzone:
            pid.reset()  # inside the dead-zone we hold still and clear integral
            return 0.0
        return _clamp(pid.step(error, dt), -max_drive, max_drive)

    def _slew(self, prev: float, target: float) -> float:
        step = _clamp(target - prev, -self.cfg.max_slew, self.cfg.max_slew)
        return prev + step

    def update(self, err: FrameError, dt: float) -> PanTiltZoom:
        cfg = self.cfg
        pan = self._axis(err.ex, cfg.deadzone_x, self._pan, dt, cfg.max_pan)
        tilt = self._axis(-err.ey, cfg.deadzone_y, self._tilt, dt, cfg.max_tilt)
        # ey is +down; tilting "up" is positive, so invert: subject high in frame
        # (ey < 0) -> tilt up (positive).

        zoom = 0.0
        if cfg.target_size > 0.0 and err.size > 0.0:
            size_err = cfg.target_size - err.size  # too small -> zoom in (tele, +)
            if abs(size_err) > cfg.size_deadzone:
                zoom = _clamp(self._zoom.step(size_err, dt), -cfg.max_zoom, cfg.max_zoom)
            else:
                self._zoom.reset()

        out = PanTiltZoom(
            pan=self._slew(self._last.pan, pan),
            tilt=self._slew(self._last.tilt, tilt),
            zoom=self._slew(self._last.zoom, zoom),
        )
        self._last = out
        return out

    def coast_to_stop(self) -> PanTiltZoom:
        """Slew the current command toward full stop (used when the subject is lost)."""
        out = PanTiltZoom(
            pan=self._slew(self._last.pan, 0.0),
            tilt=self._slew(self._last.tilt, 0.0),
            zoom=self._slew(self._last.zoom, 0.0),
        )
        self._last = out
        return out
