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
    # Low-pass applied to the derivative term, as an EMA weight on each new sample.
    # 1.0 = the raw difference (no filtering); smaller = smoother, ~1/d_lowpass samples
    # of averaging. See the note in step() for why this is not optional in practice.
    d_lowpass: float = 1.0

    _i: float = field(default=0.0, init=False)
    _prev: float | None = field(default=None, init=False)
    _d: float = field(default=0.0, init=False)

    def reset(self) -> None:
        self._i = 0.0
        self._prev = None
        self._d = 0.0

    def step(self, error: float, dt: float) -> float:
        """One PID step. ``error`` is the measured offset; the setpoint is always 0.

        The derivative is LOW-PASSED, and that matters more here than in a textbook loop.
        The error is not a smooth signal: the aim point comes from whichever boxes the
        detector produced this frame, so it can move DISCONTINUOUSLY — group framing
        re-picks its members every detection, and one extra body teleports the union box's
        centre part-way across the stage. A raw difference reads that teleport as the
        subject moving at enormous speed: a 0.375 jump at 15 Hz is a derivative of 5.6, so
        even kd=0.08 contributes 0.45 of drive on its own — more than max_pan — and the
        camera slams to full speed for a jump the subject never actually made. Filtering
        costs almost nothing on real motion (a presenter walking is slow next to the
        sample rate, so a low-pass passes it through essentially unchanged) and it is only
        the single-sample spikes that get flattened, which is exactly the intent.
        """
        if dt <= 0:
            dt = 1e-3
        self._i += error * dt
        self._i = max(-self.i_clamp, min(self.i_clamp, self._i))
        d_raw = 0.0 if self._prev is None else (error - self._prev) / dt
        self._prev = error
        a = self.d_lowpass
        self._d = d_raw if a >= 1.0 else self._d + a * (d_raw - self._d)
        return self.kp * error + self.ki * self._i + self.kd * self._d


@dataclass
class _AxisHold:
    moving: bool = False
    best: float = 0.0        # smallest |error| since this move began
    stalled_s: float = 0.0   # time since `best` last improved
    floor: float = 0.0       # after a stall: |error| must exceed this to restart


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
    # Low-pass on the pan/tilt derivative terms (EMA weight per sample, 1.0 = unfiltered).
    # Stops a discontinuous jump in the aim point from spiking D straight into the drive
    # cap — see PID.step. 0.3 is ~3 samples of averaging: invisible to a walking
    # presenter at 15 Hz, and it flattens the one-frame spike that a target teleport makes.
    d_lowpass: float = 0.3
    # PID gains per axis
    pan_kp: float = 1.4
    pan_ki: float = 0.0
    pan_kd: float = 0.15
    tilt_kp: float = 1.2
    tilt_ki: float = 0.0
    tilt_kd: float = 0.12
    # velocity feedforward: drive proportional to the subject's measured speed so the
    # camera speeds up/slows down with the presenter (cuts trailing lag, anticipates).
    # Units: drive per (frame-fraction / second). 0 disables.
    ff_pan: float = 0.0
    ff_tilt: float = 0.0
    # optional zoom-to-size control (disabled when target_size <= 0)
    target_size: float = 0.0     # desired subject height as fraction of frame
    size_deadzone: float = 0.08
    zoom_kp: float = 1.0
    max_zoom: float = 0.5
    # HOLD HYSTERESIS. The dead-zones above are where an axis STARTS moving; once it is
    # moving it keeps going until the error is inside settle_ratio x the dead-zone, not
    # merely back inside it. A single threshold parks the subject right on the dead-zone
    # edge, where ordinary detection wobble (a head turn, a gesture, legs vanishing behind
    # the front row) pushes the error back out and the head twitches again — measured on
    # a seated panelist, the camera was never still. Recentring well inside the zone
    # leaves the whole zone as margin for that wobble.
    settle_ratio: float = 0.4
    # STALL HOLD: a moving axis that stops closing its error for this long gives up and
    # holds. Near-stop drives barely move an AW head (0.12 is a crawl you cannot see), so
    # the last stretch of a recentre can creep on for minutes — measured in replay, tilt
    # and zoom sat ~one dead-zone off target and "moved" 90%+ of the time on a seated
    # panelist. A head creeping at an invisible speed is not holding still.
    settle_timeout_s: float = 1.5
    # After a stall the axis restarts only if the error grows this much (x dead-zone)
    # past where it gave up: the subject has to actually MOVE, not just wobble.
    restart_margin: float = 0.5


class TrackController:
    """Stateful per-axis controller. Feed it a FrameError, get a PanTiltZoom."""

    def __init__(self, cfg: ControllerConfig | None = None) -> None:
        self.cfg = cfg or ControllerConfig()
        self._pan = PID(self.cfg.pan_kp, self.cfg.pan_ki, self.cfg.pan_kd,
                        d_lowpass=self.cfg.d_lowpass)
        self._tilt = PID(self.cfg.tilt_kp, self.cfg.tilt_ki, self.cfg.tilt_kd,
                         d_lowpass=self.cfg.d_lowpass)
        self._zoom = PID(self.cfg.zoom_kp)
        self._last = PanTiltZoom(0.0, 0.0, 0.0)
        # Per-axis hold state. See ControllerConfig.settle_ratio / settle_timeout_s.
        self._axes = {a: _AxisHold() for a in ("pan", "tilt", "zoom")}

    def reset(self) -> None:
        self._pan.reset()
        self._tilt.reset()
        self._zoom.reset()
        self._last = PanTiltZoom(0.0, 0.0, 0.0)
        self._axes = {a: _AxisHold() for a in ("pan", "tilt", "zoom")}

    def holding(self, axis: str) -> bool:
        return not self._axes[axis].moving

    def _engaged(self, axis: str, error: float, deadzone: float, dt: float) -> bool:
        """Hysteresis gate: should this axis be driving right now?

        A holding axis starts only when the error leaves the dead-zone (or, after a stall,
        grows restart_margin past where it gave up). A moving axis stops once the error is
        inside the settle band — so a recentre finishes near the aim point instead of on
        the edge of the zone, where the next wobble would restart it — or once it has made
        no progress for settle_timeout_s.
        """
        cfg, st, a = self.cfg, self._axes[axis], abs(error)
        if not st.moving:
            if a <= max(deadzone, st.floor):
                return False
            st.moving, st.best, st.stalled_s, st.floor = True, a, 0.0, 0.0
            return True
        if a <= deadzone * cfg.settle_ratio:
            st.moving, st.floor = False, 0.0
            return False
        # Progress = beating the best error so far by a meaningful step, not noise.
        if a < st.best - max(0.05 * st.best, 0.1 * deadzone):
            st.best, st.stalled_s = a, 0.0
        else:
            st.stalled_s += dt
            if st.stalled_s >= cfg.settle_timeout_s:
                st.moving = False
                st.floor = a + cfg.restart_margin * deadzone
                return False
        return True

    def _feedback(self, axis: str, error: float, deadzone: float, pid: PID,
                  dt: float) -> float:
        """PID feedback term, zeroed (and integral cleared) while the axis holds."""
        if not self._engaged(axis, error, deadzone, dt):
            pid.reset()
            return 0.0
        return pid.step(error, dt)

    def _slew(self, prev: float, target: float) -> float:
        step = _clamp(target - prev, -self.cfg.max_slew, self.cfg.max_slew)
        return prev + step

    def update(self, err: FrameError, dt: float,
               vel: tuple[float, float] = (0.0, 0.0)) -> PanTiltZoom:
        """Compute a drive command. ``vel`` = subject velocity in frame fractions/sec
        (vx right+, vy down+); it feeds the velocity feedforward so the camera tracks
        the presenter's pace, not just position."""
        cfg = self.cfg
        vx, vy = vel
        # ey is +down; tilting "up" is positive, so the tilt axis uses -ey / -vy.
        pan_fb = self._feedback("pan", err.ex, cfg.deadzone_x, self._pan, dt)
        tilt_fb = self._feedback("tilt", -err.ey, cfg.deadzone_y, self._tilt, dt)
        # feedforward applies even inside the dead-zone, so a centered-but-moving
        # subject keeps the camera gliding alongside instead of stalling then lurching.
        pan = _clamp(pan_fb + cfg.ff_pan * vx, -cfg.max_pan, cfg.max_pan)
        tilt = _clamp(tilt_fb + cfg.ff_tilt * (-vy), -cfg.max_tilt, cfg.max_tilt)

        zoom = 0.0
        if cfg.target_size > 0.0 and err.size > 0.0:
            size_err = cfg.target_size - err.size  # too small -> zoom in (tele, +)
            if self._engaged("zoom", size_err, cfg.size_deadzone, dt):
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
