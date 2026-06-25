"""In-process mock camera: records commands and integrates a simulated PTZ position.

Lets the whole pipeline run with no hardware. Because it integrates the drive
commands into a pan/tilt/zoom position, a synthetic video source can read that
position to render the subject moving relative to the camera — giving a true
closed-loop simulator for tuning the controller.

Positions are kept in normalized units: pan/tilt in [-1, 1] (0 = centered),
zoom in [0, 1] (0 = wide, 1 = tele).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ..models import PanTiltZoom


@dataclass
class MockCamera:
    #: how fast a full-speed drive moves the normalized position, per second
    pan_rate: float = 0.6
    tilt_rate: float = 0.5
    zoom_rate: float = 0.3
    #: time source (injectable for deterministic tests)
    clock: Callable[[], float] = time.monotonic

    pan: float = 0.0
    tilt: float = 0.0
    zoom: float = 0.0

    history: list[PanTiltZoom] = field(default_factory=list)
    _last_t: float | None = field(default=None, init=False)
    _cmd: PanTiltZoom = field(default_factory=lambda: PanTiltZoom(0.0, 0.0, 0.0),
                              init=False)

    def drive(self, cmd: PanTiltZoom) -> None:
        self._integrate()
        self._cmd = cmd
        self.history.append(cmd)

    def stop(self) -> None:
        self.drive(PanTiltZoom(0.0, 0.0, 0.0))

    def close(self) -> None:
        self._integrate()

    def _integrate(self, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        if self._last_t is not None:
            dt = now - self._last_t
            self.pan = _clamp(self.pan + self._cmd.pan * self.pan_rate * dt, -1.0, 1.0)
            self.tilt = _clamp(self.tilt + self._cmd.tilt * self.tilt_rate * dt, -1.0, 1.0)
            self.zoom = _clamp(self.zoom + self._cmd.zoom * self.zoom_rate * dt, 0.0, 1.0)
        self._last_t = now

    def advance(self, dt: float) -> None:
        """Deterministically advance the simulation by ``dt`` seconds (for tests)."""
        base = self._last_t if self._last_t is not None else 0.0
        if self._last_t is None:
            self._last_t = base
        self._integrate(base + dt)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))
