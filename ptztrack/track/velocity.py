"""Estimate the subject's velocity in frame coordinates.

Tracks the subject's center (as a fraction of frame: 0..1 on each axis) over time and
returns an exponentially-smoothed velocity in fractions/second. This drives two
features: velocity feedforward (camera speed scales with the presenter's pace) and
lead framing (bias the aim point in the direction of travel).
"""

from __future__ import annotations


class VelocityEstimator:
    def __init__(self, smoothing: float = 0.4) -> None:
        # smoothing = weight on the newest sample (0..1); higher = more responsive,
        # noisier; lower = smoother, laggier.
        self.smoothing = smoothing
        self.vx = 0.0
        self.vy = 0.0
        self._prev: tuple[float, float, float] | None = None  # (t, px, py)

    def reset(self) -> None:
        self.vx = 0.0
        self.vy = 0.0
        self._prev = None

    def update(self, px: float, py: float, now: float) -> tuple[float, float]:
        """Feed the current subject center (px, py in 0..1) at time ``now`` (seconds)."""
        if self._prev is not None:
            pt, ppx, ppy = self._prev
            dt = now - pt
            if dt > 0:
                a = self.smoothing
                self.vx = a * (px - ppx) / dt + (1 - a) * self.vx
                self.vy = a * (py - ppy) / dt + (1 - a) * self.vy
        self._prev = (now, px, py)
        return self.vx, self.vy
