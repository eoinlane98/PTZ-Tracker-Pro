"""Alpha-beta target filter: smooth jittery detections and predict between them.

Two problems this solves, both hardware-free to validate:

  * **Jitter** — detector boxes wobble frame to frame; feeding them straight to the
    controller makes the camera twitch. The filter smooths the subject's center.
  * **Slow detection** — a CPU detector (HOG/YOLO, no GPU) may only manage ~8-12 fps,
    but we want the control loop at ~20 Hz for smooth motion. Between detections the
    filter *predicts* the subject forward from its estimated velocity (dead reckoning),
    so the controller always has a fresh, smooth target — and a brief occlusion is
    coasted through instead of stalling.

It is a standard alpha-beta (g-h) filter on the subject's normalized center
(px, py in 0..1): ``predict(dt)`` extrapolates, ``update(mx, my, dt)`` corrects toward
a measurement. ``alpha`` weights the position correction, ``beta`` the velocity
correction. Pure and deterministic — unit-tested with no camera or video.
"""

from __future__ import annotations


class AlphaBetaTracker:
    def __init__(self, alpha: float = 0.5, beta: float = 0.2) -> None:
        self.alpha = alpha
        self.beta = beta
        self.px = 0.0
        self.py = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self._init = False

    @property
    def initialized(self) -> bool:
        return self._init

    def reset(self) -> None:
        self.vx = self.vy = 0.0
        self._init = False

    def predict(self, dt: float) -> None:
        """Extrapolate the estimate forward by ``dt`` seconds (velocity held)."""
        if self._init and dt > 0:
            self.px += self.vx * dt
            self.py += self.vy * dt

    def update(self, mx: float, my: float, dt: float) -> None:
        """Correct the (already-predicted) estimate toward a measurement.

        ``dt`` is the time since the previous measurement (used to scale the velocity
        correction). The first measurement initializes the state with zero velocity.
        """
        if not self._init:
            self.px, self.py = mx, my
            self.vx = self.vy = 0.0
            self._init = True
            return
        if dt <= 0:
            dt = 1e-3
        rx = mx - self.px
        ry = my - self.py
        self.px += self.alpha * rx
        self.py += self.alpha * ry
        self.vx += (self.beta / dt) * rx
        self.vy += (self.beta / dt) * ry

    def estimate(self) -> tuple[float, float]:
        return self.px, self.py

    def velocity(self) -> tuple[float, float]:
        return self.vx, self.vy
