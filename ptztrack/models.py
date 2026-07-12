"""Small shared data types passed between the pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    """An axis-aligned detection box in pixel coordinates."""

    x: float  # left
    y: float  # top
    w: float
    h: float
    score: float = 1.0
    # COCO-17 pose keypoints as ((x, y, conf), ...) when a pose model produced this box.
    # Needed for shots that CROP the body: once the legs are out of frame the box tells
    # you nothing about how tall the person is, but the shoulders are still visible.
    keypoints: tuple | None = None

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def area(self) -> float:
        return self.w * self.h

    def scaled(self, sx: float, sy: float) -> "Box":
        """Return this box scaled by (sx, sy) — used to map detections from a
        downscaled detection frame back to full-resolution coordinates."""
        kp = (tuple((k[0] * sx, k[1] * sy, k[2]) for k in self.keypoints)
              if self.keypoints else None)
        return Box(self.x * sx, self.y * sy, self.w * sx, self.h * sy, self.score, kp)


@dataclass(frozen=True)
class FrameError:
    """Subject offset from frame center, normalized to [-1, 1] on each axis.

    ``ex`` is horizontal: -1 = subject at the far left, +1 = far right.
    ``ey`` is vertical:   -1 = subject at the top,      +1 = bottom.
    ``size`` is how much of the frame the subject fills, used for optional zoom
    control: ``max(height/frame_height, width/frame_width)``.

    Taking the max of both axes matters for *group* framing. A lone presenter is tall
    and narrow, so height dominates and this is identical to the old height-only
    measure. But two presenters standing apart form a box that is **wide and short** —
    a height-only measure would never notice they don't fit, and the camera would
    never zoom out. The width term is what makes the shot widen to hold them both.
    """

    ex: float
    ey: float
    size: float

    @staticmethod
    def from_box(box: Box, frame_w: int, frame_h: int,
                 aim_x: float = 0.5, aim_y: float = 0.5) -> "FrameError":
        """Offset of ``box`` from the aim point (default frame center).

        ``aim_x``/``aim_y`` are the desired subject position as a fraction of the
        frame (0.5, 0.5 = dead center; e.g. 0.5, 0.4 to frame the head higher).
        """
        ex = (box.cx / frame_w - aim_x) * 2.0
        ey = (box.cy / frame_h - aim_y) * 2.0
        h_frac = box.h / frame_h if frame_h else 0.0
        w_frac = box.w / frame_w if frame_w else 0.0
        return FrameError(ex=ex, ey=ey, size=max(h_frac, w_frac))


@dataclass(frozen=True)
class PanTiltZoom:
    """Normalized drive command, each axis in [-1, 1] (0 = stop).

    pan:  -1 = full left,  +1 = full right.
    tilt: -1 = full down,  +1 = full up.
    zoom: -1 = full wide,  +1 = full tele.
    """

    pan: float = 0.0
    tilt: float = 0.0
    zoom: float = 0.0

    def is_stop(self, eps: float = 1e-6) -> bool:
        return abs(self.pan) < eps and abs(self.tilt) < eps and abs(self.zoom) < eps


#: convenience singleton for "hold still"
STOP = PanTiltZoom(0.0, 0.0, 0.0)
