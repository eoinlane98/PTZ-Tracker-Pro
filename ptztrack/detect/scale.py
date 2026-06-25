"""Run any detector on a downscaled copy of the frame, then map boxes back.

On a CPU (no GPU), detection cost scales with pixel count, so detecting on a
smaller frame is the cheapest large speedup available — and locating a person's
center doesn't need full 1080p/4K detail. This wrapper shrinks the frame to a
target width before detection and scales the resulting boxes back to full-frame
coordinates, so the rest of the pipeline still works in real frame pixels.
"""

from __future__ import annotations

from ..models import Box


def rescale_boxes(boxes: list[Box], sx: float, sy: float) -> list[Box]:
    """Scale every box by (sx, sy). Pure — unit-testable without OpenCV."""
    return [b.scaled(sx, sy) for b in boxes]


class ScalingDetector:
    """Wrap a detector so it runs on a frame downscaled to ``target_width``."""

    def __init__(self, inner, target_width: int) -> None:
        self._inner = inner
        self._target_width = target_width

    def detect(self, frame) -> list[Box]:
        h, w = frame.shape[:2]
        if not self._target_width or w <= self._target_width:
            return self._inner.detect(frame)

        import cv2

        scale = self._target_width / w
        small = cv2.resize(frame, (self._target_width, max(1, round(h * scale))))
        boxes = self._inner.detect(small)
        inv = 1.0 / scale
        return rescale_boxes(boxes, inv, inv)
