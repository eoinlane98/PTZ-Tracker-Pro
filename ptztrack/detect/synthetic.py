"""Color-blob detector for the synthetic world (finds the rendered subject)."""

from __future__ import annotations

from ..models import Box


class ColorBlobDetector:
    """Detect the largest saturated-green blob and return it as a Box."""

    def __init__(self, min_area_frac: float = 0.004) -> None:
        self._min_area_frac = min_area_frac

    def detect(self, frame) -> list[Box]:
        import cv2
        import numpy as np

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([40, 80, 80]), np.array([85, 255, 255]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = frame.shape[:2]
        min_area = self._min_area_frac * w * h
        boxes: list[Box] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            boxes.append(Box(x=float(x), y=float(y), w=float(bw), h=float(bh),
                             score=1.0))
        return boxes
