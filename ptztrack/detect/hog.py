"""CPU person detector using OpenCV's built-in HOG + SVM people model.

No model download or GPU required — a reasonable default for getting a real subject
into the loop before wiring up a heavier detector. For higher accuracy/frame-rate,
use the YOLO backend (see ``detect/yolo.py``) on a machine with a GPU.
"""

from __future__ import annotations

from ..models import Box


class HOGDetector:
    def __init__(self, min_score: float = 0.4, stride: int = 8) -> None:
        import cv2

        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._min_score = min_score
        self._stride = stride

    def detect(self, frame) -> list[Box]:
        rects, weights = self._hog.detectMultiScale(
            frame, winStride=(self._stride, self._stride)
        )
        boxes: list[Box] = []
        for (x, y, w, h), score in zip(rects, weights):
            s = float(score)
            if s < self._min_score:
                continue
            boxes.append(Box(x=float(x), y=float(y), w=float(w), h=float(h), score=s))
        return boxes
