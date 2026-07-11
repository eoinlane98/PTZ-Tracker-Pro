"""Optional high-accuracy detector using Ultralytics YOLO (uses GPU if available).

Requires ``pip install ultralytics`` and a weights file (e.g. ``yolov8n.pt`` for a
small/fast model, larger variants for more accuracy). Auto-selects CUDA when present.
"""

from __future__ import annotations

from ..models import Box


class YoloDetector:
    def __init__(self, model: str = "yolov8n.pt", min_score: float = 0.4,
                 classes: list[int] | None = None, imgsz: int = 0) -> None:
        from ultralytics import YOLO  # lazy: heavy optional dependency

        self._model = YOLO(model)
        self._min_score = min_score
        self._classes = classes if classes is not None else [0]  # COCO person
        self._imgsz = imgsz  # 0 = ultralytics default (640); smaller = faster/less accurate

    def detect(self, frame) -> list[Box]:
        kw = {"imgsz": self._imgsz} if self._imgsz else {}
        results = self._model.predict(
            frame, conf=self._min_score, classes=self._classes, verbose=False, **kw
        )
        boxes: list[Box] = []
        for r in results:
            for b in r.boxes:
                score = float(b.conf[0])
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
                boxes.append(Box(x=x1, y=y1, w=x2 - x1, h=y2 - y1, score=score))
        return boxes
