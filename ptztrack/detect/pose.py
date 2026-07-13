"""Person detector that also returns COCO-17 pose keypoints (YOLO-pose).

Same interface as :class:`~ptztrack.detect.yolo.YoloDetector` — it returns person boxes —
but each box carries keypoints. That is what makes shots which CROP the body possible:
once the legs are out of frame, the bounding box stops telling you how tall the person is
(a box can only cover what the detector can see), so a zoom law built on box height has
nothing left to aim at. The shoulders stay in frame when the hips and legs do not, so they
can serve as the scale ruler instead. See :mod:`ptztrack.track.framing`.

Costs roughly 20% of the detection rate versus the plain detector, so it is worth running
only on cameras that actually need it.
"""

from __future__ import annotations

from ..models import Box

# COCO-17 keypoint indices we care about.
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_ANKLE, R_ANKLE = 15, 16


class PoseDetector:
    def __init__(self, model: str = "yolov8n-pose.pt", min_score: float = 0.4,
                 imgsz: int = 0) -> None:
        from ultralytics import YOLO  # lazy: heavy optional dependency

        self._model = YOLO(model, task="pose")   # task= is required for exported formats
        self._min_score = min_score
        self.imgsz = imgsz

    def detect(self, frame) -> list[Box]:
        kw = {"imgsz": self.imgsz} if self.imgsz else {}
        results = self._model.predict(frame, conf=self._min_score, verbose=False, **kw)
        boxes: list[Box] = []
        for r in results:
            kp_all = None
            if getattr(r, "keypoints", None) is not None and r.keypoints.data is not None:
                kp_all = r.keypoints.data.tolist()   # (N, 17, 3) -> x, y, confidence
            for i, b in enumerate(r.boxes):
                score = float(b.conf[0])
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
                kp = None
                if kp_all is not None and i < len(kp_all):
                    kp = tuple(tuple(float(v) for v in k) for k in kp_all[i])
                boxes.append(Box(x=x1, y=y1, w=x2 - x1, h=y2 - y1, score=score,
                                 keypoints=kp))
        return boxes
