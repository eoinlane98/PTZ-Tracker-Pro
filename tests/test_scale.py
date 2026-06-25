"""Downscaled-detection box rescaling (pure; no OpenCV)."""

from ptztrack.detect.scale import ScalingDetector, rescale_boxes
from ptztrack.models import Box


def test_box_scaled():
    b = Box(10, 20, 30, 40, score=0.9)
    s = b.scaled(2.0, 3.0)
    assert (s.x, s.y, s.w, s.h) == (20, 60, 60, 120)
    assert s.score == 0.9  # score preserved


def test_rescale_boxes_inverse_of_downscale():
    # a box found on a 640-wide detection frame maps back to a 1280-wide source
    found = [Box(100, 50, 40, 80)]
    full = rescale_boxes(found, 1280 / 640, 1280 / 640)
    assert full[0].x == 200 and full[0].w == 80


def test_scaling_detector_passthrough_when_frame_not_wider():
    # frame already <= target width -> inner detector called on it unchanged, no cv2
    class FakeFrame:
        shape = (360, 640)  # h, w

    class FakeInner:
        def __init__(self):
            self.seen = None

        def detect(self, frame):
            self.seen = frame
            return [Box(1, 2, 3, 4)]

    inner = FakeInner()
    det = ScalingDetector(inner, target_width=640)
    frame = FakeFrame()
    out = det.detect(frame)
    assert inner.seen is frame            # not resized
    assert out == [Box(1, 2, 3, 4)]       # boxes unchanged
