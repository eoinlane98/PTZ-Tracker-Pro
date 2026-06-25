"""Target-selection tests (pure)."""

from ptztrack.models import Box
from ptztrack.track.select import filter_candidates, in_roi, iou, keep_lock, pick_target


def test_pick_largest():
    small = Box(0, 0, 10, 10)
    big = Box(100, 100, 50, 80)
    assert pick_target([small, big], 640, 480, mode="largest") is big


def test_pick_most_central():
    # frame 640x480, aim center -> the box nearest center wins
    near = Box(300, 220, 40, 40)   # center ~ (320, 240)
    far = Box(0, 0, 40, 40)        # center ~ (20, 20)
    assert pick_target([near, far], 640, 480, mode="most_central") is near


def test_pick_none_when_empty():
    assert pick_target([], 640, 480) is None


def test_in_roi_uses_box_center():
    fw, fh = 1000, 1000
    inside = Box(450, 450, 100, 100)   # center (500,500)
    edge_out = Box(820, 100, 100, 100)  # center (870,150) -> cx 0.87
    roi = (0.18, 0.0, 0.80, 0.82)
    assert in_roi(inside, fw, fh, roi)
    assert not in_roi(edge_out, fw, fh, roi)


def test_filter_candidates_excludes_audience_like_boxes():
    fw, fh = 1280, 720
    presenter = Box(0.50 * fw - 60, 0.20 * fh, 120, 0.73 * fh)   # cx .5, h .73
    right_audience = Box(0.83 * fw - 60, 0.05 * fh, 120, 0.93 * fh)  # cx .83, h .93
    left_audience = Box(0.32 * fw - 30, 0.80 * fh, 60, 0.20 * fh)    # cy ~.88
    kept = filter_candidates([presenter, right_audience, left_audience], fw, fh,
                             roi=(0.18, 0.0, 0.80, 0.82), max_h=0.85)
    assert kept == [presenter]   # only the on-stage presenter survives


def test_filter_candidates_noop_without_roi_or_maxh():
    fw, fh = 1280, 720
    boxes = [Box(10, 10, 20, 20), Box(900, 600, 50, 50)]
    assert filter_candidates(boxes, fw, fh) == boxes


def test_iou_and_keep_lock():
    a = Box(0, 0, 100, 100)
    overlap = Box(10, 10, 100, 100)     # high IoU with a
    disjoint = Box(500, 500, 20, 20)
    assert iou(a, a) == 1.0
    assert 0.0 < iou(a, overlap) < 1.0
    assert iou(a, disjoint) == 0.0
    assert keep_lock(a, [disjoint, overlap]) is overlap
    assert keep_lock(a, [disjoint]) is None   # nothing continues the lock
