"""Target-selection tests (pure)."""

from ptztrack.models import Box
from ptztrack.track.select import iou, keep_lock, pick_target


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


def test_iou_and_keep_lock():
    a = Box(0, 0, 100, 100)
    overlap = Box(10, 10, 100, 100)     # high IoU with a
    disjoint = Box(500, 500, 20, 20)
    assert iou(a, a) == 1.0
    assert 0.0 < iou(a, overlap) < 1.0
    assert iou(a, disjoint) == 0.0
    assert keep_lock(a, [disjoint, overlap]) is overlap
    assert keep_lock(a, [disjoint]) is None   # nothing continues the lock
