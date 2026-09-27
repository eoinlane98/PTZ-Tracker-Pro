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


# ---- sticky group: stay locked on the same people ---------------------------------
from ptztrack.track.select import StickyGroup  # noqa: E402

W = 640


def _person(cx, h, top=40):
    return Box(cx - 30, top, 60, h)


def test_group_membership_survives_box_height_flicker():
    """Seated legs flick in and out of view; the stateless rule re-anchors on each flicker."""
    g = StickyGroup(confirm=3, drop=3)
    a, b = _person(150, 200), _person(450, 200)
    first = g.update([a, b], W)
    for h_a, h_b in ((200, 90), (95, 200), (200, 200), (80, 200)):
        box = g.update([_person(150, h_a), _person(450, h_b)], W)
        assert len(g.members) == 2
        assert abs(box.cx - first.cx) < 5    # still framing both of them


def test_newcomer_joins_only_after_being_seen_consistently():
    g = StickyGroup(confirm=3, drop=3)
    a, new = _person(150, 200), _person(300, 200)
    g.update([a], W)
    assert len(g.members) == 1
    g.update([a, new], W)
    g.update([a, new], W)
    assert len(g.members) == 1               # two sightings: not yet
    g.update([a, new], W)
    assert len(g.members) == 2               # third: joins


def test_someone_passing_through_never_joins():
    g = StickyGroup(confirm=4, drop=3)
    a = _person(150, 200)
    g.update([a], W)
    for x in (250, 330, 410):                # walks across, different box each time
        g.update([a, _person(x, 200)], W)
    g.update([a], W)
    assert len(g.members) == 1


def test_a_missed_detection_coasts_instead_of_reframing():
    g = StickyGroup(confirm=3, drop=3)
    a, b = _person(150, 200), _person(450, 200)
    full = g.update([a, b], W)
    held = g.update([a], W)                  # b missed for one frame
    assert abs(held.w - full.w) < 1e-6


def test_member_gone_for_good_is_dropped():
    g = StickyGroup(confirm=3, drop=3)
    a, b = _person(150, 200), _person(450, 200)
    g.update([a, b], W)
    for _ in range(3):
        g.update([a], W)
    assert len(g.members) == 1
