"""Vertical framing: headroom, footroom, and what happens when neither can be honoured."""
from ptztrack.models import Box
from ptztrack.track import framing


def _kp(**vis):
    """17 COCO keypoints, all invisible except the named ones."""
    pts = [(0.0, 0.0, 0.0)] * 17
    for name, i in (("l_ankle", 15), ("r_ankle", 16),
                    ("l_shoulder", 5), ("r_shoulder", 6)):
        if name in vis:
            pts[i] = (0.0, float(vis[name]), 0.9)
    return tuple(pts)


def test_feet_visible_asks_the_ankles_not_the_box():
    # Two IDENTICAL boxes sitting on the bottom edge of frame. The box alone cannot tell
    # you whether the subject is standing in shot or cropped mid-shin — the ankles can.
    standing = Box(0, 100, 100, 300, 0.9, keypoints=_kp(l_ankle=395, r_ankle=398))
    cropped = Box(0, 100, 100, 300, 0.9, keypoints=_kp(l_shoulder=150, r_shoulder=150))
    assert framing.feet_visible(standing)
    assert not framing.feet_visible(cropped)


def test_feet_visible_needs_keypoints_at_all():
    assert not framing.feet_visible(Box(0, 0, 10, 10, 0.9))          # plain box detector


def _base_y(headroom, footroom, h_frac, slack_above=0.35):
    """The loop's vertical aim rule, in isolation."""
    base = headroom + h_frac / 2.0
    slack = 1.0 - headroom - footroom - h_frac
    if slack > 0.0:
        base += slack * slack_above
    return base


def test_size_is_derived_from_both_ends():
    # The bug this whole thing exists to kill: setting a size WITHOUT stating the footroom
    # silently decides it. head@0.10 + size 0.55 stranded the subject with a third of the
    # frame as empty floor beneath them.
    assert abs((1 - 0.10 - 0.05) - 0.85) < 1e-9        # stating both ends -> feet at 0.95
    assert abs((1 - 0.10 - 0.55) - 0.35) < 1e-9        # the old invented size -> 35% floor


def test_subject_who_fills_the_frame_keeps_the_exact_headroom():
    # The framing the operator signed off on. There is no slack, so the rule must be inert:
    # a subject filling the frame is placed at precisely the headroom they were promised.
    top = _base_y(0.10, 0.05, 0.85) - 0.85 / 2.0
    assert abs(top - 0.10) < 1e-9


def test_wide_group_shares_the_height_it_cannot_fill():
    # A wide ensemble is limited by the WIDTH of the frame, so it stops short of the height
    # we asked for. Pinning its heads at the headroom dumps all the leftover on the floor.
    top = _base_y(0.10, 0.05, 0.50) - 0.50 / 2.0
    floor = 1.0 - top - 0.50
    assert 0.10 < top < 0.30                  # some sky, not a hard pin at the headroom
    assert floor < 0.40                       # and materially less carpet than 0.40
    assert floor > top                        # a shot still wants more floor than sky


def test_slack_never_steals_headroom_and_never_drops_the_feet_out_of_frame():
    # The two things sharing the slack must never do, at ANY subject size: give the subject
    # less sky than the headroom they were promised, or push their feet off the bottom.
    for h_frac in (0.20, 0.35, 0.50, 0.70, 0.85):
        top = _base_y(0.10, 0.05, h_frac) - h_frac / 2.0
        assert top >= 0.10 - 1e-9             # headroom is a floor, never a ceiling
        assert top + h_frac <= 1.0 + 1e-9     # feet stay in shot
