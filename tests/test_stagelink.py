"""Linking a PTZ to the overview's stage map.

A synthetic rig: an overview camera and a PTZ both look at a flat stage. The "truth" is
a known homography from overview floor pixels to the PTZ's projected pan/tilt plane, so
fitting from a handful of captured points must recover it.
"""

import math

import numpy as np
import pytest

from ptztrack.models import Box
from ptztrack.track.stagelink import (StageLink, apply, fit, from_plane, gate,
                                      pixel_to_pt, pt_to_pixel, to_plane)

TRUE_H = np.array([[0.9, 0.05, -0.45], [0.02, -1.4, 0.55], [0.01, 0.3, 1.0]])


def truth(u, v):
    return from_plane(*apply(TRUE_H, u, v))


def test_plane_round_trip():
    for p, t in [(0.0, 0.0), (0.1, -0.05), (-0.2, 0.08), (0.25, -0.15)]:
        q = from_plane(*to_plane(p, t))
        assert q == pytest.approx((p, t), abs=1e-12)


def test_fit_recovers_a_homography_from_five_plus_points():
    src = [(0.1, 0.52), (0.9, 0.51), (0.05, 0.59), (0.95, 0.57), (0.5, 0.53), (0.45, 0.58)]
    dst = [apply(TRUE_H, *s) for s in src]
    h = fit(src, dst)
    for u, v in [(0.5, 0.55), (0.3, 0.53), (0.8, 0.58)]:
        assert apply(h, u, v) == pytest.approx(apply(TRUE_H, u, v), abs=1e-9)


def test_fewer_than_five_points_fit_affine():
    src = [(0.1, 0.52), (0.9, 0.51), (0.05, 0.59), (0.95, 0.57)]
    h = fit(src, [(0, 0), (1, 0), (0, 1), (1, 1)])
    assert h[2, 0] == pytest.approx(0) and h[2, 1] == pytest.approx(0)


def test_three_points_fall_back_to_affine():
    src = [(0.1, 0.52), (0.9, 0.51), (0.5, 0.59)]
    dst = [(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)]
    h = fit(src, dst)
    assert h[2, 0] == pytest.approx(0) and h[2, 1] == pytest.approx(0)
    for s, d in zip(src, dst):
        assert apply(h, *s) == pytest.approx(d, abs=1e-9)


def test_fit_needs_three_points():
    with pytest.raises(ValueError):
        fit([(0, 0), (1, 1)], [(0, 0), (1, 1)])


def test_link_maps_overview_feet_to_pan_tilt():
    pts = [(0.1, 0.52), (0.9, 0.51), (0.05, 0.59), (0.95, 0.57), (0.5, 0.55), (0.3, 0.57)]
    link = StageLink(True, [[list(p), list(truth(*p))] for p in pts])
    link.refit()
    assert link.calibrated
    assert link.overview_to_pt(0.3, 0.56) == pytest.approx(truth(0.3, 0.56), abs=1e-9)
    assert max(link.residuals()) < 1e-6


def test_link_round_trips_through_json_and_refits():
    pts = [(0.1, 0.52), (0.9, 0.51), (0.05, 0.59), (0.95, 0.57), (0.5, 0.55), (0.3, 0.57)]
    link = StageLink(True, [[list(p), list(truth(*p))] for p in pts])
    again = StageLink.load(link.dump())
    assert again.enabled and again.calibrated
    assert again.overview_to_pt(0.4, 0.55) == pytest.approx(truth(0.4, 0.55), abs=1e-9)


def test_uncalibrated_link_maps_nothing():
    assert StageLink.load({"enabled": True, "points": []}).overview_to_pt(0.5, 0.5) is None


@pytest.mark.parametrize("k,pan_dir", [(-900.0, -1.0), (900.0, 1.0), (-2500.0, 1.0)])
def test_pixel_and_pan_tilt_are_inverse(k, pan_dir):
    args = (640, 360, 0.12, -0.03, k, pan_dir)
    for px, py in [(320, 180), (100, 300), (600, 20)]:
        tp, tt = pixel_to_pt(px, py, *args)
        assert pt_to_pixel(tp, tt, *args) == pytest.approx((px, py))


def test_frame_centre_is_where_the_camera_points():
    assert pixel_to_pt(320, 180, 640, 360, 0.2, -0.1, -900.0, -1.0) == (0.2, -0.1)


def test_row_above_centre_is_higher_tilt_in_drive_terms():
    # Desktop UE150: driving UP makes the reported tilt FALL, and the sweep measures k
    # negative to match. A row above centre must therefore report a LOWER tilt value.
    _, tt = pixel_to_pt(320, 100, 640, 360, 0.0, 0.0, -900.0, -1.0)
    assert tt < 0.0


# ---------------------------------------------------------------- gate
FW, FH = 640, 360


def person(cx, bottom, h=200.0, w=60.0):
    return Box(cx - w / 2, bottom - h, w, h)


def test_gate_keeps_the_person_the_overview_put_on_stage():
    p = person(300, 330)
    assert gate([p], [(310, 335)], FW, FH) == [p]


def test_gate_drops_people_no_on_stage_target_accounts_for():
    audience = person(100, 350)
    assert gate([audience], [(500, 300)], FW, FH) == []


def test_gate_drops_everyone_when_nobody_is_on_stage():
    assert gate([person(300, 330)], [], FW, FH) == []


def test_presenter_beats_their_picture_on_the_wall_behind_them():
    presenter = person(320, 340, h=180)
    wall_face = Box(280, 20, 90, 120)       # same column, feet floating mid-frame
    assert gate([wall_face, presenter], [(322, 345)], FW, FH) == [presenter]


def test_wall_face_alone_is_not_taken_for_the_presenter():
    # The PTZ missed the presenter; the picture of them on the wall must not stand in.
    wall_face = Box(280, 20, 90, 120)
    assert gate([wall_face], [(322, 345)], FW, FH) == []


def test_cropped_feet_still_match_in_a_tight_shot():
    # Cowboy shot: the box runs off the bottom of the frame; the real feet are below it.
    tight = Box(250, 30, 140, 330)
    assert gate([tight], [(318, 520)], FW, FH) == [tight]


def test_each_target_claims_one_box_and_each_box_one_target():
    a, b = person(200, 330), person(420, 330)
    assert gate([a, b], [(205, 332), (415, 334)], FW, FH) == [a, b]
    assert gate([a, b], [(205, 332)], FW, FH) == [a]


def test_horizontal_tolerance_scales_with_box_width():
    wide = person(320, 340, w=200)
    assert gate([wide], [(410, 340)], FW, FH) == [wide]
    assert gate([person(320, 340, w=30)], [(410, 340)], FW, FH) == []


def test_repeat_captures_of_one_spot_count_once():
    pts = [(0.9, 0.54), (0.901, 0.543), (0.16, 0.56), (0.5, 0.555)]
    link = StageLink(True, [[list(p), list(truth(*p))] for p in pts])
    assert len(link.spots()) == 3


def test_duplicate_spot_cannot_fold_the_stage():
    # The live failure: the same spot captured twice plus two others. Fitted as a
    # 4-point homography this folded the whole stage into a narrow band; the averaged,
    # affine fit must keep left and right far apart.
    pts = [((0.900, 0.540), (0.0876, 0.0141)), ((0.901, 0.543), (0.0881, 0.0139)),
           ((0.161, 0.561), (0.1584, 0.0092)), ((0.503, 0.554), (0.1361, 0.0109))]
    link = StageLink(True, [[list(a), list(b)] for a, b in pts])
    link.refit()
    left = link.overview_to_pt(0.161, 0.561)[0]
    right = link.overview_to_pt(0.9, 0.541)[0]
    assert left == pytest.approx(0.1584, abs=2e-3)
    assert right == pytest.approx(0.0878, abs=2e-3)


def test_holdout_is_honest_where_residuals_are_not():
    # Four spots fit affine: residuals of a noisy point are nonzero, and holdout exists.
    pts = [(0.1, 0.52), (0.9, 0.51), (0.05, 0.59), (0.95, 0.57)]
    link = StageLink(True, [[list(p), list(truth(*p))] for p in pts])
    link.refit()
    assert len(link.holdout()) == 4
    three = StageLink(True, [[list(p), list(truth(*p))] for p in pts[:3]])
    three.refit()
    assert three.holdout() == [] and max(three.residuals()) < 1e-9


def test_spots_in_one_line_across_the_stage_fit_across_only():
    pts = [(0.9, 0.541), (0.503, 0.554), (0.161, 0.561)]
    link = StageLink(True, [[list(p), list(truth(*p))] for p in pts])
    link.refit()
    assert link.mode == "across"
    for p in pts:
        assert link.overview_to_pt(*p) == pytest.approx(truth(*p), abs=1e-9)


def test_across_fit_does_not_run_wild_past_the_outermost_spot():
    pts = [(0.3, 0.55), (0.5, 0.55), (0.7, 0.551)]
    link = StageLink(True, [[list(p), list(truth(*p))] for p in pts])
    link.refit()
    assert link.overview_to_pt(1.0, 0.55) == link.overview_to_pt(0.75, 0.55)


def test_front_and_back_spots_enable_the_2d_fit():
    pts = [(0.1, 0.53), (0.9, 0.52), (0.5, 0.54), (0.1, 0.58), (0.9, 0.57)]
    link = StageLink(True, [[list(p), list(truth(*p))] for p in pts])
    link.refit()
    assert link.mode == "2d"
    assert link.overview_to_pt(0.4, 0.56) == pytest.approx(truth(0.4, 0.56), abs=1e-6)


def test_front_row_head_cut_off_at_the_bottom_does_not_steal_the_presenter():
    # Wide shot: the presenter stands on stage with feet in frame; a front-row head is
    # cut off at the bottom of the picture and overlaps the stage. The presenter's feet
    # are predicted INSIDE the frame, so a box with no feet cannot be them.
    presenter = person(300, 200, h=70, w=25)
    head = Box(260, 150, 120, 210)            # bottom at 360 = cut off, top above feet
    assert gate([head, presenter], [(305, 204)], FW, FH) == [presenter]
    assert gate([head], [(305, 204)], FW, FH) == []


def test_cut_off_box_still_matches_when_the_feet_are_below_the_frame():
    tight = Box(250, 30, 140, 330)
    assert gate([tight], [(318, 340)], FW, FH) == [tight]     # feet at the bottom edge
    assert gate([tight], [(318, 300)], FW, FH) == []          # feet should be visible


def test_angle_floor_widens_a_tight_shot():
    p = person(320, 340, w=30)
    assert gate([p], [(400, 340)], FW, FH) == []
    assert gate([p], [(400, 340)], FW, FH, min_x_px=90) == [p]
