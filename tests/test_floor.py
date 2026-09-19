"""Floor constraint: reject detections that are not standing on the stage floor.

Scenario used throughout: a 640x360 frame (so the optical centre is row 180) and a
calibration of 1000 px per unit of normalised tilt, which makes 1 px = 0.001 tilt and
keeps the arithmetic readable.

    feet at row 300  ->  tilt -0.120   a presenter standing downstage
    feet at row 240  ->  tilt -0.060   a presenter at the BACK of the stage
    feet at row 200  ->  tilt -0.020   a face on the LED wall, floating
"""

import pytest

from ptztrack.models import Box
from ptztrack.track.floor import (FloorCal, calibrate_floor_from, filter_on_floor,
                                  floor_line_y, foot_tilt, on_floor, pixels_per_tilt,
                                  tilt_at_y, y_at_tilt)

H = 360
K = 1000.0
CURVE = ((0.0, K),)
# Feet of someone at the back of the stage, from the numbers in the docstring.
CAL = FloorCal(curve=CURVE, floor_tilt=-0.060, margin=0.02)


def box_with_feet_at(y_bottom: float, h: float = 80.0) -> Box:
    return Box(x=100.0, y=y_bottom - h, w=30.0, h=h)


# --- pixels_per_tilt -------------------------------------------------------

def test_single_point_curve_is_flat():
    assert pixels_per_tilt(0.0, CURVE) == K
    assert pixels_per_tilt(0.9, CURVE) == K


def test_interpolates_between_measured_points():
    curve = ((0.0, 1000.0), (1.0, 3000.0))
    assert pixels_per_tilt(0.5, curve) == pytest.approx(2000.0)
    assert pixels_per_tilt(0.25, curve) == pytest.approx(1500.0)


def test_clamps_outside_the_measured_range():
    # Extrapolating a focal-length curve past its measurements would place the floor
    # line confidently in the wrong spot; hold the end values instead.
    curve = ((0.2, 1000.0), (0.8, 3000.0))
    assert pixels_per_tilt(0.0, curve) == 1000.0
    assert pixels_per_tilt(1.0, curve) == 3000.0


def test_empty_or_degenerate_curve_gives_none():
    assert pixels_per_tilt(0.5, ()) is None
    assert pixels_per_tilt(0.5, ((0.0, 0.0),)) is None


# --- geometry --------------------------------------------------------------

def test_tilt_at_y_is_camera_tilt_at_the_optical_centre():
    assert tilt_at_y(H / 2, H, 0.25, K) == pytest.approx(0.25)


def test_rows_below_centre_are_lower_tilt():
    assert tilt_at_y(300, H, 0.0, K) == pytest.approx(-0.120)
    assert tilt_at_y(60, H, 0.0, K) == pytest.approx(+0.120)


def test_tilt_moves_with_the_camera():
    # The whole point: a fixed room feature keeps its world tilt as the camera pans/tilts.
    assert tilt_at_y(300, H, 0.10, K) == pytest.approx(-0.020)


def test_y_at_tilt_round_trips():
    for y in (0.0, 90.0, 180.0, 300.0, 359.0):
        t = tilt_at_y(y, H, -0.05, K)
        assert y_at_tilt(t, H, -0.05, K) == pytest.approx(y)


def test_foot_tilt_uses_the_bottom_edge_not_the_centre():
    b = box_with_feet_at(300)
    assert foot_tilt(b, H, 0.0, K) == pytest.approx(-0.120)


# --- the actual decision ---------------------------------------------------

def test_presenter_on_the_floor_is_kept():
    assert on_floor(box_with_feet_at(300), H, 0.0, 0.0, CAL) is True


def test_presenter_at_the_back_of_the_stage_is_kept():
    # Exactly on the calibrated line — must not be rejected by an off-by-one.
    assert on_floor(box_with_feet_at(240), H, 0.0, 0.0, CAL) is True


def test_face_on_the_led_wall_is_rejected():
    assert on_floor(box_with_feet_at(200), H, 0.0, 0.0, CAL) is False


def test_margin_allows_someone_on_a_riser():
    # Feet 15px above the floor line: on a platform, not on the wall.
    assert on_floor(box_with_feet_at(225), H, 0.0, 0.0, CAL) is True


def test_cropped_feet_pass():
    # A tight/COWBOY shot puts the box bottom at the frame edge, which reads as below
    # the floor line. This guard must never be what deletes a subject in a tight shot.
    assert on_floor(box_with_feet_at(H, h=H), H, 0.0, 0.0, CAL) is True


def test_decision_follows_the_camera_tilting_up():
    # Tilt the camera up by 0.06 and the wall face moves DOWN the frame, but its world
    # tilt is unchanged, so it stays rejected. This is the property a fixed y-threshold
    # would not have.
    wall = box_with_feet_at(260)          # row 260 while cam_tilt = +0.06
    assert foot_tilt(wall, H, 0.06, K) == pytest.approx(-0.020)
    assert on_floor(wall, H, 0.06, 0.0, CAL) is False


# --- fail open -------------------------------------------------------------

def test_no_calibration_filters_nothing():
    boxes = [box_with_feet_at(200), box_with_feet_at(300)]
    assert filter_on_floor(boxes, H, 0.0, 0.0, None) == boxes
    assert filter_on_floor(boxes, H, 0.0, 0.0, FloorCal()) == boxes


def test_missing_telemetry_filters_nothing():
    # Integrated command position is not accurate enough to delete a subject on.
    boxes = [box_with_feet_at(200)]
    assert filter_on_floor(boxes, H, None, 0.0, CAL) == boxes
    assert filter_on_floor(boxes, H, 0.0, None, CAL) == boxes


def test_floor_tilt_of_none_is_not_usable():
    assert FloorCal(curve=CURVE).usable is False
    assert CAL.usable is True


# --- filtering + overlay ---------------------------------------------------

def test_filter_keeps_the_presenter_and_drops_the_wall():
    presenter, wall = box_with_feet_at(300), box_with_feet_at(200)
    assert filter_on_floor([presenter, wall], H, 0.0, 0.0, CAL) == [presenter]


def test_floor_line_y_is_drawable_and_matches_the_calibration():
    assert floor_line_y(H, 0.0, 0.0, CAL) == pytest.approx(240.0)
    assert floor_line_y(H, 0.0, 0.0, None) is None
    assert floor_line_y(H, None, 0.0, CAL) is None


# --- calibration helper ----------------------------------------------------

def test_calibrate_floor_from_a_subject_at_the_back():
    b = box_with_feet_at(240)
    assert calibrate_floor_from(b, H, 0.0, 0.0, CURVE) == pytest.approx(-0.060)


def test_calibrate_floor_needs_a_curve():
    assert calibrate_floor_from(box_with_feet_at(240), H, 0.0, 0.0, ()) is None


# --- persistence -----------------------------------------------------------

def test_round_trips_through_json():
    import json
    from ptztrack.track.floor import dump_all, load_all

    cals = {"192.168.0.14": CAL, "192.168.0.22": FloorCal()}
    back = load_all(json.loads(json.dumps(dump_all(cals))))
    assert back["192.168.0.14"] == CAL
    assert back["192.168.0.22"].usable is False


def test_malformed_file_degrades_to_uncalibrated():
    # Loaded at startup on a show machine: a bad file must not stop cameras arming.
    from ptztrack.track.floor import from_dict, load_all

    assert from_dict(None).usable is False
    assert from_dict({"curve": "nonsense"}).usable is False
    assert from_dict({"curve": [[0.0, 1000.0]], "floor_tilt": "x"}).usable is False
    assert load_all(None) == {}


def test_partial_entry_keeps_what_it_can():
    from ptztrack.track.floor import from_dict

    cal = from_dict({"curve": [[0.0, 900.0]]})      # swept but floor not set yet
    assert cal.curve == ((0.0, 900.0),)
    assert cal.floor_tilt is None
    assert cal.usable is False


# --- negative k: the real cameras ------------------------------------------
# The live sweep measured k NEGATIVE on every AW head (about -2100 at wide), meaning an
# increasing reported tilt points the camera DOWN. A tilt-space comparison inverts under
# that convention and would keep the wall while rejecting the presenter, so these lock
# the sign-agnostic behaviour in.

NEG_K = -2000.0
NEG_CURVE = ((0.0, NEG_K),)
# Someone at the back of the stage with feet on row 240.
NEG_CAL = FloorCal(curve=NEG_CURVE,
                   floor_tilt=(H / 2 - 240) / NEG_K,     # = +0.030
                   margin=0.01)


def test_negative_k_floor_tilt_has_the_opposite_sign():
    assert NEG_CAL.floor_tilt == pytest.approx(+0.030)


def test_negative_k_keeps_the_presenter():
    assert on_floor(box_with_feet_at(300), H, 0.0, 0.0, NEG_CAL) is True


def test_negative_k_rejects_the_wall():
    assert on_floor(box_with_feet_at(150), H, 0.0, 0.0, NEG_CAL) is False


def test_negative_k_floor_line_lands_where_it_was_calibrated():
    assert floor_line_y(H, 0.0, 0.0, NEG_CAL) == pytest.approx(240.0)


def test_negative_k_holds_as_the_camera_moves():
    # Camera tilts (reported value up = points DOWN here); the wall must stay rejected.
    cal, cam_tilt = NEG_CAL, 0.02
    line = floor_line_y(H, cam_tilt, 0.0, cal)
    wall = box_with_feet_at(line - 60)
    floorer = box_with_feet_at(line + 60)
    assert on_floor(wall, H, cam_tilt, 0.0, cal) is False
    assert on_floor(floorer, H, cam_tilt, 0.0, cal) is True


# --- partial detections: the live false-rejection --------------------------
# Measured on stage: a presenter in plain sight was REJECTED because dark trousers on a
# dark floor left his box ending ~20px above the floor line, while click-to-follow (which
# bypasses this guard) locked him instantly. The box bottom is only the feet when the
# detector can SEE the feet, so the slack has to scale with the subject's own height.

def test_partially_detected_person_is_kept():
    # 200px-tall box whose bottom sits 20px ABOVE the floor line: legs not segmented.
    b = box_with_feet_at(220, h=200)
    assert on_floor(b, H, 0.0, 0.0, CAL) is True


def test_wall_face_still_rejected_despite_the_slack():
    # 150px face sitting 90px above the floor line — most of its own height up.
    b = box_with_feet_at(150, h=150)
    assert on_floor(b, H, 0.0, 0.0, CAL) is False


def test_slack_scales_with_subject_height_not_a_fixed_margin():
    # Same gap above the line, different subject sizes: the big one is plausibly a
    # part-detected person, the small one is not.
    big = box_with_feet_at(200, h=240)
    small = box_with_feet_at(200, h=40)
    assert on_floor(big, H, 0.0, 0.0, CAL) is True
    assert on_floor(small, H, 0.0, 0.0, CAL) is False
