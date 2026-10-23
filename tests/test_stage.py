"""Stage zones: who counts as standing on the stage, judged by their feet.

Scenario: a 1920x1080 overview. The stage is the lower-middle band of the picture,
with the LED wall's foot cut out of its back-centre as an exclude zone.
"""

from ptztrack.models import Box
from ptztrack.track.stage import (EXCLUDE, STAGE, StageMap, Zone, feet,
                                  point_in_polygon)

FW, FH = 1920, 1080
STAGE_ZONE = Zone("stage", STAGE, [(0.2, 0.5), (0.8, 0.5), (0.9, 0.8), (0.1, 0.8)])
LED_FOOT = Zone("led wall", EXCLUDE, [(0.4, 0.5), (0.6, 0.5), (0.6, 0.6), (0.4, 0.6)])
MAP = StageMap([STAGE_ZONE, LED_FOOT], pose=(0.1, -0.2, 0.3))


def person(fx: float, fy: float, h: float = 120.0) -> Box:
    """A person whose feet are at normalised (fx, fy)."""
    return Box(x=fx * FW - 15, y=fy * FH - h, w=30, h=h)


def test_point_in_polygon_handles_concave_shapes():
    # An L: the notch at top-right is outside even though it is inside the bounding box.
    ell = [(0, 0), (0.5, 0), (0.5, 0.5), (1, 0.5), (1, 1), (0, 1)]
    assert point_in_polygon(0.25, 0.25, ell)
    assert point_in_polygon(0.75, 0.75, ell)
    assert not point_in_polygon(0.75, 0.25, ell)


def test_degenerate_polygon_contains_nothing():
    assert not point_in_polygon(0.5, 0.5, [(0, 0), (1, 1)])


def test_feet_are_the_bottom_centre():
    assert feet(person(0.5, 0.7), FW, FH) == (0.5, 0.7)


def test_presenter_on_stage():
    assert MAP.on_stage(0.3, 0.7)


def test_audience_in_front_of_stage_is_not_on_it():
    assert not MAP.on_stage(0.5, 0.9)


def test_exclude_zone_wins_inside_stage():
    assert not MAP.on_stage(0.5, 0.55)
    assert MAP.on_stage(0.5, 0.7)


def test_tall_person_judged_by_feet_not_head():
    # Head and body over the LED wall's area, feet downstage of it: on stage.
    tall = person(0.5, 0.7, h=600)
    [(_, on)] = MAP.classify([tall], FW, FH)
    assert on


def test_face_on_led_wall_is_rejected():
    # A giant face whose box ends above the stage floor entirely.
    face = Box(x=0.45 * FW, y=0.1 * FH, w=200, h=250)
    [(_, on)] = MAP.classify([face], FW, FH)
    assert not on


def test_unconfigured_until_a_stage_zone_exists():
    assert not StageMap().configured
    assert not StageMap([LED_FOOT]).configured
    assert MAP.configured


def test_crop_covers_stage_and_the_space_above_it():
    x0, y0, x1, y1 = MAP.crop(FW, FH, above=0.2, side=0.0)
    assert (x0, x1) == (int(0.1 * FW), int(0.9 * FW))
    assert y0 == int((0.5 - 0.2) * FH)      # room for someone at the very back
    assert y1 >= int(0.8 * FH)


def test_crop_is_full_frame_when_unconfigured():
    assert StageMap().crop(FW, FH) == (0, 0, FW, FH)


def test_round_trip():
    again = StageMap.load(MAP.dump())
    assert again.pose == MAP.pose
    assert [(z.name, z.kind, z.points) for z in again.zones] == \
           [(z.name, z.kind, z.points) for z in MAP.zones]


def test_load_drops_shapes_that_are_not_polygons():
    d = {"zones": [{"name": "line", "kind": STAGE, "points": [[0, 0], [1, 1]]},
                   {"name": "bad", "kind": "nonsense", "points": [[0, 0], [1, 0], [1, 1]]}]}
    assert StageMap.load(d).zones == []
