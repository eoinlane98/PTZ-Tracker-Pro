"""The floor guard wired into the tracking loop — no hardware, no wall clock.

The scene is the real failure: a presenter standing on the stage floor, and a BIGGER
detection floating above the floor line (a face on the LED wall). ``largest`` framing
would take the wall every time, so if the guard is wired in correctly the loop must
still choose the presenter.
"""

from ptztrack.camera.mock import MockCamera
from ptztrack.models import Box
from ptztrack.track.controller import ControllerConfig, TrackController
from ptztrack.track.floor import FloorCal
from ptztrack.track.loop import TrackingLoop

W, H = 640, 360
CAL = FloorCal(curve=((0.0, 1000.0),), floor_tilt=-0.060, margin=0.02)

# Feet at row 330 -> tilt -0.150: on the floor, and deliberately the SMALLER box.
PRESENTER = Box(x=80.0, y=250.0, w=40.0, h=80.0)
# Feet at row 200 -> tilt -0.020: floating above the floor line, and much bigger.
WALL_FACE = Box(x=300.0, y=50.0, w=150.0, h=150.0)


class Scene:
    """Static two-subject scene; the detector reads it rather than a real frame."""

    width = W
    height = H

    def read(self):
        return object()


class Detector:
    def detect(self, _frame):
        return [PRESENTER, WALL_FACE]


def build(floor_cal):
    t = [0.0]
    clock = lambda: t[0]  # noqa: E731
    cam = MockCamera(clock=clock)
    loop = TrackingLoop(
        Scene(), Detector(), TrackController(ControllerConfig()), cam,
        target_mode="largest", clock=clock,
        read_position=lambda: (0.0, 0.0), read_zoom=lambda: 0.0,
        floor_cal=floor_cal,
    )
    return loop, t


def test_without_the_guard_the_wall_wins():
    """Establishes that the scene really is a trap — otherwise the next test proves nothing."""
    loop, t = build(None)
    t[0] = 0.1
    loop.run_once()
    assert loop._locked == WALL_FACE


def test_the_guard_makes_the_loop_choose_the_presenter():
    loop, t = build(CAL)
    t[0] = 0.1
    loop.run_once()
    assert loop._locked == PRESENTER


def test_click_to_follow_can_still_pick_the_wall():
    """The operator overrides the guard: every detection stays in candidates.

    If the floor line is ever miscalibrated, the operator must still be able to click a
    real person. Filtering candidates as well would take that escape hatch away.
    """
    loop, t = build(CAL)
    t[0] = 0.1
    res = loop.run_once()
    assert PRESENTER in res.candidates
    assert WALL_FACE in res.candidates


def test_no_telemetry_fails_open():
    """Position unreadable -> filter nothing, rather than delete the subject."""
    t = [0.0]
    clock = lambda: t[0]  # noqa: E731
    cam = MockCamera(clock=clock)
    loop = TrackingLoop(
        Scene(), Detector(), TrackController(ControllerConfig()), cam,
        target_mode="largest", clock=clock,
        read_position=lambda: None, read_zoom=lambda: None,
        floor_cal=CAL,
    )
    t[0] = 0.1
    loop.run_once()
    assert loop._locked == WALL_FACE      # unfiltered, because we could not tell


def test_guard_holds_as_the_camera_tilts():
    """A fixed y-threshold would break here; a world-tilt one must not.

    Point the camera 0.06 up: both subjects move down the frame, but their world tilts
    are unchanged, so the wall must stay rejected.
    """
    tilted_presenter = Box(x=80.0, y=310.0, w=40.0, h=80.0)   # feet row 390 (off-frame)
    tilted_wall = Box(x=300.0, y=110.0, w=150.0, h=150.0)     # feet row 260

    class TiltedDetector:
        def detect(self, _frame):
            return [tilted_presenter, tilted_wall]

    t = [0.0]
    clock = lambda: t[0]  # noqa: E731
    cam = MockCamera(clock=clock)
    loop = TrackingLoop(
        Scene(), TiltedDetector(), TrackController(ControllerConfig()), cam,
        target_mode="largest", clock=clock,
        read_position=lambda: (0.0, 0.06), read_zoom=lambda: 0.0,
        floor_cal=CAL,
    )
    t[0] = 0.1
    loop.run_once()
    assert loop._locked == tilted_presenter
