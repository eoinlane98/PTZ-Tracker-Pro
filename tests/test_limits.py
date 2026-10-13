"""Pan/tilt soft limits: pure ramp logic + closed-loop bound enforcement."""

from ptztrack.camera.mock import MockCamera
from ptztrack.models import Box, PanTiltZoom
from ptztrack.track.controller import ControllerConfig, TrackController
from ptztrack.track.limits import ramp_axis, soft_limit
from ptztrack.track.loop import TrackingLoop


# --- pure ramp -------------------------------------------------------------

def test_drive_unaffected_away_from_limits():
    assert ramp_axis(0.8, 0.0, -1.0, 1.0, 0.15) == 0.8


def test_drive_zeroed_at_and_past_bound():
    assert ramp_axis(0.8, 1.0, -1.0, 1.0, 0.15) == 0.0     # at hi, pushing +
    assert ramp_axis(0.8, 1.2, -1.0, 1.0, 0.15) == 0.0     # past hi
    assert ramp_axis(-0.8, -1.0, -1.0, 1.0, 0.15) == 0.0   # at lo, pushing -


def test_drive_ramps_within_margin():
    # halfway into the margin -> halved drive
    out = ramp_axis(0.8, 1.0 - 0.075, -1.0, 1.0, 0.15)
    assert abs(out - 0.8 * 0.5) < 1e-9


def test_opposite_direction_unrestricted_at_bound():
    # at hi, driving back toward center is untouched
    assert ramp_axis(-0.8, 1.0, -1.0, 1.0, 0.15) == -0.8


def test_soft_limit_preserves_zoom():
    cmd = PanTiltZoom(0.8, 0.8, 0.5)
    out = soft_limit(cmd, 1.0, 1.0, (-1.0, 1.0), (-1.0, 1.0), 0.15)
    assert out.pan == 0.0 and out.tilt == 0.0 and out.zoom == 0.5


# --- closed loop: camera never crosses the bound ---------------------------

class _RightWorld:
    """Subject pinned far right so the controller keeps commanding +pan."""

    def __init__(self, w=1280, h=720):
        self._w, self._h = w, h

    @property
    def width(self):
        return self._w

    @property
    def height(self):
        return self._h

    def read(self):
        return object()

    def detect(self, frame):
        return [Box(self._w * 0.95 - 30, self._h * 0.5 - 60, 60, 120)]


def test_camera_holds_at_soft_limit():
    t = [0.0]
    clock = lambda: t[0]  # noqa: E731
    cam = MockCamera(clock=clock, pan_rate=0.6)   # match the loop's limit_pan_rate
    world = _RightWorld()
    loop = TrackingLoop(
        world, world, TrackController(ControllerConfig()), cam,
        aim_x=0.5, aim_y=0.5, pan_limits=(-0.5, 0.5), limit_margin=0.15,
        limit_pan_rate=0.6, clock=clock,
    )
    dt = 0.05
    for i in range(400):
        t[0] = i * dt
        loop.run_once()
    # subject pulls the camera right, but the soft limit holds it at +0.5
    assert cam.pan <= 0.5 + 0.02
    assert cam.pan > 0.4          # it did travel to the limit, not stop early


def test_reversed_axis_ramps_on_the_way_out():
    # A desktop UE150: a positive drive makes the reported position FALL. Heading for the
    # low bound means a POSITIVE drive, and that is what must be slowed, then stopped.
    from ptztrack.track.limits import soft_limit
    from ptztrack.models import PanTiltZoom
    lims = (-0.5, 0.5)
    near_lo = soft_limit(PanTiltZoom(0.8, 0.0), -0.45, 0.0, lims, (-1, 1), 0.15, pan_dir=-1)
    assert 0.0 < near_lo.pan < 0.8                       # eased into the bound
    past_lo = soft_limit(PanTiltZoom(0.8, 0.0), -0.6, 0.0, lims, (-1, 1), 0.15, pan_dir=-1)
    assert past_lo.pan == 0.0                            # cannot go further out
    back_in = soft_limit(PanTiltZoom(-0.8, 0.0), -0.6, 0.0, lims, (-1, 1), 0.15, pan_dir=-1)
    assert back_in.pan == -0.8                           # can always come back


def test_reversed_tilt_independent_of_pan():
    from ptztrack.track.limits import soft_limit
    from ptztrack.models import PanTiltZoom
    out = soft_limit(PanTiltZoom(0.0, 0.8), 0.0, -0.6, (-1, 1), (-0.5, 0.5), 0.15,
                     pan_dir=1, tilt_dir=-1)
    assert out.tilt == 0.0
    out = soft_limit(PanTiltZoom(0.0, -0.8), 0.0, -0.6, (-1, 1), (-0.5, 0.5), 0.15,
                     pan_dir=1, tilt_dir=-1)
    assert out.tilt == -0.8


def test_default_direction_unchanged():
    from ptztrack.track.limits import soft_limit
    from ptztrack.models import PanTiltZoom
    out = soft_limit(PanTiltZoom(0.8, 0.0), 0.6, 0.0, (-0.5, 0.5), (-1, 1), 0.15)
    assert out.pan == 0.0


def test_query_install():
    from ptztrack.camera import aw
    c = aw.AWClient(host="cam")
    for reply, want in [("iNS0", "desktop"), ("iNS1", "hanging"), ("eR1", None)]:
        c._get = lambda url, r=reply: r
        assert c.query_install() == want
