"""End-to-end closed-loop test with no hardware, video, or wall clock.

A fake "world" places the subject at a fixed world position; where it appears in
frame depends on the (mock) camera's pan, which is driven by the controller. If the
control law is correct and stable, the subject's horizontal offset must converge to
~0 and the camera must come to aim at the subject. Deterministic via a shared fake
clock, so it can't flake.
"""

from ptztrack.camera.mock import MockCamera
from ptztrack.models import Box
from ptztrack.track.controller import ControllerConfig, TrackController
from ptztrack.track.loop import TrackingLoop


class FakeWorld:
    """Source+geometry: subject at fixed world pan offset; frame pos = f(camera.pan)."""

    def __init__(self, camera, subject_world=0.4, subject_world_y=0.3,
                 w=1280, h=720, gain=0.6):
        self.camera = camera
        self.subject_world = subject_world
        self.subject_world_y = subject_world_y
        self._w, self._h, self.gain = w, h, gain

    @property
    def width(self):
        return self._w

    @property
    def height(self):
        return self._h

    def read(self):
        return object()  # placeholder frame; the detector reads geometry instead

    def current_box(self) -> Box:
        # pan right shifts subject left (subtract pan); tilt up shifts it down (add tilt)
        fx = 0.5 + (self.subject_world - self.camera.pan) * self.gain
        fy = 0.5 + (self.subject_world_y + self.camera.tilt) * self.gain
        cx, cy = fx * self._w, fy * self._h
        bw, bh = 120.0, 240.0
        return Box(cx - bw / 2, cy - bh / 2, bw, bh)

    def offset_x(self) -> float:
        return (self.current_box().cx / self._w - 0.5) * 2.0

    def offset_y(self) -> float:
        return (self.current_box().cy / self._h - 0.5) * 2.0


class FakeDetector:
    def __init__(self, world):
        self.world = world

    def detect(self, frame):
        return [self.world.current_box()]


def test_closed_loop_centers_the_subject():
    t = [0.0]
    clock = lambda: t[0]  # noqa: E731
    cam = MockCamera(clock=clock)
    world = FakeWorld(cam, subject_world=0.4, subject_world_y=0.3)
    loop = TrackingLoop(
        world, FakeDetector(world), TrackController(ControllerConfig()), cam,
        aim_x=0.5, aim_y=0.5, clock=clock,
    )

    assert abs(world.offset_x()) > 0.4 and abs(world.offset_y()) > 0.3  # starts off-center

    dt = 0.05
    for i in range(400):
        t[0] = i * dt
        loop.run_once()

    # both axes pulled to center, and the camera comes to aim at the subject
    assert abs(world.offset_x()) < 0.08
    assert abs(world.offset_y()) < 0.08
    assert abs(cam.pan - world.subject_world) < 0.08
    assert abs(cam.tilt + world.subject_world_y) < 0.08   # tilt aims down to the subject


class ZoomWorld:
    """Subject stays centered; its apparent height grows as the camera zooms in."""

    def __init__(self, camera, base_h=0.25, gain=1.5, w=1280, h=720):
        self.camera = camera
        self.base_h, self.gain = base_h, gain
        self._w, self._h = w, h

    @property
    def width(self):
        return self._w

    @property
    def height(self):
        return self._h

    def read(self):
        return object()

    def current_box(self) -> Box:
        hfrac = self.base_h * (1.0 + self.gain * self.camera.zoom)
        bh = hfrac * self._h
        bw = bh * 0.5
        return Box(self._w / 2 - bw / 2, self._h / 2 - bh / 2, bw, bh)

    def size(self) -> float:
        return self.current_box().h / self._h


def test_zoom_to_size_converges_to_target_height():
    from ptztrack.track.controller import ControllerConfig

    t = [0.0]
    clock = lambda: t[0]  # noqa: E731
    cam = MockCamera(clock=clock)
    world = ZoomWorld(cam, base_h=0.25)        # starts at 0.25 of frame height
    cfg = ControllerConfig(target_size=0.45, size_deadzone=0.02)
    loop = TrackingLoop(world, FakeDetector(world), TrackController(cfg), cam,
                        aim_x=0.5, aim_y=0.5, clock=clock)

    assert world.size() < 0.30                  # too small to start
    dt = 0.05
    for i in range(400):
        t[0] = i * dt
        loop.run_once()

    assert abs(world.size() - 0.45) < 0.03      # zoomed to the target framing
    assert cam.zoom > 0.0                        # via zooming in (tele)


def test_subject_lost_then_camera_stops():
    t = [0.0]
    clock = lambda: t[0]  # noqa: E731
    cam = MockCamera(clock=clock)
    world = FakeWorld(cam, subject_world=0.3)

    class FlakyDetector:
        def __init__(self, world):
            self.world = world
            self.visible = True

        def detect(self, frame):
            return [self.world.current_box()] if self.visible else []

    det = FlakyDetector(world)
    loop = TrackingLoop(world, det, TrackController(ControllerConfig()), cam,
                        lost_grace_s=0.2, clock=clock)

    dt = 0.05
    for i in range(40):
        t[0] = i * dt
        loop.run_once()
    det.visible = False
    last = None
    for i in range(40, 80):
        t[0] = i * dt
        last = loop.run_once()
    # after the grace window with no subject, the command coasts to a full stop
    assert last.found is False
    assert abs(last.command.pan) < 1e-6 and abs(last.command.tilt) < 1e-6
