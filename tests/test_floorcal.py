"""Floor calibration: measuring pixels-per-tilt by nudging the camera and correlating.

The camera is faked. A fake "scene" renders a textured image offset by however far the
camera has tilted, so the sweep is exercised end to end — including the sign convention,
which is the part most likely to be quietly backwards.
"""

import numpy as np
import pytest

from ptztrack.track.floor import pixels_per_tilt, tilt_at_y, y_at_tilt
from ptztrack.track.floorcal import (k_from_shift, measure_at_zoom, sweep,
                                     vertical_shift)

H, W = 180, 320


def textured(seed: int = 0) -> np.ndarray:
    """A repeatable, high-contrast scene — phase correlation needs something to lock to."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(H * 3, W), dtype=np.uint8).astype(np.float32)


class FakeCamera:
    """Tilting up by ``d`` moves the picture DOWN the frame by ``d * k`` pixels."""

    def __init__(self, k: float = 1000.0, zoom: float = 0.0, scene=None):
        self.k = k
        self.tilt = 0.0
        self.zoom = zoom
        self.scene = textured() if scene is None else scene
        self.moves: list[float] = []

    def capture(self):
        # Window onto the tall scene. Scene row 0 is the HIGHEST point in the room, so
        # tilting up shows higher content => a LOWER window index, which is what makes
        # the picture appear to move DOWN the frame.
        top = int(round(H - self.tilt * self.k))
        top = max(0, min(self.scene.shape[0] - H, top))
        return self.scene[top:top + H, :]

    def read_tilt(self):
        return self.tilt

    def goto_tilt(self, t):
        self.tilt = t
        self.moves.append(t)

    def read_zoom(self):
        return self.zoom

    def goto_zoom(self, z):
        self.zoom = z


def no_sleep(_s):
    pass


# --- primitives ------------------------------------------------------------

def test_k_from_shift():
    assert k_from_shift(20.0, 0.02) == pytest.approx(1000.0)
    assert k_from_shift(-20.0, 0.02) == pytest.approx(-1000.0)


def test_k_from_shift_refuses_a_zero_move():
    assert k_from_shift(20.0, 0.0) is None


def test_vertical_shift_detects_a_known_offset():
    scene = textured(1)
    a = scene[100:100 + H, :]
    # Window moved UP the scene, so the same content now sits 12px LOWER in the frame.
    b = scene[88:88 + H, :]
    shift, response = vertical_shift(a, b)
    assert shift == pytest.approx(12.0, abs=0.5)
    assert response > 0.1


def test_vertical_shift_rejects_mismatched_frames():
    with pytest.raises(ValueError):
        vertical_shift(np.zeros((10, 10)), np.zeros((12, 12)))


# --- one measurement -------------------------------------------------------

def test_measure_recovers_the_cameras_k():
    cam = FakeCamera(k=800.0)
    k, response = measure_at_zoom(cam.capture, cam.read_tilt, cam.goto_tilt,
                                  delta=0.05, settle=no_sleep)
    assert k == pytest.approx(800.0, rel=0.05)
    assert response > 0.1


def test_measure_puts_the_tilt_back():
    cam = FakeCamera()
    cam.goto_tilt(0.03)
    measure_at_zoom(cam.capture, cam.read_tilt, cam.goto_tilt,
                    delta=0.04, settle=no_sleep)
    assert cam.tilt == pytest.approx(0.03)      # ends where it started


def test_measure_without_telemetry_gives_up():
    cam = FakeCamera()
    k, _ = measure_at_zoom(cam.capture, lambda: None, cam.goto_tilt, settle=no_sleep)
    assert k is None


def test_featureless_scene_is_reported_unmeasurable_not_guessed():
    # A camera staring at a plain black drape: no texture, so no honest measurement.
    flat = np.zeros((H * 3, W), dtype=np.float32)
    cam = FakeCamera(scene=flat)
    k, _ = measure_at_zoom(cam.capture, cam.read_tilt, cam.goto_tilt,
                           delta=0.05, settle=no_sleep)
    assert k is None


# --- the sweep -------------------------------------------------------------

def test_sweep_builds_a_curve_across_zooms():
    cam = FakeCamera(k=900.0)
    curve = sweep(cam.capture, cam.read_tilt, cam.goto_tilt, cam.read_zoom,
                  cam.goto_zoom, zooms=(0.0, 0.5), delta=0.05, settle=no_sleep)
    assert len(curve) == 2
    assert [z for z, _ in curve] == [0.0, 0.5]
    for _z, k in curve:
        assert k == pytest.approx(900.0, rel=0.05)


def test_sweep_skips_unmeasurable_levels_rather_than_guessing():
    flat = np.zeros((H * 3, W), dtype=np.float32)
    cam = FakeCamera(scene=flat)
    curve = sweep(cam.capture, cam.read_tilt, cam.goto_tilt, cam.read_zoom,
                  cam.goto_zoom, zooms=(0.0, 0.5), delta=0.05, settle=no_sleep)
    assert curve == ()


def test_sweep_output_feeds_pixels_per_tilt():
    cam = FakeCamera(k=1200.0)
    curve = sweep(cam.capture, cam.read_tilt, cam.goto_tilt, cam.read_zoom,
                  cam.goto_zoom, zooms=(0.0, 0.5), delta=0.05, settle=no_sleep)
    assert pixels_per_tilt(0.25, curve) == pytest.approx(1200.0, rel=0.05)


def test_measured_k_round_trips_through_the_geometry():
    """The sign convention has to survive: measure k, then place a row and recover it."""
    cam = FakeCamera(k=1000.0)
    curve = sweep(cam.capture, cam.read_tilt, cam.goto_tilt, cam.read_zoom,
                  cam.goto_zoom, zooms=(0.0,), delta=0.05, settle=no_sleep)
    k = pixels_per_tilt(0.0, curve)
    t = tilt_at_y(140.0, H, 0.0, k)
    assert y_at_tilt(t, H, 0.0, k) == pytest.approx(140.0)
    # A row BELOW the optical centre must be a LOWER tilt than the camera axis.
    assert tilt_at_y(H - 10, H, 0.0, k) < 0.0
