"""Control-law tests (pure; deterministic via explicit dt)."""

from ptztrack.models import FrameError
from ptztrack.track.controller import PID, ControllerConfig, TrackController


def test_pid_proportional_and_integral():
    pid = PID(kp=2.0, ki=1.0, kd=0.0)
    out = pid.step(0.5, dt=1.0)
    assert out == 2.0 * 0.5 + 1.0 * 0.5   # P + accumulated I


def test_deadzone_holds_still_when_centered():
    c = TrackController(ControllerConfig(deadzone_x=0.1, deadzone_y=0.1))
    cmd = c.update(FrameError(ex=0.05, ey=-0.05, size=0.0), dt=0.1)
    assert cmd.pan == 0.0 and cmd.tilt == 0.0


def test_pan_sign_follows_subject_to_the_right():
    # subject right of center (ex > 0) -> pan right (positive)
    c = TrackController(ControllerConfig(deadzone_x=0.02, max_slew=1.0))
    cmd = c.update(FrameError(ex=0.6, ey=0.0, size=0.0), dt=0.1)
    assert cmd.pan > 0.0


def test_tilt_sign_follows_subject_high_in_frame():
    # subject high in frame (ey < 0) -> tilt up (positive)
    c = TrackController(ControllerConfig(deadzone_y=0.02, max_slew=1.0))
    cmd = c.update(FrameError(ex=0.0, ey=-0.6, size=0.0), dt=0.1)
    assert cmd.tilt > 0.0


def test_output_clamped_to_max_drive():
    cfg = ControllerConfig(deadzone_x=0.0, max_pan=0.3, max_slew=1.0, pan_kp=10.0)
    c = TrackController(cfg)
    cmd = c.update(FrameError(ex=1.0, ey=0.0, size=0.0), dt=0.1)
    assert cmd.pan <= 0.3 + 1e-9


def test_velocity_feedforward_moves_even_when_centered():
    # subject is centered (in the dead-zone) but moving right fast -> feedforward
    # keeps the camera panning right to stay alongside, instead of stalling.
    cfg = ControllerConfig(deadzone_x=0.1, ff_pan=0.6, max_slew=1.0)
    c = TrackController(cfg)
    cmd = c.update(FrameError(ex=0.0, ey=0.0, size=0.0), dt=0.1, vel=(0.5, 0.0))
    assert cmd.pan > 0.0


def test_feedforward_zero_velocity_is_noop_in_deadzone():
    cfg = ControllerConfig(deadzone_x=0.1, ff_pan=0.6)
    c = TrackController(cfg)
    cmd = c.update(FrameError(ex=0.0, ey=0.0, size=0.0), dt=0.1, vel=(0.0, 0.0))
    assert cmd.pan == 0.0


def test_zoom_in_when_subject_too_small():
    # subject height 0.30 of frame, want 0.50 -> zoom in (tele, positive)
    cfg = ControllerConfig(target_size=0.50, size_deadzone=0.02, max_slew=1.0)
    c = TrackController(cfg)
    cmd = c.update(FrameError(ex=0.0, ey=0.0, size=0.30), dt=0.1)
    assert cmd.zoom > 0.0


def test_zoom_out_when_subject_too_big():
    cfg = ControllerConfig(target_size=0.50, size_deadzone=0.02, max_slew=1.0)
    c = TrackController(cfg)
    cmd = c.update(FrameError(ex=0.0, ey=0.0, size=0.70), dt=0.1)
    assert cmd.zoom < 0.0


def test_zoom_holds_inside_size_deadzone():
    cfg = ControllerConfig(target_size=0.50, size_deadzone=0.05, max_slew=1.0)
    c = TrackController(cfg)
    cmd = c.update(FrameError(ex=0.0, ey=0.0, size=0.48), dt=0.1)
    assert cmd.zoom == 0.0


def test_zoom_disabled_when_target_size_zero():
    cfg = ControllerConfig(target_size=0.0, max_slew=1.0)
    c = TrackController(cfg)
    cmd = c.update(FrameError(ex=0.0, ey=0.0, size=0.20), dt=0.1)
    assert cmd.zoom == 0.0


def test_zoom_clamped_to_max():
    cfg = ControllerConfig(target_size=0.9, size_deadzone=0.0, zoom_kp=10.0,
                           max_zoom=0.3, max_slew=1.0)
    c = TrackController(cfg)
    cmd = c.update(FrameError(ex=0.0, ey=0.0, size=0.1), dt=0.1)
    assert 0.0 < cmd.zoom <= 0.3 + 1e-9


def test_slew_limits_rate_of_change():
    cfg = ControllerConfig(deadzone_x=0.0, max_slew=0.1, pan_kp=10.0, max_pan=1.0)
    c = TrackController(cfg)
    cmd = c.update(FrameError(ex=1.0, ey=0.0, size=0.0), dt=0.1)
    assert abs(cmd.pan) <= 0.1 + 1e-9   # first move can't exceed one slew step
