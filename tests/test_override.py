"""Manual-override detection tests (pure)."""

from ptztrack.models import PanTiltZoom
from ptztrack.track.override import (
    ManualOverride,
    OverrideMonitor,
    manual_motion_detected,
)


def test_manual_override_cooldown():
    o = ManualOverride(cooldown_s=2.0)
    assert not o.active(0.0)
    o.trigger(10.0)
    assert o.active(10.0)
    assert o.active(11.9)
    assert not o.active(12.1)   # cooldown elapsed


def test_manual_motion_detected_only_while_holding():
    # we intended to hold (cmd ~0) and the camera moved -> manual
    assert manual_motion_detected(0.0, 0.0, 0.05, pos_threshold=0.01) is True
    # tiny move below threshold -> not manual
    assert manual_motion_detected(0.0, 0.0, 0.005, pos_threshold=0.01) is False
    # we were actively commanding a pan -> expected to move, not manual
    assert manual_motion_detected(0.5, 0.0, 0.05, pos_threshold=0.01) is False


def test_override_monitor_trips_on_uncommanded_motion():
    positions = iter([(0.0, 0.0), (0.0, 0.0), (0.2, 0.0), (0.2, 0.0)])
    mon = OverrideMonitor(lambda: next(positions), cooldown_s=1.0, poll_s=0.0,
                          pos_threshold=0.01)
    hold = PanTiltZoom(0.0, 0.0)
    mon.observe(0.0, hold)          # first poll: record baseline
    assert not mon.active(0.0)
    mon.observe(0.1, hold)          # no change -> still inactive
    assert not mon.active(0.1)
    assert mon.observe(0.2, hold)   # jumped 0.2 while holding -> manual
    assert mon.active(0.2)


def test_override_monitor_ignores_motion_we_commanded():
    positions = iter([(0.0, 0.0), (0.3, 0.0)])
    mon = OverrideMonitor(lambda: next(positions), poll_s=0.0, pos_threshold=0.01)
    moving = PanTiltZoom(0.6, 0.0)  # we asked it to pan
    mon.observe(0.0, moving)
    assert not mon.observe(0.1, moving)  # the move was ours -> no override
