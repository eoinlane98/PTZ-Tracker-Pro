"""The override monitor must not mistake OUR absolute moves for the operator's.

It infers "someone else is driving" from motion that occurs while our DRIVE command sits in
the dead-band. An absolute recall (#APS — homing, shot recall) moves the head with no drive
command at all, which is indistinguishable from an operator on the RP150. Live, the camera
flagged itself as taken while executing its own homing move:

    cam 14 -> subject lost 6s, drifting back to home shot
    cam 14 -> AUTO-MANUAL (uncommanded motion; paused)
"""
from ptztrack.models import PanTiltZoom
from ptztrack.track.override import OverrideMonitor

HOLD = PanTiltZoom(0.0, 0.0, 0.0)          # we are commanding the head to hold still


def _monitor(positions):
    """A monitor reading a scripted sequence of positions, one per poll."""
    seq = list(positions)
    return OverrideMonitor(lambda: seq.pop(0) if seq else None,
                           cooldown_s=3.0, poll_s=0.0, pos_threshold=0.01)


def test_uncommanded_motion_still_trips_it():
    # The behaviour we must NOT break: we are holding, the head moves, that's the operator.
    m = _monitor([(0.0, 0.0), (0.20, 0.0)])
    assert not m.observe(0.0, HOLD)
    assert m.observe(1.0, HOLD)


def test_our_own_absolute_move_does_not_trip_it():
    # Homing: we suspend, the head travels a long way under our recall, and it must not be
    # read as an intruder.
    m = _monitor([(0.0, 0.0), (0.30, 0.0), (0.60, 0.0)])
    assert not m.observe(0.0, HOLD)
    m.suspend()
    assert not m.observe(1.0, HOLD)
    assert not m.observe(2.0, HOLD)


def test_resume_rebaselines_instead_of_seeing_the_whole_trip_as_one_jump():
    # The subtle half. _last_pos is stale by the entire homing move, so the first poll after
    # resuming would produce one enormous delta and trip the override immediately — the same
    # false positive, just deferred. Resuming must drop the baseline.
    m = _monitor([(0.0, 0.0), (0.60, 0.0), (0.60, 0.0)])
    assert not m.observe(0.0, HOLD)
    m.suspend()
    m.observe(1.0, HOLD)                    # head travels while suspended
    m.resume()
    assert not m.observe(2.0, HOLD), "re-baseline failed: the homing move tripped it"


def test_operator_is_caught_again_after_the_move_lands():
    # And once re-baselined, a REAL grab is still caught. Suspending must not leave the
    # camera permanently blind — it homes, then sits waiting, and the operator taking it
    # while it waits is routine.
    # (A suspended observe() does not poll at all, so it consumes no position here.)
    m = _monitor([(0.0, 0.0), (0.60, 0.0), (0.75, 0.0)])
    m.observe(0.0, HOLD)                    # baseline at the old position
    m.suspend()
    m.observe(1.0, HOLD)                    # homing: not watching, not polling
    m.resume()
    assert not m.observe(2.0, HOLD)         # arrived home -> fresh baseline (0.60)
    assert m.observe(3.0, HOLD)             # operator moves it -> caught
