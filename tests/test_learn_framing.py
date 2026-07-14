"""LEARN FRAMING must only ever learn from a shot a HUMAN framed.

The loop it must not close: a tracking camera is showing its own output, and its own output
is not its target — the zoom dead-zone lets it settle a little looser than it aimed for.
Learn from that and the residual becomes the new target; press again and it ratchets again.

It ran, live, over two sessions:

    footroom   0.05  ->  0.129  ->  0.197
    cowboy cut 0.42  ->  0.512  ->  0.716      (navel -> hips -> mid-thigh)

Looser every press, until the shots had the exact footroom the operator had complained about
in the first place. The fix is not a tighter tolerance — a tolerance cannot tell you WHO
framed the shot. It is to refuse to read a camera the tracker is driving.
"""
import pytest

LEARNABLE = ("manual", "idle")          # operator has it, or it is parked on a shot he set


def learnable(state: str) -> bool:
    """The guard, as the server applies it."""
    return state in LEARNABLE


def test_learns_from_a_camera_the_operator_is_holding():
    assert learnable("manual")           # TAKE -> he is framing it on the RP150


def test_learns_from_a_camera_parked_on_a_shot_he_set():
    assert learnable("idle")


def test_refuses_a_tracking_camera():
    # The whole bug. A tracking camera would teach us our own settling error.
    assert not learnable("tracking")


def test_refuses_cameras_that_are_mid_move_or_gone():
    for state in ("homing", "waiting", "offline"):
        assert not learnable(state), f"{state} has nothing to teach"


def test_the_ratchet_cannot_run_when_the_guard_holds():
    # Model the loop directly: the tracker settles LOOSER than target by a fixed residual,
    # and learning copies whatever is on screen. With the guard off this diverges; with it
    # on, there is nothing to read, so the target cannot move.
    RESIDUAL = 0.035                     # measured: settled 0.546 against a 0.512 target
    target = 0.512

    unguarded = target
    for _ in range(5):                   # five presses while tracking
        on_screen = unguarded + RESIDUAL
        unguarded = on_screen            # learn from our own output
    assert unguarded > 0.68, "the ratchet should run away when unguarded"

    guarded = target
    for _ in range(5):
        if learnable("tracking"):        # never true
            guarded = guarded + RESIDUAL
    assert guarded == pytest.approx(0.512), "the guard must keep the target still"
