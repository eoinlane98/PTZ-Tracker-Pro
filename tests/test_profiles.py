"""Every profile must survive every button.

The bug this exists to prevent: profile_size() read a "footroom" key that COWBOY did not
have, so pressing SHOT (which releases the lock, which re-applies the profile) threw a
KeyError and returned a 500 for any camera in COWBOY. The button just did nothing. Nothing
objected, because the profiles are plain dicts and only one of the four lacked the key.
"""
import pytest

from ptztrack.track import framing
from ptztrack.track.profiles import PROFILE_ORDER, PROFILES, profile_size


def test_every_profile_states_both_ends_of_the_frame():
    # A missing key is not "no footroom" — it is a KeyError waiting for whoever reads the
    # profile without knowing which one they are holding.
    for name, p in PROFILES.items():
        assert "headroom" in p, f"{name} has no headroom"
        assert "footroom" in p, f"{name} has no footroom"


def test_profile_size_answers_for_every_profile():
    # This is the call that 500'd the SHOT button. It must be total over PROFILES.
    for name in PROFILE_ORDER:
        size = profile_size(PROFILES[name])
        assert 0.0 < size <= 1.0, f"{name} -> nonsense size {size}"


def test_cowboy_is_sized_by_the_cut_not_by_footroom():
    # Cowboy crops the body: there is no floor under the subject, so its size comes from the
    # shoulder ruler. If it ever started deriving from footroom (0.0) it would demand the
    # subject fill 92% of frame and zoom until their head left the shot.
    cowboy = PROFILES["COWBOY"]
    assert cowboy["footroom"] == 0.0
    assert profile_size(cowboy) != 1.0 - cowboy["headroom"] - cowboy["footroom"]
    assert profile_size(cowboy) == framing.shoulder_target(cowboy["headroom"], cowboy["cut"])


def test_full_body_profiles_fill_what_the_two_ends_leave():
    for name in ("SOLO", "GROUP", "CROWD"):
        p = PROFILES[name]
        assert profile_size(p) == pytest.approx(1.0 - p["headroom"] - p["footroom"])


def test_profiles_are_importable_without_a_camera():
    # This module must never reach for hardware. The previous version of this test imported
    # tools/companion_server.py to get at PROFILES, and that module arms five cameras at
    # import and calls SystemExit when the camera LAN is absent — so CI, which has no
    # cameras, died on "no cameras reachable". SystemExit is a BaseException, so the
    # `except Exception` guard around the import never even caught it.
    import sys
    assert "companion_server" not in sys.modules
