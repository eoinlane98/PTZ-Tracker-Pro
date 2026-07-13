"""Every profile must survive every button.

The bug this exists to prevent: profile_size() read a "footroom" key that COWBOY did not
have, so pressing SHOT (which releases the lock, which re-applies the profile) threw a
KeyError and returned a 500 for any camera in COWBOY. The button just did nothing. Nothing
in the type system or the tests objected, because the profiles are plain dicts and only one
of the four was missing the key.
"""
import importlib.util
import pathlib

import pytest

# companion_server lives in tools/ and is a script, not a package module.
_spec = importlib.util.spec_from_file_location(
    "companion_server",
    pathlib.Path(__file__).resolve().parents[1] / "tools" / "companion_server.py")


@pytest.fixture(scope="module")
def srv():
    mod = importlib.util.module_from_spec(_spec)
    try:
        _spec.loader.exec_module(mod)
    except Exception as e:                      # needs torch/cv2; skip where absent
        pytest.skip(f"cannot import companion_server: {e}")
    return mod


def test_every_profile_states_both_ends_of_the_frame(srv):
    # A missing key is not "no footroom" — it is a KeyError waiting for whoever reads the
    # profile without knowing which one they are holding.
    for name, p in srv.PROFILES.items():
        assert "headroom" in p, f"{name} has no headroom"
        assert "footroom" in p, f"{name} has no footroom"


def test_profile_size_answers_for_every_profile(srv):
    # This is the call that 500'd the SHOT button. It must be total over PROFILES.
    for name in srv.PROFILE_ORDER:
        size = srv.profile_size(srv.PROFILES[name])
        assert 0.0 < size <= 1.0, f"{name} -> nonsense size {size}"


def test_cowboy_is_sized_by_the_cut_not_by_footroom(srv):
    # Cowboy crops the body: there is no floor under the subject, so its size comes from the
    # shoulder ruler. If it ever starts deriving from footroom (0.0), it would demand the
    # subject fill 92% of frame and zoom until their head left the shot.
    cowboy = srv.PROFILES["COWBOY"]
    assert cowboy["footroom"] == 0.0
    assert srv.profile_size(cowboy) != 1.0 - cowboy["headroom"] - cowboy["footroom"]
    assert srv.profile_size(cowboy) == srv.framing.shoulder_target(
        cowboy["headroom"], cowboy["cut"])


def test_full_body_profiles_fill_what_the_two_ends_leave(srv):
    for name in ("SOLO", "GROUP", "CROWD"):
        p = srv.PROFILES[name]
        assert srv.profile_size(p) == pytest.approx(1.0 - p["headroom"] - p["footroom"])
