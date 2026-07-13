"""Framing profiles: how much of the stage a camera is trying to hold.

This is policy, not plumbing — which is why it lives here and not in the control server. It
answers "what should this shot look like", needs no camera, no network and no model to say
so, and can therefore be tested. (It used to live in tools/companion_server.py, where the
only way to reach it was to import a module that arms five cameras and exits the process if
the camera LAN is missing.)

The ROI top-crop is deliberately SMALL. A big top-crop (0.30) rejects background crew nicely
for one particular framing — and then silently breaks tracking the moment the framing
changes: go wider, tilt up, or recall a different shot and the subjects rise above the line
and vanish from the tracker ("SUBJECT LOST" on a stage full of people). Bystander rejection
is min_rel_size's job, not geometry's: size is what separates a distant crew member from a
presenter who is simply far away. The crop now only trims ceiling/truss.

CROWD is not just "GROUP with bigger numbers". A big ensemble breaks two assumptions the
small-group settings rely on:
  * the back rows are genuinely FURTHER AWAY, so they look smaller — a strict min_rel_size
    crops them out of their own group shot;
  * standing further back puts them HIGHER in frame, where a large top crop would cut off
    half the group.

FOOTROOM, and why "size" is not a number anyone gets to invent.
Vertical framing has two ends, and for a long time only headroom was ever specified. Pinning
the head at 0.10 and then setting a size of 0.55 SILENTLY DECIDES the footroom: the feet land
at 0.65 and the bottom THIRD of the frame is empty floor. That is not a subtle bug — it is
why bodies rode the upper third of every shot in a live show. So state both ends and derive
the size from them:

    size = 1 - headroom - footroom

That size is compared against max(h/H, w/W), which is what lets one rule serve both cases: a
lone subject is height-limited and fills the frame vertically, a wide ensemble is
width-limited and gets fitted across it. The binding constraint picks itself.
"""

from __future__ import annotations

from . import framing

PROFILES: dict[str, dict] = {
    "SOLO":  {"gap": 0.5, "min_rel": 0.50, "roi": [0.0, 0.08, 1.0, 1.0],
              "headroom": 0.10, "footroom": 0.05},
    "GROUP": {"gap": 0.5, "min_rel": 0.50, "roi": [0.0, 0.08, 1.0, 1.0],
              "headroom": 0.10, "footroom": 0.05},
    # CROWD keeps a little more floor: a wide ensemble is width-limited anyway, and driving
    # its size to 0.85 would shave the side margins down to nothing.
    "CROWD": {"gap": 1.0, "min_rel": 0.30, "roi": [0.0, 0.04, 1.0, 1.0],
              "headroom": 0.10, "footroom": 0.08},
    # Cowboy CROPS the body, so there is no floor beneath the subject and no footroom to
    # state — its size comes from the cut instead. footroom is still present and 0.0 rather
    # than absent: a missing key is not "no footroom", it is a KeyError waiting for whoever
    # reads this dict without knowing which profile they hold. That exact key cost the SHOT
    # button a 500 on any camera in COWBOY.
    "COWBOY": {"gap": 0.5, "min_rel": 0.50, "roi": [0.0, 0.08, 1.0, 1.0],
               "headroom": 0.08, "footroom": 0.0, "cut": framing.CUT_NAVEL,
               "solo": True, "size_deadzone": 0.03},
}
PROFILE_ORDER = ["SOLO", "GROUP", "CROWD", "COWBOY"]
DEFAULT_PROFILE = "GROUP"


def profile_size(p: dict) -> float:
    """How much of the frame the subject should fill, for ANY profile.

    Derived, never hand-set: an invented size is a footroom you didn't notice you were
    choosing. A cropped shot has no floor, so it is measured on the shoulder ruler instead —
    but the caller should not have to know which kind of profile it is holding.
    """
    if p.get("cut"):
        return framing.shoulder_target(p["headroom"], p["cut"])
    return 1.0 - p["headroom"] - p["footroom"]
