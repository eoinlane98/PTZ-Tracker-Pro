"""Shot framing that CROPS the body — cowboy / waist / mid-thigh shots.

The problem
-----------
A shot framed "belly button to top of head" cuts the legs off. But a detection box only
covers what the detector can see, so the moment the body is cropped the box bottom becomes
the frame edge and the box stops telling you how tall the person is. A zoom law built on
box height then has nothing left to aim at: you cannot measure the very framing you are
trying to hold. This is why box-only tracking can do "whole person in shot" and not much
else.

The fix
-------
Use a landmark that stays in frame as the ruler. The **shoulders** are visible in any shot
tighter than a wide, and human standing proportions are stable enough to hang a shot on:

    below the top of the head, as a fraction of full standing height
        shoulder line   ~0.19
        navel           ~0.42
        hip line        ~0.52
        mid-thigh       ~0.62

So the head-to-shoulder distance gives the subject's scale even when their hips, navel and
legs are all outside the frame — and from it we can infer where the cut line *would* be
without ever seeing it. Drive the zoom to hold that distance at a target fraction of the
frame and the shot holds itself.

Everything here is pure: give it a box with keypoints and it returns numbers.
"""

from __future__ import annotations

from ..detect.pose import L_ANKLE, L_SHOULDER, R_ANKLE, R_SHOULDER
from ..models import Box

# Depth below the top of the head, as a fraction of full standing height.
SHOULDER_DEPTH = 0.19
CUT_NAVEL = 0.42        # "cowboy": belly button
CUT_HIPS = 0.52
CUT_MID_THIGH = 0.62    # the classical American/cowboy shot

MIN_KP_CONF = 0.3


def shoulder_y(box: Box) -> float | None:
    """Mean y of the shoulder keypoints in pixels, or None if not confidently seen."""
    kp = box.keypoints
    if not kp or len(kp) <= R_SHOULDER:
        return None
    ys = [kp[i][1] for i in (L_SHOULDER, R_SHOULDER) if kp[i][2] >= MIN_KP_CONF]
    return sum(ys) / len(ys) if ys else None


def shoulder_span(box: Box, frame_h: int) -> float | None:
    """Head-top to shoulder distance as a fraction of frame height — the scale ruler.

    The top of the box is the top of the head (we always keep it in frame), and the
    shoulders survive any crop we would call a cowboy shot, so this stays measurable when
    box height does not.
    """
    sy = shoulder_y(box)
    if sy is None or frame_h <= 0:
        return None
    span = (sy - box.y) / frame_h
    return span if span > 0.0 else None


def shoulder_target(headroom: float, cut: float = CUT_NAVEL,
                    bottom_margin: float = 0.02) -> float:
    """What the head-to-shoulder span should be, to put ``cut`` at the bottom of frame.

    The frame shows head-top (at ``headroom``) down to ``cut``. That visible slice is
    ``1 - headroom - bottom_margin`` of the frame and ``cut`` of the body, so the body
    scales at (visible / cut) frames per body-height — and the shoulders, being
    SHOULDER_DEPTH down the body, land at that fraction of the frame below the head.
    """
    visible = max(0.05, 1.0 - headroom - bottom_margin)
    return visible * (SHOULDER_DEPTH / cut)


def feet_visible(box: Box) -> bool:
    """Is the WHOLE person in frame — i.e. can we see where they end?

    This is the question that decides which kind of framing rule a reference shot can
    teach. If the feet are in frame, the shot is defined by the gap BELOW them (footroom)
    and the box bottom means something. If the body is cropped, there is no footroom to
    measure and the shot is defined by WHERE ON THE BODY the frame cuts.

    Ask the ankles, not the box: a box bottom sitting near the frame edge is ambiguous —
    it looks identical whether the subject is standing at the bottom of the shot with
    their feet just in, or cropped mid-shin. The keypoints know the difference.
    """
    kp = box.keypoints
    if not kp or len(kp) <= R_ANKLE:
        return False
    return any(kp[i][2] >= MIN_KP_CONF for i in (L_ANKLE, R_ANKLE))
