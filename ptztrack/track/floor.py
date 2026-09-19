"""Reject detections that are not standing on the stage floor.

A person detector cannot tell a person from a PICTURE of a person. On a stage with an
LED wall this is not a corner case: a presenter's face shown two metres tall behind them
is detected just as confidently as the presenter, and ``group`` framing then aims at a
point between the two and swings with every slide change. Neither confidence, size nor
``min_rel_size`` separates them — measured on this rig, a face on the wall was 0.50 of
frame height while a real presenter in a tight shot is 0.78, so any size cap that
rejects one rejects the other.

What DOES separate them is geometry: **real people stand on the floor, screen content
floats.** The camera only ROTATES — it never translates — so every fixed point in the
room sits at a constant (pan, tilt) direction from it, whatever the camera is currently
pointed at. That makes a detection's position in the frame convertible into a real-world
tilt angle, and a person standing at the BACK of the stage defines the highest that
anything standing on the floor can appear. Feet above that line are on the wall.

Two calibrated numbers make this work (see :mod:`ptztrack.track.floorcal`):

* ``curve``      - pixels per unit of normalised tilt, as a function of zoom.
* ``floor_tilt`` - the tilt angle of the feet of someone at the back of the stage.

Everything here FAILS OPEN. With no calibration, or no real position telemetry on a
given tick, nothing is filtered. That is deliberate: geometry guards have twice caused
``SUBJECT LOST`` on this rig (the 0.30 ROI top-crop deleted subjects whenever the shot
went wide, and was also why one camera "saw the subject 0% of the time"). A guard that
silently deletes the subject is far worse than one that occasionally lets the wall
through, so the failure direction is chosen on purpose.

Pure functions — unit-tested with no camera.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Box


@dataclass(frozen=True)
class FloorCal:
    """Per-camera floor calibration.

    ``curve`` is ``((zoom, px_per_tilt), ...)`` sorted by zoom, from the automatic sweep.
    ``floor_tilt`` is the normalised tilt of the feet of a subject at the back of the
    stage. ``margin`` is slack in the same units, so someone on a riser — whose feet
    genuinely sit above floor level — is not rejected.
    """

    curve: tuple[tuple[float, float], ...] = ()
    floor_tilt: float | None = None
    margin: float = 0.02
    # Slack as a fraction of the SUBJECT'S OWN HEIGHT, and the reason this exists:
    # the box bottom is only the subject's feet when the detector can actually see their
    # feet. On a dark stage, dark trousers against dark floor get under-segmented and the
    # box stops mid-body — well above the real feet. Measured live: a presenter standing
    # in plain sight was rejected because his box ended ~20px above the floor line, while
    # click-to-follow (which bypasses this guard) locked him instantly.
    # A fixed tilt margin cannot fix that: it has to scale with how big the subject is.
    # A partially detected person's box bottom sits a modest fraction of their height
    # above their feet; a face on the wall sits most of its own height above the floor.
    # 0.20 comes from the live case: the rejected presenter's box ended about 9% of his
    # height above the line, so this clears him roughly two-fold while still rejecting a
    # wall face sitting a quarter of its own height up. Tuned against a measurement, not
    # picked — raising it much further starts re-admitting the wall.
    slack_frac: float = 0.20

    @property
    def usable(self) -> bool:
        """True only when there is enough here to make a real decision."""
        return bool(self.curve) and self.floor_tilt is not None


def pixels_per_tilt(zoom: float, curve: tuple[tuple[float, float], ...]) -> float | None:
    """Interpolate pixels-per-unit-tilt at ``zoom`` from the calibrated curve.

    Linear between measured points and flat outside them — the sweep only covers the
    zoom range it was run over, and extrapolating a focal-length curve past its
    measurements is how you get a floor line confidently drawn in the wrong place.
    Returns None if the curve is empty or degenerate.
    """
    pts = [(z, k) for z, k in curve if k]
    if not pts:
        return None
    pts.sort()
    if len(pts) == 1 or zoom <= pts[0][0]:
        return pts[0][1]
    if zoom >= pts[-1][0]:
        return pts[-1][1]
    for (z0, k0), (z1, k1) in zip(pts, pts[1:]):
        if z0 <= zoom <= z1:
            span = z1 - z0
            if span <= 0.0:
                return k0
            t = (zoom - z0) / span
            return k0 + t * (k1 - k0)
    return pts[-1][1]


def tilt_at_y(y: float, frame_h: int, cam_tilt: float, k: float) -> float:
    """World tilt of image row ``y``, given where the camera is pointed.

    Image ``y`` grows downward while tilt grows upward, hence the subtraction: a row
    above the optical centre is at a HIGHER tilt than the camera's own axis. ``k`` comes
    from the calibration sweep and carries the sign convention with it, so a camera whose
    tilt axis runs the other way is handled by its own measurements rather than a flag.
    """
    return cam_tilt + (frame_h / 2.0 - y) / k


def y_at_tilt(tilt: float, frame_h: int, cam_tilt: float, k: float) -> float:
    """Inverse of :func:`tilt_at_y` — the image row a world tilt appears on.

    Used to DRAW the floor line on the preview. An invisible filter is untrustworthy:
    the ROI crop that deleted subjects went unnoticed for a whole show precisely because
    nothing on screen showed where its edge was.
    """
    return frame_h / 2.0 - (tilt - cam_tilt) * k


def foot_tilt(box: Box, frame_h: int, cam_tilt: float, k: float) -> float:
    """World tilt of a detection's FEET (the bottom edge of its box)."""
    return tilt_at_y(box.y + box.h, frame_h, cam_tilt, k)


def on_floor(box: Box, frame_h: int, cam_tilt: float, zoom: float,
             cal: FloorCal | None) -> bool:
    """Is this detection standing on the stage floor?

    Fails OPEN — returns True when it cannot tell (no calibration, unusable curve).
    A subject whose feet are CROPPED by the frame edge also passes: its box bottom is
    the bottom of the frame, which reads as below the floor line, so tight and COWBOY
    shots are unaffected by this guard.
    """
    if cal is None or not cal.usable:
        return True
    k = pixels_per_tilt(zoom, cal.curve)
    if not k:
        return True
    # Compare in IMAGE space, not tilt space. Tilt sign is a per-camera convention: the
    # sweep measured k NEGATIVE on these AW heads, i.e. an increasing reported tilt
    # points the camera DOWN. A "foot_tilt <= floor_tilt" test silently inverts under
    # that convention — it would have kept the wall and rejected the presenter. Image y
    # always grows downward, so "feet at or below the floor line" holds either way, and
    # the margin converts to pixels through |k| so it stays a constant real-world slack.
    line_y = y_at_tilt(cal.floor_tilt, frame_h, cam_tilt, k)
    slack = max(cal.margin * abs(k), cal.slack_frac * box.h)
    return (box.y + box.h) >= line_y - slack


def filter_on_floor(boxes: list[Box], frame_h: int, cam_tilt: float | None,
                    zoom: float | None, cal: FloorCal | None) -> list[Box]:
    """Drop detections whose feet float above the stage floor (i.e. on the LED wall).

    ``cam_tilt``/``zoom`` are the camera's REAL reported position. They are None when
    telemetry has not been read yet, in which case nothing is filtered — the same
    fail-open rule as :func:`on_floor`, because integrating our own commands to guess
    position is not accurate enough to delete a subject on (the AW speed curve is
    steeply non-linear, which is why the limit code was moved onto real ``#PTD`` too).
    """
    if cal is None or not cal.usable or cam_tilt is None or zoom is None:
        return boxes
    return [b for b in boxes if on_floor(b, frame_h, cam_tilt, zoom, cal)]


def floor_line_y(frame_h: int, cam_tilt: float | None, zoom: float | None,
                 cal: FloorCal | None) -> float | None:
    """Image row to draw the floor line on, or None if it cannot be placed."""
    if cal is None or not cal.usable or cam_tilt is None or zoom is None:
        return None
    k = pixels_per_tilt(zoom, cal.curve)
    if not k:
        return None
    return y_at_tilt(cal.floor_tilt, frame_h, cam_tilt, k)


def to_dict(cal: FloorCal) -> dict:
    """JSON-friendly form for ``camera_floor.json``."""
    return {"curve": [[z, k] for z, k in cal.curve],
            "floor_tilt": cal.floor_tilt,
            "margin": cal.margin,
            "slack_frac": cal.slack_frac}


def from_dict(d: dict | None) -> FloorCal:
    """Rebuild a :class:`FloorCal`, tolerating a partial or hand-edited file.

    Anything unparseable degrades to "not calibrated" rather than raising — this is
    loaded at startup on a show machine, and a malformed file must not stop the server
    arming cameras.
    """
    if not isinstance(d, dict):
        return FloorCal()
    try:
        curve = tuple((float(z), float(k)) for z, k in (d.get("curve") or []))
        ft = d.get("floor_tilt")
        return FloorCal(curve=curve,
                        floor_tilt=None if ft is None else float(ft),
                        margin=float(d.get("margin", 0.02)),
                        slack_frac=float(d.get("slack_frac", 0.20)))
    except (TypeError, ValueError):
        return FloorCal()


def load_all(raw: dict | None) -> dict[str, FloorCal]:
    """host -> FloorCal, from the parsed contents of ``camera_floor.json``."""
    if not isinstance(raw, dict):
        return {}
    return {host: from_dict(d) for host, d in raw.items()}


def dump_all(cals: dict[str, FloorCal]) -> dict:
    """Inverse of :func:`load_all`, ready to hand to ``json.dump``."""
    return {host: to_dict(cal) for host, cal in cals.items()}


def calibrate_floor_from(box: Box, frame_h: int, cam_tilt: float, zoom: float,
                         curve: tuple[tuple[float, float], ...]) -> float | None:
    """Derive ``floor_tilt`` from a subject known to be standing at the back of the stage.

    The operator frames someone against the wall and presses Calibrate Floor; their feet
    define the highest that anything standing on the floor can appear. Returns None if
    the zoom curve cannot place them.
    """
    k = pixels_per_tilt(zoom, curve)
    if not k:
        return None
    return foot_tilt(box, frame_h, cam_tilt, k)
