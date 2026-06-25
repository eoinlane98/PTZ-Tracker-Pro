"""Pan/tilt soft limits — never drive the camera past configured bounds.

The tracker commands *speed*, so limiting *position* means: as the camera nears a
bound, ramp the drive toward that bound down to zero (a soft stop within a margin),
while leaving drive in the opposite direction (back toward center) untouched. This
avoids slamming into the limit and keeps motion smooth.

Position is normalized to [-1, 1] (0 = center), matching the AW ``#PTD`` query
(:func:`ptztrack.camera.aw.normalize_pt`). The loop tracks an estimate by integrating
the commands it sends; for exact limits on hardware, feed it real ``#PTD`` position.

Pure functions — unit-tested with no camera.
"""

from __future__ import annotations

from ..models import PanTiltZoom


def ramp_axis(drive: float, pos: float, lo: float, hi: float, margin: float) -> float:
    """Scale a single-axis drive so it eases to 0 at the [lo, hi] position bound.

    Drive heading *into* a bound is ramped down across ``margin`` and zeroed past the
    bound; drive heading away from it is unchanged.
    """
    if drive > 0.0:  # moving toward hi
        room = hi - pos
        if room <= 0.0:
            return 0.0
        if margin > 0.0 and room < margin:
            return drive * (room / margin)
    elif drive < 0.0:  # moving toward lo
        room = pos - lo
        if room <= 0.0:
            return 0.0
        if margin > 0.0 and room < margin:
            return drive * (room / margin)
    return drive


def soft_limit(cmd: PanTiltZoom, pan_pos: float, tilt_pos: float,
               pan_limits: tuple[float, float], tilt_limits: tuple[float, float],
               margin: float) -> PanTiltZoom:
    """Apply soft limits to a drive command given the current pan/tilt position."""
    return PanTiltZoom(
        pan=ramp_axis(cmd.pan, pan_pos, pan_limits[0], pan_limits[1], margin),
        tilt=ramp_axis(cmd.tilt, tilt_pos, tilt_limits[0], tilt_limits[1], margin),
        zoom=cmd.zoom,
    )
