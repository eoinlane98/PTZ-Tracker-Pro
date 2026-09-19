"""Measure the two numbers the floor guard needs (see :mod:`ptztrack.track.floor`).

The hard one is ``pixels per unit of normalised tilt`` as a function of zoom. It could
be derived from the lens' published field of view, but that needs a per-model table, the
zoom-to-FOV curve is steeply non-linear, and normalised zoom is not degrees — three ways
to be quietly wrong. Measuring it is both easier and self-correcting: nudge the camera a
known tilt delta, see how far the picture moved, divide.

    k = vertical pixel shift / tilt delta

Phase correlation does the "how far did it move" part robustly and sub-pixel, which
matters because the deltas are deliberately small — big enough to measure, small enough
that the scene does not leave the frame at tele.

The sweep takes its camera control as callables so the orchestration is testable with
fakes. Nothing here imports the server, per the rule that domain logic must stay
importable without hardware.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

# Below this phase-correlation response the measurement is noise — a camera staring at a
# plain black drape has nothing to lock onto. Better to report the level as unmeasurable
# than to fold a garbage number into the curve.
MIN_RESPONSE = 0.10


def _grey(frame) -> np.ndarray:
    """Single-channel float32, which is what phaseCorrelate wants."""
    a = np.asarray(frame)
    if a.ndim == 3:
        a = a.mean(axis=2)
    return np.ascontiguousarray(a.astype(np.float32))


def vertical_shift(a, b) -> tuple[float, float]:
    """Vertical pixel shift from frame ``a`` to frame ``b``, with its response.

    Positive means the picture moved DOWN the frame. Returns ``(shift, response)``;
    judge the shift by the response before trusting it.
    """
    import cv2                      # local: keeps this module importable without cv2

    ga, gb = _grey(a), _grey(b)
    if ga.shape != gb.shape:
        raise ValueError(f"frame size changed mid-measurement: {ga.shape} vs {gb.shape}")
    # A Hann window stops the frame edges dominating the correlation.
    win = cv2.createHanningWindow((ga.shape[1], ga.shape[0]), cv2.CV_32F)
    (_dx, dy), response = cv2.phaseCorrelate(ga, gb, win)
    return float(dy), float(response)


def k_from_shift(shift_px: float, delta_tilt: float) -> float | None:
    """Pixels per unit of normalised tilt. None if the move was too small to divide by."""
    if abs(delta_tilt) < 1e-6:
        return None
    return shift_px / delta_tilt


def measure_at_zoom(capture: Callable[[], object],
                    read_tilt: Callable[[], float | None],
                    goto_tilt: Callable[[float], None],
                    delta: float = 0.02,
                    settle: Callable[[float], None] = time.sleep,
                    settle_s: float = 1.2) -> tuple[float | None, float]:
    """Measure ``k`` at the camera's current zoom, then put the tilt back.

    Uses the tilt actually reached rather than the tilt requested — the AW speed curve
    is non-linear and absolute moves land close but not exactly, and dividing by the
    requested delta would bake that error straight into the curve.
    """
    t0 = read_tilt()
    if t0 is None:
        return None, 0.0
    frame_a = capture()

    goto_tilt(t0 + delta)
    settle(settle_s)
    t1 = read_tilt()
    frame_b = capture()

    goto_tilt(t0)                                   # leave the camera where we found it
    settle(settle_s)

    if t1 is None or frame_a is None or frame_b is None:
        return None, 0.0
    shift, response = vertical_shift(frame_a, frame_b)
    if response < MIN_RESPONSE:
        return None, response
    return k_from_shift(shift, t1 - t0), response


def sweep(capture: Callable[[], object],
          read_tilt: Callable[[], float | None],
          goto_tilt: Callable[[float], None],
          read_zoom: Callable[[], float | None],
          goto_zoom: Callable[[float], None],
          zooms: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75),
          delta: float = 0.02,
          settle: Callable[[float], None] = time.sleep,
          settle_s: float = 1.2,
          log: Callable[[str], None] = lambda _m: None,
          ) -> tuple[tuple[float, float], ...]:
    """Measure ``k`` across the zoom range and return a curve for ``pixels_per_tilt``.

    Levels that cannot be measured (no texture to correlate, no telemetry) are SKIPPED
    rather than guessed, so a partial curve is a normal outcome — ``pixels_per_tilt``
    interpolates between whatever points exist and holds the ends flat.
    """
    points: list[tuple[float, float]] = []
    for target in zooms:
        goto_zoom(target)
        settle(settle_s)
        z = read_zoom()
        if z is None:
            log(f"zoom {target}: no zoom telemetry, skipped")
            continue
        k, response = measure_at_zoom(capture, read_tilt, goto_tilt,
                                      delta=delta, settle=settle, settle_s=settle_s)
        if k is None or k == 0.0:
            log(f"zoom {z:.3f}: unmeasurable (response {response:.2f}) — skipped")
            continue
        log(f"zoom {z:.3f}: {k:.0f} px per tilt unit (response {response:.2f})")
        points.append((round(z, 4), k))
    points.sort()
    return tuple(points)
