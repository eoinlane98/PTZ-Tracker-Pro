"""Live preview overlay: draw the tracker's state on top of the video frame.

Renders the target box, a center reticle, the (lead-shifted) aim point, a status
banner (TRACKING / LOST / MANUAL / PAUSED), pan/tilt drive meters, and a velocity
arrow. ``draw_overlay`` is a plain function that returns an annotated copy of the
frame, so it works both for the live window and for rendering screenshots headlessly.
"""

from __future__ import annotations

_GREEN = (40, 200, 40)
_RED = (40, 40, 220)
_YELLOW = (40, 200, 220)
_WHITE = (240, 240, 240)
_GRAY = (160, 160, 160)


def _status(result) -> tuple[str, tuple[int, int, int]]:
    if result.manual:
        return "MANUAL (operator)", _YELLOW
    if not result.found:
        return "SUBJECT LOST", _RED
    return "TRACKING", _GREEN


def draw_overlay(frame, result, fps: float | None = None, target_size: float = 0.0,
                 roi: tuple[float, float, float, float] | None = None,
                 floor_y: float | None = None):
    """Return an annotated copy of ``frame`` for the given :class:`StepResult`.

    ``target_size`` (>0) draws the desired subject-height framing guide for the
    zoom-to-size feature. ``roi`` (if given) draws the tracking zone. ``floor_y`` (if
    given) draws the calibrated stage-floor line: automatic selection ignores anything
    whose FEET are above it, which is how people shown on an LED wall are rejected.
    Drawing it is not decoration — an invisible filter is untrustworthy, and the ROI
    crop that silently deleted subjects went unnoticed for a whole show precisely
    because nothing on screen showed where its edge was.
    """
    import cv2

    img = frame.copy()
    h, w = img.shape[:2]

    # stage floor line — feet above this are not standing on the floor
    if floor_y is not None and -h < floor_y < 2 * h:
        fy = int(max(0, min(h - 1, floor_y)))
        cv2.line(img, (0, fy), (w, fy), (90, 170, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "FLOOR", (6, max(12, fy - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 170, 255), 1)

    # tracking zone (subjects outside it are ignored — e.g. foreground audience)
    if roi is not None:
        rx0, ry0, rx1, ry1 = roi
        cv2.rectangle(img, (int(rx0 * w), int(ry0 * h)), (int(rx1 * w), int(ry1 * h)),
                      (200, 200, 60), 1)
        cv2.putText(img, "ZONE", (int(rx0 * w) + 4, int(ry0 * h) + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 60), 1)

    # center reticle (where we want the subject to end up is the aim marker below)
    cx, cy = w // 2, h // 2
    cv2.line(img, (cx - 16, cy), (cx + 16, cy), _GRAY, 1)
    cv2.line(img, (cx, cy - 16), (cx, cy + 16), _GRAY, 1)

    # aim point (shifts with lead framing)
    ax, ay = int(result.aim[0] * w), int(result.aim[1] * h)
    cv2.drawMarker(img, (ax, ay), _WHITE, cv2.MARKER_CROSS, 22, 1)

    # zoom-to-size target framing guide: a dim box of the desired subject height,
    # centered on the aim point. The tracker zooms to make the subject fill it.
    if target_size > 0.0:
        gh = int(target_size * h)
        gw = int(gh * 0.5)
        cv2.rectangle(img, (ax - gw // 2, ay - gh // 2),
                      (ax + gw // 2, ay + gh // 2), _GRAY, 1)

    # target box + center, and a velocity arrow scaled up for visibility
    if result.target is not None:
        b = result.target
        color = _YELLOW if result.manual else _GREEN
        cv2.rectangle(img, (int(b.x), int(b.y)),
                      (int(b.x + b.w), int(b.y + b.h)), color, 2)
        tcx, tcy = int(b.cx), int(b.cy)
        cv2.circle(img, (tcx, tcy), 4, color, -1)
        vx, vy = result.velocity
        cv2.arrowedLine(img, (tcx, tcy),
                        (tcx + int(vx * w * 0.5), tcy + int(vy * h * 0.5)),
                        color, 2, tipLength=0.3)

    # status banner
    text, color = _status(result)
    cv2.rectangle(img, (0, 0), (w, 28), (0, 0, 0), -1)
    label = text if fps is None else f"{text}    {fps:4.1f} fps"
    cv2.putText(img, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # pan/tilt/zoom drive meters along the bottom
    third = w // 3
    mw = third - 24
    _meter(cv2, img, "PAN", result.command.pan, 8, h - 30, mw)
    _meter(cv2, img, "TILT", result.command.tilt, third + 8, h - 30, mw)
    _meter(cv2, img, "ZOOM", result.command.zoom, 2 * third + 8, h - 30, mw)
    return img


def _meter(cv2, img, label, value, x, y, width):
    """A small signed bar meter centered at 0, range [-1, 1]."""
    half = width // 2
    cv2.rectangle(img, (x, y), (x + width, y + 12), (50, 50, 50), -1)
    mid = x + half
    cv2.line(img, (mid, y), (mid, y + 12), _GRAY, 1)
    end = mid + int(max(-1.0, min(1.0, value)) * half)
    cv2.rectangle(img, (mid, y + 2), (end, y + 10), _GREEN, -1)
    cv2.putText(img, f"{label} {value:+.2f}", (x, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, _WHITE, 1)
