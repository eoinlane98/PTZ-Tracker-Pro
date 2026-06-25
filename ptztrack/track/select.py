"""Choose which detected box is *the* subject to follow.

Pure functions (no frame pixels needed) so they are easy to unit-test.

Modes:
  * ``largest``       — the biggest box (closest / most prominent person).
  * ``most_central``  — the box whose center is nearest the aim point. Best when
                        several people are present and you want the one already
                        framed; combined with hysteresis in the loop it is sticky.
  * ``locked``        — handled in the loop (track a specific box across frames);
                        falls back to ``most_central`` for the initial pick here.
"""

from __future__ import annotations

from ..models import Box


def in_roi(box: Box, fw: int, fh: int, roi: tuple[float, float, float, float]) -> bool:
    """True if the box center is inside the region of interest (fractions of frame)."""
    x0, y0, x1, y1 = roi
    cx, cy = box.cx / fw, box.cy / fh
    return x0 <= cx <= x1 and y0 <= cy <= y1


def filter_candidates(boxes: list[Box], fw: int, fh: int, *,
                      roi: tuple[float, float, float, float] | None = None,
                      max_h: float = 0.0) -> list[Box]:
    """Drop detections outside the tracking zone or larger than ``max_h`` of frame
    height (too-close foreground, e.g. audience members in front of the stage)."""
    out = []
    for b in boxes:
        if roi is not None and not in_roi(b, fw, fh, roi):
            continue
        if max_h > 0.0 and b.h / fh > max_h:
            continue
        out.append(b)
    return out


def _dist2_to_aim(b: Box, fw: int, fh: int, aim_x: float, aim_y: float) -> float:
    dx = b.cx / fw - aim_x
    dy = b.cy / fh - aim_y
    return dx * dx + dy * dy


def pick_target(boxes: list[Box], frame_w: int, frame_h: int, *,
                mode: str = "most_central", aim_x: float = 0.5,
                aim_y: float = 0.5) -> Box | None:
    if not boxes:
        return None
    if mode == "largest":
        return max(boxes, key=lambda b: b.area)
    # most_central (and the initial pick for locked)
    return min(boxes, key=lambda b: _dist2_to_aim(b, frame_w, frame_h, aim_x, aim_y))


def iou(a: Box, b: Box) -> float:
    """Intersection-over-union of two boxes (0..1). Used to keep a lock across frames."""
    ax2, ay2 = a.x + a.w, a.y + a.h
    bx2, by2 = b.x + b.w, b.y + b.h
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def keep_lock(prev: Box, boxes: list[Box], min_iou: float = 0.2) -> Box | None:
    """Return the box that best continues ``prev`` (highest IoU above threshold)."""
    best, best_iou = None, min_iou
    for b in boxes:
        score = iou(prev, b)
        if score >= best_iou:
            best, best_iou = b, score
    return best
