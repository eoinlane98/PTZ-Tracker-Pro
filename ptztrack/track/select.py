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


def group_box(boxes: list[Box], frame_w: int, max_gap: float = 0.5,
              min_rel_size: float = 0.5) -> Box | None:
    """Union box around the cluster of people to frame together (``group`` mode).

    Two presenters on a stage should be framed as a *pair*, not one centered and the
    other shoved out of frame. So we take the union of the subjects rather than picking
    one: the union's center becomes the aim point, and its extent drives zoom.

    Two guards keep a bystander from wrecking the shot, and both are needed:

    * ``min_rel_size`` — a subject must be at least this fraction of the biggest
      subject's height to join. People sharing a stage are at a similar depth and so
      look a similar size; someone noticeably smaller is further away (crew at the back
      or off to the side), not part of the act.
    * ``max_gap`` — horizontal gap to the cluster, as a fraction of frame width.

    Size is what does the real work here, because gap alone cannot tell a far-off crew
    member from a presenter who has simply walked to the other side of the stage — the
    bystander may well be the *closer* of the two. ``max_gap >= 1`` groups everything
    that passes the size test.
    """
    if not boxes:
        return None
    biggest = max(boxes, key=lambda b: b.area)
    peers = [b for b in boxes if b.h >= min_rel_size * biggest.h]

    ordered = sorted(peers, key=lambda b: b.cx)
    anchor = max(range(len(ordered)), key=lambda i: ordered[i].area)
    gap = max_gap * frame_w
    lo = hi = anchor
    x0, x1 = ordered[anchor].x, ordered[anchor].x + ordered[anchor].w
    while lo > 0 and x0 - (ordered[lo - 1].x + ordered[lo - 1].w) <= gap:
        lo -= 1
        x0 = min(x0, ordered[lo].x)
    while hi < len(ordered) - 1 and ordered[hi + 1].x - x1 <= gap:
        hi += 1
        x1 = max(x1, ordered[hi].x + ordered[hi].w)

    members = ordered[lo:hi + 1]
    gx0 = min(b.x for b in members)
    gy0 = min(b.y for b in members)
    gx1 = max(b.x + b.w for b in members)
    gy1 = max(b.y + b.h for b in members)
    score = max(b.score for b in members)
    return Box(x=gx0, y=gy0, w=gx1 - gx0, h=gy1 - gy0, score=score)


def pick_target(boxes: list[Box], frame_w: int, frame_h: int, *,
                mode: str = "most_central", aim_x: float = 0.5,
                aim_y: float = 0.5, group_max_gap: float = 0.5,
                group_min_rel_size: float = 0.5) -> Box | None:
    if not boxes:
        return None
    if mode == "group":
        return group_box(boxes, frame_w, group_max_gap, group_min_rel_size)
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
