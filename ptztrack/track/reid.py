"""Re-identification: keep a lock on *the same human* across occlusion and crossings.

Box overlap alone cannot do this. Two presenters crossing paths produce overlapping
boxes, so an overlap-based lock hops to whichever overlaps more — silently following the
wrong person. And when someone walks in front of the subject, the track dies and the
selector falls back to "whoever is near the middle". Geometry has no idea who anybody is.

Appearance does. People on a stage wear different clothes, so a colour histogram of the
subject's torso is a strong and almost free descriptor. We match candidates on appearance
*and* on where the motion filter predicts the subject should be, and — the part that
matters — if nothing is confidently our person we return **nothing** rather than grabbing
the nearest stranger. Losing them for a moment is recoverable; following the wrong person
for the rest of the keynote is not.

A learned re-ID embedding would be more robust, but detection already saturates this CPU
and a histogram gets most of the benefit for ~1% of the cost.

The torso crop matters: sampling the whole box would drag in the stage floor behind them
(a big, uniform, high-contrast region), and every subject would end up looking like the
carpet.
"""

from __future__ import annotations

import math

from ..models import Box


def descriptor(frame, box: Box):
    """Hue/saturation histogram of the subject's torso, or None if unusable.

    Sampled from the middle of the box (25-75% across, 20-60% down) so it is mostly
    clothing: it skips the head (hair/skin are poor discriminators and change with pose)
    and the legs, and stays clear of the background around their outline.
    """
    import cv2
    import numpy as np

    fh, fw = frame.shape[:2]
    x0 = int(box.x + 0.25 * box.w)
    x1 = int(box.x + 0.75 * box.w)
    y0 = int(box.y + 0.20 * box.h)
    y1 = int(box.y + 0.60 * box.h)
    x0, x1 = max(0, x0), min(fw, x1)
    y0, y1 = max(0, y0), min(fh, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None

    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist.flatten().astype(np.float32)


def similarity(a, b) -> float:
    """Appearance similarity in [0, 1]. 1 = identical clothing colours."""
    import cv2

    if a is None or b is None:
        return 0.0
    c = float(cv2.compareHist(a, b, cv2.HISTCMP_CORREL))
    return max(0.0, min(1.0, c))


def blend(old, new, keep: float = 0.9):
    """Ease the stored descriptor toward the current one, to ride out lighting and pose.

    Deliberately slow, and the caller only does it while the match is *confident* — an
    appearance model that updates on a bad match will happily drift onto the wrong person
    one frame at a time, which is the failure this whole module exists to prevent.
    """
    if old is None:
        return new
    if new is None:
        return old
    return keep * old + (1.0 - keep) * new


def match(candidates: list[Box], lock_desc, frame, frame_w: int,
          predicted: tuple[float, float] | None,
          *, min_score: float = 0.55, appearance_w: float = 0.65,
          search: float = 0.5) -> tuple[Box | None, float]:
    """Pick the candidate that is our locked subject, or (None, score) if unsure.

    ``predicted`` is where the motion filter thinks the subject is (pixels), or None when
    the track has lapsed — then this falls back to pure appearance, which is exactly what
    re-acquiring someone after an occlusion needs, since they may reappear anywhere.
    """
    if not candidates or lock_desc is None:
        return None, 0.0

    best, best_score = None, 0.0
    for b in candidates:
        app = similarity(lock_desc, descriptor(frame, b))
        if predicted is None:
            score = app                       # re-acquiring: appearance is all we have
        else:
            dist = math.dist((b.cx, b.cy), predicted) / max(1, frame_w)
            prox = max(0.0, 1.0 - dist / search)
            score = appearance_w * app + (1.0 - appearance_w) * prox
        if score > best_score:
            best, best_score = b, score

    if best_score < min_score:
        return None, best_score               # not confidently ours -> follow nobody
    return best, best_score
