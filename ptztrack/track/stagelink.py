"""Link a PTZ to the overview camera's stage map.

The overview (see :mod:`ptztrack.track.stage`) knows WHO is standing on the stage, by
their feet in its own picture. A linked PTZ uses that to decide which of ITS detections
are allowed to be followed: a person it sees counts only if one of the overview's
on-stage people is standing where that person is. A face on the LED wall, an audience
head, a crew member in the wings — the overview has already said none of those are on
stage, so no linked PTZ will follow them.

Geometry. The stage floor is a plane, and a PTZ only rotates, so a floor point seen in the
overview's picture maps to the PTZ's pan/tilt by a plane-to-plane homography — exact, as
long as pan/tilt are expressed as a projection rather than raw angles:

    x' = tan(pan),   y' = tan(tilt) / cos(pan)

(that is where the floor point lands on a virtual image plane facing pan=0, tilt=0).
AW heads report pan and tilt on the same scale — about 121.4 raw units per degree on
both axes — so one normalised unit (32768 raw) is 270 degrees.

The homography is fitted from points the operator captures: one person stands somewhere
on stage, the overview sees their feet, the PTZ sees their feet, and the pair is recorded.
Four or more spread-out points give a homography; three give an affine fallback.

Converting a PTZ pixel into pan/tilt needs the camera's measured pixels-per-unit at the
current zoom — the same ``k`` the floor guard uses (:mod:`ptztrack.track.floorcal`). ``k``
is signed (it carries the tilt axis direction); pan uses its magnitude and ``pan_dir``.

Pure functions, numpy only — unit-tested with no camera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..models import Box

DEG_PER_UNIT = 270.0    # degrees per normalised pan/tilt unit on AW heads
MIN_POINTS = 3
# A full homography has 8 degrees of freedom: from 4 points it fits them EXACTLY whatever
# they are, so it reports zero error while it can fold the rest of the stage into
# nonsense. Measured live: two captures of the same spot plus two others squashed a 20 m
# stage into a 6 degree band. Below this many distinct spots, fit affine instead — it
# cannot fold, and from an overview that sees the stage almost edge-on the perspective
# term it gives up is small.
HOMOGRAPHY_MIN = 5
SAME_SPOT = 0.015       # overview captures closer than this (normalised) are one spot
# From the overview the stage is a thin strip (here ~0.05 of frame height deep and ~0.95
# wide). Spots captured only across the middle carry NO depth information, and a 2-D fit
# then manufactures a depth gradient out of noise — measured live, that swung one camera's
# prediction for the front-right corner by 55 degrees. Unless the spots span at least this
# much depth (normalised, perpendicular to their best-fit line), fit along the line only.
DEPTH_MIN = 0.015


def to_plane(pan: float, tilt: float) -> tuple[float, float]:
    p = math.radians(pan * DEG_PER_UNIT)
    t = math.radians(tilt * DEG_PER_UNIT)
    return math.tan(p), math.tan(t) / math.cos(p)


def from_plane(x: float, y: float) -> tuple[float, float]:
    p = math.atan(x)
    t = math.atan(y * math.cos(p))
    return math.degrees(p) / DEG_PER_UNIT, math.degrees(t) / DEG_PER_UNIT


def _normaliser(pts: np.ndarray) -> np.ndarray:
    """Hartley normalisation: centre on the mean, mean distance sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = math.sqrt(2) / d if d > 1e-12 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def fit(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> np.ndarray:
    """Least-squares map src -> dst: affine below HOMOGRAPHY_MIN points, else homography.

    The overview sees the stage almost edge-on, so the points are close to collinear in
    its picture; normalising both sides first is what keeps the solve well-conditioned.
    """
    a, b = np.asarray(src, float), np.asarray(dst, float)
    if len(a) < MIN_POINTS or len(a) != len(b):
        raise ValueError(f"need at least {MIN_POINTS} matched points")
    ta, tb = _normaliser(a), _normaliser(b)
    ah = (ta @ np.c_[a, np.ones(len(a))].T).T
    bh = (tb @ np.c_[b, np.ones(len(b))].T).T
    if len(a) < HOMOGRAPHY_MIN:
        # Affine: dst = M @ [x, y, 1]
        m, *_ = np.linalg.lstsq(ah, bh[:, :2], rcond=None)
        hn = np.vstack([m.T, [0, 0, 1]])
    else:
        rows = []
        for (x, y, _), (u, v, _) in zip(ah, bh):
            rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
            rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        _, _, vt = np.linalg.svd(np.asarray(rows))
        hn = vt[-1].reshape(3, 3)
    h = np.linalg.inv(tb) @ hn @ ta
    return h / h[2, 2]


def apply(h: np.ndarray, x: float, y: float) -> tuple[float, float]:
    u, v, w = h @ np.array([x, y, 1.0])
    return u / w, v / w


def pixel_to_pt(px: float, py: float, fw: int, fh: int, pan: float, tilt: float,
                k: float, pan_dir: float) -> tuple[float, float]:
    """Pan/tilt (normalised, as the head reports it) of a pixel in the PTZ's picture."""
    return (pan + pan_dir * (px - fw / 2.0) / abs(k),
            tilt + (fh / 2.0 - py) / k)


def pt_to_pixel(tp: float, tt: float, fw: int, fh: int, pan: float, tilt: float,
                k: float, pan_dir: float) -> tuple[float, float]:
    """Inverse of :func:`pixel_to_pt`: where a pan/tilt direction appears in the picture."""
    return (fw / 2.0 + (tp - pan) * abs(k) * pan_dir,
            fh / 2.0 - (tt - tilt) * k)


@dataclass
class StageLink:
    """One PTZ's link to the overview: on/off, its captured points, and the fit."""

    enabled: bool = False
    # [[overview_u, overview_v], [pan, tilt]] — overview feet (normalised to its frame)
    # paired with the direction of the same feet from this PTZ.
    points: list = field(default_factory=list)
    h: np.ndarray | None = None
    # Across-stage-only fit, used while the spots have no depth spread: polynomial
    # coefficients (numpy.polyfit order) for pan(u) and tilt(u).
    line: tuple | None = None

    @property
    def calibrated(self) -> bool:
        return self.h is not None or self.line is not None

    @property
    def mode(self) -> str:
        return "2d" if self.h is not None else "across" if self.line is not None else "none"

    def spots(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """The captured points with repeat captures of one spot averaged into one."""
        groups: list[list] = []
        for (u, v), (p, t) in self.points:
            for g in groups:
                gu, gv = g[0][0]
                if math.hypot(u - gu, v - gv) <= SAME_SPOT:
                    g.append(((u, v), (p, t)))
                    break
            else:
                groups.append([((u, v), (p, t))])
        return [(tuple(np.mean([q[0] for q in g], axis=0)),
                 tuple(np.mean([q[1] for q in g], axis=0))) for g in groups]

    def depth_spread(self) -> float:
        return depth_spread([s[0] for s in self.spots()])

    def refit(self) -> None:
        sp = self.spots()
        self.h, self.line = None, None
        if len(sp) < MIN_POINTS:
            return
        if depth_spread([s[0] for s in sp]) >= DEPTH_MIN:
            self.h = fit([s[0] for s in sp], [to_plane(*s[1]) for s in sp])
            return
        # No depth to speak of: pan/tilt as smooth functions of position across the
        # stage. Quadratic at most — enough for the perspective of a camera that sees the
        # stage at an angle, not enough to wiggle between spots.
        u = np.array([s[0][0] for s in sp])
        deg = min(2, len(sp) - 1)
        self.line = (np.polyfit(u, [s[1][0] for s in sp], deg),
                     np.polyfit(u, [s[1][1] for s in sp], deg))

    def overview_to_pt(self, u: float, v: float) -> tuple[float, float] | None:
        """Pan/tilt this PTZ would aim at to look at overview floor point (u, v)."""
        if self.h is not None:
            return from_plane(*apply(self.h, u, v))
        if self.line is not None:
            # Clamp to the captured width: a quadratic extrapolated past the outermost
            # spot bends away fast, and a slightly-short prediction at the wings is far
            # safer than a wild one.
            us = [s[0][0] for s in self.spots()]
            uc = min(max(u, min(us) - 0.05), max(us) + 0.05)
            return float(np.polyval(self.line[0], uc)), float(np.polyval(self.line[1], uc))
        return None

    def holdout(self) -> list[float]:
        """Leave-one-out error per spot, in degrees: refit WITHOUT each spot and see how
        far off it is predicted. Unlike residuals this cannot be zero by construction, so
        it is the honest accuracy figure. Empty until there is a spot to spare."""
        sp = self.spots()
        if len(sp) <= MIN_POINTS:
            return []
        out = []
        for i, ((u, v), (p, t)) in enumerate(sp):
            rest = StageLink(True, [[list(s[0]), list(s[1])] for j, s in enumerate(sp)
                                    if j != i])
            rest.refit()
            q = rest.overview_to_pt(u, v)
            if q is not None:
                out.append(math.hypot(q[0] - p, q[1] - t) * DEG_PER_UNIT)
        return out

    def residuals(self) -> list[float]:
        """Per-point fit error in degrees — how far each captured point is from the fit."""
        out = []
        for (u, v), (p, t) in self.points:
            q = self.overview_to_pt(u, v)
            if q is not None:
                out.append(math.hypot(q[0] - p, q[1] - t) * DEG_PER_UNIT)
        return out

    def dump(self) -> dict:
        return {"enabled": self.enabled, "points": self.points}

    @classmethod
    def load(cls, d: dict | None) -> "StageLink":
        d = d or {}
        link = cls(bool(d.get("enabled")),
                   [[list(map(float, a)), list(map(float, b))] for a, b in d.get("points", [])])
        try:
            link.refit()
        except Exception:
            link.h = None
        return link


def depth_spread(pts: list[tuple[float, float]]) -> float:
    """Spread of points perpendicular to their best-fit line (max minus min)."""
    if len(pts) < 3:
        return 0.0
    a = np.asarray(pts, float)
    c = a - a.mean(axis=0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    off = c @ vt[-1]
    return float(off.max() - off.min())


# Measured on a 1h25 shadow run (2026-10-24): an on-stage person's predicted feet land a
# median 1.7-2.9 degrees from where the PTZ sees them, 80% within ~4-6 — the presenter walks
# and gestures between the overview's sighting and the PTZ's frame, and boxes swing with
# their arms. No refit removed that (refitting from 15k matches moved the median by <0.6).
# So the sideways tolerance has a floor in DEGREES, not only a share of the frame: at a
# wide zoom 8% of the frame is several degrees, but at a tight one it is well under one.
ANGLE_TOL = 5.0


def gate(boxes: list[Box], targets: list[tuple[float, float]], fw: int, fh: int,
         x_tol: float = 0.08, y_tol: float = 0.6, crop_edge: float = 0.97,
         min_x_px: float = 0.0, crop_below: float = 0.9) -> list[Box]:
    """Keep only the PTZ detections that an on-stage person accounts for.

    ``targets`` are where the overview's on-stage people's FEET should appear in this
    PTZ's picture (pixels; may be off-frame). Each target claims at most one box — the
    nearest that is plausibly the same person — so a picture of the presenter on the
    LED wall directly behind them loses to the presenter themselves.

    Plausibly the same person:
      * horizontally within ``x_tol`` of the frame width, one box width or
        ``min_x_px`` (the caller's ANGLE_TOL in pixels), whichever is largest;
      * vertically, judged loosely because depth is the weak axis from an overview that
        sees the stage nearly edge-on: if the box's feet are in frame they must be
        within ``y_tol`` of the box's own height of the target;
      * a box CUT OFF by the bottom of the frame (a tight or cowboy shot) only matches a
        target whose feet are predicted at or below the bottom of the picture (past
        ``crop_below`` of its height) and below the top of the box. Without the first
        half of that, on a wide shot the heads of the audience nearest the camera — cut
        off at the bottom of frame and overlapping the stage — matched the presenter with
        a free pass on height and won the match from them (measured: Cam 3 kept the
        real presenter only 54% of the time, and the green box was a front-row head).
    """
    pairs = []
    for ti, (tx, ty) in enumerate(targets):
        for bi, b in enumerate(boxes):
            dx = abs(b.cx - tx)
            if dx > max(x_tol * fw, b.w, min_x_px):
                continue
            bottom = b.y + b.h
            if bottom < crop_edge * fh:
                dy = abs(bottom - ty)
                if dy > y_tol * b.h:
                    continue
            else:
                if ty < b.y or ty < crop_below * fh:
                    continue
                dy = 0.0
            pairs.append((dx / fw + dy / fh, ti, bi))
    kept, used_t, used_b = [], set(), set()
    for _, ti, bi in sorted(pairs):
        if ti in used_t or bi in used_b:
            continue
        used_t.add(ti)
        used_b.add(bi)
        kept.append(bi)
    return [boxes[i] for i in sorted(kept)]
