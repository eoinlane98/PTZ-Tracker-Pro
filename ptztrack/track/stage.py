"""Stage zones drawn by the operator on the fixed overview camera's picture.

The idea is OpenFollow's (openfollow.app): rather than asking every PTZ "is that a
person?", ask ONE fixed wide camera "is that person standing on the stage?". The
operator draws the stage outline on the overview picture themselves, plus any areas
inside it that should never count (an LED wall that reaches the floor, a lectern,
the steps the crew use). A person counts as on stage when their FEET — the bottom
centre of their box — are inside a stage zone and not inside an exclude zone.

Feet, not the box centre, because the floor is what the zones are drawn on: an
audience head at the lip of the stage and a face on the LED wall both have a box
centre that can sit over the stage, but neither is standing on it.

All points are normalised to the full frame (0..1 on each axis), so the zones survive
a change of stream resolution. No code is shared with OpenFollow (AGPL-3.0); only the
idea is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import Box

STAGE = "stage"
EXCLUDE = "exclude"
KINDS = (STAGE, EXCLUDE)


def point_in_polygon(x: float, y: float, pts: list[tuple[float, float]]) -> bool:
    """Even-odd ray cast. Works for any simple polygon, convex or not."""
    inside = False
    n = len(pts)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y):
            xc = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < xc:
                inside = not inside
        j = i
    return inside


def feet(box: Box, fw: int, fh: int) -> tuple[float, float]:
    """Normalised bottom-centre of a box: where the person meets the floor."""
    return (box.cx / fw, (box.y + box.h) / fh)


@dataclass
class Zone:
    name: str
    kind: str
    points: list[tuple[float, float]]

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon(x, y, self.points)


@dataclass
class StageMap:
    zones: list[Zone] = field(default_factory=list)
    # Overview camera (pan, tilt, zoom) the zones were drawn at. The zones are only true
    # for this exact framing, so it is also the position the overview is held at.
    pose: tuple[float, float, float] | None = None

    @property
    def configured(self) -> bool:
        return any(z.kind == STAGE for z in self.zones)

    def on_stage(self, x: float, y: float) -> bool:
        if not any(z.kind == STAGE and z.contains(x, y) for z in self.zones):
            return False
        return not any(z.kind == EXCLUDE and z.contains(x, y) for z in self.zones)

    def classify(self, boxes: list[Box], fw: int, fh: int) -> list[tuple[Box, bool]]:
        return [(b, self.on_stage(*feet(b, fw, fh))) for b in boxes]

    def crop(self, fw: int, fh: int, above: float = 0.22,
             side: float = 0.03) -> tuple[int, int, int, int]:
        """Pixel rect (x0, y0, x1, y1) worth running the detector on.

        The bounding box of the stage zones, widened to the sides and raised by
        ``above`` of the frame height: someone standing at the very back of the stage
        has their feet on the zone's top edge and the rest of them above it, and the
        detector has to see all of them to find them. Cropping is what makes a person
        on a wide shot big enough to detect reliably. The full frame when unconfigured.
        """
        pts = [p for z in self.zones if z.kind == STAGE for p in z.points]
        if not pts:
            return (0, 0, fw, fh)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0 = max(0.0, min(xs) - side)
        x1 = min(1.0, max(xs) + side)
        y0 = max(0.0, min(ys) - above)
        y1 = min(1.0, max(ys) + 0.02)
        return (int(x0 * fw), int(y0 * fh), int(x1 * fw), int(y1 * fh))

    def dump(self) -> dict:
        return {"pose": list(self.pose) if self.pose else None,
                "zones": [{"name": z.name, "kind": z.kind,
                           "points": [list(p) for p in z.points]} for z in self.zones]}

    @classmethod
    def load(cls, d: dict | None) -> "StageMap":
        d = d or {}
        zones = []
        for z in d.get("zones", []):
            pts = [(float(p[0]), float(p[1])) for p in z.get("points", [])]
            kind = z.get("kind", STAGE)
            if kind in KINDS and len(pts) >= 3:
                zones.append(Zone(str(z.get("name") or kind), kind, pts))
        pose = d.get("pose")
        return cls(zones, tuple(float(v) for v in pose) if pose else None)
