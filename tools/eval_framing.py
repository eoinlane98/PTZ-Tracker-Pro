"""Measure the framing in recorded footage, the same way LEARN FRAMING measures a live shot.

Two questions, answered from a session made by ``record_stage.py``:

1. **How do the held shots compare with the learned rule?** Every sampled frame where the
   head was standing still (from ``positions.csv``) is measured in body proportions —
   headroom + footroom when the feet are in, headroom + cut when the body is cropped — and
   set against ``learned_framing.json``. Frames where the head is moving are skipped: a
   shot in transit is not a shot anyone framed.

2. **Is SHOULDER_DEPTH right?** The cowboy rule hangs the whole body on the shoulders being
   0.19 of standing height below the head-top — a textbook figure. Every full-body frame
   (ankles visible) measures it directly on the real subject, so the footage can replace
   the book.

Only footage from a camera in the operator's hands teaches anything. A tracking camera is
showing its own output (see ``learn_framing`` in companion_server.py), so its numbers are
a report on the tracker, not a reference. Nothing here writes a config — it prints.

    .venv312/bin/python tools/eval_framing.py recordings/<session> [--every 1.0]
"""

from __future__ import annotations

import argparse
import bisect
import csv
import glob
import json
import os
import statistics
import sys

import av
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ptztrack.detect.pose import PoseDetector  # noqa: E402
from ptztrack.track import framing  # noqa: E402

W, H = 640, 360
STILL_S = 1.0          # the head must not have moved for this long either side of a frame


def load_positions(session: str) -> dict[str, tuple[list[float], list[str]]]:
    by_cam: dict[str, tuple[list[float], list[str]]] = {}
    with open(os.path.join(session, "positions.csv")) as f:
        for row in csv.DictReader(f):
            ts, vals = by_cam.setdefault(row["cam"], ([], []))
            ts.append(float(row["t"]))
            vals.append(row["apc"] + row["gz"])
    return by_cam


def still(pos: tuple[list[float], list[str]], t: float) -> bool:
    ts, vals = pos
    lo = bisect.bisect_left(ts, t - STILL_S)
    hi = bisect.bisect_right(ts, t + STILL_S)
    window = vals[lo:hi]
    return len(window) >= 3 and all(v == window[0] and v for v in window)


def segment_starts(session: str) -> dict[str, float]:
    starts = {}
    path = os.path.join(session, "segments.csv")
    if os.path.exists(path):
        with open(path) as f:
            for cam, name, started, _ in csv.reader(f):
                starts[name] = float(started)
    return starts


def frames(path: str, every_s: float):
    c = av.open(path)
    s = c.streams.video[0]
    next_t = 0.0
    for f in c.decode(s):
        t = float(f.pts * s.time_base) if f.pts is not None else 0.0
        if t + 1e-6 >= next_t:
            next_t = t + every_s
            yield t, cv2.resize(f.to_ndarray(format="bgr24"), (W, H),
                                interpolation=cv2.INTER_AREA)
    c.close()


def summary(xs: list[float]) -> str:
    if not xs:
        return "—"
    q = statistics.quantiles(xs, n=4) if len(xs) >= 4 else [min(xs), statistics.median(xs),
                                                            max(xs)]
    return f"median {statistics.median(xs):.3f}  IQR {q[0]:.3f}–{q[2]:.3f}  (n={len(xs)})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between samples")
    ap.add_argument("--model", default="yolov8n-pose.onnx")
    a = ap.parse_args()

    pose = PoseDetector(a.model, 0.4, imgsz=640)
    positions = load_positions(a.session)
    starts = segment_starts(a.session)
    learned_path = os.path.join(os.path.dirname(__file__), "..", "learned_framing.json")
    learned = json.load(open(learned_path)) if os.path.exists(learned_path) else {}

    full, cropped, depths, rows = [], [], [], []
    sampled = moving = empty = unframed = 0
    for path in sorted(glob.glob(os.path.join(a.session, "*.mkv"))):
        name = os.path.basename(path)
        cam = name.split("_")[0].removeprefix("cam")
        t0 = starts.get(name)
        pos = positions.get(cam)
        try:
            for t, img in frames(path, a.every):
                sampled += 1
                if t0 is not None and pos and not still(pos, t0 + t):
                    moving += 1
                    continue
                boxes = [b for b in pose.detect(img) if framing.shoulder_span(b, H)]
                if not boxes:
                    empty += 1
                    continue
                b = max(boxes, key=lambda x: x.area)
                span = framing.shoulder_span(b, H)
                m = {"file": name, "t": round(t, 1), "headroom": round(b.y / H, 3)}
                if framing.feet_visible(b):
                    m["footroom"] = round(max(0.0, (H - (b.y + b.h)) / H), 3)
                    # Head-top to shoulders over head-top to feet: the constant itself.
                    # Any clear full-body view counts, framed or not — only when the box is
                    # clear of both frame edges, or it is clipped.
                    if b.y > 2 and b.y + b.h < H - 2:
                        depths.append(span * H / b.h)
                    # The same gates learn_framing applies: a small figure in a wide is
                    # not a framed shot.
                    if m["headroom"] < 0.35 and m["footroom"] <= 0.30:
                        full.append(m)
                    else:
                        unframed += 1
                else:
                    m["cut"] = round((H - b.y) / (span * H / framing.SHOULDER_DEPTH), 3)
                    if m["headroom"] < 0.35 and 0.25 <= m["cut"] <= 0.80:
                        cropped.append(m)
                    else:
                        unframed += 1
                rows.append(m)
        except av.error.InvalidDataError:
            pass                            # open segment cut short by a dropped stream

    out = os.path.join(a.session, "eval")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "framing.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["file", "t", "headroom", "footroom", "cut"])
        w.writeheader()
        w.writerows(rows)

    print(f"sampled {sampled} frames: {moving} moving (skipped), {empty} no measurable "
          f"person, {unframed} not a framed shot, {len(full)} full-body, "
          f"{len(cropped)} cropped")
    lf, lc = learned.get("full", {}), learned.get("cowboy", {})
    print("\nFULL-BODY held shots")
    print(f"  headroom  {summary([m['headroom'] for m in full])}   learned {lf.get('headroom')}")
    print(f"  footroom  {summary([m['footroom'] for m in full])}   learned {lf.get('footroom')}")
    print("\nCROPPED held shots")
    print(f"  headroom  {summary([m['headroom'] for m in cropped])}   "
          f"learned {lc.get('headroom')}")
    print(f"  cut       {summary([m['cut'] for m in cropped])}   learned {lc.get('cut')}")
    print(f"\nSHOULDER_DEPTH measured  {summary(depths)}   in code {framing.SHOULDER_DEPTH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
