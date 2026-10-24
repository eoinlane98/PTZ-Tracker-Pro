"""Log what stage-linked tracking WOULD do, without tracking: a shadow run.

Twice a second, for every PTZ that is linked to the overview (stage_links.json):

* what the overview (Cam 7) sees — every person, their feet, whether they count as on
  the stage, whether their legs are visible;
* what the PTZ sees — every person it detects (pose model, so keypoints are kept);
* where the PTZ is pointing (pan / tilt / zoom) and the pixels-per-unit at that zoom;
* where the overview's on-stage people project into the PTZ's picture, and which of the
  PTZ's detections the stage gate would keep.

Nothing is driven — the cameras are only read — so this is safe to run while an operator
is using them on air. Output is one JSON object per line (``shadow.jsonl``) next to the
recorder's footage. Moments where the overview has exactly ONE person on stage and a PTZ
sees exactly one person with their feet in frame are flagged ``single``: each is a free
calibration spot, the same pairing /stagecal/capture makes, for refitting offline.

    .venv312/bin/python tools/shadow_log.py --out recordings/<session>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ptztrack.camera.aw import AWClient                     # noqa: E402
from ptztrack.detect.pose import PoseDetector               # noqa: E402
from ptztrack.track import floor                            # noqa: E402
from ptztrack.track.stage import has_legs                   # noqa: E402
from ptztrack.track.stagelink import (ANGLE_TOL, DEG_PER_UNIT, StageLink,  # noqa: E402
                                      gate, pt_to_pixel)

SERVER = "http://127.0.0.1:8765"
HZ = 2.0
MIN_FREE_GB = 8.0
PAN_DIR = -1.0      # desktop UE150 (see MOUNT_DIRS in companion_server.py)


def get(path: str) -> bytes:
    return urllib.request.urlopen(SERVER + path, timeout=5).read()


def r(v, n=4):
    return round(float(v), n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="session folder (the recorder's)")
    ap.add_argument("--minutes", type=float, help="stop by itself after this long")
    ap.add_argument("--hz", type=float, default=HZ)
    # The log is tiny (~35 MB/hour), so it can run far closer to a full disk than the
    # video can — and it is the part worth keeping if the disk dips and the video stops.
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    root = os.path.join(os.path.dirname(__file__), "..")
    links = {h: StageLink.load(d) for h, d in
             json.load(open(os.path.join(root, "stage_links.json"))).items()}
    linked = [h for h, l in links.items() if l.enabled and l.calibrated]
    curves = json.load(open(os.path.join(root, "camera_floor.json")))
    det = PoseDetector(os.path.join(root, "yolov8n-pose.onnx"), min_score=0.35, imgsz=640)
    cams = {h: AWClient(host=h) for h in linked}
    print(f"shadow-logging {', '.join(linked)} -> {args.out}", flush=True)
    end = time.time() + args.minutes * 60 if args.minutes else None
    path = os.path.join(args.out, "shadow.jsonl")
    n = singles = 0
    with open(path, "a") as f:
        while end is None or time.time() < end:
            t0 = time.time()
            if shutil.disk_usage(args.out).free / 1e9 < args.min_free_gb:
                print(f"free disk under {args.min_free_gb} GB — stopping", flush=True)
                break
            try:
                ov = json.loads(get("/stage/people"))
            except Exception as e:
                print(f"overview unavailable: {e}", flush=True)
                time.sleep(2)
                continue
            on = [p for p in ov["people"] if p["on_stage"]]
            rec = {"t": r(t0, 3), "overview": {"moved": ov["moved"], "people": ov["people"]},
                   "ptz": {}}
            for h in linked:
                c = h.rsplit(".", 1)[1]
                try:
                    buf = np.frombuffer(get(f"/snapshot/{c}"), np.uint8)
                    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    pt, z = cams[h].query_position(), cams[h].query_zoom()
                except Exception as e:
                    rec["ptz"][c] = {"error": str(e)}
                    continue
                if frame is None or pt is None or z is None:
                    rec["ptz"][c] = {"error": "no frame or position"}
                    continue
                fh, fw = frame.shape[:2]
                k = floor.pixels_per_tilt(z, tuple(map(tuple, curves[h]["curve"])))
                boxes = det.detect(frame)
                targets = []
                for p in on:
                    q = links[h].overview_to_pt(*p["feet"])
                    if q is not None and k:
                        targets.append(pt_to_pixel(q[0], q[1], fw, fh, pt[0], pt[1], k,
                                                   PAN_DIR))
                kept = (gate(boxes, targets, fw, fh,
                             min_x_px=ANGLE_TOL * abs(k) / DEG_PER_UNIT) if targets else [])
                feet_in = [b for b in boxes if b.y + b.h < 0.97 * fh]
                single = len(on) == 1 and len(feet_in) == 1
                singles += single
                rec["ptz"][c] = {
                    "pan": r(pt[0], 5), "tilt": r(pt[1], 5), "zoom": r(z), "k": r(k or 0, 1),
                    "size": [fw, fh],
                    "people": [{"box": [r(b.x, 1), r(b.y, 1), r(b.w, 1), r(b.h, 1)],
                                "score": r(b.score, 2), "legs": has_legs(b),
                                "kp": [[r(x, 1), r(y, 1), r(s, 2)] for x, y, s in
                                       (b.keypoints or ())],
                                "kept": b in kept} for b in boxes],
                    "targets": [[r(x, 1), r(y, 1)] for x, y in targets],
                    "single": single,
                }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            if n % 240 == 0:
                print(f"{time.strftime('%H:%M:%S')} {n} samples, {singles} single-person "
                      f"moments", flush=True)
            time.sleep(max(0.0, 1.0 / args.hz - (time.time() - t0)))
    print(f"done: {n} samples, {singles} single-person moments", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
