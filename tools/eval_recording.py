"""Replay recorded stage footage through the tracker's detector and show what it sees.

Samples frames from a recording made by ``record_stage.py``, downsizes them to the
640x360 the live tracker gets (stream_3), and runs the same detector config the control
server builds — ONNX YOLO at imgsz 640, CLAHE boost, min_score from config.toml. Writes
contact sheets with every box drawn and a CSV of detections, so misses and false
positives can be judged against the real venue instead of guessed at.

Box colours: green = inside the tracking ROI (a candidate), grey = dropped by the ROI.
The dashed line is the ROI's top edge.

    .venv312/bin/python tools/eval_recording.py recordings/<session> [--every 2.0]
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import av
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ptztrack.detect.yolo import YoloDetector  # noqa: E402
from ptztrack.track.loop import _boost  # noqa: E402
from ptztrack.track.select import in_roi  # noqa: E402

W, H = 640, 360
ROI = (0.0, 0.30, 1.0, 1.0)      # must match make_cfg in companion_server.py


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


def draw(img, boxes, label):
    out = img.copy()
    y = int(ROI[1] * H)
    for x in range(0, W, 12):
        cv2.line(out, (x, y), (x + 6, y), (0, 200, 255), 1)
    for b in boxes:
        keep = in_roi(b, W, H, ROI)
        col = (60, 220, 60) if keep else (150, 150, 150)
        cv2.rectangle(out, (int(b.x), int(b.y)), (int(b.x + b.w), int(b.y + b.h)), col, 2)
        cv2.putText(out, f"{b.score:.2f} h{b.h / H:.2f}", (int(b.x) + 2, int(b.y) + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    cv2.putText(out, label, (6, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--every", type=float, default=2.0, help="seconds between samples")
    ap.add_argument("--min-score", type=float, default=0.4)
    ap.add_argument("--model", default="yolov8n.onnx")
    a = ap.parse_args()

    det = YoloDetector(a.model, a.min_score, [0], imgsz=640)
    out_dir = os.path.join(a.session, "eval")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for path in sorted(glob.glob(os.path.join(a.session, "*.mkv"))):
        name = os.path.splitext(os.path.basename(path))[0]
        tiles = []
        try:
            for t, img in frames(path, a.every):
                boxes = det.detect(_boost(img))
                for b in boxes:
                    rows.append([name, f"{t:.1f}", f"{b.x:.0f}", f"{b.y:.0f}", f"{b.w:.0f}",
                                 f"{b.h:.0f}", f"{b.score:.3f}", int(in_roi(b, W, H, ROI))])
                if not boxes:
                    rows.append([name, f"{t:.1f}", "", "", "", "", "", ""])
                tiles.append(draw(img, boxes, f"{name} t={t:.0f}s  n={len(boxes)}"))
        except av.error.InvalidDataError:
            pass                          # the live segment's tail is still being written
        for i in range(0, len(tiles), 12):
            chunk = tiles[i:i + 12]
            chunk += [np.zeros_like(chunk[0])] * (-len(chunk) % 3)
            sheet = np.vstack([np.hstack(chunk[j:j + 3]) for j in range(0, len(chunk), 3)])
            cv2.imwrite(os.path.join(out_dir, f"{name}_{i // 12:02d}.jpg"), sheet,
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(f"{name}: {len(tiles)} frames", flush=True)
    with open(os.path.join(out_dir, "detections.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "t", "x", "y", "w", "h", "score", "in_roi"])
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
