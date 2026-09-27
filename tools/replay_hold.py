"""Replay a stretch of recorded footage through the real tracking loop and count motion.

The question it answers: with the subject NOT moving, does the camera stay still? For a
window where the recorded camera was itself parked (see positions.csv), a tracker that
holds still would have seen exactly the recorded frames — so an open-loop replay is an
exact test for as long as the tracker commands nothing. Every step it does command
motion is a step the real head would have twitched.

Detections are cached on the first run (the detector is the slow part), so controller
and framing changes can be compared in seconds:

    .venv312/bin/python tools/replay_hold.py recordings/<session>/cam11_165636.mkv \
        --start 275 --end 401
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("no_proxy", "*")

import av  # noqa: E402

from ptztrack.camera.aw import speed_byte  # noqa: E402
from ptztrack.models import PanTiltZoom  # noqa: E402

LOOP_HZ, DETECT_HZ = 15.0, 7.5


def cache_detections(path: str, start: float, end: float) -> list:
    from ptztrack.detect.yolo import YoloDetector
    from ptztrack.track.loop import _boost

    det = YoloDetector("yolov8n.onnx", 0.4, [0], imgsz=640)
    c = av.open(path)
    s = c.streams.video[0]
    c.seek(int(start / s.time_base), stream=s)
    out, nxt = [], start
    for f in c.decode(s):
        t = float(f.pts * s.time_base)
        if t < nxt:
            continue
        if t > end:
            break
        nxt = t + 1.0 / DETECT_HZ
        out.append(det.detect(_boost(f.to_ndarray(format="bgr24"))))
    c.close()
    return out


class _Source:
    width, height = 640, 360

    def read(self):
        return object()          # the fake detector ignores the frame


def _rate(d: float) -> float:
    """Frame fractions per second the image moves for a normalized drive ``d``.

    The AW speed curve is steeply non-linear (measured: 0.30 -> 0.015 pan units/s,
    0.40 -> 0.044), and near-stop drives barely move the head at all. At a mid zoom one
    frame width is ~0.17 pan units, so 0.30 is ~0.09 frame/s.
    """
    a = abs(d)
    return 0.0 if a < 0.05 else (1 if d > 0 else -1) * 0.09 * (a / 0.30) ** 3.5


class _Camera:
    """Closed-loop stand-in: pan/tilt shift the recorded picture, zoom scales it.

    The subject is still in the world, so where the tracker sees them depends only on
    where it has pointed the camera. The detections are the real recorded ones — their
    noise is the thing under test — re-projected through this camera's offset and zoom.
    """

    def __init__(self, settle_s: float = 15.0):
        self.ox = self.oy = 0.0
        self.scale = 1.0
        self.t = 0.0
        self.settle_s = settle_s
        self.moving_steps = {"pan": 0, "tilt": 0, "zoom": 0, "any": 0}
        self.steps = 0
        self.bursts = 0
        self._was_moving = False

    def drive(self, cmd: PanTiltZoom) -> None:
        dt = 1.0 / LOOP_HZ
        self.t += dt
        self.ox += _rate(cmd.pan) * dt          # pan right -> scene slides left
        self.oy -= _rate(cmd.tilt) * dt         # tilt up -> scene slides down
        self.scale *= 1.0 + 0.35 * _rate(cmd.zoom) / 0.09 * dt * 0.3
        if self.t < self.settle_s:
            return
        self.steps += 1
        moved = False
        for axis in ("pan", "tilt", "zoom"):
            if speed_byte(getattr(cmd, axis)) != 50:
                self.moving_steps[axis] += 1
                moved = True
        self.moving_steps["any"] += moved
        self.bursts += moved and not self._was_moving
        self._was_moving = moved

    def project(self, b):
        from ptztrack.models import Box
        W, H = _Source.width, _Source.height
        cx = ((b.cx / W - 0.5 - self.ox) * self.scale + 0.5) * W
        cy = ((b.cy / H - 0.5 - self.oy) * self.scale + 0.5) * H
        w, h = b.w * self.scale, b.h * self.scale
        return Box(cx - w / 2, cy - h / 2, w, h, b.score)


class _Detector:
    def __init__(self, dets, cam: _Camera):
        self._dets, self._i, self._cam = dets, 0, cam

    def detect(self, _frame):
        d = self._dets[min(self._i, len(self._dets) - 1)]
        self._i += 1
        W, H = _Source.width, _Source.height
        out = [self._cam.project(b) for b in d]
        return [b for b in out if 0 <= b.cx <= W and 0 <= b.cy <= H]

    def stop(self) -> None:
        pass


def replay(dets, profile: str = "GROUP", **controller_overrides) -> _Camera:
    """Run the server's loop config + profile over cached detections."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_cs_cfg", os.path.join(os.path.dirname(__file__), "companion_server.py"))
    src = open(spec.origin).read()
    ns = {"__name__": "_cs_cfg", "__file__": spec.origin}
    exec(compile(src[:src.index('print(f"Arming up to')], spec.origin, "exec"), ns)

    from ptztrack.cli import TrackController
    from ptztrack.track.loop import TrackingLoop

    cfg = ns["make_cfg"]("192.168.0.11")
    for k, v in controller_overrides.items():
        setattr(cfg.controller, k, v)
    cam = _Camera()
    lp = TrackingLoop(_Source(), _Detector(dets, cam), TrackController(cfg.controller), cam,
                      headroom=cfg.track.headroom, detect_hz=DETECT_HZ,
                      filter_alpha=cfg.track.filter_alpha, filter_beta=cfg.track.filter_beta,
                      lost_grace_s=cfg.track.lost_grace_s)
    ns["apply_profile"]("192.168.0.11", lp, ns["PROFILES"][profile])
    for k, v in controller_overrides.items():      # apply_profile resets size_deadzone
        setattr(lp.controller.cfg, k, v)
    t = 0.0
    for _ in range(int(len(dets) * LOOP_HZ / DETECT_HZ)):
        lp.run_once(now=t)
        t += 1.0 / LOOP_HZ
    return cam


def report(cam: _Camera, label: str = "") -> None:
    pct = {k: 100.0 * v / max(1, cam.steps) for k, v in cam.moving_steps.items()}
    mins = cam.steps / LOOP_HZ / 60.0
    print(f"{label}{cam.steps / LOOP_HZ:.0f}s after settling — camera moving "
          + "  ".join(f"{k} {v:.1f}%" for k, v in pct.items())
          + f"  |  {cam.bursts / max(mins, 1e-9):.1f} separate moves/min"
          + f"  (framing drift: pan {cam.ox:+.3f} tilt {cam.oy:+.3f} zoom x{cam.scale:.2f})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--profile", default="GROUP")
    a = ap.parse_args()
    cache = f"{a.clip}.{a.start:.0f}-{a.end:.0f}.dets.pkl"
    if os.path.exists(cache):
        dets = pickle.load(open(cache, "rb"))
    else:
        dets = cache_detections(a.clip, a.start, a.end)
        pickle.dump(dets, open(cache, "wb"))
    cam = replay(dets, a.profile)
    report(cam)
    return 0


if __name__ == "__main__":
    sys.exit(main())
