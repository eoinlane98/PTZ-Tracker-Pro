"""HTTP control server for Bitfocus Companion (or any HTTP control surface).

Keeps N cameras armed (RTSP open + YOLO loaded) and toggles auto-tracking PER CAMERA
via HTTP, so a Companion "Generic HTTP" button gives an INSTANT response.

Endpoints (GET or POST). <id> is a camera's last IP octet (10/12/14/15/22) or index (1-5):
    /toggle/<id>   start that camera if idle, else stop+home it   (best for one button/cam)
    /start/<id>    start tracking that camera
    /stop/<id>     stop + home that camera
    /start         start ALL cameras
    /stop          stop + home ALL cameras
    /status        one line per camera: "<id>:idle|tracking|homing"
    /status/<id>   -> "state=idle|tracking|homing"  (for per-button feedback polling)

Companion (running on this Mac): Generic HTTP module -> a button per camera doing
    GET http://localhost:8765/toggle/14   (etc.)

Run:  ./.venv312/bin/python tools/companion_server.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ptztrack import config as cfgmod
from ptztrack.cli import _make_loop
from ptztrack.models import PanTiltZoom

HOSTS = ["192.168.0.10", "192.168.0.12", "192.168.0.14", "192.168.0.15", "192.168.0.22"]
PORT = 8765
LOOP_HZ = 15.0

# Push state into Companion custom variables so buttons can color themselves.
# Needs Companion's HTTP API enabled (Settings) and custom variables named cam<id>.
COMPANION_URL = "http://localhost:8000"

ID_TO_HOST: dict = {}     # built after arming, from the cameras that actually came up


def cid(host: str) -> str:
    return host.split(".")[-1]


def notify_companion(host: str, state: str) -> None:
    """Fire-and-forget: set Companion custom variable cam<id> = state.

    Silently ignored if Companion is closed or its HTTP API is off — feedback colors
    are a nicety, they must never block or break tracking.
    """
    url = (f"{COMPANION_URL}/set/custom-variable/cam{cid(host)}"
           f"?value={urllib.parse.quote(state)}")

    def go():
        try:
            urllib.request.urlopen(url, timeout=1.5).read()
        except Exception:
            pass

    threading.Thread(target=go, daemon=True).start()


def make_cfg(host: str):
    c = cfgmod.load("config.toml")
    c.camera.host, c.camera.backend, c.camera.scheme = host, "aw", "http"
    c.video.source = "rtsp"
    c.video.device = f"rtsp://{host}/mediainput/h264/stream_3"
    c.video.width, c.video.height = 640, 360
    c.detect.backend, c.detect.model = "yolo", "yolov8n.pt"
    c.detect.scale_width, c.detect.imgsz = 0, 384
    c.track.target_mode, c.track.roi = "largest", [0.0, 0.30, 1.0, 1.0]
    c.track.max_box_height, c.track.lead_gain = 0.0, 0.0
    c.track.filter_alpha, c.track.filter_beta = 0.5, 0.1
    c.track.loop_hz, c.track.detect_hz = LOOP_HZ, 0.0
    c.track.override_enabled = False
    c.controller.deadzone_x, c.controller.deadzone_y = 0.10, 0.12
    c.controller.max_pan, c.controller.max_tilt, c.controller.max_slew = 0.35, 0.25, 0.05
    c.controller.pan_kp, c.controller.pan_ki, c.controller.pan_kd = 0.9, 0.0, 0.08
    c.controller.tilt_kp, c.controller.tilt_ki, c.controller.tilt_kd = 0.7, 0.0, 0.08
    c.controller.ff_pan, c.controller.ff_tilt = 0.0, 0.0
    return c


cam_state: dict = {}          # host -> "idle" | "tracking" | "homing"
cam_lock: dict = {}
loops: dict = {}
home: dict = {}

print(f"Arming up to {len(HOSTS)} cameras for Companion control (YOLO + RTSP)…", flush=True)
for h in HOSTS:
    lp = None
    for attempt in range(1, 4):                 # retry: LAN/camera may not be ready at boot
        try:
            lp = _make_loop(make_cfg(h))
            break
        except Exception as e:
            print(f"  cam {cid(h)} arm attempt {attempt}/3 failed: {e}", flush=True)
            time.sleep(3)
    if lp is None:
        print(f"  cam {cid(h)} UNREACHABLE — skipping (its buttons will 404)", flush=True)
        continue
    home[h] = lp.camera.query_position()
    for _ in range(2):
        lp.run_once()
    lp.camera.stop()
    loops[h] = lp
    cam_state[h] = "idle"
    cam_lock[h] = threading.Lock()
    print(f"  cam {cid(h)} ({h}) ready", flush=True)

if not loops:
    raise SystemExit("no cameras reachable — check the camera LAN (en7) and retry")

# id resolution (last octet or 1-based index) built from cameras that actually armed
for _i, _h in enumerate(loops, 1):
    ID_TO_HOST[cid(_h)] = _h
    ID_TO_HOST[str(_i)] = _h


def _worker(h: str) -> None:
    lp = loops[h]
    while True:
        if cam_state[h] == "tracking":
            try:
                lp.run_once()
            except Exception:
                time.sleep(0.05)
        else:
            time.sleep(0.05)


for h in loops:
    threading.Thread(target=_worker, args=(h,), daemon=True).start()


def _home_one(h: str) -> None:
    cam = loops[h].camera
    tp, tt = home[h]
    TOL = 0.006

    def spd(e):
        return 0.0 if abs(e) <= TOL else (-1 if e > 0 else 1) * max(0.30, min(0.55, abs(e) * 5))

    for _ in range(4):
        dl = time.monotonic() + 6
        while time.monotonic() < dl:
            p = cam.query_position()
            if p is None:
                time.sleep(0.1); continue
            ep, et = p[0] - tp, p[1] - tt
            if abs(ep) <= TOL and abs(et) <= TOL:
                break
            cam.drive(PanTiltZoom(spd(ep), spd(et), 0.0)); time.sleep(0.1)
        cam.stop(); time.sleep(0.3)
        p = cam.query_position()
        if p and abs(p[0]-tp) <= TOL and abs(p[1]-tt) <= TOL:
            break
    cam.stop()
    cam_state[h] = "idle"
    notify_companion(h, "idle")
    print(f"cam {cid(h)} homed -> idle", flush=True)


def start_cam(h: str) -> str:
    with cam_lock[h]:
        if cam_state[h] != "idle":
            return cam_state[h]
        lp = loops[h]
        lp._suspend()
        lp._last_step = None
        lp._last_seen = None
        lp.enabled = True
        cam_state[h] = "tracking"
    notify_companion(h, "tracking")
    print(f"cam {cid(h)} -> tracking", flush=True)
    return "tracking"


def stop_cam(h: str) -> str:
    with cam_lock[h]:
        if cam_state[h] != "tracking":
            return cam_state[h]
        cam_state[h] = "homing"
    notify_companion(h, "homing")
    time.sleep(0.2)
    loops[h].camera.stop()
    threading.Thread(target=_home_one, args=(h,), daemon=True).start()
    print(f"cam {cid(h)} -> homing", flush=True)
    return "homing"


def toggle_cam(h: str) -> str:
    return stop_cam(h) if cam_state[h] == "tracking" else start_cam(h)


class Handler(BaseHTTPRequestHandler):
    def _ok(self, msg: str) -> None:
        b = msg.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _route(self) -> None:
        parts = self.path.split("?")[0].strip("/").split("/")
        cmd = parts[0] if parts else ""
        arg = parts[1] if len(parts) > 1 else None

        if cmd == "status":
            if arg:
                h = ID_TO_HOST.get(arg)
                return self._ok("state=" + cam_state[h]) if h else self._not_found()
            return self._ok("\n".join(f"{cid(h)}:{cam_state[h]}" for h in loops))

        if cmd in ("start", "stop", "toggle"):
            fn = {"start": start_cam, "stop": stop_cam, "toggle": toggle_cam}[cmd]
            if arg is None:                       # all cameras
                res = " ".join(f"{cid(h)}:{fn(h)}" for h in loops)
                return self._ok(res)
            h = ID_TO_HOST.get(arg)
            return self._ok(f"{arg}:{fn(h)}") if h else self._not_found()

        self._not_found()

    def _not_found(self):
        self.send_response(404); self.end_headers()

    do_GET = _route
    do_POST = _route

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    for _h in loops:                       # initialise Companion's feedback variables
        notify_companion(_h, "idle")
    print(f"READY — Companion HTTP control on 0.0.0.0:{PORT}", flush=True)
    print("  per-cam: /toggle/<id>  /start/<id>  /stop/<id>   (id = 10/12/14/15/22 or 1-5)", flush=True)
    print("  all:     /start  /stop        status: /status  /status/<id>", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
