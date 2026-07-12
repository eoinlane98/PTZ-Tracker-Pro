"""Control server for Bitfocus Companion / Stream Deck + a live multiview dashboard.

Keeps N cameras armed (RTSP open + YOLO loaded) so button presses are instant.

Endpoints (GET or POST). <id> = camera's last IP octet (10/12/14/15/22) or index (1-5):
    /toggle/<id>    start that camera if idle, else stop + return it home
    /start/<id>     start tracking that camera
    /stop/<id>      stop tracking + return that camera home
    /sethome/<id>   remember the camera's CURRENT position as its home (persisted)
    /start /stop /sethome         same, for ALL cameras
    /status         one line per camera: "<id>:idle|tracking|homing|manual"
    /status/<id>    -> "state=..."            (for Companion button feedback)
    /dashboard      live multiview: every camera's feed with the tracking overlay
    /preview/<id>   MJPEG stream of one camera (with overlay while tracking)

Home positions: loaded from camera_homes.json if present, else the position each camera
is in at startup. /sethome lets an operator frame a shot and store it as the return-to
position — so "stop tracking" goes back to a *chosen* shot, not wherever it was armed.

Manual override (AW-RP150): tracking auto-pauses when the operator drives a camera from
the panel (the loop sees the head move while we commanded a hold) and resumes a few
seconds after they stop. State is reported as "manual" while paused.

Companion feedback: on every state change the server sets custom variable cam<id> via
Companion's HTTP API (must be enabled in Companion settings).

Run:  ./.venv312/bin/python tools/companion_server.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from ptztrack import config as cfgmod
from ptztrack.cli import _make_loop
from ptztrack.models import PanTiltZoom
from ptztrack.ui.preview import draw_overlay

HOSTS = ["192.168.0.10", "192.168.0.12", "192.168.0.14", "192.168.0.15", "192.168.0.22"]
PORT = 8765
LOOP_HZ = 15.0
COMPANION_URL = "http://localhost:8000"   # Companion's admin/API port
HOMES_FILE = "camera_homes.json"
PREVIEW_FPS = 8                            # dashboard stream rate (keep modest: 5 cams)

ID_TO_HOST: dict = {}
cam_state: dict = {}      # host -> idle | tracking | homing | manual  ("manual" = TAKE)
cam_lock: dict = {}
loops: dict = {}
home: dict = {}           # host -> (pan, tilt)
last_result: dict = {}    # host -> most recent StepResult (for the overlay)
auto_manual: dict = {}    # host -> True while the *auto* override has paused tracking


def public_state(h: str) -> str:
    """What the operator should see: an auto-override pause reads as 'manual' too."""
    return "manual" if auto_manual.get(h) and cam_state[h] == "tracking" else cam_state[h]


def cid(host: str) -> str:
    return host.split(".")[-1]


def notify_companion(host: str, state: str) -> None:
    """Fire-and-forget: set Companion custom variable cam<id>. Never blocks tracking."""
    url = (f"{COMPANION_URL}/set/custom-variable/cam{cid(host)}"
           f"?value={urllib.parse.quote(state)}")

    def go():
        try:
            urllib.request.urlopen(url, timeout=1.5).read()
        except Exception:
            pass

    threading.Thread(target=go, daemon=True).start()


def set_state(host: str, state: str) -> None:
    cam_state[host] = state
    notify_companion(host, state)


# ---------------------------------------------------------------- home positions
def load_homes() -> dict:
    """host -> (pan, tilt, zoom). Older files stored only (pan, tilt); zoom becomes None."""
    try:
        with open(HOMES_FILE) as f:
            out = {}
            for k, v in json.load(f).items():
                pan, tilt = v[0], v[1]
                zoom = v[2] if len(v) > 2 else None
                out[k] = (pan, tilt, zoom)
            return out
    except Exception:
        return {}


def save_homes() -> None:
    try:
        with open(HOMES_FILE, "w") as f:
            json.dump({k: list(v) for k, v in home.items()}, f, indent=2)
    except Exception as e:
        print(f"could not save homes: {e}", flush=True)


def make_cfg(host: str):
    c = cfgmod.load("config.toml")
    c.camera.host, c.camera.backend, c.camera.scheme = host, "aw", "http"
    c.video.source = "rtsp"
    c.video.device = f"rtsp://{host}/mediainput/h264/stream_3"   # 640x360
    c.video.width, c.video.height = 640, 360
    c.detect.backend, c.detect.model = "yolo", "yolov8n.pt"
    c.detect.scale_width, c.detect.imgsz = 0, 384
    # "group": frame everyone on stage together (union box) instead of centering one
    # presenter and pushing the other out of shot. Degrades to normal single-subject
    # tracking when only one person is present.
    c.track.target_mode, c.track.roi = "group", [0.0, 0.30, 1.0, 1.0]
    c.track.group_max_gap = 0.5      # a lone crew member off to the side is excluded
    c.track.max_box_height, c.track.lead_gain = 0.0, 0.0
    # Headroom: hold a constant gap above the subject's head. Derived from their current
    # size, so it stays right as they move downstage or as auto-zoom resizes them.
    c.track.headroom = 0.12
    c.track.filter_alpha, c.track.filter_beta = 0.5, 0.1
    c.track.loop_hz, c.track.detect_hz = LOOP_HZ, 0.0
    # AW-RP150 coexistence: pause tracking while the operator drives the panel.
    c.track.override_enabled = True
    c.track.override_cooldown_s = 3.0
    c.track.override_poll_s = 0.15         # fast handover; still >> the 40ms head gap
    c.track.override_pos_threshold = 0.01  # well above the ~0.001 readback noise
    c.controller.deadzone_x, c.controller.deadzone_y = 0.10, 0.12
    c.controller.max_pan, c.controller.max_tilt, c.controller.max_slew = 0.35, 0.25, 0.05
    c.controller.pan_kp, c.controller.pan_ki, c.controller.pan_kd = 0.9, 0.0, 0.08
    c.controller.tilt_kp, c.controller.tilt_ki, c.controller.tilt_kd = 0.7, 0.0, 0.08
    c.controller.ff_pan, c.controller.ff_tilt = 0.0, 0.0
    # Zoom-to-fit: hold the subject/group at this fraction of frame. FrameError.size is
    # max(height, width) fraction, so a pair standing APART (a wide, short box) correctly
    # reads as "doesn't fit" and the shot widens to hold them both. Safe to leave on now
    # that homing restores zoom. Gentle gain + a generous dead-zone so it can't pump.
    c.controller.target_size = 0.60
    c.controller.size_deadzone = 0.10
    c.controller.zoom_kp = 0.7
    c.controller.max_zoom = 0.20
    return c


saved_homes = load_homes()
print(f"Arming up to {len(HOSTS)} cameras (YOLO + RTSP)…", flush=True)
for h in HOSTS:
    lp = None
    for attempt in range(1, 4):
        try:
            lp = _make_loop(make_cfg(h))
            break
        except Exception as e:
            print(f"  cam {cid(h)} arm attempt {attempt}/3 failed: {e}", flush=True)
            time.sleep(3)
    if lp is None:
        print(f"  cam {cid(h)} UNREACHABLE — skipping", flush=True)
        continue
    pos = lp.camera.query_position()
    zoom = lp.camera.query_zoom()
    # saved home wins; else the shot it is sitting on right now (pan, tilt AND zoom)
    home[h] = saved_homes.get(h) or (pos[0], pos[1], zoom)
    for _ in range(2):
        lp.run_once()
    lp.camera.stop()
    loops[h] = lp
    cam_state[h] = "idle"
    cam_lock[h] = threading.Lock()
    last_result[h] = None
    src = "saved" if h in saved_homes else "current position"
    print(f"  cam {cid(h)} ready (home={tuple(round(v,3) for v in home[h])} from {src})",
          flush=True)

if not loops:
    raise SystemExit("no cameras reachable — check the camera LAN (en7) and retry")

for _i, _h in enumerate(loops, 1):
    ID_TO_HOST[cid(_h)] = _h
    ID_TO_HOST[str(_i)] = _h


# ---------------------------------------------------------------- tracking workers
def _worker(h: str) -> None:
    lp = loops[h]
    while True:
        if cam_state[h] == "tracking":
            try:
                res = lp.run_once()
                last_result[h] = res
                # Auto-override backstop: only fires while we were holding still.
                if res.manual != auto_manual.get(h, False):
                    auto_manual[h] = res.manual
                    notify_companion(h, "manual" if res.manual else "tracking")
                    print(f"cam {cid(h)} -> "
                          + ("AUTO-MANUAL (uncommanded motion; tracking paused)"
                             if res.manual else "tracking (manual released)"), flush=True)
            except Exception:
                time.sleep(0.05)
        else:
            # idle / homing / manual(TAKE): do not touch the camera at all.
            last_result[h] = None
            auto_manual[h] = False
            time.sleep(0.05)


for h in loops:
    threading.Thread(target=_worker, args=(h,), daemon=True).start()


# ---------------------------------------------------------------- actions
def _home_one(h: str) -> None:
    cam = loops[h].camera
    tp, tt, tz = home[h]
    # Restore the shot's focal length first — absolute recall, so it lands exactly.
    # Auto-zoom moves the lens while tracking, so returning pan/tilt alone would put the
    # camera back on the right subject at the wrong zoom, quietly wrecking the operator's
    # framing. This is what makes zoom-to-fit safe to leave on.
    if tz is not None:
        try:
            cam.recall_zoom(tz)
        except Exception:
            pass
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
    set_state(h, "idle")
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
        set_state(h, "tracking")
    print(f"cam {cid(h)} -> tracking", flush=True)
    return "tracking"


def stop_cam(h: str) -> str:
    with cam_lock[h]:
        if cam_state[h] not in ("tracking", "manual"):
            return cam_state[h]
        set_state(h, "homing")
    time.sleep(0.2)
    loops[h].camera.stop()
    threading.Thread(target=_home_one, args=(h,), daemon=True).start()
    print(f"cam {cid(h)} -> homing", flush=True)
    return "homing"


def toggle_cam(h: str) -> str:
    return stop_cam(h) if cam_state[h] in ("tracking", "manual") else start_cam(h)


def take_cam(h: str) -> str:
    """Operator TAKE: hand this camera to the RP150 instantly — no homing, no fight.

    Tracking lets go and the head stays exactly where it is; we send one stop (to halt
    our own motion) and then go completely silent, so the panel has the head to itself.
    Press again to hand it back and resume tracking from wherever they left it.
    """
    with cam_lock[h]:
        if cam_state[h] == "manual":                  # give it back
            lp = loops[h]
            lp._suspend()
            lp._last_step = None
            lp._last_seen = None
            lp.enabled = True
            auto_manual[h] = False
            set_state(h, "tracking")
            print(f"cam {cid(h)} -> tracking (returned from operator)", flush=True)
            return "tracking"
        if cam_state[h] == "homing":
            return cam_state[h]
        set_state(h, "manual")                        # take it (from tracking or idle)
    time.sleep(0.2)                                   # let the worker finish its step
    loops[h].camera.stop()                            # halt OUR motion, then stay silent
    print(f"cam {cid(h)} -> MANUAL (operator has the camera; tracking off, no homing)",
          flush=True)
    return "manual"


def sethome_cam(h: str) -> str:
    """Remember the camera's current SHOT — pan, tilt and zoom — as its home."""
    cam = loops[h].camera
    pos = cam.query_position()
    if pos is None:
        return "error: no position"
    zoom = cam.query_zoom()
    home[h] = (pos[0], pos[1], zoom)
    save_homes()
    z = f"{zoom:.3f}" if zoom is not None else "n/a"
    print(f"cam {cid(h)} home set -> pan={pos[0]:.3f} tilt={pos[1]:.3f} zoom={z}",
          flush=True)
    return f"home={pos[0]:.3f},{pos[1]:.3f},z={z}"


# ---------------------------------------------------------------- dashboard
DASH_HTML = """<!doctype html><meta charset=utf-8><title>PTZ Tracker — Multiview</title>
<style>
 body{margin:0;background:#111;color:#eee;font:14px system-ui,sans-serif}
 h1{font-size:16px;margin:10px 14px;font-weight:600}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:10px;padding:0 10px 14px}
 .tile{background:#000;border:1px solid #333;border-radius:8px;overflow:hidden}
 .tile img{width:100%;display:block;background:#000}
 .bar{display:flex;align-items:center;gap:8px;padding:7px 10px;background:#1a1a1a}
 .name{font-weight:600}
 .badge{font-size:11px;padding:2px 8px;border-radius:99px;text-transform:uppercase;letter-spacing:.04em}
 .idle{background:#333;color:#aaa}.tracking{background:#0a7f3f;color:#fff}
 .homing{background:#8a5a00;color:#fff}.manual{background:#1e5fa8;color:#fff}
 .sp{flex:1}
 button{background:#2a2a2a;color:#eee;border:1px solid #444;border-radius:6px;
        padding:4px 10px;cursor:pointer;font-size:12px}
 button:hover{background:#383838}
</style>
<h1>PTZ Tracker — live multiview <span style="color:#777;font-weight:400">
(overlay shows detection box, aim point &amp; tracking zone while tracking)</span></h1>
<div class=grid id=g></div>
<script>
const cams = CAMS;
const g = document.getElementById('g');
for (const c of cams) {
  g.insertAdjacentHTML('beforeend', `
   <div class=tile>
     <img src="/preview/${c}">
     <div class=bar>
       <span class=name>CAM ${c}</span>
       <span class="badge idle" id="s${c}">idle</span>
       <span class=sp></span>
       <button onclick="fetch('/toggle/${c}')">Track / Stop</button>
       <button onclick="fetch('/take/${c}')">TAKE (RP150)</button>
       <button onclick="if(confirm('Set CAM ${c} home to its current position?'))
                        fetch('/sethome/${c}')">Set Home</button>
     </div>
   </div>`);
}
async function poll(){
  try{
    const t = await (await fetch('/status')).text();
    for (const line of t.trim().split('\\n')) {
      const [id, st] = line.split(':');
      const el = document.getElementById('s'+id);
      if (el) { el.textContent = st; el.className = 'badge ' + st; }
    }
  }catch(e){}
  setTimeout(poll, 1000);
}
poll();
</script>
"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _ok(self, msg: str, ctype: str = "text/plain") -> None:
        b = msg.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _not_found(self):
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _mjpeg(self, h: str) -> None:
        """Stream this camera: live frame, with the tracking overlay while tracking."""
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        lp = loops[h]
        period = 1.0 / PREVIEW_FPS
        try:
            while True:
                t0 = time.monotonic()
                res = last_result.get(h)
                if res is not None and res.frame is not None:
                    img = draw_overlay(res.frame, res, None, 0.0, lp.roi)  # tracking view
                else:
                    img = lp.source.read()                                 # idle: raw feed
                if img is not None:
                    ok, buf = cv2.imencode(".jpg", img,
                                           [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    if ok:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(buf)}\r\n\r\n".encode())
                        self.wfile.write(buf.tobytes())
                        self.wfile.write(b"\r\n")
                slack = period - (time.monotonic() - t0)
                if slack > 0:
                    time.sleep(slack)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass  # browser closed the tab

    def _route(self) -> None:
        parts = self.path.split("?")[0].strip("/").split("/")
        cmd = parts[0] if parts else ""
        arg = parts[1] if len(parts) > 1 else None

        if cmd in ("", "dashboard"):
            ids = json.dumps([cid(h) for h in loops])
            return self._ok(DASH_HTML.replace("CAMS", ids), "text/html; charset=utf-8")

        if cmd == "preview":
            h = ID_TO_HOST.get(arg or "")
            return self._mjpeg(h) if h else self._not_found()

        if cmd == "status":
            if arg:
                h = ID_TO_HOST.get(arg)
                return self._ok("state=" + public_state(h)) if h else self._not_found()
            return self._ok("\n".join(f"{cid(h)}:{public_state(h)}" for h in loops))

        if cmd in ("start", "stop", "toggle", "sethome", "take"):
            fn = {"start": start_cam, "stop": stop_cam, "toggle": toggle_cam,
                  "sethome": sethome_cam, "take": take_cam}[cmd]
            if arg is None:
                return self._ok(" ".join(f"{cid(h)}:{fn(h)}" for h in loops))
            h = ID_TO_HOST.get(arg)
            return self._ok(f"{arg}:{fn(h)}") if h else self._not_found()

        self._not_found()

    do_GET = _route
    do_POST = _route

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    for _h in loops:
        notify_companion(_h, "idle")
    print(f"READY — control on :{PORT}   dashboard: http://localhost:{PORT}/dashboard",
          flush=True)
    print("  per-cam: /toggle/<id>  /sethome/<id>  /start/<id>  /stop/<id>", flush=True)
    print("  all:     /start /stop /sethome     status: /status  /status/<id>", flush=True)
    print("  AW-RP150 manual override: ENABLED (tracking pauses while you drive)",
          flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
