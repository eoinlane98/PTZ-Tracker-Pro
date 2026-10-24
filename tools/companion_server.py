"""Control server for Bitfocus Companion / Stream Deck + a live multiview dashboard.

Keeps N cameras armed (RTSP open + YOLO loaded) so button presses are instant.

Endpoints (GET or POST). <id> = camera's last IP octet (10/12/14/15/22) or index (1-5):
    /toggle/<id>    start tracking if idle, else stop + return to the home shot
    /start/<id>     start tracking          /stop/<id>   stop + home
    /take/<id>      hand the camera to the RP150 (no homing); press again to hand back
    /sethome/<id>   store the current SHOT (pan, tilt AND zoom) as home
    /follow/<id>?x=&y=   FOLLOW THAT PERSON — lock the subject nearest the clicked point
    /auto/<id>      release the lock, back to automatic group framing
    /start /stop /sethome /auto          same, for ALL cameras
    /status         "<id>:idle|tracking|manual|homing|offline[+locked]"
    /status/<id>    -> "state=..."        (Companion button feedback)
    /dashboard      live multiview — click a person to follow them
    /preview/<id>   MJPEG stream (tracking overlay while tracking)

Health: a monitor re-arms a camera that drops off the LAN. The USB-Ethernet adapter on
this rig is flaky, and a camera lost at startup used to stay dead until a restart —
which, mid-show, is not a thing you can do.

Soft limits: pan/tilt/zoom are bounded relative to each camera's home shot, so a bad
lock can never sweep the camera off-stage into the audience or zoom to an extreme. The
bounds are enforced against the camera's REAL reported position, not an integrated
estimate of our own commands (the AW speed curve is far too non-linear for that).

Run:  ./.venv312/bin/python tools/companion_server.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
# MUST be set before anything asks for proxy settings. On macOS, urllib.request.getproxies()
# (which httpx calls too) falls through to the SystemConfiguration lookup when no *_proxy
# variable is set. Once a process has made that call, on an IPv6-only uplink with NAT64
# (a phone hotspot running CLAT46), getaddrinfo starts SYNTHESISING a NAT64 address for
# IPv4 literals — "192.168.0.10" resolved to 2607:7700:…:c0a8:a, which routes out the
# hotspot instead of down the camera LAN and times out. It hits every connection in the
# process, ffmpeg's RTSP included, so every camera read as offline while curl and ping
# were fine. (2026-09-27: the hotspot went IPv6-only mid-show and the server never
# re-armed.) Any *_proxy variable in the environment short-circuits that lookup.
os.environ.setdefault("no_proxy", "*")
import json
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

# ONNX Runtime spawns a multi-threaded pool PER session. Running one detector per camera,
# that oversubscribes the cores and each session ends up SLOWER than PyTorch — measured
# on this rig with 5 cameras: 4.8 fps/cam unpinned vs torch's 9.1. Pinned to one thread
# per session it wins instead: 11.8 fps/cam. (A single model free to use all 16 cores
# looks 2.5x faster than torch, but that benchmark does not survive contact with five
# concurrent detectors.) Ultralytics constructs the session itself and exposes no thread
# knob, so patch the constructor before it is ever called.
try:
    import onnxruntime as _ort

    _ort_new_session = _ort.InferenceSession

    def _single_threaded_session(path, sess_options=None, **kw):
        so = sess_options or _ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        return _ort_new_session(path, sess_options=so, **kw)

    _ort.InferenceSession = _single_threaded_session
except ImportError:
    pass

# The ONNX patch above only covers the ORT session — and that is NOT where the CPU goes.
# Ultralytics runs its pre/post-processing (letterbox, NMS) in torch, which defaults to one
# thread per physical core. Measured on this rig, one detector at imgsz 640:
#     torch default (8 threads):  76.4 ms/frame, 598 ms CPU  -> ~783% CPU
#     torch pinned to 1 thread:   74.8 ms/frame,  74 ms CPU  -> ~ 99% CPU
# Identical wall-clock, 8x the CPU. The tensors here are far too small for that parallelism
# to buy anything, but it starves every other camera's detector, which is why a single
# tracking camera was eating half the machine. Same lesson as the ONNX pinning: benchmark
# the workload, not the component.
# Pinning it once is NOT enough: ultralytics calls torch.set_num_threads() itself on the
# FIRST predict(), silently putting it back to 8. Measured: 1 before the first frame, 8
# after. So pin it and then neuter the setter, the same way the ORT constructor is patched
# above. Both must be pinned together — either one left open costs ~790% on its own.
#     ORT pinned + torch default : 76.4 ms/frame, ~783% CPU
#     ORT default + torch pinned : 23.7 ms/frame, ~792% CPU
#     BOTH pinned                : 71.1 ms/frame, ~100% CPU  <- 14.1 Hz/camera on one core
try:
    import torch as _torch

    _torch.set_num_threads(1)
    _torch.set_num_threads = lambda *_a, **_k: None
except ImportError:
    pass

from ptztrack import config as cfgmod
from ptztrack.track import floor, floorcal, framing
from ptztrack.track import stage as stagemod
from ptztrack.track import stagelink
from ptztrack.track.profiles import (DEFAULT_PROFILE, PROFILE_ORDER, PROFILES,
                                     profile_size)
from ptztrack.cli import _make_loop
from ptztrack.models import Box, PanTiltZoom
from ptztrack.ui.preview import draw_overlay

# Ordered by the operator's CAMERA NUMBER, not by IP — the numbering follows how the
# cameras are physically laid out in the room, which is the only order that matters at the
# desk. Keeping HOSTS in this order means the positional ids fall out for free:
# ID_TO_HOST["1"] is Cam 1, ["2"] is Cam 2 (see the enumerate() below), and the dashboard
# renders the tiles left-to-right in the same order the operator counts them.
#          Cam 1   Cam 2   Cam 3   Cam 4   Cam 5   Cam 6   Cam 7
#           .10     .11     .12     .13     .14     .15     .16
# SEVEN-CAMERA RIG (2026-10-23): seven AW-UE150KPJ — .10 = I3TBA0038, .11 = C9TBA0156,
# .12 = K4TBA0019, .13 = H3TBA0075, .14 = K1TBA0118, .15 = C9TBA0168, .16 = A2TBA0061.
# All shipped on the factory .10 and were re-addressed in arrival order; the operator has
# not numbered them by position yet, so for now Cam N is simply the Nth address. Homes,
# shots, limits and floor curves keyed to these addresses belonged to other bodies and
# were cleared (see *.bak files).
HOSTS = [f"192.168.0.{n}" for n in range(10, 17)]

# Heads that must never pan. Empty on this rig: the head that jammed (J2TBA0010, which
# sat on .11 in the four-camera rig) is not part of it, and .11 is now a different body.
# See AWClient.pan_locked.
PAN_LOCKED: set[str] = set()

# The fixed wide OVERVIEW camera (OpenFollow-style). It never tracks and is never moved by
# anything here: the operator draws the stage on its picture (/stage), and those zones are
# only true for the exact framing they were drawn at. So it is held at that framing, and
# put back if someone nudges it from the RP150. It runs its own detector on the 1080p
# stream, cropped to the drawn stage, and judges each person by where their feet are.
OVERVIEW_HOST = "192.168.0.16"            # Cam 7
PTZ_HOSTS = [h for h in HOSTS if h != OVERVIEW_HOST]   # what "all" commands act on
STAGE_FILE = "stage_zones.json"
STAGE_LINKS_FILE = "stage_links.json"   # which PTZs use the overview, and their fits
STAGE_STALE_S = 1.0        # overview data older than this is not used to gate anyone
OVERVIEW_HZ = 4.0          # people on a stage do not need 15 Hz to be found
OVERVIEW_IMGSZ = 1280      # the stage crop is wide; people in it are small
OVERVIEW_POSE_TOL = (0.003, 0.003, 0.01)   # pan, tilt, zoom drift that counts as MOVED
OVERVIEW_SETTLE_S = 3.0    # moved and then still this long -> put it back

# Display name per camera, keyed by last octet. The octet stays the identity everywhere
# that matters mechanically (URLs, stored homes/shots/limits, Companion variables) so a
# rename is purely cosmetic and never re-keys a stored shot.
CAM_LABELS = {cid_: str(n) for n, cid_ in
              enumerate([h.split(".")[-1] for h in HOSTS], 1)}
PORT = 8765
LOOP_HZ = 15.0
COMPANION_URL = "http://localhost:8000"
HOMES_FILE = "camera_homes.json"
LIMITS_FILE = "camera_limits.json"
SHOTS_FILE = "camera_shots.json"
FLOOR_FILE = "camera_floor.json"
SHOT_NAMES = ["WIDE", "MED", "TIGHT"]   # three stored shots per camera
SHOT_SPEED = 0x0F                       # absolute-recall speed (smooth, not a snap)
LEARNED_FILE = "learned_framing.json"   # a framing rule copied from a shot YOU dialled in
PREVIEW_FPS = 8
HEALTH_PERIOD = 10.0      # seconds between health checks
HEALTH_FAILS = 3          # consecutive failed position queries before we call it dead
LOST_RETURN_S = 6.0       # subject gone this long -> drift back to the home shot and wait
LOST_RETURN_SPEED = 0x14  # graceful, but home in ~15s: 0x08 took a full minute, and the
                          # camera would still be crawling back as the next speaker walked on
# Resuming needs a REAL subject, sustained. Resuming on a single frame's detection makes
# the camera flap: subject leaves -> we start drifting home -> one marginal detection ->
# snap back to tracking -> nothing there -> drift home again. On air that is a camera
# twitching. Require a selected target on this many consecutive steps (~0.5s).
RESUME_HITS = 5

# Soft limits, as a range around each camera's HOME shot. Anchoring to home is what
# makes them meaningful: "don't wander more than this far from the shot I framed".
DEFAULT_LIMITS = {"pan_range": 0.30, "tilt_range": 0.20, "zoom": [0.0, 0.85]}
DEFAULT_LIMIT_MARGIN = 0.15

# Which way each head's REPORTED pan/tilt moves for a positive (right / up) drive, by
# install position. Measured 2026-10-13 by nudging each UE150: desktop heads report BOTH
# axes falling; the hanging one reported tilt rising (its pan is locked, so pan was not
# measured — hanging mode reverses both axes, so it is assumed to match tilt). The soft
# limits were silently backwards on every desktop camera before this. "pan_dir"/"tilt_dir"
# in camera_limits.json override it per camera.
MOUNT_DIRS = {"desktop": (-1.0, -1.0), "hanging": (1.0, 1.0)}
mount: dict = {}          # host -> "desktop" | "hanging" (read from the head at arm)

ID_TO_HOST: dict = {}
cam_state: dict = {}      # host -> idle|tracking|manual|homing|offline
cam_lock: dict = {}
loops: dict = {}          # only cameras that are currently armed
home: dict = {}           # host -> (pan, tilt, zoom)
# host -> epoch seconds the operator last pressed SET HOME. A camera with no entry is on
# the fallback home _arm() gives it (wherever it was pointing at startup) — nobody chose
# that, so it is shown as NOT SET and never written to camera_homes.json.
home_set_at: dict = {}
# Bumped to DISOWN an in-flight homing move. A homing move runs in its own thread for up
# to ~25s, and for that whole time every deck press used to be swallowed: TRACK, CLAIM and
# STOP all early-returned on state == "homing", so the camera went deaf right after a stop.
# A press now bumps this counter; the homing thread sees its token is stale, stops driving
# and returns WITHOUT touching cam_state — so it can no longer stamp "idle" over the state
# the press just set. A counter rather than a flag: a second homing move may start while
# the first is still unwinding, and the first must not cancel the second.
home_gen: dict = {}       # host -> int, the token the live homing move holds
limits: dict = {}         # host -> DEFAULT_LIMITS-shaped dict
last_result: dict = {}
auto_manual: dict = {}
locked_on: dict = {}      # host -> True when following an operator-picked person
shots: dict = {}          # host -> [ [pan,tilt,zoom] | None ] x3   (WIDE / MED / TIGHT)
shot_idx: dict = {}       # host -> index of the shot we are currently on
cam_mode: dict = {}       # host -> SOLO | GROUP | CROWD
lost_since: dict = {}     # host -> when we last had the subject (None while we have them)
returning: dict = {}      # host -> True while drifting home / parked waiting for them
resume_hits: dict = {}    # host -> consecutive steps with a real target, while waiting
_arm_lock = threading.Lock()


def cid(host: str) -> str:
    return host.split(".")[-1]


def notify_companion(host: str, state: str) -> None:
    """Drive the button's state colour. Off-thread: a button press must never wait on it."""
    threading.Thread(target=lambda: set_var(f"cam{cid(host)}", state),
                     daemon=True).start()


def set_state(host: str, state: str) -> None:
    cam_state[host] = state
    notify_companion(host, state)


def public_state(h: str) -> str:
    st = cam_state.get(h, "offline")
    if st == "tracking" and auto_manual.get(h):
        return "manual"
    if st == "tracking" and returning.get(h):
        return "waiting"          # subject gone: back at the home shot, still watching
    if st == "tracking" and locked_on.get(h):
        return "locked"
    return st


def _load_json(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def load_homes() -> dict:
    out = {}
    try:
        mtime = os.path.getmtime(HOMES_FILE)
    except OSError:
        mtime = None
    data = _load_json(HOMES_FILE)
    migrate = False
    for k, v in data.items():
        out[k] = (v[0], v[1], v[2] if len(v) > 2 else None)
        # [pan, tilt, zoom, set_at]. Homes saved before the time was recorded fall back to
        # the file's mtime: the last time ANY home was saved, so never earlier than the
        # real one — close enough to show that a home exists and roughly when.
        if len(v) > 3:
            home_set_at[k] = v[3]
        else:
            home_set_at[k] = mtime
            migrate = True
    if migrate:
        # Write the fallback times in NOW. An mtime is gone the moment the file is copied
        # or touched, and the next save would otherwise stamp the old homes with its own.
        try:
            with open(HOMES_FILE, "w") as f:
                json.dump({k: [*out[k], home_set_at[k]] for k in out}, f, indent=2)
        except Exception as e:
            print(f"could not record home times: {e}", flush=True)
    return out


def save_homes() -> None:
    # Only homes the operator actually set. home[] also holds the fallback a camera gets
    # at arm time; saving that made a camera nobody had homed come back looking homed.
    try:
        with open(HOMES_FILE, "w") as f:
            json.dump({k: [*home[k], home_set_at[k]] for k in home if k in home_set_at},
                      f, indent=2)
    except Exception as e:
        print(f"could not save homes: {e}", flush=True)


def home_label(h: str) -> str:
    ts = home_set_at.get(h)
    return time.strftime("%H:%M", time.localtime(ts)) if ts else "NOT SET"


def push_home_var(h: str, flash: bool = False) -> None:
    """Show on the SET HOME button when this camera's home was set.

    ``flash`` shows SAVED for two seconds first: the button is otherwise static, and a
    press that visibly does nothing is exactly what makes an operator press it again.
    """
    name = f"cam{cid(h)}_home"

    def run() -> None:
        if flash:
            set_var(name, "SAVED")
            time.sleep(2.0)
        set_var(name, home_label(h))

    threading.Thread(target=run, daemon=True).start()


def load_floor_cals() -> dict:
    """Per-camera stage-floor calibration; missing or malformed = uncalibrated.

    Uncalibrated is a fully supported state — the guard fails open — so a bad file must
    never stop the server arming cameras.
    """
    return floor.load_all(_load_json(FLOOR_FILE))


def save_floor_cals() -> None:
    try:
        with open(FLOOR_FILE, "w") as f:
            json.dump(floor.dump_all(floor_cal), f, indent=2)
    except Exception as e:
        print(f"could not save floor calibration: {e}", flush=True)


def make_cfg(host: str):
    c = cfgmod.load("config.toml")
    c.camera.host, c.camera.backend, c.camera.scheme = host, "aw", "http"
    c.camera.pan_locked = host in PAN_LOCKED
    c.video.source = "rtsp"
    c.video.device = f"rtsp://{host}/mediainput/h264/stream_3"
    c.video.width, c.video.height = 640, 360
    if host == OVERVIEW_HOST:
        # Full 1080p: on a wide shot of the whole stage a presenter is ~25 px tall in the
        # 640x360 stream, which is below what the detector finds reliably.
        c.video.device = f"rtsp://{host}/mediainput/h264/stream_1"
        c.video.width, c.video.height = 1920, 1080
    c.detect.backend, c.detect.model = "yolo", MODEL   # ONNX: ~2.5x faster than .pt here
    # The RTSP feed (stream_3) is only 640x360, so inferring at 384 letterboxed it down to
    # 384x216 and threw away ~40% of the linear detail WHILE TRACKING — exactly when the
    # subject is smallest and hardest to hold. That produced constant "subject lost 6s ->
    # drift home" thrash: marginal detection, bail, re-acquire at the better 640, repeat.
    # Match the source instead. Costs inference time only (no extra RTSP decode), and only
    # on cameras actually tracking; acquisition already ran at 640, so the dynamic ONNX
    # model is known to accept this size.
    c.detect.scale_width, c.detect.imgsz = 0, 640
    c.detect.imgsz_acquire = 640   # find a small/dark subject from a wide shot
    c.detect.boost = True          # stage lighting is dark; lifts a dark subject's score
    c.track.target_mode, c.track.roi = "group", [0.0, 0.30, 1.0, 1.0]
    c.track.group_max_gap = 0.5
    c.track.max_box_height, c.track.lead_gain = 0.0, 0.0
    c.track.headroom = 0.12
    c.track.filter_alpha, c.track.filter_beta = 0.5, 0.1
    # Detect at half the control rate. Inferring at 640 (above) costs ~620% CPU per camera
    # at the full 15 Hz, which left room for only ~2 concurrent trackers — not the 3-4 the
    # show needs. Detection is the expensive half; the control loop is cheap and keeps
    # running at LOOP_HZ, predicting between detections via the alpha-beta filter. Safe
    # because the 0.133s detect period is far inside lost_grace_s (0.6s), so a skipped
    # step never reads as a lost subject. Buys back detail-vs-concurrency without
    # sacrificing resolution.
    c.track.loop_hz, c.track.detect_hz = LOOP_HZ, 7.5
    c.track.override_enabled = True
    c.track.override_cooldown_s = 3.0
    c.track.override_poll_s = 0.15
    c.track.override_pos_threshold = 0.01
    # deadzone_y must be well UNDER the headroom we hold: it is in ey units (= 2x frame
    # fraction), so 0.12 allowed the subject 6% of frame height of drift — most of the
    # headroom budget. Heads got cropped. 0.05 = 2.5% of frame.
    c.controller.deadzone_x, c.controller.deadzone_y = 0.10, 0.05
    c.controller.max_pan, c.controller.max_tilt, c.controller.max_slew = 0.35, 0.30, 0.05
    c.controller.pan_kp, c.controller.pan_ki, c.controller.pan_kd = 0.9, 0.0, 0.08
    c.controller.tilt_kp, c.controller.tilt_ki, c.controller.tilt_kd = 0.9, 0.0, 0.08
    c.controller.ff_pan, c.controller.ff_tilt = 0.0, 0.0
    c.controller.target_size = 0.60
    # size_deadzone gates the zoom. At 0.10 a subject could settle at 0.45 of frame when
    # the target is 0.55 — a noticeably loose shot. Tighter, so individual framing actually
    # lands where it is aimed. (The headroom guard stops this from cropping heads.)
    c.controller.size_deadzone = 0.06
    c.controller.zoom_kp = 0.7
    c.controller.max_zoom = 0.20
    return c


def apply_limits(h: str) -> None:
    """Bound this camera's travel around its home shot (real-position enforced)."""
    lp = loops[h]
    lim = limits.get(h, DEFAULT_LIMITS)
    hp, ht, _ = home[h]
    # Measured stage edges ("pan": [a, b]) win over the generic range around home: a stage
    # is rarely centred on a camera's home shot, so a symmetric range either clips one
    # side or lets the other run past its edge.
    lp.pan_limits = (tuple(lim["pan"]) if lim.get("pan")
                     else (hp - lim["pan_range"], hp + lim["pan_range"]))
    lp.tilt_limits = (tuple(lim["tilt"]) if lim.get("tilt")
                      else (ht - lim["tilt_range"], ht + lim["tilt_range"]))
    lp.zoom_limits = tuple(lim["zoom"])
    # The ease-in zone before each bound. The 0.15 default was sized for the generic
    # ±0.30 range; a measured stage is often only ~0.1 wide, and a zone wider than the
    # stage slows the head EVERYWHERE on it — so measured limits carry their own.
    lp.limit_margin = lim.get("margin", DEFAULT_LIMIT_MARGIN)
    d_pan, d_tilt = MOUNT_DIRS.get(mount.get(h), MOUNT_DIRS["desktop"])
    lp.pan_dir = lim.get("pan_dir", d_pan)
    lp.tilt_dir = lim.get("tilt_dir", d_tilt)
    lp._limits_active = True


def _quiet_get(url: str) -> None:
    try:
        urllib.request.urlopen(url, timeout=1.5).read()
    except Exception:
        pass


def set_var(name: str, value: str) -> None:
    """Push a value into a Companion custom variable, so a button can show it.

    Uses Companion's CURRENT api (POST /api/custom-variable/<name>/value). The old
    GET /set/custom-variable/... is the "legacy HTTP API", and Companion 4 ships with that
    switched OFF by default — it answers 403 and drops the write on the floor. Nothing
    errors, nothing logs, the button just quietly stops updating. Every variable push this
    server made was being discarded after the v4 upgrade, which is why the state colours
    went dead without anyone touching them.

    Note the variable must already EXIST in Companion — neither api creates one. They are
    carried in by the import file that tools/make_companion_buttons.py generates.
    """
    url = (f"{COMPANION_URL}/api/custom-variable/{urllib.parse.quote(name)}"
           f"/value?value={urllib.parse.quote(value)}")
    try:
        urllib.request.urlopen(
            urllib.request.Request(url, method="POST", data=b""), timeout=1.5).read()
    except Exception:
        pass


# ---------------------------------------------------------------- framing profile
def apply_framing(lp, p: dict) -> None:
    """The vertical framing of profile p: both ends of the frame, and the size they imply.

    Split out because click-to-follow needs exactly this and nothing else — it must keep the
    operator's lock, so it cannot re-apply the whole profile. That is precisely the shape of
    partial copy that rotted last time, so there is one copy of it and both callers use it.
    """
    lp.headroom = p["headroom"]
    lp.footroom = p["footroom"]
    lp.controller.cfg.target_size = profile_size(p)


def apply_profile(h: str, lp, p: dict) -> None:
    """Make this camera frame according to profile p.

    The ONLY place a profile is turned into loop settings. It used to be inlined in
    set_mode and hand-copied into auto_cam, and the copy rotted: auto_cam kept reading a
    "footroom" key that cowboy does not have (a 500 on the SHOT button for any camera in
    COWBOY) and hardcoded target_mode to "group", quietly dropping cowboy out of
    single-subject framing. Two callers, one of them wrong, and no way to tell from either.
    """
    lp.target_mode = "largest" if p.get("solo") else "group"
    lp.group_max_gap = p["gap"]
    lp.group_min_rel_size = p["min_rel"]
    roi = tuple(p["roi"])
    lp.roi = None if roi == (0.0, 0.0, 1.0, 1.0) else roi
    apply_framing(lp, p)
    lp.controller.cfg.size_deadzone = p.get("size_deadzone", 0.06)

    if p.get("cut"):
        # Cowboy/waist shot: crops the body, so the box stops measuring the person. Swap in
        # the pose detector and zoom on the head-to-shoulder ruler instead. Built lazily —
        # cameras that never use this profile pay nothing for it.
        if getattr(lp, "_pose_detector", None) is None:
            from ptztrack.detect.pose import PoseDetector
            print(f"cam {cid(h)} loading pose detector (first COWBOY use)…", flush=True)
            lp._pose_detector = PoseDetector(POSE_MODEL, 0.4, imgsz=384)
        lp._box_detector = getattr(lp, "_box_detector", None) or lp.detector
        lp.detector = lp._pose_detector
        lp.cowboy = True
        lp.cowboy_cut = p["cut"]
    else:
        if getattr(lp, "_box_detector", None) is not None:
            lp.detector = lp._box_detector
        lp.cowboy = False


def set_mode(h: str, name: str | None = None) -> str:
    """Set (or cycle) this camera's framing profile: SOLO / GROUP / CROWD."""
    if h not in loops:
        return "offline"
    if name is None:                                  # cycle
        cur = cam_mode.get(h, DEFAULT_PROFILE)
        name = PROFILE_ORDER[(PROFILE_ORDER.index(cur) + 1) % len(PROFILE_ORDER)]
    name = name.upper()
    if name not in PROFILES:
        return "unknown profile"
    p = PROFILES[name]
    lp = loops[h]
    apply_profile(h, lp, p)
    lp.release_lock()                                 # a profile change drops any lock
    locked_on[h] = False
    cam_mode[h] = name
    set_var(f"cam{cid(h)}_mode", name)
    fill = (f"shoulders@{lp.controller.cfg.target_size:.3f} (cut={p['cut']})"
            if p.get("cut")
            else f"fill={profile_size(p):.2f} (head@{p['headroom']:.2f} feet@"
                 f"{1 - p['footroom']:.2f})")
    print(f"cam {cid(h)} -> profile {name} "
          f"(gap={p['gap']} min_rel={p['min_rel']} roi_top={p['roi'][1]} {fill})", flush=True)
    return name


def _arm(h: str, quiet: bool = False) -> bool:
    """Build (or rebuild) a camera's tracking loop. Returns True if it came up."""
    try:
        lp = _make_loop(make_cfg(h))
    except Exception as e:
        if not quiet:
            print(f"  cam {cid(h)} arm failed: {e}", flush=True)
        return False
    pos, zoom = lp.camera.query_position(), lp.camera.query_zoom()
    if pos is None:
        try:
            lp.source.close()
        except Exception:
            pass
        return False
    ins = lp.camera.query_install()
    with _arm_lock:
        if ins:
            mount[h] = ins
        home.setdefault(h, saved_homes.get(h) or (pos[0], pos[1], zoom))
        # Re-attached on every arm, so a re-armed camera keeps its floor guard and a
        # freshly calibrated one picks it up without a restart.
        lp.floor_cal = floor_cal.get(h)
        if h in globals().get("stage_links", {}):
            lp.stage_gate = _make_stage_gate(h)
        loops[h] = lp
        cam_lock.setdefault(h, threading.Lock())
        apply_limits(h)
    for _ in range(2):
        lp.run_once()
    lp.camera.stop()
    last_result[h] = None
    auto_manual[h] = False
    locked_on[h] = False
    set_mode(h, cam_mode.get(h, DEFAULT_PROFILE))
    set_state(h, "overview" if h == OVERVIEW_HOST else "idle")
    return True


def ensure_model(src: str, path: str, imgsz: int) -> str:
    """Export the ONNX model from the .pt weights if it is not there yet.

    The ONNX model is a build artifact, not source — it is 12MB of binary and is derived
    entirely from the .pt. Generating it on demand keeps it out of git while still letting
    a fresh clone start without a manual export step.
    """
    if os.path.exists(path):
        return path
    print(f"{path} missing — exporting from {src} (one-off, ~20s)…", flush=True)
    try:
        from ultralytics import YOLO
        # dynamic=True is REQUIRED: an ONNX model exported at a fixed size will reject any
        # other input size at runtime, and we deliberately switch resolution (small while
        # tracking, large while searching for a small/dark subject).
        YOLO(src).export(format="onnx", imgsz=imgsz, dynamic=True, verbose=False)
        return path
    except Exception as e:
        print(f"  export failed ({e}); falling back to {src}", flush=True)
        return src


MODEL = ensure_model("yolov8n.pt", "yolov8n.onnx", 384)
POSE_MODEL = ensure_model("yolov8n-pose.pt", "yolov8n-pose.onnx", 384)

learned = _load_json(LEARNED_FILE)
if learned.get("cut"):                    # migrate the original flat cowboy-only file
    learned = {"cowboy": {"headroom": learned["headroom"], "cut": learned["cut"]}}

# A framing rule the operator taught us beats a textbook proportion. Measured on this rig,
# their "perfect cowboy" cuts at the HIPS (~0.51), not the belly button (0.42) the defaults
# assume — their taste is looser than the book, and the book loses.
if learned.get("cowboy"):
    PROFILES["COWBOY"].update(learned["cowboy"])
    print(f"learned cowboy framing: headroom={learned['cowboy']['headroom']:.3f} "
          f"cut={learned['cowboy']['cut']:.3f}", flush=True)
if learned.get("full"):
    _lf = learned["full"]
    _extra = PROFILES["CROWD"]["footroom"] - PROFILES["GROUP"]["footroom"]
    for _n in ("SOLO", "GROUP", "CROWD"):
        PROFILES[_n]["headroom"] = _lf["headroom"]
        PROFILES[_n]["footroom"] = _lf["footroom"] + (_extra if _n == "CROWD" else 0.0)
    print(f"learned full-body framing: head@{_lf['headroom']:.3f} "
          f"feet@{1 - _lf['footroom']:.3f} (fills "
          f"{1 - _lf['headroom'] - _lf['footroom']:.2f})", flush=True)

saved_homes = load_homes()
floor_cal = load_floor_cals()     # host -> FloorCal; absent = guard inactive for that cam
limits = {h: {**DEFAULT_LIMITS, **_load_json(LIMITS_FILE).get(h, {})} for h in HOSTS}
_saved_shots = _load_json(SHOTS_FILE)
shots = {h: (_saved_shots.get(h) or [None] * len(SHOT_NAMES)) for h in HOSTS}
shot_idx = {h: None for h in HOSTS}
cam_mode = {h: DEFAULT_PROFILE for h in HOSTS}

print(f"Arming up to {len(HOSTS)} cameras (YOLO + RTSP)…", flush=True)
for _h in HOSTS:
    cam_state[_h] = "offline"
    if _arm(_h):
        _lp = loops[_h]
        _r = lambda b: tuple(round(v, 3) for v in b)   # noqa: E731
        print(f"  cam {cid(_h)} ready  {mount.get(_h, 'mount?')}  "
              f"home={_r(home[_h])}  limits: pan {_r(_lp.pan_limits)} "
              f"tilt {_r(_lp.tilt_limits)} zoom {_lp.zoom_limits}  "
              f"dir pan {_lp.pan_dir:+.0f} tilt {_lp.tilt_dir:+.0f}", flush=True)
    else:
        print(f"  cam {cid(_h)} OFFLINE — health monitor will keep retrying", flush=True)

# No camera up is NOT a reason to exit. The health monitor below re-arms any camera that
# comes back, but only if the process is still here to run it — exiting took the dashboard
# and every deck button down with it, and a camera LAN that is flaky at the moment of
# launch (it was, on the 2026-09-27 show) then meant no control surface at all.
if not loops:
    print("no cameras reachable yet — check the camera LAN (en7); serving anyway, "
          "the health monitor will arm them as they answer", flush=True)

for _i, _h in enumerate(HOSTS, 1):     # buttons resolve even while a camera is offline
    ID_TO_HOST[cid(_h)] = _h
    ID_TO_HOST[str(_i)] = _h


# ---------------------------------------------------------------- health / recovery
def _teardown(h: str) -> None:
    with _arm_lock:
        lp = loops.pop(h, None)
    if lp is not None:
        try:
            lp.camera.stop(); lp.source.close(); lp.camera.close()
        except Exception:
            pass
    last_result[h] = None
    # Same reason as the presses: a homing thread still unwinding must not finish and stamp
    # "idle" over "offline", which would show a camera that is gone as available to take.
    home_gen[h] = home_gen.get(h, 0) + 1
    set_state(h, "offline")


def _health() -> None:
    fails = {h: 0 for h in HOSTS}
    while True:
        time.sleep(HEALTH_PERIOD)
        for h in HOSTS:
            if h in loops:
                if cam_state.get(h) == "homing":
                    continue                       # homing already polls; don't crowd it
                if loops[h].camera.query_position() is None:
                    fails[h] += 1
                    if fails[h] >= HEALTH_FAILS:
                        print(f"cam {cid(h)} OFFLINE (no reply x{HEALTH_FAILS}) — "
                              f"tearing down, will re-arm", flush=True)
                        _teardown(h)
                        fails[h] = 0
                else:
                    fails[h] = 0
            else:
                if _arm(h, quiet=True):            # came back on the LAN
                    print(f"cam {cid(h)} RECOVERED — re-armed", flush=True)
                    fails[h] = 0


threading.Thread(target=_health, daemon=True).start()


# ---------------------------------------------------------------- tracking workers
def _begin_return(h: str) -> None:
    """Subject is gone: drift back to the home shot and wait there, still watching.

    The loop's driving is switched OFF for the trip. It must be: the head is
    last-command-wins, so the stop the loop emits every step while it has no subject
    would cancel the absolute move the instant it started. Detection keeps running with
    driving disabled, so the moment the subject reappears we can take back over.
    """
    lp = loops[h]
    lp.enabled = False
    returning[h] = True
    resume_hits[h] = 0
    notify_companion(h, "waiting")
    tp, tt, tz = home[h]
    if lp.override is not None:
        lp.override.suspend()      # the homing move is OURS — do not read it as the operator
    try:
        if tz is not None:
            lp.camera.recall_zoom(tz)
        lp.camera.recall_position(tp, tt, LOST_RETURN_SPEED)
    except Exception:
        pass
    threading.Thread(target=_unsuspend_on_arrival, args=(h, tp, tt), daemon=True).start()
    print(f"cam {cid(h)} -> subject lost {LOST_RETURN_S:.0f}s, drifting back to home shot",
          flush=True)


def _unsuspend_on_arrival(h: str, tp: float, tt: float) -> None:
    """Watch for the operator again the moment the homing move LANDS.

    Not when the subject returns — a camera that homed and is now sitting at its shot
    waiting could be waiting a long time, and the operator taking it in that window is
    routine. Resuming on arrival means we are only blind while the head is actually in
    motion under our own recall, which is the whole and only reason we stopped watching.
    """
    lp = loops.get(h)
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        if not returning.get(h) or lp is None or lp.override is None:
            return                              # subject came back: _resume_from_return has it
        try:
            p = lp.camera.query_position()
        except Exception:
            p = None
        if p is not None and abs(p[0] - tp) <= 0.004 and abs(p[1] - tt) <= 0.004:
            break
        time.sleep(0.25)
    if lp is not None and lp.override is not None and returning.get(h):
        lp.override.resume()
        print(f"cam {cid(h)} -> home; watching for the operator again", flush=True)


def _resume_from_return(h: str) -> None:
    lp = loops[h]
    if lp.override is not None:
        lp.override.resume()       # re-baseline: _last_pos is stale by the whole homing move
    lp._suspend()
    lp._last_step = None
    lp._last_seen = None
    lp.enabled = True                 # its drive commands now override the recall
    returning[h] = False
    lost_since[h] = None
    resume_hits[h] = 0
    notify_companion(h, "locked" if locked_on.get(h) else "tracking")
    print(f"cam {cid(h)} -> subject back, resuming", flush=True)


def _worker(h: str) -> None:
    while True:
        lp = loops.get(h)
        if lp is not None and cam_state.get(h) == "tracking":
            try:
                res = lp.run_once()
                last_result[h] = res
                if res.manual != auto_manual.get(h, False):
                    auto_manual[h] = res.manual
                    notify_companion(h, "manual" if res.manual else "tracking")
                    print(f"cam {cid(h)} -> "
                          + ("AUTO-MANUAL (uncommanded motion; paused)" if res.manual
                             else "tracking (manual released)"), flush=True)

                now = time.monotonic()
                if returning.get(h):
                    # Parked (or heading) home. Only come back for a subject the selector
                    # actually picked (res.detected), and only once it has held for a few
                    # frames — a single flickering detection is not someone walking back on.
                    if res.detected:
                        resume_hits[h] = resume_hits.get(h, 0) + 1
                        if resume_hits[h] >= RESUME_HITS:
                            _resume_from_return(h)
                    else:
                        resume_hits[h] = 0
                elif not res.manual:
                    if res.found:
                        lost_since[h] = None
                    else:
                        if lost_since.get(h) is None:
                            lost_since[h] = now
                        elif now - lost_since[h] >= LOST_RETURN_S:
                            _begin_return(h)
            except Exception:
                time.sleep(0.05)
        else:
            last_result[h] = None
            time.sleep(0.05)


for _h in HOSTS:
    threading.Thread(target=_worker, args=(_h,), daemon=True).start()


# ---------------------------------------------------------------- overview camera
# Cam 7 watches the whole stage from a fixed framing. The operator draws the stage on its
# picture in /stage; this worker finds people in that picture and marks each one as on
# or off the stage by where their feet are. Nothing here ever drives the head except the
# guard below, and that only ever puts it BACK where the zones were drawn.
stage_map = stagemod.StageMap.load(_load_json(STAGE_FILE))
overview_people: list = []     # [(Box, on_stage | None)] in full-frame pixels
overview_size = (1920, 1080)   # frame size those boxes are in
overview_moved = False         # True while the head is off the framing the zones fit
overview_fps = 0.0
overview_t = 0.0               # monotonic time of the newest overview detection
_stage_lock = threading.Lock()


def save_stage(m) -> None:
    try:
        with open(STAGE_FILE, "w") as f:
            json.dump(m.dump(), f, indent=2)
    except Exception as e:
        print(f"could not save stage zones: {e}", flush=True)


def _overview_pose():
    lp = loops.get(OVERVIEW_HOST)
    if lp is None:
        return None
    p, z = lp.camera.query_position(), lp.camera.query_zoom()
    return None if p is None or z is None else (p[0], p[1], z)


def _overview_worker() -> None:
    global overview_people, overview_size, overview_fps, overview_t
    from ptztrack.track.loop import _boost
    from ptztrack.detect.pose import PoseDetector
    # The POSE model, not the plain detector: at the back edge a person only counts if
    # their knees or ankles are visible, which is what tells a real person standing
    # against the LED wall from a picture of one on it (see stage.BACK_BAND).
    pose_det = PoseDetector(POSE_MODEL, min_score=0.35, imgsz=OVERVIEW_IMGSZ)
    period = 1.0 / OVERVIEW_HZ
    while True:
        t0 = time.monotonic()
        lp = loops.get(OVERVIEW_HOST)
        frame = lp.source.read() if lp is not None else None
        if frame is None:
            time.sleep(0.25)
            continue
        fh, fw = frame.shape[:2]
        with _stage_lock:
            m = stage_map
        # Detect only on the stage (plus the space above it): cropping is what makes a
        # person on a whole-stage wide shot big enough for the detector to find.
        x0, y0, x1, y1 = m.crop(fw, fh)
        try:
            crop = frame[y0:y1, x0:x1]
            found = pose_det.detect(_boost(crop) if lp.boost else crop)
        except Exception as e:
            print(f"overview detect error: {e}", flush=True)
            time.sleep(1.0)
            continue
        boxes = [Box(b.x + x0, b.y + y0, b.w, b.h, b.score,
                     tuple((k[0] + x0, k[1] + y0, k[2]) for k in b.keypoints)
                     if b.keypoints else None) for b in found]
        # Zones drawn at a framing the head is no longer at are wrong, so while it is off
        # its locked framing nobody is judged at all (None) rather than judged badly.
        if m.configured and not overview_moved:
            people = m.classify(boxes, fw, fh)
        else:
            people = [(b, None) for b in boxes]
        with _stage_lock:
            overview_people, overview_size = people, (fw, fh)
            overview_t = time.monotonic()
        dt = time.monotonic() - t0
        overview_fps = 0.8 * overview_fps + 0.2 * (1.0 / max(dt, period))
        if period - dt > 0:
            time.sleep(period - dt)


def _overview_guard() -> None:
    """Hold the overview at the framing its zones were drawn at.

    If the head is moved (someone on the RP150), flag it MOVED at once — the zones are
    wrong from that moment — and once it has been still for OVERVIEW_SETTLE_S, put it
    back. Waiting for it to settle means we never fight an operator mid-move.
    """
    global overview_moved
    last, still_since = None, None
    while True:
        time.sleep(1.0)
        with _stage_lock:
            pose = stage_map.pose
        if pose is None or OVERVIEW_HOST not in loops:
            overview_moved, last, still_since = False, None, None
            continue
        cur = _overview_pose()
        if cur is None:
            continue
        off = any(abs(c - p) > t for c, p, t in zip(cur, pose, OVERVIEW_POSE_TOL))
        if not off:
            if overview_moved:
                print("overview (cam 7) back on its locked framing", flush=True)
                set_state(OVERVIEW_HOST, "overview")
            overview_moved, last, still_since = False, cur, None
            continue
        if not overview_moved:
            overview_moved = True
            set_state(OVERVIEW_HOST, "moved")
            print("overview (cam 7) MOVED off its locked framing — stage zones "
                  "suspended until it is back", flush=True)
        moving = last is not None and any(abs(c - l) > t for c, l, t
                                          in zip(cur, last, OVERVIEW_POSE_TOL))
        last = cur
        if moving:
            still_since = None
            continue
        still_since = still_since or time.monotonic()
        if time.monotonic() - still_since >= OVERVIEW_SETTLE_S:
            print("overview (cam 7) still and off position — returning it", flush=True)
            cam = loops[OVERVIEW_HOST].camera
            try:
                cam.recall_zoom(pose[2])
                cam.recall_position(pose[0], pose[1], SHOT_SPEED)
            except Exception as e:
                print(f"overview return failed: {e}", flush=True)
            still_since = None
            time.sleep(4.0)


def relock_overview() -> str:
    """Accept wherever the overview is pointing now as its locked framing."""
    global overview_moved
    pose = _overview_pose()
    if pose is None:
        return "offline"
    with _stage_lock:
        stage_map.pose = pose
        save_stage(stage_map)
    overview_moved = False
    set_state(OVERVIEW_HOST, "overview")
    print(f"overview (cam 7) locked at pan {pose[0]:.3f} tilt {pose[1]:.3f} "
          f"zoom {pose[2]:.2f}", flush=True)
    return "locked"


def overview_overlay(width: int = 960):
    """Cam 7's picture with the stage zones and who is (not) on stage drawn on it."""
    import numpy as np
    lp = loops.get(OVERVIEW_HOST)
    frame = lp.source.read() if lp is not None else None
    if frame is None:
        return None
    fh, fw = frame.shape[:2]
    img = cv2.resize(frame, (width, int(width * fh / fw)))
    H, W = img.shape[:2]
    with _stage_lock:
        m, people, (pw, ph) = stage_map, list(overview_people), overview_size
    green, red, grey, amber = (70, 200, 70), (70, 70, 230), (150, 150, 150), (0, 170, 255)
    if m.zones:
        shade = img.copy()
        for z in m.zones:
            pts = np.array([[int(x * W), int(y * H)] for x, y in z.points], np.int32)
            cv2.fillPoly(shade, [pts], green if z.kind == stagemod.STAGE else red)
        img = cv2.addWeighted(shade, 0.16, img, 0.84, 0)
        for z in m.zones:
            pts = np.array([[int(x * W), int(y * H)] for x, y in z.points], np.int32)
            col = green if z.kind == stagemod.STAGE else red
            cv2.polylines(img, [pts], True, col, 1, cv2.LINE_AA)
            tx, ty = pts[:, 0].min() + 4, pts[:, 1].min() + 14
            cv2.putText(img, z.name.upper(), (int(tx), int(ty)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    sx, sy = W / pw, H / ph
    for b, on in people:
        col = amber if on is None else (green if on else grey)
        p0 = (int(b.x * sx), int(b.y * sy))
        p1 = (int((b.x + b.w) * sx), int((b.y + b.h) * sy))
        cv2.rectangle(img, p0, p1, col, 2 if on else 1)
        cv2.circle(img, (int(b.cx * sx), p1[1]), 3, col, -1, cv2.LINE_AA)
    n_on = sum(1 for _, on in people if on)
    if overview_moved:
        text, col = "MOVED - stage zones off until it is back on its framing", amber
    elif not m.configured:
        text, col = "NO STAGE DRAWN - press Edit Stage", amber
    else:
        text, col = f"OVERVIEW  on stage: {n_on}   ignored: {len(people) - n_on}", green
    cv2.rectangle(img, (0, 0), (W, 22), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- stage-linked PTZs
# A PTZ that is LINKED only follows people the overview has standing on the stage. Which
# PTZs are linked is the operator's choice (Stage button on each tile, or /stagelink/<id>),
# saved with each camera's calibration points in STAGE_LINKS_FILE.
stage_links = {h: stagelink.StageLink.load(_load_json(STAGE_LINKS_FILE).get(h))
               for h in PTZ_HOSTS}
stage_targets: dict = {}       # host -> last projected on-stage feet (pixels) or None


def save_stage_links() -> None:
    try:
        with open(STAGE_LINKS_FILE, "w") as f:
            json.dump({h: l.dump() for h, l in stage_links.items()}, f, indent=2)
    except Exception as e:
        print(f"could not save stage links: {e}", flush=True)


def _ptz_k(h: str, zoom):
    cal = floor_cal.get(h)
    if cal is None or not cal.curve or zoom is None:
        return None
    return floor.pixels_per_tilt(zoom, cal.curve)


def _stage_targets(h: str, fw: int, fh: int, pt, zoom):
    """Where the overview's on-stage people's feet are in this PTZ's picture.

    None when it cannot be judged — not linked, not calibrated, no scale, no position, or
    the overview's data is stale, moved or unconfigured. None fails OPEN (the PTZ tracks
    as it would unlinked), the same choice the floor guard makes: a guard that blinds a
    camera mid-show is worse than one that briefly lets the wall through.
    """
    link = stage_links.get(h)
    lp = loops.get(h)
    if link is None or not link.enabled or not link.calibrated or lp is None or pt is None:
        return None
    k = _ptz_k(h, zoom)
    if not k:
        return None
    with _stage_lock:
        people, (ow, oh), t = list(overview_people), overview_size, overview_t
        configured = stage_map.configured
    if overview_moved or not configured or time.monotonic() - t > STAGE_STALE_S:
        return None
    out = []
    for b, on in people:
        if not on:
            continue
        q = link.overview_to_pt(*stagemod.feet(b, ow, oh))
        if q is not None:
            out.append(stagelink.pt_to_pixel(q[0], q[1], fw, fh, pt[0], pt[1], k,
                                             lp.pan_dir))
    return out


def _make_stage_gate(h: str):
    def gate(boxes, fw, fh, pt, zoom):
        targets = _stage_targets(h, fw, fh, pt, zoom)
        stage_targets[h] = targets
        if targets is None:
            return boxes
        k = _ptz_k(h, zoom)
        min_x = stagelink.ANGLE_TOL * abs(k) / stagelink.DEG_PER_UNIT if k else 0.0
        return stagelink.gate(boxes, targets, fw, fh, min_x_px=min_x)
    return gate


def set_stage_link(h: str, on: bool | None = None) -> str:
    link = stage_links.get(h)
    if link is None:
        return "n/a"
    link.enabled = (not link.enabled) if on is None else on
    save_stage_links()
    push_stage_var(h)
    print(f"cam {cid(h)} stage link -> {'ON' if link.enabled else 'OFF'}", flush=True)
    return "on" if link.enabled else "off"


def push_stage_var(h: str) -> None:
    """Tell Companion whether this camera follows the overview, for its STAGE button."""
    link = stage_links.get(h)
    if link is not None:
        threading.Thread(target=set_var, args=(f"cam{cid(h)}_stage",
                                               "on" if link.enabled else "off"),
                         daemon=True).start()


def stage_link_status() -> dict:
    out = {}
    for h, link in stage_links.items():
        ho = link.holdout()
        has_scale = bool(floor_cal.get(h) and floor_cal[h].curve)
        live = stage_targets.get(h) is not None and cam_state.get(h) == "tracking"
        out[cid(h)] = {"enabled": link.enabled, "points": len(link.points),
                       "spots": len(link.spots()), "mode": link.mode,
                       "calibrated": link.calibrated, "scale": has_scale,
                       "error_deg": round(max(ho), 2) if ho else None,
                       "live": live}
    return out


def capture_stage_point() -> str:
    """Record one calibration point for every linked PTZ.

    Needs exactly ONE person on stage according to the overview, and each PTZ must see
    exactly one person with their feet in frame. Their overview feet and the direction of
    their feet from the PTZ become a matched pair. Walk them round the stage — corners
    and centre — and capture at each spot: 4+ points spread out gives a full fit.
    """
    with _stage_lock:
        people, (ow, oh), t = list(overview_people), overview_size, overview_t
    if time.monotonic() - t > STAGE_STALE_S or overview_moved:
        return "overview has no fresh data — is cam 7 up and on its locked framing?"
    on = [b for b, o in people if o]
    if len(on) != 1:
        return (f"need exactly ONE person on stage in the overview — it sees {len(on)}. "
                "Clear the stage except for the person walking the points.")
    u, v = stagemod.feet(on[0], ow, oh)
    report = []
    for h, link in stage_links.items():
        if not link.enabled:
            continue
        lp = loops.get(h)
        name = f"cam {CAM_LABELS.get(cid(h), cid(h))}"
        if lp is None:
            report.append(f"{name}: offline"); continue
        if cam_state.get(h) == "tracking" and last_result.get(h) is not None:
            frame, cands = last_result[h].frame, list(last_result[h].candidates)
        else:
            frame = lp.source.read()
            cands = lp.detector.detect(frame) if frame is not None else []
        if frame is None:
            report.append(f"{name}: no picture"); continue
        fh_, fw_ = frame.shape[:2]
        seen = [b for b in cands if b.y + b.h < 0.97 * fh_]
        if len(seen) != 1:
            report.append(f"{name}: sees {len(seen)} people with feet in frame "
                          "(needs exactly 1) — skipped"); continue
        pt, zoom = lp.camera.query_position(), lp.camera.query_zoom()
        k = _ptz_k(h, zoom)
        if pt is None or not k:
            report.append(f"{name}: " + ("no position" if pt is None
                                         else "needs scale calibration first")); continue
        b = seen[0]
        p, tl = stagelink.pixel_to_pt(b.cx, b.y + b.h, fw_, fh_, pt[0], pt[1], k,
                                      lp.pan_dir)
        link.points.append([[u, v], [p, tl]])
        try:
            link.refit()
        except Exception as e:
            link.points.pop()
            report.append(f"{name}: fit failed ({e}) — point dropped"); continue
        report.append(f"{name}: {_fit_summary(link)}")
    save_stage_links()
    msg = f"feet at ({u:.3f}, {v:.3f}) | " + (" | ".join(report) or "no PTZ is linked")
    print("stage point: " + msg, flush=True)
    return msg


def _fit_summary(link) -> str:
    n = len(link.spots())
    if not link.calibrated:
        return f"{n} spot(s) — need {stagelink.MIN_POINTS} different spots to start"
    if link.mode == "across":
        return (f"{n} spots, across-stage only — add spots at the FRONT and BACK "
                "edges to fit depth")
    ho = link.holdout()
    acc = f", accuracy ~{max(ho):.1f} deg (each spot predicted from the others)" if ho else \
          " — one more spot to measure accuracy"
    return f"{n} spots, full fit{acc}"


def clear_stage_points(h: str) -> str:
    link = stage_links.get(h)
    if link is None:
        return "n/a"
    link.points, link.h = [], None
    save_stage_links()
    return "cleared"


for _h in PTZ_HOSTS:              # cameras armed before this point get their gate now
    if _h in loops:
        loops[_h].stage_gate = _make_stage_gate(_h)

threading.Thread(target=_overview_worker, daemon=True).start()
threading.Thread(target=_overview_guard, daemon=True).start()


# ---------------------------------------------------------------- actions
def _home_one(h: str, gen: int) -> None:
    """Drive the head back to its home shot, unless the operator interrupts.

    ``gen`` is this move's token. Any press that takes the camera bumps ``home_gen[h]``,
    which makes every check below fail and unwinds this thread promptly. On cancellation we
    still send one stop: the head is mid-move at >=0.30 drive and whoever cancelled may be
    a beat away from its first command, and a 66ms hiccup in tracking is a far better
    outcome than a head that keeps moving because nobody owns it yet.
    """
    lp = loops.get(h)
    if lp is None:
        return
    cam = lp.camera
    tp, tt, tz = home[h]

    def cancelled() -> bool:
        return home_gen.get(h) != gen

    if tz is not None:
        try:
            cam.recall_zoom(tz)          # absolute — restores the shot's focal length
        except Exception:
            pass
    TOL = 0.006

    def spd(e):
        return 0.0 if abs(e) <= TOL else (-1 if e > 0 else 1) * max(0.30, min(0.55, abs(e) * 5))

    for _ in range(4):
        if cancelled():
            break
        dl = time.monotonic() + 6
        while time.monotonic() < dl:
            if cancelled():
                break
            p = cam.query_position()
            if p is None:
                time.sleep(0.1); continue
            ep, et = p[0] - tp, p[1] - tt
            if abs(ep) <= TOL and abs(et) <= TOL:
                break
            # Re-check immediately before driving: the press may have landed while we were
            # waiting on query_position(), and a drive sent after that is a command the
            # operator did not ask for.
            if cancelled():
                break
            cam.drive(PanTiltZoom(spd(ep), spd(et), 0.0)); time.sleep(0.1)
        cam.stop()
        if cancelled():
            break
        time.sleep(0.3)
        p = cam.query_position()
        if p and abs(p[0]-tp) <= TOL and abs(p[1]-tt) <= TOL:
            break
    cam.stop()
    if cancelled():
        # Whoever cancelled owns cam_state now — do not overwrite it with "idle".
        print(f"cam {cid(h)} homing interrupted — operator took the camera", flush=True)
        return
    set_state(h, "idle")
    print(f"cam {cid(h)} homed -> idle", flush=True)


def _reset_loop(h: str) -> None:
    lp = loops[h]
    lp._suspend()
    lp._last_step = None
    lp._last_seen = None
    lp.enabled = True
    lost_since[h] = None
    returning[h] = False
    resume_hits[h] = 0


def start_cam(h: str) -> str:
    if h not in loops:
        return "offline"
    with cam_lock[h]:
        # "homing" is accepted, not rejected: pressing TRACK during the return move is the
        # operator saying "never mind, follow again", and making them wait ~25s for a move
        # they no longer want is what made the button look broken.
        if cam_state[h] not in ("idle", "homing"):
            return cam_state[h]
        home_gen[h] = home_gen.get(h, 0) + 1      # disown any in-flight homing move
        _reset_loop(h)
        auto_manual[h] = False
        set_state(h, "tracking")
    print(f"cam {cid(h)} -> tracking", flush=True)
    return "tracking"


def stop_cam(h: str) -> str:
    if h not in loops:
        return "offline"
    with cam_lock[h]:
        if cam_state[h] not in ("tracking", "manual"):
            return cam_state[h]
        set_state(h, "homing")
        gen = home_gen[h] = home_gen.get(h, 0) + 1
    auto_cam(h)                                   # drop any operator lock
    time.sleep(0.2)
    loops[h].camera.stop()
    threading.Thread(target=_home_one, args=(h, gen), daemon=True).start()
    print(f"cam {cid(h)} -> homing", flush=True)
    return "homing"


def toggle_cam(h: str) -> str:
    if h not in loops:
        return "offline"
    return stop_cam(h) if cam_state[h] in ("tracking", "manual") else start_cam(h)


def take_cam(h: str) -> str:
    """Operator TAKE: hand the camera to the RP150 — no homing, no fight."""
    if h not in loops:
        return "offline"
    with cam_lock[h]:
        if cam_state[h] == "manual":
            _reset_loop(h)
            auto_manual[h] = False
            set_state(h, "tracking")
            print(f"cam {cid(h)} -> tracking (returned from operator)", flush=True)
            return "tracking"
        if cam_state[h] == "homing":
            # CLAIM during the return move is the operator reaching for the head — the
            # one moment they must never be told to wait. Cancel the move and hand it over.
            home_gen[h] = home_gen.get(h, 0) + 1
        set_state(h, "manual")
    time.sleep(0.2)
    loops[h].camera.stop()          # halt OUR motion, then stay silent
    print(f"cam {cid(h)} -> MANUAL (operator has the camera)", flush=True)
    return "manual"


# ---------------------------------------------------------------- learn a framing
_measure_pose = None    # built lazily; only used to read a reference shot


def _measure_framing(h: str):
    """Measure the shot this camera is currently holding, in body proportions.

    Returns EITHER a cropped-shot rule or a full-body rule, depending on what the shot
    actually is — because they are measured from different ends of the subject:

      * feet in frame  -> the shot is bounded below by the FLOOR: headroom + footroom.
      * body cropped   -> there is no footroom; the shot is bounded by WHERE ON THE BODY
                          the frame cuts, inferred from the shoulder ruler (the subject's
                          full height, even though most of them is out of frame).
    """
    global _measure_pose
    lp = loops.get(h)
    if lp is None:
        return None
    frame = lp.source.read()
    if frame is None:
        return None
    if _measure_pose is None:
        from ptztrack.detect.pose import PoseDetector
        _measure_pose = PoseDetector(POSE_MODEL, 0.4, imgsz=640)
    boxes = _measure_pose.detect(frame)
    if not boxes:
        return None
    fh = lp.source.height
    b = max(boxes, key=lambda x: x.area)
    span = framing.shoulder_span(b, fh)
    if not span:
        return None
    m = {"headroom": max(0.0, b.y / fh)}
    if framing.feet_visible(b):
        m["full"] = True
        m["footroom"] = max(0.0, (fh - (b.y + b.h)) / fh)
    else:
        body = (span * fh) / framing.SHOULDER_DEPTH   # full standing height, in pixels
        m["full"] = False
        m["cut"] = (fh - b.y) / body
    return m


def save_learned() -> None:
    try:
        with open(LEARNED_FILE, "w") as f:
            json.dump(learned, f, indent=2)
    except Exception as e:
        print(f"could not save learned framing: {e}", flush=True)


def learn_framing(h: str | list | None = None) -> str:
    """Copy the framing of a shot the operator has already dialled in, and adopt it.

    Frame a camera exactly as you want it, then press this. The shot is measured in BODY
    PROPORTIONS, so the same look transfers to any other subject at any distance — a tall
    person and a short one get framed the same way on THEIR body, not at the same pixel.

    One button, two rules, and the SHOT decides which: if the feet are in frame it teaches
    the full-body profiles (headroom + footroom); if the body is cropped it teaches COWBOY
    (headroom + cut). You don't tell it which kind of shot you framed — it can see.
    """
    hosts = (list(h) if isinstance(h, list) else [h] if h
             else [x for x in loops if x != OVERVIEW_HOST])
    full, cropped, refused = [], [], []
    for x in hosts:
        # ONLY learn from a shot a HUMAN framed. This is the whole ballgame.
        #
        # A camera that is TRACKING is showing its own output, and its own output is not
        # its target: the zoom dead-zone means it settles a little looser than it aimed
        # for (measured live: cut 0.546 against a target of 0.512). Learn from that and the
        # residual BECOMES the target. Press it again and it ratchets again. That is a
        # positive feedback loop, and it ran: footroom went 0.05 -> 0.129 -> 0.197 and the
        # cowboy cut went navel -> hips -> mid-thigh, looser every single press, until the
        # shots had the very footroom the operator had complained about in the first place.
        #
        # So: the camera must be in the operator's hands (TAKE -> manual) or parked on a
        # shot he set (idle). If the tracker is driving, it has nothing to teach us.
        st = cam_state.get(x)
        if st not in ("manual", "idle"):
            refused.append(f"{cid(x)}:{st or 'offline'}")
            continue
        m = _measure_framing(x)
        if not m or m["headroom"] >= 0.35:
            continue                       # subject stranded at the bottom: teaches nothing
        if m["full"]:
            # A subject sitting on the very bottom edge has no footroom to teach, and one
            # floating with half the frame beneath them is not a shot anyone framed.
            if 0.0 <= m["footroom"] <= 0.30:
                full.append(m)
        elif 0.25 <= m["cut"] <= 0.80:
            cropped.append(m)
    if not full and not cropped:
        if refused:
            return ("nothing to learn from — a tracking camera only shows its own framing. "
                    f"TAKE a camera, frame the shot you want, then press LEARN. "
                    f"(skipped: {' '.join(refused)})")
        return "no usable reference shot (need a camera holding a framed-up subject)"

    out = []
    if full:
        hr = round(sum(s["headroom"] for s in full) / len(full), 3)
        fr = round(sum(s["footroom"] for s in full) / len(full), 3)
        learned["full"] = {"headroom": hr, "footroom": fr}
        extra = PROFILES["CROWD"]["footroom"] - PROFILES["GROUP"]["footroom"]
        for name in ("SOLO", "GROUP", "CROWD"):
            PROFILES[name]["headroom"] = hr
            # CROWD keeps its extra floor: it is width-limited, and holding a wide ensemble
            # to a lone presenter's footroom would shave its side margins to nothing.
            PROFILES[name]["footroom"] = fr + (extra if name == "CROWD" else 0.0)
        for x in loops:
            if cam_mode.get(x) in ("SOLO", "GROUP", "CROWD"):
                set_mode(x, cam_mode[x])
        out.append(f"full-body: head@{hr:.3f} feet@{1 - fr:.3f} "
                   f"(fills {1 - hr - fr:.2f}) from {len(full)} shot(s)")
    if cropped:
        hr = round(sum(s["headroom"] for s in cropped) / len(cropped), 3)
        cut = round(sum(s["cut"] for s in cropped) / len(cropped), 3)
        learned["cowboy"] = {"headroom": hr, "cut": cut}
        PROFILES["COWBOY"]["headroom"] = hr
        PROFILES["COWBOY"]["cut"] = cut
        for x in loops:
            if cam_mode.get(x) == "COWBOY":
                set_mode(x, "COWBOY")
        out.append(f"cowboy: head@{hr:.3f} cut@{cut:.3f} ({_cut_name(cut)}) "
                   f"from {len(cropped)} shot(s)")
    save_learned()
    msg = " | ".join(out)
    set_var("framing", msg[:60])
    print(f"LEARNED framing -> {msg}", flush=True)
    return "learned " + msg


def _cut_name(cut: float) -> str:
    return ("chest" if cut < 0.36 else "navel" if cut < 0.47 else
            "hips" if cut < 0.58 else "mid-thigh" if cut < 0.68 else "knees")


# ---------------------------------------------------------------- stored shots
def save_shots() -> None:
    try:
        with open(SHOTS_FILE, "w") as f:
            json.dump(shots, f, indent=2)
    except Exception as e:
        print(f"could not save shots: {e}", flush=True)


def push_shot_vars(h: str) -> None:
    """Tell Companion which shot this camera is on, so the button can say so."""
    i = shot_idx.get(h)
    name = SHOT_NAMES[i] if i is not None and shots[h][i] else "-"
    num = str(i + 1) if i is not None and shots[h][i] else "-"
    for var, val in ((f"cam{cid(h)}_shot", name), (f"cam{cid(h)}_shotnum", num)):
        threading.Thread(
            target=lambda v=var, x=val: set_var(v, x), daemon=True).start()


def setshot_cam(h: str, n: int) -> str:
    """Store the camera's current SHOT (pan, tilt, zoom) in slot n (1-3)."""
    if h not in loops:
        return "offline"
    if not 1 <= n <= len(SHOT_NAMES):
        return "bad slot"
    cam = loops[h].camera
    pos, zoom = cam.query_position(), cam.query_zoom()
    if pos is None:
        return "error"
    shots[h][n - 1] = [pos[0], pos[1], zoom]
    shot_idx[h] = n - 1
    save_shots()
    push_shot_vars(h)
    print(f"cam {cid(h)} shot {n} ({SHOT_NAMES[n-1]}) set -> "
          f"pan={pos[0]:.3f} tilt={pos[1]:.3f} zoom={zoom:.3f}", flush=True)
    return f"{SHOT_NAMES[n-1]} stored"


def _recall_shot(h: str, i: int) -> None:
    """Move to stored shot i — absolute pan/tilt + absolute zoom, precise and smooth."""
    cam = loops[h].camera
    pan, tilt, zoom = shots[h][i]
    set_state(h, "homing")
    try:
        if zoom is not None:
            cam.recall_zoom(zoom)
        cam.recall_position(pan, tilt, SHOT_SPEED)
        # Absolute moves stop themselves at the target. Do NOT send stop() here: a stop
        # carries a zoom-stop (Z50), which cuts the zoom recall short. Pan/tilt usually
        # arrive first (often instantly, if only the zoom changed), so stopping on their
        # arrival would freeze the lens mid-travel — which is exactly what it did.
        # Wait for BOTH axes to land.
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            p = cam.query_position()
            pt_ok = p is not None and abs(p[0] - pan) <= 0.004 and abs(p[1] - tilt) <= 0.004
            if zoom is None:
                z_ok = True
            else:
                z = cam.query_zoom()
                z_ok = z is not None and abs(z - zoom) <= 0.01
            if pt_ok and z_ok:
                break
            time.sleep(0.15)
    except Exception as e:
        print(f"cam {cid(h)} shot recall error: {e}", flush=True)
    finally:
        set_state(h, "idle")
        push_shot_vars(h)
    print(f"cam {cid(h)} -> shot {i+1} ({SHOT_NAMES[i]})", flush=True)


def shot_cam(h: str, n: int | None = None) -> str:
    """Recall shot n, or with no n CYCLE to the next stored shot.

    One button per camera: press it and it steps WIDE -> MED -> TIGHT -> WIDE. Tracking
    is released first — a stored shot is a framing decision, and leaving the tracker
    driving would just fight the move.
    """
    if h not in loops:
        return "offline"
    have = [i for i, s in enumerate(shots[h]) if s]
    if not have:
        return "no shots stored"

    if n is None:                                   # cycle to the next stored shot
        cur = shot_idx.get(h)
        nxt = have[0] if cur is None else next(
            (i for i in have if i > cur), have[0])  # wrap around
    else:
        if not 1 <= n <= len(SHOT_NAMES) or not shots[h][n - 1]:
            return "shot not set"
        nxt = n - 1

    if cam_state[h] in ("tracking", "manual"):      # let go before moving
        auto_cam(h)
        set_state(h, "idle")
        time.sleep(0.2)
        loops[h].camera.stop()
    shot_idx[h] = nxt
    threading.Thread(target=_recall_shot, args=(h, nxt), daemon=True).start()
    return SHOT_NAMES[nxt]


def sethome_cam(h: str) -> str:
    """Store the current SHOT — pan, tilt and zoom — as home, and re-anchor the limits."""
    if h not in loops:
        return "offline"
    cam = loops[h].camera
    pos = cam.query_position()
    if pos is None:
        return "error"
    zoom = cam.query_zoom()
    home[h] = (pos[0], pos[1], zoom)
    home_set_at[h] = time.time()
    save_homes()
    push_home_var(h, flash=True)
    apply_limits(h)                 # limits are relative to home, so they move with it
    z = f"{zoom:.3f}" if zoom is not None else "n/a"
    print(f"cam {cid(h)} home set -> pan={pos[0]:.3f} tilt={pos[1]:.3f} zoom={z}", flush=True)
    return f"home={pos[0]:.3f},{pos[1]:.3f},z={z}"


def calibrate_scale(h: str) -> str:
    """Measure pixels-per-tilt across the zoom range for this camera.

    Moves the camera: it nudges tilt at several zoom levels and puts it back each time,
    so do NOT run this on a camera that is on air. Takes roughly a minute. Levels with
    nothing to correlate (a plain drape fills the frame) are skipped rather than guessed,
    so a partial curve is a normal result.
    """
    lp = loops.get(h)
    if lp is None:
        return "offline"
    if cam_state.get(h) == "tracking":
        return "busy — stop tracking first"

    cam = lp.camera
    with cam_lock[h]:
        prev_zoom = cam.query_zoom()
        curve = floorcal.sweep(
            capture=lp.source.read,
            read_tilt=lambda: (cam.query_position() or (None, None))[1],
            goto_tilt=lambda t: cam.recall_position(
                (cam.query_position() or (0.0, 0.0))[0], t, SHOT_SPEED),
            read_zoom=cam.query_zoom,
            goto_zoom=cam.recall_zoom,
            log=lambda m: print(f"cam {cid(h)} calibrate: {m}", flush=True),
        )
        if prev_zoom is not None:
            cam.recall_zoom(prev_zoom)

    if not curve:
        return "failed — nothing measurable (no texture in frame?)"
    existing = floor_cal.get(h) or floor.FloorCal()
    floor_cal[h] = floor.FloorCal(curve=curve, floor_tilt=existing.floor_tilt,
                                  margin=existing.margin)
    lp.floor_cal = floor_cal[h]
    save_floor_cals()
    print(f"cam {cid(h)} scale calibrated: {len(curve)} points", flush=True)
    return f"scale={len(curve)} points" + ("" if existing.floor_tilt is not None
                                           else " — now set the floor")


def calibrate_floor(h: str) -> str:
    """Record the stage floor from a subject standing at the BACK of the stage.

    Their feet are the highest anything standing on the floor can appear, so everything
    above becomes 'not on the floor' — which is what rejects the LED wall. Needs the
    scale curve first, and needs someone actually detected in frame.
    """
    lp = loops.get(h)
    if lp is None:
        return "offline"
    cal = floor_cal.get(h)
    if cal is None or not cal.curve:
        return "run scale calibration first"

    started = cam_state.get(h) == "idle"
    if started:
        start_cam(h)                       # an idle loop is not detecting anything yet
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            r = last_result.get(h)
            if r is not None and r.candidates:
                break
            time.sleep(0.05)

    res = last_result.get(h)
    cands = list(res.candidates) if res is not None else []
    # Whatever happens next, put the camera back as we found it. Calibration is a setup
    # action; leaving a camera tracking because a measurement failed is how a head ends
    # up quietly driving itself somewhere during a rehearsal.
    if started:
        stop_cam(h)
    if not cands:
        return "no subject detected — stand someone at the back of the stage"
    # Lowest feet in frame = the subject standing furthest downstage would be wrong here;
    # we want whoever is highest, i.e. furthest BACK, as the limit.
    subject = min(cands, key=lambda b: b.y + b.h)
    pos, zoom = lp.camera.query_position(), lp.camera.query_zoom()
    if pos is None or zoom is None:
        return "no position telemetry"

    ft = floor.calibrate_floor_from(subject, lp.source.height, pos[1], zoom, cal.curve)
    if ft is None:
        return "could not place the floor at this zoom"
    floor_cal[h] = floor.FloorCal(curve=cal.curve, floor_tilt=ft, margin=cal.margin)
    lp.floor_cal = floor_cal[h]
    save_floor_cals()
    print(f"cam {cid(h)} floor set -> tilt={ft:.4f} "
          f"(from feet at y={subject.y + subject.h:.0f})", flush=True)
    return f"floor={ft:.4f}"


def follow_cam(h: str, x: float, y: float) -> str:
    """FOLLOW THAT PERSON: lock onto the subject nearest the clicked point.

    No selection heuristic can know which of three people on a stage the operator wants.
    Clicking says so directly: we pick the detection under the click and switch to
    ``locked`` mode, which then tracks *that* box across frames by overlap.
    """
    if h not in loops:
        return "offline"
    lp = loops[h]
    # Clicking a person on an IDLE camera should just work — but an idle loop isn't
    # detecting, so there is nothing to click on yet. Start it and give detection a
    # moment to produce candidates, then lock whoever was clicked.
    if cam_state[h] == "idle":
        start_cam(h)
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            r = last_result.get(h)
            if r is not None and r.candidates:
                break
            time.sleep(0.05)

    res = last_result.get(h)
    cands = list(res.candidates) if res is not None else []
    if not cands:
        return "no subjects detected"
    fw, fh = lp.source.width, lp.source.height
    px, py = x * fw, y * fh

    def dist(b):
        inside = (b.x <= px <= b.x + b.w) and (b.y <= py <= b.y + b.h)
        d = ((b.cx - px) ** 2 + (b.cy - py) ** 2) ** 0.5
        return (0 if inside else 1, d)          # prefer a box you actually clicked in

    pick = min(cands, key=dist)
    with cam_lock[h]:
        lp.lock_on(pick)          # re-id: captures their appearance on the next frame
        locked_on[h] = True
        # Frame them as an individual, not at the ensemble's size. A lone person held at
        # CROWD's target_size (0.75 of frame) is a punishingly tight shot with no room for
        # error — exactly how heads end up cropped.
        if not lp.cowboy:          # COWBOY already frames a single subject correctly
            apply_framing(lp, PROFILES["SOLO"])
        if cam_state[h] == "idle":
            _reset_loop(h)
            lp._locked = pick
            lp.target_mode = "locked"
            set_state(h, "tracking")
    print(f"cam {cid(h)} -> FOLLOW picked subject at "
          f"({pick.cx:.0f},{pick.cy:.0f}) of {len(cands)}", flush=True)
    return "locked"


def auto_cam(h: str) -> str:
    """Release an operator lock: back to this camera's automatic framing."""
    if h not in loops:
        return "offline"
    lp = loops[h]
    lp.release_lock()
    apply_profile(h, lp, PROFILES[cam_mode.get(h, DEFAULT_PROFILE)])
    if locked_on.get(h):
        print(f"cam {cid(h)} -> AUTO (lock released)", flush=True)
    locked_on[h] = False
    return "auto"


# ---------------------------------------------------------------- dashboard
DASH_HTML = """<!doctype html><meta charset=utf-8><title>PTZ Tracker — Multiview</title>
<style>
 html,body{height:100%}
 body{margin:0;background:#111;color:#eee;font:14px system-ui,sans-serif;
      display:flex;flex-direction:column;overflow:hidden}
 h1{font-size:13px;margin:0;padding:5px 10px;font-weight:600;flex:0 0 auto}
 h1 span{color:#777;font-weight:400}
 /* Multiview that FILLS the window. The grid takes all height the header leaves
    (flex:1 + min-height:0, which is what actually lets a grid shrink inside a flex column)
    and splits it equally between rows, so tiles grow with the window instead of sitting at
    a fixed 420px. Seven cameras land as 4 + 3; it becomes a true 4x4 at 16.
    The column count is capped at four but drops to the camera count below that, which is
    what makes a two-camera show usable: at a fixed four columns two tiles were squeezed
    into a quarter of the width each and object-fit:contain shrank the frame to match,
    wasting half the window on empty cells. The token below is substituted when the page
    is served, alongside the camera-id and label tokens. */
 .grid{flex:1 1 auto;min-height:0;display:grid;
       grid-template-columns:repeat(GRIDCOLS,1fr);grid-auto-rows:1fr;
       gap:5px;padding:0 5px 5px}
 .tile{background:#000;border:1px solid #333;border-radius:6px;overflow:hidden;
       display:flex;flex-direction:column;min-height:0}
 /* contain, never cover: a multiview must not crop the frame the operator is judging.
    The letterbox bars this creates are why follow() can no longer treat the element rect
    as the video rect — see the note there. */
 .tile img{flex:1 1 auto;min-height:0;width:100%;height:100%;object-fit:contain;
           display:block;background:#000;cursor:crosshair}
 .bar{flex:0 0 auto;display:flex;align-items:center;gap:6px;padding:4px 8px;background:#1a1a1a}
 .name{font-weight:600}
 /* keep the IP visible but quiet: the operator works in camera numbers, but every
    diagnostic (logs, URLs, stored shots) is keyed by octet, so hiding it entirely
    makes "cam 3 is offline" impossible to act on. */
 .ip{font-size:12px;color:#bbb;font-family:ui-monospace,Menlo,monospace}
 .badge{font-size:11px;padding:2px 8px;border-radius:99px;text-transform:uppercase;letter-spacing:.04em}
 .home{font-size:11px;color:#8c8}.home.unset{color:#e0a030}
 .idle{background:#333;color:#aaa}.tracking{background:#0a7f3f;color:#fff}
 .homing{background:#8a5a00;color:#fff}.manual{background:#1e5fa8;color:#fff}
 .locked{background:#7d3fbf;color:#fff}.offline{background:#8a1f1f;color:#fff}
 .waiting{background:#4a4a2a;color:#e8e0a0}
 .overview{background:#1d5e66;color:#fff}.moved{background:#b5651d;color:#fff}
 .stg.on{background:#0a7f3f;border-color:#0a7f3f;color:#fff}
 .stg.warn{background:#8a5a00;border-color:#8a5a00;color:#fff}
 .sp{flex:1}
 button{background:#2a2a2a;color:#eee;border:1px solid #444;border-radius:5px;
        padding:3px 7px;cursor:pointer;font-size:11px;white-space:nowrap}
 button:hover{background:#383838}
</style>
<h1>PTZ Tracker — live multiview
  <span>· click a person in any tile to FOLLOW them · AUTO returns to group framing</span></h1>
<div class=grid id=g></div>
<script>
const cams = CAMS;
const labels = LABELS;          // octet -> operator's camera number
const ips = CAM_IPS;            // octet -> full camera IP, shown on every tile
const overviewId = OVERVIEW_ID; // the fixed wide camera: it is never driven from here
const g = document.getElementById('g');
// Browsers cap concurrent HTTP/1.1 connections at ~6 PER ORIGIN, and an MJPEG <img> holds
// one open FOREVER. At six cameras that ceiling is hit exactly and the last tile never gets
// a connection — it just stays blank, which looks like a dead camera. "localhost" and
// "127.0.0.1" are distinct origins to the browser but the same server here, so alternating
// between them doubles the budget to 12: enough for eight tiles plus the status polling.
const PV_PORT  = location.port || '8765';
const PV_HOSTS = ['127.0.0.1', 'localhost'];
function previewUrl(c){
  const h = PV_HOSTS[Math.max(0, cams.indexOf(c)) % PV_HOSTS.length];
  return `http://${h}:${PV_PORT}/preview/${c}?t=${Date.now()}`;
}
for (const c of cams) {
  if (c === overviewId) {
    g.insertAdjacentHTML('beforeend', `
   <div class=tile>
     <img src="${previewUrl(c)}" id="img${c}" title="overview: draw the stage in Edit Stage">
     <div class=bar>
       <span class=name>CAM ${labels[c] || c}</span><span class=ip>${ips[c] || c}</span>
       <span class="badge overview" id="s${c}">overview</span>
       <span class=sp></span>
       <button onclick="window.open('/stage','stage')">Edit Stage</button>
       <button onclick="fetch('/stagecal/capture').then(r=>r.text()).then(alert)"
               title="one person on stage: record a calibration point for every Stage-linked camera">Capture Point</button>
       <button onclick="if(confirm('Lock the overview at its CURRENT framing? Stage zones drawn at the old framing will be wrong until you redraw them.')) fetch('/overview/relock')">Lock Here</button>
     </div>
   </div>`);
    continue;
  }
  g.insertAdjacentHTML('beforeend', `
   <div class=tile>
     <img src="${previewUrl(c)}" id="img${c}" title="click a person to follow them"
          onclick="follow(event, '${c}')">
     <div class=bar>
       <span class=name>CAM ${labels[c] || c}</span><span class=ip>${ips[c] || c}</span>
       <span class="badge idle" id="s${c}">idle</span>
       <span class=home id="h${c}" title="saved home (pan / tilt / zoom)">home …</span>
       <span class=sp></span>
       <button onclick="fetch('/stagelink/${c}').then(pollLinks)" id="st${c}" class=stg
               title="follow only people the overview (cam 7) has on the stage">Stage: …</button>
       <button onclick="fetch('/toggle/${c}')">Track / Stop</button>
       <button onclick="fetch('/shot/${c}')" title="cycle WIDE -> MED -> TIGHT">Shot ▸</button>
       <button onclick="fetch('/mode/${c}')" id="m${c}"
               title="cycle framing: SOLO -> GROUP -> CROWD -> COWBOY">GROUP ▸</button>
       <button onclick="if(confirm('Frame this camera exactly how you want it, then OK: its framing becomes the rule for every subject.')) fetch('/learnframing/${c}').then(r=>r.text()).then(alert)"
               title="copy this shot's framing and use it for other subjects">Learn Framing</button>
       <button onclick="fetch('/auto/${c}')">Auto</button>
       <button onclick="fetch('/take/${c}')">TAKE</button>
       <button onclick="if(confirm('Set CAM ${c} home to its current shot?'))
                        fetch('/sethome/${c}')">Set Home</button>
       <button onclick="setShot('${c}')">Set Shot</button>
     </div>
   </div>`);
}
function setShot(c){
  const n = prompt('Store current framing as which shot?  1=WIDE  2=MED  3=TIGHT');
  if (n) fetch('/setshot/' + c + '/' + n);
}
function follow(ev, c){
  const img = ev.target;
  const r = img.getBoundingClientRect();
  // The tile is now window-sized, so object-fit:contain letterboxes the 16:9 frame inside
  // it and the ELEMENT rect is no longer the VIDEO rect. Using the element rect would
  // offset and rescale every click — the tracker would lock onto whoever happens to be at
  // the wrong coordinates, silently. Recover the real video rect from the natural size.
  const nw = img.naturalWidth, nh = img.naturalHeight;
  if (!nw || !nh) return;                       // stream not up yet; nothing to aim at
  const s = Math.min(r.width / nw, r.height / nh);
  const vw = nw * s, vh = nh * s;
  const x = (ev.clientX - (r.left + (r.width  - vw) / 2)) / vw;
  const y = (ev.clientY - (r.top  + (r.height - vh) / 2)) / vh;
  if (x < 0 || x > 1 || y < 0 || y > 1) return; // clicked a letterbox bar, not the picture
  fetch(`/follow/${c}?x=${x.toFixed(4)}&y=${y.toFixed(4)}`);
}
function reload(c){
  const img = document.getElementById('img'+c);
  if (img) img.src = previewUrl(c);   // same origin-spreading as the initial load
}
// An MJPEG <img> does not reconnect on its own: if the server restarts, the stream just
// freezes and the tile shows a dead frame forever. Watch for the server going away and
// re-open every stream when it comes back.
for (const c of cams) {
  const img = document.getElementById('img'+c);
  if (img) img.onerror = () => setTimeout(() => reload(c), 2000);
}
// Stage link per PTZ: OFF, ON (calibrated, n points) or ON but not ready yet.
async function pollLinks(){
  try{
    const d = await (await fetch('/stagelink')).json();
    for (const [id, v] of Object.entries(d)) {
      const b = document.getElementById('st'+id);
      if (!b) continue;
      if (!v.enabled) { b.textContent = 'Stage: OFF'; b.className = 'stg'; b.title = 'click to follow only people cam 7 has on stage'; continue; }
      const ready = v.calibrated && v.scale;
      b.textContent = !v.scale ? 'Stage: ON · needs scale cal' :
                      !ready ? `Stage: ON · ${v.spots}/3 spots` :
                      v.mode === 'across' ? `Stage: ON · ${v.spots} spots (across only)` :
                      `Stage: ON · ${v.spots} spots`;
      b.className = 'stg ' + (ready ? 'on' : 'warn');
      b.title = !ready ? 'linked, but not used until calibrated — it tracks as normal meanwhile'
              : v.mode === 'across' ? 'calibrated across the stage only — capture spots at the front and back edges to fit depth'
              : `full fit from ${v.spots} spots` + (v.error_deg != null ? `, accuracy ~${v.error_deg}°` : '');
    }
  }catch(e){}
}
let down = false;
async function poll(){
  try{
    const t = await (await fetch('/status')).text();
    if (down) { down = false; cams.forEach(reload); }
    // The tile list is baked into this page when it is served. Adding a camera to HOSTS and
    // restarting therefore leaves any OPEN dashboard permanently one tile short — which
    // looks exactly like "the new camera isn't showing up" when the rig is in fact fine.
    // If the server reports an id this page has no tile for, re-render by reloading once.
    const ids = t.trim().split('\\n').map(l => l.split(':')[0]).filter(Boolean);
    if (ids.some(id => !cams.includes(id))) { location.reload(); return; }
    for (const line of t.trim().split('\\n')) {
      const [id, st] = line.split(':');
      const el = document.getElementById('s'+id);
      if (el) { el.textContent = st; el.className = 'badge ' + st; }
    }
    // Saved home per camera. NOT SET means the camera is on the position it happened to
    // have at startup — STOP will return there, and the travel limits hang off it.
    const hm = await (await fetch('/homes')).json();
    for (const [id, v] of Object.entries(hm)) {
      const el = document.getElementById('h'+id);
      if (!el) continue;
      if (v.set) {
        el.textContent = 'HOME ' + v.label;
        el.className = 'home';
        el.title = `home set ${new Date(v.set*1000).toLocaleTimeString()} — pan `
                 + `${v.pan.toFixed(3)} tilt ${v.tilt.toFixed(3)} zoom `
                 + (v.zoom == null ? 'n/a' : v.zoom.toFixed(2));
      } else {
        el.textContent = 'HOME NOT SET';
        el.className = 'home unset';
        el.title = 'no home saved — STOP returns to where this camera was at startup';
      }
    }
    const m = await (await fetch('/modes')).text();
    for (const line of m.trim().split('\\n')) {
      const [id, md] = line.split(':');
      const b = document.getElementById('m'+id);
      if (b) b.textContent = md + ' ▸';
    }
    await pollLinks();
  }catch(e){ down = true; }
  setTimeout(poll, 1000);
}
poll();
</script>
"""


def _host_list(arg: str):
    """A comma-separated camera list ("12,14") -> hosts, for deck buttons that act on a
    GROUP of cameras rather than on every camera. The overview is dropped from it, the
    same as it is from "all". None if any id is unknown, so a typo is a 404, not a
    silent partial press."""
    hs = [ID_TO_HOST.get(a.strip()) for a in arg.split(",") if a.strip()]
    if not hs or any(h is None for h in hs):
        return None
    return [h for h in dict.fromkeys(hs) if h != OVERVIEW_HOST]


OVERVIEW_REFUSED = {"follow", "mode", "learnframing", "shot", "setshot", "calscale",
                    "calfloor", "start", "stop", "toggle", "sethome", "take", "auto"}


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
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        period = 1.0 / PREVIEW_FPS
        try:
            while True:
                t0 = time.monotonic()
                lp = loops.get(h)
                img = None
                if h == OVERVIEW_HOST:
                    img = overview_overlay()
                elif lp is not None:
                    res = last_result.get(h)
                    if res is not None and res.frame is not None:
                        # Show where the floor guard's line sits, so what it rejects is
                        # visible rather than mysterious.
                        _pt = lp._real_pt
                        fy = floor.floor_line_y(
                            res.frame.shape[0], _pt[1] if _pt else None,
                            lp._real_zoom, lp.floor_cal)
                        img = draw_overlay(res.frame, res, None, 0.0, lp.roi,
                                           floor_y=fy)
                        # Where the overview says on-stage people's feet are: the gate
                        # only lets through a detection standing on one of these.
                        for tx, ty in (stage_targets.get(h) or []):
                            x_, y_ = int(tx), int(min(ty, img.shape[0] - 6))
                            cv2.drawMarker(img, (x_, y_), (0, 170, 255),
                                           cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)
                    else:
                        img = lp.source.read()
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
            pass

    def _route(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        parts = parsed.path.strip("/").split("/")
        q = urllib.parse.parse_qs(parsed.query)
        cmd = parts[0] if parts else ""
        arg = parts[1] if len(parts) > 1 else None

        if cmd in ("", "dashboard"):
            ids = json.dumps([cid(h) for h in HOSTS])
            labels = json.dumps({cid(h): CAM_LABELS.get(cid(h), cid(h)) for h in HOSTS})
            ips = json.dumps({cid(h): h for h in HOSTS})
            cols = str(min(len(HOSTS), 4) or 1)
            return self._ok(DASH_HTML.replace("GRIDCOLS", cols)
                                     .replace("CAMS", ids).replace("LABELS", labels)
                                     .replace("CAM_IPS", ips)
                                     .replace("OVERVIEW_ID", json.dumps(cid(OVERVIEW_HOST))),
                            "text/html; charset=utf-8")

        if cmd == "preview":
            h = ID_TO_HOST.get(arg or "")
            return self._mjpeg(h) if h else self._not_found()

        if cmd == "snapshot":           # one raw full-resolution frame, no overlay
            h = ID_TO_HOST.get(arg or "")
            lp = loops.get(h) if h else None
            frame = lp.source.read() if lp is not None else None
            if frame is None:
                return self._not_found()
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            b = buf.tobytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return

        if cmd == "stage":
            if arg is None:
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "stage_editor.html")
                with open(path, encoding="utf-8") as f:
                    page = f.read()
                return self._ok(page.replace("OVERVIEW_ID",
                                             json.dumps(cid(OVERVIEW_HOST))),
                                "text/html; charset=utf-8")
            if arg == "zones" and self.command == "POST":
                global stage_map, overview_moved
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    new = stagemod.StageMap.load(json.loads(self.rfile.read(n) or b"{}"))
                except Exception as e:
                    return self._ok(json.dumps({"ok": False, "error": str(e)}),
                                    "application/json")
                # The zones were drawn on the picture as it is NOW, so now is the framing
                # they are true for — lock the overview here.
                pose = _overview_pose()
                with _stage_lock:
                    new.pose = pose or stage_map.pose
                    stage_map = new
                    save_stage(stage_map)
                overview_moved = False
                if pose is not None:
                    set_state(OVERVIEW_HOST, "overview")
                print(f"stage zones saved: {len(new.zones)} zone(s); overview locked at "
                      f"{new.pose}", flush=True)
                return self._ok(json.dumps({"ok": True, "zones": len(new.zones),
                                            "locked": new.pose is not None}),
                                "application/json")
            if arg == "zones":
                with _stage_lock:
                    d = stage_map.dump()
                d["moved"] = overview_moved
                return self._ok(json.dumps(d), "application/json")
            if arg == "people":
                with _stage_lock:
                    people, (fw, fh) = list(overview_people), overview_size
                out = [{"box": [b.x / fw, b.y / fh, b.w / fw, b.h / fh],
                        "feet": list(stagemod.feet(b, fw, fh)), "on_stage": on,
                        "legs": stagemod.has_legs(b),
                        "score": round(b.score, 2)} for b, on in people]
                return self._ok(json.dumps({"people": out, "moved": overview_moved,
                                            "fps": round(overview_fps, 1)}),
                                "application/json")
            return self._not_found()

        if cmd == "overview" and arg == "relock":
            return self._ok(relock_overview())

        # Which PTZs follow the overview's stage: /stagelink (status), /stagelink/<id>
        # (toggle) or /stagelink/<id>/on|off — the last form is what a deck button wants.
        if cmd == "stagelink":
            if arg is None:
                return self._ok(json.dumps(stage_link_status()), "application/json")
            h = ID_TO_HOST.get(arg)
            if h not in stage_links:
                return self._not_found()
            want = parts[2] if len(parts) > 2 else None
            on = {"on": True, "off": False}.get(want) if want else None
            if want and on is None:
                return self._not_found()
            return self._ok(f"{arg}:{set_stage_link(h, on)}")

        if cmd == "stagecal":
            if arg == "capture":
                return self._ok(capture_stage_point())
            h = ID_TO_HOST.get(arg or "")
            if h in stage_links and len(parts) > 2 and parts[2] == "clear":
                return self._ok(f"{arg}:{clear_stage_points(h)}")
            return self._not_found()

        if cmd == "homes":
            out = {}
            for h in HOSTS:
                p = home.get(h)
                out[cid(h)] = {"set": home_set_at.get(h), "label": home_label(h),
                               "pan": p[0] if p else None, "tilt": p[1] if p else None,
                               "zoom": p[2] if p else None}
            return self._ok(json.dumps(out), "application/json")

        if cmd == "modes":
            return self._ok("\n".join(f"{cid(h)}:{cam_mode.get(h, DEFAULT_PROFILE)}"
                                       for h in HOSTS))

        if cmd == "status":
            if arg:
                h = ID_TO_HOST.get(arg)
                return self._ok("state=" + public_state(h)) if h else self._not_found()
            return self._ok("\n".join(f"{cid(h)}:{public_state(h)}" for h in HOSTS))

        # The overview must hold the framing its stage zones were drawn at, so every
        # command that would track, move or re-home it is refused rather than obeyed.
        if (cmd in OVERVIEW_REFUSED and arg not in (None, "all")
                and ID_TO_HOST.get(arg) == OVERVIEW_HOST):
            return self._ok(f"{arg}:overview")

        if cmd == "follow":
            h = ID_TO_HOST.get(arg or "")
            if not h:
                return self._not_found()
            try:
                x = float(q.get("x", ["0.5"])[0]); y = float(q.get("y", ["0.5"])[0])
            except ValueError:
                return self._not_found()
            return self._ok(f"{arg}:{follow_cam(h, x, y)}")

        if cmd == "mode":
            name = parts[2] if len(parts) > 2 else None
            if arg == "all" or (arg and "," in arg):
                hs = PTZ_HOSTS if arg == "all" else _host_list(arg)
                if hs is None:
                    return self._not_found()
                return self._ok(" ".join(f"{cid(h)}:{set_mode(h, name)}" for h in hs))
            h = ID_TO_HOST.get(arg or "")
            if not h:
                return self._not_found()
            return self._ok(f"{arg}:{set_mode(h, name)}")

        if cmd == "learnframing":
            if arg and "," in arg:
                hs = _host_list(arg)
                return self._ok(learn_framing(hs)) if hs is not None else self._not_found()
            return self._ok(learn_framing(ID_TO_HOST.get(arg) if arg else None))

        if cmd in ("shot", "setshot"):
            h = ID_TO_HOST.get(arg or "")
            if not h:
                return self._not_found()
            n = None
            if len(parts) > 2:
                try:
                    n = int(parts[2])
                except ValueError:
                    return self._not_found()
            if cmd == "setshot":
                return self._ok(f"{arg}:{setshot_cam(h, n or 0)}")
            return self._ok(f"{arg}:{shot_cam(h, n)}")

        # Calibration is per-camera only and never "all": calscale MOVES the camera, and
        # doing that to every camera at once is not something to reach by omitting an id.
        if cmd in ("calscale", "calfloor"):
            fn = {"calscale": calibrate_scale, "calfloor": calibrate_floor}[cmd]
            h = ID_TO_HOST.get(arg or "")
            return self._ok(f"{arg}:{fn(h)}") if h else self._not_found()

        if cmd in ("start", "stop", "toggle", "sethome", "take", "auto"):
            fn = {"start": start_cam, "stop": stop_cam, "toggle": toggle_cam,
                  "sethome": sethome_cam, "take": take_cam, "auto": auto_cam}[cmd]
            if arg is None:
                return self._ok(" ".join(f"{cid(h)}:{fn(h)}" for h in PTZ_HOSTS))
            if "," in arg:
                hs = _host_list(arg)
                if hs is None:
                    return self._not_found()
                return self._ok(" ".join(f"{cid(h)}:{fn(h)}" for h in hs))
            h = ID_TO_HOST.get(arg)
            return self._ok(f"{arg}:{fn(h)}") if h else self._not_found()

        self._not_found()

    do_GET = _route
    do_POST = _route

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    for _h in HOSTS:
        notify_companion(_h, public_state(_h))
        push_shot_vars(_h)
        push_home_var(_h)
        push_stage_var(_h)
    print(f"READY — control on :{PORT}   dashboard: http://localhost:{PORT}/dashboard",
          flush=True)
    print("  per-cam: /toggle /take /sethome /follow?x=&y= /auto   (id = octet or 1-5)",
          flush=True)
    print(f"  health monitor: every {HEALTH_PERIOD:.0f}s, auto re-arms a dropped camera",
          flush=True)
    print("  soft limits: enforced on REAL camera position, anchored to each home shot",
          flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
