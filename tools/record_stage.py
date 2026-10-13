"""Record the stage from every camera, for building and tuning the models offline.

Remuxes each camera's RTSP stream (stream_3, the same 640x360 H.264 the tracker sees) to disk —
no decode, no re-encode — so it costs almost no CPU and the footage is exactly what the
camera produced. Alongside it, each camera's pan/tilt/zoom is polled and logged with a
wall-clock stamp, so a clip can be lined up with what the head was doing at the time.

Built to survive a flaky camera LAN: files are cut into short segments (a dropped
connection loses at most the open segment's tail, never the session) and every camera
reconnects on its own. Stops by itself when free disk falls under MIN_FREE_GB.

    .venv312/bin/python tools/record_stage.py            # Ctrl-C to stop
    .venv312/bin/python tools/record_stage.py 192.168.0.10 --minutes 10
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import threading
import time

import av

HOSTS = ["192.168.0.10", "192.168.0.11"]
STREAM = "stream_3"
# 640x360, the tracker's own feed, so the footage matches what the detector saw. stream_1
# (1080p) is sharper, but pulling it from both UE160s while they tracked slowed their TCP
# connects from ~2 ms to ~50 ms (2026-09-27), so full quality is for when nothing is tracking.
SEGMENT_S = 600                # new file every 10 min
MIN_FREE_GB = 8.0
POS_HZ = 5.0
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "recordings",
                       time.strftime("%Y%m%d-%H%M%S"))

stop = threading.Event()


def free_gb() -> float:
    return shutil.disk_usage(OUT_DIR).free / 1e9


def record(host: str) -> None:
    cam = host.rsplit(".", 1)[1]
    url = f"rtsp://{host}/mediainput/h264/{STREAM}"
    while not stop.is_set():
        try:
            src = av.open(url, options={"rtsp_transport": "tcp"}, timeout=(10, 5))  # (open, read)
        except Exception as e:
            print(f"cam {cam}: open failed ({e}); retrying", flush=True)
            time.sleep(2)
            continue
        vin = src.streams.video[0]
        try:
            while not stop.is_set():
                started = time.time()
                path = os.path.join(OUT_DIR, f"cam{cam}_{time.strftime('%H%M%S')}.mkv")
                dst = av.open(path, "w")
                vout = dst.add_stream_from_template(vin)
                t0 = last_dts = None
                print(f"cam {cam}: -> {os.path.basename(path)}", flush=True)
                try:
                    for pkt in src.demux(vin):
                        if pkt.dts is None:
                            continue
                        # After a glitch on the wire the camera can hand over a packet whose
                        # timestamp does not advance; the muxer rejects it with EINVAL and
                        # that used to abort the whole segment. Drop the one packet instead.
                        if last_dts is not None and pkt.dts <= last_dts:
                            continue
                        last_dts = pkt.dts
                        if t0 is None:
                            t0 = pkt.dts
                        # Rebase so every segment starts at zero; the wall-clock start is
                        # in the filename and the index, which is what alignment uses.
                        pkt.pts -= t0
                        pkt.dts -= t0
                        pkt.stream = vout
                        dst.mux(pkt)
                        if stop.is_set() or time.time() - started >= SEGMENT_S:
                            break
                finally:
                    dst.close()
                    with open(os.path.join(OUT_DIR, "segments.csv"), "a") as f:
                        f.write(f"{cam},{os.path.basename(path)},{started:.3f},"
                                f"{time.time():.3f}\n")
                if t0 is None:          # demux ended with no packets: stream dropped
                    break
        except Exception as e:
            print(f"cam {cam}: stream dropped ({e}); reconnecting", flush=True)
        finally:
            src.close()


def aw(host: str, cmd: str) -> str:
    # curl -4, not httpx: httpx looks up the macOS proxy settings, and on an IPv6-only
    # hotspot that makes getaddrinfo hand back NAT64 addresses for the cameras (see the
    # no_proxy note in companion_server.py) — which would also break this process's RTSP.
    r = subprocess.run(["curl", "-4", "-s", "-m", "1",
                        f"http://{host}/cgi-bin/aw_ptz?cmd=%23{cmd}&res=1"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def log_positions() -> None:
    with open(os.path.join(OUT_DIR, "positions.csv"), "a", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "cam", "apc", "gz"])
        while not stop.is_set():
            t = time.time()
            for h in HOSTS:
                w.writerow([f"{t:.3f}", h.rsplit(".", 1)[1], aw(h, "APC"), aw(h, "GZ")])
            f.flush()
            if free_gb() < MIN_FREE_GB:
                print(f"free disk under {MIN_FREE_GB} GB — stopping", flush=True)
                stop.set()
            stop.wait(max(0.0, 1.0 / POS_HZ - (time.time() - t)))


def main() -> int:
    global HOSTS, POS_HZ
    ap = argparse.ArgumentParser()
    ap.add_argument("hosts", nargs="*", help="cameras to record (default: all)")
    ap.add_argument("--minutes", type=float, help="stop by itself after this long")
    ap.add_argument("--pos-hz", type=float, default=POS_HZ,
                    help="position polls per second per camera; keep low while tracking, "
                         "since every poll competes with the tracker for the head")
    args = ap.parse_args()
    if args.hosts:
        HOSTS = args.hosts
    if args.minutes:
        threading.Timer(args.minutes * 60, stop.set).start()
    POS_HZ = args.pos_hz
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"recording {len(HOSTS)} cameras to {os.path.abspath(OUT_DIR)} "
          f"({free_gb():.0f} GB free)", flush=True)
    threads = [threading.Thread(target=record, args=(h,), daemon=True) for h in HOSTS]
    threads.append(threading.Thread(target=log_positions, daemon=True))
    for t in threads:
        t.start()
    try:
        while not stop.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("stopping…", flush=True)
        stop.set()
    for t in threads:
        t.join(timeout=15)
    return 0


if __name__ == "__main__":
    sys.exit(main())
