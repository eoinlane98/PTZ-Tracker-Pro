"""RTSP/network video source via PyAV (bundles FFmpeg).

The camera's IP video stream (e.g. an AW-UE150's ``rtsp://<ip>/mediainput/h264/stream_1``)
is an alternative to the SDI->capture-card path when you can't or don't want to run a
capture card. We use PyAV rather than OpenCV's ``VideoCapture`` because the macOS
``opencv-python`` wheels ship *without* FFmpeg (AVFoundation only), so they cannot open
RTSP; PyAV bundles its own FFmpeg and decodes the stream directly.

A background thread decodes continuously and keeps only the newest frame, so ``read()``
always returns the freshest image (no latency build-up when the control loop runs slower
than the stream's frame rate). On a decode/network error the thread reconnects.
"""

from __future__ import annotations

import threading
import time


class PyAVCapture:
    def __init__(self, url: str, width: int = 0, height: int = 0, fps: float = 0.0,
                 transport: str = "tcp") -> None:
        import av  # lazy: only needed when actually streaming
        import numpy as np  # noqa: F401  (imported so a missing dep fails here, clearly)

        self._av = av
        self._url = url
        self._opts = {"rtsp_transport": transport, "stimeout": "5000000"}
        self._lock = threading.Lock()
        self._latest = None
        self._stop = threading.Event()
        self._w = int(width)
        self._h = int(height)
        self._fps = float(fps)

        # Open once synchronously so construction fails fast on a bad URL / no route,
        # and so width/height/fps are known before the loop starts.
        container = self._open()
        vs = next(s for s in container.streams if s.type == "video")
        self._w = vs.codec_context.width or self._w
        self._h = vs.codec_context.height or self._h
        if vs.average_rate:
            self._fps = float(vs.average_rate)
        self._thread = threading.Thread(target=self._run, args=(container,), daemon=True)
        self._thread.start()

    def _open(self):
        return self._av.open(self._url, options=self._opts, timeout=10)

    def _run(self, container) -> None:
        while not self._stop.is_set():
            try:
                for frame in container.decode(video=0):
                    if self._stop.is_set():
                        break
                    img = frame.to_ndarray(format="bgr24")
                    with self._lock:
                        self._latest = img
            except Exception:
                pass  # network blip / decode error -> fall through and reconnect
            finally:
                try:
                    container.close()
                except Exception:
                    pass
            if self._stop.is_set():
                break
            time.sleep(0.5)  # brief backoff before reconnecting
            try:
                container = self._open()
            except Exception:
                container = None
                while container is None and not self._stop.is_set():
                    time.sleep(1.0)
                    try:
                        container = self._open()
                    except Exception:
                        container = None
                if container is None:
                    break

    @property
    def width(self) -> int:
        return self._w

    @property
    def height(self) -> int:
        return self._h

    @property
    def fps(self) -> float:
        return self._fps

    def read(self):
        with self._lock:
            frame = self._latest
        return frame.copy() if frame is not None else None

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
