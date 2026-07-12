"""Panasonic AW-series HTTP control protocol (AW-UE150 / AW-HE145 and compatible).

Command reference (from the AW-UE150/HE145 Interface Specification):

  * Pan/Tilt speed (combined): ``#PTS<pan><tilt>``  each 01..99, **50 = stop**
        01 = left/down max, 99 = right/up max.
  * Pan speed:  ``#P<nn>``   (01 left .. 50 stop .. 99 right)
  * Tilt speed: ``#T<nn>``   (01 down .. 50 stop .. 99 up)
  * Zoom speed: ``#Z<nn>``   (01 wide .. 50 stop .. 99 tele)

Transport: ``http://<ip>/cgi-bin/aw_ptz?cmd=<command>&res=1`` for the pan/tilt head,
``aw_cam`` for camera commands. The leading ``#`` must be percent-encoded as ``%23``.

Hard constraints from the spec, enforced by :class:`AWClient`:
  * leave a **>= 40 ms gap** between pan/tilt head commands;
  * HTTP Keep-Alive is not supported — a fresh connection per command.

The encoding helpers are pure (no I/O) so they can be unit-tested without a camera.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ..models import PanTiltZoom

_MIN = 1
_MAX = 99
_STOP = 50


def speed_byte(norm: float) -> int:
    """Map a normalized drive value in [-1, 1] to an AW speed byte (1..99, 50=stop).

    0 -> 50 (stop); +1 -> 99 (max in the positive direction); -1 -> 1 (max negative).
    Values outside [-1, 1] are clamped.
    """
    norm = max(-1.0, min(1.0, norm))
    value = round(_STOP + norm * (_MAX - _STOP))
    return max(_MIN, min(_MAX, value))


def _two(value: int) -> str:
    return f"{value:02d}"


def pts_command(pan: float, tilt: float) -> str:
    """Combined pan/tilt speed command body, e.g. ``PTS5050`` (stop)."""
    return f"PTS{_two(speed_byte(pan))}{_two(speed_byte(tilt))}"


def pan_command(pan: float) -> str:
    return f"P{_two(speed_byte(pan))}"


def tilt_command(tilt: float) -> str:
    return f"T{_two(speed_byte(tilt))}"


def zoom_command(zoom: float) -> str:
    return f"Z{_two(speed_byte(zoom))}"


def ptz_url(host: str, command: str, *, scheme: str = "http") -> str:
    """Full pan/tilt-head URL for a command body (``#`` encoded as ``%23``)."""
    return f"{scheme}://{host}/cgi-bin/aw_ptz?cmd=%23{command}&res=1"


def cam_url(host: str, command: str, *, scheme: str = "http") -> str:
    """Full camera-control URL (no leading ``#`` for cam commands)."""
    return f"{scheme}://{host}/cgi-bin/aw_cam?cmd={command}&res=1"


# Convenience: the literal "all stop" body.
STOP_BODY = pts_command(0.0, 0.0)  # "PTS5050"

_PT_CENTER = 0x8000  # pan/tilt hex value at mechanical center


def parse_ptd(response: str) -> tuple[int, int]:
    """Parse a ``#PTD`` reply into raw (pan, tilt) ints (0..0xFFFF).

    Reply format: ``pTD<pan:4hex><tilt:4hex><zoom:3hex><focus:2hex><iris:2hex>``.
    Raises ValueError on a malformed reply.
    """
    body = response.strip()
    if body[:3].lower() == "ptd":
        body = body[3:]
    if len(body) < 8:
        raise ValueError(f"short PTD reply: {response!r}")
    return int(body[0:4], 16), int(body[4:8], 16)


def normalize_pt(pan_raw: int, tilt_raw: int) -> tuple[float, float]:
    """Map raw 0..0xFFFF pan/tilt to [-1, 1] with 0 at center (0x8000)."""
    return ((pan_raw - _PT_CENTER) / _PT_CENTER,
            (tilt_raw - _PT_CENTER) / _PT_CENTER)


@dataclass
class AWClient:
    """Sends AW pan/tilt/zoom speed commands to a camera over HTTP.

    Enforces the spec's >=40 ms inter-command gap and only transmits when the drive
    command actually changes (with a periodic refresh), to avoid flooding the head.
    A periodic refresh guards against a dropped packet leaving the head coasting.
    """

    host: str
    scheme: str = "http"
    min_gap_s: float = 0.045          # >= 40 ms required by the spec
    refresh_s: float = 1.0            # re-send the current command at least this often
    timeout_s: float = 0.5

    def __post_init__(self) -> None:
        self._last_pts: str | None = None
        self._last_zoom: str | None = None
        self._last_send = 0.0
        self._last_change = 0.0
        self._client = None  # lazily created httpx.Client

    # -- transport (separated so tests can stub it) --------------------------
    def _get(self, url: str) -> str:
        import httpx  # local import: keeps the encoder importable without httpx

        if self._client is None:
            # no keep-alive per the spec; a new connection per request
            self._client = httpx.Client(
                timeout=self.timeout_s, headers={"Connection": "close"}
            )
        return self._client.get(url).text

    def query_position(self) -> tuple[float, float] | None:
        """Read the camera's current pan/tilt via ``#PTD``, normalized to [-1, 1].

        Returns None on any error so a flaky query never crashes the loop.
        """
        try:
            text = self._get(ptz_url(self.host, "PTD", scheme=self.scheme))
            return normalize_pt(*parse_ptd(text))
        except Exception:  # noqa: BLE001 — best-effort telemetry
            return None

    def _respect_gap(self) -> None:
        wait = self.min_gap_s - (time.monotonic() - self._last_send)
        if wait > 0:
            time.sleep(wait)
        self._last_send = time.monotonic()

    def drive(self, cmd: PanTiltZoom) -> None:
        """Send a pan/tilt (and zoom, if changed) drive command, rate-limited.

        A pan/tilt **stop** is sent once and then never refreshed. The head is
        last-command-wins, so periodically re-asserting ``PTS5050`` would brake a head
        that a human is driving from an AW-RP150 — and it is pointless anyway, since the
        camera is already stopped. Staying silent while we hold is what lets the
        manual-override handover feel clean instead of fighting the operator.
        """
        pts = pts_command(cmd.pan, cmd.tilt)
        now = time.monotonic()
        changed = pts != self._last_pts
        holding = pts == pts_command(0.0, 0.0)
        stale = (now - self._last_change) >= self.refresh_s and not holding
        if changed or stale:
            self._respect_gap()
            self._get(ptz_url(self.host, pts, scheme=self.scheme))
            self._last_pts = pts
            self._last_change = time.monotonic()

        zoom = zoom_command(cmd.zoom)
        if zoom != self._last_zoom:
            self._respect_gap()
            self._get(ptz_url(self.host, zoom, scheme=self.scheme))
            self._last_zoom = zoom

    def stop(self) -> None:
        self.drive(PanTiltZoom(0.0, 0.0, 0.0))

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
