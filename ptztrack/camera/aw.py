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


def parse_apc(response: str) -> tuple[int, int]:
    """Parse an ``#APC`` reply (``aPC91377312``) into raw (pan, tilt)."""
    body = response.strip()
    if body[:3].lower() == "apc":
        body = body[3:]
    if len(body) < 8:
        raise ValueError(f"short APC reply: {response!r}")
    return int(body[0:4], 16), int(body[4:8], 16)


def denormalize_pt(pan: float, tilt: float) -> tuple[int, int]:
    """Map [-1, 1] pan/tilt back to raw 0..0xFFFF (inverse of :func:`normalize_pt`)."""
    def raw(v: float) -> int:
        r = round(_PT_CENTER + max(-1.0, min(1.0, v)) * _PT_CENTER)
        return max(0, min(0xFFFF, r))
    return raw(pan), raw(tilt)


def aps_command(pan: float, tilt: float, speed: int = 0x0F, table: int = 0) -> str:
    """Absolute pan/tilt move at a chosen speed: ``APS<pan4><tilt4><speed2><table1>``.

    The trailing speed-table digit is mandatory — ``#APS`` without it is rejected
    (``eR1:APS``). Recalling a position outright is precise (lands within ~1 raw unit)
    and far simpler than nudging toward it with a proportional loop.
    """
    p, t = denormalize_pt(pan, tilt)
    speed = max(0x01, min(0x1D, speed))
    return f"APS{p:04X}{t:04X}{speed:02X}{table:1d}"


_ZOOM_WIDE = 0x555   # widest optical position
_ZOOM_TELE = 0xFFF   # most telephoto


def parse_gz(response: str) -> int:
    """Parse a ``#GZ`` reply (``gz9C0``) into a raw zoom position (0x555..0xFFF)."""
    body = response.strip()
    if body[:2].lower() == "gz":
        body = body[2:]
    if not body:
        raise ValueError(f"short GZ reply: {response!r}")
    return int(body, 16)


def normalize_zoom(raw: int) -> float:
    """Map raw zoom (0x555 wide .. 0xFFF tele) to [0, 1]."""
    span = _ZOOM_TELE - _ZOOM_WIDE
    return max(0.0, min(1.0, (raw - _ZOOM_WIDE) / span))


def zoom_position_command(norm: float) -> str:
    """Absolute-zoom command body for a normalized position, e.g. ``AXZ9C0``.

    This is a *position* recall (``#AXZ``), unlike :func:`zoom_command`, which sets a
    zoom *speed*. Recalling the position is what lets a stored shot be restored at the
    focal length it was framed at — driving zoom by speed alone can never do that.
    """
    norm = max(0.0, min(1.0, norm))
    raw = round(_ZOOM_WIDE + norm * (_ZOOM_TELE - _ZOOM_WIDE))
    return f"AXZ{raw:03X}"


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
    # A head that must NEVER rotate — e.g. one mounted where panning jams it against an
    # object. Enforced here, at the only two places a command leaves for the head, so no
    # feature above (tracking, homing, shot recall, calibration) can pan it by mistake.
    pan_locked: bool = False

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

    def query_zoom(self) -> float | None:
        """Read the current zoom position via ``#GZ``, normalized to [0, 1] (0 = wide).

        Returns None on any error so a flaky query never crashes the loop.
        """
        try:
            text = self._get(ptz_url(self.host, "GZ", scheme=self.scheme))
            return normalize_zoom(parse_gz(text))
        except Exception:  # noqa: BLE001 — best-effort telemetry
            return None

    def query_install(self) -> str | None:
        """The head's install position via ``#INS``: "desktop", "hanging" or None."""
        try:
            body = self._get(ptz_url(self.host, "INS", scheme=self.scheme)).strip()
        except Exception:  # noqa: BLE001 — best-effort telemetry
            return None
        return {"iNS0": "desktop", "iNS1": "hanging"}.get(body)

    def recall_position(self, pan: float, tilt: float, speed: int = 0x0F) -> None:
        """Move to an absolute pan/tilt at a set speed (``#APS``).

        A one-shot precise move — used for shot recall. Much better than driving toward
        the target with speed commands and watching the position: exact, smooth, and it
        can't overshoot or stall in the head's near-stop crawl.

        On a pan-locked head the pan target is replaced by where the head already is, so
        only tilt moves. If the current pan cannot be read the move is skipped: aiming at
        a stored pan we cannot check against is exactly the move the lock exists to stop.
        """
        if self.pan_locked:
            pos = self.query_position()
            if pos is None:
                return
            pan = pos[0]
        self._respect_gap()
        self._get(ptz_url(self.host, aps_command(pan, tilt, speed), scheme=self.scheme))
        self._last_pts = None  # our speed state is stale after an absolute move

    def recall_zoom(self, norm: float) -> None:
        """Drive zoom to an absolute position (``#AXZ``).

        Used to restore a stored shot's focal length when homing. Auto-zoom moves the
        lens, so returning a camera to its home pan/tilt alone would put it back on the
        right subject at the wrong focal length — this is what closes that gap.
        """
        self._respect_gap()
        self._get(ptz_url(self.host, zoom_position_command(norm), scheme=self.scheme))
        self._last_zoom = None  # force the next speed command to be re-sent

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
        pts = pts_command(0.0 if self.pan_locked else cmd.pan, cmd.tilt)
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
