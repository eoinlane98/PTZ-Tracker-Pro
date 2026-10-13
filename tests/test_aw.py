"""AW protocol encoding tests (pure; no camera/network)."""

from ptztrack.camera import aw
from ptztrack.models import PanTiltZoom


def test_speed_byte_center_extremes_and_clamp():
    assert aw.speed_byte(0.0) == 50        # stop
    assert aw.speed_byte(1.0) == 99        # positive max
    assert aw.speed_byte(-1.0) == 1        # negative max
    assert aw.speed_byte(2.0) == 99        # clamps above 1
    assert aw.speed_byte(-9.0) == 1        # clamps below -1
    # monotonic and symmetric around 50
    assert aw.speed_byte(0.5) > 50 and aw.speed_byte(-0.5) < 50


def test_pts_command_format():
    assert aw.pts_command(0.0, 0.0) == "PTS5050"
    assert aw.pts_command(1.0, -1.0) == "PTS9901"
    assert aw.STOP_BODY == "PTS5050"


def test_pan_tilt_zoom_command_format():
    assert aw.pan_command(0.0) == "P50"
    assert aw.tilt_command(1.0) == "T99"
    assert aw.zoom_command(-1.0) == "Z01"


def test_parse_ptd_and_normalize():
    # pTD<pan 4hex><tilt 4hex><zoom 3hex><focus 2hex><iris 2hex>; 8000 = center
    pan, tilt = aw.parse_ptd("pTD8000800000000000")
    assert (pan, tilt) == (0x8000, 0x8000)
    assert aw.normalize_pt(pan, tilt) == (0.0, 0.0)
    # a value right-of-center pans positive; full range maps within [-1, 1]
    nx, ny = aw.normalize_pt(0xC000, 0x4000)
    assert nx > 0 and ny < 0
    assert -1.0 <= aw.normalize_pt(0x0000, 0xFFFF)[0] <= 1.0


def test_parse_ptd_rejects_short_reply():
    import pytest

    with pytest.raises(ValueError):
        aw.parse_ptd("pTD12")


def test_url_encodes_hash_as_percent23():
    url = aw.ptz_url("192.168.0.10", "PTS5050")
    assert url == "http://192.168.0.10/cgi-bin/aw_ptz?cmd=%23PTS5050&res=1"
    assert "#" not in url
    assert aw.cam_url("192.168.0.10", "DCB:1").endswith("aw_cam?cmd=DCB:1&res=1")


def test_client_sends_on_change_and_respects_refresh():
    sent: list[str] = []
    client = aw.AWClient(host="cam", min_gap_s=0.0, refresh_s=10.0)
    client._get = lambda url: sent.append(url)  # stub transport

    pts = lambda: [u for u in sent if "%23PTS" in u]   # noqa: E731
    zoom = lambda: [u for u in sent if "%23Z" in u]    # noqa: E731

    client.drive(PanTiltZoom(0.5, 0.0))   # first call: one PTS + one (startup) zoom-stop
    assert len(pts()) == 1 and len(zoom()) == 1
    client.drive(PanTiltZoom(0.5, 0.0))   # identical & not stale -> nothing new
    assert len(pts()) == 1 and len(zoom()) == 1
    client.drive(PanTiltZoom(-0.5, 0.0))  # pan changed -> new PTS, zoom unchanged
    assert len(pts()) == 2 and len(zoom()) == 1
    assert pts()[0].endswith("cmd=%23PTS7450&res=1")  # 0.5 -> pan byte 74


def test_pan_locked_drive_never_sends_pan():
    sent: list[str] = []
    client = aw.AWClient(host="cam", min_gap_s=0.0, pan_locked=True)
    client._get = lambda url: sent.append(url)
    client.drive(PanTiltZoom(0.8, 0.5))
    client.drive(PanTiltZoom(-0.8, -0.5))
    pts = [u for u in sent if "%23PTS" in u]
    assert pts and all("%23PTS50" in u for u in pts)    # pan byte held at stop
    assert not any(u.endswith("cmd=%23PTS5050&res=1") for u in pts)  # tilt still moves


def test_pan_locked_recall_keeps_current_pan():
    sent: list[str] = []
    client = aw.AWClient(host="cam", min_gap_s=0.0, pan_locked=True)
    client._get = lambda url: sent.append(url)
    client.query_position = lambda: (0.25, 0.0)
    client.recall_position(-0.9, 0.3)
    aps = [u for u in sent if "%23APS" in u]
    assert len(aps) == 1
    assert aps[0] == aw.ptz_url("cam", aw.aps_command(0.25, 0.3))   # pan = where it is


def test_pan_locked_recall_skipped_without_position():
    sent: list[str] = []
    client = aw.AWClient(host="cam", min_gap_s=0.0, pan_locked=True)
    client._get = lambda url: sent.append(url)
    client.query_position = lambda: None
    client.recall_position(-0.9, 0.3)
    assert sent == []


def test_unlocked_client_still_pans():
    sent: list[str] = []
    client = aw.AWClient(host="cam", min_gap_s=0.0)
    client._get = lambda url: sent.append(url)
    client.drive(PanTiltZoom(0.5, 0.0))
    client.recall_position(-0.9, 0.3)
    assert any(u.endswith("cmd=%23PTS7450&res=1") for u in sent)
    assert aw.ptz_url("cam", aw.aps_command(-0.9, 0.3)) in sent
