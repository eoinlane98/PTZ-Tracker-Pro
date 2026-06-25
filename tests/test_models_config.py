"""FrameError geometry + config loading."""

from pathlib import Path

from ptztrack.config import load
from ptztrack.models import Box, FrameError


def test_frame_error_zero_at_aim_point():
    box = Box(x=320 - 20, y=240 - 40, w=40, h=80)  # centered in 640x480
    err = FrameError.from_box(box, 640, 480, aim_x=0.5, aim_y=0.5)
    assert abs(err.ex) < 1e-9 and abs(err.ey) < 1e-9


def test_frame_error_positive_to_the_right_and_down():
    box = Box(x=600, y=400, w=20, h=40)  # bottom-right of 640x480
    err = FrameError.from_box(box, 640, 480)
    assert err.ex > 0 and err.ey > 0


def test_config_load_overrides_and_ignores_unknown(tmp_path: Path):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        """
        [camera]
        backend = "aw"
        host = "10.0.0.5"
        bogus_key = "ignored"

        [controller]
        pan_kp = 2.5

        [track]
        aim_y = 0.4
        """,
        encoding="utf-8",
    )
    cfg = load(cfg_file)
    assert cfg.camera.host == "10.0.0.5"
    assert cfg.controller.pan_kp == 2.5
    assert cfg.track.aim_y == 0.4
    assert cfg.video.source == "synthetic"  # default preserved
