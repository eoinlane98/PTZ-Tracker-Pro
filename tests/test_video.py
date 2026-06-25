"""Working-size computation for the resizing source (pure)."""

from ptztrack.video.resize import fit_size


def test_downscales_4k_to_target_width_even_dims():
    assert fit_size(3840, 2160, 1280) == (1280, 720)


def test_never_upscales():
    assert fit_size(640, 480, 1280) == (640, 480)


def test_dimensions_are_even():
    w, h = fit_size(1000, 667, 640)
    assert w % 2 == 0 and h % 2 == 0
    assert w == 640
