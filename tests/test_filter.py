"""Alpha-beta target filter: smoothing, velocity estimation, and prediction (pure)."""

from ptztrack.track.filter import AlphaBetaTracker


def test_first_update_initializes_at_measurement_with_zero_velocity():
    f = AlphaBetaTracker()
    f.update(0.4, 0.6, dt=0.05)
    assert f.estimate() == (0.4, 0.6)
    assert f.velocity() == (0.0, 0.0)
    assert f.initialized


def test_smooths_toward_noisy_measurements():
    # alpha < 1 means the estimate moves only partway to each measurement (smoothing)
    f = AlphaBetaTracker(alpha=0.5, beta=0.0)
    f.update(0.0, 0.0, 0.1)
    f.update(1.0, 0.0, 0.1)        # jump; estimate should move halfway, not all the way
    px, _ = f.estimate()
    assert 0.4 < px < 0.6


def test_velocity_converges_for_constant_motion():
    f = AlphaBetaTracker(alpha=0.6, beta=0.3)
    px = 0.0
    for _ in range(60):
        px += 0.02                 # +0.02 every 0.1 s -> 0.2 units/s
        f.predict(0.1)
        f.update(px, 0.0, 0.1)
    vx, _ = f.velocity()
    assert abs(vx - 0.2) < 0.03    # tracks the true velocity


def test_predict_extrapolates_between_measurements():
    f = AlphaBetaTracker(alpha=0.5, beta=0.5)
    f.update(0.0, 0.0, 0.1)
    f.update(0.1, 0.0, 0.1)        # establishes vx > 0
    before, _ = f.estimate()
    f.predict(0.1)                 # no new measurement -> dead-reckon forward
    after, _ = f.estimate()
    assert after > before          # estimate advanced in the direction of motion


def test_reset_deinitializes():
    f = AlphaBetaTracker()
    f.update(0.5, 0.5, 0.1)
    f.reset()
    assert not f.initialized
    assert f.velocity() == (0.0, 0.0)
