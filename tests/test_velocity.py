"""Velocity estimator tests (pure)."""

from ptztrack.track.velocity import VelocityEstimator


def test_estimates_constant_velocity_sign_and_magnitude():
    est = VelocityEstimator(smoothing=1.0)  # no smoothing lag -> exact finite difference
    est.update(0.50, 0.50, 0.0)
    vx, vy = est.update(0.60, 0.45, 0.1)    # +0.10 in x, -0.05 in y over 0.1 s
    assert abs(vx - 1.0) < 1e-9             # +1.0 frac/s
    assert abs(vy + 0.5) < 1e-9             # -0.5 frac/s


def test_first_sample_has_zero_velocity():
    est = VelocityEstimator()
    assert est.update(0.5, 0.5, 0.0) == (0.0, 0.0)


def test_reset_clears_state():
    est = VelocityEstimator(smoothing=1.0)
    est.update(0.0, 0.0, 0.0)
    est.update(1.0, 0.0, 1.0)
    est.reset()
    assert est.update(0.5, 0.5, 5.0) == (0.0, 0.0)  # no prev -> zero again
