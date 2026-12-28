from algorithms.trainer import _scheduled_value_iter


def test_absolute_schedule_is_horizon_independent():
    # Different hypothetical total horizons give different fallback progress
    # values, but an absolute schedule must produce the same LR.
    a = _scheduled_value_iter(2e-4, 2e-5, 48, 64, 47 / 59, 0.8)
    b = _scheduled_value_iter(2e-4, 2e-5, 48, 64, 47 / 79, 0.8)
    assert abs(a - b) < 1e-15


def test_absolute_schedule_reaches_endpoint():
    x = _scheduled_value_iter(2e-4, 2e-5, 65, 64, 0.0, 0.8)
    assert abs(x - 2e-5) < 1e-15
