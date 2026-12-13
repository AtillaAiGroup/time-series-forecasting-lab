import random

import pytest

from time_series_lab.intervals import conformal_half_width, quantile
from time_series_lab.metrics import (coverage, mae, mase, pinball, rmse,
                                     smape)


def test_metrics_known_values():
    assert mae([1, 2, 3], [1, 2, 5]) == pytest.approx(2 / 3)
    assert rmse([1, 2], [1, 4]) == pytest.approx(2 ** 0.5)
    assert smape([100], [110]) == pytest.approx(100 * 10 / 105)
    assert coverage([1, 5, 9], [0, 6, 8], [2, 7, 10]) == pytest.approx(2 / 3)


def test_mase_naive_equals_one_scale():
    train = [1, 2, 3, 4, 5]
    assert mase([6], [5], train, season=1) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        mase([1], [1], [2, 2, 2], season=1)


def test_pinball_asymmetry():
    assert pinball([10], [8], 0.9) == pytest.approx(1.8)
    assert pinball([10], [12], 0.9) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        pinball([1], [1], 1.5)


def test_quantile_interpolation():
    vals = [0.0, 10.0, 20.0, 30.0]
    assert quantile(vals, 0.5) == 15.0
    assert quantile(vals, 0.0) == 0.0
    assert quantile(vals, 1.0) == 30.0


def test_conformal_coverage_on_exchangeable_residuals():
    rng = random.Random(0)
    calib = [rng.gauss(0, 1) for _ in range(500)]
    hw = conformal_half_width(calib, alpha=0.1)
    test = [rng.gauss(0, 1) for _ in range(2000)]
    cov = sum(1 for r in test if abs(r) <= hw) / len(test)
    assert 0.86 < cov < 0.95
