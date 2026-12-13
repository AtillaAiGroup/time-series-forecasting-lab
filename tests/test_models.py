import math

import pytest

from time_series_lab.data import ar_process, intermittent, trend_seasonal
from time_series_lab.models import (AR, SES, ARIMALite, Croston, Holt,
                                    HoltWinters, LagRidge, Naive,
                                    SeasonalNaive, Theta, default_models)


def test_naive_and_seasonal_naive():
    assert Naive().fit([1, 2, 3]).predict(2) == [3.0, 3.0]
    m = SeasonalNaive(4).fit([1, 2, 3, 4, 5, 6, 7, 8])
    assert m.predict(5) == [5.0, 6.0, 7.0, 8.0, 5.0]


def test_ses_constant_series():
    m = SES().fit([5.0] * 20)
    assert m.predict(3) == pytest.approx([5.0] * 3)


def test_holt_linear_trend_extrapolates():
    y = [10 + 2 * t for t in range(30)]
    pred = Holt().fit(y).predict(3)
    assert pred == pytest.approx([70, 72, 74], abs=1.0)


def test_holt_winters_recovers_seasonality():
    y = trend_seasonal()
    m = HoltWinters(12).fit(y[:-12])
    pred = m.predict(12)
    err = sum(abs(a - p) for a, p in zip(y[-12:], pred)) / 12
    assert err < 4.0


def test_theta_beats_naive_on_trend():
    y = [20 + 0.5 * t + math.sin(t) for t in range(60)]
    theta_err = abs(Theta().fit(y[:-6]).predict(6)[-1] - y[-1])
    naive_err = abs(Naive().fit(y[:-6]).predict(6)[-1] - y[-1])
    assert theta_err < naive_err


def test_croston_rate_between_zero_and_mean_demand():
    y = intermittent()
    rate = Croston().fit(y).predict(1)[0]
    assert 0 < rate < max(y)
    assert Croston().fit([0.0] * 30).predict(2) == [0.0, 0.0]


def test_ar_recovers_coefficients():
    y = ar_process(n=600, phi=(0.7, -0.2), seed=5)
    m = AR(p=2).fit(y)
    assert m.w_[1] == pytest.approx(0.7, abs=0.12)
    assert m.w_[2] == pytest.approx(-0.2, abs=0.12)


def test_ar_order_selection_runs():
    m = AR().fit(ar_process(n=200))
    assert 1 <= m.p_ <= 8
    assert len(m.predict(5)) == 5


def test_arima_lite_random_walk():
    import random
    rng = random.Random(1)
    y, v = [], 100.0
    for _ in range(120):
        v += rng.gauss(0, 1)
        y.append(v)
    pred = ARIMALite(1, 1, 1).fit(y).predict(6)
    assert all(abs(p - y[-1]) < 6 for p in pred)


def test_lag_ridge_forecasts_seasonal():
    y = trend_seasonal()
    pred = LagRidge(season=12).fit(y[:-12]).predict(12)
    err = sum(abs(a - p) for a, p in zip(y[-12:], pred)) / 12
    assert err < 6.0


def test_all_default_models_predict_and_interval():
    y = trend_seasonal()
    for model in default_models(12):
        point, lower, upper = model.fit(y).predict_interval(4)
        assert len(point) == len(lower) == len(upper) == 4
        assert all(lo <= p <= hi for p, lo, hi in zip(point, lower, upper))
        q10 = model.predict_quantile(4, 0.1)
        q90 = model.predict_quantile(4, 0.9)
        assert all(a <= b for a, b in zip(q10, q90))


def test_short_series_rejected():
    with pytest.raises(ValueError):
        Naive().fit([1, 2])
    with pytest.raises(ValueError):
        HoltWinters(12).fit([1.0] * 20)
