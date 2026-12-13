from time_series_lab.backtest import benchmark, format_table, rolling_origin
from time_series_lab.data import intermittent, regime_shift, trend_seasonal
from time_series_lab.decompose import (acf, decompose, flag_anomalies,
                                       ljung_box, seasonal_strength)
from time_series_lab.models import HoltWinters, Naive, default_models


def test_rolling_origin_shape_and_keys():
    y = trend_seasonal()
    row = rolling_origin(y, HoltWinters(12), horizon=12, n_origins=4,
                         step=6, season=12)
    assert row["n_points"] == 48
    assert 0 <= row["coverage90"] <= 1
    assert row["mase"] > 0


def test_benchmark_sorted_by_mase_and_table_renders():
    y = trend_seasonal()
    rows = benchmark(y, default_models(12), horizon=12, n_origins=3,
                     step=6, season=12)
    mases = [r["mase"] for r in rows if "mase" in r]
    assert mases == sorted(mases)
    table = format_table(rows)
    assert table.startswith("| Model |")
    assert "HoltWinters" in table


def test_holt_winters_beats_naive_mase_on_seasonal():
    y = trend_seasonal()
    hw = rolling_origin(y, HoltWinters(12), horizon=12, n_origins=4,
                        step=6, season=12)
    nv = rolling_origin(y, Naive(), horizon=12, n_origins=4, step=6,
                        season=12)
    assert hw["mase"] < nv["mase"]


def test_decomposition_recovers_components():
    y = trend_seasonal()
    parts = decompose(y, 12)
    for i, v in enumerate(y):
        total = parts["trend"][i] + parts["seasonal"][i] + \
            parts["remainder"][i]
        assert abs(total - v) < 1e-9
    assert seasonal_strength(y, 12) > 0.7


def test_anomaly_flagging():
    residuals = [0.1, -0.2, 0.05, 0.0, 0.15, -0.1, 0.2, -0.05, 9.0, 0.1]
    assert flag_anomalies(residuals) == [8]


def test_acf_and_ljung_box():
    y = trend_seasonal()
    rho = acf(y, 12)
    assert rho[0] == 1.0
    assert rho[12] > 0.5  # strong seasonal autocorrelation
    q, p = ljung_box([0.01 * ((-1) ** i) for i in range(100)], lags=10)
    assert q >= 0 and 0 <= p <= 1


def test_datasets_deterministic_and_shaped():
    assert trend_seasonal() == trend_seasonal()
    assert intermittent().count(0.0) > 50
    y = regime_shift()
    assert sum(y[-20:]) / 20 > sum(y[:20]) / 20 + 10
