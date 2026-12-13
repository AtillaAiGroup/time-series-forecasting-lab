"""Forecast accuracy metrics."""
from __future__ import annotations

import math


def _pairs(actual: list[float], pred: list[float]) -> list[tuple[float, float]]:
    if len(actual) != len(pred) or not actual:
        raise ValueError("actual and pred must be non-empty and equal length")
    return list(zip(actual, pred))


def mae(actual: list[float], pred: list[float]) -> float:
    return sum(abs(a - p) for a, p in _pairs(actual, pred)) / len(actual)


def rmse(actual: list[float], pred: list[float]) -> float:
    return math.sqrt(sum((a - p) ** 2 for a, p in _pairs(actual, pred)) / len(actual))


def smape(actual: list[float], pred: list[float]) -> float:
    """Symmetric MAPE in percent (0-200)."""
    vals = []
    for a, p in _pairs(actual, pred):
        denom = (abs(a) + abs(p)) / 2
        vals.append(0.0 if denom == 0 else abs(a - p) / denom)
    return 100.0 * sum(vals) / len(vals)


def mase(actual: list[float], pred: list[float], train: list[float],
         season: int = 1) -> float:
    """Mean Absolute Scaled Error vs in-sample (seasonal) naive."""
    if len(train) <= season:
        raise ValueError("train too short for MASE scaling")
    scale = sum(abs(train[i] - train[i - season])
                for i in range(season, len(train))) / (len(train) - season)
    if scale == 0:
        raise ValueError("MASE scale is zero (constant train series)")
    return mae(actual, pred) / scale


def pinball(actual: list[float], quantile_pred: list[float], tau: float) -> float:
    """Pinball (quantile) loss at level tau in (0, 1)."""
    if not 0 < tau < 1:
        raise ValueError("tau must be in (0, 1)")
    total = 0.0
    for a, q in _pairs(actual, quantile_pred):
        diff = a - q
        total += tau * diff if diff >= 0 else (tau - 1) * diff
    return total / len(actual)


def coverage(actual: list[float], lower: list[float], upper: list[float]) -> float:
    """Empirical interval coverage in [0, 1]."""
    if not (len(actual) == len(lower) == len(upper)) or not actual:
        raise ValueError("actual/lower/upper must be non-empty, equal length")
    hits = sum(1 for a, lo, hi in zip(actual, lower, upper) if lo <= a <= hi)
    return hits / len(actual)


def interval_width(lower: list[float], upper: list[float]) -> float:
    if len(lower) != len(upper) or not lower:
        raise ValueError("lower/upper must be non-empty, equal length")
    return sum(hi - lo for lo, hi in zip(lower, upper)) / len(lower)
