"""Additive decomposition (STL-like) and residual anomaly flagging."""
from __future__ import annotations

import math
import statistics


def _moving_average(y: list[float], window: int) -> list[float]:
    n = len(y)
    half = window // 2
    out = []
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out.append(sum(y[lo:hi]) / (hi - lo))
    return out


def decompose(y: list[float], season: int = 12, iterations: int = 3
              ) -> dict[str, list[float]]:
    """STL-like additive decomposition: trend + seasonal + remainder.

    Iteratively smooths the trend (centred moving average over one
    season) and per-phase seasonal means of the detrended series.
    """
    if season < 2 or len(y) < 2 * season:
        raise ValueError("need season>=2 and at least 2 seasons of data")
    seasonal = [0.0] * len(y)
    trend = _moving_average(y, season)
    for _ in range(iterations):
        detrended = [v - t for v, t in zip(y, trend)]
        phase_means = []
        for ph in range(season):
            vals = [detrended[i] for i in range(ph, len(y), season)]
            phase_means.append(sum(vals) / len(vals))
        offset = sum(phase_means) / season
        phase_means = [p - offset for p in phase_means]
        seasonal = [phase_means[i % season] for i in range(len(y))]
        trend = _moving_average([v - s for v, s in zip(y, seasonal)], season)
    remainder = [v - t - s for v, t, s in zip(y, trend, seasonal)]
    return {"trend": trend, "seasonal": seasonal, "remainder": remainder}


def seasonal_strength(y: list[float], season: int = 12) -> float:
    """Wang-Smith-Hyndman seasonal strength in [0, 1]."""
    parts = decompose(y, season)
    rem, seas = parts["remainder"], parts["seasonal"]
    var_r = statistics.pvariance(rem)
    var_sr = statistics.pvariance([s + r for s, r in zip(seas, rem)])
    if var_sr == 0:
        return 0.0
    return max(0.0, 1.0 - var_r / var_sr)


def flag_anomalies(residuals: list[float], threshold: float = 3.5
                   ) -> list[int]:
    """Indices whose robust (median/MAD) z-score exceeds threshold."""
    if len(residuals) < 5:
        return []
    med = statistics.median(residuals)
    mad = statistics.median([abs(r - med) for r in residuals])
    if mad == 0:
        return [i for i, r in enumerate(residuals) if r != med]
    return [i for i, r in enumerate(residuals)
            if abs(0.6745 * (r - med) / mad) > threshold]


def acf(y: list[float], max_lag: int = 20) -> list[float]:
    """Autocorrelation function up to max_lag."""
    n = len(y)
    mean = sum(y) / n
    denom = sum((v - mean) ** 2 for v in y)
    if denom == 0:
        return [0.0] * (max_lag + 1)
    out = [1.0]
    for lag in range(1, max_lag + 1):
        num = sum((y[t] - mean) * (y[t - lag] - mean)
                  for t in range(lag, n))
        out.append(num / denom)
    return out


def ljung_box(residuals: list[float], lags: int = 10) -> tuple[float, float]:
    """Ljung-Box Q statistic and chi-square p-value (approx.)."""
    n = len(residuals)
    rho = acf(residuals, lags)[1:]
    q = n * (n + 2) * sum(r * r / (n - k) for k, r in enumerate(rho, 1))
    # Wilson-Hilferty normal approximation to chi-square survival.
    df = lags
    z = ((q / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    p = 0.5 * math.erfc(z / math.sqrt(2))
    return q, min(1.0, max(0.0, p))
