"""Prediction intervals: conformal and residual-quantile."""
from __future__ import annotations

import math


def quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation quantile of pre-sorted values."""
    if not sorted_vals:
        raise ValueError("empty values")
    if not 0 <= q <= 1:
        raise ValueError("q must be in [0, 1]")
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[int(pos)]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def conformal_half_width(residuals: list[float], alpha: float = 0.1) -> float:
    """Split-conformal half-width with finite-sample correction.

    Uses the ceil((n+1)(1-alpha))-th smallest absolute residual, which
    gives marginal coverage >= 1-alpha under exchangeability.
    """
    if not residuals:
        raise ValueError("no residuals for conformal calibration")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    abs_res = sorted(abs(r) for r in residuals)
    k = math.ceil((len(abs_res) + 1) * (1 - alpha))
    k = min(max(k, 1), len(abs_res))
    return abs_res[k - 1]


def conformal_intervals(point: list[float], residuals: list[float],
                        alpha: float = 0.1
                        ) -> tuple[list[float], list[float]]:
    hw = conformal_half_width(residuals, alpha)
    lower = [p - hw * math.sqrt(i + 1) for i, p in enumerate(point)]
    upper = [p + hw * math.sqrt(i + 1) for i, p in enumerate(point)]
    return lower, upper
