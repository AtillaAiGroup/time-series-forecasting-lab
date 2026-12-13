"""Rolling-origin (expanding window) backtesting harness."""
from __future__ import annotations

import copy

from .metrics import coverage, interval_width, mae, mase, pinball, rmse, smape
from .models import Forecaster


def rolling_origin(y: list[float], model: Forecaster, horizon: int = 12,
                   n_origins: int = 6, step: int = 6,
                   season: int = 12, alpha: float = 0.1) -> dict:
    """Expanding-window evaluation; model is deep-copied per origin."""
    first_cut = len(y) - horizon - step * (n_origins - 1)
    if first_cut < max(24, 2 * season):
        raise ValueError("series too short for requested origins/horizon")
    actual_all: list[float] = []
    pred_all: list[float] = []
    lower_all: list[float] = []
    upper_all: list[float] = []
    q10_all: list[float] = []
    q90_all: list[float] = []
    mases = []
    for k in range(n_origins):
        cut = first_cut + k * step
        train, test = y[:cut], y[cut:cut + horizon]
        m = copy.deepcopy(model).fit(train)
        point, lower, upper = m.predict_interval(horizon, alpha)
        actual_all += test
        pred_all += point
        lower_all += lower
        upper_all += upper
        q10_all += m.predict_quantile(horizon, 0.1)
        q90_all += m.predict_quantile(horizon, 0.9)
        mases.append(mase(test, point, train, season=max(1, season)))
    return {
        "model": model.name,
        "mae": mae(actual_all, pred_all),
        "rmse": rmse(actual_all, pred_all),
        "smape": smape(actual_all, pred_all),
        "mase": sum(mases) / len(mases),
        "coverage90": coverage(actual_all, lower_all, upper_all),
        "width90": interval_width(lower_all, upper_all),
        "pinball10": pinball(actual_all, q10_all, 0.1),
        "pinball90": pinball(actual_all, q90_all, 0.9),
        "n_points": len(actual_all),
    }


def benchmark(y: list[float], models: list[Forecaster], **kwargs
              ) -> list[dict]:
    """Backtest every model; rows sorted by MASE."""
    rows = []
    for m in models:
        try:
            rows.append(rolling_origin(y, m, **kwargs))
        except ValueError as exc:
            rows.append({"model": m.name, "error": str(exc)})
    ok = sorted((r for r in rows if "error" not in r),
                key=lambda r: r["mase"])
    bad = [r for r in rows if "error" in r]
    return ok + bad


def format_table(rows: list[dict]) -> str:
    """Markdown table from benchmark rows."""
    head = ("| Model | MAE | RMSE | sMAPE % | MASE | Cov90 | Width90 "
            "| Pinball .1/.9 |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    lines = [head]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['model']} | — | — | — | — | — | — | "
                         f"{r['error']} |")
        else:
            lines.append(
                f"| {r['model']} | {r['mae']:.3f} | {r['rmse']:.3f} | "
                f"{r['smape']:.2f} | {r['mase']:.3f} | "
                f"{r['coverage90']:.3f} | {r['width90']:.2f} | "
                f"{r['pinball10']:.3f}/{r['pinball90']:.3f} |")
    return "\n".join(lines)
