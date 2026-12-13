"""Quickstart: forecast + conformal interval + backtest one model."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from time_series_lab import HoltWinters, rolling_origin, trend_seasonal

y = trend_seasonal()
model = HoltWinters(season=12).fit(y)
point, lower, upper = model.predict_interval(6, alpha=0.1)
for i, (p, lo, hi) in enumerate(zip(point, lower, upper), 1):
    print(f"step {i}: {p:7.2f}  90% PI [{lo:7.2f}, {hi:7.2f}]")

row = rolling_origin(y, HoltWinters(12), horizon=12, n_origins=6,
                     step=6, season=12)
print(f"\nbacktest MASE={row['mase']:.3f} sMAPE={row['smape']:.2f}% "
      f"coverage90={row['coverage90']:.3f}")
