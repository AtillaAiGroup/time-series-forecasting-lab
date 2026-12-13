# ETS family, Theta, Croston

- **Naive / SeasonalNaive** — baselines every model must beat; MASE is
  scaled by seasonal-naive error, so MASE < 1 means "beats the baseline".
- **SES** (ETS(A,N,N)) — level only; alpha by one-step SSE grid search.
- **Holt** (ETS(A,A,N)) — level + trend; **Holt-damped** multiplies the
  trend by phi^step, usually safer at long horizons.
- **HoltWinters** (ETS(A,A,A)) — additive seasonality; alpha/beta/gamma
  by grid search on one-step SSE. Needs ≥ 2 seasons.
- **Theta** — average of SES and half the linear trend; famously strong
  on M3-style data despite its simplicity.
- **Croston-SBA** — intermittent demand: smooths non-zero demand size
  and inter-arrival interval separately; SBA correction (1 − alpha/2)
  removes Croston's positive bias. Forecast is a constant rate.

All ETS smoothing parameters here are grid-searched, not likelihood
optimised — transparent and dependency-free, slightly less efficient
than full MLE (e.g. statsmodels). That trade-off is deliberate.
