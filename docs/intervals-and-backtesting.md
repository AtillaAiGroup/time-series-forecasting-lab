# Intervals, quantiles, backtesting

## Conformal intervals
`predict_interval(h, alpha)` uses the split-conformal half-width: the
ceil((n+1)(1−alpha))-th smallest absolute one-step residual, widened
by sqrt(step). Under exchangeability this guarantees marginal
coverage ≥ 1−alpha; time series violate exchangeability, so treat
coverage as empirical — the backtest reports it rather than assuming.

## Quantile forecasts
`predict_quantile(h, tau)` shifts the point forecast by the empirical
residual quantile. Scored with pinball loss at tau = 0.1 / 0.9.

## Rolling-origin backtesting
Expanding window, multiple origins, fixed horizon. Metrics: MAE,
RMSE, sMAPE, MASE (seasonal scaling), interval coverage/width,
pinball. One train/test split is not evidence; six origins is a
minimum, not a luxury.

## Diagnostics
`decompose` (STL-like additive), `seasonal_strength`, `acf`,
`ljung_box` on residuals, and MAD-based `flag_anomalies` on the
remainder/residuals.
