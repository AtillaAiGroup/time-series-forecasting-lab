# AR, ARIMA-lite, lag-feature ridge

- **AR(p)** — OLS on lagged values (ridge-stabilised at 1e-6); order by
  AIC when `p=None`. Recursive multi-step forecasts.
- **ARIMA(p,d,q)-lite** — differencing plus ARMA estimated by the
  Hannan–Rissanen two-stage procedure (long AR → residuals → regress
  on series lags and residual lags). This is an honest approximation
  of MLE ARIMA, labelled "-lite" everywhere; do not cite it as exact
  ARIMA estimation.
- **LagRidge** — transparent ML baseline: intercept, trend, lags 1..6,
  seasonal lags, Fourier terms (k=1,2), ridge penalty, recursive
  forecasting. No gradient boosting — coefficients stay inspectable,
  which matters when a client asks *why* the forecast moved.

Rule of thumb from the benchmark: ETS wins on smooth seasonal data,
AR/ARIMA-lite on stationary AR structure, LagRidge is competitive
everywhere but rarely best, Croston only makes sense for intermittent
series.
