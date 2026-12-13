"""Time Series Forecasting Lab — from-scratch forecasters, stdlib only."""
from .backtest import benchmark, format_table, rolling_origin
from .data import ar_process, intermittent, regime_shift, trend_seasonal
from .decompose import acf, decompose, flag_anomalies, ljung_box, seasonal_strength
from .intervals import conformal_half_width, conformal_intervals, quantile
from .metrics import coverage, mae, mase, pinball, rmse, smape
from .models import (AR, SES, ARIMALite, Croston, Forecaster, Holt,
                     HoltWinters, LagRidge, Naive, SeasonalNaive, Theta,
                     default_models)

__version__ = "0.1.0"
__all__ = [name for name in dir() if not name.startswith("_")]
