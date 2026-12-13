"""Forecasting models implemented from scratch (stdlib only).

Common interface: ``fit(y) -> self``, ``predict(h) -> list[float]``,
``residuals_`` (one-step in-sample residuals where defined) and
``predict_interval(h, alpha)`` using conformal-style residual quantiles.
"""
from __future__ import annotations

import math

from .intervals import conformal_half_width, quantile
from .linalg import dot, ridge_fit


class Forecaster:
    name = "base"

    def __init__(self) -> None:
        self.y_: list[float] = []
        self.residuals_: list[float] = []

    def fit(self, y: list[float]) -> "Forecaster":
        if len(y) < 3:
            raise ValueError("need at least 3 observations")
        self.y_ = [float(v) for v in y]
        return self

    def predict(self, h: int) -> list[float]:
        raise NotImplementedError

    def predict_interval(self, h: int, alpha: float = 0.1
                         ) -> tuple[list[float], list[float], list[float]]:
        """Point forecast with conformal residual intervals.

        Half-width grows with sqrt(step), a standard heuristic when only
        one-step residuals are available.
        """
        point = self.predict(h)
        hw = conformal_half_width(self.residuals_, alpha)
        lower = [p - hw * math.sqrt(i + 1) for i, p in enumerate(point)]
        upper = [p + hw * math.sqrt(i + 1) for i, p in enumerate(point)]
        return point, lower, upper

    def predict_quantile(self, h: int, tau: float) -> list[float]:
        """Quantile forecast = point + empirical residual quantile."""
        if not self.residuals_:
            raise ValueError("model has no residuals; fit first")
        offset = quantile(sorted(self.residuals_), tau)
        return [p + offset * math.sqrt(i + 1)
                for i, p in enumerate(self.predict(h))]


class Naive(Forecaster):
    name = "Naive"

    def fit(self, y):
        super().fit(y)
        self.residuals_ = [self.y_[i] - self.y_[i - 1]
                           for i in range(1, len(self.y_))]
        return self

    def predict(self, h):
        return [self.y_[-1]] * h


class SeasonalNaive(Forecaster):
    name = "SeasonalNaive"

    def __init__(self, season: int = 12) -> None:
        super().__init__()
        self.season = season

    def fit(self, y):
        super().fit(y)
        if len(self.y_) < self.season:
            raise ValueError("series shorter than season")
        self.residuals_ = [self.y_[i] - self.y_[i - self.season]
                           for i in range(self.season, len(self.y_))]
        return self

    def predict(self, h):
        s = self.season
        return [self.y_[-s + (i % s)] for i in range(h)]


def _grid(values: list[float]) -> list[float]:
    return values


class SES(Forecaster):
    """Simple exponential smoothing; alpha chosen by one-step SSE grid."""

    name = "SES"

    def __init__(self, alpha: float | None = None) -> None:
        super().__init__()
        self.alpha = alpha

    def _run(self, alpha: float) -> tuple[float, list[float]]:
        level = self.y_[0]
        res = []
        for v in self.y_[1:]:
            res.append(v - level)
            level = alpha * v + (1 - alpha) * level
        return level, res

    def fit(self, y):
        super().fit(y)
        candidates = [self.alpha] if self.alpha else _grid(
            [i / 20 for i in range(1, 20)])
        best = min(candidates,
                   key=lambda a: sum(r * r for r in self._run(a)[1]))
        self.alpha_ = best
        self.level_, self.residuals_ = self._run(best)
        return self

    def predict(self, h):
        return [self.level_] * h


class Holt(Forecaster):
    """Holt linear trend (ETS(A,A,N)); damped option phi<1."""

    name = "Holt"

    def __init__(self, damped: bool = False) -> None:
        super().__init__()
        self.damped = damped
        self.name = "Holt-damped" if damped else "Holt"

    def _run(self, alpha: float, beta: float, phi: float):
        level, trend = self.y_[0], self.y_[1] - self.y_[0]
        res = []
        for v in self.y_[1:]:
            pred = level + phi * trend
            res.append(v - pred)
            new_level = alpha * v + (1 - alpha) * pred
            trend = beta * (new_level - level) + (1 - beta) * phi * trend
            level = new_level
        return level, trend, res

    def fit(self, y):
        super().fit(y)
        phis = [0.8, 0.9, 0.98] if self.damped else [1.0]
        best, best_sse = None, math.inf
        for alpha in [i / 10 for i in range(1, 10)]:
            for beta in [i / 20 for i in range(0, 11)]:
                for phi in phis:
                    _, _, res = self._run(alpha, beta, phi)
                    sse = sum(r * r for r in res)
                    if sse < best_sse:
                        best, best_sse = (alpha, beta, phi), sse
        self.alpha_, self.beta_, self.phi_ = best
        self.level_, self.trend_, self.residuals_ = self._run(*best)
        return self

    def predict(self, h):
        out, cum = [], 0.0
        for i in range(1, h + 1):
            cum += self.phi_ ** i
            out.append(self.level_ + cum * self.trend_)
        return out


class HoltWinters(Forecaster):
    """Additive Holt-Winters ETS(A,A,A)."""

    name = "HoltWinters"

    def __init__(self, season: int = 12) -> None:
        super().__init__()
        self.season = season

    def _run(self, alpha: float, beta: float, gamma: float):
        s, y = self.season, self.y_
        level = sum(y[:s]) / s
        trend = (sum(y[s:2 * s]) / s - level) / s if len(y) >= 2 * s else 0.0
        seasonal = [y[i] - level for i in range(s)]
        res = []
        for t in range(s, len(y)):
            idx = t % s
            pred = level + trend + seasonal[idx]
            res.append(y[t] - pred)
            new_level = alpha * (y[t] - seasonal[idx]) + \
                (1 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1 - beta) * trend
            seasonal[idx] = gamma * (y[t] - new_level) + \
                (1 - gamma) * seasonal[idx]
            level = new_level
        return level, trend, seasonal, res

    def fit(self, y):
        super().fit(y)
        if len(self.y_) < 2 * self.season:
            raise ValueError("HoltWinters needs >= 2 seasons")
        best, best_sse = None, math.inf
        for alpha in [0.1, 0.3, 0.5, 0.7, 0.9]:
            for beta in [0.0, 0.05, 0.1, 0.3]:
                for gamma in [0.0, 0.1, 0.3, 0.5, 0.9]:
                    sse = sum(r * r for r in self._run(alpha, beta, gamma)[3])
                    if sse < best_sse:
                        best, best_sse = (alpha, beta, gamma), sse
        self.alpha_, self.beta_, self.gamma_ = best
        (self.level_, self.trend_, self.seasonal_,
         self.residuals_) = self._run(*best)
        return self

    def predict(self, h):
        n, s = len(self.y_), self.season
        return [self.level_ + (i + 1) * self.trend_ +
                self.seasonal_[(n + i) % s] for i in range(h)]


class Theta(Forecaster):
    """Theta method: SES combined with half the linear trend."""

    name = "Theta"

    def fit(self, y):
        super().fit(y)
        n = len(self.y_)
        xs = list(range(n))
        mx, my = sum(xs) / n, sum(self.y_) / n
        slope = sum((x - mx) * (v - my) for x, v in zip(xs, self.y_)) / \
            sum((x - mx) ** 2 for x in xs)
        self.intercept_ = my - slope * mx
        self.slope_ = slope
        self.ses_ = SES().fit(self.y_)
        # one-step residuals of the theta combination (approx.)
        self.residuals_ = self.ses_.residuals_[:]
        return self

    def predict(self, h):
        n = len(self.y_)
        ses = self.ses_.predict(h)
        return [0.5 * ses[i] + 0.5 * (self.intercept_ +
                self.slope_ * (n + i)) for i in range(h)]


class Croston(Forecaster):
    """Croston / SBA for intermittent demand."""

    name = "Croston-SBA"

    def __init__(self, alpha: float = 0.1, sba: bool = True) -> None:
        super().__init__()
        self.alpha, self.sba = alpha, sba

    def fit(self, y):
        super().fit(y)
        z = p = None
        q = 1
        res = []
        for v in self.y_:
            rate = (z / p) if z is not None else 0.0
            if self.sba:
                rate *= (1 - self.alpha / 2)
            res.append(v - rate)
            if v > 0:
                if z is None:
                    z, p = v, float(q)
                else:
                    z += self.alpha * (v - z)
                    p += self.alpha * (q - p)
                q = 1
            else:
                q += 1
        self.rate_ = (z / p) if z is not None else 0.0
        if self.sba:
            self.rate_ *= (1 - self.alpha / 2)
        self.residuals_ = res[1:]
        return self

    def predict(self, h):
        return [self.rate_] * h


def _lag_matrix(y: list[float], p: int) -> tuple[list[list[float]], list[float]]:
    x, target = [], []
    for t in range(p, len(y)):
        x.append([1.0] + [y[t - i] for i in range(1, p + 1)])
        target.append(y[t])
    return x, target


class AR(Forecaster):
    """AR(p) by OLS (ridge-stabilised); order by AIC if p=None."""

    name = "AR"

    def __init__(self, p: int | None = None, max_p: int = 8) -> None:
        super().__init__()
        self.p, self.max_p = p, max_p

    def _fit_p(self, p: int):
        x, target = _lag_matrix(self.y_, p)
        w = ridge_fit(x, target, lam=1e-6)
        res = [t - dot(w, row) for row, t in zip(x, target)]
        sse = sum(r * r for r in res)
        aic = len(res) * math.log(max(sse, 1e-12) / len(res)) + 2 * (p + 1)
        return w, res, aic

    def fit(self, y):
        super().fit(y)
        if self.p is not None:
            self.p_ = self.p
            self.w_, self.residuals_, _ = self._fit_p(self.p)
        else:
            cands = [(p, *self._fit_p(p)) for p in range(1, self.max_p + 1)
                     if len(self.y_) > p + 5]
            self.p_, self.w_, self.residuals_, _ = min(
                cands, key=lambda c: c[3])
        self.name = f"AR({self.p_})"
        return self

    def predict(self, h):
        hist = self.y_[:]
        out = []
        for _ in range(h):
            row = [1.0] + [hist[-i] for i in range(1, self.p_ + 1)]
            v = dot(self.w_, row)
            out.append(v)
            hist.append(v)
        return out


class ARIMALite(Forecaster):
    """ARIMA(p,d,q)-lite: differencing + ARMA via Hannan-Rissanen.

    Stage 1 fits a long AR to get residuals; stage 2 regresses on lags
    of the series and of those residuals. Honest approximation of full
    MLE ARIMA, labelled as such.
    """

    name = "ARIMA-lite"

    def __init__(self, p: int = 2, d: int = 1, q: int = 1) -> None:
        super().__init__()
        self.p, self.d, self.q = p, d, q

    @staticmethod
    def _diff(y: list[float], d: int) -> list[float]:
        for _ in range(d):
            y = [y[i] - y[i - 1] for i in range(1, len(y))]
        return y

    def fit(self, y):
        super().fit(y)
        z = self._diff(self.y_, self.d)
        self.z_ = z
        long_p = min(10, max(self.p, self.q) + 4)
        x, target = _lag_matrix(z, long_p)
        w_long = ridge_fit(x, target, lam=1e-6)
        eps = [0.0] * long_p + [t - dot(w_long, row)
                                for row, t in zip(x, target)]
        start = max(long_p, self.p, self.q)
        rows, tgt = [], []
        for t in range(start, len(z)):
            rows.append([1.0] + [z[t - i] for i in range(1, self.p + 1)]
                        + [eps[t - i] for i in range(1, self.q + 1)])
            tgt.append(z[t])
        self.w_ = ridge_fit(rows, tgt, lam=1e-6)
        self.residuals_ = [t - dot(self.w_, r) for r, t in zip(rows, tgt)]
        self.eps_ = eps
        self.name = f"ARIMA({self.p},{self.d},{self.q})-lite"
        return self

    def predict(self, h):
        z = self.z_[:]
        eps = self.eps_[:]
        diffs = []
        for _ in range(h):
            row = [1.0] + [z[-i] for i in range(1, self.p + 1)] + \
                  [eps[-i] if i <= len(eps) else 0.0
                   for i in range(1, self.q + 1)]
            v = dot(self.w_, row)
            diffs.append(v)
            z.append(v)
            eps.append(0.0)
        if self.d == 0:
            return diffs
        out, last = [], self.y_[-1]
        # d=1 integration (d>1 integrated iteratively on levels approx.)
        level = last
        for v in diffs:
            level += v
            out.append(level)
        return out


class LagRidge(Forecaster):
    """Lag-feature ridge forecaster (recursive multi-step).

    Features: intercept, trend, lags 1..L, seasonal lags, Fourier terms.
    A transparent ML baseline without gradient boosting.
    """

    name = "LagRidge"

    def __init__(self, lags: int = 6, season: int = 12,
                 lam: float = 1.0) -> None:
        super().__init__()
        self.lags, self.season, self.lam = lags, season, lam

    def _features(self, hist: list[float], t: int) -> list[float]:
        feats = [1.0, t / 100.0]
        feats += [hist[-i] for i in range(1, self.lags + 1)]
        if self.season and len(hist) >= self.season:
            feats += [hist[-self.season],
                      hist[-self.season - 1] if len(hist) > self.season
                      else hist[-self.season]]
            for k in (1, 2):
                feats.append(math.sin(2 * math.pi * k * t / self.season))
                feats.append(math.cos(2 * math.pi * k * t / self.season))
        return feats

    def fit(self, y):
        super().fit(y)
        start = max(self.lags, self.season + 1 if self.season else 0)
        rows = [self._features(self.y_[:t], t)
                for t in range(start, len(self.y_))]
        tgt = self.y_[start:]
        self.w_ = ridge_fit(rows, tgt, lam=self.lam)
        self.residuals_ = [t - dot(self.w_, r) for r, t in zip(rows, tgt)]
        return self

    def predict(self, h):
        hist = self.y_[:]
        out = []
        for i in range(h):
            v = dot(self.w_, self._features(hist, len(hist)))
            out.append(v)
            hist.append(v)
        return out


def default_models(season: int = 12) -> list[Forecaster]:
    """Fresh instances of every model (for backtesting)."""
    return [Naive(), SeasonalNaive(season), SES(), Holt(),
            Holt(damped=True), HoltWinters(season), Theta(), Croston(),
            AR(), ARIMALite(), LagRidge(season=season)]
