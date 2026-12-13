"""Seeded synthetic datasets (labelled synthetic; reproducible)."""
from __future__ import annotations

import math
import random


def trend_seasonal(n: int = 144, season: int = 12, seed: int = 42
                   ) -> list[float]:
    """Trend + two Fourier harmonics + AR(1) noise."""
    rng = random.Random(seed)
    y, noise = [], 0.0
    for t in range(n):
        noise = 0.6 * noise + rng.gauss(0, 1.5)
        y.append(50 + 0.25 * t
                 + 8 * math.sin(2 * math.pi * t / season)
                 + 3 * math.cos(4 * math.pi * t / season)
                 + noise)
    return y


def intermittent(n: int = 156, seed: int = 7) -> list[float]:
    """Intermittent demand: many zeros, Poisson-like bursts."""
    rng = random.Random(seed)
    y = []
    for _ in range(n):
        if rng.random() < 0.35:
            y.append(float(rng.randint(1, 12)))
        else:
            y.append(0.0)
    return y


def regime_shift(n: int = 160, seed: int = 11) -> list[float]:
    """Level + variance shift halfway, mild seasonality."""
    rng = random.Random(seed)
    y = []
    for t in range(n):
        level = 30.0 if t < n // 2 else 48.0
        sigma = 1.0 if t < n // 2 else 3.0
        y.append(level + 4 * math.sin(2 * math.pi * t / 12)
                 + rng.gauss(0, sigma))
    return y


def ar_process(n: int = 200, phi: tuple[float, ...] = (0.7, -0.2),
               seed: int = 3) -> list[float]:
    rng = random.Random(seed)
    y = [0.0] * len(phi)
    for _ in range(n - len(phi)):
        y.append(10 + sum(p * (y[-i - 1] - 10)
                          for i, p in enumerate(phi)) + rng.gauss(0, 1))
    return y


DATASETS = {
    "trend+seasonal": (trend_seasonal, 12),
    "intermittent": (intermittent, 1),
    "regime-shift": (regime_shift, 12),
    "AR(2)": (ar_process, 1),
}
