"""Tiny dense linear algebra: Gaussian elimination and ridge regression."""
from __future__ import annotations


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve Ax=b by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            m[piv][col] = 1e-12
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / m[i][i]
    return x


def ridge_fit(x: list[list[float]], y: list[float], lam: float = 1.0,
              penalize_intercept: bool = False) -> list[float]:
    """Ridge regression via normal equations. First column is the intercept."""
    p = len(x[0])
    a = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for row, yi in zip(x, y):
        for i in range(p):
            b[i] += row[i] * yi
            for j in range(p):
                a[i][j] += row[i] * row[j]
    for i in range(p):
        if i == 0 and not penalize_intercept:
            continue
        a[i][i] += lam
    return solve(a, b)


def dot(w: list[float], x: list[float]) -> float:
    return sum(wi * xi for wi, xi in zip(w, x))
