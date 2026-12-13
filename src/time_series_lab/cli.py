"""CLI: atillai-tslab benchmark|demo|forecast"""
from __future__ import annotations

import argparse
import csv
import sys

from .backtest import benchmark, format_table
from .data import DATASETS
from .decompose import decompose, flag_anomalies, seasonal_strength
from .models import default_models


def _benchmark(args: argparse.Namespace) -> int:
    for name, (gen, season) in DATASETS.items():
        y = gen()
        rows = benchmark(y, default_models(season), horizon=args.horizon,
                         n_origins=args.origins, step=6, season=season)
        print(f"\n## {name} (n={len(y)}, season={season}, "
              f"h={args.horizon}, origins={args.origins})\n")
        print(format_table(rows))
    return 0


def _demo(_args: argparse.Namespace) -> int:
    gen, season = DATASETS["trend+seasonal"]
    y = gen()
    parts = decompose(y, season)
    print(f"seasonal strength: {seasonal_strength(y, season):.3f}")
    print(f"remainder anomalies: {flag_anomalies(parts['remainder'])}")
    for model in default_models(season):
        m = model.fit(y)
        point, lower, upper = m.predict_interval(3)
        print(f"{m.name:16s} next3=" +
              " ".join(f"{p:.2f}" for p in point) +
              f"  90% PI step1 [{lower[0]:.2f}, {upper[0]:.2f}]")
    return 0


def _forecast(args: argparse.Namespace) -> int:
    with open(args.csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    values = []
    for row in rows:
        try:
            values.append(float(row[-1]))
        except (ValueError, IndexError):
            continue  # header / junk rows skipped
    if len(values) < 24:
        print("need >=24 numeric observations", file=sys.stderr)
        return 2
    models = {m.name: m for m in default_models(args.season)}
    if args.model not in models:
        print(f"unknown model; choose from {sorted(models)}",
              file=sys.stderr)
        return 2
    m = models[args.model].fit(values)
    point, lower, upper = m.predict_interval(args.horizon)
    print("step,forecast,lower90,upper90")
    for i, (p, lo, hi) in enumerate(zip(point, lower, upper), 1):
        print(f"{i},{p:.4f},{lo:.4f},{hi:.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atillai-tslab")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark", help="rolling-origin benchmark, all models")
    b.add_argument("--horizon", type=int, default=12)
    b.add_argument("--origins", type=int, default=6)
    b.set_defaults(fn=_benchmark)
    d = sub.add_parser("demo", help="decomposition + next-step forecasts")
    d.set_defaults(fn=_demo)
    f = sub.add_parser("forecast", help="forecast a CSV series (last column)")
    f.add_argument("csv")
    f.add_argument("--model", default="HoltWinters")
    f.add_argument("--season", type=int, default=12)
    f.add_argument("--horizon", type=int, default=12)
    f.set_defaults(fn=_forecast)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
