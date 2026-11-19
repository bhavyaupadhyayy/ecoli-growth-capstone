"""Side-by-side held-out scatter panels for any number of models, from prediction CSVs.

Each CSV needs columns actual and predicted; if it has a `set` column only the rows with set == "test" are plotted
(files from Ravi/Tyler: row, set, actual, predicted, fold). Format matches our slide scatters: log axes, black y = x
line, dashed lines at 1.5x above and below, "r, within 1.5x" in each title. Predictions are clipped at 0.05 for the plot.

Usage:
  python scripts/scatter_panels.py --panel "Bilinear ALS=als.csv" --panel "bilinear_gd=gd.csv" --out figures/panels.png \
      --title "All data, 80/20 split (116 held-out samples)"
Prints r, within 1.5x, MAE and slow-grower MAE (actual < 0.25/h) for each panel.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LIM = (0.05, 2)
SLOW = 0.25


def load_test(path):
    d = pd.read_csv(path)
    return d[d["set"] == "test"] if "set" in d.columns else d


def metrics(y, p):
    ok = p > 0
    ratio = np.where(ok, np.maximum(p, y) / np.where(ok, np.minimum(p, y), 1), np.inf)
    low = y < SLOW
    return dict(r=float(np.corrcoef(y, p)[0, 1]), within=float((ratio <= 1.5).mean()), mae=float(np.abs(p - y).mean()),
                slow_mae=float(np.abs(p - y)[low].mean()), n=len(y), n_slow=int(low.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", action="append", required=True, help='"Label=path/to/predictions.csv" (repeat for each model)')
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Held-out samples")
    A = ap.parse_args()
    items = [p.split("=", 1) for p in A.panel]
    fig, axs = plt.subplots(1, len(items), figsize=(4.6 * len(items), 4.6), squeeze=False)
    for ax, (label, path) in zip(axs[0], items):
        te = load_test(path)
        y, p = te.actual.values.astype(float), te.predicted.values.astype(float)
        m = metrics(y, p)
        print(f"{label:<34} n={m['n']} r={m['r']:.3f} within1.5x={m['within']:.1%} MAE={m['mae']:.3f} slowMAE={m['slow_mae']:.3f} (n slow {m['n_slow']})")
        ax.scatter(y, np.clip(p, LIM[0], None), s=14, c="#1f77b4", alpha=.7)
        ax.plot(LIM, LIM, "k-", lw=1)
        ax.plot(LIM, [v * 1.5 for v in LIM], "--", c="gray", lw=.8)
        ax.plot(LIM, [v / 1.5 for v in LIM], "--", c="gray", lw=.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(LIM); ax.set_ylim(LIM)
        ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")
        ax.set_title(f"{label}\nr = {m['r']:.2f}, within 1.5x: {m['within']:.0%}", fontsize=10)
    fig.suptitle(A.title, fontsize=11)
    fig.tight_layout()
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(A.out, dpi=150)
    print("wrote", A.out)


if __name__ == "__main__":
    main()
