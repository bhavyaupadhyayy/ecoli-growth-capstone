"""Side-by-side held-out scatter panels for any number of models, from prediction CSVs.

Each CSV needs columns actual and predicted; if it has a `set` column only the rows with set == "test" are plotted
(files from Ravi/Tyler: row, set, actual, predicted, fold). Format matches our slide scatters: log axes, black y = x
line, dashed lines at 1.5x above and below, "r, within 1.5x" in each title. Predictions are clipped at 0.05 for the plot.

With --show-train, files that also have training rows (set == "train") show them as faint blue dots under the red
held-out dots, and the title adds the training r (same look as the single-model train vs held-out plots).

Usage:
  python scripts/scatter_panels.py --panel "Bilinear ALS=als.csv" --panel "bilinear_gd=gd.csv" --out figures/panels.png \
      --title "All data, 80/20 split (116 held-out samples)" [--show-train]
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


def load_split(path):
    """Returns (held-out rows, training rows or None)."""
    d = pd.read_csv(path)
    if "set" not in d.columns:
        return d, None
    tr = d[d["set"] == "train"]
    return d[d["set"] == "test"], (tr if len(tr) else None)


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
    ap.add_argument("--show-train", action="store_true", help="also plot training rows (blue) under the held-out rows (red)")
    A = ap.parse_args()
    items = [p.split("=", 1) for p in A.panel]
    fig, axs = plt.subplots(1, len(items), figsize=(4.6 * len(items), 4.6), squeeze=False)
    for ax, (label, path) in zip(axs[0], items):
        te, tr = load_split(path)
        y, p = te.actual.values.astype(float), te.predicted.values.astype(float)
        m = metrics(y, p)
        show_tr = A.show_train and tr is not None
        print(f"{label:<34} n={m['n']} r={m['r']:.3f} within1.5x={m['within']:.1%} MAE={m['mae']:.3f} slowMAE={m['slow_mae']:.3f} (n slow {m['n_slow']})")
        if show_tr:
            ax.scatter(tr.actual, np.clip(tr.predicted, LIM[0], None), s=10, c="#1f77b4", alpha=.25, zorder=2,
                       label=f"training (n={len(tr):,})")
            ax.scatter(y, np.clip(p, LIM[0], None), s=18, c="#d62728", alpha=.85, zorder=3, label=f"held-out (n={len(te)})")
            ax.legend(fontsize=8, frameon=False, loc="upper left")
        else:
            ax.scatter(y, np.clip(p, LIM[0], None), s=14, c="#1f77b4", alpha=.7)
        ax.plot(LIM, LIM, "k-", lw=1)
        ax.plot(LIM, [v * 1.5 for v in LIM], "--", c="gray", lw=.8)
        ax.plot(LIM, [v / 1.5 for v in LIM], "--", c="gray", lw=.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(LIM); ax.set_ylim(LIM)
        ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")
        if show_tr:
            r_tr = float(np.corrcoef(tr.actual, tr.predicted)[0, 1])
            ax.set_title(f"{label}\nheld-out r = {m['r']:.2f}, within 1.5x: {m['within']:.0%}   (training r = {r_tr:.2f})", fontsize=10)
        else:
            ax.set_title(f"{label}\nr = {m['r']:.2f}, within 1.5x: {m['within']:.0%}", fontsize=10)
    fig.suptitle(A.title, fontsize=11)
    fig.tight_layout()
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(A.out, dpi=150)
    print("wrote", A.out)


if __name__ == "__main__":
    main()
