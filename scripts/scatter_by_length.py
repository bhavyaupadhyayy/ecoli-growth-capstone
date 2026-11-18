"""Same scatter plot at several annealing lengths, side by side (the 11/9 "1M, 10M, 100M" slide).

Reads each run's test_predictions.csv, summary.json and config.json (written by ran_sa/run_ran_sa.py) and draws the
same format as the per-run scatter.png: log axes, black y = x line, dashed lines at 1.5x above and below, held-out
strains only. The title gives held-out r, outliers (outside 1.5x) and training r from summary.json.

Usage:  python scripts/scatter_by_length.py [--runs baumstark_k1_iter1M baumstark_k1_iter10M baumstark_k1_iter100M]
                                           [--out figures/annealing_scatter_by_length.png]
Run folders live in ran_sa/runs/. Use --title to change the overall title.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "ran_sa" / "runs"
LIM = (0.05, 2)


def label(n):
    return f"{n // 1_000_000_000}B" if n >= 1_000_000_000 else f"{n // 1_000_000}M" if n >= 1_000_000 else f"{n:,}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["baumstark_k1_iter1M", "baumstark_k1_iter10M", "baumstark_k1_iter100M"])
    ap.add_argument("--out", default=str(ROOT / "figures" / "annealing_scatter_by_length.png"))
    ap.add_argument("--title", default=None)
    A = ap.parse_args()

    fig, axes = plt.subplots(1, len(A.runs), figsize=(6.0 * len(A.runs), 5.2), squeeze=False)
    for ax, name in zip(axes[0], A.runs):
        run = RUNS / name
        te = pd.read_csv(run / "test_predictions.csv")
        res, cfg = json.load(open(run / "summary.json")), json.load(open(run / "config.json"))
        te = te[te.set == "test"] if "set" in te else te
        p = np.clip(te.predicted.values, LIM[0], None)
        ax.scatter(te.actual, p, s=16, c="#2F6F64", alpha=.8)
        ax.plot(LIM, LIM, "k-", lw=1)
        ax.plot(LIM, [v * 1.5 for v in LIM], "--", c="gray", lw=.8)
        ax.plot(LIM, [v / 1.5 for v in LIM], "--", c="gray", lw=.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(LIM); ax.set_ylim(LIM)
        ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")
        start = "ALS start" if cfg.get("init") == "als" else "random start"
        t = res["test"]
        ax.set_title(f"{label(cfg['iter'])} moves/cycle, {start}\n"
                     f"held-out strains: r = {t['r']:.2f}, outliers = {t['outliers']}/{t['n']}   (training r = {res['train']['r']:.2f})",
                     fontsize=10)
    names = ", ".join(label(json.load(open(RUNS / r / "config.json"))["iter"]) for r in A.runs)
    fig.suptitle(A.title or f"Ran's annealing on Baumstark, strains the model never saw: same plot at {names} moves", fontsize=11)
    fig.tight_layout()
    out = Path(A.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
