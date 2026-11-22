"""Bilinear ALS on Baumstark (all genes, genes only, 1 trait): training AND held-out predictions, red/blue scatter.

Same setup as the week 8 "ALS, all genes" result (scripts/week8_genes.py): 10 held-out groups = GroupKFold(10) by experiment,
BilinearALS(k=1, n_iter=100) from src/model.py with no environment inputs, fitted on the fold's training strains and
predicting both the training rows (blue) and the held-out rows (red).

Writes  results/week8/als_train_test_predictions.csv   cols: row, set, actual, predicted, fold  (same format as Ravi's files)
        figures/bilinear_als_train_vs_test.png          training (blue) vs held-out (red), same style as the other scatters
Also checks the held-out predictions against results/week8/oof_predictions.csv ("ALS, all genes") when that file exists.

Usage:  python scripts/als_train_vs_test.py [--data data/Merged_Data_5.csv]      (about a minute; needs the data file)
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import BilinearALS, load  # noqa: E402

LIM = (0.05, 2)


def baumstark_rows(D):
    """Boolean mask of the Baumstark samples (255 samples, 85 experiments), found the same way as in week8_genes.py."""
    try:
        from labcolors import lab_name
        return (lab_name(D["GEO.accession"]) == "Baumstark").values
    except Exception:
        g = D.groupby("GEO.accession")["Experiment"].agg(["size", "nunique"])
        acc = g[(g["size"] == 255) & (g["nunique"] == 85)].index
        assert len(acc) == 1, f"couldn't find Baumstark by size; candidates:\n{g.sort_values('size').tail()}"
        return (D["GEO.accession"] == acc[0]).values


def run_als(X, y, groups, n_folds=10):
    """Per fold: fit ALS on training rows (genes only), predict training and held-out rows. Returns a long DataFrame."""
    rows = []
    for fold, (tr, te) in enumerate(GroupKFold(n_folds).split(X, y, groups)):
        none_tr, none_te = np.zeros((len(tr), 0)), np.zeros((len(te), 0))
        model = BilinearALS(k=1, n_iter=100).fit(X[tr], none_tr, y[tr])
        for name, idx, none in [("train", tr, none_tr), ("test", te, none_te)]:
            pred = model.predict(X[idx], none)
            rows.append(pd.DataFrame({"row": idx, "set": name, "actual": y[idx], "predicted": pred, "fold": fold}))
    return pd.concat(rows, ignore_index=True)


def plot(d, out_png):
    te, tr = d[d.set == "test"], d[d.set == "train"]
    r = lambda a, p: float(np.corrcoef(a, p)[0, 1])
    yt, pt = te.actual.values, np.clip(te.predicted.values, LIM[0], None)
    outliers = int((np.maximum(pt, yt) / np.minimum(pt, yt) > 1.5).sum())
    fig, ax = plt.subplots(figsize=(6.2, 5.5))
    ax.scatter(tr.actual, np.clip(tr.predicted, LIM[0], None), s=10, c="#1f77b4", alpha=.25, label=f"training (n={len(tr):,})", zorder=2)
    ax.scatter(yt, pt, s=18, c="#d62728", alpha=.85, label=f"held-out strains (n={len(te)})", zorder=3)
    ax.plot(LIM, LIM, "k-", lw=1)
    ax.plot(LIM, [v * 1.5 for v in LIM], "--", c="gray", lw=.8)
    ax.plot(LIM, [v / 1.5 for v in LIM], "--", c="gray", lw=.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(LIM); ax.set_ylim(LIM)
    ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title(f"Bilinear ALS (all genes), baumstark, 10 groups: training vs held-out\n"
                 f"held-out strains: r = {r(yt, pt):.2f}, outliers = {outliers}/{len(yt)}   (training r = {r(tr.actual, tr.predicted):.2f})",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    return r(yt, pt), r(tr.actual, tr.predicted)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "Merged_Data_5.csv"))
    A = ap.parse_args()
    D, X, _, y = load(A.data)
    b = baumstark_rows(D)
    Xb, yb, gb = X[b], y[b], D["Experiment"].values[b]
    assert len(yb) == 255 and len(set(gb)) == 85, (len(yb), len(set(gb)))
    d = run_als(Xb, yb, gb)
    out_csv = ROOT / "results" / "week8" / "als_train_test_predictions.csv"
    out_png = ROOT / "figures" / "bilinear_als_train_vs_test.png"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out_csv, index=False)
    r_test, r_train = plot(d, out_png)
    print(f"held-out r = {r_test:.3f}, training r = {r_train:.3f}")
    print("wrote", out_csv.relative_to(ROOT), "and", out_png.relative_to(ROOT))
    ref = ROOT / "results" / "week8" / "oof_predictions.csv"
    if ref.exists():
        old = pd.read_csv(ref).sort_values("row")
        new = d[d.set == "test"].sort_values("row")
        diff = np.abs(old["ALS, all genes"].values - new.predicted.values).max()
        print(f"max difference from the saved week 8 'ALS, all genes' predictions: {diff:.2e}  ({'matches' if diff < 1e-6 else 'DIFFERS: check settings'})")


if __name__ == "__main__":
    main()
