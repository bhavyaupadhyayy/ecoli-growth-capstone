"""Ravi's lasso idea: does picking genes with lasso beat picking them by correlation?

Baumstark only, the same 10 held-out groups as every other result (group10 = GroupKFold(10) by experiment).
In every fold, genes are picked from the TRAINING rows only (src/preprocess.py, gene_method=...):
  corr25 / corr50   the 25 / 50 genes with the largest |correlation| with log growth
  lasso50           LassoCV on log growth (inner GroupKFold by experiment), nonzero genes, capped at 50
  lasso25           same, capped at 25
Each gene set is fed to two models, both fitted on log growth and scored on plain growth per hour:
  ridge   linear regression with a penalty, penalty picked by 3 inner group folds on the training strains
  ALS     our bilinear model (src/models/bilinear_als.py), 1 trait, genes only, default penalty
Baseline: predict the plain training average for every held-out strain.
Scores on the 255 out-of-group predictions: r, MAE, slow-grower MAE (real growth < 0.25/h).
Lasso can keep fewer genes than the cap, and can keep none (then correlation picks are used and the fold is
flagged); both are counted in the output so a "lasso" result is never silently a correlation result.

Usage:  python scripts/compare_gene_picking.py [--data data/Merged_Data_5.csv]
        python scripts/compare_gene_picking.py --synthetic     (smoke test on fake data, writes results/lasso_synthetic/)
Writes  results/lasso/gene_picking_comparison.json, folds.csv, figures/lasso_vs_correlation.png
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.bilinear_als import BilinearALS  # noqa: E402
from preprocess import Data, N_GROUPS, load_data, split_and_preprocess  # noqa: E402

LOW = 0.25
RIDGE_ALPHAS = np.logspace(-6, 3, 19)  # genes arrive scaled by 1/sqrt(n_genes), so the grid sits lower than usual
SETTINGS = [("corr25", "correlation", 25), ("corr50", "correlation", 50),
            ("lasso25", "lasso", 25), ("lasso50", "lasso", 50)]
MODELS = ["ridge", "ALS"]


def synthetic_data(n_strains=85, repeats=3, n_genes=4189, seed=0):
    """Fake Baumstark-shaped data (a few genes weakly drive growth) so the pipeline can be smoke-tested without the CSV."""
    rng = np.random.default_rng(seed)
    n = n_strains * repeats
    strain = np.repeat(np.arange(n_strains), repeats)
    base = rng.normal(size=(n_strains, n_genes))
    X = base[strain] + 0.3 * rng.normal(size=(n, n_genes))
    w = np.zeros(n_genes)
    w[:15] = rng.normal(0, 0.12, 15)
    y = np.exp(np.log(0.4) + (base[strain] @ w) + 0.15 * rng.normal(size=n_strains)[strain])
    info = pd.DataFrame({"row": np.arange(n), "experiment": [f"exp{s}" for s in strain], "lab": "Baum",
                         "strain": [f"s{s}" for s in strain], "growth_rate": y})
    return Data("baumstark", info, X, np.zeros((n, 1)), y, [f"g{i}" for i in range(n_genes)], ["medium"])


def ridge_predict(sp, log_y_tr, groups_tr):
    inner = list(GroupKFold(3).split(sp.X_gene_tr, log_y_tr, groups_tr))
    best, err = None, np.inf
    for a in RIDGE_ALPHAS:
        e = sum(np.sum((Ridge(alpha=a).fit(sp.X_gene_tr[i], log_y_tr[i]).predict(sp.X_gene_tr[o]) - log_y_tr[o]) ** 2)
                for i, o in inner)
        if e < err:
            best, err = a, e
    return Ridge(alpha=best).fit(sp.X_gene_tr, log_y_tr).predict(sp.X_gene_te)


def als_predict(sp, log_y_tr):
    none_tr, none_te = np.zeros((len(sp.X_gene_tr), 0)), np.zeros((len(sp.X_gene_te), 0))  # genes only, as in week 8
    return BilinearALS(num_traits=1, num_iterations=100).fit(sp.X_gene_tr, none_tr, log_y_tr).predict(sp.X_gene_te, none_te)


def r_of(a, p):
    return float(np.corrcoef(a, p)[0, 1]) if np.std(p) > 1e-12 else float("nan")


def score(p, y):
    low = y < LOW
    return dict(r=round(r_of(y, p), 3), mae=round(float(np.abs(p - y).mean()), 4),
                slow_mae=round(float(np.abs(p - y)[low].mean()), 4), bias=round(float((p - y).mean()), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "Merged_Data_5.csv"))
    ap.add_argument("--synthetic", action="store_true", help="smoke test on fake data; results go to results/lasso_synthetic/")
    A = ap.parse_args()
    out = ROOT / "results" / ("lasso_synthetic" if A.synthetic else "lasso")
    fig_dir = ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    data = synthetic_data() if A.synthetic else load_data("baumstark", og_csv_path=A.data)
    y = data.y
    groups = data.info["experiment"].astype(str).to_numpy()
    print(f"{'SYNTHETIC ' if A.synthetic else ''}Baumstark: {len(y)} samples, {len(set(groups))} experiments, "
          f"{len(data.genes)} genes, {int((y < LOW).sum())} slow-grower samples (< {LOW}/h)")

    preds = {f"{m}, {s}": np.zeros(len(y)) for m in MODELS for s, _, _ in SETTINGS}
    baseline = np.zeros(len(y))
    rows = []
    for fold in range(N_GROUPS):
        t0 = time.time()
        for name, method, n in SETTINGS:
            sp = split_and_preprocess(data, "group10", fold, top_genes=n, standardize_gr=False, gene_method=method)
            log_tr = np.log(sp.y_tr_og)
            mu, sd = log_tr.mean(), log_tr.std()
            z = (log_tr - mu) / sd
            g_tr = groups[sp.train]
            preds[f"ridge, {name}"][sp.test] = np.exp(ridge_predict(sp, z, g_tr) * sd + mu)
            preds[f"ALS, {name}"][sp.test] = np.exp(als_predict(sp, z) * sd + mu)
            baseline[sp.test] = sp.y_tr_og.mean()
            gi = sp.preprocessing_info["gene_selection"] or {}
            rows.append(dict(fold=fold, setting=name, n_genes_used=len(sp.genes), alpha=gi.get("alpha"),
                             lasso_survivors=gi.get("n_survivors"), lasso_fallback=gi.get("fallback")))
        print(f"fold {fold} done ({time.time() - t0:.0f}s)")

    res = {"baseline (training average)": score(baseline, y)}
    for k, p in preds.items():
        res[k] = score(p, y)
    folds = pd.DataFrame(rows)
    lasso = folds[folds.setting.str.startswith("lasso")]
    summary = {s: dict(mean_genes_used=round(float(g.n_genes_used.mean()), 1), min=int(g.n_genes_used.min()),
                       max=int(g.n_genes_used.max()), folds_with_zero_survivors=int(g.lasso_fallback.fillna(False).astype(bool).sum()))
               for s, g in lasso.groupby("setting")}
    json.dump({"scores": res, "lasso_selection": summary, "synthetic": A.synthetic}, open(out / "gene_picking_comparison.json", "w"), indent=1)
    folds.to_csv(out / "folds.csv", index=False)
    pd.DataFrame({"experiment": groups, "actual": y, "baseline": baseline, **preds}).to_csv(out / "oof_predictions.csv", index=False)

    base = res["baseline (training average)"]
    print(f"\n{'':<20}{'r':>8}{'MAE':>9}{'slow MAE':>10}")
    print(f"{'baseline (average)':<20}{'':>8}{base['mae']:>9.4f}{base['slow_mae']:>10.4f}")
    for k in preds:
        print(f"{k:<20}{res[k]['r']:>8.3f}{res[k]['mae']:>9.4f}{res[k]['slow_mae']:>10.4f}")
    print("\nlasso genes kept per fold:", json.dumps(summary))

    # bar chart: r, MAE, slow MAE; dashed line = predict the training average
    labels = [s for s, _, _ in SETTINGS]
    colors = {"ridge": "#4c9a6a", "ALS": "#3b6fb6"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (key, title, line) in zip(axes, [("r", "Correlation (higher is better)", None),
                                              ("mae", "Average error, 1/h (lower is better)", base["mae"]),
                                              ("slow_mae", "Slow growers (< 0.25/h) error, 1/h", base["slow_mae"])]):
        w = 0.38
        for j, m in enumerate(MODELS):
            ax.bar(np.arange(len(labels)) + (j - 0.5) * w, [res[f"{m}, {s}"][key] for s in labels], w, label=m, color=colors[m])
        if line is not None:
            ax.axhline(line, ls="--", color="k", lw=1, label="predict the average")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Gene picking: correlation vs lasso, Baumstark, 10 held-out groups" + (" (SYNTHETIC DATA)" if A.synthetic else ""))
    fig.tight_layout()
    path = out / "lasso_vs_correlation.png" if A.synthetic else fig_dir / "lasso_vs_correlation.png"
    fig.savefig(path, dpi=150)
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
