#!/usr/bin/env python3
"""Baumstark gene-subset comparison using the team's existing BilinearALS.

Run from any working directory; this script locates the repository root via src/model.py.
No repository data or model files are modified. See the accompanying README.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def repo_root() -> Path:
    for candidate in [Path(__file__).resolve(), *Path(__file__).resolve().parents]:
        if (candidate / "src" / "model.py").is_file():
            return candidate
    raise FileNotFoundError("Could not locate repository root containing src/model.py; place script under scripts/gene_subset/.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", type=Path, default=None, help="Merged_Data_5.csv; defaults to <repo>/data/Merged_Data_5.csv")
    p.add_argument("--splits-csv", type=Path, help="Optional official split file: columns fold,experiment,split; see README")
    p.add_argument("--n-splits", type=int, default=10, help="Provisional GroupKFold count when --splits-csv is absent")
    p.add_argument("--models", nargs="+", choices=("full", "top", "aden"), default=["full", "top"])
    p.add_argument("--top-n", type=int, default=50)
    p.add_argument("--aden-genes", type=Path, help="TXT/CSV list of gene names, required when --models contains aden")
    p.add_argument("--missing", choices=("zero", "median"), default="zero", help="Zero matches existing model.load fill convention; median fits training fold only")
    p.add_argument("--lam-g", type=float, default=10.0)
    p.add_argument("--lam-e", type=float, default=1.0)
    p.add_argument("--traits", type=int, default=1)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--slow-threshold", type=float, default=0.25)
    p.add_argument("--out", type=Path, help="Output folder; defaults to a new timestamped results/gene_subset/run_... folder")
    p.add_argument("--plots", action="store_true", help="Generate plots (requires matplotlib)")
    return p.parse_args()


def read_baumstark(data_path: Path):
    """Use same raw column blocks and lab mapping as src/model.py + scripts/penalty_check.py."""
    raw = pd.read_csv(data_path, low_memory=False)
    columns = list(raw.columns)
    for k in ("Gene_Start", "Gene_End", "Experiment", "GEO.accession", "Growth.rate..1.h."):
        if k not in raw.columns:
            raise ValueError(f"Missing required column: {k}")
    gene_columns = columns[columns.index("Gene_Start") + 1: columns.index("Gene_End")]
    if not gene_columns:
        raise ValueError("No genes between Gene_Start and Gene_End")

    # Import the team's established label mapping; do not guess GEO accessions.
    root = repo_root()
    sys.path.insert(0, str(root / "src"))
    from labcolors import lab_name

    labels = np.asarray(lab_name(raw["GEO.accession"]))
    mask = labels == "Baumstark"
    d = raw.loc[mask].reset_index(drop=True)
    if d.empty:
        raise ValueError("No Baumstark records found; check data and labcolors.py")
    X = d[gene_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(d["Growth.rate..1.h."], errors="coerce").to_numpy(dtype=float)
    groups = d["Experiment"].astype(str).str.strip().to_numpy()
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Target growth values must be finite and positive (team's ALS uses log target)")
    if (groups == "").any() or pd.isna(d["Experiment"]).any():
        raise ValueError("Missing experiment IDs; cannot guarantee grouped splits")
    if np.isinf(X).any():
        raise ValueError("Infinite gene value found")
    if len(set(gene_columns)) != len(gene_columns):
        raise ValueError("Duplicate gene column names; feature selection requires unique identifiers")
    return X, y, groups, np.asarray(gene_columns, dtype=str), d


def fold_splits(groups: np.ndarray, csv_path: Path | None, n_splits: int):
    n = len(groups)
    if csv_path is None:
        if n_splits < 2 or n_splits > len(set(groups)):
            raise ValueError("n-splits must be between 2 and the number of experiments")
        dummy = np.zeros((n, 1))
        return [(f"fold_{i:02d}", tr, te) for i, (tr, te) in
                enumerate(GroupKFold(n_splits=n_splits).split(dummy, groups=groups), 1)]

    splits = pd.read_csv(csv_path, dtype=str)
    needed = {"fold", "experiment", "split"}
    if not needed.issubset(splits.columns):
        raise ValueError("Official split CSV must contain fold,experiment,split columns")
    splits = splits[["fold", "experiment", "split"]].dropna().copy()
    splits["experiment"] = splits["experiment"].str.strip()
    splits["split"] = splits["split"].str.strip().str.lower().replace({"training": "train", "testing": "test", "validation": "test", "val": "test"})
    if (~splits["split"].isin(["train", "test"])).any():
        raise ValueError("split values must be train/test")
    if splits.duplicated(["fold", "experiment"]).any():
        raise ValueError("Duplicate fold/experiment in split CSV")
    actual = set(groups)
    unknown = set(splits["experiment"]) - actual
    if unknown:
        raise ValueError(f"Unknown experiment IDs in split CSV: {sorted(unknown)[:10]}")
    folds = []
    for fold, part in splits.groupby("fold", sort=False):
        test_ids = set(part.loc[part.split == "test", "experiment"])
        train_ids = set(part.loc[part.split == "train", "experiment"])
        if not test_ids or not train_ids:
            raise ValueError(f"{fold}: split file must explicitly declare nonempty train and test experiment lists")
        if train_ids & test_ids:
            raise ValueError(f"{fold}: train/test experiment overlap")
        if train_ids | test_ids != actual:
            raise ValueError(f"{fold}: every Baumstark experiment must be assigned train or test")
        tr = np.flatnonzero(np.isin(groups, list(train_ids)))
        te = np.flatnonzero(np.isin(groups, list(test_ids)))
        folds.append((str(fold), tr, te))
    if not folds:
        raise ValueError("No folds in split file")
    return folds


def impute(X_train, X_test, method):
    if method == "zero":
        return np.nan_to_num(X_train, nan=0.0), np.nan_to_num(X_test, nan=0.0)
    med = np.nanmedian(X_train, axis=0)
    med[~np.isfinite(med)] = 0.0
    a = np.where(np.isnan(X_train), med[None, :], X_train)
    b = np.where(np.isnan(X_test), med[None, :], X_test)
    return a, b


def top_gene_indices(X_train, y_train, num):
    """Vectorized absolute Pearson correlation (training samples only)."""
    if num < 1 or num > X_train.shape[1]:
        raise ValueError("top-n must be between 1 and available genes")
    centered_x = X_train - X_train.mean(axis=0)
    log_y = np.log(y_train)
    centered_y = log_y - log_y.mean()
    denominator = np.sqrt(np.sum(centered_x ** 2, axis=0) * np.sum(centered_y ** 2))
    scores = np.divide(centered_x.T @ centered_y, denominator, out=np.zeros(X_train.shape[1]), where=denominator > 1e-12)
    abs_scores = np.abs(scores)
    # deterministic tie-break by input column order
    selected = np.lexsort((np.arange(len(abs_scores)), -abs_scores))[:num]
    return selected, scores


def read_aden_list(path):
    if path.suffix.lower() in (".txt", ".tsv"):
        if path.suffix.lower() == ".txt":
            values = path.read_text(encoding="utf-8").splitlines()
        else:
            table = pd.read_csv(path, sep="\t", dtype=str)
            key = next((c for c in table if c.lower() in ("gene", "gene_id", "gene_name")), table.columns[0])
            values = table[key].tolist()
    else:
        table = pd.read_csv(path, dtype=str)
        key = next((c for c in table if c.lower() in ("gene", "gene_id", "gene_name")), table.columns[0])
        values = table[key].tolist()
    names = [str(s).strip() for s in values if pd.notna(s) and str(s).strip() and not str(s).strip().startswith("#")]
    if not names:
        raise ValueError("Aden gene list is empty")
    return list(dict.fromkeys(names))


def safe_pearson(y, p):
    if len(y) < 2 or np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return np.nan
    return float(np.corrcoef(y, p)[0, 1])


def evaluate(df, slow_cutoff):
    y = df.actual.to_numpy(float)
    p = df.predicted.to_numpy(float)
    abs_error = np.abs(y - p)
    slow = y < slow_cutoff
    ratio = np.maximum(y, np.maximum(p, 1e-6)) / np.minimum(y, np.maximum(p, 1e-6))
    return dict(n_predictions=int(len(df)), n_experiments=int(df.experiment.nunique()),
                pearson_r=safe_pearson(y, p), mae=float(abs_error.mean()),
                rmse=float(np.sqrt(np.mean((y - p)**2))),
                mean_bias=float((p - y).mean()),
                within_1_5x=float(np.mean(ratio <= 1.5)),
                slow_n=int(slow.sum()),
                slow_mae=float(abs_error[slow].mean()) if slow.any() else np.nan,
                slow_mean_actual=float(y[slow].mean()) if slow.any() else np.nan,
                slow_mean_predicted=float(p[slow].mean()) if slow.any() else np.nan)


def make_plots(pred, metrics, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    destination.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, len(pred.model.unique()), figsize=(5 * len(pred.model.unique()), 4.5), squeeze=False)
    for ax, (name, block) in zip(axs[0], pred.groupby("model", sort=False)):
        ax.scatter(block.actual, block.predicted, s=15, alpha=.65)
        extrema = [min(block.actual.min(), block.predicted.min()), max(block.actual.max(), block.predicted.max())]
        ax.plot(extrema, extrema, "k--", linewidth=1)
        ax.set_xlabel("Actual growth (/h)"); ax.set_ylabel("Predicted growth (/h)")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(destination / "observed_vs_predicted.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(metrics.model, metrics.mae)
    ax.set_ylabel("Held-out MAE (/h)"); ax.set_title("Gene subset comparison")
    fig.tight_layout(); fig.savefig(destination / "mae_comparison.png", dpi=150); plt.close(fig)


def main():
    args = parse_args()
    root = repo_root()
    sys.path.insert(0, str(root / "src"))
    from model import BilinearALS

    data = args.data or root / "data" / "Merged_Data_5.csv"
    if not data.exists():
        raise FileNotFoundError(f"Dataset missing: {data}. See data/README.md")
    X, y, groups, genes, _ = read_baumstark(data)
    folds = fold_splits(groups, args.splits_csv, args.n_splits)
    if args.top_n > X.shape[1]:
        raise ValueError("top-n larger than available genes")
    if "aden" in args.models and not args.aden_genes:
        raise ValueError("--aden-genes required when using aden model")
    aden_indices = None
    unmatched = []
    if "aden" in args.models:
        desired = read_aden_list(args.aden_genes)
        index = {x: i for i, x in enumerate(genes)}
        aden_indices = np.array([index[x] for x in desired if x in index], dtype=int)
        unmatched = [x for x in desired if x not in index]
        if not len(aden_indices):
            raise ValueError("None of Aden's genes match current gene columns; check identifier system")
        print(f"Aden genes: {len(aden_indices)} matched, {len(unmatched)} unmatched")
    out = args.out or (root / "results" / "gene_subset" / f"run_{datetime.now():%Y%m%d_%H%M%S}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output folder already contains files: {out}. Choose a new --out directory")
    out.mkdir(parents=True, exist_ok=True)
    predictions, selections, fold_metrics, fold_assignments = [], [], [], []
    for fold_id, tr, te in folds:
        if np.intersect1d(groups[tr], groups[te]).size:
            raise AssertionError("Data leakage: experiment appears in both train and test")
        Xt, Xv = impute(X[tr], X[te], args.missing)
        top_idx, correlations = top_gene_indices(Xt, y[tr], args.top_n)
        for idx in top_idx:
            selections.append(dict(fold=fold_id, model="top", gene=genes[idx], correlation=float(correlations[idx]), abs_correlation=float(abs(correlations[idx]))))
        for row in tr:
            fold_assignments.append(dict(fold=fold_id, experiment=groups[row], row_in_baumstark=int(row), split="train"))
        for row in te:
            fold_assignments.append(dict(fold=fold_id, experiment=groups[row], row_in_baumstark=int(row), split="test"))
        for name in args.models:
            index = np.arange(len(genes)) if name == "full" else top_idx if name == "top" else aden_indices
            # Keep Baumstark gene-only convention: zero environmental features, with model's bias term.
            Yt = np.empty((len(tr), 0)); Yv = np.empty((len(te), 0))
            model = BilinearALS(k=args.traits, lam_g=args.lam_g, lam_e=args.lam_e,
                                n_iter=args.iterations, seed=args.seed)
            model.fit(Xt[:, index], Yt, y[tr])
            predicted = np.asarray(model.predict(Xv[:, index], Yv), dtype=float)
            if not np.isfinite(predicted).all():
                raise ValueError(f"Nonfinite predictions for {name}, {fold_id}")
            rows = pd.DataFrame(dict(model=name, fold=fold_id, row_in_baumstark=te,
                                     experiment=groups[te], actual=y[te], predicted=predicted))
            predictions.append(rows)
            fold_metrics.append(dict(model=name, fold=fold_id, n_genes=len(index), **evaluate(rows, args.slow_threshold)))
            print(f"{fold_id:>10} {name:>6}: {len(index):>4} genes, {len(te):>3} test rows, MAE={fold_metrics[-1]['mae']:.4f}")

    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(selections).to_csv(out / "selected_top_genes_by_fold.csv", index=False)
    pd.DataFrame(fold_assignments).to_csv(out / "split_assignments.csv", index=False)
    pd.DataFrame(fold_metrics).to_csv(out / "fold_metrics.csv", index=False)
    rows = []
    for name, block in pred.groupby("model", sort=False):
        counts = block.row_in_baumstark.value_counts()
        complete = len(counts) == len(y) and (counts == 1).all()
        # Repeated 80/20 splits do not yield a single out-of-fold prediction per sample.
        # For these, summary is explicitly marked repeated_test_rows, not OOF.
        rows.append(dict(model=name, evaluation="out_of_fold" if complete else "repeated_or_partial_test",
                         n_genes=(len(genes) if name == "full" else args.top_n if name == "top" else len(aden_indices)),
                         **evaluate(block, args.slow_threshold)))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "comparison.csv", index=False)
    if unmatched:
        (out / "aden_unmatched_genes.txt").write_text("\n".join(unmatched) + "\n", encoding="utf-8")
    manifest = dict(dataset=str(data), n_baumstark_samples=int(len(y)), n_experiments=len(set(groups)),
                    n_gene_columns=int(X.shape[1]), fold_source=str(args.splits_csv) if args.splits_csv else "PROVISIONAL sklearn GroupKFold",
                    n_folds=len(folds), models=args.models, gene_selection="abs(Pearson(training gene, training growth)); per fold",
                    missing_handling=args.missing, model="src/model.py::BilinearALS", environment="genes only; Y shape=(n,0)",
                    lam_g=args.lam_g, lam_e=args.lam_e, traits=args.traits, iterations=args.iterations,
                    seed=args.seed, top_n=args.top_n, slow_threshold=args.slow_threshold,
                    aden_gene_list=str(args.aden_genes) if args.aden_genes else None,
                    aden_caution="Aden list may have target leakage if derived from these same held-out experiments. Exploratory unless independently sourced.",
                    default_full_gene_missing="zero (matches existing model.load); median option is training-only")
    (out / "run_config.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.plots:
        make_plots(pred, summary, out / "figures")
    print("\nRESULTS:\n" + summary.to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
