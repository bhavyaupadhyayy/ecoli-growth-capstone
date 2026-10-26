"""Compare ALS vs Ran-style simulated annealing on Baumstark-only observations.

Usage:
    python evaluate_baumstark_sa.py /path/to/Merged_Data_5.csv
    python evaluate_baumstark_sa.py /path/to/Merged_Data_5.csv --iters 200000 --restarts 3

The script filters Author to Baumstark (case-insensitive substring match), then
uses identical experiment-grouped outer folds, latent rank, ridge penalties, and
metrics for ALS and SA. Ridge penalties are selected by ALS inner CV and then
held fixed for SA so the comparison primarily tests the optimizer.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import load, BilinearALS, metrics
from sa_model import BilinearSA

GRID = list(itertools.product([1, 10, 100, 1000], [0.1, 1, 10]))


def choose_lambdas(X, Y, y, groups, k):
    unique_groups = np.unique(groups)
    n_inner = min(3, len(unique_groups))
    if n_inner < 2:
        raise ValueError("Need at least two distinct Experiment groups in each training fold.")
    inner = GroupKFold(n_splits=n_inner)
    best, best_score = None, np.inf
    for lam_g, lam_e in GRID:
        errs = []
        for a, b in inner.split(X, y, groups):
            m = BilinearALS(k=k, lam_g=lam_g, lam_e=lam_e).fit(X[a], Y[a], y[a])
            p = np.clip(m.predict(X[b], Y[b]), 1e-3, None)
            errs.append(np.mean((np.log(p) - np.log(y[b])) ** 2))
        score = float(np.mean(errs))
        if score < best_score:
            best, best_score = (lam_g, lam_e), score
    return best, best_score


def fit_best_sa(X, Y, y, k, lam_g, lam_e, iters, restarts, seed):
    best = None
    for j in range(restarts):
        m = BilinearSA(
            k=k,
            lam_g=lam_g,
            lam_e=lam_e,
            n_iter=iters,
            seed=seed + j,
        ).fit(X, Y, y)
        if best is None or m.best_loss_ < best.best_loss_:
            best = m
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="Path to Ran's merged CSV (for example Merged_Data_5.csv)")
    ap.add_argument("--lab", default="Baumstark", help="Case-insensitive substring matched against Author")
    ap.add_argument("--folds", type=int, default=5, help="Outer GroupKFold count (grouped by Experiment)")
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3], help="Latent ranks to compare")
    ap.add_argument("--iters", type=int, default=50000, help="SA proposals per restart")
    ap.add_argument("--restarts", type=int, default=3, help="Independent SA restarts per outer fold")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-prefix", default="baumstark_sa")
    args = ap.parse_args()

    d, X, Y, y = load(args.data)
    if "Author" not in d.columns:
        raise KeyError("Expected an 'Author' column in the merged dataset.")

    mask = d["Author"].astype(str).str.contains(args.lab, case=False, na=False).values
    if not np.any(mask):
        examples = sorted(d["Author"].dropna().astype(str).unique())[:30]
        raise ValueError(
            f"No Author matched {args.lab!r}. First available Author values: {examples}"
        )
    d, X, Y, y = d.loc[mask].reset_index(drop=True), X[mask], Y[mask], y[mask]

    if np.any(y <= 0):
        keep = y > 0
        print(f"Dropping {np.sum(~keep)} non-positive growth-rate rows because both models use log(y).")
        d, X, Y, y = d.loc[keep].reset_index(drop=True), X[keep], Y[keep], y[keep]

    groups = d["Experiment"].astype(str).values
    n_groups = len(np.unique(groups))
    n_splits = min(args.folds, n_groups)
    if n_splits < 2:
        raise ValueError(f"Baumstark subset has only {n_groups} distinct Experiment group(s).")

    print(f"Matched lab rows: {len(d)}")
    print(f"Distinct experiments: {n_groups}")
    print("Matched Author values:", sorted(d["Author"].astype(str).unique()))

    cv = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    rows = []
    predictions = {"actual": y}
    fold_assign = np.full(len(y), -1, dtype=int)

    for k in args.ranks:
        als_oof = np.zeros_like(y, dtype=float)
        sa_oof = np.zeros_like(y, dtype=float)
        fold_hyper = []

        for fold, (tr, te) in enumerate(cv):
            fold_assign[te] = fold
            (lam_g, lam_e), inner_score = choose_lambdas(X[tr], Y[tr], y[tr], groups[tr], k)
            print(
                f"k={k} fold={fold+1}/{n_splits}: lam_g={lam_g}, lam_e={lam_e}, "
                f"inner_log_mse={inner_score:.5g}",
                flush=True,
            )

            als = BilinearALS(k=k, lam_g=lam_g, lam_e=lam_e, seed=args.seed + fold).fit(
                X[tr], Y[tr], y[tr]
            )
            als_oof[te] = als.predict(X[te], Y[te])

            sa = fit_best_sa(
                X[tr], Y[tr], y[tr], k, lam_g, lam_e,
                args.iters, args.restarts, args.seed + 1000 * (fold + 1) + 100 * k,
            )
            sa_oof[te] = sa.predict(X[te], Y[te])
            fold_hyper.append(
                dict(fold=fold, k=k, lam_g=lam_g, lam_e=lam_e,
                     inner_log_mse=inner_score, sa_train_loss=sa.best_loss_)
            )

        for name, pred in [("ALS", als_oof), ("simulated annealing", sa_oof)]:
            row = dict(lab=args.lab, split="experiment", rank=k, optimizer=name, **metrics(y, pred))
            rows.append(row)
            print(row, flush=True)

        predictions[f"ALS_k{k}"] = als_oof
        predictions[f"SA_k{k}"] = sa_oof

        with open(f"{args.output_prefix}_k{k}_folds.json", "w", encoding="utf-8") as f:
            json.dump(fold_hyper, f, indent=2)

    predictions["fold"] = fold_assign
    predictions["Experiment"] = groups
    predictions["Author"] = d["Author"].astype(str).values

    results_path = f"{args.output_prefix}_results.csv"
    oof_path = f"{args.output_prefix}_oof.csv"
    pd.DataFrame(rows).to_csv(results_path, index=False)
    pd.DataFrame(predictions).to_csv(oof_path, index=False)
    print(f"Saved {results_path}")
    print(f"Saved {oof_path}")


if __name__ == "__main__":
    main()
