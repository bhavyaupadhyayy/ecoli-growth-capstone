#!/usr/bin/env python3
"""Method 2b: grouped out-of-fold comparisons of ridge, EBM, and (optional) ALS.

Reuses src/splits.py so group folds, gene selection, and preprocessing follow
team convention. ALL gene choices use outer-training data only.

EBM is an additive nonlinear *benchmark*, not a direct nonlinear Gx/Ey model.
This is an exploratory fixed-hyperparameter comparison, not nested model selection.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
try:
    from splits import Data, get_split, load_data, split_indices, top_genes
    from model import BilinearALS
except ImportError as exc:
    raise SystemExit(
        'Run this script inside your ecoli-growth-capstone repository, with '
        'src/splits.py and src/model.py available.'
    ) from exc


def synthetic_data(seed=7):
    """Small self-contained test dataset; never mistaken for biological results."""
    rng = np.random.default_rng(seed)
    n_groups, reps, n_genes = 20, 3, 24
    groups = np.repeat(np.arange(n_groups), reps)
    X = rng.normal(size=(len(groups), n_genes))
    group_effect = rng.normal(0, 0.06, size=n_groups)
    t = (-0.8 + 0.19 * np.maximum(X[:, 0] - 0.1, 0)
         - 0.14 * X[:, 1] + group_effect[groups]
         + rng.normal(0, 0.04, size=len(groups)))
    y = np.exp(t)
    info = pd.DataFrame({'row': np.arange(len(groups)),
                         'Experiment': groups,
                         'GEO.accession': 'Baumstark_synthetic',
                         'Strain': 'synthetic', 'growth': y})
    return Data('synthetic', info, X, np.zeros((len(groups), 0)), y,
                [f'gene_{i}' for i in range(n_genes)], [])


def make_estimator(name, seed):
    if name == 'ridge':
        return Ridge(alpha=10.0)
    if name == 'ebm':
        try:
            from interpret.glassbox import ExplainableBoostingRegressor
        except ImportError as exc:
            raise SystemExit(
                'EBM requested but interpret-core is not installed. Run '
                '`python -m pip install interpret-core` in your environment.'
            ) from exc
        # No random validation of replicates; bounded boosting without early stop.
        return ExplainableBoostingRegressor(
            interactions=0, validation_size=0, outer_bags=1,
            max_bins=32, min_samples_leaf=8, learning_rate=0.02,
            max_rounds=300, smoothing_rounds=0,
            n_jobs=1, random_state=seed,
        )
    if name == 'als':
        return BilinearALS(k=1, lam_g=10.0, lam_e=1.0,
                           n_iter=100, log_target=True, seed=0)
    raise ValueError(name)


def score(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    if y.size == 0 or y.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError('Predictions are missing or non-finite')
    slow = y < 0.25
    corr = float(np.corrcoef(y, pred)[0, 1]) if np.std(y) > 1e-12 and np.std(pred) > 1e-12 else float('nan')
    return {
        'n_predictions': int(len(y)),
        'pearson_r': corr,
        'mae': float(np.mean(np.abs(y - pred))),
        'rmse': float(np.sqrt(np.mean((y - pred)**2))),
        'mean_bias': float(np.mean(pred - y)),
        'slow_n': int(slow.sum()),
        'slow_mae': float(np.mean(np.abs(y[slow] - pred[slow]))) if slow.any() else float('nan'),
        'slow_mean_actual': float(np.mean(y[slow])) if slow.any() else float('nan'),
        'slow_mean_predicted': float(np.mean(pred[slow])) if slow.any() else float('nan'),
    }


def plot_summaries(preds, comparison, out_dir):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for (model, n_genes), part in preds.groupby(['model', 'n_genes'], sort=False):
        ax.scatter(part.actual, part.predicted, s=18, alpha=.5,
                   label=f'{model} ({n_genes} genes)')
    bounds = [min(preds.actual.min(), preds.predicted.min()),
              max(preds.actual.max(), preds.predicted.max())]
    ax.plot(bounds, bounds, '--', color='black', lw=1, label='Ideal')
    ax.axvline(.25, ls=':', color='gray', lw=1, label='Slow-grower cutoff')
    ax.set(xlabel='Actual growth (1/h)', ylabel='Predicted growth (1/h)',
           title='Out-of-fold growth predictions')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / 'actual_vs_predicted.png', dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    labels = comparison.apply(lambda x: f'{x.model}\n{x.n_genes} genes', axis=1)
    for ax, metric, title in zip(axes, ['pearson_r', 'mae', 'slow_mae'],
                                 ['Pearson r (higher better)', 'MAE (lower better)',
                                  'Slow-grower MAE (lower better)']):
        ax.bar(range(len(comparison)), comparison[metric])
        ax.set_xticks(range(len(comparison)), labels, rotation=35, ha='right', fontsize=8)
        ax.set_title(title)
        ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(out_dir / 'model_comparison.png', dpi=190)
    plt.close(fig)


def save_ebm_shapes(model, X_train, gene_names, out_dir, fold, n_genes):
    """Fitted main-effect curves for first evaluated fold, selected genes only."""
    if not hasattr(model, 'eval_terms'):
        return
    importances = np.asarray(model.term_importances())
    ranked = np.argsort(-importances)[:min(4, len(gene_names))]
    fig, axes = plt.subplots(len(ranked), 1, figsize=(7, max(2.6, 2.2*len(ranked))), squeeze=False)
    for ax, j in zip(axes[:, 0], ranked):
        grid = np.linspace(np.min(X_train[:, j]), np.max(X_train[:, j]), 80)
        X_eval = np.zeros((len(grid), X_train.shape[1]))
        X_eval[:, j] = grid
        effect = np.asarray(model.eval_terms(X_eval))[:, j]
        ax.plot(grid, effect)
        ax.set(xlabel=f'{gene_names[j]} (train-standardized expression)',
               ylabel='Contribution to log growth')
        ax.grid(alpha=.2)
    fig.suptitle(f'EBM learned gene effects (fold {fold}, {n_genes} genes)')
    fig.tight_layout()
    fig.savefig(out_dir / f'ebm_gene_effects_{n_genes}_genes.png', dpi=190)
    plt.close(fig)


def run(data, scheme, gene_counts, models, out_dir, max_folds=None, seed=42):
    out_dir.mkdir(parents=True, exist_ok=False)
    folds = split_indices(data, scheme)
    if max_folds:
        folds = folds[:max_folds]
    if not np.isfinite(data.y).all() or np.any(data.y <= 0):
        raise ValueError('All growth targets must be finite and positive (log target).')
    if max(gene_counts) > len(data.genes):
        raise ValueError(f'Gene count exceeds {len(data.genes)} available genes')

    prediction_rows, selected_rows, fold_rows = [], [], []
    for fold_index, (tr_idx, te_idx) in enumerate(folds):
        groups = data.info['Experiment'].astype(str).to_numpy()
        assert not set(groups[tr_idx]) & set(groups[te_idx]), 'Experiment leakage detected'
        entire = get_split(data, scheme=scheme, fold=fold_index)
        assert np.array_equal(entire.train, tr_idx) and np.array_equal(entire.test, te_idx)
        for count in gene_counts:
            selected = top_genes(entire, n=count)
            subset = get_split(data, scheme=scheme, fold=fold_index, genes=selected)
            assert len(selected) == count and len(set(selected)) == count
            for rank, gene in enumerate(selected, start=1):
                selected_rows.append({'fold': fold_index, 'n_genes': count,
                                      'rank': rank, 'gene': gene})
            for model_name in models:
                model = make_estimator(model_name, seed)
                if model_name == 'als':
                    # ALS has its own training-only standardization in fit().
                    # Give raw inputs to avoid unnecessary second scaling.
                    ss = get_split(data, scheme=scheme, fold=fold_index,
                                   genes=selected, raw=True)
                    zero_train = np.zeros((len(ss.train), 0))
                    zero_test = np.zeros((len(ss.test), 0))
                    model.fit(ss.X_train, zero_train, ss.y_train)
                    pred = model.predict(ss.X_test, zero_test)
                else:
                    model.fit(subset.X_train, np.log(subset.y_train))
                    pred = np.exp(model.predict(subset.X_test))
                    if model_name == 'ebm' and fold_index == 0:
                        save_ebm_shapes(model, subset.X_train, selected,
                                        out_dir, fold_index, count)
                pred = np.asarray(pred, float).reshape(-1)
                assert len(pred) == len(te_idx)
                for index, actual, value in zip(te_idx, subset.y_test, pred):
                    prediction_rows.append({
                        'model': model_name, 'n_genes': count,
                        'fold': fold_index, 'row': int(index),
                        'experiment': str(data.info.iloc[int(index)]['Experiment']),
                        'actual': float(actual), 'predicted': float(value),
                    })
                fold_rows.append({'model': model_name, 'n_genes': count,
                                  'fold': fold_index, **score(subset.y_test, pred)})
                print(f'fold {fold_index:2d} | {model_name:5s} | {count:3d} genes | '
                      f'MAE {fold_rows[-1]["mae"]:.4f}', flush=True)

    preds = pd.DataFrame(prediction_rows)
    fold_metrics = pd.DataFrame(fold_rows)
    summaries = []
    for (name, count), p in preds.groupby(['model', 'n_genes'], sort=True):
        assert not p['row'].duplicated().any(), 'Duplicate held-out prediction'
        if max_folds is None:
            assert len(p) == len(data.y), 'Incomplete out-of-fold prediction set'
        summaries.append({'model': name, 'n_genes': int(count),
                          'n_experiments': int(p.experiment.nunique()),
                          **score(p.actual.to_numpy(), p.predicted.to_numpy())})
    comparison = pd.DataFrame(summaries)
    preds.to_csv(out_dir / 'predictions.csv', index=False)
    fold_metrics.to_csv(out_dir / 'fold_metrics.csv', index=False)
    pd.DataFrame(selected_rows).to_csv(out_dir / 'selected_genes_by_fold.csv', index=False)
    comparison.to_csv(out_dir / 'comparison.csv', index=False)
    config = {'dataset': data.subset, 'scheme': scheme,
              'n_rows': len(data.y), 'n_experiments': data.info.Experiment.nunique(),
              'gene_counts': gene_counts, 'models': models,
              'max_folds': max_folds, 'seed': seed,
              'feature_selection': 'training-fold absolute Pearson correlation with log growth',
              'target': 'train log(growth); evaluate exp(prediction) in 1/h',
              'ebm_settings': 'main effects, 32 bins, 300 rounds, no internal validation',
              'notes': 'Exploratory fixed-hyperparameter benchmarks; no inner tuning; no EBM gene-environment interaction.'}
    (out_dir / 'run_config.json').write_text(json.dumps(config, indent=2, default=str))
    plot_summaries(preds, comparison, out_dir)
    print('\nRESULTS\n', comparison.to_string(index=False))
    print('\nSaved:', out_dir)
    return comparison


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scheme', choices=['group10', 'split80'], default='group10')
    ap.add_argument('--gene-counts', nargs='+', type=int, default=[10])
    ap.add_argument('--models', nargs='+', choices=['ridge', 'ebm', 'als'], default=['ridge', 'ebm'])
    ap.add_argument('--max-folds', type=int, default=None,
                    help='Optional development run; results NOT full out-of-fold.')
    ap.add_argument('--smoke-test', action='store_true', help='Use synthetic data, not Baumstark.')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--output-dir', type=Path, default=None)
    args = ap.parse_args()
    if any(n <= 0 for n in args.gene_counts):
        ap.error('gene counts must be positive')
    if args.max_folds is not None and args.max_folds <= 0:
        ap.error('--max-folds must be positive')
    data = synthetic_data(args.seed) if args.smoke_test else load_data('baumstark')
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out_dir = args.output_dir or (ROOT / 'results' / 'method2b' / f'run_{tag}')
    run(data, args.scheme, sorted(set(args.gene_counts)), args.models,
        out_dir, max_folds=args.max_folds, seed=args.seed)


if __name__ == '__main__':
    main()
