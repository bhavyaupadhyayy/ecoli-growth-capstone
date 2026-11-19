#!/usr/bin/env python3
"""Experiment-safe piecewise gene-to-trait ALS benchmark for the E. coli capstone.

Uses the repository's src/splits.py and src/model.py without modifying either.
Each run creates a fresh results/method2b_piecewise/run_TIMESTAMP/ directory.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def locate_repo() -> Path:
    # Intended destination: <repo>/scripts/method2b_piecewise/run_piecewise.py
    for path in Path(__file__).resolve().parents:
        if (path / 'src' / 'splits.py').is_file() and (path / 'src' / 'model.py').is_file():
            return path
    raise FileNotFoundError('Place this script under <repo>/scripts/method2b_piecewise/.')


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['baumstark', 'mg1655', 'mg1655_no_baumstark', 'all'], default='baumstark')
    p.add_argument('--gene-counts', type=int, nargs='+', default=[25, 50], help='0 selects all available genes (use with care)')
    p.add_argument('--regions', type=int, nargs='+', default=[1, 2, 3, 4])
    p.add_argument('--validation', choices=['group10', 'leave-one-lab-out'], default='group10',
                   help='Experiment-grouped folds or hold out entire studies')
    p.add_argument('--holdout-lab', type=str, default=None,
                   help='For leave-one-lab-out: restrict to one study (e.g. Baumstark or GSE33147)')
    p.add_argument('--max-folds', type=int, default=10,
                   help='Maximum groups/labs evaluated; lab mode uses most populous labs first')
    p.add_argument('--traits', type=int, default=1)
    p.add_argument('--lam-g', type=float, default=10.0)
    p.add_argument('--lam-e', type=float, default=1.0)
    p.add_argument('--iterations', type=int, default=50)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--slow-threshold', type=float, default=0.25)
    p.add_argument('--out', type=Path, help='New empty output directory; default: results/method2b_piecewise/run_TIMESTAMP')
    return p.parse_args()


def basis_fit_transform(X_train: np.ndarray, X_test: np.ndarray, n_regions: int):
    """Continuous linear splines: [x, max(0,x-q1), ...]. Knots learned only from TRAIN.

    X must be the train-standardized gene matrix from src/splits.py.
    The original X column is preserved, so region=1 is the exact linear input.
    """
    if n_regions < 1:
        raise ValueError('regions must be >=1')
    if n_regions == 1:
        return X_train.copy(), X_test.copy(), np.empty((0, X_train.shape[1]))
    fractions = np.arange(1, n_regions) / n_regions
    knots = np.quantile(X_train, fractions, axis=0)
    # Interleave basis terms gene-by-gene. All features represent the same input genes.
    def transform(X):
        blocks = []
        for j in range(X.shape[1]):
            col = X[:, j]
            blocks.append(col[:, None])
            for knot in knots[:, j]:
                blocks.append(np.maximum(0.0, col - knot)[:, None])
        return np.hstack(blocks)
    return transform(X_train), transform(X_test), knots


def study_labels(data):
    # Reuse the team's normalization of Baumstark's study accessions.
    from labcolors import lab_name
    return np.asarray(lab_name(data.info['GEO.accession']), dtype=str)


def custom_split(data, train, test, gene_names):
    """Clone src/splits.py train-only imputation and scaling for nonstandard folds."""
    indices = [data.genes.index(name) for name in gene_names]
    a = np.asarray(data.X[np.ix_(train, indices)], dtype=float)
    b = np.asarray(data.X[np.ix_(test, indices)], dtype=float)
    fill = np.nan_to_num(np.nanmean(a, axis=0)) if np.isnan(a).any() else a.mean(0)
    a, b = np.where(np.isnan(a), fill, a), np.where(np.isnan(b), fill, b)
    mu, sd = a.mean(0), a.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return SimpleNamespace(X_train=(a-mu)/sd, X_test=(b-mu)/sd,
        Y_train=data.Y[train], Y_test=data.Y[test],
        y_train=data.y[train], y_test=data.y[test], genes=gene_names)


def fold_definitions(data, validation, max_folds, holdout_lab):
    if validation == 'group10':
        if holdout_lab:
            raise ValueError('--holdout-lab requires --validation leave-one-lab-out')
        from splits import split_indices
        splits = split_indices(data, 'group10')
        return [(f'group_fold_{i+1}', tr, te) for i, (tr, te) in enumerate(splits[:max_folds])]
    labels = study_labels(data)
    unique, counts = np.unique(labels, return_counts=True)
    names = sorted(zip(unique, counts), key=lambda p: (-p[1], p[0]))
    if holdout_lab:
        if holdout_lab not in unique:
            raise ValueError(f'Unknown lab {holdout_lab!r}. Available: {list(unique)}')
        names = [pair for pair in names if pair[0] == holdout_lab]
    else:
        names = names[:max_folds]
    folds = []
    for name, _ in names:
        te = np.flatnonzero(labels == name)
        tr = np.flatnonzero(labels != name)
        if not len(tr):
            raise ValueError('Cannot hold out the only lab in the dataset')
        assert not np.intersect1d(tr, te).size
        assert not (set(labels[tr]) & set(labels[te]))
        # Grouping is across labs; no shared samples across train/test.
        folds.append((name, tr, te))
    return folds


def measures(actual, predicted, slow_threshold):
    y = np.asarray(actual, float); p = np.asarray(predicted, float)
    if not np.isfinite(p).all():
        raise ValueError('Non-finite predictions')
    mask = y < slow_threshold
    r = float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 and np.std(y) > 1e-12 and np.std(p) > 1e-12 else np.nan
    return {'n': len(y), 'pearson_r': r, 'mae': float(np.mean(abs(p-y))),
            'rmse': float(np.sqrt(np.mean((p-y)**2))), 'bias': float(np.mean(p-y)),
            'slow_n': int(mask.sum()), 'slow_mae': float(np.mean(abs(p[mask]-y[mask]))) if mask.any() else np.nan}


def make_figures(pred: pd.DataFrame, totals: pd.DataFrame, selections: pd.DataFrame, figures: Path, slow: float):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures.mkdir(parents=True, exist_ok=True)

    # Chart 1: held-out MAE and Pearson r by model complexity and gene count.
    for metric, pretty in [('mae', 'Mean absolute error (1/h), lower is better'),
                           ('pearson_r', 'Held-out Pearson r, higher is better'),
                           ('slow_mae', f'Slow-grower MAE (<{slow}/h), lower is better')]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        cur = totals[totals.model != 'mean_baseline']
        for count, g in cur.groupby('n_genes'):
            g = g.sort_values('regions')
            ax.plot(g.regions, g[metric], marker='o', label=f'{count} genes')
        baselines = totals[totals.model == 'mean_baseline']
        if not baselines.empty:
            ax.axhline(float(baselines.iloc[0][metric]), ls='--', color='gray', label='Train-mean baseline')
        ax.set_xlabel('Piecewise regions per gene (1 = linear)'); ax.set_ylabel(pretty)
        ax.set_xticks(sorted(cur.regions.unique()))
        ax.legend(); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(figures / f'complexity_{metric}.png', dpi=180); plt.close(fig)

    # Chart 2: actual vs predicted for linear and 3-region models, one chart per gene count.
    for count in sorted(pred.loc[pred.model == 'piecewise_als', 'n_genes'].unique()):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
        for ax, reg in zip(axes, [1, 3]):
            d = pred[(pred.n_genes == count) & (pred.regions == reg) & (pred.model == 'piecewise_als')]
            if d.empty:
                ax.axis('off'); continue
            ax.scatter(d.actual, d.predicted, alpha=.6, s=16)
            lo = min(d.actual.min(), d.predicted.min()); hi = max(d.actual.max(), d.predicted.max())
            ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
            ax.axvline(slow, color='gray', ls=':', lw=1)
            ax.set_title(f'{reg} region(s) | {count} genes')
            ax.set_xlabel('Actual growth (1/h)'); ax.set_ylabel('Predicted growth (1/h)')
        fig.suptitle('Held-out predictions (each point = sample)')
        fig.tight_layout(); fig.savefig(figures / f'actual_vs_predicted_{count}_genes.png', dpi=180); plt.close(fig)

    # Chart 3: signed error by actual growth range (shows over- versus underprediction).
    bins = [-np.inf, slow, .35, .45, np.inf]
    labels = [f'<{slow}', f'{slow}–0.35', '0.35–0.45', '>=0.45']
    for count in sorted(pred.loc[pred.model == 'piecewise_als', 'n_genes'].unique()):
        sub = pred[(pred.n_genes == count) & (pred.regions.isin([1, 3])) & (pred.model == 'piecewise_als')].copy()
        if sub.empty: continue
        sub['range'] = pd.cut(sub.actual, bins=bins, labels=labels, right=False)
        agg = sub.groupby(['regions', 'range'], observed=False)['signed_error'].mean().unstack(0)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        agg.plot(kind='bar', ax=ax)
        ax.axhline(0, color='black', lw=.8)
        ax.set_xlabel('Actual growth (1/h)'); ax.set_ylabel('Mean predicted − actual growth (1/h)')
        ax.set_title(f'Prediction bias by growth range | {count} genes')
        ax.tick_params(axis='x', rotation=0); fig.tight_layout()
        fig.savefig(figures / f'signed_error_by_growth_{count}_genes.png', dpi=180); plt.close(fig)

    # Chart 4: fold-by-fold errors, for detecting one problematic held-out experiment group.
    for count in sorted(pred.loc[pred.model == 'piecewise_als', 'n_genes'].unique()):
        sub = pred[(pred.n_genes == count) & (pred.regions.isin([1, 3])) & (pred.model == 'piecewise_als')]
        if sub.empty: continue
        by = sub.groupby(['fold', 'regions']).absolute_error.mean().unstack('regions')
        fig, ax = plt.subplots(figsize=(8, 4.5))
        by.plot(kind='bar', ax=ax)
        ax.set_ylabel('MAE (1/h)'); ax.set_xlabel('Held-out fold or lab'); ax.set_title(f'MAE across folds | {count} genes')
        ax.tick_params(axis='x', rotation=0); fig.tight_layout()
        fig.savefig(figures / f'fold_mae_{count}_genes.png', dpi=180); plt.close(fig)

    if not selections.empty:
        # Selected-gene stability across training folds.
        counts = selections[selections.n_genes == selections.n_genes.min()].groupby('gene').fold.nunique().sort_values(ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(9, 5))
        counts.iloc[::-1].plot.barh(ax=ax)
        ax.set_xlabel('Number of training folds selecting gene'); ax.set_title('Most consistently selected genes')
        fig.tight_layout(); fig.savefig(figures / 'gene_selection_stability.png', dpi=180); plt.close(fig)


def main():
    args = options()
    if any(x < 0 for x in args.gene_counts) or any(x < 1 for x in args.regions):
        raise ValueError('Gene counts must be >=0 and regions >=1')
    if args.max_folds < 1 or args.max_folds > 10:
        raise ValueError('--max-folds must be between 1 and 10')
    root = locate_repo(); sys.path.insert(0, str(root / 'src'))
    from splits import load_data, get_split, top_genes
    from model import BilinearALS

    data = load_data(args.dataset)
    if np.any(data.y <= 0) or not np.isfinite(data.y).all():
        raise ValueError('Growth rates must be positive and finite for log-target ALS')
    labs = study_labels(data)
    folds = fold_definitions(data, args.validation, args.max_folds, args.holdout_lab)

    out = args.out or root / 'results' / 'method2b_piecewise' / f'run_{datetime.now():%Y%m%d_%H%M%S_%f}'
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output folder already contains files: {out}')
    for sub in ('tables', 'figures', 'metadata'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / 'metadata' / 'config.json').write_text(json.dumps({**vars(args), 'out': str(out),
        'dataset_n_samples': len(data.y), 'dataset_n_experiments': int(data.info.Experiment.nunique()),
        'heldout_labels': [label for label, _, _ in folds],
        'note': 'Exploratory fixed hyperparameters; no nested tuning; piecewise basis dimensionality changes ALS regularization.'}, indent=2))

    predicted, selection_rows, metric_rows, knot_rows = [], [], [], []
    for fold, (holdout_label, tr, te) in enumerate(folds):
        if set(data.info.Experiment.iloc[tr]) & set(data.info.Experiment.iloc[te]):
            # Some experiment names may recur across studies. The study-disjoint split is
            # primary here: if they recur, report but don't break cross-study isolation.
            if args.validation == 'group10':
                raise AssertionError('Train and test share an experiment')
            print('NOTE: experiment identifiers repeat across labs; study split remains disjoint')
        if args.validation == 'group10':
            full = get_split(data, 'group10', fold=fold)
        else:
            full = custom_split(data, tr, te, list(data.genes))
        n_genes_avail = len(data.genes)
        for gene_count in sorted(set(args.gene_counts)):
            count = n_genes_avail if gene_count == 0 else gene_count
            if count > n_genes_avail:
                print(f'Skipping {count} genes; only {n_genes_avail} available'); continue
            names = top_genes(full, count) if count < n_genes_avail else list(data.genes)
            if args.validation == 'group10':
                s = get_split(data, 'group10', fold=fold, genes=names)
            else:
                s = custom_split(data, tr, te, names)
            for name in names:
                selection_rows.append({'fold': fold, 'n_genes': count, 'gene': name, 'source': 'training-fold-correlation'})
            for nreg in sorted(set(args.regions)):
                Xt, Xv, knots = basis_fit_transform(s.X_train, s.X_test, nreg)
                if nreg > 1:
                    for j, name in enumerate(names):
                        for k, value in enumerate(knots[:, j], 1):
                            knot_rows.append({'fold': fold, 'n_genes': count, 'regions': nreg,
                                              'gene': name, 'knot_number': k, 'standardized_expression_knot': value})
                fit = BilinearALS(k=args.traits, lam_g=args.lam_g, lam_e=args.lam_e,
                                  n_iter=args.iterations, seed=args.seed)
                fit.fit(Xt, s.Y_train, s.y_train)
                values = fit.predict(Xv, s.Y_test)
                row = {'fold': fold, 'heldout_label': holdout_label, 'n_genes': count, 'regions': nreg, 'model': 'piecewise_als'}
                metric_rows.append({**row, **measures(s.y_test, values, args.slow_threshold)})
                for i, y_true, y_hat in zip(te, s.y_test, values):
                    predicted.append({**row, 'dataset_row': int(i), 'experiment': str(data.info.Experiment.iloc[i]),
                                      'lab': str(labs[i]), 'actual': float(y_true),
                                      'predicted': float(y_hat), 'signed_error': float(y_hat-y_true),
                                      'absolute_error': float(abs(y_hat-y_true))})
                print(f'fold={fold+1}/{len(folds)} heldout={holdout_label} genes={count} regions={nreg}: MAE={metric_rows[-1]["mae"]:.4f}')
        # One mean-of-training-growth control per fold, not tuned on holdout outcomes.
        base = np.full(len(te), float(data.y[tr].mean()))
        metric_rows.append({'fold': fold, 'n_genes': 0, 'regions': 0, 'model': 'mean_baseline', 'heldout_label': holdout_label,
                            **measures(data.y[te], base, args.slow_threshold)})
        for i, y_true, y_hat in zip(te, data.y[te], base):
            predicted.append({'fold': fold, 'n_genes': 0, 'regions': 0, 'model': 'mean_baseline', 'heldout_label': holdout_label,
                              'dataset_row': int(i), 'experiment': str(data.info.Experiment.iloc[i]),
                              'lab': str(labs[i]), 'actual': float(y_true),
                              'predicted': float(y_hat), 'signed_error': float(y_hat-y_true),
                              'absolute_error': float(abs(y_hat-y_true))})

    pred = pd.DataFrame(predicted)
    fm = pd.DataFrame(metric_rows)
    sel = pd.DataFrame(selection_rows)
    pred.to_csv(out / 'tables' / 'predictions.csv', index=False)
    fm.to_csv(out / 'tables' / 'fold_metrics.csv', index=False)
    sel.to_csv(out / 'tables' / 'selected_genes_by_fold.csv', index=False)
    pd.DataFrame(knot_rows, columns=['fold','n_genes','regions','gene','knot_number','standardized_expression_knot']).to_csv(out / 'tables' / 'knots_by_fold.csv', index=False)
    totals = []
    for (model, count, regions), d in pred.groupby(['model', 'n_genes', 'regions']):
        totals.append({'model': model, 'n_genes': count, 'regions': regions,
                       'n_heldout_samples': len(d), 'n_heldout_experiments': d.experiment.nunique(),
                       **measures(d.actual, d.predicted, args.slow_threshold)})
    overall = pd.DataFrame(totals).sort_values(['model','n_genes','regions'])
    overall.to_csv(out / 'tables' / 'overall_metrics.csv', index=False)
    make_figures(pred, overall, sel, out / 'figures', args.slow_threshold)
    (out / 'README.txt').write_text('Method 2b piecewise ALS run\n\n'
      'tables/overall_metrics.csv: pooled held-out predictions metrics\n'
      'tables/fold_metrics.csv: metrics for each held-out fold or lab\n'
      'tables/predictions.csv: actual, predicted, signed and absolute errors\n'
      'tables/selected_genes_by_fold.csv: training-only gene selection\n'
      'tables/knots_by_fold.csv: training-only expression-region thresholds\n'
      'figures/: model accuracy, observed vs predicted, signed error by growth range, fold MAE, gene stability\n'
      'metadata/config.json: reproducibility information\n'
      f'\nDataset: {args.dataset}\nValidation: {args.validation}\nSamples: {len(data.y)}\nExperiments: {data.info.Experiment.nunique()}\n'
      f'Outer folds completed: {len(folds)}\n\n'
      'Important: 1 region is a linear ALS baseline; 2+ regions add continuous gene-expression hinge terms.\n'
      'Not the full Method 2b if the team intends piecewise environment effects or nonlinear trait interactions.\n'
      'Exploratory: hyperparameters are fixed, not optimized in nested CV.\n')
    print(f'\nResults written to: {out}')
    print(overall.to_string(index=False))


if __name__ == '__main__':
    main()
