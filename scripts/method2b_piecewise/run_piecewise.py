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
    p.add_argument('--gene-source', choices=['correlation', 'aden'], default='correlation')
    p.add_argument('--aden-genes', type=Path, help='TXT/CSV of Aiden genes, required for --gene-source aden')
    p.add_argument('--max-folds', type=int, default=10, help='Set 2 for a quick smoke test; 10 for final GroupKFold')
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


def read_gene_list(path: Path) -> list[str]:
    if path.suffix.lower() == '.txt':
        words = path.read_text(encoding='utf-8').splitlines()
    else:
        tab = pd.read_csv(path, sep='\t' if path.suffix.lower() == '.tsv' else ',', dtype=str)
        key = next((k for k in tab if k.lower() in ('gene', 'gene_name', 'gene_id')), tab.columns[0])
        words = tab[key].dropna().tolist()
    return list(dict.fromkeys(w.strip() for w in words if isinstance(w, str) and w.strip() and not w.lstrip().startswith('#')))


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
    for count in sorted(pred.n_genes.unique()):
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
        fig.suptitle('Experiment-held-out predictions (each point = sample)')
        fig.tight_layout(); fig.savefig(figures / f'actual_vs_predicted_{count}_genes.png', dpi=180); plt.close(fig)

    # Chart 3: signed error by actual growth range (shows over- versus underprediction).
    bins = [-np.inf, slow, .35, .45, np.inf]
    labels = [f'<{slow}', f'{slow}–0.35', '0.35–0.45', '>=0.45']
    for count in sorted(pred.n_genes.unique()):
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
    for count in sorted(pred.n_genes.unique()):
        sub = pred[(pred.n_genes == count) & (pred.regions.isin([1, 3])) & (pred.model == 'piecewise_als')]
        if sub.empty: continue
        by = sub.groupby(['fold', 'regions']).absolute_error.mean().unstack('regions')
        fig, ax = plt.subplots(figsize=(8, 4.5))
        by.plot(kind='bar', ax=ax)
        ax.set_ylabel('MAE (1/h)'); ax.set_xlabel('Held-out experiment fold'); ax.set_title(f'MAE across folds | {count} genes')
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
    if args.gene_source == 'aden' and not args.aden_genes:
        raise ValueError('--aden-genes required for --gene-source aden')
    if args.max_folds < 1 or args.max_folds > 10:
        raise ValueError('--max-folds must be between 1 and 10')
    root = locate_repo(); sys.path.insert(0, str(root / 'src'))
    from splits import load_data, get_split, top_genes, split_indices
    from model import BilinearALS

    data = load_data(args.dataset)
    if np.any(data.y <= 0) or not np.isfinite(data.y).all():
        raise ValueError('Growth rates must be positive and finite for log-target ALS')
    folds = split_indices(data, 'group10')
    allowed = set(data.genes)
    aden = read_gene_list(args.aden_genes) if args.gene_source == 'aden' else None
    if aden is not None:
        unmatched = sorted(set(aden) - allowed)
        aden = [g for g in aden if g in allowed]
        if not aden: raise ValueError('No Aiden gene names matched dataset gene columns')
        print(f'Aiden genes: {len(aden)} matched, {len(unmatched)} unmatched')

    out = args.out or root / 'results' / 'method2b_piecewise' / f'run_{datetime.now():%Y%m%d_%H%M%S_%f}'
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output folder already contains files: {out}')
    for sub in ('tables', 'figures', 'metadata'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / 'metadata' / 'config.json').write_text(json.dumps({**vars(args), 'out': str(out), 'aden_genes': str(args.aden_genes) if args.aden_genes else None,
        'dataset_n_samples': len(data.y), 'dataset_n_experiments': int(data.info.Experiment.nunique()),
        'note': 'Exploratory fixed hyperparameters; no nested tuning. Aiden list must be external to test outcomes, else leakage possible.'}, indent=2))
    if aden is not None: (out / 'metadata' / 'unmatched_aden_genes.txt').write_text('\n'.join(unmatched))

    predicted, selection_rows, metric_rows, knot_rows = [], [], [], []
    for fold, (tr, te) in enumerate(folds[:args.max_folds]):
        if set(data.info.Experiment.iloc[tr]) & set(data.info.Experiment.iloc[te]):
            raise AssertionError('Train and test share an experiment')
        full = get_split(data, 'group10', fold=fold)
        n_genes_avail = len(aden) if aden is not None else len(data.genes)
        for gene_count in sorted(set(args.gene_counts)):
            count = n_genes_avail if gene_count == 0 else gene_count
            if count > n_genes_avail:
                print(f'Skipping {count} genes; only {n_genes_avail} available'); continue
            if aden is None:
                names = top_genes(full, count) if count < n_genes_avail else list(data.genes)
            else:
                # Rank only among Aiden candidates, using this training fold's growth labels.
                candidate = get_split(data, 'group10', fold=fold, genes=aden)
                names = top_genes(candidate, count) if count < n_genes_avail else list(aden)
            s = get_split(data, 'group10', fold=fold, genes=names)
            for name in names:
                selection_rows.append({'fold': fold, 'n_genes': count, 'gene': name, 'source': args.gene_source})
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
                row = {'fold': fold, 'n_genes': count, 'regions': nreg, 'model': 'piecewise_als'}
                metric_rows.append({**row, **measures(s.y_test, values, args.slow_threshold)})
                for i, y_true, y_hat in zip(te, s.y_test, values):
                    predicted.append({**row, 'dataset_row': int(i), 'experiment': str(data.info.Experiment.iloc[i]),
                                      'lab': str(data.info['GEO.accession'].iloc[i]), 'actual': float(y_true),
                                      'predicted': float(y_hat), 'signed_error': float(y_hat-y_true),
                                      'absolute_error': float(abs(y_hat-y_true))})
                print(f'fold={fold+1}/10 genes={count} regions={nreg}: MAE={metric_rows[-1]["mae"]:.4f}')
        # One mean-of-training-growth control per fold, not tuned on holdout outcomes.
        base = np.full(len(te), float(data.y[tr].mean()))
        metric_rows.append({'fold': fold, 'n_genes': 0, 'regions': 0, 'model': 'mean_baseline',
                            **measures(data.y[te], base, args.slow_threshold)})
        for i, y_true, y_hat in zip(te, data.y[te], base):
            predicted.append({'fold': fold, 'n_genes': 0, 'regions': 0, 'model': 'mean_baseline',
                              'dataset_row': int(i), 'experiment': str(data.info.Experiment.iloc[i]),
                              'lab': str(data.info['GEO.accession'].iloc[i]), 'actual': float(y_true),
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
      'tables/fold_metrics.csv: metrics for each experiment-held-out fold\n'
      'tables/predictions.csv: actual, predicted, signed and absolute errors\n'
      'tables/selected_genes_by_fold.csv: training-only gene selection\n'
      'tables/knots_by_fold.csv: training-only expression-region thresholds\n'
      'figures/: model accuracy, observed vs predicted, signed error by growth range, fold MAE, gene stability\n'
      'metadata/config.json: reproducibility information\n'
      f'\nDataset: {args.dataset}\nSamples: {len(data.y)}\nExperiments: {data.info.Experiment.nunique()}\n'
      f'Outer folds completed: {args.max_folds}/10\n\n'
      'Important: 1 region is a linear ALS baseline; 2+ regions add continuous gene-expression hinge terms.\n'
      'Not the full Method 2b if the team intends piecewise environment effects or nonlinear trait interactions.\n'
      'Exploratory: hyperparameters are fixed, not optimized in nested CV.\n')
    print(f'\nResults written to: {out}')
    print(overall.to_string(index=False))


if __name__ == '__main__':
    main()
