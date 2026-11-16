#!/usr/bin/env python3
"""Read-only Method 2b extrapolation intervention.

Fits identical training models for raw and clipped test inputs; only test-time
expression is clipped, using per-gene training min/max. No held-out labels
are used to choose genes, knots, clipping limits, or fit parameters.

Runs from the E. coli capstone repository root. Writes only to a new
results/method2b_piecewise/clipping_test_TIMESTAMP directory.
"""
from __future__ import annotations
import argparse
import json
import runpy
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='mg1655')
    p.add_argument('--max-labs', type=int, default=10)
    p.add_argument('--holdout-lab', default=None)
    p.add_argument('--genes', type=int, default=25)
    p.add_argument('--regions', type=int, nargs='+', default=[1, 3])
    p.add_argument('--iterations', type=int, default=50)
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()
    root = Path.cwd()
    runner = root / 'scripts/method2b_piecewise/run_piecewise_lab_validation.py'
    if not runner.is_file():
        p.error('Run from the capstone repository root; lab-validation runner not found')
    sys.path.insert(0, str(root / 'src'))
    m = runpy.run_path(str(runner))
    from splits import load_data, top_genes
    from model import BilinearALS
    data = load_data(args.dataset)
    folds = m['fold_definitions'](data, 'leave-one-lab-out', args.max_labs, args.holdout_lab)
    out = args.out or root / 'results/method2b_piecewise' / f'clipping_test_{datetime.now():%Y%m%d_%H%M%S_%f}'
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Not overwriting existing results: {out}')
    out.mkdir(parents=True, exist_ok=True)
    rows, details = [], []
    for label, tr, te in folds:
        full = m['custom_split'](data, tr, te, list(data.genes))
        if args.genes > len(data.genes):
            raise ValueError('Gene count exceeds dataset gene count')
        genes = top_genes(full, args.genes)
        s = m['custom_split'](data, tr, te, genes)
        lo, hi = s.X_train.min(axis=0), s.X_train.max(axis=0)
        out_of_range = (s.X_test < lo) | (s.X_test > hi)
        X_test_clipped = np.clip(s.X_test, lo, hi)
        print(f'Holdout {label}: {len(te)} samples; {out_of_range.any(axis=1).sum()} with out-of-range genes', flush=True)
        for nreg in args.regions:
            Xt, X_raw, _ = m['basis_fit_transform'](s.X_train, s.X_test, nreg)
            _, X_clip, _ = m['basis_fit_transform'](s.X_train, X_test_clipped, nreg)
            model = BilinearALS(k=1, lam_g=10.0, lam_e=1.0, n_iter=args.iterations, seed=0)
            model.fit(Xt, s.Y_train, s.y_train)
            for condition, X_eval in [('raw', X_raw), ('train_minmax_clipped', X_clip)]:
                pred = np.asarray(model.predict(X_eval, s.Y_test), float)
                if not np.isfinite(pred).all():
                    raise ValueError(f'Non-finite predictions for {label}, {nreg}, {condition}')
                met = m['measures'](s.y_test, pred, .25)
                rows.append(dict(heldout_lab=label, regions=nreg, condition=condition,
                                 outside_samples=int(out_of_range.any(axis=1).sum()),
                                 outside_fraction=float(out_of_range.mean()), **met))
                for ix, actual, predicted, n_out in zip(te, s.y_test, pred, out_of_range.sum(axis=1)):
                    details.append(dict(heldout_lab=label, dataset_row=int(ix), regions=nreg,
                                        condition=condition, actual=float(actual), predicted=float(predicted),
                                        absolute_error=abs(float(predicted)-float(actual)), outside_gene_count=int(n_out)))
                print(f'  {nreg} region(s), {condition}: MAE={met["mae"]:.4f}', flush=True)
    fold = pd.DataFrame(rows)
    pred = pd.DataFrame(details)
    fold.to_csv(out / 'per_lab.csv', index=False)
    pred.to_csv(out / 'predictions.csv', index=False)
    overall = []
    for (reg, cond), g in pred.groupby(['regions', 'condition']):
        overall.append(dict(regions=int(reg), condition=cond, **m['measures'](g.actual, g.predicted, .25)))
    pooled = pd.DataFrame(overall).sort_values(['regions', 'condition'])
    pooled.to_csv(out / 'pooled.csv', index=False)
    # Fair paired comparison per held-out sample; no tuning on these results.
    pair = pred.pivot(index=['heldout_lab', 'dataset_row', 'regions'], columns='condition', values='absolute_error').reset_index()
    pair['improvement_from_clipping'] = pair['raw'] - pair['train_minmax_clipped']
    pair.to_csv(out / 'paired_errors.csv', index=False)
    (out / 'config.json').write_text(json.dumps({**vars(args), 'out': str(out),
        'method': 'Same fitted model for raw and clipped; only held-out gene expression changes; train min/max only',
        'warning': 'Exploratory intervention; piecewise scaling and regularization still not matched across region counts.'}, default=str, indent=2))
    print('\nPOOLED RESULTS (all held-out labs)\n' + pooled.to_string(index=False))
    print('\nCLIPPING IMPROVEMENT (positive means clipping helped):')
    print(pair.groupby('regions').improvement_from_clipping.agg(['mean', 'median', 'count']).to_string())
    print('\nSaved:', out)

if __name__ == '__main__':
    main()
