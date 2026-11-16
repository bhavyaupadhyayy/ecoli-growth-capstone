# Method 2b — interpretable nonlinear E. coli growth benchmarks

This is a **new, separate script**; it does not modify `src/model.py`, `src/splits.py`, or other teammates' scripts. Put the `scripts/method2b/` folder into the root of `ecoli-growth-capstone`.

## Goal

Compare a smooth linear baseline (**ridge regression**) to an interpretable nonlinear model (**Explainable Boosting Machine**, EBM) on the **same held-out experiments**. Optional original ALS on the *same selected genes* is available (`--models ridge ebm als`). These regressions train on `log(growth)` and exponentiate predictions before computing metrics in growth rate (1/h).

These are **nonlinear gene-only benchmarks** for the Method 2b hypothesis, **not** a replacement for the full gene-trait × environment-trait latent model. Baumstark has essentially one medium, so this experiment does not identify gene × environment interactions.

## Setup (macOS, repository root)

```bash
cd /Users/gort/Desktop/ecoli-growth-capstone
python3 -m venv .venv-method2b
source .venv-method2b/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy scikit-learn matplotlib interpret-core
```

Confirm `data/Merged_Data_5.csv` is present, and `src/splits.py` and `src/model.py` exist.

## Test without real data

```bash
python -m py_compile scripts/method2b/run_method2b.py
python scripts/method2b/run_method2b.py --smoke-test --models ridge --gene-counts 10 --max-folds 2
python scripts/method2b/run_method2b.py --smoke-test --models ridge ebm --gene-counts 10 --max-folds 2
```

Synthetic results are for functional testing only, never scientific reporting.

## First real pilot (one fold)

```bash
python scripts/method2b/run_method2b.py --models ridge ebm --gene-counts 10 --max-folds 1
```

## Full official 10-fold comparison

```bash
python scripts/method2b/run_method2b.py --models ridge ebm --gene-counts 10 25
```

Add `als` if you want the same-number-of-genes ALS baseline (uses `Y` with zero columns for Baumstark, and ALS internal train-only scaling):

```bash
python scripts/method2b/run_method2b.py --models ridge ebm als --gene-counts 10
```

**Full 4,189-gene ALS baseline** is available from the earlier gene-subset runner; do not confuse 10-gene ALS with 4,189-gene ALS. To add full ALS here, use `--gene-counts 4189 --models als` (slower).

Each call creates `results/method2b/run_YYYYMMDD_HHMMSS_xxxxxx/` with:
- `comparison.csv`: pooled out-of-fold Pearson r, MAE, RMSE, bias, slow grower MAE (true growth < 0.25/h)
- `fold_metrics.csv`: same metrics separately for each test fold
- `predictions.csv`: every held-out prediction with model, gene count, fold, experiment, and row index
- `selected_genes_by_fold.csv`: train-selected genes for auditing
- `actual_vs_predicted.png`, `model_comparison.png`: diagnostic graphics
- `ebm_gene_effects_N_genes.png`: fold-0 EBM additive effect curves (when EBM used)
- `run_config.json`: reproducibility metadata

## Scientific caveats

- Splits are **by experiment**, so all replicates remain on the same side. Scaling and selection are fit on training data only through the team's own `src/splits.py`.
- EBM main-effects model uses **no interaction terms**, 32 bins, 300 boosting rounds, and no internal random validation, avoiding leakage between replicates in an internal split. These are pilot settings, not tuned settings.
- Comparing several gene counts using the same outer folds is exploratory. Choosing a winning setting and quoting its same-fold score is optimistic. Use grouped nested cross-validation or independent external experiments for definitive claims.
- Selecting genes by correlation can favor lab identity, not causality. Effect plots are model associations, not causal biological interpretations.
- If the selected genes are highly correlated, their learned additive contributions can be unstable.
- Results should be compared with the team's same-fold ALS baseline, including all 4,189 genes. Numerical equivalence has not been independently certified.
