# Baumstark gene-subset experiments

This is a small, separate experiment runner for the E. coli capstone. It **imports the existing `BilinearALS` model in `src/model.py`** and uses the existing lab mapping (`src/labcolors.py`). It doesn't change the original model, the R annealing code, or anyone else's files.

## What we're testing

Can a smaller set of genes predict growth for *held-out Baumstark experiments* better than the full set of genes?

The first comparison is **all genes versus the 50 genes with the largest absolute Pearson correlation with growth in the training data**. Once we have Aden Huey's gene list, we can add that as a third (exploratory) comparison. Every model uses the same experiment split, ALS settings, and evaluation code. Keeping all replicates of an experiment together is essential.

## Installation

Copy this directory to `<repo>/scripts/gene_subset/`. From the **repository root**, install your existing dependencies:

```bash
pip install -r requirements.txt
```

The existing project data must be at `data/Merged_Data_5.csv` (see `data/README.md`). Data and generated results do not need to be pushed to the team repo.

## First run: existing grouped ten-fold setup

```bash
python scripts/gene_subset/run_experiments.py --models full top --top-n 50 --plots
```

This uses `GroupKFold(10)` on Baumstark experiment IDs, the same *style* of splitting used in `scripts/penalty_check.py`. **Treat it as provisional** until we get the team's finalized shared split assignments. It does not claim to reproduce Bhavya's final split file.

The default ALS settings are `k=1`, `lam_g=10`, `lam_e=1`, `n_iter=100`, `seed=0`, and the **gene-only** Baumstark setting (`Y` has zero columns, and ALS supplies its own intercept). Genes are standardized internally by `BilinearALS.fit`, using training observations only. With `--missing zero` (default) this also mirrors the zero-fill behavior of the existing model loader. For training-only median imputation instead, use `--missing median`; do not compare the two imputations as though they were identical baselines.

## When standardized split files arrive

Use:

```bash
python scripts/gene_subset/run_experiments.py \
  --splits-csv data/baumstark_group_splits.csv \
  --models full top --top-n 50 --plots
```

The expected CSV schema is **one row per experiment per fold**, with three columns:

```csv
fold,experiment,split
1,144,test
1,145,train
1,146,train
2,144,train
2,145,test
2,146,train
```

The fragment above is illustrative only; a real file must assign **every** Baumstark experiment to exactly one of `train` or `test` **for each fold**, and have both train and test experiments in every fold. IDs must match the `Experiment` column in the original CSV. The runner validates that none of an experiment's replicates cross the train/test boundary. A complete non-overlapping 10-fold layout is preferred: then each experiment has one held-out prediction. A repeated-split design is allowed, but the summary labels it `repeated_or_partial_test` instead of implying a true out-of-fold estimate.

Bhavya's final script may use another format: if so, create this small adapter CSV. **Do not alter their split definitions just to match the format.** You can also run `--help` for additional settings.

## Aden's subset (optional)

Provide a TXT with one gene name per line or CSV with a `gene`, `gene_id`, or `gene_name` column. Gene identifiers must match the expression columns **exactly**. Example:

```bash
python scripts/gene_subset/run_experiments.py \
  --splits-csv data/baumstark_group_splits.csv \
  --models full top aden \
  --aden-genes path/to/aden_gene_list.csv \
  --plots
```

The script reports unmatched Aden genes and fails if there are zero matches. **Leakage caution:** if Aden selected genes using growth-rate labels for the entire dataset (including these evaluation experiments), that list is **not** an independent held-out feature selection. Label that comparison exploratory, or redo the significance filter inside each training fold using Aden's original selection procedure.

## Outputs

Every execution creates a new timestamped folder in `results/gene_subset/` (or use `--out PATH`). It writes:

- `comparison.csv`: pooled held-out predictions, Pearson r, MAE, RMSE, mean bias, 1.5× accuracy, and slow-grower error
- `fold_metrics.csv`: metrics for each split and model
- `predictions.csv`: predictions with model, fold, experiment, observed and predicted growth
- `selected_top_genes_by_fold.csv`: which genes each training fold selected, with correlations
- `split_assignments.csv`: exact train/test membership at the row level for auditing
- `run_config.json`: experiment settings and split source
- `figures/` when requested: observed vs predicted and MAE comparison

Slow growers default to growth below `0.25 / h`, matching the team's Week 6 slow-grower analysis. Use `--slow-threshold` to change it. Models and selected genes are evaluated on exactly the same held-out groups; the script doesn't do hyperparameter tuning.

**Important:** Don't choose a penalty or equation complexity by repeatedly looking at the final held-out results. If tuning becomes necessary, do it with validation folds inside the training portion. Also remember that three replicates are not three independent experiments: use experiment-level grouping throughout, and interpret pooled sample metrics with that caveat.

## Before committing

The script is safe to commit on a separate branch. Generated data and results are local by default. Inspect `git status` and stage **only** the intended files, rather than using `git add .`.

This runner does **not** automatically modify `src/model.py`, `scripts/penalty_check.py`, the shared splits, or `ran_sa/`.
