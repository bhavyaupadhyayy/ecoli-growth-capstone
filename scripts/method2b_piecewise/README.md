# Method 2b: piecewise ALS starter

This is a **standalone research experiment**; it does **not** modify `src/model.py`, `src/splits.py`, or shared results. It imports the team's `BilinearALS` and standardized `group10` experiment folds.

## Install

1. On your Mac, open Terminal and navigate to your existing clone:
   ```bash
   cd ~/Desktop/ecoli-growth-capstone
   git status
   git switch -c ben-method2b-piecewise
   ```
   If a branch of that name exists, switch to it instead; don't switch with uncommitted work you want to preserve.
2. Copy `run_piecewise.py` into `scripts/method2b_piecewise/run_piecewise.py` in the clone (create that directory). You can copy this README alongside it.
3. Activate the project's Python environment, then install/check dependencies: `python -m pip install numpy pandas scikit-learn matplotlib`.
4. Confirm that `data/Merged_Data_5.csv` is present.

## Run

Quick smoke test on the established 10-fold **Baumstark** scheme (only processes the first two held-out folds):
```bash
python scripts/method2b_piecewise/run_piecewise.py --dataset baumstark --gene-counts 25 --regions 1 3 --max-folds 2
```

Complete Baumstark comparison:
```bash
python scripts/method2b_piecewise/run_piecewise.py --dataset baumstark --gene-counts 25 50 --regions 1 2 3 4 --max-folds 10
```

Then expand to MG1655 (potentially much slower; ALS solves an `n_train × n_train` system):
```bash
python scripts/method2b_piecewise/run_piecewise.py --dataset mg1655 --gene-counts 25 --regions 1 3 --max-folds 2
```

Full combined dataset, only after the smaller experiments work:
```bash
python scripts/method2b_piecewise/run_piecewise.py --dataset all --gene-counts 25 --regions 1 3 --max-folds 10
```

Aiden gene-list candidate test (only valid as an unbiased held-out test if the external gene list wasn't derived using those held-out growth outcomes):
```bash
python scripts/method2b_piecewise/run_piecewise.py --dataset baumstark --gene-source aden --aden-genes path/to/aiden_genes.csv --gene-counts 25 50 --regions 1 3
```

## New output folder each run

```text
results/method2b_piecewise/run_YYYYMMDD_HHMMSS_microseconds/
├── README.txt
├── metadata/
│   ├── config.json
│   └── unmatched_aden_genes.txt  # if an Aiden list is supplied
├── tables/
│   ├── overall_metrics.csv
│   ├── fold_metrics.csv
│   ├── predictions.csv
│   ├── selected_genes_by_fold.csv
│   └── knots_by_fold.csv
└── figures/
    ├── complexity_mae.png
    ├── complexity_pearson_r.png
    ├── complexity_slow_mae.png
    ├── actual_vs_predicted_25_genes.png
    ├── signed_error_by_growth_25_genes.png
    ├── fold_mae_25_genes.png
    └── gene_selection_stability.png
```

Use `open results/method2b_piecewise` in Terminal to find runs in Finder.

## Modeling details and limitations

- 1 region is the existing linear ALS model; 2+ regions use *continuous* linear spline basis terms `(x - knot)_+`, with knots at evenly spaced **training-only quantiles**.
- Uses the same `BilinearALS` with gene-side expanded features and unmodified condition inputs. For Baumstark this reproduces the gene-only setting in which conditions are typically constant or nearly so.
- Both selected genes and expression knots are learned on **each training fold only**. Scaling is also training-only via `src/splits.py` and `BilinearALS`.
- A simple training-mean baseline is evaluated on exactly the same held-out folds; do not mistake this for a model trained on held-out outcomes.
- Pearson correlation of a constant predictor is undefined, so the mean baseline `pearson_r` is blank.
- The run reports MAE, RMSE, correlation, bias and slow-grower MAE. Its **signed-error** plot distinguishes over- versus underprediction, unlike an unsigned MAE-by-growth-bin chart.
- The 10 grouped folds are reused to estimate performance. To *select* the number of regions or hyperparameters for a final unbiased estimate, use an **inner grouped validation** within each training fold or hold out a separate final test dataset.
- This explores nonlinear **gene-to-trait** contributions; it is not yet nonlinear environment-to-trait or nonlinear trait interaction modeling. Confirm the precise Method 2b mathematical intent with the team.
- The full `all` dataset can make the dual ALS solve slow and may expose lab-specific effects. Follow up with held-out-lab validation and study-aware normalization.
- Aiden's list may be a biased test if the list was derived from the same held-out samples; verify its provenance first.

No claim of improved performance is made until you run the experiments on your machine.
