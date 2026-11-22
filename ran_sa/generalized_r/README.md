# Generalized R Simulated Annealing Runner

This folder contains the version of Ran Wei's simulated annealing workflow that I adapted for our capstone project.

The goal was not to replace the original model, but to make it easier to run on our current data setup, especially the Baumstark subset, while keeping the original model structure as intact as possible.

I kept this version separate from `ran_sa/original/` so that Ran's original files stay untouched and we can still compare against the original implementation when needed.

## What I changed

The main changes in this version are practical and evaluation-focused:

- added command-line options so the script does not depend on one specific computer or file path;
- added support for running either the Baumstark subset or the full dataset;
- added experiment-level holdout handling so replicates from the same experiment stay together;
- organized outputs into run-specific folders;
- added CSV summaries, saved results, logs, and diagnostic plots;
- fixed validation behavior for experiments where all replicate growth values are identical;
- made the simulated annealing code more robust so longer runs are less likely to fail because of empty or invalid states;
- made the requested iteration count behave more directly than in the original workflow.

The underlying growth model is still based on Ran's gene/environment latent-trait formulation.

## Files in this folder

```text
Run_Shell_MAC.R
Main_new_C_par.R
Func_Support.R
Train_SA_C.cpp
GetpBad.cpp
Getweight.cpp
README.md
```

These files should stay together because the main R script loads the supporting R and C++ files from the same directory.

## Data

The dataset is not committed to the repository.

For the default setup, place `Merged_Data_5.csv` inside:

```text
data/
```

so the path from the repository root is:

```text
data/Merged_Data_5.csv
```

A different dataset location can also be passed with the `--data` option.

## Requirements

This version was tested on macOS and is intended mainly for macOS/Linux.

The following R packages are used:

```r
install.packages(c(
  "stringi",
  "stringr",
  "dplyr",
  "Rcpp",
  "RcppEigen",
  "RcppArmadillo",
  "foreach",
  "doParallel",
  "doMC"
))
```

A working C++ compiler is also required because the simulated annealing code is compiled through Rcpp.

## Running the model

Run these commands from the repository root.

### Check the available options

```bash
Rscript ran_sa/generalized_r/Run_Shell_MAC.R --help
```

### Quick smoke test

I used this first to make sure the repo paths, packages, and C++ compilation were working:

```bash
Rscript ran_sa/generalized_r/Run_Shell_MAC.R \
  --subset baumstark \
  --iter 1000 \
  --traits 1 \
  --seed 5 \
  --batch-size 10 \
  --plots false
```

### 10,000-iteration test

```bash
Rscript ran_sa/generalized_r/Run_Shell_MAC.R \
  --subset baumstark \
  --iter 10000 \
  --traits 1 \
  --seed 5 \
  --batch-size 10 \
  --plots true
```

### 100,000-iteration test

```bash
Rscript ran_sa/generalized_r/Run_Shell_MAC.R \
  --subset baumstark \
  --iter 100000 \
  --traits 1 \
  --seed 5 \
  --batch-size 10 \
  --plots true
```

### 10,000,000-iteration run

```bash
Rscript ran_sa/generalized_r/Run_Shell_MAC.R \
  --subset baumstark \
  --iter 10000000 \
  --traits 1 \
  --seed 5 \
  --batch-size 10 \
  --plots true
```

### Full dataset

```bash
Rscript ran_sa/generalized_r/Run_Shell_MAC.R \
  --subset full \
  --iter 100000 \
  --plots true
```

## Baumstark evaluation setup

For the Baumstark subset, the current data contains:

- 255 rows;
- 85 experiments;
- 3 replicate rows per experiment.

The runner holds out one experiment at a time. This means all three replicates from an experiment stay together instead of being split between training and testing.

I used this setup because splitting individual replicate rows can make performance look better than it really is. Holding out the full experiment gives us a more realistic test of whether the model can generalize to a new experiment.

## Outputs

Each run creates its own timestamped folder under:

```text
ran_sa/generalized_r/SA_outputs/
```

The output includes:

```text
raw_logs/
checkpoints/
final/
    predictions.csv
    experiment_summary.csv
    batch_timing.csv
    overall_metrics.csv
    experiment_ranges.csv
    combined_run_reports.txt
    complete_results.rds
    figures/
```

The figures include observed vs. predicted growth, residual diagnostics, observed and predicted growth by experiment, MAE by experiment, and observed vs. predicted distributions.

`SA_outputs/` is generated during a run and should normally stay out of Git.

## Tests completed so far

Before adding this version to the project, I tested the Baumstark workflow at both 10,000 and 100,000 iterations.

In both cases:

- all 85 held-out experiments completed;
- all 255 held-out predictions were produced;
- the saved predictions and metrics were finite;
- the CSV, RDS, log, and figure outputs were generated correctly;
- the earlier out-of-bounds and missing-prediction problems from the original workflow did not appear.

These tests mainly show that the updated pipeline is running reliably. They do not mean that increasing the number of simulated annealing iterations always improves prediction performance.

In fact, the 100,000-iteration run showed better rank correlation in some cases but worse MAE and stronger underprediction overall. That is useful information for the project because it suggests that longer optimization does not automatically translate into better held-out performance.

## Relationship to the other SA code

There are now a few different versions of the simulated annealing workflow in the repository:

- `ran_sa/original/` contains Ran Wei's original R/C++ implementation;
- `ran_sa/run_ran_sa.py` and `ran_sa/ran_sa.cpp` contain the project's separate Python/C++ reproduction;
- `ran_sa/generalized_r/` contains this corrected and more portable R/C++ version used for Baumstark and experiment-level testing.

Keeping these versions separate makes it easier to compare results without accidentally changing the original reference implementation.
