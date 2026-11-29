# Phase 2: Literature-informed model improvements

Phase 1 (completed diagnostic investigation): cross-lab distance, out-of-range expression, growth shift, matched training sizes, within-Baumstark coverage, coverage versus error, slow-grower coverage. Existing scripts and results remain unchanged.

## Phase 2 catalog
| ID | Topic | Status |
|---|---|---|
| M01 | Wytock-inspired growth-selected eigengenes | Initial runner implemented; validation pending |
| M02 | PRECISE iModulon trait representation | Planned |
| M03 | Otto-inspired constrained interactions | Planned |
| M04 | Otto independent benchmark | Planned |
| M05 | Gong & Ying growth phenotypes | Planned; depends on data |
| M06 | Aida & Ying additive vs interaction effects | Planned |

## M01
Reference: Wytock and Motter (2019), Predicting growth rate from gene expression, https://doi.org/10.1073/pnas.1808080116.

This is a Wytock-inspired adaptation, not an exact MI-POGUE reproduction. PCA is fitted on training-standardized expression, then selected PCs are ranked by absolute correlation with experiment-mean log growth. The same existing BilinearALS implementation predicts growth from genetic and environmental traits (centered log target and exponential back-transform). KNN benchmarks use experiment-average training features and log growth. No external expression data or published weights are imported.

Outer splits use src/splits.py. Every inner fold refits preprocessing and selection. Inner scoring is experiment-weighted MAE. ALS rank fixed at 1 and environmental penalty fixed at 1 for this initial comparison. PCA candidate pool capped at 50. KNN uses unwhitened PC coordinates and inverse-distance weights. All results exploratory; no claim of exact published MI-POGUE equivalence.

From repository root:
```sh
python scripts/literature_models/m01_wytock/run_m01.py --dataset baumstark --scheme split80
python scripts/literature_models/m01_wytock/run_m01.py --dataset baumstark --scheme group10
python scripts/literature_models/m01_wytock/run_m01.py --dataset mg1655 --scheme group10
```

Outputs under results/literature_models/m01_wytock/<dataset>/<scheme>/:
summary.csv, predictions.csv, experiment_predictions.csv, selected_parameters.csv.
Use --out for a fresh directory on reruns. Do not tune the final procedure on outer results. Compare paired experiment-level errors and report uncertainty before claiming improvement. MG1655 grouped experiment validation does not establish unseen-lab generalization; that is a separate future test.
