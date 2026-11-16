Method 2b piecewise ALS run

tables/overall_metrics.csv: pooled held-out predictions metrics
tables/fold_metrics.csv: metrics for each experiment-held-out fold
tables/predictions.csv: actual, predicted, signed and absolute errors
tables/selected_genes_by_fold.csv: training-only gene selection
tables/knots_by_fold.csv: training-only expression-region thresholds
figures/: model accuracy, observed vs predicted, signed error by growth range, fold MAE, gene stability
metadata/config.json: reproducibility information

Dataset: baumstark
Samples: 255
Experiments: 85
Outer folds completed: 10/10

Important: 1 region is a linear ALS baseline; 2+ regions add continuous gene-expression hinge terms.
Not the full Method 2b if the team intends piecewise environment effects or nonlinear trait interactions.
Exploratory: hyperparameters are fixed, not optimized in nested CV.
