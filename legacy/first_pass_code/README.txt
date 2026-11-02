Refit of Ran Wei's genes-traits-environment model (alternating ridge least squares)

Run (Python 3, numpy, pandas, scikit-learn, scipy, matplotlib):
  python3 evaluate.py <path>/Merged_Data_5.csv            # all 589 rows  -> results_all.csv, oof_all.csv
  python3 evaluate.py <path>/Merged_Data_5.csv mg1655     # MG1655 only   -> results_mg1655.csv, oof_mg1655.csv
  python3 outliers.py <path>/Merged_Data_5.csv all        # outlier breakdown -> outliers_all.csv
  python3 extra.py <path>/Merged_Data_5.csv               # within-study check + rarity-weighting test
  python3 plots.py                                        # figures

Files
  model.py        BilinearALS model + metrics
  evaluate.py     all model comparisons, experiment- and study-level holdout (~20 min each run)
  oof_*.csv       out-of-fold prediction for every sample and every model (column = "split|model")
  outliers_all.csv  every sample with metadata, prediction, error ratio, flags (sorted worst first)

Data: Merged_Data_5.csv is in Ran Wei's repo, https://github.com/RanWei1987/E_coli_Evolution
Paths: output files are written next to the scripts; run plots.py from inside this folder.
Code by Sayan Andrews (Oct 2026).
