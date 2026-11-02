# First-pass code (superseded, kept for the record)

This is the first version of the refit (`evaluate.py` etc., the code shared on Discord as `capstone_model_refit.zip`).
**Its numbers do not match the decks.** Use `scripts/verify_full.py` and the notebooks instead.

Why it changed:
* `evaluate.py` tuned the ridge baselines with row-level leave-one-out, so replicates of the same experiment leaked
  between tuning folds (Bhavya caught this). Fixed in `scripts/verify_full.py`: every setting is tuned with grouped CV.
* It fixed the number of traits at 1, 2 or 3 instead of choosing it inside CV, and had no lab-average baseline.
* Effect: genes-only on MG1655 moves from 0.82 to 0.85; Ran's model reported as 0.88 (traits chosen in CV) instead of 0.877 (k=2).
`Outliers_and_Model_Refit_Findings.pdf` in `reports/` is based on this version.
