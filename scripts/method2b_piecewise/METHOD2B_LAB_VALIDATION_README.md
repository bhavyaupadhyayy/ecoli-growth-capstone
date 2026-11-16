# Method 2b: leave-one-lab-out test runner

`run_piecewise_lab_validation.py` is an independent replacement for your `scripts/method2b_piecewise/run_piecewise.py` script. It does not alter `src/model.py` or `src/splits.py`.

## Install on Mac

From the repository root, download this script to `~/Downloads/run_piecewise_lab_validation.py`, then:

```bash
mkdir -p scripts/method2b_piecewise
cp ~/Downloads/run_piecewise_lab_validation.py scripts/method2b_piecewise/run_piecewise_lab_validation.py
python -m py_compile scripts/method2b_piecewise/run_piecewise_lab_validation.py
```

## First test: Baumstark held out, MG1655 training

```bash
python scripts/method2b_piecewise/run_piecewise_lab_validation.py \
  --dataset mg1655 \
  --validation leave-one-lab-out \
  --holdout-lab Baumstark \
  --gene-counts 25 \
  --regions 1 3 \
  --max-folds 1
```

Then open `results/method2b_piecewise/` and the newly timestamped run. The program writes `tables/`, `figures/`, `metadata/`.

## Follow-up: three largest labs held out in turn

```bash
python scripts/method2b_piecewise/run_piecewise_lab_validation.py \
  --dataset mg1655 \
  --validation leave-one-lab-out \
  --gene-counts 25 \
  --regions 1 3 \
  --max-folds 3
```

## Limitations

- The code was syntax checked and checked against synthetic feature matrices, not run end-to-end on the local E. coli data.
- The model still changes the number of input basis columns when increasing region count; the BilinearALS internal feature normalization and regularization therefore differ. Treat the 1-versus-3 region comparison as exploratory until this is controlled.
- Hyperparameters are fixed, not tuned with nested grouped cross-validation.
- Labs with one or two held-out experiments cannot yield reliable lab-specific Pearson correlations. Consult MAE and the full results.
- Gene selection and spline knots use training data only. The optional external gene list was removed in this version.
- Does not perform PCA. This is intentional given the team's demonstrated lab-dominant principal components.
