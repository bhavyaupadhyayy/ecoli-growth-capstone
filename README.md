# E. coli growth rate from gene expression: Ran Wei's model, refit and tested

UCI MDS capstone with Prof. Wayne Hayes. Python (numpy, pandas, scikit-learn). Ran Wei's original model is R + C++
(github.com/RanWei1987/E_coli_Evolution); `src/model.py` fits the same equation exactly instead of by simulated annealing.

## Quick start (about 5 minutes)

```bash
git clone https://github.com/bhavyaupadhyayy/ecoli-growth-capstone && cd ecoli-growth-capstone
pip install -r requirements.txt
# put Merged_Data_5.csv in data/ (see data/README.md)
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_data_description_and_EDA.ipynb   # ~1 min
jupyter nbconvert --to notebook --execute --inplace 02_baselines_and_model_refit.ipynb  # ~2 min, refits Ran's model live
jupyter nbconvert --to notebook --execute --inplace 03_outliers.ipynb                    # seconds
```
No time to run anything? Open `notebooks_html/*.html` in a browser: same notebooks with outputs saved.

**Fastest live demo (about 5 seconds):** `python scripts/demo.py` prints every headline number and fits Ran's model live once. Add `--plots` to pop up the two key figures.

## Longer runs

| Command | Time | Reproduces |
|---|---|---|
| `python scripts/pca_plots.py` (add `--show`) | ~10 s | PCA of the gene data colored by lab and by growth rate (`figures/pca_by_*.png`) |
| `python scripts/outlier_fixes.py` | 2–5 min | Wayne deck slides 4, 5, 7: outlier counts, "94 of 101", the fixes table |
| `python scripts/outlier_fixes.py --skip-anchored` | ~1 min | Same, without the lab-anchored model row |
| `python scripts/mg1655_extra_checks.py` | 30–40 min | Footnote on slide 7: weaker penalty (58 to 62 outliers) and stretching (58 to 54) on MG1655 |
| `python scripts/verify_full.py data/Merged_Data_5.csv mg1655` (and `all`) | ~40 min each | Everything in `results/` from scratch |

### Training and testing a model of your choice
```bash
cd src
python3 main.py --model {CHOSEN_MODEL} --traits {NUM_TRAITS} --dataset {DATASET}
```
Ex:
```bash
python3 main.py --model bilinear_gd --traits 2 --dataset all
```

## What is where

| Path | What |
|---|---|
| `src/models/` | Selection of models to choose from. Contains Ran's bilinear model with new training strategies plus new nonlinear models. Look at models/README.md for more info. |
| `src/main.py` | Standard Train/Test pipeline. Choose the model and settings with command line arguments |
| `src/run_many.py` | Programmatic Grid-search/test of model(s) and hyperparameters |
| `src/model.py`, `src/splits.py` | Older path, still used by `scripts/demo.py`, `scripts/make_splits.py`, `scripts/als_train_vs_test.py` and the notebooks (Ran's model refit as `BilinearALS`). New work should use `src/main.py` and `src/preprocess.py`. |
| `eda/` | Exploratory data analysis; in-depth look at the data |
| `notebooks/` + `notebooks_html/` | 01 data and EDA, 02 baselines and model refit, 03 outliers (executed, with outputs) |
| `scripts/` | Full nested evaluation and the outlier-fix experiments |
| `results/` | Saved outputs: metrics, per-sample predictions, chosen settings, logs, `outlier_fixes/` |
| `figures/` | All figures used in the decks |
| `presentations/wayne_meeting/` | Deck for Prof. Hayes: model improvement, outliers, fixes, bug, questions |
| `presentations/class_presentation/` | Full Week 2 deck (with speaker notes), short EDA deck, presenter and Q&A guide |
| `reports/` | Code review of Ran's pipeline; first outlier report (first-pass numbers) |
| `ran_sa/` | Ran's simulated annealing: our C++ copy (`ran_sa.cpp`, `run_ran_sa.py`), his original code unchanged (`original/`), saved runs (`runs/`), and `LONG_RUN.md` for the days-long run |
| `legacy/first_pass_code/` | First version of the code; **numbers differ**, see `legacy/README.md` |

## Where each number comes from

| Claim | Evidence |
|---|---|
| 589 samples, 4,189 genes, 26 labs, 228 experiments | NB01 "Data at a glance" |
| Lab explains 87% of growth variation; 95% of the main expression pattern | NB01 "Growth is mostly a property of the lab", "Lab fingerprint" |
| MG1655 held-out experiments: Ran 0.88, genes only 0.85, lab's usual rate 0.89, conditions 0.16 | NB02 section 2; `results/verify_mg1655.csv` |
| Ran beats genes only (gap +0.02 to +0.06); tie with lab's usual rate | NB02 section 3 |
| Same equation, under a second per fit, scale fixed | NB02 section 1; `src/model.py` |
| Outliers 54 slow / 31 middle / 16 fast (90% / 7% / 28%); crp, fecI, hns knockouts | NB03; `scripts/outlier_fixes.py` |
| 94 of 101 outliers predicted near their lab's usual rate (30 of 31 middle) | `scripts/outlier_fixes.py` |
| Fixes table (weighting 281, half 198, no suspect rows 108, lab only 72, anchored 69) | `scripts/outlier_fixes.py`, `results/outlier_fixes/` |
| New labs: every model about 0 | NB02 section 5 |
| Objective bug | In Ran's repo: `md5sum 3-29-21_Database_Corrected/Obj*/Train_SA_C.cpp`, one hash for all three |

## Week 3: one lab at a time (for Prof. Hayes, Oct 26)

| Command | Time | What it does |
|---|---|---|
| `python scripts/week3_demo.py` (add `--plots`) | seconds | Prints every Week 3 number and opens the scatterplots |
| `python scripts/single_lab.py` | ~4 min | Reruns all Week 3 analyses into `results/week3/` and `figures/week3_*.png` |
| `python scripts/week3_figs.py` | seconds | The two small Week 3 figures (driven-gene check, evolution stages) |

What it covers, all on held-out experiments with settings chosen inside training data only:
1. **Baumstark alone** (255 samples, 85 rewired strains): Ran's model with genes only, with the rewiring (promoter + driven gene) as the environment input, with the top 100 genes, plus no-gene baselines. Sanity checks: the driven gene is raised in its own strains (19 of 20 genes, typically +3.4 SD); no single gene beats a shuffle test.
2. **GSE33147 alone** (96 samples): an evolution experiment (20/44/60 days on lactate or glycerol, plus the ancestor).
3. **Lab as an input** (MG1655, 507 samples): lab yes/no columns added to the environment side.
4. **Train on Baumstark, test on the other MG1655 labs.**

Deck and script: `presentations/wayne_meeting/week3/`.

## Week 4: Baumstark set aside

| Command | Time | What it does |
|---|---|---|
| `python scripts/week4_demo.py` (add `--plots`) | seconds | Prints every Week 4 number and opens the five figures |
| `python scripts/week4.py` | 3-5 min | Reruns the Week 4 analyses into `results/week4/` and `figures/week4_*.png` |
| `python scripts/week4_figs.py` | seconds | Samples and distinct growth values per lab |

1. **MG1655 without Baumstark** (252 samples, 9 labs): only 2 labs report more than two growth values; Ran's model 0.94 overall vs the lab average 0.94.
2. **GSE1121** (Covert lab): 7 strains (normal + appY, arcA, fnr, arcA fnr, oxyR, soxS knockouts) with and without oxygen. Inside the no-oxygen group, genes only ranks the knockouts (r 0.77); deleted genes are lower in their own strains.
3. **GSE33147 evolution**: 19 genes drop more than 2x on both sugars (acid stress gad/hde, biofilm csg); lactate populations raise lld and cyo genes.

Labs now have one fixed color on every plot (`src/labcolors.py`). Deck and script: `presentations/wayne_meeting/week4/`.

## Week 5: Ran's simulated annealing (as Prof. Hayes suggested, 10/27)

| Command | Time | What it does |
|---|---|---|
| `python scripts/week5_demo.py` (add `--plots`) | seconds | Prints every Week 5 number and opens the three figures |
| `python scripts/week5_sa.py` | ~2 min | Rebuilds `results/week5/` and `figures/week5_*.png` from the saved annealing runs |
| `python ran_sa/run_ran_sa.py --subset baumstark --iter 10000000 --jobs 4` | ~4 min | Ran's annealing (our C++ copy) on Baumstark, same 10 folds as our refit |
| `bash ran_sa/original/run_original.sh baumstark 10000000` | ~20-30 min | Ran's ORIGINAL R/C++ code, unchanged, same 10 folds |
| see `ran_sa/LONG_RUN.md` | hours to days | The "days of CPU" run |

1. **Baumstark, held-out**: our refit r -0.05, annealing (our copy, 10M moves/cycle) -0.06, Ran's original code -0.10. Same flat cloud.
2. **Longer runs** (our copy): training r 0.01 / 0.31 / 0.45 at 1M / 10M / 100M moves; held-out 0.02 / -0.06 / 0.10, all inside the chance range for 85 experiments (|r| < 0.21). Ran's code at 10M: training 0.30.
3. **Other MG1655 labs**: annealing r 0.78 (52 of 252 more than 1.5x off) vs our refit 0.94 (14) and lab average 0.94 (18).

Note: Ran's `Run_shell_C.R` ends with an R error (`cat` of a list) after it has written all `run_report_*.txt` files; the results are complete.
Deck and script: `presentations/wayne_meeting/week5/`.

## Corrections (Week 3)
* The 29 rows flagged as "shifted" (`results/eda_flags.csv`, `flag_shifted`) are **not errors**: 18 are Baumstark self-rewired strains (a gene's own promoter driving an extra copy, e.g. crp > crp) and 11 are the unevolved ancestor in GSE33147 ("WT" in the time column).
* In Baumstark, "crp / fecI / hns knockouts" in notebook 03 and the Week 2 decks are **rewired strains** (`Type.of.perturbation` = promoter, `Gene.perturbated` = driven gene), not knockouts. Numbers are unchanged.

## How we test (one paragraph)
Grouped 10-fold cross-validation: a tenth of the experiments is hidden, the model trains on the rest and predicts the
hidden ones; replicates of one experiment are never split. Every setting (penalties, number of traits) is chosen by an
inner 3-fold grouped CV on training data only. "Outlier" = prediction off by more than 1.5×.

## Class presentation 2 (11/6)

| Command | Time | What it does |
|---|---|---|
| `python scripts/pca_components.py` | ~10-15 min | Ravi's PCA idea: genes compressed to 2-50 components, same 10-fold test; writes `results/pca/` and `figures/pca_components.png` |
| `python scripts/penalty_check.py` | seconds | Baumstark: weaker penalty fits training up to r 1.00, unseen strains stay ~0.05 (`results/week5/penalty_check.json`) |
| `python scripts/split_80_20.py` | ~10 sec | Baumstark: 20 random 80/20 splits by experiment vs by sample; repeats leaking into the test set inflate the score (`results/week5/split_80_20.json`, `figures/week5_split_80_20.png`) |

Deck figures are in `figures/class2/`.

Numbers in `results/` were produced with the versions pinned in `requirements.txt`. Other library versions or machines can shift them slightly (mostly in the second decimal); the conclusions don't change.

## Standard splits for the whole team (11/4)

Every model should be tested on the same experiments. Splits are defined in `src/preprocess.py`

| Scheme | What | Use for |
|---|---|---|
| `group10` | The same 10 groups as every result in our decks (GroupKFold over experiments) | Final numbers |
| `split80` | One fixed 80/20 split by experiment (seed 0; = split #1 of `split_80_20.py`) | Quick tests (one split is noisy: −0.20 to 0.38 across 20 splits) |

Rules built in: split by experiment (all 3 repeats of a strain on one side), gene scaling and any missing-value fill
learned on the training part only, `load_data("unprocessed")` for Ran's unscaled inputs (his annealing). Genes have no missing values in
`Merged_Data_5.csv`; blanks in the 60 strain/medium/treatment columns mean "not this condition" and become 0.

Training/testing can be done using `train_and_test()` in `src/main.py`.
If splits need to be examined instead, use `split_and_preprocess()` in `src/preprocess.py`
```python
import sys; sys.path.insert(0, "src")
from preprocess import load_data, split_and_preprocess
data = load_data("baumstark")   # or "mg1655", "mg1655_no_baumstark", "all"
s = split_and_preprocess(
    data,
    split_scheme="group10", # or "split80" or None (for smart selection)
    fold=0,                 # or whichever fold is currently being done (if group10)
    top_genes=50,           # top 50 most informative genes, picked on this fold's training part only
)
"""
Used for training and testing:
s.X_gene_tr, s.X_gene_te    # gene inputs
s.X_env_tr, s.X_env_te       # environment inputs
s.y_tr, s.y_te              # outputs (growth rates)
"""
```

Gene subsets are chosen inside each fold: picking them once on all the 
data would leak the test set into the choice when using multiple folds.