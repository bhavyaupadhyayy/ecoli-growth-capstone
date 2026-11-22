# Running Ran's annealing for days ("let it run for a few days of CPU" — Prof. Hayes, 10/27)

**On OpenLab (Slurm), see `slurm/README.md`.** That is the main route for the 1 billion+ runs (Prof. Hayes, 11/2).

New options (11/2): `--init als` starts the annealing from the ALS solution of Ran's exact form (`ran_sa/als_ran_form.py`);
`--pbad-start 0.3` sets a cooler starting temperature (Ran's is 0.98); `--fold N` runs one group only (one Slurm task);
a stopped run resumes from its last save when the same command is run again.

There are two ways to run Ran Wei's simulated annealing (SA). Both use **the same 10 held-out-experiment folds** as our
refit (ALS), so all results are directly comparable.

| | What it is | Speed (one CPU core, Baumstark) |
|---|---|---|
| `ran_sa/ran_sa.cpp` + `run_ran_sa.py` | Our C++ copy of Ran's Obj1 code. Same objective, moves, warm-up, cooling and 2 cycles. Checked against his original. Saves predictions every `--ckpt` moves, so you can stop it any time and still get results. | ~260,000 moves/s |
| `ran_sa/original/` | Ran's own files (`Obj1` folder), unmodified, run through his `Run_shell_C.R`. | slower (R + his code); see the timing in the run log |

"Moves per cycle" is Ran's `Iter` (he used 10,000,000). His code runs 2 cycles, so a fold does 2 × Iter moves.

## How long things take (our copy, one fold per core)

| Moves per cycle | Per fold | 10 folds on 10 cores | 10 folds on 4 cores |
|---|---|---|---|
| 10M (Ran's default) | ~1.3 min | ~1.3 min | ~4 min |
| 100M | ~13 min | ~13 min | ~40 min |
| 1B | ~2 h | ~2 h | ~6 h |
| 10B | ~21 h | ~1 day | ~2.5 days |

So "a few days of CPU" = **10B moves per cycle** on a machine with 4–10 cores.

## Setup (Mac or Linux)

```bash
cd ~/Downloads/ecoli-growth-capstone          # the repo folder
# data/Merged_Data_5.csv must be there (not in git)
pip install numpy pandas scikit-learn matplotlib
# Mac: xcode-select --install  (gives g++/clang). Linux: sudo apt install g++
```

## Run our copy (recommended for the long run)

```bash
# quick check (about 2 minutes on 10 cores)
python3 ran_sa/run_ran_sa.py --subset baumstark --iter 10000000 --jobs 10 --name check_10M

# the long run, in the background so you can close the terminal
nohup python3 ran_sa/run_ran_sa.py --subset baumstark --iter 10000000000 --jobs 10 --ckpt 500000000 --name baumstark_10B > baumstark_10B.out 2>&1 &

# any time, even mid-run: summarize the latest saved predictions -> summary.json, test_predictions.csv, scatter.png
python3 ran_sa/run_ran_sa.py --summarize ran_sa/runs/baumstark_10B
```

- `--jobs` = number of folds at once; set it to your number of cores (`sysctl -n hw.ncpu` on Mac, `nproc` on Linux).
- `--subset mg1655_no_baumstark` runs the other MG1655 labs instead (Baumstark set aside).
- `--folds loo` uses Ran's leave-one-experiment-out setup instead (85 folds on Baumstark, so 8.5x the CPU).
- On a Mac, keep it awake: `caffeinate -i nohup python3 ...`.

## Run Ran's original code (to show it is his code, unchanged)

```bash
# R packages (once):
Rscript -e 'install.packages(c("Rcpp","RcppArmadillo","RcppEigen","foreach","doParallel","doMC","dplyr","stringr","stringi"), repos="https://cloud.r-project.org")'
bash ran_sa/original/run_original.sh baumstark 10000000        # Ran's default length
bash ran_sa/original/run_original.sh baumstark 1000000000      # 100x longer
python3 ran_sa/original/summarize_original.py ran_sa/original/work_baumstark/iter10000000_seed5
```

His code runs the folds in parallel, one per physical core. Moves per cycle should be a multiple of 500,000.

## What to look at

- `summary.json`: `test` = held-out experiments (the honest number), `train` = samples the model saw.
- `scatter.png`: real vs predicted for the held-out experiments.
- If longer runs only raise the `train` numbers and the `test` cloud stays flat, the extra CPU is fitting noise.
