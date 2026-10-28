#!/usr/bin/env bash
# Run Ran Wei's ORIGINAL code (Obj1 folder, unmodified) on a subset, with the same 10 held-out-experiment folds as our ALS model.
# Usage: bash ran_sa/original/run_original.sh baumstark 10000000       # Ran's default length (moves per cycle), ~15-20 min per fold
#        bash ran_sa/original/run_original.sh baumstark 1000000000     # long run (100x longer)
# Ran's code runs the 10 folds in parallel, one per physical core (registerDoMC(detectCores)).
# Moves per cycle should be a multiple of 500,000 (Ran's code checks for the end only every 500,000 moves).
# Needs R with: Rcpp RcppArmadillo RcppEigen foreach doParallel doMC dplyr stringr stringi (see ran_sa/LONG_RUN.md).
set -euo pipefail
SUB=${1:-baumstark}; ITER=${2:-10000000}; SEED=${3:-5}
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/prepare_folds.py" "$SUB"
W="$HERE/work_${SUB}"; R="$W/iter${ITER}_seed${SEED}"; mkdir -p "$R"
cp "$HERE"/{Run_shell_C.R,Main_new_C_par.R,Func_Support.R,Train_SA_C.cpp,GetpBad.cpp,Getweight.cpp} "$R/"
export LANG=C.UTF-8 LC_ALL=C.UTF-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$R" && nohup Rscript Run_shell_C.R ../data.csv "$SEED" 1 0.99 "$ITER" $(cat "$W/folds.txt") > run.log 2>&1 &
echo "Started in $R"
echo "Progress:  tail -f $R/run_report_1.txt"
echo "Results:   python3 $HERE/summarize_original.py $R"
