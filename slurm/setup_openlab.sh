#!/bin/bash
# One-time setup on OpenLab (run from the repo folder): Python packages, build the annealing program, 1-group smoke test.
set -euo pipefail
mkdir -p slurm_logs
python3 -m pip install --user -r requirements.txt
g++ -O3 -std=c++17 -o ran_sa/ran_sa ran_sa/ran_sa.cpp
[ -f data/Merged_Data_5.csv ] || { echo "Put Merged_Data_5.csv in data/ first"; exit 1; }
echo "Smoke test: 1 group, 1 million moves (about 1 minute)..."
python3 ran_sa/run_ran_sa.py --subset baumstark --iter 1000000 --fold 0 --jobs 1 --name smoke_test
tail -2 ran_sa/runs/smoke_test/fold00_log.txt
echo "Setup OK. Next: sbatch --export=ALL,ITER=1000000000 slurm/ran_sa_array.sbatch"
