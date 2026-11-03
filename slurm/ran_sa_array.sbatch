#!/bin/bash
# Ran's annealing on OpenLab: one Slurm array task per held-out group (10 groups, same as all our results).
# Submit (from the repo folder):
#   sbatch --export=ALL,ITER=1000000000 slurm/ran_sa_array.sbatch                       # 1 billion moves per cycle, random start
#   sbatch --export=ALL,ITER=1000000000,INIT=als,PBAD=0.3 slurm/ran_sa_array.sbatch     # start from the ALS solution, cooler start
# If a task is stopped (time limit, node restart), submit the SAME command again: each group picks up from its last save.
#SBATCH --job-name=ran_sa
#SBATCH --array=0-9
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=vulcan
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
ITER=${ITER:-1000000000}; INIT=${INIT:-random}; PBAD=${PBAD:-}; SUBSET=${SUBSET:-baumstark}
NAME=${NAME:-${SUBSET}_iter${ITER}_${INIT}${PBAD:+_pbad$PBAD}}
CKPT=${CKPT:-$(( ITER / 20 > 1000000 ? ITER / 20 : 1000000 ))}
[ -x ran_sa/ran_sa ] || { echo "ran_sa/ran_sa not built: run 'bash slurm/setup_openlab.sh' first"; exit 1; }
args=(--subset "$SUBSET" --iter "$ITER" --fold "$SLURM_ARRAY_TASK_ID" --jobs 1 --ckpt "$CKPT" --name "$NAME" --init "$INIT")
[ -n "$PBAD" ] && args+=(--pbad-start "$PBAD")
echo "$(date) start group $SLURM_ARRAY_TASK_ID of $NAME on $(hostname)"
python3 ran_sa/run_ran_sa.py "${args[@]}"
echo "$(date) done group $SLURM_ARRAY_TASK_ID"
