# Running Ran's annealing for days on OpenLab (Slurm)

Prof. Hayes (11/2): run Ran's annealing far longer than our 100 million moves (1 billion and up), as long as it takes,
and try starting it from the ALS solution at a cooler temperature. This folder does that with one Slurm job array:
10 tasks, one per held-out group, the same 10 groups as every result in our decks.

## 1. One-time setup (about 10 minutes)

On your Mac, in Terminal:

```bash
ssh YOUR_UCINETID@openlab.ics.uci.edu
```

(Log in with your UCI password and Duo if asked. If that host name doesn't work, check the ICS OpenLab help page.)

On OpenLab:

```bash
git clone https://github.com/bhavyaupadhyayy/ecoli-growth-capstone.git
cd ecoli-growth-capstone
mkdir -p data
```

Copy the data file up from your Mac (open a **second** Terminal window on your Mac for this):

```bash
scp ~/Desktop/capstone/data/Merged_Data_5.csv YOUR_UCINETID@openlab.ics.uci.edu:~/ecoli-growth-capstone/data/
```

Back on OpenLab:

```bash
sinfo -o "%P %l %c"          # lists the queues, their time limit, and cores per machine. Note the time limit.
bash slurm/setup_openlab.sh  # installs packages, builds the program, runs a 1-minute test
```

If the time limit `sinfo` shows is shorter than 2 days, change the `#SBATCH --time=` line in
`slurm/ran_sa_array.sbatch` to that limit. Nothing is lost when a task hits the limit (see step 3).

## 2. Submit the runs

From the repo folder on OpenLab:

```bash
# Ran's annealing, random start, 1 billion moves per cycle (about 2 hours per group on one core)
sbatch --export=ALL,ITER=1000000000 slurm/ran_sa_array.sbatch

# Same length, but starting from the ALS solution at a cooler temperature (Prof. Hayes's idea)
sbatch --export=ALL,ITER=1000000000,INIT=als,PBAD=0.3 slurm/ran_sa_array.sbatch

# The really long one: 10 billion moves per cycle (about a day per group)
sbatch --export=ALL,ITER=10000000000 slurm/ran_sa_array.sbatch
```

Each command starts 10 tasks that run at the same time if OpenLab has the cores free.

Check on them:

```bash
squeue -u $USER                                # what's running or waiting
tail -3 ran_sa/runs/*/fold00_log.txt           # progress of group 1 in each run
```

## 3. If a task stops early

Time limit, a machine restart, or `scancel`: just submit **the exact same command again**. Each group saves its state
every few percent of the run and picks up from the last save. (A resumed run is the same run continued; the numbers
won't match an uninterrupted run digit for digit, because the annealing is random.)

## 4. Get the results

Any time, even mid-run (uses each group's latest save):

```bash
python3 ran_sa/run_ran_sa.py --summarize ran_sa/runs/baumstark_iter1000000000_random
```

That writes `summary.json` (held-out and training agreement), `test_predictions.csv`, and `scatter.png` into the run's
folder. Bring the folder back to your Mac with:

```bash
scp -r YOUR_UCINETID@openlab.ics.uci.edu:~/ecoli-growth-capstone/ran_sa/runs/baumstark_iter1000000000_random ~/Desktop/
```

## Run names

| Command | Folder in `ran_sa/runs/` |
|---|---|
| `ITER=1000000000` | `baumstark_iter1000000000_random` |
| `ITER=1000000000,INIT=als,PBAD=0.3` | `baumstark_iter1000000000_als_pbad0.3` |
| `ITER=10000000000` | `baumstark_iter10000000000_random` |

Options: `ITER` moves per cycle (Ran's default 10000000; his code runs 2 cycles), `INIT` `random` or `als`,
`PBAD` starting "accept a bad move" rate (Ran uses 0.98; with an ALS start use 0.1 to 0.4), `SUBSET`
(`baumstark` default, or `mg1655_no_baumstark`), `NAME` to override the folder name.
