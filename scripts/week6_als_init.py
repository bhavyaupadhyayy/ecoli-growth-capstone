"""Week 6: does starting Ran's annealing from the ALS solution help? (Prof. Hayes, 11/2)
Baumstark only, same 10 held-out groups as every other result. Compares, on strains the model never saw:
  - ALS in Ran's exact form (ran_sa/als_ran_form.py): the starting point
  - Ran's annealing from a random start (his usual way), 10M moves per cycle
  - Ran's annealing from the ALS start, at a cool start (pBad 0.1, 0.3) and at Ran's usual hot start (pBad 0.98)
Also looks at the slow growers (real growth below 0.25 per hour), where Prof. Hayes said we do worst.
Needs the runs in ran_sa/runs/ (see ran_sa/LONG_RUN.md). Usage: python scripts/week6_als_init.py   (seconds)
Writes results/week6/als_init.json and figures/week6_als_init.png
"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; RUNS = ROOT / "ran_sa" / "runs"
OUT = ROOT / "results" / "week6"; OUT.mkdir(parents=True, exist_ok=True)
LOW = 0.25

def load(run, als=False):
    pat = "fold*_als_pred.csv" if als else "fold*_pred.csv"
    fs = [f for f in sorted((RUNS / run).glob(pat)) if als or f.name.count("_") == 1]
    t = pd.concat([pd.read_csv(f) for f in fs]); return t[t.set == "test"].set_index("row").sort_index(), t[t.set == "train"]

def stats(y, p):
    ratio = np.maximum(p, y) / np.minimum(p, y); low = y < LOW
    return dict(r=round(float(np.corrcoef(y, p)[0, 1]), 3), within_1_5x=round(float((ratio <= 1.5).mean()), 3), outliers=int((ratio > 1.5).sum()),
                pred_min=round(float(p.min()), 3), pred_max=round(float(p.max()), 3),
                slow_growers=int(low.sum()), slow_mean_real=round(float(y[low].mean()), 3), slow_mean_pred=round(float(p[low].mean()), 3),
                slow_within_1_5x=round(float((ratio[low] <= 1.5).mean()), 3))

M = {"ALS start (Ran's form)": load("baumstark_iter10M_als_pbad0.3", als=True),
     "Annealing, random start (Ran's way)": load("baumstark_k1_iter10M"),
     "Annealing from ALS, cool start (pBad 0.1)": load("baumstark_iter10M_als_pbad0.1"),
     "Annealing from ALS, cool start (pBad 0.3)": load("baumstark_iter10M_als_pbad0.3"),
     "Annealing from ALS, hot start (pBad 0.98)": load("baumstark_iter10M_als_pbad0.98")}
y = M["ALS start (Ran's form)"][0].actual.values
res = {}
for k, (te, tr) in M.items():
    assert np.allclose(te.actual.values, y)
    res[k] = dict(heldout=stats(y, te.predicted.values), train_r=round(float(np.corrcoef(tr.actual, tr.predicted)[0, 1]), 3))
    h = res[k]["heldout"]
    print(f"{k:<44} held-out r {h['r']:5.2f}  within 1.5x {h['within_1_5x']:4.0%}  training r {res[k]['train_r']:5.2f}  "
          f"slow growers: real {h['slow_mean_real']:.2f}, predicted {h['slow_mean_pred']:.2f}")
json.dump(res, open(OUT / "als_init.json", "w"), indent=1)

show = ["ALS start (Ran's form)", "Annealing, random start (Ran's way)", "Annealing from ALS, cool start (pBad 0.3)"]
fig, axs = plt.subplots(1, 3, figsize=(13.8, 4.8)); lim = (0.05, 1)
for ax, k in zip(axs, show):
    p = M[k][0].predicted.values; low = y < LOW
    ax.scatter(y[~low], p[~low], s=14, c="#1f77b4", alpha=.7, label="other strains")
    ax.scatter(y[low], p[low], s=22, c="#d62728", alpha=.85, label=f"slow growers (< {LOW}/h)")
    ax.plot(lim, lim, "k-", lw=1); ax.plot(lim, [v * 1.5 for v in lim], "--", c="gray", lw=.8); ax.plot(lim, [v / 1.5 for v in lim], "--", c="gray", lw=.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")
    h = res[k]["heldout"]; ax.set_title(f"{k}\nr = {h['r']:.2f}, within 1.5x: {h['within_1_5x']:.0%}", fontsize=10)
axs[0].legend(fontsize=8, frameon=False, loc="upper left")
plt.suptitle("Baumstark, strains the model never saw (255 samples, same 10 groups), 10 million moves per cycle", fontsize=11)
plt.tight_layout(); plt.savefig(ROOT / "figures" / "week6_als_init.png", dpi=130); print("wrote figures/week6_als_init.png")
