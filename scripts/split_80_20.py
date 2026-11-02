"""Baumstark only: plain 80/20 train/test splits with our refit of Ran's model (BilinearALS, 1 trait, genes only).
Two ways to split, 20 random splits each:
  - by experiment: all 3 repeats of a strain go to the same side (honest: test strains are new)
  - by sample:     repeats can land on both sides (the test set then contains near-copies of training samples)
Penalty: strong (lam_g=1000), medium (10), weak (0.01).
Usage: python scripts/split_80_20.py      (about 10 seconds). Writes results/week5/split_80_20.json and figures/week5_split_80_20.png
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from model import load, BilinearALS
from labcolors import lab_name

D, X, Y, y = load(str(ROOT / "data" / "Merged_Data_5.csv"))
b = lab_name(D["GEO.accession"]) == "Baumstark"
Xb, yb, gb = X[b], y[b], D["Experiment"].values[b]; Yb = np.zeros((len(yb), 0))
r = lambda a, p: float(np.corrcoef(a, p)[0, 1]) if np.std(p) > 1e-12 else 0.0
splits = {"by experiment": list(GroupShuffleSplit(20, test_size=0.2, random_state=0).split(Xb, yb, gb)),
          "by sample": list(ShuffleSplit(20, test_size=0.2, random_state=0).split(Xb))}
res, keep = {}, {}
for how, sp in splits.items():
    for name, lam in [("strong", 1000), ("medium", 10), ("weak", 0.01)]:
        rs, ws = [], []
        for i, (tr, te) in enumerate(sp):
            p = BilinearALS(k=1, lam_g=lam, lam_e=1.0, n_iter=100).fit(Xb[tr], Yb[tr], yb[tr]).predict(Xb[te], Yb[te])
            rs.append(r(yb[te], p)); ws.append(float(np.mean(np.maximum(p, yb[te]) / np.minimum(p, yb[te]) <= 1.5)))
            if i == 0 and name == "medium": keep[how] = (yb[te], p)
        res[f"{how}, {name} penalty"] = dict(test_r_median=round(float(np.median(rs)), 2), test_r_min=round(min(rs), 2), test_r_max=round(max(rs), 2),
                                             within_1_5x_median=round(float(np.median(ws)), 2), splits=len(rs))
        print(f"{how:>13}, {name:>6} penalty: test r median {np.median(rs):5.2f} (range {min(rs):5.2f} to {max(rs):5.2f}), within 1.5x {np.median(ws):.0%}")
json.dump(res, open(ROOT / "results" / "week5" / "split_80_20.json", "w"), indent=1)

fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.8)); lim = (0.05, 1)
for ax, how in zip(axs, ["by experiment", "by sample"]):
    a, p = keep[how]; ax.scatter(a, p, s=18, c="#1f77b4", alpha=.75)
    ax.plot(lim, lim, "k-", lw=1); ax.plot(lim, [v * 1.5 for v in lim], "--", c="gray", lw=.8); ax.plot(lim, [v / 1.5 for v in lim], "--", c="gray", lw=.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")
    m = res[f"{how}, medium penalty"]
    ax.set_title(f"80/20 split {how}\none split shown; median test r over 20 splits = {m['test_r_median']:.2f}", fontsize=10)
plt.suptitle("Baumstark only, our refit of Ran's model (genes only)", fontsize=11); plt.tight_layout()
plt.savefig(ROOT / "figures" / "week5_split_80_20.png", dpi=130); print("wrote figures/week5_split_80_20.png")
