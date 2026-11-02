"""Does Ran's model underfit Baumstark? Weaken the penalty and compare training fit vs held-out fit.
Baumstark only (255 samples, 85 experiments), our refit (BilinearALS, 1 trait), same 10 held-out-experiment folds as weeks 3-5.
For each penalty setting: train r = fit on the samples it learned from (pooled over the 10 folds),
held-out r = fit on experiments it never saw.  Usage: python scripts/penalty_check.py   (a few seconds)
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from model import load, BilinearALS
from labcolors import lab_name

D, X, Y, y = load(str(ROOT / "data" / "Merged_Data_5.csv"))
b = lab_name(D["GEO.accession"]) == "Baumstark"
Xb, yb, gb = X[b], y[b], D["Experiment"].values[b]
Yb = np.zeros((len(yb), 0))   # Baumstark: one medium, no condition varies, so genes only (same as week 3 "genes only")
folds = list(GroupKFold(10).split(Xb, yb, gb))
r = lambda a, p: float(np.corrcoef(a, p)[0, 1]) if np.std(p) > 1e-12 else 0.0

out = []
print(f"Baumstark: {len(yb)} samples, {len(set(gb))} experiments, {Xb.shape[1]} genes\n")
print(f"{'gene penalty':>12} | {'train r':>7} | {'held-out r':>10} | {'held-out within 1.5x':>20}")
for lam in [1000, 100, 10, 1, 0.1, 0.01, 0.001]:
    tr_y, tr_p, te_p = [], [], np.zeros_like(yb)
    for tr, te in folds:
        m = BilinearALS(k=1, lam_g=lam, lam_e=1.0, n_iter=100).fit(Xb[tr], Yb[tr], yb[tr])
        tr_y += list(yb[tr]); tr_p += list(m.predict(Xb[tr], Yb[tr])); te_p[te] = m.predict(Xb[te], Yb[te])
    w = float(np.mean(np.maximum(te_p, yb) / np.minimum(te_p, yb) <= 1.5))
    row = dict(lam_g=lam, train_r=round(r(np.array(tr_y), np.array(tr_p)), 3), heldout_r=round(r(yb, te_p), 3), heldout_within_1_5x=round(w, 3))
    out.append(row); print(f"{lam:>12g} | {row['train_r']:>7.3f} | {row['heldout_r']:>10.3f} | {w:>19.0%}")
(ROOT / "results" / "week5").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "results" / "week5" / "penalty_check.json", "w"), indent=1)
print("\nwrote results/week5/penalty_check.json")
