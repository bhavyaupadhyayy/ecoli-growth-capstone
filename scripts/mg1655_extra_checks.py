"""Extra fixes tried on MG1655 only (mentioned in the footnote of the fixes slide): a weaker ridge penalty and
stretching predictions. Both are tuned with nested grouped CV. Runtime: about 30 to 40 minutes.
Usage: python scripts/mg1655_extra_checks.py
"""
import os, sys, itertools
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import load, BilinearALS
d, X, Y, y = load(str(ROOT / "data" / "Merged_Data_5.csv"), mg1655_only=True); g = d["Experiment"].values
ZONE = np.where(y < 0.3, "slow", np.where(y > 0.8, "fast", "middle"))
G_BASE = list(itertools.product([1, 2, 3], [10, 100, 1000], [0.1, 1]))
G_EXT = list(itertools.product([1, 2, 3], [0.1, 1, 10, 100], [0.1, 1]))


def nested(grid, stretch=False):
    p = np.zeros_like(y)
    for tr, te in GroupKFold(10).split(X, y, g):
        inner = list(GroupKFold(3).split(tr, groups=g[tr])); best = None
        for k, lg, le in grid:
            io = np.zeros(len(tr))
            for a, b in inner:
                io[b] = BilinearALS(k=k, lam_g=lg, lam_e=le).fit(X[tr][a], Y[tr][a], y[tr][a]).predict(X[tr][b], Y[tr][b])
            err = np.mean((np.log(io) - np.log(y[tr])) ** 2)
            if best is None or err < best[0]: best = (err, (k, lg, le), io.copy())
        k, lg, le = best[1]; q = BilinearALS(k=k, lam_g=lg, lam_e=le).fit(X[tr], Y[tr], y[tr]).predict(X[te], Y[te])
        if stretch:  # log y = a + b log pred, fitted on inner out-of-fold predictions (training rows only)
            b_, a_ = np.polyfit(np.log(best[2]), np.log(y[tr]), 1); q = np.exp(a_ + b_ * np.log(q))
        p[te] = q
    o = np.maximum(p, y) / np.minimum(p, y) > 1.5
    return dict(r=round(float(np.corrcoef(y, p)[0, 1]), 3), **{z: int((o & (ZONE == z)).sum()) for z in ["slow", "middle", "fast"]}, total=int(o.sum()))


rows = []
for name, kw in [("current settings grid", dict(grid=G_BASE)), ("weaker penalty allowed", dict(grid=G_EXT)), ("current + stretch", dict(grid=G_BASE, stretch=True))]:
    r = dict(variant=name, **nested(**kw)); print(r, flush=True); rows.append(r)
out = ROOT / "results" / "outlier_fixes"; out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out / "mg1655_extra_checks.csv", index=False)
