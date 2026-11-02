"""Verification run for the Week 2 deck.

Fixes vs evaluate.py:
  * every model's hyperparameters are tuned with GROUPED inner CV (no replicate leakage)
  * Ran's model picks the number of traits (1-3) inside the inner CV too
  * metrics on both growth-rate scale and log scale
  * study holdout run with and without per-study centering of expression (batch correction)
"""
import os, sys, json, itertools
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from model import load, BilinearALS

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "Merged_Data_5.csv")
TAG = sys.argv[2] if len(sys.argv) > 2 else "mg1655"
d, X, Y, y = load(DATA, mg1655_only=(TAG == "mg1655"))
EXP = d["Experiment"].values
STUDY = d["GEO.accession"].astype(str).values
ALPHAS = [0.1, 1, 10, 100, 1000, 1e4]
GRID = list(itertools.product([1, 2, 3], [10, 100, 1000], [0.1, 1]))


def study_center(X, studies):
    Xc = X.copy()
    for s in np.unique(studies):
        m = studies == s
        Xc[m] = X[m] - X[m].mean(0)
    return Xc


def std_fit(A):
    mu, sd = A.mean(0), A.std(0) + 1e-8
    return lambda B: (B - mu) / sd


def ridge_fit_predict(Atr, ttr, Ate, alpha):
    f = std_fit(Atr)
    m = Ridge(alpha=alpha).fit(f(Atr), ttr)
    return m.predict(f(Ate))


def tuned_ridge(Atr, ytr, gtr, Ate):
    t = np.log(ytr)
    best, bs = None, np.inf
    for a in ALPHAS:
        errs = []
        for i, j in GroupKFold(3).split(Atr, t, gtr):
            errs.append(np.mean((ridge_fit_predict(Atr[i], t[i], Atr[j], a) - t[j]) ** 2))
        if np.mean(errs) < bs:
            best, bs = a, np.mean(errs)
    return np.exp(ridge_fit_predict(Atr, t, Ate, best)), {"alpha": best}


def tuned_bilinear(Xtr, Ytr, ytr, gtr, Xte, Yte, grid=GRID):
    best, bs = None, np.inf
    for k, lg, le in grid:
        errs = []
        for i, j in GroupKFold(3).split(Xtr, ytr, gtr):
            m = BilinearALS(k=k, lam_g=lg, lam_e=le).fit(Xtr[i], Ytr[i], ytr[i])
            p = np.clip(m.predict(Xtr[j], Ytr[j]), 1e-3, None)
            errs.append(np.mean((np.log(p) - np.log(ytr[j])) ** 2))
        if np.mean(errs) < bs:
            best, bs = (k, lg, le), np.mean(errs)
    m = BilinearALS(k=best[0], lam_g=best[1], lam_e=best[2]).fit(Xtr, Ytr, ytr)
    return m.predict(Xte, Yte), {"k": best[0], "lam_g": best[1], "lam_e": best[2]}


def scores(y, p):
    p = np.clip(np.asarray(p, float), 1e-3, None)
    ly, lp = np.log(y), np.log(p)
    ratio = np.maximum(p, y) / np.minimum(p, y)
    return dict(r=np.corrcoef(y, p)[0, 1], r_log=np.corrcoef(ly, lp)[0, 1],
                R2=1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2),
                R2_log=1 - np.sum((ly - lp) ** 2) / np.sum((ly - ly.mean()) ** 2),
                within_1_5x=np.mean(ratio <= 1.5))


runs = [("experiment", X, EXP), ("study", X, STUDY), ("study_centered", study_center(X, STUDY), STUDY)]
models = ["environment only", "genes only", "genes + environment", "Ran model (traits chosen in CV)"]
out, oof, chosen = [], {}, {}
for split, XX, g in runs:
    cv = list(GroupKFold(10).split(XX, y, g))
    inner_groups = EXP  # inner tuning always groups by experiment (never splits replicates)
    for name in models:
        p = np.zeros_like(y); picks = []
        for tr, te in cv:
            if name == "environment only":
                pr, info = tuned_ridge(Y[tr], y[tr], inner_groups[tr], Y[te])
            elif name == "genes only":
                pr, info = tuned_ridge(XX[tr], y[tr], inner_groups[tr], XX[te])
            elif name == "genes + environment":
                A = np.hstack([XX, Y]); pr, info = tuned_ridge(A[tr], y[tr], inner_groups[tr], A[te])
            else:
                pr, info = tuned_bilinear(XX[tr], Y[tr], y[tr], inner_groups[tr], XX[te], Y[te])
            p[te] = pr; picks.append(info)
        sc = scores(y, p)
        row = dict(split=split, model=name, **{k: round(float(v), 3) for k, v in sc.items()})
        out.append(row); oof[f"{split}|{name}"] = p; chosen[f"{split}|{name}"] = picks
        print(row, flush=True)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
pd.DataFrame(out).to_csv(os.path.join(RES, f"verify_{TAG}.csv"), index=False)
pd.DataFrame(oof).assign(actual=y, experiment=EXP, study=STUDY).to_csv(os.path.join(RES, f"verify_oof_{TAG}.csv"), index=False)
json.dump(chosen, open(os.path.join(RES, f"verify_choices_{TAG}.json"), "w"), indent=1, default=float)
