import sys, json, itertools
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from model import load, BilinearALS, metrics

DATA = sys.argv[1]
MG = len(sys.argv) > 2 and sys.argv[2] == "mg1655"
d, X, Y, y = load(DATA, mg1655_only=MG)
groups = {"experiment": d["Experiment"].values, "study": d["GEO.accession"].astype(str).values}
ALPHAS = np.logspace(-2, 5, 15)
GRID = list(itertools.product([1, 10, 100, 1000], [0.1, 1, 10]))


def ridge(cols):
    def f(Xtr, Ytr, ytr, Xte, Yte):
        A = np.hstack([m for m, use in zip((Xtr, Ytr), cols) if use])
        B = np.hstack([m for m, use in zip((Xte, Yte), cols) if use])
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(A, np.log(ytr))
        return np.exp(m.predict(B))
    return f


def bilinear(k):
    def f(Xtr, Ytr, ytr, Xte, Yte, gtr):
        inner = GroupKFold(n_splits=3)
        best, bscore = None, np.inf
        for lg, le in GRID:
            errs = []
            for a, b in inner.split(Xtr, ytr, gtr):
                m = BilinearALS(k=k, lam_g=lg, lam_e=le).fit(Xtr[a], Ytr[a], ytr[a])
                p = np.clip(m.predict(Xtr[b], Ytr[b]), 1e-3, None)
                errs.append(np.mean((np.log(p) - np.log(ytr[b])) ** 2))
            if np.mean(errs) < bscore:
                best, bscore = (lg, le), np.mean(errs)
        m = BilinearALS(k=k, lam_g=best[0], lam_e=best[1]).fit(Xtr, Ytr, ytr)
        return m.predict(Xte, Yte)
    return f


models = {
    "mean only": None,
    "environment only (ridge)": ridge((False, True)),
    "genes only (ridge)": ridge((True, False)),
    "genes + environment additive (ridge)": ridge((True, True)),
    "Ran bilinear, k=1 (ALS)": bilinear(1),
    "Ran bilinear, k=2 (ALS)": bilinear(2),
    "Ran bilinear, k=3 (ALS)": bilinear(3),
}

results, oof_store = [], {}
for split, g in groups.items():
    n_splits = 10 if split == "experiment" else min(10, len(np.unique(g)))
    cv = list(GroupKFold(n_splits=n_splits).split(X, y, g))
    for name, fn in models.items():
        oof = np.zeros_like(y)
        for tr, te in cv:
            if fn is None:
                oof[te] = np.exp(np.mean(np.log(y[tr])))
            elif "bilinear" in name:
                oof[te] = fn(X[tr], Y[tr], y[tr], X[te], Y[te], g[tr])
            else:
                oof[te] = fn(X[tr], Y[tr], y[tr], X[te], Y[te])
        row = dict(split=split, model=name, **metrics(y, oof))
        results.append(row); print(row, flush=True)
        oof_store[f"{split}|{name}"] = oof

tag = "mg1655" if MG else "all"
pd.DataFrame(results).to_csv(f"{HERE}/results_{tag}.csv", index=False)
pd.DataFrame(oof_store).assign(actual=y).to_csv(f"{HERE}/oof_{tag}.csv", index=False)
