"""Outlier fixes for the Wayne meeting deck (slides 4, 5 and 7). All 589 samples, held-out experiments.

Reproduces:
  * outlier counts by zone for Ran's refit model (54 slow / 31 middle / 16 fast = 101)
  * how many outliers are predicted closer to their lab's usual rate than to the real rate (94 of 101; 30 of 31 middle)
  * the fixes table: rarity weighting, half weighting, training without suspect rows,
    lab's usual rate only, and lab's usual rate + Ran's model for the difference (nested-tuned)

Needs results/verify_oof_all.csv, results/verify_choices_all.json and results/eda_flags.csv (in the repo)
and data/Merged_Data_5.csv. Runtime: about 2 to 5 minutes (the anchored model is tuned with nested CV).
Usage: python scripts/outlier_fixes.py [--skip-anchored]
"""
import os, sys, json, itertools, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from scipy.stats import gaussian_kde
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import load, BilinearALS

DATA = ROOT / "data" / "Merged_Data_5.csv"
RES = ROOT / "results"
OUT = RES / "outlier_fixes"; OUT.mkdir(exist_ok=True)
d, X, Y, y = load(str(DATA), mg1655_only=False)
EXP = d["Experiment"].values
STUDY = d["GEO.accession"].astype(str).values
FOLDS = list(GroupKFold(10).split(X, y, EXP))
ZONE = np.where(y < 0.3, "slow", np.where(y > 0.8, "fast", "middle"))
CHOICES = json.load(open(RES / "verify_choices_all.json"))["experiment|Ran model (traits chosen in CV)"]
SHIFT = pd.read_csv(RES / "eda_flags.csv")["flag_shifted"].values
GRID = list(itertools.product([1, 2, 3], [10, 100, 1000], [0.1, 1]))


def is_outlier(p):
    return np.maximum(p, y) / np.minimum(p, y) > 1.5


def summary(name, p):
    o = is_outlier(p)
    r = dict(variant=name, r=round(float(np.corrcoef(y, p)[0, 1]), 3),
             R2=round(float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)), 3),
             **{z: int((o & (ZONE == z)).sum()) for z in ["slow", "middle", "fast"]}, total=int(o.sum()))
    print(r, flush=True)
    return r


def lab_mean_log(train_idx, idx):
    """Each lab's usual (geometric-mean) growth rate, learned from training rows only."""
    gm = pd.Series(np.log(y[train_idx])).groupby(STUDY[train_idx]).mean()
    fallback = np.log(y[train_idx]).mean()
    return np.array([gm.get(STUDY[i], fallback) for i in idx])


def fit_weighted(Xtr, Ytr, ytr, sw, k, lg, le, n_iter=50):
    """Ran's model by alternating ridge least squares with per-sample weights (sw = 1 gives the usual fit)."""
    m = BilinearALS(k=k, lam_g=lg, lam_e=le)
    m.mu, m.sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xa = m._prep_x(Xtr); Ya = np.hstack([Ytr, np.ones((len(Ytr), 1))])
    t = np.log(ytr); m.t_mean = np.average(t, weights=sw); t = t - m.t_mean
    n = len(t); E = np.random.default_rng(0).normal(size=(k, Ya.shape[1])); E /= np.linalg.norm(E, axis=1, keepdims=True)
    Kx = Xa @ Xa.T
    for _ in range(n_iter):
        A = Ya @ E.T; K = Kx * (A @ A.T)
        a = sw * np.linalg.solve(K * sw[None, :] + lg * np.eye(n), t)      # weighted ridge, dual form
        G = (A * a[:, None]).T @ Xa
        B = Xa @ G.T; F = (B[:, :, None] * Ya[:, None, :]).reshape(n, -1)
        e = np.linalg.solve(F.T @ (F * sw[:, None]) + le * np.eye(F.shape[1]), F.T @ (sw * t)); E = e.reshape(k, -1)
        s_ = np.linalg.norm(E, axis=1, keepdims=True) + 1e-12; E, G = E / s_, G * s_
    m.G, m.E = G, E
    return m


def run_fixed(sw, keep=None):
    """Same per-fold settings the main run chose; only the weights or training rows change."""
    p = np.zeros_like(y)
    for f, (tr, te) in enumerate(FOLDS):
        if keep is not None: tr = tr[keep[tr]]
        c = CHOICES[f]
        p[te] = fit_weighted(X[tr], Y[tr], y[tr], sw[tr], c["k"], c["lam_g"], c["lam_e"]).predict(X[te], Y[te])
    return p


def run_anchored():
    """Lab's usual rate + Ran's model trained on each sample's difference from its lab (expression centered per lab).
    Every setting chosen by inner 3-fold grouped CV on training rows only."""
    Xc = X - pd.DataFrame(X).groupby(STUDY).transform("mean").values
    p = np.zeros_like(y); lab = np.zeros_like(y)
    for tr, te in FOLDS:
        inner = list(GroupKFold(3).split(tr, groups=EXP[tr])); best = None
        for k, lg, le in GRID:
            io = np.zeros(len(tr))
            for a, b in inner:
                ta, tb = tr[a], tr[b]
                m = BilinearALS(k=k, lam_g=lg, lam_e=le).fit(Xc[ta], Y[ta], np.exp(np.log(y[ta]) - lab_mean_log(ta, ta)))
                io[b] = m.predict(Xc[tb], Y[tb]) * np.exp(lab_mean_log(ta, tb))
            err = np.mean((np.log(io) - np.log(y[tr])) ** 2)
            if best is None or err < best[0]: best = (err, (k, lg, le))
        k, lg, le = best[1]
        m = BilinearALS(k=k, lam_g=lg, lam_e=le).fit(Xc[tr], Y[tr], np.exp(np.log(y[tr]) - lab_mean_log(tr, tr)))
        lab[te] = np.exp(lab_mean_log(tr, te))
        p[te] = m.predict(Xc[te], Y[te]) * lab[te]
    return p, lab


if __name__ == "__main__":
    t0 = time.time(); rows = []
    base = pd.read_csv(RES / "verify_oof_all.csv")["experiment|Ran model (traits chosen in CV)"].values
    rows.append(summary("Ran's model, refit (current)", base))
    lab = np.exp(np.concatenate([lab_mean_log(tr, te) for tr, te in FOLDS]))[np.argsort(np.concatenate([te for _, te in FOLDS]))]

    # Slide 5: are outliers predicted near their lab's usual rate?
    o = is_outlier(base); closer = np.abs(np.log(base / lab)) < np.abs(np.log(base / y))
    mid = o & (ZONE == "middle")
    print(f"\nOutliers predicted closer to lab's usual rate than to real rate: {int((closer & o).sum())} of {int(o.sum())}"
          f" (middle: {int((closer & mid).sum())} of {int(mid.sum())}); middle outliers from Baumstark: "
          f"{int((mid & pd.Series(STUDY).str.startswith('Baum').values).sum())}; non-MG1655 share of middle outliers: "
          f"{(d['Strain'].values[mid] != 'MG1655').mean():.2f} vs all middle {(d['Strain'].values[ZONE == 'middle'] != 'MG1655').mean():.2f}\n")

    # Slide 7: fixes
    kde = gaussian_kde(np.log(y)); w = 1 / kde(np.log(y)); w = w / w.mean()
    chk = run_fixed(np.ones_like(y)); print("check, refit with saved settings matches saved predictions:", np.allclose(chk, base, rtol=1e-4),
          "(False is normal on a different computer: the model starts from a random point, so counts move by about 5)")
    rows.append(summary("+ Ran's rarity weighting", run_fixed(w)))
    rows.append(summary("+ half-strength weighting", run_fixed(w ** 0.5)))
    rows.append(summary("Train without the 29 suspect rows", run_fixed(np.ones_like(y), keep=~SHIFT)))
    rows.append(summary("Lab's usual rate only, no genes", lab))
    if "--skip-anchored" not in sys.argv:
        anch, _ = run_anchored()
        rows.append(summary("Lab's usual rate + Ran's model for the difference", anch))
        pd.DataFrame(dict(actual=y, ran_refit=base, lab_usual=lab, anchored=anch)).to_csv(OUT / "outlier_fixes_oof_all.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "outlier_fixes_all.csv", index=False)
    print(f"\nsaved {OUT/'outlier_fixes_all.csv'}  ({time.time()-t0:.0f} s)")
