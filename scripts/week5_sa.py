"""Week 5: Ran's simulated annealing (SA), as Prof. Hayes suggested ("try Ran's SA algorithm and let it run for a few days of CPU").
Compares, on the SAME 10 held-out-experiment folds:
  - our refit of Ran's model (alternating ridge, "ALS")
  - Ran's annealing, our fast C++ copy (ran_sa/ran_sa.cpp) at 1M / 10M / 100M moves per cycle
  - Ran's annealing, his ORIGINAL R/C++ code, unmodified (ran_sa/original), at his default 10M moves per cycle
on Baumstark, and on the other MG1655 labs (Baumstark set aside).
Needs the SA runs to exist first (see ran_sa/LONG_RUN.md). Usage: python scripts/week5_sa.py
Writes results/week5/week5_results.json and figures/week5_*.png
"""
import os, sys, json, glob, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from model import load, BilinearALS
from labcolors import lab_name, color
OUT = ROOT / "results" / "week5"; OUT.mkdir(parents=True, exist_ok=True); FIG = ROOT / "figures"; RUNS = ROOT / "ran_sa" / "runs"
D, X, Y, y = load(str(ROOT / "data" / "Merged_Data_5.csv"), mg1655_only=False)
LAB = lab_name(D["GEO.accession"]); EXP = D["Experiment"].values
GRID = [(k, lg, le) for k in [1, 2, 3] for lg in [10, 100, 1000] for le in [0.1, 1, 10]]

def varying(Z): return Z[:, Z.std(0) > 0]
def als_cv(Xs, Ys, ys, gs):
    """Our refit of Ran's model, settings picked inside the training folds (same as weeks 3-4)."""
    p = np.zeros_like(ys)
    for tr, te in GroupKFold(10).split(Xs, ys, gs):
        inner = list(GroupKFold(3).split(tr, groups=gs[tr])); best = None
        for st in GRID:
            io = np.zeros(len(tr))
            for a, b in inner: io[b] = BilinearALS(k=st[0], lam_g=st[1], lam_e=st[2]).fit(Xs[tr][a], Ys[tr][a], ys[tr][a]).predict(Xs[tr][b], Ys[tr][b])
            e = np.mean((np.log(np.clip(io, 1e-6, None)) - np.log(ys[tr])) ** 2)
            if best is None or e < best[0]: best = (e, st)
        st = best[1]; p[te] = BilinearALS(k=st[0], lam_g=st[1], lam_e=st[2]).fit(Xs[tr], Ys[tr], ys[tr]).predict(Xs[te], Ys[te])
    return p

def summ(ys, p):
    p = np.asarray(p, float); ok = p > 0
    ratio = np.where(ok, np.maximum(p, ys) / np.where(ok, np.minimum(p, ys), 1), np.inf)
    r = float(np.corrcoef(ys, p)[0, 1]) if np.std(p) > 1e-9 else 0.0
    return dict(r=round(r, 3), within_1_5x=round(float((ratio <= 1.5).mean()), 3), outliers=int((ratio > 1.5).sum()), n=int(len(ys)),
                pred_min=round(float(p.min()), 3), pred_max=round(float(p.max()), 3))

def within(ys, p, groups, min_n=6):
    out = {}
    for g in pd.unique(groups):
        q = groups == g
        if q.sum() >= min_n and np.std(ys[q]) > 0: out[str(g)] = round(float(np.corrcoef(ys[q], p[q])[0, 1]), 2) if np.std(p[q]) > 1e-9 else 0.0
    return out

def sa_run(name, n):
    """Held-out (test) and training predictions of a port run, test aligned to subset rows."""
    t = pd.concat([pd.read_csv(f) for f in sorted((RUNS / name).glob("fold*_pred.csv"))])
    t = t[t.stage == "final"] if "final" in set(t.stage) else t
    te = t[t.set == "test"].drop_duplicates("row").set_index("row").reindex(range(n)); tr = t[t.set == "train"]
    return te.predicted.values, tr

def axes_fmt(ax, lim=(0.05, 2)):
    ax.plot(lim, lim, "k-", lw=1); ax.plot(lim, [v * 1.5 for v in lim], "--", c="gray", lw=.8); ax.plot(lim, [v / 1.5 for v in lim], "--", c="gray", lw=.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")

res = {}
# ---------------- Baumstark ----------------
b = LAB == "Baumstark"; yb = y[b]; gb = EXP[b]; nb = int(b.sum())
P = {"Our refit (ALS)": als_cv(X[b], varying(Y[b]) if varying(Y[b]).shape[1] else np.zeros((nb, 0)), yb, gb)}
TRAIN = {}
for it, nm in [("1M", "baumstark_k1_iter1M"), ("10M", "baumstark_k1_iter10M"), ("100M", "baumstark_k1_iter100M")]:
    if (RUNS / nm).exists() and len(list((RUNS / nm).glob("fold*_pred.csv"))) == 10:
        p, tr = sa_run(nm, nb); P[f"Ran's annealing, our copy, {it}"] = p; TRAIN[it] = summ(tr.actual.values, tr.predicted.values)
# Ran's original code (unmodified), 10M moves per cycle. His code reorders the samples inside a test fold, so we keep its own
# (actual, predicted) pairs; the actual values match the fold's samples exactly (checked: same counts per fold).
ACT = {k: yb for k in P}
orig = ROOT / "ran_sa" / "original" / "work_baumstark" / "iter10000000_seed5_test_predictions.csv"
if orig.exists():
    t = pd.read_csv(orig)
    if len(t) == nb: P["Ran's original code, 10M"] = t.predicted.values; ACT["Ran's original code, 10M"] = t.actual.values
res["baumstark"] = {k: summ(ACT.get(k, yb), v) for k, v in P.items() if not np.isnan(v).any()}
res["baumstark_training_fit"] = TRAIN
def exp_level(ys, p, gs, nboot=5000):
    """r between experiment averages (85 experiments), with a 95% bootstrap range over experiments: is it different from 0?"""
    e = pd.DataFrame(dict(y=ys, p=p, g=gs)).groupby("g").mean(); rng = np.random.default_rng(0); bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(e), len(e)); bs.append(np.corrcoef(e.y.values[i], e.p.values[i])[0, 1])
    return dict(experiments=int(len(e)), r=round(float(np.corrcoef(e.y, e.p)[0, 1]), 3), range95=[round(float(v), 2) for v in np.nanpercentile(bs, [2.5, 97.5])])
res["baumstark_experiment_level"] = {k: exp_level(yb, v, gb) for k, v in P.items() if k in ACT and ACT[k] is yb}
print("experiment level:", json.dumps(res["baumstark_experiment_level"], indent=1))
osum = ROOT / "ran_sa" / "original" / "work_baumstark" / "iter10000000_seed5_summary.json"
if osum.exists(): res["baumstark_original_code"] = json.load(open(osum))
print(json.dumps(res["baumstark"], indent=1)); print("training:", json.dumps(TRAIN, indent=1))

# Figure 1: Baumstark held-out, three panels
show = [k for k in ["Our refit (ALS)", "Ran's annealing, our copy, 10M", "Ran's original code, 10M"] if k in res["baumstark"]]
fig, axs = plt.subplots(1, len(show), figsize=(4.6 * len(show), 4.6))
for ax, k in zip(np.atleast_1d(axs), show):
    ax.scatter(ACT.get(k, yb), np.clip(P[k], 0.05, None), s=14, c=color("Baumstark"), alpha=.7); axes_fmt(ax)
    s = res["baumstark"][k]; ax.set_title(f"{k}\nr = {s['r']:.2f}, within 1.5x: {s['within_1_5x']:.0%}", fontsize=10)
plt.suptitle("Baumstark, held-out experiments (255 samples, same 10 folds)", fontsize=11); plt.tight_layout(); plt.savefig(FIG / "week5_sa_baumstark.png", dpi=130); plt.close()

# Figure 2: longer annealing -> training fit vs held-out
its = [k for k in ["1M", "10M", "100M"] if k in TRAIN]
if its:
    fig, ax = plt.subplots(figsize=(6.2, 4.4)); xs = [1e6, 1e7, 1e8][:len(its)]
    ax.plot(xs, [TRAIN[k]["r"] for k in its], "o-", c="#2F6F64", lw=2, label="training samples (seen)")
    ax.plot(xs, [res["baumstark"][f"Ran's annealing, our copy, {k}"]["r"] for k in its], "o-", c="#E08A2C", lw=2, label="held-out experiments (unseen)")
    if "baumstark_original_code" in res and "Ran's original code, 10M" in res["baumstark"]:
        ax.scatter([1e7], [res["baumstark_original_code"]["train_r"]], s=110, marker="^", facecolors="none", edgecolors="#2F6F64", lw=2, zorder=5, label="Ran's original code, training")
        ax.scatter([1e7], [res["baumstark"]["Ran's original code, 10M"]["r"]], s=110, marker="^", facecolors="none", edgecolors="#E08A2C", lw=2, zorder=5, label="Ran's original code, held-out")
    cb = 1.96 / np.sqrt(len(np.unique(gb)))   # |r| a random guess reaches 95% of the time with 85 experiments
    ax.axhspan(-cb, cb, color="#d9d9d9", alpha=.5, lw=0, label=f"chance range (85 experiments, |r| < {cb:.2f})"); res["baumstark_chance_r"] = round(float(cb), 2)
    ax.axhline(0, c="gray", lw=.8); ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([f"{k} moves" for k in its])
    ax.set_ylabel("Agreement with real growth (r)"); ax.set_ylim(-0.3, 1); ax.legend(frameon=False, loc="upper left")
    ax.set_title("Baumstark: running the annealing longer", fontsize=11); plt.tight_layout(); plt.savefig(FIG / "week5_sa_longer.png", dpi=130); plt.close()

# ---------------- other MG1655 labs (Baumstark set aside) ----------------
m = (D["Strain"] == "MG1655").values & ~b; ym = y[m]; lm = LAB[m]; nm_ = int(m.sum())
from sklearn.linear_model import Ridge
def lab_avg_cv(labs, ys, gs):
    """Each held-out experiment gets its lab's average growth from the training folds (ridge on lab dummies, alpha picked inside)."""
    Z = pd.get_dummies(pd.Series(labs)).values.astype(float); p = np.zeros_like(ys)
    for tr, te in GroupKFold(10).split(Z, ys, gs):
        best = None
        for a in [1, 10, 100, 1000, 1e4]:
            io = np.zeros(len(tr))
            for i, j in GroupKFold(3).split(tr, groups=gs[tr]): io[j] = np.exp(Ridge(alpha=a).fit(Z[tr][i], np.log(ys[tr][i])).predict(Z[tr][j]))
            e = np.mean((np.log(io) - np.log(ys[tr])) ** 2)
            if best is None or e < best[0]: best = (e, a)
        p[te] = np.exp(Ridge(alpha=best[1]).fit(Z[tr], np.log(ys[tr])).predict(Z[te]))
    return p
Q = {"Lab average (no genes)": lab_avg_cv(lm, ym, EXP[m]), "Our refit (ALS)": als_cv(X[m], varying(Y[m]), ym, EXP[m])}
if (RUNS / "nobaum_k1_iter10M").exists() and len(list((RUNS / "nobaum_k1_iter10M").glob("fold*_pred.csv"))) == 10:
    p, tr = sa_run("nobaum_k1_iter10M", nm_); Q["Ran's annealing, 10M"] = p; res["other_labs_training_fit"] = summ(tr.actual.values, tr.predicted.values)
res["other_labs"] = {k: summ(ym, v) for k, v in Q.items()}
res["other_labs_within_lab"] = {k: within(ym, v, lm) for k, v in Q.items()}
print(json.dumps(res["other_labs"], indent=1)); print(json.dumps(res["other_labs_within_lab"], indent=1))
show = [k for k in ["Lab average (no genes)", "Our refit (ALS)", "Ran's annealing, 10M"] if k in Q]
fig, axs = plt.subplots(1, len(show), figsize=(4.6 * len(show), 4.9))
for ax, k in zip(np.atleast_1d(axs), show):
    for L in pd.unique(lm):
        q = lm == L; ax.scatter(ym[q], np.clip(Q[k][q], 0.05, None), s=14, c=color(L), alpha=.8, label=L)
    axes_fmt(ax); s = res["other_labs"][k]; ax.set_title(f"{k}\nr = {s['r']:.2f}, within 1.5x: {s['within_1_5x']:.0%}", fontsize=10)
np.atleast_1d(axs)[-1].legend(fontsize=7, frameon=False, loc="lower right", ncol=2)
plt.suptitle("Other MG1655 labs (Baumstark set aside), held-out experiments (252 samples, same 10 folds)", fontsize=11)
plt.tight_layout(); plt.savefig(FIG / "week5_sa_other_labs.png", dpi=130); plt.close()
json.dump(res, open(OUT / "week5_results.json", "w"), indent=1); print("wrote", OUT / "week5_results.json")
