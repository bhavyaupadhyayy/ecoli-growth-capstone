"""Week 4: everything without Baumstark (Prof. Hayes, Oct 26), with one fixed color per lab.
All predictions are on held-out experiments (or held-out labs where stated); settings chosen inside training data only.
Usage: python scripts/week4_no_baumstark.py      (about 5-8 minutes)"""
import os, sys, json, itertools, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from model import load, BilinearALS
from labcolors import color, short, LAB_COLORS
OUT = ROOT / "results" / "week4"; OUT.mkdir(parents=True, exist_ok=True); FIG = ROOT / "figures"
D, X, Y, y = load(str(ROOT / "data" / "Merged_Data_5.csv"), mg1655_only=False)
LAB = np.array([short(v) for v in D["GEO.accession"].astype(str)]); EXP = D["Experiment"].values
GRID = list(itertools.product([1, 2, 3], [10, 100, 1000], [0.1, 1]))
ALPHAS = [1, 10, 100, 1000, 1e4]

def onehot(v): return pd.get_dummies(pd.Series(v).astype(str)).values.astype(float)
def ridge_pred(Xtr, ytr, Xte, a, scale=True):
    if scale:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    return np.exp(Ridge(alpha=a).fit(Xtr, np.log(ytr)).predict(Xte))

def nested(Xs, Ys, ys, gs, kind, scale=True, folds=10):
    p = np.zeros_like(ys); picks = []
    for tr, te in GroupKFold(min(folds, len(set(gs)))).split(Xs, ys, gs):
        if kind == "lookup":   # each lab's average (log scale) from training rows; unseen lab -> overall average
            gm = pd.Series(np.log(ys[tr])).groupby(Ys[tr]).mean(); p[te] = np.exp([gm.get(l, np.log(ys[tr]).mean()) for l in Ys[te]]); continue
        inner = list(GroupKFold(min(3, len(set(gs[tr])))).split(tr, groups=gs[tr])); best = None
        for st in (ALPHAS if kind == "ridge" else GRID):
            io = np.zeros(len(tr))
            for a, b in inner:
                if kind == "ridge": io[b] = ridge_pred(Xs[tr][a], ys[tr][a], Xs[tr][b], st, scale)
                else: io[b] = BilinearALS(k=st[0], lam_g=st[1], lam_e=st[2]).fit(Xs[tr][a], Ys[tr][a], ys[tr][a]).predict(Xs[tr][b], Ys[tr][b])
            e = np.mean((np.log(np.clip(io, 1e-6, None)) - np.log(ys[tr])) ** 2)
            if best is None or e < best[0]: best = (e, st)
        picks.append(best[1])
        if kind == "ridge": p[te] = ridge_pred(Xs[tr], ys[tr], Xs[te], best[1], scale)
        else:
            k, lg, le = best[1]; p[te] = BilinearALS(k=k, lam_g=lg, lam_e=le).fit(Xs[tr], Ys[tr], ys[tr]).predict(Xs[te], Ys[te])
    return p, picks

def summ(ys, p, labs):
    out = np.maximum(p, ys) / np.minimum(p, ys) > 1.5
    within = {}
    for l in pd.unique(labs):
        q = labs == l
        if q.sum() >= 8 and np.std(ys[q]) > 1e-9 and pd.Series(ys[q]).nunique() > 2:
            within[l] = round(float(np.corrcoef(ys[q], p[q])[0, 1]), 3) if np.std(p[q]) > 1e-9 else 0.0
    return dict(r=round(float(np.corrcoef(ys, p)[0, 1]), 3), R2=round(float(1 - np.sum((ys - p) ** 2) / np.sum((ys - ys.mean()) ** 2)), 3),
                outliers=int(out.sum()), n=int(len(ys)), within_lab_r=within)

def scatter(ax, ys, p, labs, title, lim=(0.07, 2)):
    order = pd.Series(labs).value_counts().index
    for l in order[::-1]:
        q = labs == l; ax.scatter(ys[q], p[q], s=18, c=color(l), alpha=.85, label=f"{l} ({q.sum()})" if l in LAB_COLORS else None, edgecolors="none")
    if any(l not in LAB_COLORS for l in order):
        q = np.array([l not in LAB_COLORS for l in labs]); ax.scatter([], [], c="lightgray", label=f"other labs ({q.sum()})")
    ax.plot(lim, lim, "k-", lw=1); ax.plot(lim, [v * 1.5 for v in lim], "--", c="gray", lw=.8); ax.plot(lim, [v / 1.5 for v in lim], "--", c="gray", lw=.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); ax.legend(fontsize=7, loc="upper left")
    s = summ(ys, p, labs); ax.set_title(f"{title}\nr = {s['r']:.2f}, outliers = {s['outliers']}/{s['n']}", fontsize=10)
    ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")

res = {}; t0 = time.time(); keep = {}
for tag, m in [("mg1655_no_baumstark", (D["Strain"] == "MG1655").values & (LAB != "Baumstark")), ("all_no_baumstark", LAB != "Baumstark")]:
    Xs, Ys, ys, gs, ls = X[m], Y[m], y[m], EXP[m], LAB[m]
    Ys = Ys[:, Ys.std(0) > 0]
    P = {}
    P["Lab average (no genes)"], _ = nested(Xs, ls, ys, gs, "lookup")
    P["Conditions only (no genes)"], _ = nested(Ys, None, ys, gs, "ridge", scale=False)
    P["Genes only"], _ = nested(Xs, None, ys, gs, "ridge")
    P["Ran's model"], pk = nested(Xs, Ys, ys, gs, "ran")
    P["Ran's model + lab"], _ = nested(Xs, np.hstack([Ys, onehot(ls)]), ys, gs, "ran")
    res[tag] = {k: summ(ys, v, ls) for k, v in P.items()}
    res[tag + "_info"] = dict(samples=int(m.sum()), labs=int(len(set(ls))), experiments=int(len(set(gs))), ran_traits=[int(p[0]) for p in pk])
    # held-out labs
    H = {}
    H["Genes only"], _ = nested(Xs, None, ys, ls, "ridge")
    H["Ran's model"], _ = nested(Xs, Ys, ys, ls, "ran")
    res[tag + "_heldout_labs"] = {k: summ(ys, v, ls) for k, v in H.items()}
    keep[tag] = dict(ys=ys, ls=ls, P=P, H=H, D=D[m])
    pd.DataFrame(dict(actual=ys, lab=ls, **{k: v for k, v in P.items()}, **{"heldout_lab|" + k: v for k, v in H.items()})).to_csv(OUT / f"{tag}_predictions.csv", index=False)
    print(tag, "done", round(time.time() - t0), "s", flush=True)

# Figures
k = keep["mg1655_no_baumstark"]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
scatter(axes[0], k["ys"], k["P"]["Ran's model"], k["ls"], "Ran's model"); scatter(axes[1], k["ys"], k["P"]["Lab average (no genes)"], k["ls"], "Lab average (no genes)")
fig.suptitle("MG1655 without Baumstark (252 samples, 9 labs), held-out experiments", fontsize=12); plt.tight_layout(); plt.savefig(FIG / "week4_mg1655_no_baumstark.png", dpi=130); plt.close()
k2 = keep["all_no_baumstark"]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
scatter(axes[0], k2["ys"], k2["P"]["Ran's model"], k2["ls"], "Ran's model"); scatter(axes[1], k2["ys"], k2["P"]["Lab average (no genes)"], k2["ls"], "Lab average (no genes)")
fig.suptitle("All strains without Baumstark (334 samples, 25 labs), held-out experiments", fontsize=12); plt.tight_layout(); plt.savefig(FIG / "week4_all_no_baumstark.png", dpi=130); plt.close()
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
scatter(axes[0], k["ys"], k["H"]["Genes only"], k["ls"], "Genes only"); scatter(axes[1], k["ys"], k["H"]["Ran's model"], k["ls"], "Ran's model")
fig.suptitle("MG1655 without Baumstark: predicting labs the model never saw", fontsize=12); plt.tight_layout(); plt.savefig(FIG / "week4_heldout_labs.png", dpi=130); plt.close()

# Inside the two labs that vary: GSE1121 (oxygen x knockouts) and GSE33147 (evolution)
Dm = k["D"]; ys, ls, pr = k["ys"], k["ls"], k["P"]["Ran's model"]
q = ls == "GSE1121"; trt = Dm["Treatment..conditions."].astype(str).values[q]; gene = Dm["Gene.perturbated"].astype(str).values[q]
an = trt == "glu anaerobic"
res["gse1121"] = dict(all=round(float(np.corrcoef(ys[q], pr[q])[0, 1]), 3),
                      anaerobic_only=round(float(np.corrcoef(ys[q][an], pr[q][an])[0, 1]), 3), aerobic_only=round(float(np.corrcoef(ys[q][~an], pr[q][~an])[0, 1]), 3),
                      by_group=pd.DataFrame(dict(o2=np.where(an, "anaerobic", "aerobic"), gene=gene, real=ys[q], pred=pr[q])).groupby(["o2", "gene"]).mean().round(3).reset_index().to_dict("records"))
q2 = ls == "GSE33147"; stage = np.where(Dm["Time..min."].astype(str).str.strip().values[q2] == "WT", "ancestor", "evolved")
fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
for o2, mk in [("aerobic", "o"), ("anaerobic", "^")]:
    w = (np.where(an, "anaerobic", "aerobic") == o2); axes[0].scatter(ys[q][w], pr[q][w], s=40, marker=mk, c="#d62728" if o2 == "aerobic" else "#7f2020", label=f"{o2} ({w.sum()})", alpha=.85)
for st, c_ in [("ancestor", "#E08A2C"), ("evolved", "#ff7f0e")]:
    w = stage == st; axes[1].scatter(ys[q2][w], pr[q2][w], s=30, c=c_ if st == "ancestor" else "#2F6F64", label=f"{st} ({w.sum()})", alpha=.85)
for ax, (lo, hi), ttl in [(axes[0], (0.25, 0.85), f"GSE1121: oxygen x deleted genes\nr = {res['gse1121']['all']:.2f} (anaerobic only: {res['gse1121']['anaerobic_only']:.2f})"),
                          (axes[1], (0.15, 0.8), f"GSE33147: evolution\nr = {np.corrcoef(ys[q2], pr[q2])[0,1]:.2f}")]:
    ax.plot([lo, hi], [lo, hi], "k-", lw=1); ax.plot([lo, hi], [lo * 1.5, hi * 1.5], "--", c="gray", lw=.8); ax.plot([lo, hi], [lo / 1.5, hi / 1.5], "--", c="gray", lw=.8)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_title(ttl, fontsize=10); ax.legend(fontsize=8, loc="upper left")
    ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")
fig.suptitle("Inside the two labs where growth varies (Ran's model, held-out experiments)", fontsize=12); plt.tight_layout(); plt.savefig(FIG / "week4_inside_labs.png", dpi=130); plt.close()
json.dump(res, open(OUT / "week4_results.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str)); print("total", round(time.time() - t0), "s")
