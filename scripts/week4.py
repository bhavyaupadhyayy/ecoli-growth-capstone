"""Week 4 analyses (Baumstark set aside, as Prof. Hayes suggested).
1. MG1655 without Baumstark: Ran's model and baselines, real vs predicted, fixed lab colors.
2. GSE1121 alone (Covert): 7 strains (normal + 6 knockouts) x with/without oxygen.
3. GSE33147 evolution experiment: which genes changed between the starting strain and evolved populations.
All predictions are on held-out experiments; settings chosen inside training data only.
Usage: python scripts/week4.py     (about 3-5 minutes). Writes results/week4/ and figures/week4_*.png
"""
import os, sys, json, itertools, warnings, textwrap
os.environ.setdefault("OMP_NUM_THREADS", "1"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.linear_model import Ridge
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from model import load, BilinearALS
from labcolors import lab_name, color
OUT = ROOT / "results" / "week4"; OUT.mkdir(parents=True, exist_ok=True); FIG = ROOT / "figures"
D, X, Y, y = load(str(ROOT / "data" / "Merged_Data_5.csv"), mg1655_only=False)
D = D.copy(); LAB = lab_name(D["GEO.accession"]); EXP = D["Experiment"].values
cols = list(D.columns); GENES = np.array(cols[cols.index("Gene_Start") + 1:cols.index("Gene_End")])
GRID = list(itertools.product([1, 2, 3], [10, 100, 1000], [0.1, 1, 10])); ALPHAS = [1, 10, 100, 1000, 1e4]
res = {}

def onehot(v): return pd.get_dummies(pd.Series(v).astype(str)).values.astype(float)
def varying(Z): return Z[:, Z.std(0) > 0]
def rfit(Xtr, ytr, Xte, a, scale=True):
    if scale:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    return np.exp(Ridge(alpha=a).fit(Xtr, np.log(ytr)).predict(Xte))

def nested(Xs, Ys, ys, gs, kind, scale=True, outer=None, inner_k=3):
    p = np.zeros_like(ys); outer = outer or GroupKFold(10)
    for tr, te in outer.split(Xs, ys, gs):
        if kind == "mean": p[te] = np.exp(np.log(ys[tr]).mean()); continue
        k_in = min(inner_k, len(set(gs[tr]))); inner = list(GroupKFold(k_in).split(tr, groups=gs[tr])); best = None
        for st in (ALPHAS if kind == "ridge" else GRID):
            io = np.zeros(len(tr))
            for a, b in inner:
                if kind == "ridge": io[b] = rfit(Xs[tr][a], ys[tr][a], Xs[tr][b], st, scale)
                else: io[b] = BilinearALS(k=st[0], lam_g=st[1], lam_e=st[2]).fit(Xs[tr][a], Ys[tr][a], ys[tr][a]).predict(Xs[tr][b], Ys[tr][b])
            e = np.mean((np.log(np.clip(io, 1e-6, None)) - np.log(ys[tr])) ** 2)
            if best is None or e < best[0]: best = (e, st)
        st = best[1]
        p[te] = rfit(Xs[tr], ys[tr], Xs[te], st, scale) if kind == "ridge" else BilinearALS(k=st[0], lam_g=st[1], lam_e=st[2]).fit(Xs[tr], Ys[tr], ys[tr]).predict(Xs[te], Ys[te])
    return p

def summ(ys, p):
    out = np.maximum(p, ys) / np.minimum(p, ys) > 1.5
    r = float(np.corrcoef(ys, p)[0, 1]) if np.std(p) > 1e-9 else 0.0
    return dict(r=round(r, 3), outliers=int(out.sum()), n=int(len(ys)), pred_min=round(float(p.min()), 3), pred_max=round(float(p.max()), 3))

def within(ys, p, groups, min_n=6):
    out = {}
    for g in pd.unique(groups):
        q = groups == g
        if q.sum() >= min_n and np.std(ys[q]) > 0:
            out[str(g)] = round(float(np.corrcoef(ys[q], p[q])[0, 1]), 2) if np.std(p[q]) > 1e-9 else 0.0
    return out

def axes_fmt(ax, lim):
    ax.plot(lim, lim, "k-", lw=1); ax.plot(lim, [v * 1.5 for v in lim], "--", c="gray", lw=.8); ax.plot(lim, [v / 1.5 for v in lim], "--", c="gray", lw=.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")

# ---------------- 1. MG1655 without Baumstark ----------------
m = ((D["Strain"] == "MG1655").values) & (LAB != "Baumstark")
Xm, Ym, ym, gm, lm = X[m], varying(Y[m]), y[m], EXP[m], LAB[m]
M = {}
M["Lab average (no genes)"] = nested(onehot(lm), np.zeros((m.sum(), 0)), ym, gm, "ridge", scale=False)
M["Conditions only (no genes)"] = nested(Ym, np.zeros((m.sum(), 0)), ym, gm, "ridge", scale=False)
M["Genes only"] = nested(Xm, Ym, ym, gm, "ridge")
M["Ran's model"] = nested(Xm, Ym, ym, gm, "ran")
M["Ran's model + lab"] = nested(Xm, np.hstack([Ym, onehot(lm)]), ym, gm, "ran")
labinfo = pd.DataFrame(dict(lab=lm, y=ym)).groupby("lab").agg(n=("y", "size"), distinct=("y", "nunique"), lo=("y", "min"), hi=("y", "max"))
res["no_baumstark"] = {k: summ(ym, v) for k, v in M.items()}
res["no_baumstark_within_lab"] = {k: within(ym, v, lm) for k, v in M.items()}
res["no_baumstark_labs"] = labinfo.sort_values("n", ascending=False).reset_index().to_dict(orient="records")
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, name in zip(axes, ["Ran's model", "Ran's model + lab"]):
    for l in labinfo.sort_values("n", ascending=False).index:
        q = lm == l; ax.scatter(ym[q], M[name][q], s=18, c=color(l), alpha=.85, label=f"{l} ({q.sum()})")
    axes_fmt(ax, (0.15, 2)); s_ = summ(ym, M[name]); ax.set_title(f"{name}\nr = {s_['r']:.2f}, outliers = {s_['outliers']}/{s_['n']}", fontsize=10)
axes[0].legend(fontsize=7, loc="upper left")
fig.suptitle("MG1655 without Baumstark (252 samples, 9 labs), held-out experiments, colored by lab", fontsize=12)
plt.tight_layout(); plt.savefig(FIG / "week4_no_baumstark.png", dpi=130); plt.close()
print("1 done", flush=True)

# ---------------- 2. GSE1121 (Covert): knockouts x oxygen ----------------
m2 = (LAB == "GSE1121"); D2 = D[m2]; X2, y2, g2 = X[m2], y[m2], EXP[m2]
oxy = np.where(D2["Treatment..conditions."].astype(str).str.contains("anaerobic"), "no oxygen", "oxygen")
ko = D2["Gene.perturbated"].astype(str).str.strip().values
O = (oxy == "no oxygen").astype(float)[:, None]
logo = LeaveOneGroupOut()
G = {}
G["Oxygen only (no genes)"] = nested(O, np.zeros((m2.sum(), 0)), y2, g2, "ridge", scale=False, outer=logo)
G["Oxygen + which knockout (no genes)"] = nested(np.hstack([O, onehot(ko)]), np.zeros((m2.sum(), 0)), y2, g2, "ridge", scale=False, outer=logo)
G["Genes only"] = nested(X2, O, y2, g2, "ridge", outer=logo)
G["Ran's model (genes x oxygen)"] = nested(X2, O, y2, g2, "ran", outer=logo)
res["gse1121"] = {k: summ(y2, v) for k, v in G.items()}
res["gse1121_within_oxygen"] = {k: within(y2, v, oxy) for k, v in G.items()}
res["gse1121_design"] = pd.DataFrame(dict(oxy=oxy, ko=ko, y=y2)).groupby(["oxy", "ko"]).y.mean().round(3).unstack(0).to_dict()
# sanity: deleted gene's own expression in its knockout strains (z vs all GSE1121 samples)
Z = (X2 - X2.mean(0)) / (X2.std(0) + 1e-8); zz = []
for g_ in sorted(set(ko) - {"WT"}):
    for part in g_.split():
        if part in GENES: zz.append((g_ if " " not in g_ else f"{part} (in {g_})", round(float(Z[ko == g_, list(GENES).index(part)].mean()), 2)))
res["gse1121_deleted_gene_z"] = zz
fig, axes = plt.subplots(1, 3, figsize=(15.5, 5))
cmap = {"oxygen": "#2F6F64", "no oxygen": "#E08A2C"}
for ax, name in zip(axes, ["Oxygen only (no genes)", "Genes only", "Ran's model (genes x oxygen)"]):
    for o_ in ["oxygen", "no oxygen"]:
        q = oxy == o_; ax.scatter(y2[q], G[name][q], s=26, c=cmap[o_], alpha=.85, label=o_)
    for k_ in sorted(set(ko)):
        q = (ko == k_) & (oxy == "no oxygen")
        if q.any(): ax.annotate(k_, (y2[q].mean(), G[name][q].mean()), fontsize=7, xytext=(4, -8), textcoords="offset points")
    axes_fmt(ax, (0.25, 0.9)); s_ = summ(y2, G[name]); ax.set_title(f"{name}\nr = {s_['r']:.2f}", fontsize=10)
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle("GSE1121 only (43 samples): 7 strains (normal + 6 knockouts), with and without oxygen. Held-out experiments", fontsize=12)
plt.tight_layout(); plt.savefig(FIG / "week4_gse1121.png", dpi=130); plt.close()
print("2 done", flush=True)

# ---------------- 3. GSE33147: what changed during evolution ----------------
m3 = (LAB == "GSE33147"); D3 = D[m3]; X3, y3, g3 = X[m3], y[m3], EXP[m3]
stage = D3["Time..min."].astype(str).str.strip().replace({"WT": "start"}).values
sugar = D3["Treatment..conditions."].astype(str).values
E = pd.DataFrame(X3, columns=GENES).assign(exp=g3, stage=stage, sugar=sugar, y=y3).groupby(["exp", "stage", "sugar"]).mean(numeric_only=True).reset_index()
ev = E[E.stage != "start"]; st = E[E.stage == "start"]
fc, cons = {}, {}
for sg in ["lactate", "glycerol"]:
    a = st[st.sugar == sg][GENES].mean(0); e = ev[ev.sugar == sg][GENES]
    fc[sg] = (e.mean(0) - a)                       # log2 fold change, evolved vs start
    cons[sg] = ((np.sign(e.sub(a, axis=1)) == np.sign(fc[sg])).mean(0))  # share of evolved populations changed in the same direction
both = pd.DataFrame(dict(lactate=fc["lactate"], glycerol=fc["glycerol"], cons_l=cons["lactate"], cons_g=cons["glycerol"]))
shared_down = both[(both.lactate < -1) & (both.glycerol < -1)].sort_values("lactate")
shared_up = both[(both.lactate > 1) & (both.glycerol > 1)].sort_values("lactate", ascending=False)
res["gse33147_evolution"] = dict(
    populations={sg: int((ev.sugar == sg).sum()) for sg in ["lactate", "glycerol"]}, start_experiments={sg: int((st.sugar == sg).sum()) for sg in ["lactate", "glycerol"]},
    changed_2x={sg: int((both[sg].abs() > 1).sum()) for sg in ["lactate", "glycerol"]},
    shared_down_2x=[(g, round(float(r.lactate), 1), round(float(r.glycerol), 1), round(float(min(r.cons_l, r.cons_g)), 2)) for g, r in shared_down.iterrows()],
    shared_up_2x=[(g, round(float(r.lactate), 1), round(float(r.glycerol), 1), round(float(min(r.cons_l, r.cons_g)), 2)) for g, r in shared_up.iterrows()],
    lactate_only_up=[(g, round(float(v), 1)) for g, v in both[(both.lactate > 1) & (both.glycerol.abs() < 0.5)].lactate.sort_values(ascending=False).head(8).items()],
    glycerol_only_up=[(g, round(float(v), 1)) for g, v in both[(both.glycerol > 1) & (both.lactate.abs() < 0.5)].glycerol.sort_values(ascending=False).head(8).items()],
    fc_correlation=round(float(np.corrcoef(both.lactate, both.glycerol)[0, 1]), 2))
fig, ax = plt.subplots(figsize=(6.6, 6))
ax.scatter(both.lactate, both.glycerol, s=5, c="lightgray")
hl = list(shared_down.index[:8]) + list(shared_up.index[:4]) + [g for g in ["lldP", "lldR", "cyoB", "glpK", "glpD"] if g in both.index]
for g in hl:
    ax.scatter(both.loc[g, "lactate"], both.loc[g, "glycerol"], s=18, c="#E08A2C" if both.loc[g, "lactate"] < 0 else "#2F6F64")
    ax.annotate(g, (both.loc[g, "lactate"], both.loc[g, "glycerol"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.axhline(0, c="k", lw=.5); ax.axvline(0, c="k", lw=.5)
for v in [-1, 1]: ax.axhline(v, c="gray", ls="--", lw=.5); ax.axvline(v, c="gray", ls="--", lw=.5)
ax.set_xlabel("Change after evolving on LACTATE\n(log2: +1 = twice as active, -1 = half)"); ax.set_ylabel("Change after evolving on GLYCEROL (log2)")
ax.set_title("GSE33147: gene activity, evolved vs starting strain", fontsize=11); plt.tight_layout(); plt.savefig(FIG / "week4_evolution_genes.png", dpi=130); plt.close()
order = ["start", "20days", "44days", "60days"]; show = [g for g in ["gadB", "hdeA", "csgD", "lldP", "cyoB"] if g in GENES]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for ax, sg in zip(axes, ["lactate", "glycerol"]):
    days = {"start": 0, "20days": 20, "44days": 44, "60days": 60}
    present = [s_ for s_ in order if ((E.sugar == sg) & (E.stage == s_)).any()]; xs = [days[s_] for s_ in present]
    for g in show:
        ax.plot(xs, [E[(E.sugar == sg) & (E.stage == s_)][g].mean() for s_ in present], marker="o", label=g)
    ax2 = ax.twinx(); ax2.plot(xs, [E[(E.sugar == sg) & (E.stage == s_)].y.mean() for s_ in present], "k--", lw=1.5, marker="s", label="growth"); ax2.set_ylim(0, 0.7)
    if sg == "glycerol": ax2.set_ylabel("Growth rate (per hour), dashed")
    ax.set_xticks(xs); ax.set_xticklabels(["start" if x_ == 0 else f"{x_} days" for x_ in xs]); ax.set_xlabel("Days evolving"); ax.set_title(f"Evolved on {sg}", fontsize=11)
axes[0].set_ylabel("Gene activity (log2)"); axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("GSE33147: key genes and growth over evolution time", fontsize=12); plt.tight_layout(); plt.savefig(FIG / "week4_evolution_timecourse.png", dpi=130); plt.close()
json.dump(res, open(OUT / "week4_results.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
