"""Week 3: single-lab analyses Professor Hayes asked for (Baumstark, GSE33147), lab as an input,
and train-on-Baumstark / test-on-other-labs. Every prediction is on held-out experiments, and every
setting is chosen by an inner grouped CV on training data only.
Usage: python scripts/single_lab.py      (about 5-10 minutes)
Writes results/week3/*.json, *.csv and figures/week3_*.png
"""
import os, sys, json, itertools, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from model import load, BilinearALS
OUT = ROOT / "results" / "week3"; OUT.mkdir(parents=True, exist_ok=True); FIG = ROOT / "figures"
D, X, Y, y = load(str(ROOT / "data" / "Merged_Data_5.csv"), mg1655_only=False)
D = D.copy(); D["y"] = y
LAB = D["GEO.accession"].astype(str).str.replace(r"Baumstark.*", "Baumstark", regex=True).values
EXP = D["Experiment"].values
GRID_RAN = list(itertools.product([1, 2, 3], [10, 100, 1000], [0.1, 1, 10]))
ALPHAS = [1, 10, 100, 1000, 1e4]
res = {}

def onehot(series):
    s = pd.Series(series).astype(str); return pd.get_dummies(s).values.astype(float)

def keep_varying(Z): return Z[:, Z.std(0) > 0] if Z.shape[1] else Z

def ridge_fit_pred(Xtr, ytr, Xte, alpha, scale=True):
    if scale:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    return np.exp(Ridge(alpha=alpha).fit(Xtr, np.log(ytr)).predict(Xte))

def topk(Xtr, ytr, k):
    t = np.log(ytr); Z = (Xtr - Xtr.mean(0)) / (Xtr.std(0) + 1e-8)
    r = np.abs(Z.T @ (t - t.mean())) / (np.linalg.norm(t - t.mean()) * np.sqrt(len(t)) + 1e-12)
    return np.argsort(-r)[:k]

def nested(Xs, Ys, ys, gs, kind, k_genes=None, scale=True):
    """kind: 'mean' | 'ridge' | 'ran'. Returns held-out predictions and chosen settings."""
    p = np.zeros_like(ys); picks = []
    for tr, te in GroupKFold(10).split(Xs, ys, gs):
        if kind == "mean":
            p[te] = np.exp(np.log(ys[tr]).mean()); continue
        Xtr_full, Xte_full = Xs[tr], Xs[te]
        if k_genes:
            idx = topk(Xtr_full, ys[tr], k_genes); Xtr_full, Xte_full = Xtr_full[:, idx], Xte_full[:, idx]
        inner = list(GroupKFold(3).split(tr, groups=gs[tr])); best = None
        grid = ALPHAS if kind == "ridge" else GRID_RAN
        for setting in grid:
            io = np.zeros(len(tr))
            for a, b in inner:
                Xa, Xb = Xtr_full[a], Xtr_full[b]
                if k_genes:  # reselect genes inside the inner split too, so nothing leaks
                    ii = topk(Xs[tr][a], ys[tr][a], k_genes); Xa, Xb = Xs[tr][a][:, ii], Xs[tr][b][:, ii]
                if kind == "ridge":
                    io[b] = ridge_fit_pred(Xa, ys[tr][a], Xb, setting, scale)
                else:
                    k, lg, le = setting
                    io[b] = BilinearALS(k=k, lam_g=lg, lam_e=le).fit(Xa, Ys[tr][a], ys[tr][a]).predict(Xb, Ys[tr][b])
            err = np.mean((np.log(np.clip(io, 1e-6, None)) - np.log(ys[tr])) ** 2)
            if best is None or err < best[0]: best = (err, setting)
        picks.append(best[1])
        if kind == "ridge":
            p[te] = ridge_fit_pred(Xtr_full, ys[tr], Xte_full, best[1], scale)
        else:
            k, lg, le = best[1]
            p[te] = BilinearALS(k=k, lam_g=lg, lam_e=le).fit(Xtr_full, Ys[tr], ys[tr]).predict(Xte_full, Ys[te])
    return p, picks

def summ(ys, p, groups=None):
    out = np.maximum(p, ys) / np.minimum(p, ys) > 1.5
    r = float(np.corrcoef(ys, p)[0, 1]) if np.std(p) > 1e-9 else 0.0
    return dict(r=round(r, 3), R2=round(float(1 - np.sum((ys - p) ** 2) / np.sum((ys - ys.mean()) ** 2)), 3),
                outliers=int(out.sum()), n=int(len(ys)), pred_min=round(float(p.min()), 3), pred_max=round(float(p.max()), 3))

def scatter(ys, preds, title, fname, color_by=None, lim=(0.07, 2)):
    n = len(preds); fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5), squeeze=False)
    for ax, (name, p) in zip(axes[0], preds.items()):
        if color_by is None:
            ax.scatter(ys, p, s=16, c="#2F6F64", alpha=.8)
        else:
            labs = pd.Series(color_by).value_counts().index[:7]
            cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
            m = ~np.isin(color_by, labs); ax.scatter(ys[m], p[m], s=14, c="lightgray", label=f"other ({m.sum()})")
            for c, l in zip(cols, labs):
                m = color_by == l; ax.scatter(ys[m], p[m], s=16, c=c, alpha=.85, label=f"{l} ({m.sum()})")
            ax.legend(fontsize=7, loc="upper left")
        ax.plot(lim, lim, "k-", lw=1); ax.plot(lim, [v * 1.5 for v in lim], "--", c="gray", lw=.8); ax.plot(lim, [v / 1.5 for v in lim], "--", c="gray", lw=.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        s = summ(ys, p); ax.set_title(f"{name}\nr = {s['r']:.2f}, outliers = {s['outliers']}/{s['n']}", fontsize=10)
        ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")
    import textwrap; fig.suptitle("\n".join(textwrap.wrap(title, 60 * n)), fontsize=11 if n == 1 else 12); plt.tight_layout(); plt.savefig(FIG / fname, dpi=130); plt.close()

t0 = time.time()
# ---------------- 1. Baumstark only ----------------
m = LAB == "Baumstark"; Xb, yb, gb = X[m], y[m], EXP[m]; Db = D[m]
prom, gene = Db["Type.of.perturbation"].astype(str).values, Db["Gene.perturbated"].astype(str).values
C = np.hstack([onehot(prom), onehot(gene)])          # construct: promoter + driven gene
E0 = np.zeros((m.sum(), 0))                           # no condition flags vary inside Baumstark
B = {}
B["Average only"], _ = nested(Xb, E0, yb, gb, "mean")
B["Genes only (ridge)"], _ = nested(Xb, E0, yb, gb, "ridge")
B["Ran's model, genes only (no varying conditions)"], _ = nested(Xb, E0, yb, gb, "ran")
B["Construct only: promoter + gene, no expression"], _ = nested(C, E0, yb, gb, "ridge", scale=False)
B["Ran's model, construct as environment"], pk_c = nested(Xb, C, yb, gb, "ran")
B["Ran's model, construct + top 100 genes"], pk_c100 = nested(Xb, C, yb, gb, "ran", k_genes=100)
res["baumstark"] = {k: summ(yb, v) for k, v in B.items()}
res["baumstark_info"] = dict(samples=int(m.sum()), strains=int(len(set(gb))), promoters=int(len(set(prom))), genes=int(len(set(gene))),
                             distinct_growth=int(pd.Series(yb).nunique()), picks_construct=[list(p) for p in pk_c])
scatter(yb, {"Ran's model, genes only": B["Ran's model, genes only (no varying conditions)"], "Construct only (no genes)": B["Construct only: promoter + gene, no expression"],
             "Ran's model, construct as environment": B["Ran's model, construct as environment"]},
        "Baumstark lab only (255 samples, 85 strains), held-out strains", "week3_baumstark.png", lim=(0.07, 1))
print("baumstark done", round(time.time() - t0), flush=True)

# sanity 1: best single gene vs chance (permute strain-level growth, replicates kept together)
t = np.log(yb); Z = (Xb - Xb.mean(0)) / (Xb.std(0) + 1e-8)
def maxcorr(tt): return float(np.max(np.abs(Z.T @ (tt - tt.mean())) / (np.linalg.norm(tt - tt.mean()) * np.sqrt(len(tt)))))
real = maxcorr(t); rng = np.random.default_rng(0); strains = pd.Series(gb); us = strains.unique()
sv = pd.Series(t).groupby(gb).first()
perm = []
for _ in range(200):
    mp = dict(zip(us, rng.permutation(sv.loc[us].values))); perm.append(maxcorr(np.array([mp[s] for s in gb])))
res["baumstark_single_gene"] = dict(best_abs_r=round(real, 3), chance_95pct=round(float(np.percentile(perm, 95)), 3), chance_median=round(float(np.median(perm)), 3))
cols = list(D.columns); gnames = cols[cols.index("Gene_Start") + 1:cols.index("Gene_End")]
res["baumstark_single_gene"]["best_gene"] = gnames[int(np.argmax(np.abs(Z.T @ (t - t.mean()))))]
# sanity 2: is the driven gene's expression raised in its own strains?
zs = []
for gg in sorted(set(gene)):
    if gg in gnames:
        j = gnames.index(gg); zs.append((gg, round(float(Z[gene == gg, j].mean()), 2)))
res["baumstark_driven_gene_z"] = zs
print("sanity done", flush=True)

# ---------------- 2. GSE33147 (evolution experiment) ----------------
m2 = LAB == "GSE33147"; X2, y2, g2 = X[m2], y[m2], EXP[m2]; D2 = D[m2]
Y2 = keep_varying(Y[m2])                               # lactate vs glycerol
G = {}
G["Average only"], _ = nested(X2, Y2, y2, g2, "mean")
G["Carbon source only (no genes)"], _ = nested(Y2, np.zeros((m2.sum(), 0)), y2, g2, "ridge", scale=False)
G["Genes only (ridge)"], _ = nested(X2, Y2, y2, g2, "ridge")
G["Ran's model (genes x carbon source)"], pk2 = nested(X2, Y2, y2, g2, "ran")
res["gse33147"] = {k: summ(y2, v) for k, v in G.items()}
stage = np.where(D2["Time..min."].astype(str).str.strip() == "WT", "ancestor (WT)", D2["Time..min."].astype(str).str.strip() + " evolved").astype(object)
res["gse33147_info"] = dict(samples=int(m2.sum()), experiments=int(len(set(g2))), stages=pd.Series(stage).value_counts().to_dict(),
                            growth_by_stage={k: round(float(v), 3) for k, v in pd.Series(y2).groupby(stage).mean().items()})
scatter(y2, {"Genes only": G["Genes only (ridge)"], "Ran's model": G["Ran's model (genes x carbon source)"]},
        "GSE33147 only (96 samples): evolved on lactate or glycerol, held-out experiments", "week3_gse33147.png", color_by=np.array(stage), lim=(0.15, 0.8))
print("gse33147 done", round(time.time() - t0), flush=True)

# ---------------- 3. Lab as an input (MG1655) ----------------
mm = (D["Strain"] == "MG1655").values; Xm, Ym, ym, gm, lm = X[mm], Y[mm], y[mm], EXP[mm], LAB[mm]
Ylab = np.hstack([Ym, onehot(lm)])
L = {}
L["Ran's model (current)"] = pd.read_csv(ROOT / "results" / "verify_oof_mg1655.csv")["experiment|Ran model (traits chosen in CV)"].values
L["Lab lookup (no genes)"], _ = nested(onehot(lm), np.zeros((mm.sum(), 0)), ym, gm, "ridge", scale=False)
L["Ran's model + lab as an input"], pkl = nested(Xm, Ylab, ym, gm, "ran")
res["lab_input"] = {k: summ(ym, v) for k, v in L.items()}
within = {}
for k, v in L.items():
    rs, ws = [], []
    for l in np.unique(lm):
        q = lm == l
        if q.sum() >= 8 and np.std(ym[q]) > 0 and np.std(v[q]) > 1e-9: rs.append(np.corrcoef(ym[q], v[q])[0, 1]); ws.append(q.sum())
    within[k] = round(float(np.average(rs, weights=ws)), 3) if rs else None
res["lab_input_within_lab_r"] = within
scatter(ym, {"Ran's model (current)": L["Ran's model (current)"], "Ran's model + lab as an input": L["Ran's model + lab as an input"]},
        "MG1655 (507 samples), held-out experiments, colored by lab", "week3_lab_input.png", color_by=lm)
print("lab input done", round(time.time() - t0), flush=True)

# ---------------- 4. Train on Baumstark, test on every other MG1655 lab ----------------
mt = mm & (LAB != "Baumstark"); Xt, yt, lt = X[mt], y[mt], LAB[mt]
inner = list(GroupKFold(3).split(Xb, yb, gb)); best = None
for a_ in ALPHAS:
    io = np.zeros(len(yb))
    for a, b in inner: io[b] = ridge_fit_pred(Xb[a], yb[a], Xb[b], a_)
    e = np.mean((np.log(io) - np.log(yb)) ** 2)
    if best is None or e < best[0]: best = (e, a_)
pt = ridge_fit_pred(Xb, yb, Xt, best[1])
res["train_baumstark_test_others"] = dict(genes_only=summ(yt, pt), alpha=best[1], test_labs=int(len(set(lt))),
    actual_range=[round(float(yt.min()), 2), round(float(yt.max()), 2)])
scatter(yt, {"Genes only, trained on Baumstark": pt}, "Trained on Baumstark only, tested on the other MG1655 labs (252 samples)", "week3_train_baumstark_test_others.png", color_by=lt)
json.dump(res, open(OUT / "week3_results.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str)); print("total", round(time.time() - t0), "s")
