"""Ravi's PCA idea on the existing pipeline: compress the 4,189 genes into k principal components, then predict.

Same evaluation as scripts/verify_full.py: MG1655 only, grouped 10-fold CV over experiments (replicates never
split), every setting tuned by an inner 3-fold grouped CV on the training part only. PCA is fit on the training
part of each fold only, so the held-out experiments never shape the components.

Models, for k in K_LIST:
  * ridge on k components            (plain linear model on the compressed genes)
  * Ran's model on k components      (BilinearALS: the k components replace the genes on the G side)
Baselines from the same folds: lab's usual rate (training-fold lab mean), ridge on all genes, Ran on all genes.

Also reports how much of each top component is explained by the lab (eta^2), and the within-lab agreement.
Genes are standardized before PCA. Without scaling (centering only) the lab share of PC1 is ~97% instead of ~96%;
the conclusion (the top components are mostly the lab) does not change.
Usage: python scripts/pca_components.py [data/Merged_Data_5.csv]   (~10-15 min on 2 cores)
Writes results/pca/pca_components.csv, results/pca/pca_oof.csv, figures/pca_components.png
"""
import os, sys, itertools, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from model import load, BilinearALS

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data", "Merged_Data_5.csv")
OUT = os.path.join(HERE, "..", "results", "pca"); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(HERE, "..", "figures", "pca_components.png")

d, X, Y, y = load(DATA, mg1655_only=True)
EXP = d["Experiment"].values
STUDY = d["GEO.accession"].astype(str).values
K_LIST = [2, 5, 10, 20, 50]
ALPHAS = [0.1, 1, 10, 100, 1000, 1e4]
GRID = list(itertools.product([1, 2, 3], [10, 100, 1000], [0.1, 1]))
FOLDS = list(GroupKFold(10).split(X, y, EXP))


def pca_fit(Xtr, k):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    p = PCA(n_components=k, svd_solver="full", random_state=0).fit((Xtr - mu) / sd)
    return lambda A: p.transform((A - mu) / sd)


def ridge_pred(Atr, ttr, Ate, a):
    mu, sd = Atr.mean(0), Atr.std(0) + 1e-8
    return Ridge(alpha=a).fit((Atr - mu) / sd, ttr).predict((Ate - mu) / sd)


def tuned_ridge(Atr, ytr, gtr, Ate):
    t = np.log(ytr)
    best = min(ALPHAS, key=lambda a: np.mean([np.mean((ridge_pred(Atr[i], t[i], Atr[j], a) - t[j]) ** 2)
                                              for i, j in GroupKFold(3).split(Atr, t, gtr)]))
    return np.exp(ridge_pred(Atr, t, Ate, best))


def tuned_bilinear(Xtr, Ytr, ytr, gtr, Xte, Yte):
    def err(cfg):
        k, lg, le = cfg
        e = []
        for i, j in GroupKFold(3).split(Xtr, ytr, gtr):
            m = BilinearALS(k=k, lam_g=lg, lam_e=le).fit(Xtr[i], Ytr[i], ytr[i])
            e.append(np.mean((np.log(np.clip(m.predict(Xtr[j], Ytr[j]), 1e-3, None)) - np.log(ytr[j])) ** 2))
        return np.mean(e)
    k, lg, le = min(GRID, key=err)
    return BilinearALS(k=k, lam_g=lg, lam_e=le).fit(Xtr, Ytr, ytr).predict(Xte, Yte)


def lab_mean(tr, te):
    gm = pd.Series(np.log(y[tr])).groupby(STUDY[tr]).mean()
    fb = np.log(y[tr]).mean()
    return np.exp([gm.get(STUDY[i], fb) for i in te])


def scores(p):
    p = np.clip(np.asarray(p, float), 1e-3, None)
    ratio = np.maximum(p, y) / np.minimum(p, y)
    within = []
    for s in np.unique(STUDY):  # agreement inside each lab with enough samples and real spread in growth
        m = STUDY == s
        if m.sum() >= 10 and np.std(y[m]) > 1e-6 and np.std(p[m]) > 1e-9:  # skip labs whose labels are all identical
            within.append((m.sum(), np.corrcoef(y[m], p[m])[0, 1]))
    w = np.array(within)
    return dict(r=round(float(np.corrcoef(y, p)[0, 1]), 3),
                r_log=round(float(np.corrcoef(np.log(y), np.log(p))[0, 1]), 3),
                outliers=int(np.sum(ratio > 1.5)),
                within_lab_r=round(float(np.average(w[:, 1], weights=w[:, 0])), 3))


oof, rows = {}, []
def run(name, fn):
    p = np.zeros_like(y)
    for tr, te in FOLDS:
        p[te] = fn(tr, te)
    oof[name] = p
    row = dict(model=name, **scores(p)); rows.append(row); print(row, flush=True)

run("lab's usual rate (no genes)", lambda tr, te: lab_mean(tr, te))
run("ridge, all 4,189 genes", lambda tr, te: tuned_ridge(X[tr], y[tr], EXP[tr], X[te]))
run("Ran's model, all genes", lambda tr, te: tuned_bilinear(X[tr], Y[tr], y[tr], EXP[tr], X[te], Y[te]))
for k in K_LIST:
    def ridge_k(tr, te, k=k):
        f = pca_fit(X[tr], k); return tuned_ridge(f(X[tr]), y[tr], EXP[tr], f(X[te]))
    def ran_k(tr, te, k=k):
        f = pca_fit(X[tr], k); return tuned_bilinear(f(X[tr]), Y[tr], y[tr], EXP[tr], f(X[te]), Y[te])
    run(f"ridge, {k} components", ridge_k)
    run(f"Ran's model, {k} components", ran_k)

# How much of each top component is just the lab? (PCA on all MG1655 samples, descriptive only)
Z = PCA(n_components=10, svd_solver="full", random_state=0).fit((X - X.mean(0)) / (X.std(0) + 1e-8))
pcs = Z.transform((X - X.mean(0)) / (X.std(0) + 1e-8))
eta = [float(1 - sum(((pcs[STUDY == s, i] - pcs[STUDY == s, i].mean()) ** 2).sum() for s in np.unique(STUDY))
            / ((pcs[:, i] - pcs[:, i].mean()) ** 2).sum()) for i in range(10)]
info = dict(variance_explained=[round(float(v), 3) for v in Z.explained_variance_ratio_],
            lab_share_of_component=[round(v, 3) for v in eta])
print(json.dumps(info), flush=True)

pd.DataFrame(rows).to_csv(os.path.join(OUT, "pca_components.csv"), index=False)
pd.DataFrame(oof).assign(actual=y, experiment=EXP, study=STUDY).to_csv(os.path.join(OUT, "pca_oof.csv"), index=False)
json.dump(info, open(os.path.join(OUT, "pca_lab_share.json"), "w"), indent=1)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
R = pd.DataFrame(rows).set_index("model")
INK, Q, ACC, OR = "#14262A", "#5F6B6D", "#2F6F64", "#E08A2C"
plt.rcParams.update({"font.size": 14, "axes.edgecolor": "#9AA5A3", "axes.labelcolor": INK, "xtick.color": Q,
                     "ytick.color": Q, "axes.spines.top": False, "axes.spines.right": False})
lab, allg = R.loc["lab's usual rate (no genes)", "r"], R.loc["ridge, all 4,189 genes", "r"]
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=200, gridspec_kw={"width_ratios": [1.35, 1]})
a.plot(K_LIST, [R.loc[f"ridge, {k} components", "r"] for k in K_LIST], "o-", color=ACC, lw=2.5, ms=8,
       label="genes compressed to k components")
a.axhline(allg, color=Q, ls="--", lw=1.5, label=f"all 4,189 genes  ({allg:.2f})")
a.axhline(lab, color=OR, ls=":", lw=2, label=f"lab average, no genes  ({lab:.2f})")
a.set_xscale("log"); a.xaxis.set_minor_locator(NullLocator()); a.set_xticks(K_LIST); a.set_xticklabels(K_LIST)
a.set_ylim(0.3, 0.95); a.set_xlabel("number of gene components"); a.set_ylabel("agreement on unseen experiments (r)")
a.set_title("Plain linear model on compressed genes", loc="left", fontsize=15, color=INK)
a.legend(frameon=False, loc="lower right", fontsize=12)
share, var, x = info["lab_share_of_component"][:5], info["variance_explained"][:5], np.arange(1, 6)
b.bar(x, [v * 100 for v in share], color=[OR, OR] + ["#C9D6D3"] * 3, width=0.6)
for xi, v in zip(x, share):
    b.text(xi, v * 100 + 2, f"{v * 100:.0f}%", ha="center", fontsize=13, color=INK)
b.set_xticks(x); b.set_xticklabels([f"PC{i}\n({v * 100:.0f}%)" for i, v in zip(x, var)], fontsize=12)
b.set_xlabel("component (its share of all gene variation)"); b.set_ylim(0, 110)
b.set_ylabel("share explained by the lab (%)")
b.set_title("The biggest components are the lab", loc="left", fontsize=15, color=INK)
fig.tight_layout(w_pad=4); fig.savefig(FIG, facecolor="white")
print("saved", FIG)
