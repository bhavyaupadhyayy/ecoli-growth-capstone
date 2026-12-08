"""Week 8: fewer genes, simple vs nonlinear models, and "is it real?" (follow-ups from the 11/9 meeting with Prof. Hayes).
Baumstark only (255 samples, 85 strains x 3 repeats, one medium), the same 10 held-out groups as every other result
(group 10-fold by experiment, so all 3 repeats of a strain are held out together).

For every held-out group, genes are ranked by |correlation with log growth| using ONLY that group's training strains,
then the top N are kept (N = 10, 25, 50, 100, or all 4,189). Models, all predicting log growth:
  - baseline: predict the training average for every unseen strain
  - ridge:    linear regression with a penalty, penalty picked by 3 inner group folds on the training strains
  - ALS:      our refit of Ran's bilinear model (src/model.py BilinearALS, 1 trait, genes only, default penalty)
  - EBM:      Explainable Boosting Machine (InterpretML), one learned curve per gene, added up, no interactions
Scores on the 255 out-of-group predictions: r, MAE, slow-grower MAE (real growth < 0.25/h), within 1.5x, bias.

Then three checks:
  - permutation test: shuffle growth between strains (repeats stay together), rerun the WHOLE pipeline
    (gene picking + fitting) many times; how often does chance alone match our real r?
  - learning curve: train on 25/50/75/100% of each group's training strains; does more data help?
  - gene stability: how many of each group's top-50 genes are shared across the 10 groups?

Usage:  python3 scripts/week8_genes.py [--data data/Merged_Data_5.csv] [--perms 200] [--fast]
Writes  results/week8/*.json  and  figures/week8_*.png
"""
import os, sys, json, argparse, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import load, BilinearALS

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data" / "Merged_Data_5.csv"))
ap.add_argument("--perms", type=int, default=200)
ap.add_argument("--fast", action="store_true", help="skip EBM and use fewer permutations (quick check)")
A = ap.parse_args()
OUT = ROOT / "results" / "week8"; FIG = ROOT / "figures"; OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(exist_ok=True)
LOW, CHANCE = 0.25, 1.96 / np.sqrt(85)

# ---------------- data: Baumstark only
D, X, Y, y = load(A.data)
try:
    from labcolors import lab_name; b = (lab_name(D["GEO.accession"]) == "Baumstark").values
except Exception:   # no labcolors.py: Baumstark = the lab (GEO accession) with 255 samples / 85 experiments
    g = D.groupby("GEO.accession")["Experiment"].agg(["size", "nunique"])
    acc = g[(g["size"] == 255) & (g["nunique"] == 85)].index
    assert len(acc) == 1, f"couldn't find Baumstark by size; candidates:\n{g.sort_values('size').tail()}"
    b = (D["GEO.accession"] == acc[0]).values
Xb, yb, gb = X[b], y[b], D["Experiment"].values[b]; Yb = np.zeros((len(yb), 0)); ly = np.log(yb)
assert len(yb) == 255 and len(set(gb)) == 85, (len(yb), len(set(gb)))
FOLDS = list(GroupKFold(10).split(Xb, yb, gb))
print(f"Baumstark: {len(yb)} samples, {len(set(gb))} strains, {Xb.shape[1]} genes, growth {yb.min():.2f}-{yb.max():.2f}/h, "
      f"{int((yb < LOW).sum())} slow-grower samples (< {LOW}/h)")

# ---------------- pieces
def top_genes(Xtr, ltr, n):
    if n is None or n >= Xtr.shape[1]: return np.arange(Xtr.shape[1])
    Z = (Xtr - Xtr.mean(0)) / (Xtr.std(0) + 1e-12); t = (ltr - ltr.mean()) / ltr.std()
    return np.argsort(-np.abs(Z.T @ t / len(t)))[:n]

ALPHAS = np.logspace(-2, 4, 13)
def fit_predict(model, Xtr, ltr, gtr, Xte):
    if model == "baseline": return np.full(len(Xte), np.exp(ltr.mean()))
    if model == "ALS":
        m = BilinearALS(k=1, n_iter=100).fit(Xtr, np.zeros((len(Xtr), 0)), np.exp(ltr)); return m.predict(Xte, np.zeros((len(Xte), 0)))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    if model == "ridge":
        inner = list(GroupKFold(3).split(Ztr, ltr, gtr)); best, err = None, np.inf
        for a in ALPHAS:
            e = sum(np.sum((Ridge(alpha=a).fit(Ztr[i], ltr[i]).predict(Ztr[o]) - ltr[o]) ** 2) for i, o in inner)
            if e < err: best, err = a, e
        return np.exp(Ridge(alpha=best).fit(Ztr, ltr).predict(Zte))
    if model == "EBM":
        from interpret.glassbox import ExplainableBoostingRegressor
        m = ExplainableBoostingRegressor(interactions=0, random_state=0, n_jobs=1).fit(Ztr, ltr); return np.exp(m.predict(Zte))
    raise ValueError(model)

def run(model, n, labels=None, frac=1.0, seed=0):
    """Out-of-group predictions for all 255 samples. labels: log growth to use (shuffled for the permutation test)."""
    L = ly if labels is None else labels; P = np.zeros(len(L)); rng = np.random.default_rng(seed)
    for tr, te in FOLDS:
        if frac < 1:   # learning curve: keep a random share of the training STRAINS
            strains = np.unique(gb[tr]); keep = rng.choice(strains, max(3, int(round(frac * len(strains)))), replace=False)
            tr = tr[np.isin(gb[tr], keep)]
        cols = top_genes(Xb[tr], L[tr], n)
        P[te] = fit_predict(model, Xb[tr][:, cols], L[tr], gb[tr], Xb[te][:, cols])
    return P

def r_of(a, p): return float(np.corrcoef(a, p)[0, 1]) if np.std(p) > 1e-12 else float("nan")
def score(p, truth=None):
    t = yb if truth is None else truth; ratio = np.maximum(p, t) / np.minimum(p, t); low = t < LOW
    return dict(r=round(r_of(t, p), 3), mae=round(float(np.abs(p - t).mean()), 4), slow_mae=round(float(np.abs(p - t)[low].mean()), 4),
                within_1_5x=round(float((ratio <= 1.5).mean()), 3), bias=round(float((p - t).mean()), 4),
                pred_min=round(float(p.min()), 3), pred_max=round(float(p.max()), 3), slow_pred_mean=round(float(p[low].mean()), 3))

# ---------------- 1) models x number of genes
NS = [10, 25, 50, 100, None]; MODELS = ["ridge", "ALS"] + ([] if A.fast else ["EBM"])
res, preds = {}, {}
p = run("baseline", None); res["baseline"] = score(p); preds["baseline"] = p
for m in MODELS:
    for n in NS:
        if m == "EBM" and n is None: continue   # 4,189 curves from ~230 samples: slow and pointless
        t0 = time.time(); p = run(m, n); key = f"{m}, {'all' if n is None else n} genes"
        res[key] = score(p); preds[key] = p
        print(f"{key:<22} r {res[key]['r']:6.3f}  MAE {res[key]['mae']:.4f}  slow MAE {res[key]['slow_mae']:.4f}  "
              f"within 1.5x {res[key]['within_1_5x']:.0%}  ({time.time() - t0:.0f}s)")
print(f"{'baseline':<22} r    —    MAE {res['baseline']['mae']:.4f}  slow MAE {res['baseline']['slow_mae']:.4f}  within 1.5x {res['baseline']['within_1_5x']:.0%}")
json.dump(res, open(OUT / "models_by_genes.json", "w"), indent=1)
pd.DataFrame({"row": np.arange(len(yb)), "experiment": gb, "actual": yb, **preds}).to_csv(OUT / "oof_predictions.csv", index=False)

# ---------------- 2) permutation test (whole pipeline, labels shuffled between strains)
strains = np.unique(gb); s_idx = np.searchsorted(strains, gb)
s_label = pd.Series(ly).groupby(gb).mean().reindex(strains).values   # repeats share one growth value in Baumstark
nperm = 20 if A.fast else A.perms; perm = {}
for m, n in [("ridge", 25), ("ALS", 50)]:
    key = f"{m}, {n} genes"; real = res[key]["r"]; rs = []; t0 = time.time()
    for i in range(nperm):
        sh = np.random.default_rng(1000 + i).permutation(len(strains)); L = s_label[sh][s_idx]
        rs.append(r_of(np.exp(L), run(m, n, labels=L)))
    rs = np.array(rs); pval = float((1 + np.sum(rs >= real)) / (1 + len(rs)))
    perm[key] = dict(real_r=real, perms=len(rs), null_mean=round(float(rs.mean()), 3), null_95th=round(float(np.quantile(rs, .95)), 3),
                     p_value=round(pval, 3), null_rs=[round(float(v), 3) for v in rs])
    print(f"permutation {key}: real r {real:.3f}, chance 95th pct {perm[key]['null_95th']:.3f}, p = {pval:.3f}  ({len(rs)} shuffles, {time.time() - t0:.0f}s)")
json.dump(perm, open(OUT / "permutation.json", "w"), indent=1)

# ---------------- 3) learning curve
FR = [0.25, 0.5, 0.75, 1.0]; curve = {}
for m, n in [("ridge", 25), ("ALS", 50)]:
    key = f"{m}, {n} genes"; curve[key] = {}
    for f in FR:
        sc = [score(run(m, n, frac=f, seed=s)) for s in (range(5) if f < 1 else [0])]
        curve[key][f] = dict(r=round(float(np.nanmean([s["r"] for s in sc])), 3), mae=round(float(np.mean([s["mae"] for s in sc])), 4),
                             train_strains=round(f * 76.5))
    print(f"learning curve {key}: " + ", ".join(f"{int(f*100)}% -> r {v['r']:.3f}, MAE {v['mae']:.4f}" for f, v in curve[key].items()))
json.dump(curve, open(OUT / "learning_curve.json", "w"), indent=1)

# ---------------- 4) gene stability
sets = [set(top_genes(Xb[tr], ly[tr], 50)) for tr, _ in FOLDS]
genes = list(D.columns[list(D.columns).index("Gene_Start") + 1:list(D.columns).index("Gene_End")])
cnt = pd.Series([g for s in sets for g in s]).value_counts()
pair = [len(sets[i] & sets[j]) for i in range(10) for j in range(i + 1, 10)]
stab = dict(pairwise_shared_of_50_mean=round(float(np.mean(pair)), 1), pairwise_min=int(min(pair)), pairwise_max=int(max(pair)),
            genes_in_all_10=int((cnt == 10).sum()), genes_in_5plus=int((cnt >= 5).sum()), distinct_genes=int(len(cnt)),
            most_frequent=[[genes[i], int(c)] for i, c in cnt.head(15).items()])
print(f"top-50 stability: two groups share {stab['pairwise_shared_of_50_mean']} genes on average ({stab['pairwise_min']}-{stab['pairwise_max']}); "
      f"{stab['genes_in_all_10']} genes picked in all 10 groups; {stab['distinct_genes']} distinct genes overall")
json.dump(stab, open(OUT / "gene_stability.json", "w"), indent=1)

# ---------------- figures
C = {"baseline": "#888888", "ridge": "#2e6f62", "ALS": "#1f77b4", "EBM": "#d0731d"}
def bars(ax, keys, metric, title, base=None, chance=False):
    v = [res[k][metric] for k in keys]; cols = [C[k.split(",")[0]] for k in keys]
    ax.bar(range(len(keys)), v, color=cols); ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k.replace(", ", "\n") for k in keys], fontsize=8)
    for i, val in enumerate(v): ax.text(i, val, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    if base is not None: ax.axhline(base, ls="--", c="#555", lw=1, label=f"predict the average: {base:.3f}"); ax.legend(fontsize=8, frameon=False, loc="lower right")
    if chance: ax.axhspan(-CHANCE, CHANCE, color="#e5e5e5", zorder=0, label=f"chance range (|r| < {CHANCE:.2f})"); ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=.3)

# fig 1: Part 1 with slow growers + baseline
k1 = ["ALS, all genes", "ALS, 50 genes"]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.3))
bars(axs[0], k1, "r", "Correlation on unseen strains (higher is better)", chance=True)
bars(axs[1], k1, "mae", "Mean absolute error, per hour (lower is better)", base=res["baseline"]["mae"])
bars(axs[2], k1, "slow_mae", f"Slow-grower error (real < {LOW}/h, lower is better)", base=res["baseline"]["slow_mae"])
plt.suptitle("Fewer genes with ALS: all 4,189 vs top 50 (picked from training strains only)\nBaumstark · 255 out-of-group predictions · same 10 groups", fontsize=11)
plt.tight_layout(); plt.savefig(FIG / "week8_fewer_genes_als.png", dpi=150); plt.close()

# fig 2: all models x gene counts
keys = [k for k in res if k != "baseline" and "all" not in k]
fig, axs = plt.subplots(3, 1, figsize=(13, 10))
bars(axs[0], keys, "r", "Correlation on unseen strains (higher is better)", chance=True)
bars(axs[1], keys, "mae", "Mean absolute error, per hour (lower is better)", base=res["baseline"]["mae"])
bars(axs[2], keys, "slow_mae", f"Slow-grower error (real < {LOW}/h, lower is better)", base=res["baseline"]["slow_mae"])
plt.suptitle("Ridge (linear) vs ALS (Ran's bilinear) vs EBM (nonlinear) with the top 10 / 25 / 50 / 100 genes · Baumstark · same 10 groups", fontsize=11)
plt.tight_layout(); plt.savefig(FIG / "week8_models_by_genes.png", dpi=150); plt.close()

# fig 3: real vs predicted, best r vs all-gene ALS vs baseline
best = max((k for k in res if k != "baseline"), key=lambda k: res[k]["r"])
show = ["ALS, all genes", best] if best != "ALS, all genes" else ["ALS, all genes"]
fig, axs = plt.subplots(1, len(show), figsize=(5.2 * len(show), 4.9), squeeze=False); lim = (0.05, 1); low = yb < LOW
for ax, k in zip(axs[0], show):
    p = preds[k]
    ax.scatter(yb[~low], p[~low], s=14, c="#1f77b4", alpha=.7, label="other strains")
    ax.scatter(yb[low], p[low], s=22, c="#d62728", alpha=.85, label=f"slow growers (< {LOW}/h)")
    ax.plot(lim, lim, "k-", lw=1); ax.plot(lim, [v * 1.5 for v in lim], "--", c="gray", lw=.8); ax.plot(lim, [v / 1.5 for v in lim], "--", c="gray", lw=.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")
    ax.set_title(f"{k}\nr = {res[k]['r']:.2f}, MAE {res[k]['mae']:.3f}, within 1.5x {res[k]['within_1_5x']:.0%}", fontsize=10)
axs[0][0].legend(fontsize=8, frameon=False, loc="upper left")
plt.suptitle("Baumstark, strains the model never saw (255 samples, same 10 groups)", fontsize=11)
plt.tight_layout(); plt.savefig(FIG / "week8_scatter.png", dpi=150); plt.close()

# fig 4: permutation test
fig, axs = plt.subplots(1, len(perm), figsize=(5.6 * len(perm), 4.2), squeeze=False)
for ax, (k, v) in zip(axs[0], perm.items()):
    ax.hist(v["null_rs"], bins=25, color="#bbbbbb", edgecolor="white", label=f"{v['perms']} runs with growth shuffled")
    ax.axvline(v["real_r"], c="#d0731d", lw=2.5, label=f"real data: r = {v['real_r']:.3f}")
    ax.set_title(f"{k}: p = {v['p_value']:.3f}", fontsize=10); ax.set_xlabel("correlation on unseen strains"); ax.set_ylabel("number of shuffled runs")
    ax.legend(fontsize=8, frameon=False)
plt.suptitle("Is it real? Same pipeline (gene picking + fitting) on data where growth is shuffled between strains", fontsize=11)
plt.tight_layout(); plt.savefig(FIG / "week8_permutation.png", dpi=150); plt.close()

# fig 5: learning curve
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for k, v in curve.items():
    x = [vv["train_strains"] for vv in v.values()]
    axs[0].plot(x, [vv["r"] for vv in v.values()], "o-", lw=2, c=C[k.split(",")[0]], label=k)
    axs[1].plot(x, [vv["mae"] for vv in v.values()], "o-", lw=2, c=C[k.split(",")[0]], label=k)
axs[0].axhspan(-CHANCE, CHANCE, color="#e5e5e5", zorder=0); axs[0].set_ylabel("correlation on unseen strains")
axs[1].axhline(res["baseline"]["mae"], ls="--", c="#555", lw=1, label="predict the average"); axs[1].set_ylabel("MAE (per hour)")
for ax in axs: ax.set_xlabel("strains used for training (per group)"); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.3)
plt.suptitle("Would more strains help? Training on 25 / 50 / 75 / 100% of the training strains (5 random draws each)", fontsize=11)
plt.tight_layout(); plt.savefig(FIG / "week8_learning_curve.png", dpi=150); plt.close()
print("\nwrote results/week8/*.json and figures/week8_*.png")
