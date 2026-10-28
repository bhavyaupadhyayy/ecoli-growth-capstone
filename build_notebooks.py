"""Writes the three analysis notebooks. Run once, then execute them (see README)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).parent
NB = ROOT / "notebooks"

def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    return n

SETUP = """import sys, os, json, datetime, platform
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.abspath("../src"))
DATA = "../data/Merged_Data_5.csv"
pd.set_option("display.width", 140)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
print("Run at:", datetime.datetime.now().isoformat(timespec="seconds"), "| Python", platform.python_version(),
      "| numpy", np.__version__, "| pandas", pd.__version__)"""

# ---------------------------------------------------------------- 01 EDA
eda = [
("md", """# 01 · Data description and exploration

Every number on the deck's **data slides (6–10)** is computed here from `data/Merged_Data_5.csv`, the dataset from Ran Wei's public repo
(github.com/RanWei1987/E_coli_Evolution; md5 `e7ee5de8f7914a49ea30c1206abd14f0`)."""),
("code", SETUP),
("code", """import hashlib
print("md5:", hashlib.md5(open(DATA, "rb").read()).hexdigest())
d = pd.read_csv(DATA, low_memory=False)
cols = list(d.columns)
block = lambda a, b: d.iloc[:, cols.index(a) + 1: cols.index(b)]
genes = block("Gene_Start", "Gene_End").apply(pd.to_numeric, errors="coerce")
env = pd.concat([block("Strain_Start", "Strain_End"), block("Medium_Start", "Medium_End"), block("Treatment_Start", "Treatment_End")], axis=1)
g = d["Growth.rate..1.h."].astype(float)
study = d["GEO.accession"].astype(str).str.replace(r"Baumstark.*", "Baumstark 2013", regex=True)
print("table shape:", d.shape)"""),
("md", "## Slide 6 · Data at a glance"),
("code", """summary = pd.Series({
    "samples (measured growth)": len(d),
    "genes per sample": genes.shape[1],
    "condition flags (strain+medium+treatment)": env.shape[1],
    "studies": study.nunique(),
    "experiments (replicate groups)": d["Experiment"].nunique(),
    "strains": d["Strain"].nunique(), "media": d["Medium"].nunique(),
    "missing expression values": int(genes.isna().sum().sum()),
    "expression min": round(float(genes.min().min()), 2), "expression max": round(float(genes.max().max()), 2)})
summary"""),
("md", "## Slide 7 · Growth-rate distribution"),
("code", """print(g.describe().round(3))
print("distinct growth values:", g.nunique())
print("share between 0.3 and 0.8 /h:", round(((g >= 0.3) & (g <= 0.8)).mean(), 3))
print("slow (<0.3):", int((g < 0.3).sum()), "| fast (>0.8):", int((g > 0.8).sum()))
bins = [0, .2, .3, .4, .5, .6, .7, .8, 1.0, 1.2, 1.4, 1.7]
hist = pd.cut(g, bins, right=False).value_counts().sort_index()
ax = hist.plot.bar(color="#2F6F64", figsize=(8, 3.5), title="Samples per growth-rate bin (1/h)")
ax.set_ylabel("samples"); plt.tight_layout(); plt.savefig("../figures/growth_hist.png"); plt.show()
hist"""),
("md", "## Slide 8 · Where the samples come from"),
("code", """vc = study.value_counts()
print("Baumstark share:", round(vc.iloc[0] / len(d), 3), "| studies with <=5 samples:", int((vc <= 5).sum()))
print("MG1655 share:", round((d.Strain == "MG1655").mean(), 3), "| LB share:", round((d.Medium == "LB").mean(), 3))
display(vc.head(10).to_frame("samples"))
display(d["Strain"].value_counts().to_frame("samples"))
display(d["Medium"].value_counts().to_frame("samples"))
reps = d.groupby("Experiment").size().value_counts().sort_index()
print("replicates per experiment (size: count):", reps.to_dict())"""),
("md", """## Slide 9 · Growth is mostly a property of the lab

Share of growth-rate variance explained by study identity alone (eta-squared: 1 − within-study SS / total SS)."""),
("code", """def eta2(y, groups):
    mu = y.groupby(groups).transform("mean")
    return 1 - ((y - mu) ** 2).sum() / ((y - y.mean()) ** 2).sum()
mg = d.Strain == "MG1655"
print("eta^2, all 589:", round(eta2(g, study), 3))
print("eta^2, MG1655 :", round(eta2(g[mg], study[mg]), 3))
sm = g.groupby(study).mean().sort_values()
ax = sm.plot.bar(color="#2F6F64", figsize=(10, 3.5), title="Average growth rate per study (1/h)")
plt.tight_layout(); plt.savefig("../figures/study_means.png"); plt.show()
print("within-study growth SD, largest studies:")
print(g.groupby(study).agg(["size", "std"]).sort_values("size", ascending=False).head(6).round(3))"""),
("md", """### Lab fingerprint in the expression data (new)

If arrays carry a lab fingerprint, samples should cluster by study in expression space. PCA on standardized expression, colored by the 6 largest studies,
plus how much of each principal component is explained by study identity."""),
("code", """from sklearn.decomposition import PCA
Z = (genes - genes.mean()) / (genes.std() + 1e-8)
pcs = PCA(n_components=10, random_state=0).fit(Z.values)
P = pcs.transform(Z.values)
top = vc.head(6).index
fig, ax = plt.subplots(figsize=(7, 5))
for s_ in top:
    k = (study == s_).values; ax.scatter(P[k, 0], P[k, 1], s=12, label=f"{s_} (n={k.sum()})")
k = (~study.isin(top)).values; ax.scatter(P[k, 0], P[k, 1], s=12, c="lightgray", label="other studies")
ax.set_xlabel(f"PC1 ({pcs.explained_variance_ratio_[0]:.0%} of variance)"); ax.set_ylabel(f"PC2 ({pcs.explained_variance_ratio_[1]:.0%})")
ax.legend(fontsize=7, frameon=False); ax.set_title("Expression PCA, colored by study"); plt.tight_layout(); plt.savefig("../figures/pca_by_study.png"); plt.show()
pc_eta = [round(eta2(pd.Series(P[:, i]), study.values), 3) for i in range(10)]
print("share of each PC's variance explained by study:", pc_eta)"""),
("md", "## Slide 10 · Data-quality issues"),
("code", """# 1 model-filled labels: the Carrera compendium has 2,198 arrays; Flag growth = 1 marks the 589 measured ones kept here
print("Flag.growth values in this file:", d["Flag.growth"].value_counts().to_dict())
# 2 copied labels
sd = g.groupby(study).std()
print("studies where every sample has the same growth label:", sd[sd == 0].index.tolist(), "sizes:", vc[sd[sd == 0].index].to_dict())
# 3 shifted rows: values that belong elsewhere (e.g. 'WT' in the time column; perturbation type equal to a gene name)
time = d["Time..min."].astype(str); ptype = d["Type.of.perturbation"].astype(str); gp = d["Gene.perturbated"].astype(str)
known = {"nan", "D", "O", "KO", "deletion", "overexpression", "OE", "K"}
shifted = time.isin(["WT"]) | (~ptype.isin(known) & (ptype == gp))
print("suspect shifted rows:", int(shifted.sum()))
display(d.loc[shifted, ["GEO.accession", "Strain", "Time..min.", "Gene.perturbated", "Type.of.perturbation"]].head(8))
# 4 non-exponential timing
non_exp = ~time.str.lower().isin(["exponential", "mid-log phase", "nan", "wt"])
print("samples not labelled exponential / mid-log:", int(non_exp.sum()))
print(time.value_counts().head(8).to_dict())"""),
("code", """# 5 redundant genes: Aden Huey's gene-gene correlation file (Winter 2026)
pairs = pd.read_csv("../data/2026-02-significant-gene-gene-correlations.tsv.xz", sep="\\t")
print("pairs:", len(pairs), "| genes:", len(set(pairs.param1) | set(pairs.param2)),
      "| |r|>0.9:", int((pairs.Pearson.abs() > 0.9).sum()), "| |r|>0.95:", int((pairs.Pearson.abs() > 0.95).sum()))
r_growth = genes.corrwith(g)
print("genes with |r| > 0.3 vs growth:", int((r_growth.abs() > 0.3).sum()))
print("top genes by |r| with growth:", r_growth.abs().sort_values(ascending=False).head(8).round(3).to_dict())"""),
("code", """os.makedirs("../results", exist_ok=True)
pd.DataFrame({"flag_shifted": shifted, "flag_non_exponential": non_exp, "study": study}).to_csv("../results/eda_flags.csv", index=False)
print("saved ../results/eda_flags.csv")"""),
]

# ---------------------------------------------------------------- 02 model
model = [
("md", """# 02 · Baselines and the refit of Ran's model

Evidence for the deck's **model and results slides (12–14, 17–18)**.

* Ran's equation (from his `Train_SA_C.cpp`): `prediction = Σ_k (G·x)_k × (E·y)_k`. Our `src/model.py` fits it by **alternating ridge least squares** instead of simulated annealing.
* The full nested evaluation (every hyperparameter and the number of traits chosen inside grouped CV) takes ~40 min per dataset and lives in `scripts/verify_full.py`;
  its saved outputs and logs are in `results/`. This notebook **re-runs the key numbers live** (fast) and checks they match the saved full run."""),
("code", SETUP + "\nfrom model import load, BilinearALS\nfrom sklearn.model_selection import GroupKFold\nfrom sklearn.linear_model import Ridge"),
("md", "## 1 · Ran's equation reproduced: scale invariance and fit speed"),
("code", """import time
d, X, Y, y = load(DATA, mg1655_only=True)
print("MG1655:", X.shape, Y.shape)
t0 = time.time(); m = BilinearALS(k=1, lam_g=100, lam_e=1).fit(X, Y, y); print(f"one fit: {time.time()-t0:.2f} s")
p = m.predict(X, Y); m.G *= 3; m.E /= 3
print("G x3, E /3 gives identical predictions (the scaling ambiguity):", np.allclose(p, m.predict(X, Y)))
print("E rows have unit length after fitting:", np.round(np.linalg.norm(BilinearALS(k=2, lam_g=100, lam_e=1).fit(X, Y, y).E, axis=1), 6))"""),
("md", "## 2 · Held-out experiments on MG1655 (10 folds, replicates never split)"),
("code", """exp = d["Experiment"].values; study = d["GEO.accession"].astype(str).values
folds = list(GroupKFold(10).split(X, y, exp))
def r(a, b): return round(float(np.corrcoef(a, b)[0, 1]), 3)
def R2(a, b): return round(float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()), 3)

# Lab lookup: predict each held-out sample as its study's (geometric) mean growth in the training folds; no genes used
lookup = np.zeros_like(y)
for tr, te in folds:
    gm = np.exp(np.log(y[tr]).mean()); means = {s: np.exp(np.log(y[tr][study[tr] == s]).mean()) for s in np.unique(study[tr])}
    lookup[te] = [means.get(s, gm) for s in study[te]]
print("Lab lookup (no genes):  r =", r(y, lookup), " R2 =", R2(y, lookup))"""),
("code", """saved = pd.read_csv("../results/verify_oof_mg1655.csv")
full = pd.read_csv("../results/verify_mg1655.csv")
display(full.round(3))"""),
("md", """### Live re-run of Ran's model with the settings the full run chose in each fold
(`results/verify_choices_mg1655.json`). Predictions should match the saved full run exactly."""),
("code", """choices = json.load(open("../results/verify_choices_mg1655.json"))["experiment|Ran model (traits chosen in CV)"]
print("traits chosen per fold:", [c["k"] for c in choices])
live = np.zeros_like(y)
assert len(folds) == len(choices)
for (tr, te), c in zip(folds, choices):
    mm = BilinearALS(k=int(c["k"]), lam_g=c["lam_g"], lam_e=c["lam_e"]).fit(X[tr], Y[tr], y[tr])
    live[te] = mm.predict(X[te], Y[te])
print("Ran's model, live:   r =", r(y, live), " R2 =", R2(y, live))
print("max |live - saved| :", float(np.abs(live - saved["experiment|Ran model (traits chosen in CV)"].values).max()))"""),
("code", """# Genes-only ridge with the alpha the full run chose (grouped tuning), live
gchoice = json.load(open("../results/verify_choices_mg1655.json"))["experiment|genes only"]
live_g = np.zeros_like(y)
for (tr, te), c in zip(folds, gchoice):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    live_g[te] = np.exp(Ridge(alpha=c["alpha"]).fit((X[tr] - mu) / sd, np.log(y[tr])).predict((X[te] - mu) / sd))
print("Genes only, live: r =", r(y, live_g), " R2 =", R2(y, live_g))"""),
("md", "## 3 · Is Ran's model better than genes only, and than the lab lookup? (cluster bootstrap over experiments)"),
("code", """rng = np.random.default_rng(0); u = np.unique(exp); idx = {e: np.where(exp == e)[0] for e in u}
def boot(a, b, B=2000):
    out = []
    for _ in range(B):
        ii = np.concatenate([idx[e] for e in rng.choice(u, len(u))])
        out.append(np.corrcoef(y[ii], a[ii])[0, 1] - np.corrcoef(y[ii], b[ii])[0, 1])
    return np.round(np.percentile(out, [2.5, 97.5]), 3)
print("Ran - genes only, 95% CI on r gap:", boot(live, live_g))
print("Ran - lab lookup, 95% CI on r gap:", boot(live, lookup))"""),
("md", "## 4 · Within a lab: does the model rank samples correctly when the study is held fixed?"),
("code", """rows = []
for s_ in np.unique(study):
    k = study == s_
    if k.sum() >= 8 and y[k].std() > 0:
        rows.append((s_, int(k.sum()), round(float(y[k].std()), 3), r(y[k], live[k]), r(y[k], live_g[k])))
w = pd.DataFrame(rows, columns=["study", "n", "growth_sd", "r_ran", "r_genes"])
display(w)
print("size-weighted within-study r  Ran:", round(np.average(w.r_ran, weights=w.n), 3), " genes:", round(np.average(w.r_genes, weights=w.n), 3))"""),
("md", "## 5 · New labs (held-out studies) and per-study centering, from the saved full run"),
("code", """for tag in ["mg1655", "all"]:
    f = pd.read_csv(f"../results/verify_{tag}.csv")
    print(tag); display(f[f.split != "experiment"][["split", "model", "r", "R2"]].round(3))"""),
("md", "## 6 · Predicted vs actual (figure for the outlier slides)"),
("code", """fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(y, live, s=10, c="#2F6F64"); lim = [0.07, 2]
ax.plot(lim, lim, "k-", lw=1); ax.plot(lim, [l * 1.5 for l in lim], "--", c="gray", lw=.8); ax.plot(lim, [l / 1.5 for l in lim], "--", c="gray", lw=.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("actual growth (1/h)"); ax.set_ylabel("predicted (held-out experiments)"); ax.set_title("Ran's model refit, MG1655")
plt.tight_layout(); plt.savefig("../figures/pred_vs_actual_mg1655.png"); plt.show()"""),
]

# ---------------------------------------------------------------- 03 outliers
outl = [
("md", """# 03 · Outliers

Evidence for the deck's **outlier slides (15–16)**: held-out-experiment predictions of Ran's model (traits chosen in CV) on all 589 samples,
from the saved full run (`results/verify_oof_all.csv`)."""),
("code", SETUP),
("code", """d = pd.read_csv(DATA, low_memory=False)
o = pd.read_csv("../results/verify_oof_all.csv")
flags = pd.read_csv("../results/eda_flags.csv")
y = o["actual"].values; p = np.clip(o["experiment|Ran model (traits chosen in CV)"].values, 1e-3, None)
assert np.allclose(y, d["Growth.rate..1.h."].values)
ratio = np.maximum(p, y) / np.minimum(p, y); out = ratio > 1.5
zone = np.where(y < 0.3, "slow (<0.3)", np.where(y > 0.8, "fast (>0.8)", "middle"))
t = pd.DataFrame({"zone": zone, "outlier": out, "over": p > y})
display(t.groupby("zone").agg(samples=("outlier", "size"), outlier_rate=("outlier", "mean")).round(2))
print("share over-predicted among outliers:", t[t.outlier].groupby("zone").over.mean().round(2).to_dict())"""),
("code", """print("outlier rate by strain:")
display(pd.Series(out).groupby(d["Strain"].values).agg(["size", "mean"]).sort_values("size", ascending=False).head(5).round(2))
print("shifted rows:", round(out[flags.flag_shifted].mean(), 2), "vs other rows:", round(out[~flags.flag_shifted].mean(), 2))
gp = d["Gene.perturbated"].astype(str).values
for gname in ["crp", "fecI", "hns"]:
    k = (gp == gname) & (y < 0.15)
    print(gname, "knockouts: actual", y[k].round(2), "predicted", p[k].round(2))"""),
("code", """worst = d.assign(pred=p.round(3), ratio=ratio.round(2))[["GEO.accession", "Strain", "Medium", "Treatment..conditions.", "Time..min.",
         "Gene.perturbated", "Growth.rate..1.h.", "pred", "ratio"]].sort_values("ratio", ascending=False)
worst.head(15)"""),
]

NB.mkdir(exist_ok=True)
for name, cells in [("01_data_description_and_EDA.ipynb", eda), ("02_baselines_and_model_refit.ipynb", model), ("03_outliers.ipynb", outl)]:
    nbf.write(nb(cells), NB / name)
    print("wrote", name)
