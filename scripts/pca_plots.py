"""PCA of the gene data, two ways (same PCA as notebook 01):
  figures/pca_by_study.png   colored by lab (the original plot)
  figures/pca_by_growth.png  same points, colored by growth rate
Usage: python scripts/pca_plots.py          (add --show to pop up both windows)
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
from pathlib import Path
SHOW = "--show" in sys.argv
if not SHOW: matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.decomposition import PCA
ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "data" / "Merged_Data_5.csv", low_memory=False)
cols = list(d.columns)
genes = d.iloc[:, cols.index("Gene_Start") + 1:cols.index("Gene_End")].apply(pd.to_numeric, errors="coerce")
growth = d["Growth.rate..1.h."].astype(float).values
study = d["GEO.accession"].astype(str).str.replace(r"Baumstark.*", "Baumstark 2013", regex=True)
Z = (genes - genes.mean()) / (genes.std() + 1e-8)
pcs = PCA(n_components=10, random_state=0).fit(Z.values); P = pcs.transform(Z.values)
xl = f"PC1 ({pcs.explained_variance_ratio_[0]:.0%} of variance)"; yl = f"PC2 ({pcs.explained_variance_ratio_[1]:.0%})"

# 1. colored by lab (unchanged from notebook 01)
top = study.value_counts().head(6).index
fig, ax = plt.subplots(figsize=(7, 5))
for s_ in top:
    k = (study == s_).values; ax.scatter(P[k, 0], P[k, 1], s=12, label=f"{s_} (n={k.sum()})")
k = (~study.isin(top)).values; ax.scatter(P[k, 0], P[k, 1], s=12, c="lightgray", label="other studies")
ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend(fontsize=7, frameon=False); ax.set_title("Expression PCA, colored by study")
plt.tight_layout(); plt.savefig(ROOT / "figures" / "pca_by_study.png", dpi=110)

# 2. same points, colored by growth rate (log color scale so slow and fast are both visible)
fig2, ax2 = plt.subplots(figsize=(7.6, 5))
o = np.argsort(growth)  # draw fast growers on top
sc = ax2.scatter(P[o, 0], P[o, 1], s=14, c=growth[o], cmap="viridis", norm=LogNorm(vmin=growth.min(), vmax=growth.max()))
cb = fig2.colorbar(sc, ax=ax2); cb.set_label("Growth rate (per hour)")
cb.set_ticks([0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.6]); cb.set_ticklabels(["0.1", "0.2", "0.3", "0.5", "0.8", "1.2", "1.6"])
ax2.set_xlabel(xl); ax2.set_ylabel(yl); ax2.set_title("Expression PCA, colored by growth rate")
plt.tight_layout(); plt.savefig(ROOT / "figures" / "pca_by_growth.png", dpi=110)

r1 = np.corrcoef(P[:, 0], np.log(growth))[0, 1]; r2 = np.corrcoef(P[:, 1], np.log(growth))[0, 1]
print(f"Saved figures/pca_by_study.png and figures/pca_by_growth.png")
print(f"Correlation of log growth with PC1: {r1:.2f}, with PC2: {r2:.2f}")
if SHOW: plt.show()
