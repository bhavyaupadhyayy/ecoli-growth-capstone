"""Quick demo for a screen share (about 10 seconds). Prints every headline number and fits Ran's model live once.
Usage:  python scripts/demo.py          (add --plots to pop up the two key figures)
"""
import sys, time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import load, BilinearALS
RES = ROOT / "results"
line = lambda t: print("\n" + t + "\n" + "-" * len(t))

d, X, Y, y = load(str(ROOT / "data" / "Merged_Data_5.csv"), mg1655_only=False)
study = d["GEO.accession"].astype(str).values
line("1. The data")
print(f"{len(y)} samples, {X.shape[1]} genes, {len(set(study))} labs, {d['Experiment'].nunique()} experiments")
mu = pd.Series(y).groupby(study).transform("mean").values
print(f"Share of growth-rate variation explained by which lab a sample came from: {1 - ((y - mu) ** 2).sum() / ((y - y.mean()) ** 2).sum():.0%}")

line("2. Ran's model, fitted live (MG1655, one held-out fold)")
dm, Xm, Ym, ym = load(str(ROOT / "data" / "Merged_Data_5.csv"), mg1655_only=True)
tr, te = next(GroupKFold(10).split(Xm, ym, dm["Experiment"].values))
t0 = time.time(); m = BilinearALS(k=3, lam_g=10, lam_e=1).fit(Xm[tr], Ym[tr], ym[tr]); fit_s = time.time() - t0
p = m.predict(Xm[te], Ym[te])
print(f"fit time: {fit_s:.2f} s on {len(tr)} samples; {len(te)} hidden samples; agreement r = {np.corrcoef(ym[te], p)[0, 1]:.2f}")

line("3. Headline results: MG1655, hidden experiments, all 10 folds (1 = perfect agreement)")
v = pd.read_csv(RES / "verify_mg1655.csv"); v = v[v.split == "experiment"].set_index("model")["r"]
lk_oof = np.zeros_like(ym); g = dm["Experiment"].values; sm = dm["GEO.accession"].astype(str).values
for a, b in GroupKFold(10).split(Xm, ym, g):
    gm = pd.Series(np.log(ym[a])).groupby(sm[a]).mean()
    lk_oof[b] = np.exp([gm.get(s, np.log(ym[a]).mean()) for s in sm[b]])
for name, r in [("Conditions only", v["environment only"]), ("Genes only", v["genes only"]),
                ("Ran's model (refit)", v["Ran model (traits chosen in CV)"]), ("Lab's usual rate, no genes", np.corrcoef(ym, lk_oof)[0, 1])]:
    print(f"  {name:<28} {r:.2f}  " + "#" * int(round(r * 40)))

line("4. Outliers (all 589 samples; off by more than 1.5x)")
f = pd.read_csv(RES / "outlier_fixes" / "outlier_fixes_oof_all.csv")
base, lab = f.ran_refit.values, f.lab_usual.values
out = np.maximum(base, y) / np.minimum(base, y) > 1.5
zone = np.where(y < 0.3, "slow", np.where(y > 0.8, "fast", "middle"))
print("  " + ", ".join(f"{z}: {int((out & (zone == z)).sum())}" for z in ["slow", "middle", "fast"]) + f"  (total {int(out.sum())})")
closer = np.abs(np.log(base / lab)) < np.abs(np.log(base / y))
mid = out & (zone == "middle")
print(f"  predicted closer to their lab's usual rate than to the real rate: {int((closer & out).sum())} of {int(out.sum())} "
      f"(middle: {int((closer & mid).sum())} of {int(mid.sum())})")

line("5. Fixes we tried (number of outliers)")
t = pd.read_csv(RES / "outlier_fixes" / "outlier_fixes_all.csv")[["variant", "slow", "middle", "fast", "total"]]
print(t.to_string(index=False))

if "--plots" in sys.argv:
    import matplotlib.pyplot as plt, matplotlib.image as mpimg
    for fig in ["pred_vs_actual_all_zones.png", "pca_by_study.png", "pca_by_growth.png"]:
        plt.figure(figsize=(8, 6)); plt.imshow(mpimg.imread(ROOT / "figures" / fig)); plt.axis("off"); plt.title(fig)
    plt.show()
