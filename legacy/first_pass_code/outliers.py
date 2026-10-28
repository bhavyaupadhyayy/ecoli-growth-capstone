"""Outlier analysis on out-of-fold predictions (experiment holdout, Ran bilinear k=1)."""
import sys
import numpy as np, pandas as pd
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from model import load

DATA, TAG = sys.argv[1], sys.argv[2]
d, X, Y, y = load(DATA, mg1655_only=(TAG == "mg1655"))
oof = pd.read_csv(f"{HERE}/oof_{TAG}.csv")
col = "experiment|Ran bilinear, k=1 (ALS)"
p = oof[col].values
ratio = np.maximum(p, y) / np.minimum(np.clip(p, 1e-3, None), y)

df = pd.DataFrame({
    "row": np.arange(len(y)), "experiment": d["Experiment"], "study": d["GEO.accession"].astype(str),
    "strain": d["Strain"], "medium": d["Medium"], "treatment": d["Treatment..conditions."].astype(str),
    "time": d["Time..min."].astype(str), "gene_perturbed": d["Gene.perturbated"].astype(str),
    "pert_type": d["Type.of.perturbation"].astype(str), "actual": y, "pred": p.round(3), "ratio": ratio.round(2),
})
df["over"] = df.pred > df.actual
df["label_shared_in_study"] = df.groupby(["study", "actual"])["experiment"].transform("nunique") > 1
df["non_exponential"] = ~df.time.str.lower().isin(["exponential", "mid-log phase", "nan", "wt"])
known_types = {"nan", "D", "O", "KO", "deletion", "overexpression", "OE", "K"}
df["suspect_shift"] = df.time.isin(["WT"]) | (~df.pert_type.isin(known_types) & (df.pert_type == df.gene_perturbed))
df["zone"] = np.where(df.actual < 0.3, "low (<0.3)", np.where(df.actual > 0.8, "high (>0.8)", "middle (0.3-0.8)"))
df["outlier"] = df.ratio > 1.5

print("Outlier rate by zone:\n", df.groupby("zone").outlier.agg(["mean", "sum", "size"]).round(2), "\n")
print("Direction of outlier errors by zone (share over-predicted):\n",
      df[df.outlier].groupby("zone").over.mean().round(2), "\n")
for f in ["study", "strain", "medium", "treatment", "time"]:
    t = df.groupby(f).agg(n=("outlier", "size"), outliers=("outlier", "sum"), rate=("outlier", "mean"))
    t = t[t.outliers >= 3].sort_values("outliers", ascending=False).head(8)
    print(f"By {f}:\n", t.round(2), "\n")
for f in ["label_shared_in_study", "non_exponential", "suspect_shift"]:
    print(f"Outlier rate when {f}:", df.groupby(f).outlier.mean().round(3).to_dict(),
          "counts", df[f].value_counts().to_dict())
# within-experiment spread: replicates with same label but predictions disagree
spread = df.groupby("experiment").pred.agg(lambda s: s.max() / max(s.min(), 1e-3))
print("\nExperiments whose replicate predictions differ >1.5x:", int((spread > 1.5).sum()), "of", len(spread))
df.sort_values("ratio", ascending=False).to_csv(f"{HERE}/outliers_{TAG}.csv", index=False)
print("\nTop 15 worst:\n", df.sort_values("ratio", ascending=False).head(15)[
    ["study", "strain", "medium", "treatment", "time", "gene_perturbed", "actual", "pred", "ratio"]].to_string())
