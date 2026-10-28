"""Prepare a subset of Merged_Data_5.csv for Ran's ORIGINAL R/C++ code (Obj1, unmodified), with the same 10 held-out-experiment
folds our ALS model uses. Ran's code holds out one contiguous block of rows per fold, so rows are reordered by fold.
Usage: python ran_sa/original/prepare_folds.py baumstark      -> ran_sa/original/work_baumstark/{data.csv, folds.txt, fold_map.csv}
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; subset = sys.argv[1] if len(sys.argv) > 1 else "baumstark"
src = ROOT / "data" / "Merged_Data_5.csv"; raw = open(src, "rb").read().split(b"\n"); hdr, rows = raw[0], raw[1:590]
d = pd.read_csv(src, low_memory=False); lab = d["GEO.accession"].astype(str)
sel = {"baumstark": lab.str.startswith("Baum"), "gse1121": lab == "GSE1121",
       "mg1655_no_baumstark": (d["Strain"] == "MG1655") & ~lab.str.startswith("Baum")}[subset].values
b = d[sel]; idx = b.index.values; g = b["Experiment"].values; y = b["Growth.rate..1.h."].values
folds = list(GroupKFold(10).split(np.zeros(len(idx)), y, g)); order, trip = [], []
for f, (tr, te) in enumerate(folds):
    s = len(order) + 1; order += list(te); trip.append((f + 1, s, len(order)))
out = HERE / f"work_{subset}"; out.mkdir(exist_ok=True)
open(out / "data.csv", "wb").write(b"\n".join([hdr] + [rows[idx[i]] for i in order]) + b"\n")
pd.DataFrame(dict(row_in_data_csv=np.arange(1, len(order) + 1), orig_row=idx[order], fold=np.repeat(range(1, 11), [len(te) for _, te in folds]), growth=y[order])).to_csv(out / "fold_map.csv", index=False)
open(out / "folds.txt", "w").write(" ".join(f"{a} {s} {t}" for a, s, t in trip))
print(f"{subset}: {len(idx)} samples, 10 folds -> {out}")
