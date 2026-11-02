"""Collect held-out predictions from Ran's original run_report_<fold>.txt files.
Usage: python ran_sa/original/summarize_original.py ran_sa/original/work_baumstark/iter10000000_seed5   (folder that holds run_report_<fold>.txt)"""
import sys, re, json, glob, numpy as np, pandas as pd
from pathlib import Path
base = sys.argv[1]; rows = []; trows = []
for rep in sorted(set(glob.glob(base + "*/run_report_*.txt") + glob.glob(base + "/run_report_*.txt"))):
    txt = open(rep).read(); fold = int(re.search(r"run_report_(\d+)", rep).group(1))
    m = list(re.finditer(r"Test:\n Lab Growth Rates:\n(.*?)Dot Product Prediction of Growth Rate:\n(.*?)(?:\n|$)", txt, re.S))
    if not m: continue
    act = np.array(m[-1].group(1).split(), float); pred = np.array(m[-1].group(2).split(), float)
    rows += [dict(fold=fold, actual=a, predicted=p) for a, p in zip(act, pred)]
    tm = list(re.finditer(r"Training:\nLab Growth Rates:\n(.*?)\nDot Production Prediction of Lab Growth Rates:\n(.*?)\n", txt, re.S))
    if tm: trows += [dict(fold=fold, actual=float(a), predicted=float(p)) for a, p in zip(tm[-1].group(1).split(), tm[-1].group(2).split())]
t = pd.DataFrame(rows)
# Note: Ran's code lists a fold's test samples in its own order, so we keep his (actual, predicted) pairs as they are.
if t.empty: print("no finished folds yet"); sys.exit()
p, y = t.predicted.values, t.actual.values; ok = p > 0
out = np.where(ok, np.maximum(p, y) / np.where(ok, np.minimum(p, y), 1), np.inf) > 1.5
tt = pd.DataFrame(trows); train_r = round(float(np.corrcoef(tt.actual, tt.predicted)[0, 1]), 3) if len(tt) else None
res = dict(train_r=train_r, folds_done=int(t.fold.nunique()), n=int(len(t)), r=round(float(np.corrcoef(y, p)[0, 1]), 3), outliers=int(out.sum()), negative=int((~ok).sum()),
           pred_min=round(float(p.min()), 3), pred_max=round(float(p.max()), 3))
print(json.dumps(res, indent=1)); t.to_csv(base + "_test_predictions.csv", index=False); json.dump(res, open(base + "_summary.json", "w"), indent=1)
