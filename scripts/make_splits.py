"""Make the team's standard train/test split folders (rules and loader in src/splits.py).

Writes, for the chosen subset:
  results/splits/<subset>_assignments.csv   which experiment is in which group / side (no expression data; committed)
  data/splits/<subset>/<scheme>/foldNN/      per-split CSVs (gitignored, like all of data/):
      X_train.csv.gz  X_test.csv.gz    genes, scaled with the training part only   (raw/ subfolder: Ran's raw inputs)
      Y_train.csv     Y_test.csv       strain/medium/treatment one-hots
      y_train.csv     y_test.csv       growth rate, plus row / Experiment / lab
Also checks that group10 matches the groups used by ran_sa/run_ran_sa.py and every earlier result.

Usage: python scripts/make_splits.py [--subset baumstark] [--no-raw] [--assignments-only]   (about 1 minute for Baumstark)
Most people don't need the folders: in Python, `from splits import load_data, get_split` gives the same splits directly.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splits import SCHEMES, SUBSETS, get_split, load_data, split_indices  # noqa: E402


def write_assignments(data):
    info = data.info[["row", "Experiment", "GEO.accession"]].copy()
    for scheme in SCHEMES:
        col = np.full(len(info), -1)
        for k, (_, te) in enumerate(split_indices(data, scheme)):
            col[te] = k
        info[scheme] = col if scheme == "group10" else np.where(col == 0, "test", "train")
    out = ROOT / "results" / "splits" / f"{data.subset}_assignments.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    info.to_csv(out, index=False)
    return out


def write_folders(data, raw_too=True):
    base = ROOT / "data" / "splits" / data.subset
    for scheme in SCHEMES:
        for k in range(len(split_indices(data, scheme))):
            for raw in ([False, True] if raw_too else [False]):
                s = get_split(data, scheme, k, raw=raw)
                f = base / scheme / f"fold{k:02d}" / ("raw" if raw else "")
                f.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(s.X_train, columns=s.genes).to_csv(f / "X_train.csv.gz", index=False)
                pd.DataFrame(s.X_test, columns=s.genes).to_csv(f / "X_test.csv.gz", index=False)
                if raw:
                    continue
                pd.DataFrame(s.Y_train, columns=data.conditions).to_csv(f / "Y_train.csv", index=False)
                pd.DataFrame(s.Y_test, columns=data.conditions).to_csv(f / "Y_test.csv", index=False)
                data.info.iloc[s.train].to_csv(f / "y_train.csv", index=False)
                data.info.iloc[s.test].to_csv(f / "y_test.csv", index=False)
    return base


def check_splits(data):
    """group10 = the GroupKFold(10) call in ran_sa/run_ran_sa.py on the same rows; no experiment on both sides."""
    exp = data.info["Experiment"].values
    theirs = list(GroupKFold(10).split(data.X, data.y, exp))
    same = all(np.array_equal(a[1], b[1]) for a, b in zip(split_indices(data, "group10"), theirs))
    no_leak = all(not set(exp[tr]) & set(exp[te]) for scheme in SCHEMES for tr, te in split_indices(data, scheme))
    return same, no_leak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="baumstark", choices=SUBSETS)
    ap.add_argument("--no-raw", action="store_true", help="skip the raw/ (unscaled) copies")
    ap.add_argument("--assignments-only", action="store_true", help="only write results/splits/<subset>_assignments.csv")
    a = ap.parse_args()
    data = load_data(a.subset)
    same, no_leak = check_splits(data)
    print(f"{a.subset}: {len(data.y)} samples, {data.info.Experiment.nunique()} experiments, {len(data.genes)} genes")
    print(f"group10 matches run_ran_sa.py groups: {same}; no experiment on both sides of any split: {no_leak}")
    for scheme in SCHEMES:
        sizes = [(len(tr), len(te)) for tr, te in split_indices(data, scheme)]
        print(f"  {scheme}: {len(sizes)} split(s), train/test sizes {sorted(set(sizes))}")
    print("wrote", write_assignments(data).relative_to(ROOT))
    if not a.assignments_only:
        print("wrote", write_folders(data, raw_too=not a.no_raw).relative_to(ROOT))


if __name__ == "__main__":
    main()
