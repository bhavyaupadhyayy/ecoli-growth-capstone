"""Standard train/test splits for the team: every model is tested on exactly the same experiments.

Rules (agreed 11/4):
  * Split by experiment: all 3 repeats of a strain stay on the same side (splitting by sample leaks near-copies).
  * Anything learned from data (gene scaling, missing-value fill, gene selection) uses the training part only.
  * Two schemes:
      group10  the same 10 groups as every result in our decks (GroupKFold(10) over experiments)  -> final numbers
      split80  one fixed 80/20 split (GroupShuffleSplit, seed 0; = split #1 of scripts/split_80_20.py) -> quick tests
  * raw=True gives Ran's inputs (raw expression, no scaling), for his annealing code.

Usage:
    from splits import load_data, get_split, top_genes
    data = load_data("baumstark")
    s = get_split(data, "group10", fold=3)          # or get_split(data, "split80")
    s.X_train, s.X_test, s.Y_train, s.Y_test, s.y_train, s.y_test, s.genes
    keep = top_genes(s, 50)                          # picked on the training part only
    s50 = get_split(data, "group10", fold=3, genes=keep)

Missing values: the 4,189 gene columns have none in Merged_Data_5.csv; if any appear they are filled with the
training mean. Blanks in the 60 strain/medium/treatment columns mean "not this condition" and become 0.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Merged_Data_5.csv"
SUBSETS = ("baumstark", "mg1655", "mg1655_no_baumstark", "all")
SCHEMES = ("group10", "split80")
N_GROUPS, TEST_SIZE, SEED = 10, 0.2, 0


@dataclass
class Data:
    subset: str
    info: pd.DataFrame      # row, Experiment, GEO.accession, Strain, growth (one row per sample)
    X: np.ndarray           # samples x genes, raw expression
    Y: np.ndarray           # samples x conditions, one-hot (blank -> 0)
    y: np.ndarray           # growth rate (1/h)
    genes: list
    conditions: list


@dataclass
class Split:
    scheme: str
    fold: int
    train: np.ndarray       # row indices into Data
    test: np.ndarray
    X_train: np.ndarray
    X_test: np.ndarray
    Y_train: np.ndarray
    Y_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    genes: list
    raw: bool


def _block(d, start, end):
    cols = list(d.columns)
    return d.iloc[:, cols.index(start) + 1:cols.index(end)].apply(pd.to_numeric, errors="coerce")


def load_data(subset="baumstark", path=DATA):
    """Rows in file order, the same order (and so the same groups) as run_ran_sa.py and our ALS scripts."""
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}")
    d = pd.read_csv(path, low_memory=False)
    lab, strain = d["GEO.accession"].astype(str), d["Strain"].astype(str)
    keep = {"baumstark": lab.str.startswith("Baum"),
            "mg1655": strain == "MG1655",
            "mg1655_no_baumstark": (strain == "MG1655") & ~lab.str.startswith("Baum"),
            "all": pd.Series(True, index=d.index)}[subset]
    d = d[keep.values].reset_index(drop=True)
    G = _block(d, "Gene_Start", "Gene_End")
    C = pd.concat([_block(d, "Strain_Start", "Strain_End"), _block(d, "Medium_Start", "Medium_End"),
                   _block(d, "Treatment_Start", "Treatment_End")], axis=1).fillna(0)
    info = pd.DataFrame({"row": np.arange(len(d)), "Experiment": d["Experiment"].values,
                         "GEO.accession": lab[keep.values].values, "Strain": strain[keep.values].values,
                         "growth": d["Growth.rate..1.h."].astype(float).values})
    return Data(subset, info, G.values, C.values, info["growth"].values, list(G.columns), list(C.columns))


def split_indices(data, scheme):
    """List of (train_rows, test_rows). group10 has 10 entries, split80 has 1."""
    groups = data.info["Experiment"].values
    if scheme == "group10":
        return list(GroupKFold(N_GROUPS).split(data.X, data.y, groups))
    if scheme == "split80":
        return [next(GroupShuffleSplit(1, test_size=TEST_SIZE, random_state=SEED).split(data.X, data.y, groups))]
    raise ValueError(f"scheme must be one of {SCHEMES}")


def get_split(data, scheme="group10", fold=0, raw=False, genes=None):
    """One train/test split. Scaling and missing-value fill are fit on the training rows only."""
    tr, te = split_indices(data, scheme)[fold]
    cols = np.arange(len(data.genes)) if genes is None else np.array([data.genes.index(g) for g in genes])
    Xtr, Xte = data.X[np.ix_(tr, cols)].astype(float), data.X[np.ix_(te, cols)].astype(float)
    if raw:  # Ran's inputs: missing -> 0, no scaling
        Xtr, Xte = np.nan_to_num(Xtr), np.nan_to_num(Xte)
    else:    # fill with the training mean, then standardize with training mean / sd
        fill = np.nan_to_num(np.nanmean(Xtr, axis=0)) if np.isnan(Xtr).any() else Xtr.mean(0)
        Xtr, Xte = np.where(np.isnan(Xtr), fill, Xtr), np.where(np.isnan(Xte), fill, Xte)
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    return Split(scheme, fold, tr, te, Xtr, Xte, data.Y[tr], data.Y[te], data.y[tr], data.y[te],
                 [data.genes[i] for i in cols], raw)


def top_genes(split, n=50):
    """The n genes most correlated (absolute) with log growth, using the training part of this split only."""
    X, t = split.X_train, np.log(split.y_train)
    Xc, tc = X - X.mean(0), t - t.mean()
    denom = np.sqrt((Xc ** 2).sum(0) * (tc ** 2).sum()) + 1e-12
    corr = np.abs(Xc.T @ tc) / denom
    return [split.genes[i] for i in np.argsort(-corr)[:n]]
