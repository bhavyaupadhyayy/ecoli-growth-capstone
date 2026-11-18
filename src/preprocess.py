"""Standard train/test splits for the team: every model is tested on exactly the same experiments.

Rules (agreed 11/4):
  * Split by experiment: all 3 repeats of a strain stay on the same side (splitting by sample leaks near-copies).
  * Anything learned from data (gene scaling, missing-value fill, gene selection) uses the training part only.
  * Two schemes:
      group10  the same 10 groups as every result in our decks (GroupKFold(10) over experiments)  -> final numbers
      split80  one fixed 80/20 split (GroupShuffleSplit, seed 0; = split #1 of scripts/split_80_20.py) -> quick tests
  * To get  Ran's inputs (raw expression, no scaling), for his annealing code:
        * subset="unprocessed", zero_fill_genes=True, standardize_gr=False 
    
Preprocessing involves:
- renaming metadata and target columns
    - GEO.accession -> lab
    - Growth.rate..1.h. -> growth_rate
    - make the following cols lowercase: Strain, Experiment
- optional selecting a subset of the top N genes for use (based on untouched training statistics)
- optional scaling & standardizing gene features (based only on training statistics)
- optional standardizing growth rate (based only on training statistics)
- creating a train/test split based on experiment
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split

# Type Definitions
GeneMethod = Literal["correlation", "lasso"]
Subset = Literal[
     # no preprocessing (standardization & scaling)
    "unprocessed",
    # preprocessed (standardized and scaled based on training split)
    "all",
    "baumstark",
    "no_baumstark",
    "mg1655",
    "mg1655_no_baumstark"
]
SplitScheme = Literal["group10", "split80"]

# Global Variables
SUBSETS = get_args(Subset)
SCHEMES = get_args(SplitScheme)
GENE_METHODS = get_args(GeneMethod)
N_GROUPS = 10
TEST_SIZE = 0.2
SEED = 0

@dataclass
class Data:
    subset: str
    info: pd.DataFrame      # row, experiment, lab, strain, growth_rate (one row per sample)
    X_gene: np.ndarray      # samples x genes, raw expression
    X_env: np.ndarray       # samples x conditions, one-hot (blank -> 0)
    y: np.ndarray           # growth rate (1/h)
    genes: list             # gene columns
    conditions: list        # environment columns

@dataclass
class Split:
    split_scheme: str
    fold: int
    train: np.ndarray       # row indices into Data
    test: np.ndarray        # row indices into Data
    X_gene_tr: np.ndarray
    X_gene_te: np.ndarray
    X_env_tr: np.ndarray
    X_env_te: np.ndarray
    y_tr: np.ndarray
    y_te: np.ndarray
    y_tr_og: np.ndarray     # unstandardized versions (for gene selection + evaluation)
    y_te_og: np.ndarray     # unstandardized versions (for gene selection + evaluation)
    genes: list
    preprocessing_info: dict

def _find_dir_recursive(name: str, start: Path | None = None) -> Path | None:
    current = (start or Path.cwd()).resolve()
    for directory in (current, *current.parents):
        candidate = directory / name
        if candidate.is_dir():
            return candidate
    return None

# base data/ directory
data_dir = _find_dir_recursive("data")
if data_dir is None:
    raise RuntimeError("Unable to find data/ directory")
DATA_DIR:Path = data_dir


def load_data(subset:Subset, og_csv_path=f"{DATA_DIR}/Merged_Data_5.csv",
              drop_constant_cols:bool = True, print_msgs:bool = True) -> Data:
    """Load the original dataset and extract raw gene, environment, and target data."""
    _validate_subset(subset)
    if not Path(og_csv_path).exists():
        raise RuntimeError(f"Could not find original dataset: {og_csv_path}")
    df = pd.read_csv(og_csv_path, low_memory=False)
    # Standardize metadata & Target column names
    rename_dict = {
        "GEO.accession": "lab",
        "Growth.rate..1.h.": "growth_rate",
        "Strain": "strain",
        "Experiment": "experiment",
    }
    df = df.rename(columns=rename_dict)

    cols = list(df.columns)
    def get_feature_columns(start, end):
        start_index = cols.index(start)
        end_index = cols.index(end)
        return cols[start_index + 1:end_index]
    gene_columns = get_feature_columns("Gene_Start", "Gene_End")
    env_columns = (
        get_feature_columns("Strain_Start", "Strain_End")
        + get_feature_columns("Medium_Start", "Medium_End")
        + get_feature_columns("Treatment_Start", "Treatment_End")
    )

    # drop columns with no predictive information across entire dataset (not subset)
    drop_env_cols = {}
    drop_gene_cols = {}
    for env_col in env_columns:
        if df[env_col].nunique() == 1:
            drop_env_cols[env_col] = df[env_col].iloc[0]
    if drop_env_cols and print_msgs:
        print("Dropping Useless Environment columns:")
        for col, val in drop_env_cols.items():
            print(f"\t{col}: all {val}")
    for gene_col in gene_columns:
        if df[gene_col].nunique() == 1:
            drop_gene_cols[gene_col] = df[gene_col].iloc[0]
    if drop_gene_cols and print_msgs:
        print("Dropping Useless Environment columns:")
        for col, val in drop_gene_cols.items():
            print(f"\t{col}: all {val}")
    drop_cols = list(drop_gene_cols.keys()) + list(drop_env_cols.keys())
    for key in drop_cols:
        if (key not in df.columns) and print_msgs:
            print(key, "not in columns")
    df = df.drop(columns=drop_cols)
    # update gene and env columns
    gene_columns = [col for col in gene_columns if col not in drop_gene_cols]
    env_columns = [col for col in env_columns if col not in drop_env_cols]

    # Get the subset
    lab = df["lab"].astype(str)
    strain = df["strain"].astype(str)
    keep = {
        "all": pd.Series(True, index=df.index),
        "baumstark": lab.str.startswith("Baum"),
        "no_baumstark": ~lab.str.startswith("Baum"),
        "mg1655": strain == "MG1655",
        "mg1655_no_baumstark": (strain == "MG1655") & ~lab.str.startswith("Baum"),
    }[subset]
    df = df[keep.values].reset_index(drop=True)
    if len(df) < 2:
        raise ValueError("At least two samples are required after subset filtering.")

    # Build X_gene, X_env, y
    X_gene = df[gene_columns].apply(pd.to_numeric, errors="coerce")
    X_env = df[env_columns].apply(pd.to_numeric, errors="coerce").fillna(0)
    y = pd.to_numeric(df["growth_rate"], errors="coerce")

    # Assemble Data object
    info_columns = ["experiment", "lab", "strain", "growth_rate"]
    loaded_data = Data(
        subset=subset,
        info=df[info_columns].copy(),
        X_gene=X_gene.to_numpy(dtype=float),
        X_env=X_env.to_numpy(dtype=float),
        y=y.to_numpy(dtype=float),
        genes=gene_columns,
        conditions=env_columns
    )
    return loaded_data


def split_and_preprocess(
    data: Data,
    split_scheme: SplitScheme = "group10",
    fold: int = 0,
    top_genes: int | None = None,
    zero_fill_genes: bool = False,
    standardize_gr: bool = True,
    gene_method: GeneMethod = "correlation",
    lasso_inner_folds: int = 5,
) -> Split:
    """Create a train/test split and preprocess using training-set statistics only.
    if top_genes is an int, uses only the top N genes, picked on the training rows only:
      gene_method="correlation" (default): largest |correlation| with log growth.
      gene_method="lasso": nonzero LassoCV coefficients (inner GroupKFold by experiment), capped at N;
          can return fewer than N genes. See _top_genes.
    """
    _validate_scheme(split_scheme)
    if data.subset == "unprocessed":
        if standardize_gr:
            print("Warning: data.subset=='unprocessed' but standardize_gr=True",
                  "-> setting standardize_gr=False")
            standardize_gr = False
        if not zero_fill_genes:
            print("Warning: data.subset=='unprocessed' but zero_fill_genes=False",
                  "-> setting zero_fill_genes=True")
            zero_fill_genes=True

    # Split by experiment to prevent data leakage.
    groups = data.info["experiment"].astype(str).to_numpy()
    splits = _split_indices(data, split_scheme, groups)

    if split_scheme == "group10":
        if not 0 <= fold < N_GROUPS:
            raise ValueError(f"fold must be between 0 and {N_GROUPS - 1} for group10.")
    elif fold != 0:
        raise ValueError("fold must be 0 for split80.")
    if not 0 <= fold < len(splits):
        raise ValueError(f"fold {fold} is not available for split_scheme={split_scheme}.")

    train_indices, test_indices = splits[fold]
    # Preserve unstandardized growth rates for gene selection and evaluation.
    X_gene, X_env, y = data.X_gene.copy(), data.X_env.copy(), data.y.copy()
    y_unstandardized = data.y.copy()

    # Fill missing gene values using the training mean, or zero if requested.
    if zero_fill_genes:
        X_gene = np.nan_to_num(X_gene, nan=0.0)
    else:
        training_genes = X_gene[train_indices]
        gene_fill = np.nan_to_num(np.nanmean(training_genes, axis=0))
        X_gene = np.where(np.isnan(X_gene), gene_fill, X_gene)

    # Filter top genes (done before standardization/scaling)
    genes = data.genes
    selection_info = None
    if top_genes is not None:
        assert top_genes > 0, f"top_genes ({top_genes}) must be greater than 0 or None."
        if top_genes < len(genes):
            X_gene_tr_og = X_gene[train_indices]
            y_tr_og = y[train_indices]
            genes, selection_info = _select_genes(
                X_gene_tr_og, y_tr_og, genes, top_genes, method=gene_method,
                groups=groups[train_indices], inner_folds=lasso_inner_folds,
            )
            # keep only top genes in X_gene
            gene_indices = [data.genes.index(gene) for gene in genes]
            X_gene = X_gene[:, gene_indices]
        else:
            print(
                f"Warning: top_genes ({top_genes}) > len(genes) ({len(genes)}).",
                "Using top_genes = None instead (no reducing of genes)."
            )
            top_genes = None
        
    # Store preprocessing statistics.
    preprocessing_info = {
        "subset": data.subset,
        "split_scheme": split_scheme,
        "fold": fold,
        "test_size": TEST_SIZE if split_scheme == "split80" else None,
        "seed": SEED,
        "zero_fill_genes": zero_fill_genes,
        "standardize_gr": standardize_gr,
        "gene_feature_columns": genes,
        "env_feature_columns": data.conditions,
        "top_genes": top_genes,
        "gene_selection": selection_info,   # None when no gene picking; else method and, for lasso, alpha/survivors/fallback
        "target_column": "growth_rate",
        "gene_mean": None,
        "gene_std": None,
        "gene_scale": None,
        "target_mean": None,
        "target_std": None,
    }

    # Standardize and scale genes using training statistics only.
    if data.subset != "unprocessed":
        training_genes = X_gene[train_indices]
        gene_mean = training_genes.mean(axis=0)
        gene_std = training_genes.std(axis=0)
        gene_std[gene_std < 1e-8] = 1.0
        gene_scale = np.sqrt(X_gene.shape[1])
        X_gene = (X_gene - gene_mean) / gene_std / gene_scale

        preprocessing_info.update({
            "gene_mean": gene_mean.tolist(),
            "gene_std": gene_std.tolist(),
            "gene_scale": float(gene_scale),
        })

    # Standardize growth rate only when requested.
    if standardize_gr:
        target_mean = y[train_indices].mean()
        target_std = y[train_indices].std()
        if target_std < 1e-8:
            target_std = 1.0
        y = (y - target_mean) / target_std

        preprocessing_info.update({
            "target_mean": float(target_mean),
            "target_std": float(target_std),
        })

    split = Split(
        split_scheme=split_scheme,
        fold=fold,
        train=train_indices,
        test=test_indices,
        X_gene_tr=X_gene[train_indices],
        X_gene_te=X_gene[test_indices],
        X_env_tr=X_env[train_indices],
        X_env_te=X_env[test_indices],
        y_tr=y[train_indices],
        y_te=y[test_indices],
        y_tr_og=y_unstandardized[train_indices],
        y_te_og=y_unstandardized[test_indices],
        genes=genes,
        preprocessing_info=preprocessing_info
    )
    return split


def _split_indices(data: Data, split_scheme: SplitScheme, groups: np.ndarray) -> list:
    """Return the train/test row indices for each split."""
    _validate_scheme(split_scheme)
    if split_scheme == "group10":
        num_experiments = len(np.unique(groups))
        if num_experiments < N_GROUPS:
            raise ValueError(f"group10 requires at least {N_GROUPS} experiments; found {num_experiments}.")
        return list(GroupKFold(N_GROUPS).split(data.X_gene, data.y, groups))

    if split_scheme == "split80":
        if len(np.unique(groups)) > 1:
            return [next(GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
                         .split(data.X_gene, data.y, groups))]
        print(f"Only one experiment: {groups[0]}. Using a normal sample-level split.")
        return [train_test_split(np.arange(len(data.y)), test_size=TEST_SIZE, random_state=SEED)]

    raise ValueError(f"split_scheme must be one of {get_args(SplitScheme)}")


def _top_genes(
    X_gene_tr_og: np.ndarray,
    y_tr_og: np.ndarray,
    genes: list,
    n: int = 50,
    method: GeneMethod = "correlation",
    groups: np.ndarray | None = None,
    inner_folds: int = 5,
) -> list:
    """Select up to n genes using training samples only (this is called inside each fold).
    NOTE: X and y should not be scaled or standardized, and must be the TRAINING rows only.

    method="correlation" (default): the n genes with the largest |correlation| with log growth.
    method="lasso": LassoCV on log growth with genes standardized on the training rows and an inner
        GroupKFold over `groups` (the Experiment of each training row, required). Keeps genes with a
        nonzero coefficient; if more than n survive, the n with the largest |coefficient|; if fewer,
        only those that survive (so fewer than n genes can come back).
    """
    return _select_genes(X_gene_tr_og, y_tr_og, genes, n, method, groups, inner_folds)[0]


def _select_genes(X_gene_tr_og, y_tr_og, genes, n, method="correlation", groups=None, inner_folds=5):
    """Same as _top_genes but also returns an info dict (how many genes lasso kept, whether it fell back)."""
    if method not in GENE_METHODS:
        raise ValueError(f"method must be one of {GENE_METHODS}, but was '{method}'.")
    if method == "correlation":
        return _correlation_genes(X_gene_tr_og, y_tr_og, genes, n), {"method": method}
    return _lasso_genes(X_gene_tr_og, y_tr_og, genes, n, groups, inner_folds)


def _correlation_genes(X, y, genes, n):
    t = np.log(y)
    X_centered, t_centered = X - X.mean(0), t - t.mean()
    denominator = np.sqrt((X_centered ** 2).sum(0) * (t_centered ** 2).sum()) + 1e-12
    correlation = np.abs(X_centered.T @ t_centered) / denominator
    return [genes[i] for i in np.argsort(-correlation)[:n]]


def _lasso_genes(X, y, genes, n, groups, inner_folds):
    if groups is None:
        raise ValueError("method='lasso' needs `groups` (the Experiment of each training row) for the inner CV.")
    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise ValueError("method='lasso' needs at least 2 distinct groups in the training rows.")
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Z = (X - mu) / sd
    t = np.log(y)
    inner = list(GroupKFold(min(inner_folds, n_groups)).split(Z, t, groups))
    model = LassoCV(cv=inner, max_iter=5000, random_state=SEED).fit(Z, t)
    coef = np.abs(model.coef_)
    survivors = np.flatnonzero(coef > 0)
    info = {"method": "lasso", "alpha": float(model.alpha_), "n_survivors": int(len(survivors)), "fallback": False}
    if len(survivors) == 0:
        # Lasso picked a penalty so large that every gene is zero (no signal found). Return the correlation
        # picks instead so downstream code still gets genes, and flag it so results can report it.
        print("Warning: lasso kept 0 genes in this training set -> falling back to correlation picks.")
        info["fallback"] = True
        return _correlation_genes(X, y, genes, n), info
    keep = survivors[np.argsort(-coef[survivors])][:n]
    return [genes[i] for i in keep], info

def _validate_scheme(split_scheme: SplitScheme):
    err_msg = f"scheme ({split_scheme}) must be one of the following: {SCHEMES}"
    assert split_scheme in SCHEMES, err_msg

def _validate_subset(subset:Subset):
    err_msg = f"subset ({subset}) must be one of {SUBSETS}"
    assert subset in SUBSETS, err_msg
