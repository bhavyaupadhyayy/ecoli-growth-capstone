"""
Exploratory data analysis for the merged E. coli expression/growth-rate CSV.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# Set default font sizes globally
plt.rcParams["axes.titlesize"] = 18
plt.rcParams["figure.titlesize"] = 24
plt.rcParams["font.size"] = 12


GROWTH_CANDIDATES = ["Growth.rate..1.h.", "Growth_rate", "growth_rate", "growth"]
# To see author instead of lab, move "Author" to the start position in this list.
LAB_CANDIDATES = ["GEO.accession", "Author"]
STRAIN_CANDIDATES = ["Strain", "strain"]
META_PREFIXES = (
    "Strain_", "Medium_", "Treatment_",
)
META_EXACT = {
    "X", "X.1", "X.2", "Experiment",
    "ï..Column.array..EcoMAC.", "CEL.file.name", "GEO.accession",
    "Author", "Lab", "Laboratory", "Date", "Strain",
    "Medium", "Treatment..value.", "Treatment..conditions.",
    "Time..min.", "Gene.perturbated", "Type.of.perturbation",
    "Replicate", "Predicted.arrays.by.EBA",
    "Environmental.perturbations", "Genetic.perturbations",
    "Arrays.in.WT.condition", "Growth.rate..1.h.", "Flag.growth",
    "Gene_Start", "Gene_End", "Strain_Start", "Strain_End",
    "Medium_Start", "Medium_End", "Treatment_Start", "Treatment_End",
}


def first_existing(columns, candidates):
    return next((c for c in candidates if c in columns), None)


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")[:100]


def save_table(df, path):
    df.to_csv(path, index=True if df.index.name else False)

def lab_name(text):
    text = str(text)
    if "et al" in text:
        stop = text.find("et al")
        return text[:stop]
    if len(text) > 20:
        return text[:20]
    return text

def numeric_gene_columns(df):
    """Prefer the explicit Gene_Start/Gene_End boundary markers."""
    cols = list(df.columns)
    if "Gene_Start" in cols and "Gene_End" in cols:
        start, end = cols.index("Gene_Start"), cols.index("Gene_End")
        between = cols[start + 1:end]
        return [
            c for c in between
            if pd.api.types.is_numeric_dtype(df[c]) or
            pd.to_numeric(df[c], errors="coerce").notna().any()
        ]
    # Fallback: numeric columns that do not look like metadata/one-hot fields.
    excluded = set(META_EXACT)
    excluded.update(c for c in cols if c.startswith(META_PREFIXES))
    result = []
    for c in cols:
        if c in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            result.append(c)
    return result


def numeric_summary(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {"count": 0, "mean": np.nan, "std": np.nan, "min": np.nan,
                "q1": np.nan, "median": np.nan, "q3": np.nan, "max": np.nan}
    return {
        "count": int(s.size), "mean": s.mean(), "std": s.std(),
        "min": s.min(), "q1": s.quantile(.25), "median": s.median(),
        "q3": s.quantile(.75), "max": s.max(),
    }


def plot_box_by_group(df, group_col, value_col, output, title, top_n=30):
    if not group_col or group_col not in df or value_col not in df:
        return
    temp = df[[group_col, value_col]].copy()
    temp[value_col] = pd.to_numeric(temp[value_col], errors="coerce")
    temp = temp.dropna()
    if temp.empty:
        return
    order = temp[group_col].astype(str).value_counts().head(top_n).index.tolist()
    temp[group_col] = temp[group_col].astype(str)
    temp = temp[temp[group_col].isin(order)]
    data = [temp.loc[temp[group_col] == g, value_col].values for g in order]
    fig_w = max(10, min(20, 0.45 * len(order)))
    fig, ax = plt.subplots(figsize=(fig_w, 6))
    ax.boxplot(data, label=order, showfliers=True)
    ax.set_title(title)
    ax.set_xlabel(group_col)
    ax.set_ylabel(value_col)
    ax.tick_params(axis="x", rotation=70)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default="../data/Merged_Data_5.csv",
                        help="Input CSV path (default: Merged_Data_5.csv)")
    parser.add_argument("--outdir", default="./output",
                        help="Directory for reports, tables, and plots")
    parser.add_argument("--top-genes", type=int, default=30,
                        help="Number of top genes to show in correlation tables/plots")
    args = parser.parse_args()

    input_path = Path(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")

    # Read as-is first; preserve empty cells as missing.
    df = pd.read_csv(input_path, low_memory=False)
    df = df.drop(columns=['Unnamed: 0'])
    n_rows, n_cols = df.shape
    growth_col = first_existing(df.columns, GROWTH_CANDIDATES)
    lab_col = first_existing(df.columns, LAB_CANDIDATES)
    strain_col = first_existing(df.columns, STRAIN_CANDIDATES)
    if not growth_col:
        raise SystemExit(f"Could not find a growth-rate column. Tried: {GROWTH_CANDIDATES}")

    df[growth_col] = pd.to_numeric(df[growth_col], errors="coerce")
    genes = numeric_gene_columns(df)
    # Keep only columns that have at least one usable numeric value.
    gene_frame = df[genes].apply(pd.to_numeric, errors="coerce")
    genes = [c for c in genes if gene_frame[c].notna().any()]
    gene_frame = gene_frame[genes]

    lines = []
    def log(msg=""):
        lines.append(str(msg))
        print(msg)

    log("E. coli merged dataset: exploratory data analysis")
    log("=" * 58)
    log(f"Input: {input_path.resolve()}")
    log(f"Shape: {n_rows:,} rows x {n_cols:,} columns")
    log(f"Lab/author column: {lab_col}")
    log(f"Strain column: {strain_col}")
    log(f"Growth-rate column: {growth_col}")
    log(f"Gene columns detected between Gene_Start and Gene_End: {len(genes):,}")
    log()

    # Overall data quality and metadata profile.
    profile = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "non_missing": df.notna().sum(),
        "missing": df.isna().sum(),
        "missing_pct": (100 * df.isna().mean()).round(2),
        "n_unique_including_missing": df.nunique(dropna=False),
    })
    profile.to_csv(outdir / "column_profile.csv")
    log("DATA QUALITY")
    log(f"Exact duplicate rows: {int(df.duplicated().sum())}")
    log(f"Rows with duplicate CEL.file.name (if present): "
        f"{int(df['CEL.file.name'].duplicated().sum()) if 'CEL.file.name' in df else 'N/A'}")
    log(f"Columns with >50% missing: {int((profile['missing_pct'] > 50).sum())}")
    log(f"Constant columns (including all-missing): "
        f"{int((profile['n_unique_including_missing'] <= 1).sum())}")
    log("Highest-missing columns:")
    log(profile.sort_values("missing_pct", ascending=False).head(15).to_string())
    log()

    # Growth rate range and outliers.
    growth = df[growth_col].dropna()
    gs = numeric_summary(growth)
    pd.DataFrame([gs]).to_csv(outdir / "growth_rate_summary.csv", index=False)
    log("GROWTH RATE")
    log(f"Non-missing values: {len(growth)}; missing: {int(df[growth_col].isna().sum())}")
    log(f"Range: {gs['min']} to {gs['max']} h^-1")
    log(f"Mean={gs['mean']:.5g}; median={gs['median']:.5g}; SD={gs['std']:.5g}")
    if len(growth):
        q1, q3 = growth.quantile(.25), growth.quantile(.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_mask = df[growth_col].notna() & ((df[growth_col] < lo) | (df[growth_col] > hi))
        outliers = df.loc[outlier_mask].copy()
        outliers.to_csv(outdir / "growth_rate_iqr_outliers.csv", index=False)
        log(f"IQR outlier fences: [{lo:.5g}, {hi:.5g}]")
        log(f"IQR outlier rows: {int(outlier_mask.sum())}")
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(growth, bins=30, edgecolor="black")
        ax.set_title("Growth-rate distribution")
        ax.set_xlabel(growth_col)
        ax.set_ylabel("Rows")
        fig.tight_layout()
        fig.savefig(outdir / "growth_rate_histogram.png", dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.boxplot(growth, vert=False, showfliers=True)
        ax.set_title("Growth-rate outliers (1.5 × IQR rule)")
        ax.set_xlabel(growth_col)
        fig.tight_layout()
        fig.savefig(outdir / "growth_rate_boxplot.png", dpi=160)
        plt.close(fig)
    log()

    # Lab and strain distributions; duplicates across labs.
    if lab_col:
        lab_summary = df.groupby(lab_col, dropna=False)[growth_col].agg(
            n="count", mean="mean", median="median", std="std", min="min", max="max"
        ).sort_values("n", ascending=False)

        lab_summary.to_csv(outdir / "growth_by_lab.csv")
        log("GROWTH BY LAB/AUTHOR")
        log(lab_summary.to_string())

        # Order labs by sample count; preserve missing lab values as a category.
        plot_df = df[[lab_col, growth_col]].copy()
        plot_df[lab_col] = plot_df[lab_col].fillna("(Missing lab)").astype(str)
        lab_order = [
            "(Missing lab)" if pd.isna(lab) else str(lab)
            for lab in lab_summary.index
        ]

        groups = [
            plot_df.loc[plot_df[lab_col] == lab, growth_col].dropna().values
            for lab in lab_order
        ]

        fig_width = max(12, len(lab_order) * 0.65)
        fig, ax = plt.subplots(figsize=(fig_width, 6))

        # Draw violins only for groups with at least two distinct values.
        violin_positions = [
            i + 1 for i, values in enumerate(groups)
            if len(values) >= 2 and np.unique(values).size >= 2
        ]
        violin_data = [
            values for values in groups
            if len(values) >= 2 and np.unique(values).size >= 2
        ]

        if violin_data:
            parts = ax.violinplot(
                violin_data,
                positions=violin_positions,
                showmedians=True,
                showextrema=True,
            )
            for body in parts["bodies"]:
                body.set_alpha(0.7)

        # Show every observation as a point, including groups with constant values.
        for i, values in enumerate(groups, start=1):
            if len(values):
                jitter = np.random.default_rng(42 + i).uniform(-0.08, 0.08, len(values))
                ax.scatter(
                    i + jitter, values,
                    s=12, alpha=0.45, color="black", zorder=3
                )

        ax.set_xticks(range(1, len(lab_order) + 1))
        ax.set_xticklabels([lab_name(lab) for lab in lab_order])
        ax.set_title("Growth-rate distributions by lab/author")
        ax.set_xlabel("Lab / Author")
        ax.set_ylabel("Growth rate (h⁻¹)")
        ax.tick_params(axis="x", labelrotation=60)
        plt.setp(ax.get_xticklabels(), ha="right")

        fig.tight_layout()
        fig.savefig(outdir / "growth_by_lab_violinplot.png", dpi=200)
        plt.close(fig)

        # Keep the original boxplot as a separate output.
        fig, ax = plt.subplots(figsize=(fig_width, 6))
        ax.boxplot(groups, tick_labels=[lab_name(lab) for lab in lab_order])
        ax.set_title("Growth rates by lab/author")
        ax.set_xlabel("Lab / Author")
        ax.set_ylabel("Growth rate (h⁻¹)")
        ax.tick_params(axis="x", labelrotation=60)
        plt.setp(ax.get_xticklabels(), ha="right")
        fig.tight_layout()
        fig.savefig(outdir / "growth_by_lab_boxplot.png", dpi=200)
        plt.close(fig)

    else:
        log("No lab/author column found; skipping lab-level summaries.")


    if strain_col:
                # Plot growth rates by strain with strain names on the x-axis.
        plot_df = df[[strain_col, growth_col]].copy()
        plot_df[strain_col] = (
            plot_df[strain_col].fillna("(Missing strain)").astype(str)
        )

        strain_order = (
            plot_df.groupby(strain_col)[growth_col]
            .count()
            .sort_values(ascending=False)
            .index.tolist()
        )

        strain_groups = [
            plot_df.loc[plot_df[strain_col] == strain, growth_col]
            .dropna()
            .values
            for strain in strain_order
        ]

        fig_width = max(12, len(strain_order) * 0.8)

        # Boxplot
        fig, ax = plt.subplots(figsize=(fig_width, 6))
        ax.boxplot(strain_groups, tick_labels=strain_order)
        ax.set_title("Growth rates by strain")
        ax.set_xlabel("Strain")
        ax.set_ylabel("Growth rate (h⁻¹)")
        ax.tick_params(axis="x", labelrotation=60)
        plt.setp(ax.get_xticklabels(), ha="right")
        fig.tight_layout()
        fig.savefig(outdir / "growth_by_strain_boxplot.png", dpi=200)
        plt.close(fig)

        # Violin plot
        fig, ax = plt.subplots(figsize=(fig_width, 6))

        # Violin plots require at least two observations with distinct values.
        violin_data = []
        violin_positions = []
        for i, values in enumerate(strain_groups, start=1):
            if len(values) >= 2 and np.unique(values).size >= 2:
                violin_data.append(values)
                violin_positions.append(i)

        if violin_data:
            parts = ax.violinplot(
                violin_data,
                positions=violin_positions,
                showmedians=True,
                showextrema=True,
            )
            for body in parts["bodies"]:
                body.set_alpha(0.7)

        # Overlay individual observations, including groups with constant values.
        for i, values in enumerate(strain_groups, start=1):
            if len(values):
                jitter = np.random.default_rng(42 + i).uniform(
                    -0.08, 0.08, len(values)
                )
                ax.scatter(
                    i + jitter,
                    values,
                    s=12,
                    alpha=0.45,
                    color="black",
                    zorder=3,
                )

        ax.set_xticks(range(1, len(strain_order) + 1))
        ax.set_xticklabels(strain_order)
        ax.set_title("Growth-rate distributions by strain")
        ax.set_xlabel("Strain")
        ax.set_ylabel("Growth rate (h⁻¹)")
        ax.tick_params(axis="x", labelrotation=60)
        plt.setp(ax.get_xticklabels(), ha="right")
        fig.tight_layout()
        fig.savefig(outdir / "growth_by_strain_violinplot.png", dpi=200)
        plt.close(fig)
    else:
        log("No strain column found; skipping strain-level summaries.")
    log()

    # Condition-level tables.
    condition_cols = [c for c in df.columns if (
        c.startswith("Medium_") or c.startswith("Treatment_") or
        c in ["Medium", "Treatment..value.", "Treatment..conditions.", "Time..min.",
              "Environmental.perturbations", "Genetic.perturbations"]
    )]
    if condition_cols:
        condition_rows = []
        for c in condition_cols:
            s = df[c]
            condition_rows.append({
                "column": c, "dtype": str(s.dtype),
                "non_missing": int(s.notna().sum()),
                "missing": int(s.isna().sum()),
                "n_unique_non_missing": int(s.nunique(dropna=True)),
                "examples": " | ".join(map(str, s.dropna().drop_duplicates().head(8).tolist())),
            })
        pd.DataFrame(condition_rows).to_csv(outdir / "condition_field_inventory.csv", index=False)
    log(f"Condition-related columns inventoried: {len(condition_cols)}")
    log()

    # Gene value distributions and correlations with growth.
    if genes:
        gene_stats = gene_frame.describe(percentiles=[.01, .25, .5, .75, .99]).T
        gene_stats["missing"] = gene_frame.isna().sum()
        gene_stats["missing_pct"] = 100 * gene_frame.isna().mean()
        gene_stats.to_csv(outdir / "gene_value_summary.csv")
        # Pearson and Spearman correlation with growth; require at least 8 paired rows
        corr_rows = []
        for g in genes:
            pair = pd.DataFrame({"gene": gene_frame[g], "growth": df[growth_col]}).dropna()
            if len(pair) >= 8 and pair["gene"].nunique() > 1 and pair["growth"].nunique() > 1:
                corr_rows.append({
                    "gene": g, "n": len(pair),
                    "pearson_r": pair["gene"].corr(pair["growth"], method="pearson"),
                    "spearman_r": pair["gene"].corr(pair["growth"], method="spearman"),
                })
        corr = pd.DataFrame(corr_rows)
        if not corr.empty:
            corr["abs_pearson_r"] = corr["pearson_r"].abs()
            corr.sort_values("abs_pearson_r", ascending=False).to_csv(
                outdir / "gene_growth_correlations.csv", index=False)
            top = corr.sort_values("abs_pearson_r", ascending=False).head(args.top_genes)
            top.sort_values("pearson_r").plot(
                x="gene", y="pearson_r", kind="barh", legend=False, figsize=(10, max(6, .25 * len(top)))
            )
            plt.title(f"Top {len(top)} gene-expression correlations with growth rate")
            plt.xlabel("Pearson correlation")
            plt.tight_layout()
            plt.savefig(outdir / "top_gene_growth_correlations.png", dpi=160)
            plt.close()
            log("GENES MOST CORRELATED WITH GROWTH RATE (univariate association; not causal)")
            log(corr.sort_values("abs_pearson_r", ascending=False).head(args.top_genes).to_string(index=False))
        else:
            log("Insufficient non-constant gene/growth pairs for correlation analysis.")
        # Gene-value scale and extreme values.
        gene_long = gene_frame.stack()
        log(f"Gene expression numeric values: {len(gene_long):,} non-missing cells across {len(genes):,} genes.")
        if len(gene_long):
            log(f"Gene value range: {gene_long.min():.5g} to {gene_long.max():.5g}")
            log(f"Median={gene_long.median():.5g}; 1st/99th percentiles="
                f"{gene_long.quantile(.01):.5g}/{gene_long.quantile(.99):.5g}")
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.hist(gene_long, bins=60, edgecolor="black")
            ax.set_title("Distribution of Gene Expressions")
            ax.set_xlabel("Gene expression value")
            ax.set_ylabel("Cells")
            fig.tight_layout()
            fig.savefig(outdir / "gene_value_distribution.png", dpi=160)
            plt.close(fig)
    else:
        log("No gene columns detected; skipped gene summaries.")
    log()

    # Explicit messy-data checks.
    messy = []
    for c in df.columns:
        s = df[c]
        if c.startswith(("Strain_", "Medium_", "Treatment_")) and s.notna().sum() == 0:
            messy.append({"column": c, "issue": "all values missing", "detail": "Likely unused indicator column."})
        elif c.startswith(("Strain_", "Medium_", "Treatment_")) and s.nunique(dropna=True) <= 1:
            messy.append({"column": c, "issue": "constant indicator", "detail": f"Unique non-missing values: {s.dropna().unique().tolist()}"})
        if s.dtype == object:
            nonnull = s.dropna().astype(str)
            if len(nonnull) and (nonnull.str.strip() == "").any():
                messy.append({"column": c, "issue": "blank strings", "detail": "Contains blank strings in addition to missing values."})
    for c in ["X", "X.1", "X.2", "ï..Column.array..EcoMAC."]:
        if c in df:
            messy.append({"column": c, "issue": "possible imported index / identifier", "detail": "Review before dropping."})
    if "Date" in df and pd.api.types.is_numeric_dtype(df["Date"]):
        messy.append({"column": "Date", "issue": "numeric date encoding", "detail": "Check values."})
    pd.DataFrame(messy, columns=["column", "issue", "detail"]).to_csv(
        outdir / "data_cleaning_flags.csv", index=False
    )
    log("MESSY DATA FLAGS")
    log(pd.DataFrame(messy, columns=["column", "issue", "detail"]).to_string(index=False)
        if messy else "No heuristic flags found.")
    log()

    # Full list of gene columns plus compact JSON summary.
    pd.Series(genes, name="gene_column").to_csv(outdir / "gene_columns.csv", index=False)
    summary = {
        "input_file": str(input_path.resolve()),
        "rows": int(n_rows),
        "columns": int(n_cols),
        "lab_column": lab_col,
        "strain_column": strain_col,
        "growth_rate_column": growth_col,
        "n_gene_columns": len(genes),
        "n_unique_strains": int(df[strain_col].nunique()) if strain_col else None,
        "n_unique_labs": int(df[lab_col].nunique()) if lab_col else None,
        "growth_rate_min": float(growth.min()) if len(growth) else None,
        "growth_rate_max": float(growth.max()) if len(growth) else None,
        "growth_rate_median": float(growth.median()) if len(growth) else None,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (outdir / "eda_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Completed. Outputs saved in: {outdir.resolve()}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
