"""
Advanced exploratory data analysis for the merged E. coli expression/growth-rate CSV.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

# Exact visual styling inherited from eda.py
plt.rcParams["axes.titlesize"] = 18
plt.rcParams["figure.titlesize"] = 24
plt.rcParams["font.size"] = 12

GROWTH_CANDIDATES = ["Growth.rate..1.h.", "Growth_rate", "growth_rate", "growth"]
LAB_CANDIDATES = ["GEO.accession", "Author"]
STRAIN_CANDIDATES = ["Strain", "strain"]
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
META_PREFIXES = ("Strain_", "Medium_", "Treatment_")


def first_existing(columns, candidates):
    return next((c for c in candidates if c in columns), None)


def lab_name(text):
    text = str(text)
    # Remove unicode artifacts like non-breaking hyphens / en-dashes
    text = re.sub(r"[^\x00-\x7F]+", "-", text)
    if "et al" in text:
        stop = text.find("et al")
        return text[:stop].strip(" ,-")
    if len(text) > 20:
        return text[:20]
    return text


def numeric_gene_columns(df):
    cols = list(df.columns)
    if "Gene_Start" in cols and "Gene_End" in cols:
        start, end = cols.index("Gene_Start"), cols.index("Gene_End")
        between = cols[start + 1:end]
        return [
            c for c in between
            if pd.api.types.is_numeric_dtype(df[c]) or
            pd.to_numeric(df[c], errors="coerce").notna().any()
        ]
    excluded = set(META_EXACT)
    excluded.update(c for c in cols if c.startswith(META_PREFIXES))
    return [c for c in cols if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default="../data/Merged_Data_5.csv",
                        help="Input CSV path (default: ../data/Merged_Data_5.csv)")
    parser.add_argument("--outdir", default="./output_advanced_eda",
                        help="Directory for diagnostic tables, metrics, and plots")
    parser.add_argument("--filter-flag", action="store_true", default=True,
                        help="Restrict predictive modeling to real lab measurements (Flag.growth == 1)")
    parser.add_argument("--seed", type=int, default=42, help="Random state seed")
    args = parser.parse_args()

    input_path = Path(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")

    df_raw = pd.read_csv(input_path, low_memory=False)
    if "Unnamed: 0" in df_raw.columns:
        df_raw = df_raw.drop(columns=["Unnamed: 0"])

    growth_col = first_existing(df_raw.columns, GROWTH_CANDIDATES)
    lab_col = first_existing(df_raw.columns, LAB_CANDIDATES)
    strain_col = first_existing(df_raw.columns, STRAIN_CANDIDATES)

    if not growth_col:
        raise SystemExit(f"Growth column not identified among {GROWTH_CANDIDATES}")

    df_raw[growth_col] = pd.to_numeric(df_raw[growth_col], errors="coerce")

    log_lines = []
    def log(msg=""):
        log_lines.append(str(msg))
        print(msg)

    log("=" * 70)
    log("ADVANCED EDA & DIAGNOSTIC MODELING PIPELINE")
    log("=" * 70)

    # ---------------------------------------------------------
    # 1. GROUND TRUTH VERIFICATION (Flag.growth Inspection)
    # ---------------------------------------------------------
    log("\n[1] GROUND TRUTH VERIFICATION (Flag.growth Inspection)")
    if "Flag.growth" in df_raw.columns:
        flag_counts = df_raw["Flag.growth"].value_counts(dropna=False)
        log("Flag.growth distribution:")
        log(flag_counts.to_string())

        if lab_col:
            flag_by_lab = pd.crosstab(df_raw[lab_col].map(lab_name), df_raw["Flag.growth"], margins=True)
            flag_by_lab.to_csv(outdir / "flag_growth_by_lab.csv")
            log(f"Flag.growth cross-tabulation saved to {outdir / 'flag_growth_by_lab.csv'}")

        if args.filter_flag and (df_raw["Flag.growth"] == 1).any():
            log("--> Filtering dataset to real experimental measurements (Flag.growth == 1).")
            df = df_raw[df_raw["Flag.growth"] == 1].copy()
        else:
            log("--> Keeping all rows.")
            df = df_raw.copy()
    else:
        log("Flag.growth column not detected; utilizing all available rows.")
        df = df_raw.copy()

    df = df.dropna(subset=[growth_col]).reset_index(drop=True)
    log(f"Usable samples with valid target values: {len(df):,}")

    # ---------------------------------------------------------
    # 2. STRAIN ANALYSIS & CROSS-LAB SHARING
    # ---------------------------------------------------------
    log("\n[2] STRAIN-LEVEL CHARACTERISTICS & CROSS-LAB OVERLAP")
    if strain_col:
        strain_summary = df.groupby(strain_col)[growth_col].agg(
            n="count", mean="mean", median="median", std="std", min="min", max="max"
        ).sort_values("n", ascending=False)
        strain_summary.to_csv(outdir / "growth_by_strain_summary.csv")
        log("Top strains by sample count:")
        log(strain_summary.head(10).to_string())

        if lab_col:
            clean_labs = df[lab_col].map(lab_name)
            strain_lab_ct = pd.crosstab(df[strain_col], clean_labs, margins=False)
            strain_lab_ct.to_csv(outdir / "strain_by_lab_crosstab.csv")

            labs_per_strain = (strain_lab_ct > 0).sum(axis=1).sort_values(ascending=False)
            shared_strains = labs_per_strain[labs_per_strain > 1]
            log(f"\nStrains evaluated in >1 lab ({len(shared_strains)} found):")
            for st, count in shared_strains.items():
                log(f"  - {st}: tested in {count} labs")

            # Heatmap with logarithmic color scaling
            top_strains = strain_summary.head(12).index
            top_labs = clean_labs.value_counts().head(14).index
            ct_subset = strain_lab_ct.loc[
                strain_lab_ct.index.isin(top_strains),
                strain_lab_ct.columns.isin(top_labs)
            ]

            if not ct_subset.empty:
                fig, ax = plt.subplots(figsize=(13, 8))
                # Apply LogNorm to highlight non-dominant lab sample counts
                v_min = max(1, ct_subset[ct_subset > 0].min().min())
                v_max = ct_subset.values.max()
                norm = LogNorm(vmin=v_min, vmax=v_max)

                sns.heatmap(
                    ct_subset, annot=True, fmt="d", cmap="YlGnBu",
                    norm=norm, cbar=True, ax=ax, linewidths=0.5,
                    cbar_kws={"label": "Sample Count (log scale)"}
                )
                ax.set_title("Sample Counts: Top Strains vs. Top Labs")
                ax.set_xlabel("Lab / GEO Accession")
                ax.set_ylabel("Strain")
                ax.tick_params(axis="x", labelrotation=45)
                plt.setp(ax.get_xticklabels(), ha="right")
                fig.tight_layout()
                fig.savefig(outdir / "strain_lab_overlap_heatmap.png", dpi=200)
                plt.close(fig)
    else:
        log("Strain column absent; skipping strain breakdown.")

    # ---------------------------------------------------------
    # 3. GENE EXPRESSION PREPARATION & MULTIVARIATE OUTLIERS
    # ---------------------------------------------------------
    log("\n[3] TRANSCRIPTOMIC MATRIX & SAMPLE-LEVEL OUTLIER DETECTION")
    gene_cols = numeric_gene_columns(df)
    log(f"Identified {len(gene_cols):,} gene columns.")

    X_genes = df[gene_cols].apply(pd.to_numeric, errors="coerce").fillna(df[gene_cols].median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_genes)

    # Sample-sample correlation network connectivity to detect outlier arrays
    sample_corr = np.corrcoef(X_scaled)
    mean_sample_connectivity = sample_corr.mean(axis=1)
    conn_threshold = mean_sample_connectivity.mean() - 2.5 * mean_sample_connectivity.std()
    transcriptomic_outliers = np.where(mean_sample_connectivity < conn_threshold)[0]

    log(f"Multivariate transcriptomic outliers detected (connectivity < 2.5 SD): {len(transcriptomic_outliers)}")
    if len(transcriptomic_outliers) > 0:
        meta_cols = [c for c in [lab_col, strain_col, growth_col] if c]
        outlier_df = df.iloc[transcriptomic_outliers][meta_cols].copy()
        outlier_df["mean_inter_sample_correlation"] = mean_sample_connectivity[transcriptomic_outliers]
        outlier_df.to_csv(outdir / "transcriptomic_multivariate_outliers.csv")
        log(outlier_df.head(10).to_string())

    # PCA Projection colored by Lab & Growth Rate
    pca = PCA(n_components=2, random_state=args.seed)
    pcs = pca.fit_transform(X_scaled)
    df["PC1"] = pcs[:, 0]
    df["PC2"] = pcs[:, 1]
    var_exp = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left: Color by growth rate (using eda.py standard labels)
    sc0 = axes[0].scatter(df["PC1"], df["PC2"], c=df[growth_col], cmap="viridis", alpha=0.75, edgecolors="none")
    cbar0 = plt.colorbar(sc0, ax=axes[0])
    cbar0.set_label("Growth rate (h⁻¹)")
    axes[0].set_title(f"PCA: Growth Rate Gradient\nPC1 ({var_exp[0]:.1f}%) vs PC2 ({var_exp[1]:.1f}%)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")

    # Right: Color by top labs
    if lab_col:
        clean_lab_series = df[lab_col].map(lab_name)
        top_labs_list = clean_lab_series.value_counts().head(6).index
        df_pca_plot = df.copy()
        df_pca_plot["Lab_Group"] = clean_lab_series.where(clean_lab_series.isin(top_labs_list), "Other Labs")

        for lab_label, grp in df_pca_plot.groupby("Lab_Group"):
            axes[1].scatter(grp["PC1"], grp["PC2"], label=str(lab_label), alpha=0.65, s=28)
        axes[1].set_title("PCA: Lab Batch Clustering")
        axes[1].set_xlabel("PC1")
        axes[1].set_ylabel("PC2")
        axes[1].legend(frameon=True, fontsize=10, loc="upper right")

    fig.tight_layout()
    fig.savefig(outdir / "pca_expression_diagnostics.png", dpi=200)
    plt.close(fig)
    
    # ---------------------------------------------------------
    # 3.5 BAUMSTARK INTERNAL GENE EXPRESSION VARIABILITY
    # ---------------------------------------------------------
    log("\n[3.5] BAUMSTARK INTERNAL GENE EXPRESSION VARIABILITY")
    if lab_col:
        clean_labs = df[lab_col].map(lab_name)
        baum_mask = clean_labs.str.contains("Baumstark", case=False, na=False)
        n_baum = int(baum_mask.sum())
        n_other = int((~baum_mask).sum())
        log(f"Baumstark samples: {n_baum:,} | Non-Baumstark samples: {n_other:,}")

        if n_baum > 1:
            X_baum = X_genes.loc[baum_mask]
            X_other = X_genes.loc[~baum_mask]

            # Compute variability metrics per gene within Baumstark
            baum_std = X_baum.std()
            baum_mean = X_baum.mean()
            baum_min = X_baum.min()
            baum_max = X_baum.max()
            baum_range = baum_max - baum_min

            # Comparison with other labs
            other_std = X_other.std() if n_other > 1 else pd.Series(np.nan, index=gene_cols)

            baum_var_df = pd.DataFrame({
                "gene": gene_cols,
                "baumstark_mean": baum_mean,
                "baumstark_std": baum_std,
                "baumstark_variance": baum_std ** 2,
                "baumstark_min": baum_min,
                "baumstark_max": baum_max,
                "baumstark_dynamic_range": baum_range,
                "other_labs_std": other_std,
                "std_ratio_baum_vs_others": baum_std / other_std.replace(0, np.nan)
            }).sort_values("baumstark_std", ascending=False).reset_index(drop=True)

            baum_var_df.to_csv(outdir / "baumstark_gene_expression_variance.csv", index=False)

            log(f"Baumstark gene SD range: {baum_std.min():.4f} to {baum_std.max():.4f}")
            log(f"Median gene SD within Baumstark: {baum_std.median():.4f}")
            log(f"Genes with near-zero variation in Baumstark (SD < 0.1): {(baum_std < 0.1).sum():,}")
            log(f"Genes with high variation in Baumstark (SD > 1.0): {(baum_std > 1.0).sum():,}")
            log("\nTop 10 most variable genes in Baumstark:")
            log(baum_var_df.head(10)[["gene", "baumstark_mean", "baumstark_std", "baumstark_dynamic_range"]].to_string(index=False))

            # 1. Histogram comparing gene standard deviation distributions (eda.py style)
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(baum_std, bins=50, color="#1f77b4", edgecolor="black", alpha=0.7, label=f"Baumstark (n={n_baum})")
            if n_other > 1:
                ax.hist(other_std.dropna(), bins=50, color="orange", edgecolor="black", alpha=0.4, label=f"Other Labs (n={n_other})")
            ax.set_title("Distribution of Gene Standard Deviations: Baumstark vs. Others")
            ax.set_xlabel("Gene Expression Standard Deviation (log₂ scale)")
            ax.set_ylabel("Number of Genes")
            ax.legend(frameon=True)
            fig.tight_layout()
            fig.savefig(outdir / "baumstark_gene_variance_distribution.png", dpi=160)
            plt.close(fig)

            # 2. Horizontal bar chart of Top 25 most variable genes in Baumstark
            top_var = baum_var_df.head(25).sort_values("baumstark_std")
            fig, ax = plt.subplots(figsize=(10, 7))
            ax.barh(top_var["gene"], top_var["baumstark_std"], color="#1f77b4", edgecolor="none")
            ax.set_title("Top 25 Most Variable Genes in Baumstark 2013")
            ax.set_xlabel("Gene Expression Standard Deviation")
            ax.set_ylabel("gene")
            fig.tight_layout()
            fig.savefig(outdir / "baumstark_top_varying_genes.png", dpi=160)
            plt.close(fig)
        else:
            log("Fewer than 2 Baumstark samples found; cannot compute internal variance.")
    else:
        log("No lab column found; skipping Baumstark-specific variance analysis.")

    # ---------------------------------------------------------
    # 4. MULTIVARIATE BASELINES: HOW MUCH DO GENES EXPLAIN?
    # ---------------------------------------------------------
    log("\n[4] MULTIVARIATE PREDICTIVE POWER (Ridge, Lasso, RF Baselines)")
    y = df[growth_col].values

    kf = KFold(n_splits=5, shuffle=True, random_state=args.seed)

    # Ridge Regression 5-fold CV
    ridge_cv = RidgeCV(alphas=np.logspace(-2, 4, 20))
    oof_preds_ridge = np.zeros(len(y))

    for train_idx, val_idx in kf.split(X_scaled):
        ridge_cv.fit(X_scaled[train_idx], y[train_idx])
        oof_preds_ridge[val_idx] = ridge_cv.predict(X_scaled[val_idx])

    r2_ridge = r2_score(y, oof_preds_ridge)
    rmse_ridge = np.sqrt(mean_squared_error(y, oof_preds_ridge))
    pearson_ridge = np.corrcoef(y, oof_preds_ridge)[0, 1]
    log(f"Genes Only (Ridge 5-fold CV): R² = {r2_ridge:.3f}, Pearson r = {pearson_ridge:.3f}, RMSE = {rmse_ridge:.3f}")

    # Random Forest 5-fold CV
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, n_jobs=-1, random_state=args.seed)
    oof_preds_rf = np.zeros(len(y))
    for train_idx, val_idx in kf.split(X_scaled):
        rf.fit(X_scaled[train_idx], y[train_idx])
        oof_preds_rf[val_idx] = rf.predict(X_scaled[val_idx])

    r2_rf = r2_score(y, oof_preds_rf)
    pearson_rf = np.corrcoef(y, oof_preds_rf)[0, 1]
    log(f"Genes Only (Random Forest 5-fold CV): R² = {r2_rf:.3f}, Pearson r = {pearson_rf:.3f}")

    # ---------------------------------------------------------
    # 5. MOST POWERFUL GENES (Multivariate Selection)
    # ---------------------------------------------------------
    log("\n[5] GENE IMPORTANCE: MULTIVARIATE SELECTION")
    lasso = LassoCV(cv=5, random_state=args.seed, max_iter=2000)
    lasso.fit(X_scaled, y)

    gene_imp = pd.DataFrame({
        "gene": gene_cols,
        "lasso_coef": lasso.coef_,
        "abs_lasso_coef": np.abs(lasso.coef_)
    })

    rf.fit(X_scaled, y)
    gene_imp["rf_importance"] = rf.feature_importances_

    univariate_r = [np.corrcoef(X_genes[g].values, y)[0, 1] for g in gene_cols]
    gene_imp["univariate_pearson_r"] = univariate_r
    gene_imp["abs_univariate_r"] = np.abs(univariate_r)

    gene_imp = gene_imp.sort_values("abs_lasso_coef", ascending=False).reset_index(drop=True)
    gene_imp.to_csv(outdir / "multivariate_gene_importances.csv", index=False)

    log(f"Genes retained by Lasso (non-zero coefficients): {(gene_imp['lasso_coef'] != 0).sum()} of {len(gene_cols)}")
    log("Top 15 most powerful predictors via Lasso:")
    log(gene_imp.head(15)[["gene", "lasso_coef", "rf_importance", "univariate_pearson_r"]].to_string(index=False))

    # Horizontal Bar Plot sorted by signed effect (identical style to top_gene_growth_correlations.png)
    top_features = gene_imp.head(30).sort_values("lasso_coef").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, max(7, 0.28 * len(top_features))))
    ax.barh(top_features["gene"], top_features["lasso_coef"], color="#1f77b4", edgecolor="none")
    ax.set_title(f"Top {len(top_features)} Gene Predictors (Lasso Regression)")
    ax.set_xlabel("Lasso Coefficient (Signed Effect Size)")
    ax.set_ylabel("gene")
    ax.axvline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(outdir / "top_predictive_genes_lasso.png", dpi=160)
    plt.close(fig)

    # ---------------------------------------------------------
    # 6. WHERE DO PREDICTIONS FAIL? RESIDUAL DIAGNOSTICS
    # ---------------------------------------------------------
    log("\n[6] RESIDUAL ANALYSIS: SYSTEMATIC FAILURE MODES")
    df["Predicted_Growth"] = oof_preds_ridge
    df["Residual"] = df["Predicted_Growth"] - df[growth_col]
    df["Abs_Error"] = df["Residual"].abs()
    df["Relative_Error"] = df["Abs_Error"] / df[growth_col].replace(0, np.nan)

    # Regime-specific failures (Tails vs. Middle)
    df["Regime"] = "Middle (0.3 - 0.8)"
    df.loc[df[growth_col] < 0.3, "Regime"] = "Slow (< 0.3)"
    df.loc[df[growth_col] > 0.8, "Regime"] = "Fast (> 0.8)"

    def aggregate_group_residuals(group_df, col_name):
        records = []
        for name, grp in group_df.groupby(col_name):
            act = grp[growth_col].values
            pred = grp["Predicted_Growth"].values
            res = grp["Residual"].values
            records.append({
                col_name: name,
                "n": len(grp),
                "mean_actual": float(np.mean(act)),
                "mean_pred": float(np.mean(pred)),
                "mean_residual": float(np.mean(res)),
                "median_abs_error": float(np.median(grp["Abs_Error"])),
                "rmse": float(np.sqrt(np.mean(res**2)))
            })
        return pd.DataFrame(records)

    regime_perf = aggregate_group_residuals(df, "Regime").set_index("Regime")
    regime_perf.to_csv(outdir / "residuals_by_regime.csv")
    log("Prediction performance partitioned by growth regime:")
    log(regime_perf.to_string())

    # Failure across Labs
    if lab_col:
        df["Clean_Lab"] = df[lab_col].map(lab_name)
        lab_perf = aggregate_group_residuals(df, "Clean_Lab").set_index("Clean_Lab").sort_values("n", ascending=False)
        lab_perf.to_csv(outdir / "residuals_by_lab.csv")
        log("\nWorst predicted labs (min 10 samples):")
        log(lab_perf[lab_perf["n"] >= 10].sort_values("rmse", ascending=False).head(5).to_string())

    # Failure across Strains
    if strain_col:
        strain_perf = aggregate_group_residuals(df, strain_col).set_index(strain_col).sort_values("n", ascending=False)
        strain_perf.to_csv(outdir / "residuals_by_strain.csv")
        log("\nPrediction performance across strains:")
        log(strain_perf.to_string())

    # Residual scatter & regression failure plots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Observed vs. Predicted with colorbar
    sc = axes[0].scatter(
        df[growth_col], df["Predicted_Growth"],
        c=df["Abs_Error"], cmap="coolwarm", alpha=0.75, edgecolors="none"
    )
    min_v, max_v = df[growth_col].min(), df[growth_col].max()
    axes[0].plot([min_v, max_v], [min_v, max_v], "k--", lw=1.8, label="y = x")
    cbar = plt.colorbar(sc, ax=axes[0])
    cbar.set_label("Absolute Error (h⁻¹)")
    axes[0].set_title(f"Cross-Validated Ridge Predictions\nR² = {r2_ridge:.2f}, r = {pearson_ridge:.2f}")
    axes[0].set_xlabel("Measured growth rate (h⁻¹)")
    axes[0].set_ylabel("Predicted growth rate (h⁻¹)")
    axes[0].legend(loc="upper left")

    # Right: Residuals vs. Observed (showing central compression)
    axes[1].scatter(df[growth_col], df["Residual"], alpha=0.6, color="#1f77b4", edgecolors="black", s=25)
    axes[1].axhline(0, color="black", linestyle="--", lw=1.5)
    axes[1].set_title("Residual Bias: Over-predicting Slow, Under-predicting Fast")
    axes[1].set_xlabel("Measured growth rate (h⁻¹)")
    axes[1].set_ylabel("Residual (Predicted - Measured)")

    fig.tight_layout()
    fig.savefig(outdir / "prediction_failure_diagnostics.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------
    # SUMMARY REPORT EXPORT
    # ---------------------------------------------------------
    (outdir / "advanced_eda_report.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"\nAll diagnostic outputs, tables, and figures saved to: {outdir.resolve()}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()