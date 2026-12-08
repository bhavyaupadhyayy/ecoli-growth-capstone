import os
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, LogLocator
import plotly.express as px
import numpy as np
import pandas as pd

def plots_for_2_traits(
        train_results:pd.DataFrame,
        test_results:pd.DataFrame,
        show:bool,
        plot_dir:str):

    traits_vs_gr_dir = plot_dir + "/traits_vs_gr"
    out1 = traits_vs_gr_dir + "/traits_vs_actual_gr"
    out2 = traits_vs_gr_dir + "/traits_vs_predicted_gr"
    out3 = traits_vs_gr_dir + "/3d_traits_vs_gr"
    for directory in (out1, out2, out3):
        os.makedirs(directory, exist_ok=True)

    all_results = pd.concat([train_results, test_results])
    dfs = {
        "train": train_results,
        "test": test_results,
        "all": all_results
    }

    for split in ("train", "test", "all"):
        for trait_type in ("gene", "env", "mixed"):
            plot_traits_vs_gr(
                dfs[split], split=split, trait_type=trait_type,
                output_dir=out1, show=False)

            plot_traits_vs_pred_gr(
                dfs[split], split=split, trait_type=trait_type,
                output_dir=out2, show=False)

            for pred, act in [(True, True), (True, False), (False, True)]:
                should_show = show and pred and act and split=="all"
                plot_traits_vs_gr_3d(
                    dfs[split],
                    split=split, trait_type=trait_type,
                    predicted=pred, actual=act,
                    output_dir=out3,
                    show=should_show)

class OneDecimalScalarFormatter(ScalarFormatter):
    def _set_format(self):
        self.format = "%1.1f"


def plot_scatter(combined_predictions: pd.DataFrame, show: bool, plot_dir: str,
                 title:str = "Held-out Predictions"):
    """
    Create and save a single scatter plot of actual vs. predicted growth rates.

    Parameters
    ----------
    combined_predictions : pd.DataFrame
        DataFrame containing 'actual' and 'predicted' columns.
    show : bool
        Whether to display the plot.
    plot_dir : str
        Directory in which to save the plot as 'scattter.png'.
    """
    lim = (0.05, 2)
    title_size = 20
    axis_size = 12
    other_size = 11
    y = combined_predictions["actual"].to_numpy(dtype=float)
    p = combined_predictions["predicted"].to_numpy(dtype=float)

    # Calculate metrics
    ok = p > 0
    ratio = np.where(
        ok,
        np.maximum(p, y) / np.where(ok, np.minimum(p, y), 1),
        np.inf,
    )
    r = float(np.corrcoef(y, p)[0, 1])
    within = float((ratio <= 1.5).mean())

    # Create figure with the same dimensions as a single original panel
    fig, ax = plt.subplots(figsize=(4.6, 4.6))

    if "set" in combined_predictions.columns:
        train = combined_predictions[combined_predictions["set"] == "train"]
        test = combined_predictions[combined_predictions["set"] == "test"]

        y = test["actual"].to_numpy(dtype=float)
        p = test["predicted"].to_numpy(dtype=float)

        # Training points
        if len(train):
            ax.scatter(
                train["actual"],
                np.clip(train["predicted"], lim[0], None),
                s=10,
                c="#1f77b4",
                alpha=0.25,
                zorder=2,
                label=f"Train (n={len(train):,})",
            )

        # Test points
        ax.scatter(
            y,
            np.clip(p, lim[0], None),
            s=18,
            c="#d62728",
            alpha=0.45,
            zorder=3,
            label=f"Test (n={len(test)})",
        )

        ax.legend(fontsize=other_size, frameon=True)

        r_test = float(np.corrcoef(y, p)[0, 1])
        within = float((
            np.maximum(y, p) / np.minimum(y, p) <= 1.5
        ).mean())

        if len(train):
            r_train = float(np.corrcoef(
                train["actual"], train["predicted"]
            )[0, 1])
            subtitle = (
                f"Test r = {r_test:.2f}, Within 1.5x: {within:.0%} "
                f"(Train r = {r_train:.2f})"
            )
        else:
            subtitle = f"r = {r_test:.2f}, within 1.5x: {within:.0%}"

    else:
        y = combined_predictions["actual"].to_numpy(dtype=float)
        p = combined_predictions["predicted"].to_numpy(dtype=float)

        ax.scatter(
            y,
            np.clip(p, lim[0], None),
            s=14,
            c="#1f77b4",
            alpha=0.7,
        )

        r_test = float(np.corrcoef(y, p)[0, 1])
        ratio = np.maximum(y, p) / np.minimum(y, p)
        within = float((ratio <= 1.5).mean())
        subtitle = f"r = {r_test:.2f}, within 1.5x: {within:.0%}"

    # Reference lines
    ax.plot(lim, lim, "k-", lw=1)
    ax.plot(lim, [v * 1.5 for v in lim], "--", c="gray", lw=0.8)
    ax.plot(lim, [v / 1.5 for v in lim], "--", c="gray", lw=0.8)

    # Logarithmic axes
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)

    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(OneDecimalScalarFormatter())
    ax.yaxis.set_major_formatter(OneDecimalScalarFormatter())

    ax.set_xlabel("Actual growth rate (per hour)", fontsize=axis_size)
    ax.set_ylabel("Predicted growth rate (per hour)", fontsize=axis_size)


    ax.set_title(title, fontsize=15, pad=25)
    # Metrics subtitle
    ax.text(
        0.5, 1.02,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=11,
    )

    fig.tight_layout()

    Path(plot_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(plot_dir) / "scattter.png"
    fig.savefig(out_path, dpi=150)

    print(f"wrote {out_path}")

    if show:
        plt.show()

    plt.close(fig)


# ========================================
#       Trait-plotting helpers
# ========================================

def plot_traits_vs_gr(results_df:pd.DataFrame, split:str,
                      trait_type:str = "mixed", output_dir:str = "./plots",
                      show:bool = False,):
    split_options = ("test", "train", "all")
    trait_type_options = ("gene", "env", "mixed")
    assert split in split_options, f"split must be one of the following: {split_options}"
    assert trait_type in trait_type_options, f"trait_type must be one of the following: {trait_type_options}"
    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(
        results_df[f"{trait_type}_trait_1"],
        results_df[f"{trait_type}_trait_2"],
        c=results_df["actual"],
        cmap="viridis",
        s=45,
        alpha=0.8
    )
    fig.colorbar(
        scatter,
        ax=ax,
        label="Actual Growth Rate"
    )
    ax.set_xlabel(f"{trait_type.title()} Trait 1")
    ax.set_ylabel(f"{trait_type.title()} Trait 2")
    ax.set_title(f"{split.title()} Data: {trait_type.title()} Traits vs Actual Growth Rate")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path = os.path.join(
        output_dir,
        f"{split}_{trait_type}_traits_actual_gr.png"
    )
    fig.savefig(path, dpi=300)
    if show:
        fig.show()
    plt.close(fig)

def plot_traits_vs_pred_gr(results_df:pd.DataFrame, split:str,
                           trait_type:str = "mixed", output_dir:str = "./plots",
                           show:bool = False):
    split_options = ("test", "train", "all")
    trait_type_options = ("gene", "env", "mixed")
    assert split in split_options, f"split must be one of the following: {split_options}"
    assert trait_type in trait_type_options, f"trait_type must be one of the following: {trait_type_options}"
    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(
        results_df[f"{trait_type}_trait_1"],
        results_df[f"{trait_type}_trait_2"],
        c=results_df["predicted"],
        cmap="viridis",
        s=45,
        alpha=0.8
    )

    fig.colorbar(
        scatter,
        ax=ax,
        label="Predicted Growth Rate"
    )

    ax.set_xlabel(f"{trait_type.title()} Trait 1")
    ax.set_ylabel(f"{trait_type.title()} Trait 2")
    ax.set_title(f"{split.title()} Data: {trait_type.title()} Traits vs Predicted Growth Rate")

    ax.grid(alpha=0.2)
    fig.tight_layout()

    path = os.path.join(
        output_dir,
        f"{split}_{trait_type}_traits_predicted_gr.png"
    )

    fig.savefig(path, dpi=300)
    if show:
        fig.show()
    plt.close(fig)


def plot_traits_vs_gr_3d(
        results_df: pd.DataFrame, split:str, trait_type:str = "mixed",
        predicted:bool = True, actual:bool = True, output_dir:str = "./plots",
        show:bool = False,):
    split_options = ("test", "train", "all")
    trait_type_options = ("gene", "env", "mixed")
    assert split in split_options, f"split must be one of the following: {split_options}"
    assert trait_type in trait_type_options, f"trait_type must be one of the following: {trait_type_options}"
    df = results_df
    both = predicted and actual
    assert predicted or actual, "At least one of predicted or actual must be True"
    if both:
        # Convert actual and predicted columns into long format
        plot_df = results_df.melt(
            id_vars=[
                f"{trait_type}_trait_1",
                f"{trait_type}_trait_2",
                "experiment"
            ],
            value_vars=["actual", "predicted"],
            var_name="type",
            value_name="growth_rate"
        )
        df = plot_df

    growth_col = "growth_rate" if both else ("actual" if actual else "predicted")
    gr_title = "" if both else ("Actual " if actual else "Predicted ")
    fig = px.scatter_3d(
        df,
        x=f"{trait_type}_trait_1",
        y=f"{trait_type}_trait_2",
        z=growth_col,
        color="type" if both else None,
        color_discrete_map={
            "actual": "blue",
            "predicted": "red"
        } if both else None,
        opacity=0.5 if both else 0.8,
        title=f"{split.title()} Data: {trait_type.title()} Traits vs {gr_title}Growth Rate",
        labels={
            f"{trait_type}_trait_1": f"{trait_type.title()} Trait 1",
            f"{trait_type}_trait_2": f"{trait_type.title()} Trait 2",
            "growth_rate": "Growth Rate",
            "actual": "Actual Growth Rate",
            "predicted": "Predicted Growth Rate",
            "type": "Growth Rate Type"
        },
        hover_data=[
            "experiment"
        ]
    )
    fig.update_layout(
        scene=dict(
            xaxis_title=f"{trait_type.title()} Trait 1",
            yaxis_title=f"{trait_type.title()} Trait 2",
            zaxis_title="Growth Rate"
        ),
        width=1000,
        height=800
    )
    gr = "predicted_vs_actual" if both else ("predicted" if predicted else "actual")
    path = os.path.join(
        output_dir,
        f"{split}_3d_{trait_type}_traits_{gr}_gr.html"
    )
    fig.write_html(path)
    if show:
        fig.show()