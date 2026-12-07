from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, LogLocator
import numpy as np
import pandas as pd
from helpers.plot_traits_vs_gr import plot_traits_vs_gr, plot_traits_vs_pred_gr, plot_traits_vs_gr_3d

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