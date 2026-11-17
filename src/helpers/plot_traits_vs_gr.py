import argparse
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

# TODO: add show parameter to all of these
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
        show:bool = False, show_mixed_trait_hyperplane=False):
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
    # TODO: figure out how to make this work based on the data rather than the equation
    # TODO: since it will be the unscaled/standardized data
    if show_mixed_trait_hyperplane and both and trait_type == "mixed":
        # Generate a full hyperplane of possible predictions
        trait_1_range = np.arange(
            df["mixed_trait_1"].min(),
            df["mixed_trait_1"].max(),
            0.1
        )
        trait_2_range = np.arange(
            df["mixed_trait_2"].min(),
            df["mixed_trait_2"].max(),
            0.1
        )

        trait_1_grid, trait_2_grid = np.meshgrid(
            trait_1_range,
            trait_2_range
        )

        prediction_grid = trait_1_grid + trait_2_grid

        fig.add_trace(
            go.Surface(
                x=trait_1_grid,
                y=trait_2_grid,
                z=prediction_grid,
                colorscale="Viridis",
                opacity=0.4,
                name="Mixed Prediction Landscape",
                showscale=False
            )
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

type FloatRange = tuple[int|float, int|float, int|float]
def plot_mixed_traits_landscape_vs_gr_3d(
    trait_1_range:FloatRange, trait_2_range:FloatRange,
    output_dir:str = "./plots",
):
    """plot a 3D landscape of all possible growth rate predictions given the trait ranges
    
    NOTE: this will only be accurate if trait_type="mixed" because of how gr is calculated.
    
    Uses the formula growth rate = trait_1 + trait_2.
    This is how gr is caluclated for mixed traits. mixed_trait_1 = gene_trait_1*env_trait_1.

    Parameters:
        trait_1_range: tuple of 3 ints or floats (start, stop, step) that represent the domain of trait_1 to plot.
        trait_2_range: tuple of 3 ints or floats (start, stop, step) that represent the domain of trait_2 to plot.
        output_dir: where to save the resulting plot
    """
    t1_range = np.arange(*trait_1_range)
    t2_range = np.arange(*trait_2_range)
    gr_values = t1_range + t2_range
    df = pd.DataFrame({"mixed_trait_1":t1_range, "mixed_trait_2":t2_range, "growth_rate":gr_values})
    fig = px.scatter_3d(
        df,
        x=f"mixed_trait_1",
        y=f"mixed_trait_2",
        z="growth_rate",
        color=None,
        opacity=0.8,
        title=f"Possible Landscape: Mixed Traits vs Growth Rate",
        labels={
            "mixed_trait_1": "Mixed Trait 1",
            "mixed_trait_2": "Mixed Trait 2",
            "growth_rate": "Growth Rate",
        },
        # hover_data=[
        #     "experiment"
        # ]
    )
    fig.update_layout(
        scene=dict(
            xaxis_title="Mixed Trait 1",
            yaxis_title="Mixed Trait 2",
            zaxis_title="Growth Rate"
        ),
        width=1000,
        height=800
    )
    path = os.path.join(
        output_dir,
        "3d_mixed_traits_landscape_vs_gr.html"
    )
    fig.write_html(path)
    fig.show()
    

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info_dir", help="The output_dir of train.py", default="./model_data")
    ap.add_argument("--output_dir", help="Where to save plots", default="./outputs")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train_results = pd.read_csv(f"{args.info_dir}/train_predictions.csv")
    test_results = pd.read_csv(f"{args.info_dir}/test_predictions.csv")
    all_results = pd.concat([train_results, test_results])
    out1 = args.output_dir + "/traits_vs_actual_gr"
    out2 = args.output_dir + "/traits_vs_predicted_gr"
    out3 = args.output_dir + "/3d_traits_vs_gr"
    for directory in (out1, out2, out3):
        os.makedirs(directory, exist_ok=True)

    dfs = {
        "train": train_results,
        "test": test_results,
        "all": all_results
    }

    for split in ("train", "test", "all"):
        for trait_type in ("gene", "env", "mixed"):
            plot_traits_vs_gr(
                dfs[split], split=split, trait_type=trait_type,
                output_dir=out1)

            plot_traits_vs_pred_gr(
                dfs[split], split=split, trait_type=trait_type,
                output_dir=out2)

            for pred, act in [(True, True), (True, False), (False, True)]:
                plot_traits_vs_gr_3d(
                    dfs[split],
                    split=split, trait_type=trait_type,
                    predicted=pred, actual=act,
                    output_dir=out3)

    # plot_traits_vs_gr_3d(
    #     dfs["all"],
    #     split="all", trait_type="mixed",
    #     predicted=True, actual=True,
    #     output_dir=out3,
    #     mixed_landscape_predictions=True)


if __name__ == "__main__":
    main()
