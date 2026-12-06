import argparse
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go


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


if __name__ == "__main__":
    main()
