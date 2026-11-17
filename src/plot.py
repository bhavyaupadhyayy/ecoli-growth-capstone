import argparse
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

from helpers.plot_traits_vs_gr import plot_traits_vs_gr, plot_traits_vs_pred_gr, plot_traits_vs_gr_3d
# from .helpers.standard_plots import (
#     plot_test_scatter, plot_train_scatter, plot_both_scatter, plot_labs_scatter
# )

# TODO: figure out what to do with standardized/unstandardied data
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

def usual_plots(
    train_results:pd.DataFrame,
    test_results:pd.DataFrame,
    show:bool,
    plot_dir:str
):
    """Plot standard scatter plots (and others) for the train and test results
    
    train_results and test_results both have the following columns:
        - ["experiment", "lab", "predicted", "actual"]
        - [f"gene_trait_{i}" for i in range(num_traits)]  (not needed for these plots)
        - [f"env_trait_{i}" for i in range(num_traits)]   (not needed for these plots)
    """
    # TODO