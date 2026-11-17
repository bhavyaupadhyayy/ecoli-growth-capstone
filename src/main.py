"""
Train and test a desired model given the model and number of traits.
Make sure to only run this file while in the current `src/` directory.

Usage:
python3 main.py --model bilinear_gd --traits 2 --dataset all --loss mape --top-genes 50

OR shorthand:
python3 main.py -m bilinear_gd -t=2 -d=all -l=mape -g=50

Arguments:
--model (-m): the model name, e.g. bilinear_gd. To see possible options, run `python3 main.py -h`
--traits (-t): the number of hidden traits the model should learn, e.g. 3
--dataset (-d): which dataset to train/test on. To see possible options, run `python3 main.py -h`
--loss (-l): which loss metric to use (mse or mape)
--top-genes (-g): how many genes  
--standardize_gr: whether to standardize the growth rate for training/testing. 
    * Metrics are still reported based on the plain growth rate by undoing the standardization before calculations.
--no-plots: don't create plots if --no-plots is specified
--show-plots: display plots if --show-plots is specified (will not show anything if --no-plots)
"""
import os
import argparse
import numpy as np
import pandas as pd
from typing import get_args

from plot import (plots_for_2_traits, usual_plots)
from preprocess import Subset, load_data, split_and_preprocess
from models.model_list import ModelName, model_class_from_name
from preprocess import Data


def main():
    model_names = get_args(ModelName)
    subsets = get_args(Subset)
    loss_types = (
        "mse", # mean squared error: (pred-true)^2
        "mape" # mean absolute percent error: |pred-true|/true
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", type=str, required=True, choices=model_names,
                    help=f"Name of the model to use. One of {model_names}")
    ap.add_argument("-t", "--traits", type=int, required=True,
                    help="How many hidden traits the model should learn, e.g. 3")
    ap.add_argument("-d", "--dataset", type=str, required=True, choices=subsets,
                    help=f"Which dataset (subset) to use. One of {subsets}")
    ap.add_argument("-l", "--loss", type=str, default="mse", choices=loss_types,
                    help=f"Type of loss the model to use. One of {loss_types}")
    ap.add_argument("-g", "--top-genes", type=int,
                    help="Only use the top N genes correlated with growth rate during training/evaluation")
    ap.add_argument("--standardize-gr", action="store_true",
                    help="whether to standardize the growth rate during preprocessing.")
    ap.add_argument("--no-plots", action="store_true",
                    help="If specified, will not create any plots")
    ap.add_argument("--show-plots", action="store_true",
                    help="whether to display plots. If specified, will show several plots.")
    args = ap.parse_args()

    # Ensure valid inputs
    models = get_args(ModelName)
    subsets = get_args(Subset)
    model_msg = f"model ({args.model}) must be one of the following: {models}"
    dataset_msg = f"dataset ({args.dataset}) must be one of the following: {subsets}"
    traits_msg = f"traits must be > 0 but was {args.traits}"
    assert args.model in models, model_msg
    assert args.dataset in subsets, dataset_msg
    assert args.traits > 0, traits_msg

    train_and_test(
        model_name=args.model,
        num_traits=args.traits,
        subset=args.dataset,
        loss_metric=args.loss,
        make_plots=not args.no_plots,
        show_plots=args.show_plots,
        standardize_gr=args.standardize_gr,
        top_genes=args.top_genes,
    )


def metrics(y_true, y_pred):
    # TODO: handle if growth rate has been standardized
    y_true = np.asarray(y_true, dtype=float).flatten()
    y_pred = np.asarray(y_pred, dtype=float).flatten()

    r = np.corrcoef(y_true, y_pred)[0, 1]

    r_squared = 1 - (
        np.sum((y_true - y_pred) ** 2) /
        np.sum((y_true - y_true.mean()) ** 2)
    )

    positive_preds = np.clip(y_pred, 1e-3, None)
    positive_truths = np.clip(y_pred, 1e-3, None)

    ratio = (
        np.maximum(positive_preds, y_true) /
        np.minimum(positive_preds, y_true)
    )

    return {
        "R2": round(float(r_squared), 3),
        "r": round(float(r), 3),
        "geo_ratio_err": round(float(np.exp(np.mean(np.log(ratio)))), 3),
        "within_1_5x": round(float(np.mean(ratio <= 1.5)), 3),
        "mse": round(float(np.mean((y_true-y_pred)**2)), 3),
        "mape": round(float(np.mean(np.abs(y_pred-y_true)/positive_truths)), 3),
    }

def train(
        model,
        X_gene_tr,
        X_env_tr,
        y_tr,
        num_traits):
    fitted_model = model.fit(
        X_gene_tr,
        X_env_tr,
        y_tr
    )

    # Training predictions
    y_pred = fitted_model.predict(X_gene_tr, X_env_tr)

    results = pd.DataFrame({
        "actual": np.asarray(y_tr).flatten(),
        "predicted": np.asarray(y_pred).flatten()
    })

    # Extract learned traits
    if hasattr(fitted_model, "trait_values"):
        traits = fitted_model.trait_values.copy().reset_index(drop=True)

        results = pd.concat([results, traits], axis=1)

        # Calculate mixed traits
        for i in range(1, num_traits + 1):
            gene_col = f"gene_trait_{i}"
            env_col = f"env_trait_{i}"

            if gene_col in results.columns and env_col in results.columns:
                results[f"mixed_trait_{i}"] = (
                    results[gene_col] * results[env_col]
                )

    return fitted_model, results


def test(model,
        X_gene_te,
        X_env_te,
        y_te,
        num_traits):
    # Generate predictions using the already-trained model
    y_pred = model.predict(X_gene_te, X_env_te)

    # Create results DataFrame
    results = pd.DataFrame({
        "actual": np.asarray(y_te).flatten(),
        "predicted": np.asarray(y_pred).flatten()
    })

    # Extract learned trait values
    if hasattr(model, "trait_values"):
        traits = model.trait_values.copy().reset_index(drop=True)

        results = pd.concat([results, traits], axis=1)

        # Calculate mixed traits
        for i in range(1, num_traits + 1):
            gene_col = f"gene_trait_{i}"
            env_col = f"env_trait_{i}"

            if gene_col in results.columns and env_col in results.columns:
                results[f"mixed_trait_{i}"] = (
                    results[gene_col] * results[env_col]
                )

    return results


def train_and_test(
        model_name:ModelName,
        num_traits:int,
        subset:Subset,
        loss_metric:str,
        make_plots:bool=True,
        show_plots:bool=False,
        standardize_gr:bool=False,
        top_genes:int|None=None,
        model_inputs:dict={},
        specification_path:str|None=None,
        loaded_data:Data|None=None,
        seed:int=0,
        print_msgs:bool=False,
    ):
    """Train and test a model. Output predictions are saved to ./outputs under the relevant directory
    specification_path is just for use in run_many.py
    """
    specification = specification_path or f"{model_name}/{num_traits}_traits/{subset}/loss_metric"
    output_dir = f"./outputs/{specification}"
    plot_dir = f"./plots/{specification}"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    # handle if num_traits, seed, loss_metric were also passed in as model_inputs 
    for param, value in {"num_traits":num_traits, "seed":seed, "loss_metric":loss_metric}.items():
        if param in model_inputs:
            if model_inputs[param] != value:
                raise ValueError(
                    f"{param} ({value}) does not match model_inputs['{param}'] ({model_inputs['param']})")
            else:
                del model_inputs[param]
    
    # TODO: handle multiple splitting (group10) with baumstark_only
    data = None
    if loaded_data is None:
        data = load_data(subset)
    else:
        data = loaded_data
    split = split_and_preprocess(
        data=data,
        split_scheme="split80",  # TODO: Choose this based on subset (split80 usually, group10 for baumstark)
        fold=0,
        top_genes=top_genes,
        standardize_gr=standardize_gr,
        )

    model_class = model_class_from_name(model_name)
    model = model_class(num_traits=num_traits, seed=0, loss_metric=loss_metric, **model_inputs)
    model, train_results = train(
        model=model,
        X_gene_tr=split.X_gene_tr,
        X_env_tr=split.X_env_tr,
        y_tr=split.y_tr,
        num_traits=num_traits)
    test_results = test(
        model=model,
        X_gene_te=split.X_gene_te,
        X_env_te=split.X_env_te,
        y_te=split.y_te,
        num_traits=num_traits)
    train_df = data.info.iloc[split.train]
    test_df = data.info.iloc[split.test]
    train_results["experiment"] = train_df["experiment"]
    train_results["lab"] = train_df["lab"]
    train_results.insert(0, "sample_index", split.train)
    test_results["experiment"] = test_df["experiment"]
    test_results["lab"] = test_df["lab"]
    test_results.insert(0, "sample_index", split.test)

    train_metrics = metrics(train_results["actual"],train_results["predicted"])
    test_metrics = metrics(test_results["actual"],test_results["predicted"])
    if print_msgs:
        print("Training Metrics:",train_metrics)
        print("Testing Metrics:", test_metrics)

    train_results.to_csv(f"{output_dir}/train_predictions.csv")
    test_results.to_csv(f"{output_dir}/test_predictions.csv")

    if make_plots:
        if num_traits == 2:
            plots_for_2_traits(
                train_results=train_results,
                test_results=test_results,
                show=show_plots,
                plot_dir=plot_dir)

        usual_plots(
            train_results=train_results,
            test_results=test_results,
            show=show_plots,
            plot_dir=plot_dir)
        # loss_history_plots(
        #     train_history=train_history,
        #     test_history=test_history,
        #     show_plots=show_plots,
        #     plot_dir=plot_dir
        # )
    return train_metrics, test_metrics


if __name__ == "__main__":
    main()
