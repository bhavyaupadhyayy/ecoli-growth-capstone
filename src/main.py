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
--top-genes (-g): how many genes to use during training (uses the top N genes best for prediction)
--no-plots: don't create plots if --no-plots is specified
--plot-traits: whether to make the trait-vs-gr plots. These are only plotted if --traits=2.
--show-plots: display plots if --show-plots is specified (will not show anything if --no-plots)
"""
import os
import argparse
import numpy as np
import pandas as pd
from typing import get_args

from plot import plots_for_2_traits, plot_scatter
from preprocess import Subset, load_data, split_and_preprocess
from models.model_list import ModelName, model_class_from_name
from models.literals import LossType
from preprocess import Data, SplitScheme


def main():
    model_names = get_args(ModelName)
    subsets = get_args(Subset)
    split_schemes = get_args(SplitScheme)
    loss_types = get_args(LossType)
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", type=str, required=True, choices=model_names,
                    help="Name of the model to use.")
    ap.add_argument("-t", "--traits", type=int, required=True,
                    help="How many hidden traits the model should learn, e.g. 3")
    ap.add_argument("-d", "--dataset", type=str, required=True, choices=subsets,
                    help="Which dataset (subset) to use.")
    ap.add_argument("--split-scheme", type=str, default=None, choices=split_schemes,
                    help="Train/test splitting scheme")
    ap.add_argument("-l", "--loss", type=str, default="mse", choices=loss_types,
                    help="Type of loss the model should use during training.")
    ap.add_argument("-g", "--top-genes", type=int,
                    help="Only use the top N genes correlated with growth rate during training/evaluation")
    ap.add_argument("--no-plots", action="store_true",
                    help="If specified, will not create any plots")
    ap.add_argument("--plot-traits", action="store_true",
                    help="If specified (and --traits=2), creates plots of traits vs growth rate")
    ap.add_argument("--show-plots", action="store_true",
                    help="whether to display plots. If specified, will show several plots.")
    args = ap.parse_args()

    validate_inputs(
        model_name=args.model,
        num_traits=args.traits,
        subset=args.dataset,
        loss_metric=args.loss,
        split_scheme=args.split_scheme,
    )

    train_and_test(
        model_name=args.model,
        num_traits=args.traits,
        subset=args.dataset,
        loss_metric=args.loss,
        split_scheme=args.split_scheme,
        make_plots=not args.no_plots,
        plot_traits=args.plot_traits,
        show_plots=args.show_plots,
        top_genes=args.top_genes,
    )

def validate_inputs(
        model_name,
        num_traits,
        subset,
        loss_metric,
        split_scheme):
    models = get_args(ModelName)
    subsets = get_args(Subset)
    loss_metrics = get_args(LossType)
    split_schemes = get_args(SplitScheme)
    model_msg = f"model ({model_name}) must be one of the following: {models}"
    dataset_msg = f"dataset ({subset}) must be one of the following: {subsets}"
    loss_msg = f"loss_metric ({loss_metric}) must be one of the following: {loss_metrics}"
    traits_msg = f"traits must be > 0 but was {num_traits}"
    split_scheme_msg = f"split_scheme ({split_scheme}) must be None or one of the following: {split_schemes}"
    assert model_name in models, model_msg
    assert subset in subsets, dataset_msg
    assert loss_metric in loss_metrics, loss_msg
    assert (split_scheme is None) or (split_scheme in split_schemes), split_scheme_msg
    assert num_traits > 0, traits_msg

def metrics(y_true, y_pred, slow_grower_limit=0.25, round_digits=3):
    y_true = np.asarray(y_true, dtype=float).flatten()
    y_pred = np.asarray(y_pred, dtype=float).flatten()

    r = np.corrcoef(y_true, y_pred)[0, 1]

    r_squared = 1 - (
        np.sum((y_true - y_pred) ** 2) /
        np.sum((y_true - y_true.mean()) ** 2)
    )

    positive_preds = np.clip(y_pred, 1e-3, None)
    positive_truths = np.clip(y_true, 1e-3, None)

    ratio = (
        np.maximum(positive_preds, y_true) /
        np.minimum(positive_preds, y_true)
    )

    slow_growers = y_true < slow_grower_limit
    mae_slow_growers = (
        np.mean(np.abs(y_true[slow_growers] - y_pred[slow_growers]))
        if np.any(slow_growers) else np.nan
    )
    return {
        "R2": round(float(r_squared), round_digits),
        "r": round(float(r), round_digits),
        "geo_ratio_err": round(float(np.exp(np.mean(np.log(ratio)))), round_digits),
        "within_1_5x": round(float(np.mean(ratio <= 1.5)), round_digits),
        "mse": round(float(np.mean((y_true-y_pred)**2)), round_digits),
        "mape": round(float(np.mean(np.abs(y_pred-y_true)/positive_truths)), round_digits),
        "mae": round(float(np.mean(np.abs(y_true - y_pred))),round_digits),
        "mae_slow_growers":mae_slow_growers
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
        split_scheme:SplitScheme|None = None,
        make_plots:bool=True,
        plot_traits:bool=False,
        show_plots:bool=False,
        top_genes:int|None=None,
        model_inputs:dict={},
        specification_path:str|None=None,
        loaded_data:Data|None=None,
        seed:int=0,
        print_msgs:bool=True,
    ):
    """Train and test a model. Output predictions are saved to ./outputs under the relevant directory
    specification_path is just for use in run_many.py
    """
    if split_scheme is None:
        split_scheme = "group10" if subset=="baumstark" else "split80"
    validate_inputs(
        model_name=model_name,
        num_traits=num_traits,
        subset=subset,
        loss_metric=loss_metric,
        split_scheme=split_scheme,
    )
    specification = specification_path or f"{model_name}/{num_traits}_traits/{subset}/{split_scheme}/{loss_metric}"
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
    
    # Validate data-loading requirements
    if split_scheme == "group10" and loaded_data is not None:
        raise ValueError(
            "loaded_data must be None when using group10. "
            "The data must be loaded internally."
        )
    if split_scheme != "group10" and subset == "baumstark":
        print(f"WARNING: baumstark subset should be run with split_scheme='group10', not '{split_scheme}'.")
        answer = input("Would you like to change it to group10? (y/n)")
        if answer.lower() not in ("n", "no"):
            split_scheme = "group10"

    # Load data
    if loaded_data is None:
        data = load_data(subset)
    else:
        data = loaded_data

    # Choose folds
    folds = range(10) if split_scheme == "group10" else [0]
    model_class = model_class_from_name(model_name)

    all_train_results = []
    all_test_results = []
    all_train_metrics = []

    for fold in folds:

        # Create train/test split
        split = split_and_preprocess(
            data=data,
            split_scheme=split_scheme,
            fold=fold,
            top_genes=top_genes,
        )
        # Create a new model for every fold
        model = model_class(
            num_traits=num_traits,
            seed=seed,
            loss_metric=loss_metric,
            **model_inputs
        )
        # Train
        model, train_results = train(
            model=model,
            X_gene_tr=split.X_gene_tr,
            X_env_tr=split.X_env_tr,
            y_tr=split.y_tr,
            num_traits=num_traits
        )
        # Test
        test_results = test(
            model=model,
            X_gene_te=split.X_gene_te,
            X_env_te=split.X_env_te,
            y_te=split.y_te,
            num_traits=num_traits
        )
        # Attach sample metadata
        train_df = data.info.iloc[split.train]
        test_df = data.info.iloc[split.test]
        train_results["experiment"] = train_df["experiment"].to_numpy()
        train_results["lab"] = train_df["lab"].to_numpy()
        train_results.insert(0, "row", split.train)
        test_results["experiment"] = test_df["experiment"].to_numpy()
        test_results["lab"] = test_df["lab"].to_numpy()
        test_results.insert(0, "row", split.test)
        # Record fold number
        train_results["fold"] = fold
        test_results["fold"] = fold
        # Attach train/test labels
        train_results["set"] = "train"
        test_results["set"] = "test"
        # Calculate metrics for this fold
        fold_train_metrics = metrics(
            train_results["actual"],
            train_results["predicted"]
        )
        fold_test_metrics = metrics(
            test_results["actual"],
            test_results["predicted"]
        )
        all_train_metrics.append(fold_train_metrics)
        all_train_results.append(train_results)
        all_test_results.append(test_results)
        if print_msgs:
            if len(folds) > 1:
                print(f"\nFold {fold}")
                print("Training Metrics:", fold_train_metrics)
                print("Testing Metrics:", fold_test_metrics)
            else:
                print("Training metrics:")
                for label, metric in fold_train_metrics.items():
                    print(f"\t{label}: {metric}")
                print("Testing metrics")
                for label, metric in fold_test_metrics.items():
                    print(f"\t{label}: {metric}")
        # Save individual fold results
        if split_scheme == "group10":
            fold_output_dir = f"{output_dir}/fold_{fold}"
            fold_plot_dir = f"{plot_dir}/fold_{fold}"
        else:
            fold_output_dir = output_dir
            fold_plot_dir = plot_dir

        os.makedirs(fold_output_dir, exist_ok=True)
        os.makedirs(fold_plot_dir, exist_ok=True)

        train_results.to_csv(
            f"{fold_output_dir}/train_predictions.csv",
            index=False
        )

        test_results.to_csv(
            f"{fold_output_dir}/test_predictions.csv",
            index=False
        )

        # Generate plots
        if make_plots:
            if num_traits == 2 and hasattr(model, "trait_values") and plot_traits:
                plots_for_2_traits(
                    train_results=train_results,
                    test_results=test_results,
                    show=show_plots,
                    plot_dir=fold_plot_dir
                )
    # Combine training and test predictions from all folds
    combined_train = pd.concat(all_train_results, ignore_index=True)
    combined_test = pd.concat(all_test_results, ignore_index=True)
    combined_predictions = pd.concat(
        [combined_train, combined_test],
        ignore_index=True
    )
    combined_predictions = combined_predictions[
        ["row", "set", "actual", "predicted", "fold"]
    ]
    combined_predictions.to_csv(
        f"{output_dir}/predictions.csv",
        index=False
    )
    # Aggregate training metrics across folds
    train_metrics = {
        key: round(float(np.mean([m[key] for m in all_train_metrics])),3)
        for key in all_train_metrics[0]
    }
    # Calculate test metrics on all held-out predictions together
    test_metrics = metrics(
        combined_test["actual"],
        combined_test["predicted"]
    )

    if print_msgs and (len(folds) > 1):
        print("\nFinal results")
        print("Mean Training Metrics:", train_metrics)
        print("Combined Held-out Metrics:", test_metrics)
        print("Total held-out predictions:", len(combined_test))
    if make_plots:
        model_title = get_model_title(model_name)
        plot_scatter(
            combined_predictions=combined_predictions,
            show=show_plots, plot_dir=fold_plot_dir,
            title=f"{model_title} Predictions")

    return train_metrics, test_metrics

def get_model_title(model_name:str):
    model_titles = {
        "bi_encoder":"Bi-Encoder",
        "bi_piecewise":"Bi-Piecewise",
        "bilinear_piecewise":"Bilinear Piecewise",
        # Bilinear Models
        "bilinear_gd":"Bilinear GD",
        "bilinear_als": "Bilinear ALS",
        # Baseline Models
        "predict_mean": "Mean Baseline",
        # Tabular Foundation models
        "tab_dpt": "TabDPT",
        "tab_pfn": "TabPFN",
        "mitra": "Mitra"
    }
    if model_name in model_titles:
        return model_titles[model_name]
    # If model name is unknown, create its title manually
    model_words = [word.title() for word in model_name.split("_")]
    title = ""
    if model_words[0] == "Bi" and len(model_words) > 1:
        title = f"{model_words[0]}-{model_words[1]}"
        if len(model_words) > 2:
            title += " " + " ".join(model_words[2:])
    else:
        title = " ".join(model_words)
    return title

if __name__ == "__main__":
    main()
