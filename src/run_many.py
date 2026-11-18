"""
Run an experiment of a permutation of training and model settings.
Edit the following variables to suit your run:
    - subsets, models, traits, model_input_settings
"""
import os
import json
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import torch
import pandas as pd
from main import train_and_test, load_data

# TODO: add parallelized running of multiple training permutations
using_gpu = torch.cuda.is_available()

# =============================
#       Settings (edit)
# =============================
subsets = (
    "all",
    "baumstark",
    "no_baumstark",
    # "mg1655",
    # "mg1655_no_baumstark",
)
models = (
    "bi_encoder"
    # "bilinear_gd",
    # "bilinear_als",
    # "bilinear_annealing_us",
),
traits = (
    2,
    3,
    4
)

model_input_settings = {
    "bi_encoder":{
        "num_epochs": (
            100,
            500,
            1000,
            5000,
        ),
        "gene_hidden_layer_sizes": (
            [0.5],
            [0.3],
            # [0.1],
            [0.5, 0.1],
            [0.5, 0.3],
            [0.8, 0.5, 0.3],
            # [0.5, 0.3, 0.1],
        ),
        "env_hidden_layer_sizes": (
            # [0.5],
            [0.3],
            [0.1],
            [0.5, 0.3],
            [0.3, 0.1],
        ),
        "gene_regularization": (
            0.001,
            0.0001,
            # 0.00001,
        ),
        "env_regularization": (
            0.1,
            0.01,
            0.001,
        ),
        "activation": (
            "relu",
            "tanh",
            "sigmoid",
        ),
        "loss_metric": (
            "mape",
            "mse"
        ),
        "print_msgs": (False,)
    },
}



# ============================
#    Running (do not edit)
# ============================
EXPERIMENT_DIR = None
def create_folders():
    """Create experiment outputs and plots folders and write an experiment.json file outlining experiment parameters"""
    specifications = []
    for model in models:
        for num_traits in traits:
            for subset in subsets:
                spec = f"{model}/{num_traits}_traits/{subset}"
                specifications.append(spec)
    # create folders
    i = _next_experiment_i()
    output_base = f"./outputs/experiment_{i}"
    for specification in specifications:
        output_dir = f"{output_base}/{specification}"
        plot_dir = f"./plots/experiment_{i}/{specification}"
        os.makedirs(output_dir, exist_ok=False)
        os.makedirs(plot_dir, exist_ok=False)
    # Create json file explaining experiment
    experiment = {
        "subsets": subsets,
        "models": models,
        "traits": traits,
        "model_input_settings": model_input_settings 
    }
    with open(f"{output_base}/experiment.json", "w", encoding="utf-8") as file:
        json.dump(experiment, file)

def _next_experiment_i():
    """Find the first unused experiment number (by directory)"""
    i = 0
    while True:
        output_base = f"./outputs/experiment_{i}"
        plot_base = f"./plots/experiment_{i}"
        experiment_file = f"./outputs/experiment_{i}/experiment.json"
        if not any (os.path.exists(path) for path in (output_base, plot_base, experiment_file)):
            break
        i += 1
    global EXPERIMENT_DIR
    EXPERIMENT_DIR = f"experiment_{i}"
    return i



def run_single(args):
    """run a single experiment"""
    model_name, num_traits, subset, model_inputs, experiment_dir, loaded_data = args
    loss_metric = model_inputs["loss_metric"]
    settings = "__".join([f"{key}_{value}" for key, value in model_inputs.items()])
    specification = f"{model_name}/{num_traits}_traits/{subset}/{loss_metric}/{settings}"
    train_metrics, test_metrics = train_and_test(
        model_name=model_name,
        num_traits=num_traits,
        subset=subset,
        loss_metric=loss_metric,
        make_plots=False,
        show_plots=False,
        model_inputs=model_inputs,
        specification_path=f"{experiment_dir}/{specification}",
        loaded_data=loaded_data,
        print_msgs=False,
    )
    results = {
        "model": model_name,
        "num_traits": num_traits,
        "subset": subset,
    }
    results.update(
        {
            **model_inputs,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        }
    )

    return results


def run_many():
    """Run multiple experiments"""
    experiments = []

    for subset in subsets:
        loaded_data = load_data(subset, print_msgs=False)
        for model_name, settings in model_input_settings.items():
            model_input_permutations = permute(settings)
            for num_traits in traits:
                for model_inputs in model_input_permutations:
                    experiments.append(
                        (model_name, num_traits, subset, model_inputs, EXPERIMENT_DIR, loaded_data)
                    )
    print(f"Running {len(experiments)} experiments")
    if using_gpu:
        # Run experiments sequentially on a GPU
        results = [run_single(experiment) for experiment in experiments]
    else:
        # Run experiments in parallel across many CPUs
        max_workers = min(os.cpu_count(), 8)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
             results = list(executor.map(run_single, experiments))

    df = pd.DataFrame(results)
    results_path = f"./outputs/{EXPERIMENT_DIR}/results.csv"
    df.to_csv(results_path, index=False)
    print(f"Saved experiment results to {results_path}")
    print(df)


def permute(inputs):
    """Given a dictionary of string:tuple, return a tuple of dictionary permutations"""
    keys = inputs.keys()
    values = inputs.values()
    return tuple(
        dict(zip(keys, combination))
        for combination in product(*values)
    )

if __name__ == "__main__":
    create_folders()
    run_many()
