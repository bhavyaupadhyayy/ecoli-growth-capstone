
import argparse
from pathlib import Path
import pandas as pd
from main import metrics

ap = argparse.ArgumentParser()
ap.add_argument(
    "-f", "--folder", type=str, required=True,
    help="Name of the experiment folder to analyze. should be something like 'experiment_0'")
ap.add_argument(
    "-r", "--re-find", action="store_true",
    help="Whether to refind the best ones or use the stored best")
args = ap.parse_args()

ROOT_DIR = Path(f"./outputs/{args.folder}/bi_encoder")
RE_FIND = args.re_find

def evaluate_experiments(root_dir):
    all_results = []

    # Find all directories containing prediction CSVs
    for train_file in root_dir.rglob("train_predictions.csv"):
        experiment_dir = train_file.parent
        test_file = experiment_dir / "test_predictions.csv"

        if not test_file.exists():
            print(f"Skipping {experiment_dir}: missing test_predictions.csv")
            continue

        # Read predictions
        train_results = pd.read_csv(train_file, index_col=0)
        test_results = pd.read_csv(test_file, index_col=0)

        # Calculate metrics
        train_metrics = metrics(
            train_results["actual"],
            train_results["predicted"]
        )

        test_metrics = metrics(
            test_results["actual"],
            test_results["predicted"]
        )

        # Prefix metric names
        results = {
            **{f"train_{name}": value
               for name, value in train_metrics.items()},
            **{f"test_{name}": value
               for name, value in test_metrics.items()},
        }

        # Preserve the full relative path for distinguishing experiments
        results["settings"] = str(
            experiment_dir.relative_to(root_dir)
        )

        all_results.append(results)

    return pd.DataFrame(all_results)


top_5_test_r, top_5_test_mse, top_5_test_mape = None, None, None
if RE_FIND:
    # Evaluate all experiments
    all_metrics = evaluate_experiments(ROOT_DIR)

    # Sort and display top 5 experiments
    top_5_test_r = all_metrics.nlargest(5, "test_r")
    top_5_test_mse = all_metrics.nsmallest(5, "test_mse")
    top_5_test_mape = all_metrics.nsmallest(5, "test_mape")
    all_metrics.to_csv(f"{args.folder}/experiment_metrics.csv", index=False)
    top_5_test_r.to_csv(f"{args.folder}/top_5_test_r.csv", index=False)
    top_5_test_mse.to_csv(f"{args.folder}/top_5_test_mse.csv", index=False)
    top_5_test_mape.to_csv(f"{args.folder}/top_5_test_mape.csv", index=False)
else:
    all_metrics = pd.read_csv(f"{args.folder}/experiment_metrics.csv")
    top_5_test_r = pd.read_csv(f"{args.folder}/top_5_test_r.csv")
    top_5_test_mse = pd.read_csv(f"{args.folder}/top_5_test_mse.csv")
    top_5_test_mape = pd.read_csv(f"{args.folder}/top_5_test_mape.csv")


# Select the best experiment for each metric
best_results = {
    "Best test R": top_5_test_r.iloc[0],
    "Best test MSE": top_5_test_mse.iloc[0],
    "Best test MAPE": top_5_test_mape.iloc[0],
}

print("\n========== BEST EXPERIMENTS ==========")

for title, result in best_results.items():
    # Build path relative to src/
    experiment_path =  ROOT_DIR / result["settings"]

    print(f"\n{title}")
    print("-" * 50)
    print(f"\tExact path: {experiment_path}")
    print(f"\tTest R: {result['test_r']}")
    print(f"\tTest MSE: {result['test_mse']}")
    print(f"\tTest MAPE: {result['test_mape']}")
    print(f"\tTrain R: {result['train_r']}")
    print(f"\tTrain MSE: {result['train_mse']}")
    print(f"\tTrain MAPE: {result['train_mape']}")
