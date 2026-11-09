from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[2]

source = root / "results/splits/baumstark_assignments.csv"
output = root / "data/baumstark_group_splits.csv"

df = pd.read_csv(source)

# Confirm that all replicates have the same fold.
assert (
    df.groupby("Experiment")["group10"].nunique() == 1
).all(), "An experiment appears in multiple folds!"

experiments = df[
    ["Experiment", "group10"]
].drop_duplicates()

rows = []

for fold in sorted(experiments["group10"].unique()):
    for _, record in experiments.iterrows():
        rows.append({
            "fold": int(fold),
            "experiment": record["Experiment"],
            "split": (
                "test"
                if record["group10"] == fold
                else "train"
            )
        })

out = pd.DataFrame(rows)
out.to_csv(output, index=False)

print(f"Saved: {output}")
print(f"Experiments: {len(experiments)}")
print(f"Folds: {out['fold'].nunique()}")

