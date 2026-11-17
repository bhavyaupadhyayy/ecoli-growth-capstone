import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from model import load, BilinearGD


def metrics(y_true, y_pred):
    """Calculate metrics in the original growth-rate units.
    Make sure y_true and y_pred are not standardized/scaled.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    r = np.corrcoef(y_true, y_pred)[0, 1]
    r_squared = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    positive_preds = np.clip(y_pred, 1e-3, None)
    ratio = np.maximum(positive_preds, y_true) / np.minimum(positive_preds, y_true)
    return {
        "R2": round(float(r_squared), 3),
        "r": round(float(r), 3),
        "geo_ratio_err": round(float(np.exp(np.mean(np.log(ratio)))), 3),
        "within_1_5x": round(float(np.mean(ratio <= 1.5)), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="Path to Merged_Data_5.csv", default="../data/Merged_Data_5.csv")
    ap.add_argument("--all-strains", action="store_true")
    ap.add_argument("--baumstark-only", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--traits", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--output-dir", type=str, default="./model_data")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df, X_gene, X_env, y = load(
        args.csv,
        mg1655_only=not args.all_strains,
        baumstark_only=args.baumstark_only,
        clean_lab_name=True
        )
    groups = df["Experiment"].astype(str).values
    tr, te = None, None
    if len(set(groups)) > 1:
        tr, te = next(GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=args.seed
        ).split(X_gene, y, groups))
    else:
        print("Only one group:", groups[0], "--> doing a normal 80/20 split by samples")
        tr, te = train_test_split(
            np.arange(len(X_gene)),
            test_size=0.2,
            random_state=args.seed
    )

    model = BilinearGD(num_traits=args.traits, seed=args.seed,
                       num_epochs=args.epochs).fit(X_gene[tr], X_env[tr], y[tr])
    
    p_tr = model.predict(X_gene[tr], X_env[tr])
    df_tr = model.trait_values
    p_te = model.predict(X_gene[te], X_env[te])
    df_te = model.trait_values

    # save trait values, predicted, and truth values for each sample in train and test
    for i in range(1, args.traits+1):
        df_tr[f"mixed_trait_{i}"] = df_tr[f"gene_trait_{i}"] * df_tr[f"env_trait_{i}"]
    df_tr["experiment"] = groups[tr]
    df_tr["predicted"] = p_tr
    df_tr["actual"] = list(y[tr])
    df_tr.insert(0, "sample_index", tr)

    for i in range(1, args.traits+1):
        df_te[f"mixed_trait_{i}"] = df_te[f"gene_trait_{i}"] * df_te[f"env_trait_{i}"]
    df_te["experiment"] = groups[te]
    df_te["predicted"] = p_te
    df_te["actual"] = list(y[te])
    df_te.insert(0, "sample_index", te)

    # print metrics
    print(f"Strains: {'all' if args.all_strains else 'MG1655'}")
    print(f"Train: {len(tr)} samples / {len(np.unique(groups[tr]))} experiments")
    print(f"Test:  {len(te)} samples / {len(np.unique(groups[te]))} experiments")
    print("Train Metrics:", metrics(y[tr], p_tr))
    print("Test Metrics:", metrics(y[te], p_te))
    print("Final training loss:", round(model.loss_history[-1], 3))


    df_tr.to_csv(f"{args.output_dir}/train_predictions.csv", index=False)
    df_te.to_csv(f"{args.output_dir}/test_predictions.csv", index=False)
    print(f"Saved train_predictions.csv and test_predictions.csv in {args.output_dir}")



    plt.figure(figsize=(7, 7))
    plt.scatter(
        y[tr].flatten(),
        p_tr.flatten(),
        alpha=0.6,
        color="steelblue"
    )

    lims = [
        min(y[tr].min(), p_tr.min()),
        max(y[tr].max(), p_tr.max())
    ]

    plt.plot(lims, lims, "k--", linewidth=1.5, label="Perfect prediction")

    plt.xlim(lims)
    plt.ylim(lims)

    plt.xlabel("Actual Growth Rate")
    plt.ylabel("Predicted Growth Rate")
    plt.title("Training Set: Predicted vs Actual Growth Rates")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("train_predicted_vs_actual.png", dpi=300)
    if args.plot:
        plt.show()
    else:
        plt.close()








    plt.figure(figsize=(7, 7))

    plt.scatter(
        y[te].flatten(),
        p_te.flatten(),
        alpha=0.6,
        color="darkorange"
    )

    lims = [
        min(y[te].min(), p_te.min()),
        max(y[te].max(), p_te.max())
    ]

    plt.plot(lims, lims, "k--", linewidth=1.5, label="Perfect prediction")

    plt.xlim(lims)
    plt.ylim(lims)

    plt.xlabel("Actual Growth Rate")
    plt.ylabel("Predicted Growth Rate")
    plt.title("Test Set: Predicted vs Actual Growth Rates")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("test_predicted_vs_actual.png", dpi=300)
    if args.plot:
        plt.show()
    else:
        plt.close()



    plt.figure(figsize=(8, 7))

    plt.scatter(
        y[tr], p_tr,
        alpha=0.5,
        label="Training",
        color="steelblue"
    )

    plt.scatter(
        y[te], p_te,
        alpha=0.7,
        label="Test",
        color="darkorange"
    )

    # Perfect prediction reference line
    all_values = np.concatenate([y[tr], y[te], p_tr, p_te])
    lims = [
        np.nanmin(all_values),
        np.nanmax(all_values)
    ]

    plt.plot(
        lims, lims,
        "k--",
        linewidth=1.5,
        label="Perfect prediction"
    )

    plt.xlim(lims)
    plt.ylim(lims)

    plt.xlabel("Actual Growth Rate")
    plt.ylabel("Predicted Growth Rate")
    plt.title("Predicted vs Actual Growth Rates")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig("predicted_vs_actual.png", dpi=300)
    if args.plot:
        plt.show()
    else:
        plt.close()

if __name__ == "__main__":
    main()
