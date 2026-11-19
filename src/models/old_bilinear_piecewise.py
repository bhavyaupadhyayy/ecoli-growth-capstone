"""
Approach 2a: Bilinear model with piecewise connection.
Extends the team's Bilinear ALS model by connecting the mixed trait interaction (z)
to growth rate via a continuous piecewise / logistic function.

Evaluated on the team's standard 10 held-out-experiment folds (GroupKFold over Experiment).
Writes:
  results/approach2a/piecewise_results.json
  figures/approach2a_scatter.png
  figures/approach2a_piecewise_curves.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import BilinearALS, load
from labcolors import color, lab_name


# -------------------------------------------------------------
# 1. Non-Saturating Piecewise & Hill Activation Layers
# -------------------------------------------------------------
class LeakyPiecewiseLayer(nn.Module):
    """
    Continuous 3-regime piecewise spline with leaky slopes at boundaries.
    Guarantees non-zero gradients across the entire real domain.
    """
    def __init__(self, init_z_low=-0.5, init_z_high=0.5, init_ymin=0.15, init_ymax=1.4, leak=0.05):
        super().__init__()
        self.z_low = nn.Parameter(torch.tensor(float(init_z_low)))
        self.delta_z = nn.Parameter(torch.tensor(float(init_z_high - init_z_low)))
        self.mu_min = nn.Parameter(torch.tensor(float(init_ymin)))
        self.delta_mu = nn.Parameter(torch.tensor(float(init_ymax - init_ymin)))
        self.leak = leak

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_l = self.z_low
        z_h = self.z_low + torch.clamp(torch.abs(self.delta_z), min=0.1)
        y_min = torch.clamp(self.mu_min, min=0.02)
        y_max = y_min + torch.clamp(torch.abs(self.delta_mu), min=0.2)

        main_slope = (y_max - y_min) / (z_h - z_l)
        leak_slope = self.leak * main_slope

        # Continuous leaky piecewise segments
        left = y_min + leak_slope * (z - z_l)
        mid = y_min + main_slope * (z - z_l)
        right = y_max + leak_slope * (z - z_h)

        return torch.where(z < z_l, left, torch.where(z > z_h, right, mid))


class SmoothHillLayer(nn.Module):
    """Continuous 4-parameter logistic/Hill activation curve."""
    def __init__(self, init_ymin=0.15, init_ymax=1.4):
        super().__init__()
        self.mu_min = nn.Parameter(torch.tensor(float(init_ymin)))
        self.delta_mu = nn.Parameter(torch.tensor(float(init_ymax - init_ymin)))
        self.k = nn.Parameter(torch.tensor(1.5))
        self.z0 = nn.Parameter(torch.tensor(0.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        y_min = torch.clamp(self.mu_min, min=0.02)
        y_max = y_min + torch.clamp(torch.abs(self.delta_mu), min=0.2)
        return y_min + (y_max - y_min) * torch.sigmoid(self.k * (z - self.z0))


class DifferentiableApproach2a(nn.Module):
    def __init__(self, num_genes: int, num_env: int, num_traits: int = 1, activation: str = "piecewise"):
        super().__init__()
        self.num_traits = num_traits
        self.num_env = num_env

        # Linear trait projections (G and E)
        self.G = nn.Linear(num_genes, num_traits, bias=False)
        if num_env > 0:
            self.E = nn.Linear(num_env, num_traits, bias=False)
        else:
            self.E_const = nn.Parameter(torch.ones(1, num_traits))

        self.scale = nn.Parameter(torch.tensor(1500.0))
        self.activation_type = activation
        if activation == "hill":
            self.connection = SmoothHillLayer()
        else:
            self.connection = LeakyPiecewiseLayer()

    def warm_start_from_als(self, als_model: BilinearALS):
            """Initializes weights directly from fitted BilinearALS parameters."""
            with torch.no_grad():
                if hasattr(als_model, "G") and als_model.G is not None:
                    g_arr = np.asarray(als_model.G, dtype=np.float32)
                    # Ensure shape is (num_traits, num_features)
                    if g_arr.shape[0] != self.num_traits and g_arr.shape[1] == self.num_traits:
                        g_arr = g_arr.T
                    
                    # If ALS has 4190 features (4189 genes + 1 bias/intercept), slice to 4189
                    if g_arr.shape[1] > self.G.in_features:
                        g_arr = g_arr[:, :self.G.in_features]
                    
                    self.G.weight.copy_(torch.tensor(g_arr, dtype=torch.float32))

                if self.num_env > 0 and hasattr(als_model, "E") and als_model.E is not None:
                    e_arr = np.asarray(als_model.E, dtype=np.float32)
                    if e_arr.shape[0] != self.num_traits and e_arr.shape[1] == self.num_traits:
                        e_arr = e_arr.T
                    
                    # Slice if environment matrix also has an appended intercept
                    if e_arr.shape[1] > self.E.in_features:
                        e_arr = e_arr[:, :self.E.in_features]
                    
                    self.E.weight.copy_(torch.tensor(e_arr, dtype=torch.float32))

    def get_z(self, x_gene: torch.Tensor, x_env: torch.Tensor) -> torch.Tensor:
        tg = self.G(x_gene)
        te = self.E(x_env) if self.num_env > 0 else self.E_const.expand(x_gene.size(0), -1)
        z = torch.sum(tg * te, dim=-1) / torch.clamp(self.scale, min=1.0)
        return z

    def forward(self, x_gene: torch.Tensor, x_env: torch.Tensor) -> torch.Tensor:
        z = self.get_z(x_gene, x_env)
        return self.connection(z)


# -------------------------------------------------------------
# 2. Evaluation & Optimization
# -------------------------------------------------------------
def summ(ys, p):
    p = np.asarray(p, float)
    ok = p > 0
    ratio = np.where(ok, np.maximum(p, ys) / np.where(ok, np.minimum(p, ys), 1), np.inf)
    r = float(np.corrcoef(ys, p)[0, 1]) if np.std(p) > 1e-9 else 0.0
    rmse = float(np.sqrt(np.mean((ys - p) ** 2)))
    return dict(
        r=round(r, 3),
        rmse=round(rmse, 3),
        within_1_5x=round(float((ratio <= 1.5).mean()), 3),
        outliers=int((ratio > 1.5).sum()),
        n=int(len(ys)),
        pred_min=round(float(p.min()), 3),
        pred_max=round(float(p.max()), 3)
    )


def compute_sample_weights(y):
    """Regime-balanced inverse weights."""
    weights = np.ones_like(y, dtype=float)
    slow = y < 0.3
    fast = y > 0.8
    mid = ~(slow | fast)
    n = len(y)
    if slow.sum() > 0:
        weights[slow] = n / (3.0 * slow.sum())
    if mid.sum() > 0:
        weights[mid] = n / (3.0 * mid.sum())
    if fast.sum() > 0:
        weights[fast] = n / (3.0 * fast.sum())
    return weights / weights.mean()


def train_fold(X_tr, Y_tr, y_tr, X_te, Y_te, k_traits=1, activation="piecewise", epochs=100, lr=0.002, wd=1e-3):
    device = torch.device("cpu")
    num_genes = X_tr.shape[1]
    num_env = Y_tr.shape[1]

    # Fit ALS warm-start first
    als = BilinearALS(k=k_traits, lam_g=100.0, lam_e=1.0)
    als.fit(X_tr, Y_tr, y_tr)

    model = DifferentiableApproach2a(num_genes, num_env, k_traits, activation=activation).to(device)
    model.warm_start_from_als(als)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    tx_tr = torch.tensor(X_tr, dtype=torch.float32, device=device)
    ty_tr = torch.tensor(Y_tr, dtype=torch.float32, device=device)
    tgt_tr = torch.tensor(y_tr, dtype=torch.float32, device=device)
    w_tr = torch.tensor(compute_sample_weights(y_tr), dtype=torch.float32, device=device)

    tx_te = torch.tensor(X_te, dtype=torch.float32, device=device)
    ty_te = torch.tensor(Y_te, dtype=torch.float32, device=device)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        preds = model(tx_tr, ty_tr)
        log_preds = torch.log(torch.clamp(preds, min=1e-3))
        log_tgt = torch.log(torch.clamp(tgt_tr, min=1e-3))
        loss = torch.mean(w_tr * (log_preds - log_tgt) ** 2)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

    model.eval()
    with torch.no_grad():
        oof_preds = model(tx_te, ty_te).cpu().numpy()

    return np.clip(oof_preds, 0.02, 2.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="all", choices=["all", "baumstark", "nobaum"])
    parser.add_argument("--activation", default="piecewise", choices=["piecewise", "hill"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.002)
    args = parser.parse_args()

    out_dir = ROOT / "results" / "approach2a"
    fig_dir = ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    data_file = ROOT / "data" / "Merged_Data_5.csv"
    D, X, Y, y = load(str(data_file), mg1655_only=False)
    labs = lab_name(D["GEO.accession"])
    exp = D["Experiment"].values

    if args.subset == "baumstark":
        mask = (labs == "Baumstark").values
    elif args.subset == "nobaum":
        mask = (D["Strain"] == "MG1655").values & (labs != "Baumstark").values
    else:
        mask = np.ones(len(y), dtype=bool)

    X_sub, Y_sub, y_sub, exp_sub = X[mask], Y[mask], y[mask], exp[mask]
    varying_y = Y_sub[:, Y_sub.std(0) > 0] if Y_sub.shape[1] > 0 else np.zeros((len(y_sub), 0))

    print("=" * 70)
    print(f"APPROACH 2a (WARM-STARTED DIFFERENTIABLE): {args.subset.upper()}")
    print(f"Samples: {len(y_sub):,} | Experiments: {len(np.unique(exp_sub))} | Activation: {args.activation}")
    print("=" * 70)

    # 1. Baseline Bilinear ALS
    gkf = GroupKFold(10)
    als_preds = np.zeros_like(y_sub)
    for tr, te in gkf.split(X_sub, y_sub, exp_sub):
        als = BilinearALS(k=1, lam_g=100.0, lam_e=1.0)
        als.fit(X_sub[tr], varying_y[tr], y_sub[tr])
        als_preds[te] = als.predict(X_sub[te], varying_y[te])

    base_summary = summ(y_sub, als_preds)
    print("\nBaseline Bilinear ALS:")
    print(f"  r = {base_summary['r']:.3f} | RMSE = {base_summary['rmse']:.3f} | Within 1.5x: {base_summary['within_1_5x']:.1%}")

    # 2. Approach 2a End-to-End
    pwise_preds = np.zeros_like(y_sub)
    for fold, (tr, te) in enumerate(gkf.split(X_sub, y_sub, exp_sub)):
        print(f"  Training Fold {fold + 1}/10...", end="\r")
        pwise_preds[te] = train_fold(
            X_sub[tr], varying_y[tr], y_sub[tr],
            X_sub[te], varying_y[te],
            k_traits=1, activation=args.activation,
            epochs=args.epochs, lr=args.lr
        )
    print("\n  Finished 10 folds.")

    pwise_summary = summ(y_sub, pwise_preds)
    print(f"\nApproach 2a ({args.activation.capitalize()}):")
    print(f"  r = {pwise_summary['r']:.3f} | RMSE = {pwise_summary['rmse']:.3f} | Within 1.5x: {pwise_summary['within_1_5x']:.1%}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    lim = (0.05, 2.0)
    for ax, (name, pred) in zip(axes, [("Baseline Bilinear ALS", als_preds), (f"Approach 2a ({args.activation.capitalize()})", pwise_preds)]):
        ax.scatter(y_sub, np.clip(pred, 0.05, None), color="#1f77b4", alpha=0.6, s=20)
        ax.plot(lim, lim, "k-", lw=1.2, label="y = x")
        ax.plot(lim, [v * 1.5 for v in lim], "--", c="gray", lw=0.9, label="±1.5x band")
        ax.plot(lim, [v / 1.5 for v in lim], "--", c="gray", lw=0.9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Actual Growth Rate (h⁻¹)")
        s = summ(y_sub, pred)
        ax.set_title(f"{name}\nr = {s['r']:.2f}, within 1.5x: {s['within_1_5x']:.0%}")
        ax.legend(frameon=False, loc="upper left", fontsize=9)

    axes[0].set_ylabel("Predicted Growth Rate (h⁻¹)")
    fig.tight_layout()
    fig.savefig(fig_dir / f"approach2a_end_to_end_{args.subset}_scatter.png", dpi=160)
    plt.close(fig)

    results = {
        "subset": args.subset,
        "baseline": base_summary,
        "approach_2a": pwise_summary
    }
    with open(out_dir / f"end_to_end_{args.subset}_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved figure to: {fig_dir / f'approach2a_end_to_end_{args.subset}_scatter.png'}")


if __name__ == "__main__":
    main()