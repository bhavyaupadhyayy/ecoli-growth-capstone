"""
Baumstark-Only Leak-Free Regime-Routed Mixture-of-Experts (MoE).
Uses StratifiedGroupKFold (grouped by Experiment, stratified by growth regime)
so biological replicates of the same strain NEVER leak between train and test folds.

Note: Since Baumstark growth rates sit below 0.8 h^-1, this automatically adapts to
the active regimes present in Baumstark (Low < 0.30 h^-1 vs. Normal >= 0.30 h^-1).

Usage:
  python scripts/regime_routed_moe_baumstark.py [--n-folds 5] [--boost 8] [--low-thresh 0.30] [--hard-routing]

Writes:
  results/moe/regime_moe_baumstark_results.json
  figures/regime_moe_baumstark_scatter.png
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import BilinearALS, load
from labcolors import color, lab_name


def get_regime_labels(y: np.ndarray, low_thresh: float = 0.30, high_thresh: float = 0.80) -> tuple[np.ndarray, list[str]]:
    """
    Maps growth rates to contiguous integer class IDs (0..C-1) for active regimes.
    On Baumstark (max y ~ 0.65), this yields 2 active regimes: Low (<0.30) and Normal (>=0.30).
    """
    raw = np.ones(len(y), dtype=int)
    raw[y < low_thresh] = 0
    raw[y > high_thresh] = 2

    all_names = {
        0: f"Low (<{low_thresh:.2f})",
        1: f"Medium/Normal ({low_thresh:.2f}-{high_thresh:.2f})",
        2: f"High (>{high_thresh:.2f})",
    }
    present = sorted(np.unique(raw).tolist())
    remap = {old_id: new_id for new_id, old_id in enumerate(present)}
    labels = np.array([remap[r] for r in raw], dtype=int)
    names = [all_names[r] for r in present]
    return labels, names


class FourLayerMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.45),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_predict_mlp_classifier(
    X_flat_tr: np.ndarray,
    c_tr: np.ndarray,
    X_flat_te: np.ndarray,
    num_classes: int,
    low_class_boost: float = 2.0,
    epochs: int = 70,
    lr: float = 8e-4,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    device = torch.device("cpu")

    counts = np.bincount(c_tr, minlength=num_classes).astype(float)
    class_weights = len(c_tr) / (num_classes * np.maximum(counts, 1.0))
    class_weights[0] *= low_class_boost  # Extra penalty for missing slow mutants
    w_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    model = FourLayerMLP(in_features=X_flat_tr.shape[1], num_classes=num_classes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)
    criterion = nn.CrossEntropyLoss(weight=w_tensor)

    tx_tr = torch.tensor(X_flat_tr, dtype=torch.float32, device=device)
    tc_tr = torch.tensor(c_tr, dtype=torch.long, device=device)
    tx_te = torch.tensor(X_flat_te, dtype=torch.float32, device=device)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(tx_tr), tc_tr)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(tx_te), dim=-1).cpu().numpy()
    return probs


def train_predict_rf_classifier(
    X_flat_tr: np.ndarray,
    c_tr: np.ndarray,
    X_flat_te: np.ndarray,
    num_classes: int,
    low_class_boost: float = 2.0,
    seed: int = 42,
) -> np.ndarray:
    counts = np.bincount(c_tr, minlength=num_classes).astype(float)
    base_w = len(c_tr) / (num_classes * np.maximum(counts, 1.0))
    cw_dict = {i: float(base_w[i] * (low_class_boost if i == 0 else 1.0)) for i in range(num_classes)}

    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=10,
        min_samples_leaf=2,
        class_weight=cw_dict,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_flat_tr, c_tr)
    return rf.predict_proba(X_flat_te)


class RegimeBoostedExperts:
    def __init__(self, num_classes: int, k: int = 1, lam_g: float = 50.0, lam_e: float = 1.0, boost_factor: int = 8):
        self.num_classes = num_classes
        self.k = k
        self.lam_g = lam_g
        self.lam_e = lam_e
        self.boost_factor = boost_factor
        self.experts: dict[int, BilinearALS] = {}

    def fit(self, X_tr: np.ndarray, Y_tr: np.ndarray, y_tr: np.ndarray, c_tr: np.ndarray):
        for regime_id in range(self.num_classes):
            target_mask = c_tr == regime_id
            idx_all = np.arange(len(y_tr))
            idx_target = np.where(target_mask)[0]
            if len(idx_target) > 0 and self.boost_factor > 1:
                boosted_idx = np.concatenate([idx_all, np.tile(idx_target, self.boost_factor - 1)])
            else:
                boosted_idx = idx_all

            # Stronger regularization for minority tail experts
            lam_g_eff = self.lam_g * (2.5 if regime_id == 0 else 1.0)
            expert = BilinearALS(k=self.k, lam_g=lam_g_eff, lam_e=self.lam_e, n_iter=100)
            expert.fit(X_tr[boosted_idx], Y_tr[boosted_idx], y_tr[boosted_idx])
            self.experts[regime_id] = expert
        return self

    def predict(self, X_te: np.ndarray, Y_te: np.ndarray, probs: np.ndarray, hard: bool = False) -> np.ndarray:
        expert_preds = np.column_stack([
            self.experts[r].predict(X_te, Y_te) for r in range(self.num_classes)
        ])
        if hard:
            chosen = np.argmax(probs, axis=1)
            return expert_preds[np.arange(len(X_te)), chosen]
        return np.sum(probs * expert_preds, axis=1)


def eval_metrics(ys: np.ndarray, p: np.ndarray, low_thresh: float = 0.30) -> dict:
    p = np.clip(np.asarray(p, float), 1e-4, None)
    ratio = np.maximum(p, ys) / np.minimum(p, ys)
    r = float(np.corrcoef(ys, p)[0, 1]) if np.std(p) > 1e-9 else 0.0
    rmse = float(np.sqrt(np.mean((ys - p) ** 2)))
    return dict(
        r=round(r, 3),
        rmse=round(rmse, 3),
        within_1_5x=round(float((ratio <= 1.5).mean()), 3),
        low_rmse=round(float(np.sqrt(np.mean((ys[ys < low_thresh] - p[ys < low_thresh]) ** 2))), 3) if (ys < low_thresh).any() else None,
        normal_rmse=round(float(np.sqrt(np.mean((ys[ys >= low_thresh] - p[ys >= low_thresh]) ** 2))), 3) if (ys >= low_thresh).any() else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-folds", type=int, default=5, help="Number of StratifiedGroupKFold splits (5 = 80/20)")
    parser.add_argument("--boost", type=int, default=8, help="Sample boost multiplier for each regime expert")
    parser.add_argument("--low-thresh", type=float, default=0.30, help="Growth rate cutoff for Low regime")
    parser.add_argument("--hard-routing", action="store_true", help="Use hard argmax routing instead of soft probability blending")
    args = parser.parse_args()

    out_dir = ROOT / "results" / "moe"
    fig_dir = ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    data_file = ROOT / "data" / "Merged_Data_5.csv"
    D, X, Y, y = load(str(data_file), mg1655_only=False)

    # Filter strictly to Baumstark (genes-only, zero environment columns)
    b_mask = np.asarray(lab_name(D["GEO.accession"])) == "Baumstark"
    Xb = X[b_mask]
    yb = y[b_mask]
    gb = D["Experiment"].values[b_mask]
    Yb = np.zeros((len(yb), 0))

    regimes, regime_names = get_regime_labels(yb, low_thresh=args.low_thresh, high_thresh=0.80)
    num_classes = len(regime_names)

    print("=" * 72)
    print("BAUMSTARK-ONLY LEAK-FREE REGIME-ROUTED MoE (GROUPED BY EXPERIMENT)")
    print(f"Samples: {len(yb)} | Unique Experiments: {len(np.unique(gb))} | Folds: {args.n_folds} | Boost: {args.boost}x")
    for idx_c, nm in enumerate(regime_names):
        print(f"  Class {idx_c} - {nm}: {(regimes == idx_c).sum()} samples")
    print("=" * 72)

    sgkf = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
    oof_preds = {
        "Baseline ALS": np.zeros_like(yb),
        "MoE (Random Forest Router)": np.zeros_like(yb),
        "MoE (4-Layer NN Router)": np.zeros_like(yb),
    }
    oof_rf_probs = np.zeros((len(yb), num_classes))
    oof_mlp_probs = np.zeros((len(yb), num_classes))

    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(Xb, regimes, groups=gb)):
        assert len(set(gb[tr_idx]).intersection(set(gb[te_idx]))) == 0

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(Xb[tr_idx])
        X_te = scaler.transform(Xb[te_idx])
        Y_tr, Y_te = Yb[tr_idx], Yb[te_idx]
        y_tr, y_te = yb[tr_idx], yb[te_idx]
        c_tr = regimes[tr_idx]

        # 1. Baseline ALS (genes only, lam_g=50)
        base_als = BilinearALS(k=1, lam_g=50.0, lam_e=1.0, n_iter=100).fit(X_tr, Y_tr, y_tr)
        oof_preds["Baseline ALS"][te_idx] = base_als.predict(X_te, Y_te)

        # 2. Stage 1 Flat Classifiers
        probs_rf = train_predict_rf_classifier(X_tr, c_tr, X_te, num_classes=num_classes, seed=fold)
        probs_mlp = train_predict_mlp_classifier(X_tr, c_tr, X_te, num_classes=num_classes, seed=fold)
        oof_rf_probs[te_idx] = probs_rf
        oof_mlp_probs[te_idx] = probs_mlp

        # 3. Stage 2 Regime-Boosted Bilinear Experts
        moe = RegimeBoostedExperts(num_classes=num_classes, k=1, lam_g=50.0, lam_e=1.0, boost_factor=args.boost)
        moe.fit(X_tr, Y_tr, y_tr, c_tr)
        oof_preds["MoE (Random Forest Router)"][te_idx] = moe.predict(X_te, Y_te, probs_rf, hard=args.hard_routing)
        oof_preds["MoE (4-Layer NN Router)"][te_idx] = moe.predict(X_te, Y_te, probs_mlp, hard=args.hard_routing)

    rf_bal_acc = balanced_accuracy_score(regimes, np.argmax(oof_rf_probs, axis=1))
    mlp_bal_acc = balanced_accuracy_score(regimes, np.argmax(oof_mlp_probs, axis=1))

    print(f"\nOut-of-Fold Stage 1 Balanced Accuracy -> RF: {rf_bal_acc:.1%} | 4-Layer NN: {mlp_bal_acc:.1%}")
    print("\nStage 1 Random Forest OOF Report (Baumstark):")
    print(classification_report(regimes, np.argmax(oof_rf_probs, axis=1), target_names=regime_names, digits=3))
    print("Stage 1 4-Layer NN OOF Report (Baumstark):")
    print(classification_report(regimes, np.argmax(oof_mlp_probs, axis=1), target_names=regime_names, digits=3))

    summary = {
        "dataset": "Baumstark only (255 samples, 85 experiments)",
        "split": f"StratifiedGroupKFold({args.n_folds}) on Experiment",
        "stage1_balanced_accuracy": {"rf": round(float(rf_bal_acc), 3), "mlp": round(float(mlp_bal_acc), 3)},
        "models": {},
    }

    print("=" * 72)
    print("BAUMSTARK HELD-OUT EXPERIMENT RESULTS (FULL OUT-OF-FOLD PREDICTIONS)")
    print("=" * 72)
    for name, preds in oof_preds.items():
        m = eval_metrics(yb, preds, low_thresh=args.low_thresh)
        summary["models"][name] = m
        print(
            f"{name:<28} | r = {m['r']:.3f} | within 1.5x = {m['within_1_5x']:.1%} | "
            f"Low RMSE = {m['low_rmse']:.3f} | Normal RMSE = {m['normal_rmse']:.3f}"
        )

    with open(out_dir / "regime_moe_baumstark_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), sharey=True)
    lim = (0.05, 1.0)
    b_col = color("Baumstark")

    for ax, name in zip(axes, oof_preds.keys()):
        p = np.clip(oof_preds[name], 0.05, None)
        ax.scatter(yb, p, s=18, c=b_col, alpha=0.75, label="Baumstark")
        ax.plot(lim, lim, "k-", lw=1.1)
        ax.plot(lim, [v * 1.5 for v in lim], "--", c="gray", lw=0.8)
        ax.plot(lim, [v / 1.5 for v in lim], "--", c="gray", lw=0.8)
        ax.axvline(args.low_thresh, color="#d62728", ls=":", lw=1.0, alpha=0.7, label=f"Low cutoff ({args.low_thresh})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Actual growth rate (per hour)")
        m_s = summary["models"][name]
        ax.set_title(
            f"{name}\nHeld-out Exp r = {m_s['r']:.2f}, within 1.5x = {m_s['within_1_5x']:.0%}, Low RMSE = {m_s['low_rmse']:.3f}",
            fontsize=9.2,
        )

    axes[0].set_ylabel("Predicted growth rate (per hour)")
    axes[-1].legend(fontsize=8, frameon=False, loc="lower right")
    plt.suptitle("Baumstark Only: Leak-Free Regime-Routed MoE (StratifiedGroupKFold by Experiment)", fontsize=11)
    plt.tight_layout()
    plt.savefig(fig_dir / "regime_moe_baumstark_scatter.png", dpi=150)
    plt.close(fig)

    print(f"\nWrote results to: {out_dir / 'regime_moe_baumstark_results.json'}")
    print(f"Saved figure to:  {fig_dir / 'regime_moe_baumstark_scatter.png'}")


if __name__ == "__main__":
    main()