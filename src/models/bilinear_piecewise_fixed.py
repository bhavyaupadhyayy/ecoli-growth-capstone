"""Bilinear + piecewise model (Tyler's DifferentiableApproach2a), with the fixes that stop it collapsing.

Copied unchanged in logic from the debug script that produced, on the all-data 80/20 split (GroupShuffleSplit seed 0
over experiment IDs as text = Ravi's bilinear_gd split, 473 train / 116 test):
  results/all_data_80_20/bilinear_piecewise_as_written_predictions.csv      (step 1-3: Tyler's settings, collapsed)
  results/all_data_80_20/bilinear_piecewise_lr10x_1000ep_wd0_predictions.csv (step 5d: lr x10, 1000 epochs, wd 0)
  results/all_data_80_20/bilinear_piecewise_fixed_predictions.csv           (step 6b: all fixes below)
The model classes come from Tyler's src/models/old_bilinear_piecewise.py (branch standardize-training; renamed from
bilinear_peacewise.py in 32e3cdb, contents identical), loaded unchanged;
train() repeats its train_fold() line for line, with logging and the options below.

Fixes (train(fix=True, epochs=1000, lr=0.02, wd=0.0)):
  1. Input scaling. The ALS warm start's G and E were fit on standardized genes / sqrt(p) plus a constant column, and on
     the environment columns plus a constant, but the network was fed other inputs (raw or preprocessed genes, no
     constants), and z = (G x)(E y) was then divided by scale = 1500. With preprocessed genes that left z with a spread
     of about 1e-4, so every sample got almost the same output from the piecewise layer. Fix: feed the network exactly
     the inputs ALS was fit on (als._prep_x(X) and env + constant) and set scale = 1, so z starts as ALS's prediction.
  2. Learning rate. 0.002 for 100 epochs barely moves the weights. Fix: lr 0.02, 1000 epochs, weight decay 0
     (step 5d tests these three changes alone, without fixes 1 and 3).
  3. Quantile knots. The piecewise layer's knots start at fixed values (z -0.5 to 0.5, growth 0.15 to 1.4/h), unrelated
     to where z actually falls. Fix: z_low and z_low + delta_z = the 10th and 90th percentiles of z on the training
     rows; mu_min = exp(z_low + als.t_mean), mu_min + delta_mu = exp(z_high + als.t_mean), with delta_mu at least 0.2.
  4. Growth-rate standardization. The growth rate is NOT standardized (no division by its std): the target stays in
     per hour and the loss is Tyler's weighted squared error on log growth. The only adjustment is ALS's centring:
     with standardize-training's src/model.py (BilinearALS log_target=False) ALS fits growth minus its training mean
     (als.t_mean), so with fix 1 z starts as that centred growth rate. Note: fix 3's exp(z + als.t_mean) is a
     log-scale conversion applied to raw-scale z; it is kept exactly as run. Genes are standardized on training rows.
Requires standardize-training's src/model.py in the same src/ folder as Tyler's file: main's model.py
(log_target=True) gives a different warm start and different numbers.

Usage:  python src/models/bilinear_piecewise_fixed.py [--tyler PATH] [--data PATH] [--out DIR]
  --tyler  Tyler's model file (default: old_bilinear_piecewise.py next to this file, as on branch standardize-training)
  --data   default data/Merged_Data_5.csv            --out  default results/all_data_80_20
Prints the diagnostics for every step and writes the three prediction CSVs (cols: row, set, actual, predicted).
"""
import argparse, sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]          # src/models/<this file> -> repo root
ap = argparse.ArgumentParser()
ap.add_argument("--tyler", type=Path, default=Path(__file__).resolve().parent / "old_bilinear_piecewise.py")
ap.add_argument("--data", type=Path, default=ROOT / "data" / "Merged_Data_5.csv")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "all_data_80_20")
A = ap.parse_args()
OUT = A.out
if not A.tyler.exists():
    sys.exit(f"Tyler's model file not found: {A.tyler}\n(it is on branch standardize-training; pass --tyler PATH)")
# Tyler's file does `from model import BilinearALS, load`, but its own sys.path line points one level too shallow
# (src/src), so put the src/ folder that holds HIS file first: its model.py, not main's, is what the results used.
sys.path.insert(0, str(A.tyler.resolve().parents[1]))
spec = importlib.util.spec_from_file_location("bp", A.tyler)
bp = importlib.util.module_from_spec(spec); spec.loader.exec_module(bp)
BilinearALS, load = bp.BilinearALS, bp.load

D, X, Y, y = load(str(A.data))
exp = D["Experiment"].astype(str).values
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(X, y, exp))
Yv = Y[:, Y.std(0) > 0]                                  # same as Tyler's main(): varying env columns
r = lambda a, p: float(np.corrcoef(a, p)[0, 1]) if np.std(p) > 1e-9 else float("nan")


def als_inputs(als, Xg, Ye):
    """The inputs ALS's G and E actually act on: standardized genes / sqrt(p) + constant, env + constant."""
    return als._prep_x(Xg), np.hstack([Ye, np.ones((len(Ye), 1))])


def train(epochs=100, lr=0.002, wd=1e-3, fix=False, pre=False, log_every=None, tag=""):
    torch.manual_seed(0)
    als = BilinearALS(k=1, lam_g=100.0, lam_e=1.0).fit(X[tr], Yv[tr], y[tr])
    if fix:   # feed the model the same inputs ALS was fit on, so the warm start means what it should
        Xtr, Ytr = als_inputs(als, X[tr], Yv[tr]); Xte, Yte = als_inputs(als, X[te], Yv[te])
    elif pre: # what main.py's preprocessing hands a model: training-standardized genes / sqrt(p), env as is
        Xtr, Xte, Ytr, Yte = als._prep_x(X[tr])[:, :-1], als._prep_x(X[te])[:, :-1], Yv[tr], Yv[te]
    else:     # Tyler's code: raw genes, env without its constant
        Xtr, Ytr, Xte, Yte = X[tr], Yv[tr], X[te], Yv[te]
    m = bp.DifferentiableApproach2a(Xtr.shape[1], Ytr.shape[1], 1, activation="piecewise")
    m.warm_start_from_als(als)
    tx, ty, tt = (torch.tensor(a, dtype=torch.float32) for a in (Xtr, Ytr, y[tr]))
    vx, vy = torch.tensor(Xte, dtype=torch.float32), torch.tensor(Yte, dtype=torch.float32)
    if fix:   # z = ALS's centred log growth; knots from its training quantiles, levels = growth at those knots
        with torch.no_grad():
            m.scale.fill_(1.0)
            z = m.get_z(tx, ty).numpy(); lo, hi = np.quantile(z, [0.1, 0.9])
            c = m.connection; c.z_low.fill_(lo); c.delta_z.fill_(hi - lo)
            ylo, yhi = np.exp(lo + als.t_mean), np.exp(hi + als.t_mean)
            c.mu_min.fill_(ylo); c.delta_mu.fill_(max(yhi - ylo, 0.2))
    opt = optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    w = torch.tensor(bp.compute_sample_weights(y[tr]), dtype=torch.float32)
    losses = []
    for ep in range(epochs):
        opt.zero_grad()
        p = m(tx, ty)
        loss = torch.mean(w * (torch.log(torch.clamp(p, min=1e-3)) - torch.log(torch.clamp(tt, min=1e-3))) ** 2)
        loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), max_norm=2.0); opt.step()
        losses.append(loss.item())
    m.eval()
    with torch.no_grad():
        ptr = np.clip(m(tx, ty).numpy(), 0.02, 2.5); pte = np.clip(m(vx, vy).numpy(), 0.02, 2.5)
        z = m.get_z(tx, ty).numpy()
        c = m.connection; zl = c.z_low.item(); zh = zl + max(abs(c.delta_z.item()), 0.1)
    reg = dict(left=float((z < zl).mean()), mid=float(((z >= zl) & (z <= zh)).mean()), right=float((z > zh).mean()))
    print(f"\n[{tag}] epochs={epochs} lr={lr} wd={wd} fix={fix}")
    if log_every:
        print("  loss by epoch:", ", ".join(f"{e}:{losses[e]:.4f}" for e in range(0, epochs, log_every)), f", {epochs-1}:{losses[-1]:.4f}")
    else:
        print(f"  loss: first {losses[0]:.4f} -> last {losses[-1]:.4f}")
    print(f"  z on training rows: mean {z.mean():.4g}, std {z.std():.4g}; knots z_low {zl:.4g}, z_high {zh:.4g}")
    print(f"  training rows per segment: left {reg['left']:.0%}, mid (sloped) {reg['mid']:.0%}, right {reg['right']:.0%}")
    print(f"  TRAIN: pred std {ptr.std():.4f} (actual {y[tr].std():.4f}), r {r(y[tr], ptr):.3f} | "
          f"HELD-OUT: pred std {pte.std():.4f}, r {r(y[te], pte):.3f}, mean pred {pte.mean():.3f}")
    return ptr, pte, als


def save(ptr, pte, name):
    d = pd.DataFrame({"row": np.r_[tr, te], "set": ["train"] * len(tr) + ["test"] * len(te),
                      "actual": np.r_[y[tr], y[te]], "predicted": np.r_[ptr, pte]}).sort_values("row")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / name, index=False); print("  saved", OUT / name)


print(f"split: train {len(tr)}, test {len(te)}; genes {X.shape[1]}, varying env {Yv.shape[1]}")
# 0) Tyler's train_fold on raw genes (how the standalone file feeds it), to confirm the replica matches it
torch.manual_seed(0)
p_tyler = bp.train_fold(X[tr], Yv[tr], y[tr], X[te], Yv[te], k_traits=1, activation="piecewise", epochs=100, lr=0.002)
ptr, pte, als = train(tag="0. as written, RAW genes (standalone file)")
print(f"  replica vs Tyler's train_fold, max |diff| on held-out: {np.abs(pte - p_tyler).max():.2e}")
# 1-3) the collapsed case: main.py-style preprocessed genes
ptr, pte, _ = train(pre=True, log_every=10, tag="1-3. as written, PREPROCESSED genes (main.py style)")
save(ptr, pte, "bilinear_piecewise_as_written_predictions.csv")
# 4) what ALS alone predicts, and what the warm-started network computes before any training
pa_tr, pa_te = als.predict(X[tr], Yv[tr]), als.predict(X[te], Yv[te])
print(f"\n[4. inverse transform] ALS warm start alone: train r {r(y[tr], pa_tr):.3f}, held-out r {r(y[te], pa_te):.3f}")
train(pre=True, epochs=1, lr=0.0, wd=0.0, tag="4. preprocessed, right after warm start, no learning (lr 0)")
# 5) the requested changes on the collapsed case, one at a time, then together
train(pre=True, lr=0.02, tag="5a. lr x10")
train(pre=True, epochs=1000, tag="5b. 10x epochs")
train(pre=True, wd=0.0, tag="5c. weight decay 0")
ptr, pte, _ = train(pre=True, epochs=1000, lr=0.02, wd=0.0, log_every=100, tag="5d. all three")
save(ptr, pte, "bilinear_piecewise_lr10x_1000ep_wd0_predictions.csv")
# 6) fix: ALS's own inputs (incl. constants), scale 1 instead of 1500, knots from training-z quantiles
train(fix=True, tag="6a. fixed inputs + quantile knots, Tyler's settings")
ptr, pte, _ = train(fix=True, epochs=1000, lr=0.02, wd=0.0, log_every=100, tag="6b. fixed inputs + quantile knots, all three changes")
save(ptr, pte, "bilinear_piecewise_fixed_predictions.csv")
