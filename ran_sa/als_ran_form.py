"""Alternating ridge least squares (ALS) for Ran's model in HIS exact form, used as a starting point for his annealing.

Ran's form (what his annealing fits):  growth_i = sum_k (G_k . x_i) * (E_k . y_i) / 1500
  x_i = raw gene expression (4,189 values), y_i = raw condition columns (60), growth on its normal scale (not log),
  no scaling, no intercept. Our usual refit (src/model.py) uses log growth and scaled genes, so its weights can't be
  plugged into Ran's code; this version fits the same form Ran's code uses, so its G and E can be.

Each step: hold E fixed and solve for G exactly (ridge), then hold G fixed and solve for E (ridge), back and forth.
The penalty size is picked inside the training data only (3 inner groups of experiments).
"""
import numpy as np
from sklearn.model_selection import GroupKFold

def fit(X, Y, y, K=1, rel_g=1.0, rel_e=1e-3, iters=60, seed=0):
    """X: n x p raw genes, Y: n x q raw conditions, y: n growth. Returns G (K x p), E (K x q)."""
    n, p = X.shape; q = Y.shape[1]; rng = np.random.default_rng(seed)
    E = np.abs(rng.normal(size=(K, q))) + 0.5            # positive start so (E . y) is not ~0
    Kx = X @ X.T; lam_g = lam_e = None; G = np.zeros((K, p))
    for _ in range(iters):
        A = (Y @ E.T) / 1500                              # n x K
        Km = Kx * (A @ A.T)
        if lam_g is None: lam_g = rel_g * np.mean(np.diag(Km)) + 1e-12
        alpha = np.linalg.solve(Km + lam_g * np.eye(n), y)
        G = (A * alpha[:, None]).T @ X                    # K x p
        B = (X @ G.T) / 1500                              # n x K
        F = (B[:, :, None] * Y[:, None, :]).reshape(n, -1)
        FtF = F.T @ F
        if lam_e is None: lam_e = rel_e * np.mean(np.diag(FtF)) + 1e-12
        E = np.linalg.solve(FtF + lam_e * np.eye(F.shape[1]), F.T @ y).reshape(K, q)
    return G, E

def predict(G, E, X, Y):
    return np.sum((X @ G.T) * (Y @ E.T), axis=1) / 1500

def ratio_error(y, p):
    """Mean log 'times off' (as in Ran's objective, unweighted, capped at 100x)."""
    r = np.where(p > 0, np.maximum(p, y) / np.maximum(np.minimum(p, y), 1e-12), 100.0)
    return float(np.mean(np.log(np.minimum(r, 100.0))))

def fit_cv(X, Y, y, groups, K=1, grid=(1e-3, 1e-2, 1e-1, 1.0, 10.0), seed=0):
    """Pick the penalty inside the training data (3 inner groups), then refit on all of it."""
    best = None
    for rel in grid:
        pr = np.zeros_like(y)
        for a, b in GroupKFold(min(3, len(set(groups)))).split(X, y, groups):
            G, E = fit(X[a], Y[a], y[a], K, rel_g=rel, seed=seed); pr[b] = predict(G, E, X[b], Y[b])
        e = ratio_error(y, pr)
        if best is None or e < best[0]: best = (e, rel)
    G, E = fit(X, Y, y, K, rel_g=best[1], seed=seed)
    return G, E, best[1]

def write_init(path, G, E):
    K, p = G.shape; q = E.shape[1]
    with open(path, "w") as f:
        f.write(f"{K} {p} {q}\n"); f.write(" ".join(repr(float(v)) for v in G.ravel()) + "\n"); f.write(" ".join(repr(float(v)) for v in E.ravel()) + "\n")
