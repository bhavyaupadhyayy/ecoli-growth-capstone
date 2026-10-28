"""Ran's genes-traits-environment model, refit with alternating ridge least squares.

prediction_i = sum_k (G x_i)_k * (E y_i)_k
  x_i = standardized gene expression (+ constant 1)   -> G is k x (p+1)
  y_i = environment one-hots (strain, medium, treatment) (+ constant 1) -> E is k x (q+1)

Holding E fixed the model is linear in G, and vice versa, so each half-step is an
exact ridge regression. The G step is solved in dual form (kernel trick) because
p (genes) >> n (samples): K_ij = (x_i . x_j) * (a_i . a_j) with a_i = E y_i.
"""
import numpy as np
import pandas as pd


def load(path, mg1655_only=False):
    d = pd.read_csv(path, low_memory=False)
    if mg1655_only:
        d = d[d["Strain"] == "MG1655"].reset_index(drop=True)
    c = list(d.columns)
    blk = lambda a, b: d.iloc[:, c.index(a) + 1:c.index(b)]
    X = blk("Gene_Start", "Gene_End").apply(pd.to_numeric, errors="coerce").fillna(0).values
    Y = pd.concat([blk("Strain_Start", "Strain_End"), blk("Medium_Start", "Medium_End"),
                   blk("Treatment_Start", "Treatment_End")], axis=1)
    Y = Y.apply(pd.to_numeric, errors="coerce").fillna(0).values
    y = d["Growth.rate..1.h."].astype(float).values
    return d, X, Y, y


class BilinearALS:
    def __init__(self, k=1, lam_g=10.0, lam_e=1.0, n_iter=50, log_target=True, seed=0):
        self.k, self.lam_g, self.lam_e = k, lam_g, lam_e
        self.n_iter, self.log_target, self.seed = n_iter, log_target, seed

    def _prep_x(self, X):
        Z = (X - self.mu) / self.sd
        return np.hstack([Z / np.sqrt(Z.shape[1]), np.ones((len(Z), 1))])

    def fit(self, X, Y, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Xa = self._prep_x(X)
        Ya = np.hstack([Y, np.ones((len(Y), 1))])
        t = np.log(y) if self.log_target else y
        self.t_mean = t.mean()
        t = t - self.t_mean
        n, p = Xa.shape
        q = Ya.shape[1]
        rng = np.random.default_rng(self.seed)
        E = rng.normal(size=(self.k, q))
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        Kx = Xa @ Xa.T
        prev = np.inf
        for _ in range(self.n_iter):
            A = Ya @ E.T                                   # n x k
            K = Kx * (A @ A.T)
            alpha = np.linalg.solve(K + self.lam_g * np.eye(n), t)
            G = (A * alpha[:, None]).T @ Xa                # k x p
            B = Xa @ G.T                                   # n x k
            F = (B[:, :, None] * Ya[:, None, :]).reshape(n, -1)
            e = np.linalg.solve(F.T @ F + self.lam_e * np.eye(F.shape[1]), F.T @ t)
            E = e.reshape(self.k, q)
            s = np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
            E, G = E / s, G * s                            # fix scale: unit-norm E rows
            resid = t - np.sum((Xa @ G.T) * (Ya @ E.T), axis=1)
            loss = resid @ resid + self.lam_g * np.sum(G**2) + self.lam_e * np.sum(E**2)
            if abs(prev - loss) < 1e-8 * max(1, prev):
                break
            prev = loss
        self.G, self.E = G, E
        return self

    def predict(self, X, Y):
        Xa = self._prep_x(X)
        Ya = np.hstack([Y, np.ones((len(Y), 1))])
        t = np.sum((Xa @ self.G.T) * (Ya @ self.E.T), axis=1) + self.t_mean
        return np.exp(t) if self.log_target else t


def metrics(y, p):
    p = np.asarray(p, float)
    r = np.corrcoef(y, p)[0, 1]
    r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    pp = np.clip(p, 1e-3, None)
    ratio = np.maximum(pp, y) / np.minimum(pp, y)
    return dict(R2=round(r2, 3), r=round(r, 3), geo_ratio_err=round(float(np.exp(np.mean(np.log(ratio)))), 3),
                within_1_5x=round(float(np.mean(ratio <= 1.5)), 3))
