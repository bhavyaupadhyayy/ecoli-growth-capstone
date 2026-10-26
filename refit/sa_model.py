"""Simulated-annealing optimizer for the same bilinear model used by refit/model.py.

The proposal/acceptance schedule follows Ran Wei's Train_SA_C.cpp:
random single-coordinate perturbations, exponential cooling, and Metropolis
acceptance exp((old_loss - new_loss) / T).

Unlike Ran's historical R/C++ driver, this implementation deliberately uses the
same preprocessing, log target, and ridge objective as BilinearALS by default so
an SA-vs-ALS comparison isolates the optimizer rather than changing the model.
"""
from __future__ import annotations

import numpy as np


class BilinearSA:
    def __init__(
        self,
        k=1,
        lam_g=10.0,
        lam_e=1.0,
        n_iter=50_000,
        t_init=500.0,
        t_final=1e-5,
        step_scale=0.1,
        log_target=True,
        seed=0,
    ):
        self.k = int(k)
        self.lam_g = float(lam_g)
        self.lam_e = float(lam_e)
        self.n_iter = int(n_iter)
        self.t_init = float(t_init)
        self.t_final = float(t_final)
        self.step_scale = float(step_scale)
        self.log_target = bool(log_target)
        self.seed = int(seed)

    def _prep_x(self, X):
        Z = (X - self.mu) / self.sd
        return np.hstack([Z / np.sqrt(Z.shape[1]), np.ones((len(Z), 1))])

    @staticmethod
    def _loss(resid, G, E, lam_g, lam_e):
        return (
            float(resid @ resid)
            + lam_g * float(np.sum(G * G))
            + lam_e * float(np.sum(E * E))
        )

    def fit(self, X, Y, y):
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        y = np.asarray(y, float)
        if np.any(y <= 0) and self.log_target:
            raise ValueError("Growth rates must be positive when log_target=True")

        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-8
        Xa = self._prep_x(X)
        Ya = np.hstack([Y, np.ones((len(Y), 1))])

        target = np.log(y) if self.log_target else y.copy()
        self.t_mean = float(target.mean())
        target = target - self.t_mean

        n, p = Xa.shape
        q = Ya.shape[1]
        rng = np.random.default_rng(self.seed)

        G = rng.normal(scale=0.05, size=(self.k, p))
        E = rng.normal(size=(self.k, q))
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12

        B = Xa @ G.T
        A = Ya @ E.T
        pred = np.sum(B * A, axis=1)
        resid = target - pred
        loss = self._loss(resid, G, E, self.lam_g, self.lam_e)

        best_loss = loss
        best_G = G.copy()
        best_E = E.copy()

        log_temp_ratio = np.log(self.t_final / self.t_init)
        accepted_window = 0
        window = 1000
        step = self.step_scale

        for it in range(self.n_iter):
            frac = it / max(1, self.n_iter - 1)
            temp = self.t_init * np.exp(log_temp_ratio * frac)

            choose_g = rng.random() < p / (p + q)
            r = int(rng.integers(self.k))
            delta = rng.uniform(-step, step)

            if choose_g:
                c = int(rng.integers(p))
                old = G[r, c]
                d_pred = delta * Xa[:, c] * A[:, r]
                new_resid = resid - d_pred
                new_loss = (
                    float(new_resid @ new_resid)
                    + self.lam_g * (float(np.sum(G * G)) + 2 * old * delta + delta * delta)
                    + self.lam_e * float(np.sum(E * E))
                )
            else:
                c = int(rng.integers(q))
                old = E[r, c]
                d_pred = delta * Ya[:, c] * B[:, r]
                new_resid = resid - d_pred
                new_loss = (
                    float(new_resid @ new_resid)
                    + self.lam_g * float(np.sum(G * G))
                    + self.lam_e * (float(np.sum(E * E)) + 2 * old * delta + delta * delta)
                )

            log_accept = (loss - new_loss) / max(temp, 1e-300)
            accept = new_loss <= loss or np.log(rng.random()) < log_accept

            if accept:
                accepted_window += 1
                resid = new_resid
                loss = new_loss
                pred += d_pred
                if choose_g:
                    G[r, c] = old + delta
                    B[:, r] += delta * Xa[:, c]
                else:
                    E[r, c] = old + delta
                    A[:, r] += delta * Ya[:, c]

                if loss < best_loss:
                    best_loss = loss
                    best_G = G.copy()
                    best_E = E.copy()

            if (it + 1) % window == 0:
                rate = accepted_window / window
                if rate < 0.15:
                    step *= 0.8
                elif rate > 0.55:
                    step *= 1.2
                step = float(np.clip(step, 1e-5, 1.0))
                accepted_window = 0

        self.G = best_G
        self.E = best_E
        self.best_loss_ = float(best_loss)
        self.final_loss_ = float(loss)
        return self

    def predict(self, X, Y):
        Xa = self._prep_x(np.asarray(X, float))
        Ya = np.hstack([np.asarray(Y, float), np.ones((len(Y), 1))])
        target = np.sum((Xa @ self.G.T) * (Ya @ self.E.T), axis=1) + self.t_mean
        return np.exp(target) if self.log_target else target
