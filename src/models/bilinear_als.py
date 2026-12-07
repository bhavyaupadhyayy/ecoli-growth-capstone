"""Bilinear genes-traits-environment model, fit with alternating ridge least squares.

For each sample i, the predicted growth rate is the dot product of its
projected gene and environment trait values

Holding E fixed the model is linear in G, and vice versa, 
so for ALS, each half-step is an exact ridge regression. 
The G step is solved in dual form (kernel trick) because
p (genes) >> n (samples): K_ij = (x_i . x_j) * (a_i . a_j) with a_i = E y_i.
"""
import numpy as np
import pandas as pd
from .literals import LossType


class BilinearALS:
    """Bilinear model fitted with alternating ridge least squares."""

    def __init__(
        self,
        num_traits:int,
        seed=0,
        gene_regularization=10.0,
        env_regularization=1.0,
        num_iterations=50,
        loss_metric:LossType="mse",
    ):
        # model settings
        self.num_traits = num_traits
        self.gene_regularization = gene_regularization
        self.env_regularization = env_regularization
        self.loss_metric = loss_metric

        # training settings/history
        self.seed = seed
        self.num_iterations = num_iterations
        self.loss_history = []
        self.G = None
        self.E = None

        self.trait_values = None

    def _add_bias(self, X:np.ndarray):
        """Append a constant feature for the model bias."""
        return np.hstack([X, np.ones((X.shape[0], 1))])

    def _forward(self, X_gene_w_bias:np.ndarray, X_env_w_bias:np.ndarray):
        """Calculate predictions and store traits df.
        NOTE: Make sure that both X input arrays already have a bias column included"""
        assert self.G is not None and self.E is not None, (
            "self.G and self.E must be initialized before forward()."
        )
        projected_genes = X_gene_w_bias @ self.G.T
        projected_env = X_env_w_bias @ self.E.T
        predictions = np.sum(projected_genes * projected_env, axis=1)
        # storing trait values for plotting
        gene_cols=[f"gene_trait_{i+1}" for i in range(self.num_traits)]
        env_cols=[f"env_trait_{i+1}" for i in range(self.num_traits)]
        gene_df = pd.DataFrame(projected_genes, columns=gene_cols)
        env_df = pd.DataFrame(projected_env, columns=env_cols)
        self.trait_values = pd.concat([gene_df, env_df], axis=1)
        return predictions

    def _loss(self, predictions, targets):
        """Calculate prediction error and L2 regularization."""
        assert self.G is not None and self.E is not None, (
            "self.G and self.E must be initialized before forward()."
        )
        prediction_loss = None
        if self.loss_metric == "mape":
            epsilon = 1e-3
            pos_targets = np.maximum(np.abs(targets), epsilon)
            prediction_loss = np.mean(np.abs(predictions - targets) / pos_targets)
        elif self.loss_metric == "mse":
            prediction_loss = np.mean((predictions - targets) ** 2)
        else:
            raise NotImplementedError(
                f"loss metric not implemented: {self.loss_metric}"
            )
        gene_penalty = self.gene_regularization * np.sum(self.G ** 2)
        env_penalty = self.env_regularization * np.sum(self.E ** 2)
        return prediction_loss + gene_penalty + env_penalty

    def fit(self, X_gene:np.ndarray, X_env:np.ndarray, y:np.ndarray):
        """Fit using alternating ridge updates on preprocessed inputs."""
        target = y.copy()
        num_samples, num_gene_features = X_gene.shape
        num_env_features = X_env.shape[1]

        X_gene_w_bias = self._add_bias(X_gene)
        X_env_w_bias = self._add_bias(X_env)

        rng = np.random.default_rng(self.seed)
        # The +1 is for the added bias term
        self.E = rng.normal(size=(self.num_traits, num_env_features + 1))
        self.E /= np.linalg.norm(self.E, axis=1, keepdims=True) + 1e-12

        gene_kernel = X_gene_w_bias @ X_gene_w_bias.T
        prev_loss = np.inf
        self.loss_history = []

        for _ in range(self.num_iterations):
            env_projection = X_env_w_bias @ self.E.T
            combined_kernel = gene_kernel * (env_projection @ env_projection.T)
            alpha = np.linalg.solve(
                combined_kernel + self.gene_regularization * np.eye(num_samples),
                target,
            )
            self.G = (env_projection * alpha[:, None]).T @ X_gene_w_bias
            gene_projection = X_gene_w_bias @ self.G.T
            design_matrix = (
                gene_projection[:, :, None] * X_env_w_bias[:, None, :]
            ).reshape(num_samples, -1)
            env_coeffs = np.linalg.solve(
                design_matrix.T @ design_matrix
                + self.env_regularization * np.eye(design_matrix.shape[1]),
                design_matrix.T @ target,
            )
            self.E = env_coeffs.reshape(self.num_traits, num_env_features+1)

            env_norms = (np.linalg.norm(self.E, axis=1, keepdims=True) + 1e-12)
            self.E = self.E / env_norms
            self.G = self.G * env_norms

            predictions = self._forward(X_gene_w_bias, X_env_w_bias)
            loss = self._loss(predictions, target)
            self.loss_history.append(float(loss))
            if abs(prev_loss - loss) < 1e-8 * max(1.0, abs(prev_loss)):
                break
            prev_loss = loss

        # Refresh traits after the final optimization so they match final weights.
        self._forward(X_gene_w_bias, X_env_w_bias)
        return self

    def predict(self, X_gene:np.ndarray, X_env:np.ndarray):
        """Predict standardized growth rates for preprocessed inputs."""
        X_gene_w_bias = self._add_bias(X_gene)
        X_env_w_bias = self._add_bias(X_env)
        return self._forward(X_gene_w_bias, X_env_w_bias)
