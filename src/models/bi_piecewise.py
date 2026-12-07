"""Piecewise bilinear gene-environment model trained with full-batch gradient descent."""
from typing import get_args
import numpy as np
import pandas as pd
import torch
from torch import nn
from .literals import LossType


class BiPiecewise(nn.Module):
    """Bilinear model with independent piecewise-linear gene and environment encoders.

    Each input feature is expanded into continuous linear-spline terms:
    [x, max(0, x - q1), ..., max(0, x - qK)], where the knots are
    feature-specific training-set quantiles. The expanded inputs are projected
    linearly into latent trait vectors, which interact only through a dot product.
    """

    def __init__(
        self,
        num_traits: int,
        seed=0,
        loss_metric: LossType = "mse",
        num_regions: int = 3,
        gene_regularization: float = 0.0001,
        env_regularization: float = 0.001,
        learning_rate: float = 1e-3,
        num_epochs: int = 10_000,
        verbose: bool = True,
    ):
        super().__init__()

        assert loss_metric in get_args(LossType), (
            f"loss_metric ({loss_metric}) should be one of: {get_args(LossType)}"
        )
        if num_traits < 1:
            raise ValueError("num_traits must be >= 1")
        if not isinstance(num_regions, int) or num_regions < 1:
            raise ValueError("num_regions must be an integer >= 1")

        self.num_traits = num_traits
        self.seed = seed
        self.loss_type = loss_metric
        self.loss_metric = loss_metric

        self.num_regions = num_regions
        self.gene_regularization = gene_regularization
        self.env_regularization = env_regularization
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.verbose = verbose

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gene_encoder = None
        self.env_encoder = None
        self.gene_knots = None
        self.env_knots = None
        self.loss_history = None
        self.trait_values = None

        if num_regions == 1:
            print(
                "WARNING: num_regions=1 produces a bilinear model, "
                "not a piecewise-bilinear model."
            )

    @staticmethod
    def _piecewise_transform(X: torch.Tensor, knots: np.ndarray) -> torch.Tensor:
        """Expand each feature into its raw value and feature-specific hinges."""
        knot_tensor = torch.as_tensor(knots, dtype=X.dtype, device=X.device)
        # knots has shape (num_regions - 1, num_features).
        hinge_terms = torch.relu(
            X.unsqueeze(-1) - knot_tensor.transpose(0, 1).unsqueeze(0)
        )
        # Feature-major ordering: [x_j, hinge_j1, hinge_j2, ...] for each j.
        return torch.cat((X.unsqueeze(-1), hinge_terms), dim=-1).reshape(X.shape[0], -1)

    def forward(
        self,
        X_gene: torch.Tensor,
        X_env: torch.Tensor,
        save_traits: bool = True,
    ) -> torch.Tensor:
        """Return bilinear predictions for already-preprocessed input tensors."""
        assert self.gene_encoder is not None, "Call fit() before forward()."
        assert self.env_encoder is not None, "Call fit() before forward()."
        assert self.gene_knots is not None and self.env_knots is not None
        gene_basis = self._piecewise_transform(X_gene, self.gene_knots)
        env_basis = self._piecewise_transform(X_env, self.env_knots)
        gene_traits = self.gene_encoder(gene_basis)
        env_traits = self.env_encoder(env_basis)
        predictions = torch.sum(gene_traits * env_traits, dim=1)
        if save_traits:
            gene_values = gene_traits.detach().cpu().numpy()
            env_values = env_traits.detach().cpu().numpy()
            gene_cols = [f"gene_trait_{i + 1}" for i in range(self.num_traits)]
            env_cols = [f"env_trait_{i + 1}" for i in range(self.num_traits)]
            gene_df = pd.DataFrame(gene_values, columns=gene_cols)
            env_df = pd.DataFrame(env_values, columns=env_cols)
            self.trait_values = pd.concat((gene_df, env_df), axis=1)
        return predictions

    def _loss(self, predictions, targets, print_now: bool = False):
        """Calculate prediction loss plus L2 penalties on encoder weight matrices."""
        if self.loss_type == "mape":
            epsilon = 1e-3
            denominator = torch.clamp(torch.abs(targets), min=epsilon)
            prediction_loss = torch.mean(torch.abs(predictions - targets) / denominator)
        elif self.loss_type == "mse":
            prediction_loss = torch.mean((predictions - targets) ** 2)
        else:
            raise NotImplementedError(f"loss metric not implemented: {self.loss_type}")
        gene_penalty = self.gene_regularization * torch.sum(
            self.gene_encoder.weight ** 2
        )
        env_penalty = self.env_regularization * torch.sum(
            self.env_encoder.weight ** 2
        )
        return prediction_loss + gene_penalty + env_penalty

    def fit(
        self,
        X_gene: np.ndarray,
        X_env: np.ndarray,
        y: np.ndarray,
    ):
        """Fit the model using full-batch Adam gradient descent."""
        X_gene = np.asarray(X_gene, dtype=np.float32)
        X_env = np.asarray(X_env, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if X_gene.ndim != 2 or X_env.ndim != 2:
            raise ValueError("X_gene and X_env must both be 2D arrays")
        if X_gene.shape[0] != X_env.shape[0] or X_gene.shape[0] != y.shape[0]:
            raise ValueError("X_gene, X_env, and y must contain the same number of samples")
        if X_gene.shape[0] == 0:
            raise ValueError("Training data must contain at least one sample")
        if not np.isfinite(X_gene).all() or not np.isfinite(X_env).all():
            raise ValueError("Inputs must be finite; preprocessing is not performed in this class")
        if not np.isfinite(y).all():
            raise ValueError("Targets must be finite")
        num_gene_features = X_gene.shape[1]
        num_env_features = X_env.shape[1]
        if num_gene_features == 0 or num_env_features == 0:
            raise ValueError("X_gene and X_env must each contain at least one feature")

        # Knots are feature-specific quantiles calculated from training data only.
        fractions = np.arange(1, self.num_regions) / self.num_regions
        self.gene_knots = np.quantile(X_gene, fractions, axis=0).astype(np.float32)
        self.env_knots = np.quantile(X_env, fractions, axis=0).astype(np.float32)
        gene_basis_size = num_gene_features * self.num_regions
        env_basis_size = num_env_features * self.num_regions
        torch.manual_seed(self.seed)
        self.gene_encoder = nn.Linear(gene_basis_size, self.num_traits).to(self.device)
        self.env_encoder = nn.Linear(env_basis_size, self.num_traits).to(self.device)
        target = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        X_gene_tensor = torch.as_tensor(X_gene, dtype=torch.float32, device=self.device)
        X_env_tensor = torch.as_tensor(X_env, dtype=torch.float32, device=self.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        self.loss_history = []
        self.train()
        if self.verbose:
            print(
                f"Gene basis: {num_gene_features} features x {self.num_regions} regions "
                f"-> {gene_basis_size} terms -> {self.num_traits} traits"
            )
            print(
                f"Environment basis: {num_env_features} features x {self.num_regions} regions "
                f"-> {env_basis_size} terms -> {self.num_traits} traits"
            )

        for epoch in range(1, self.num_epochs + 1):
            print_now = self.verbose and (
                (self.num_epochs < 5000 and epoch % 100 == 0)
                or epoch % 500 == 0
                or epoch == self.num_epochs
            )
            predictions = self.forward(
                X_gene_tensor, X_env_tensor, save_traits=False
            )
            loss = self._loss(predictions, target, print_now=print_now)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_value = loss.item()
            self.loss_history.append(loss_value)
            if print_now:
                print(f"Epoch {epoch} Loss: {loss_value}")

        # Store latent traits after the final optimizer update.
        self.eval()
        with torch.no_grad():
            self.forward(X_gene_tensor, X_env_tensor, save_traits=True)

        return self

    @torch.no_grad()
    def predict(self, X_gene: np.ndarray, X_env: np.ndarray) -> np.ndarray:
        """Predict growth rates for new observations."""
        if self.gene_encoder is None or self.env_encoder is None:
            raise RuntimeError("Call fit() before predict().")

        X_gene_tensor = torch.as_tensor(
            np.asarray(X_gene, dtype=np.float32), dtype=torch.float32, device=self.device
        )
        X_env_tensor = torch.as_tensor(
            np.asarray(X_env, dtype=np.float32), dtype=torch.float32, device=self.device
        )

        self.eval()
        predictions = self.forward(X_gene_tensor, X_env_tensor, save_traits=True)
        return predictions.cpu().numpy()
