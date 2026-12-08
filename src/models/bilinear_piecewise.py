
"""Bilinear gene-trait-environment model with a leaky piecewise connection."""
from typing import get_args
import numpy as np
import pandas as pd
import torch
from torch import nn
from .literals import LossType


class BilinearPiecewise(nn.Module):
    """Bilinear model with a continuous, three-regime piecewise connection."""

    def __init__(
        self,
        num_traits: int,
        seed=0,
        gene_regularization=0.001,
        env_regularization=0.01,
        learning_rate=0.002,
        num_epochs=50_000,
        loss_metric: LossType = "mse",
        init_z_low=-0.5,
        init_z_high=0.5,
        init_ymin=0.15,
        init_ymax=1.4,
        leak=0.05,
        verbose=True,
    ):
        super().__init__()

        assert loss_metric in get_args(LossType), (
            f"loss_metric ({loss_metric}) should be one of: "
            f"{get_args(LossType)}"
        )

        self.num_traits = num_traits
        self.seed = seed
        self.loss_metric = loss_metric

        # Training hyperparameters
        self.gene_regularization = gene_regularization
        self.env_regularization = env_regularization
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.verbose = verbose

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Piecewise initialization parameters
        self.init_z_low = init_z_low
        self.init_z_high = init_z_high
        self.init_ymin = init_ymin
        self.init_ymax = init_ymax
        self.leak = leak

        self.G = None
        self.E = None
        # Piecewise connection parameters
        self.z_low = nn.Parameter(torch.tensor(float(init_z_low)))
        self.delta_z = nn.Parameter(
            torch.tensor(float(init_z_high - init_z_low))
        )
        self.mu_min = nn.Parameter(torch.tensor(float(init_ymin)))
        self.delta_mu = nn.Parameter(
            torch.tensor(float(init_ymax - init_ymin))
        )
        self.loss_history = None
        self.trait_values = None

    def forward(
        self,
        X_gene_tensor: torch.Tensor,
        X_env_tensor: torch.Tensor,
        save_traits: bool = True,
    ) -> torch.Tensor:
        """Calculate bilinear trait interactions and piecewise predictions."""
        assert self.G is not None, "Gene projection must be initialized."
        assert self.E is not None, "Environment projection must be initialized."
        # Project genes and environments into trait space.
        gene_traits = self.G(X_gene_tensor)
        env_traits = self.E(X_env_tensor)
        # Bilinear interaction.
        z = torch.sum(gene_traits * env_traits, dim=1)
        # Constrain piecewise parameters.
        z_l = self.z_low
        z_h = z_l + torch.clamp(torch.abs(self.delta_z), min=0.1)
        y_min = torch.clamp(self.mu_min, min=0.02)
        y_max = y_min + torch.clamp(
            torch.abs(self.delta_mu), min=0.2
        )
        main_slope = (y_max - y_min) / (z_h - z_l)
        leak_slope = self.leak * main_slope
        # Continuous leaky piecewise connection.
        left = y_min + leak_slope * (z - z_l)
        mid = y_min + main_slope * (z - z_l)
        right = y_max + leak_slope * (z - z_h)
        predictions = torch.where(
            z < z_l,
            left,
            torch.where(z > z_h, right, mid),
        )
        # Store trait values for plotting.
        if save_traits:
            gene_values = gene_traits.detach().cpu().numpy()
            env_values = env_traits.detach().cpu().numpy()
            gene_cols = [
                f"gene_trait_{i+1}" for i in range(self.num_traits)
            ]
            env_cols = [
                f"env_trait_{i+1}" for i in range(self.num_traits)
            ]
            gene_df = pd.DataFrame(gene_values, columns=gene_cols)
            env_df = pd.DataFrame(env_values, columns=env_cols)
            self.trait_values = pd.concat(
                [gene_df, env_df], axis=1
            )
        return predictions

    def _compute_sample_weights(self, y: np.ndarray) -> np.ndarray:
        """Calculate regime-balanced inverse sample weights."""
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

    def _loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor = None,
        print_now: bool = False,
    ) -> torch.Tensor:
        """Calculate prediction error and explicit L2 regularization."""
        assert self.G is not None, "Gene projection must be initialized."
        assert self.E is not None, "Environment projection must be initialized."
        if self.loss_metric == "mse":
            errors = (predictions - targets) ** 2
        elif self.loss_metric == "mape":
            epsilon = 1e-3
            denominator = torch.clamp(torch.abs(targets), min=epsilon)
            errors = torch.abs(predictions - targets) / denominator
        else:
            raise NotImplementedError(
                f"Loss metric not implemented: {self.loss_metric}"
            )
        if sample_weights is not None:
            prediction_loss = torch.mean(sample_weights * errors)
        else:
            prediction_loss = torch.mean(errors)
        
        gene_penalty = self.gene_regularization * sum(
            torch.sum(param ** 2) for param in self.G.parameters()
        )
        env_penalty = self.env_regularization * sum(
            torch.sum(param ** 2) for param in self.E.parameters()
        )
        if print_now and self.verbose:
            print(
                f"prediction_loss: {prediction_loss.item():.4f}, "
                f"gene_penalty: {gene_penalty.item():.4f}, "
                f"env_penalty: {env_penalty.item():.4f}",
                end=" | ",
            )
        return prediction_loss + gene_penalty + env_penalty

    def fit(
        self,
        X_gene: np.ndarray,
        X_env: np.ndarray,
        y: np.ndarray,
    ):
        """Fit the bilinear piecewise model using full-batch gradient descent."""

        num_samples, num_gene_features = X_gene.shape
        _, num_env_features = X_env.shape

        # Convert inputs to tensors without preprocessing.
        target = torch.tensor(
            y, dtype=torch.float32, device=self.device
        ).reshape(-1)

        X_gene_tensor = torch.tensor(
            X_gene, dtype=torch.float32, device=self.device
        )

        X_env_tensor = torch.tensor(
            X_env, dtype=torch.float32, device=self.device
        )

        # Initialize projections.
        torch.manual_seed(self.seed)

        self.G = nn.Linear(
            num_gene_features, self.num_traits, bias=True
        ).to(self.device)

        self.E = nn.Linear(
            num_env_features, self.num_traits, bias=True
        ).to(self.device)

        # Move piecewise parameters to the selected device.
        self.to(self.device)

        # Initialize optimizer after all trainable parameters exist.
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.learning_rate
        )

        # Tyler's regime-balanced sample weights.
        weights = self._compute_sample_weights(y)

        sample_weights = torch.tensor(
            weights, dtype=torch.float32, device=self.device
        )

        self.loss_history = []

        if self.verbose:
            print(
                f"Training BilinearPiecewise: "
                f"{num_samples:,} samples, "
                f"{num_gene_features} genes, "
                f"{num_env_features} environment features, "
                f"{self.num_traits} traits"
            )

        self.train()

        # Full-batch gradient descent.
        for epoch in range(1, self.num_epochs + 1):

            optimizer.zero_grad()

            predictions = self.forward(
                X_gene_tensor,
                X_env_tensor,
                save_traits=False,
            )

            loss = self._loss(
                predictions,
                target,
                sample_weights=sample_weights,
            )

            loss.backward()
            optimizer.step()

            self.loss_history.append(loss.item())

            print_now = (
                (self.num_epochs < 5000 and epoch % 100 == 0)
                or epoch % 500 == 0
                or epoch == self.num_epochs
            )

            if print_now and self.verbose:
                print(
                    f"Epoch {epoch}/{self.num_epochs} "
                    f"Loss: {loss.item():.6f}"
                )

        # Refresh trait values after the final optimizer step.
        self.eval()

        with torch.no_grad():
            self.forward(
                X_gene_tensor,
                X_env_tensor,
                save_traits=True,
            )

        return self

    @torch.no_grad()
    def predict(
        self,
        X_gene: np.ndarray,
        X_env: np.ndarray,
    ) -> np.ndarray:
        """Predict growth rates for new observations."""

        self.eval()

        X_gene_tensor = torch.tensor(
            X_gene, dtype=torch.float32, device=self.device
        )

        X_env_tensor = torch.tensor(
            X_env, dtype=torch.float32, device=self.device
        )

        predictions = self.forward(
            X_gene_tensor,
            X_env_tensor,
            save_traits=True,
        )

        return predictions.cpu().numpy()
