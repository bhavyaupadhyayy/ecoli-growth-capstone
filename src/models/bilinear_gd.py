"""Bilinear genes-traits-environment model, fit with full gradient descent

There is an option to specify a 'connector'. The idea behind it is as follows:
Dot product is analagous to cosine of 2 vectors; a•b = ||a||*||b||*cos(theta).
Since the bilinear model struggles to predict small growth rates, 
it was hypothesised that dot product was too unforgiving since only nearly-perpendicular 
vectors produce values close to 0. Therefore, we tried out 1-sin(theta) and cos^2(theta),
which stay close to 0 for more values of theta.
"""
from typing import get_args
import numpy as np
import pandas as pd
import torch
from torch import nn
from .literals import Connector, LossType

class BilinearGD(nn.Module):
    """Bilinear Model trained with Gradient Descent"""
    def __init__(
            self, num_traits:int, seed=0,
            gene_regularization=0.001, env_regularization=0.01,
            learning_rate=1e-3, num_epochs=50_000,
            loss_metric:LossType="mse", connector:Connector="dot",
        ):
        assert loss_metric in get_args(LossType), f"loss_metric ({loss_metric}) should be one of: {get_args(LossType)}"
        assert connector in get_args(Connector), f"connector ({connector}) must be one of: {get_args(connector)}"
        super().__init__()
        # model settings
        self.num_traits = num_traits
        self.gene_regularization = gene_regularization
        self.env_regularization = env_regularization
        self.loss_metric = loss_metric
        self.learning_rate = learning_rate
        self.connector = connector

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # training settings/history
        self.seed = seed
        self.num_epochs = num_epochs
        self.loss_history = None
        self.G = None
        self.E = None

        self.trait_values = None

    def _add_bias(self, X:np.ndarray) -> np.ndarray:
        """Append a constant feature for the model bias."""
        return np.hstack([X, np.ones((X.shape[0], 1))])

    def _connect(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the selected vector operation along the last dimension.

        Supports arbitrary-dimensional vectors and batched inputs.
        shape = num_samples, num_traits
        """
        dot = torch.sum(a * b, dim=-1)
        if self.connector == "dot":
            return dot

        norm_a = torch.linalg.vector_norm(a, dim=-1)
        norm_b = torch.linalg.vector_norm(b, dim=-1)
        norm_product = norm_a * norm_b
        norm_product_pos = norm_product.clamp_min(1e-12)

        # Use signed connectors rather than dot^2 (unsigned)
        dot_squared = dot * torch.abs(dot)

        if self.connector == "one_minus_sin":
            # Generalized cross-product magnitude (wedge product).
            wedge_sq = torch.clamp(norm_product**2 - dot**2, min=0.0)

            # Smooth square root to avoid infinite gradients at zero.
            eps = 1e-6
            smooth_eps = eps * (norm_product + 1.0)
            wedge = torch.sqrt(wedge_sq + smooth_eps**2) - smooth_eps
            # Equivalent to norm_product * (1 - sin(theta)).
            # Signed version preserves the sign of the dot product.
            return dot_squared / (norm_product_pos + wedge)

        if self.connector == "cos_squared":
            # Equivalent to norm_product * cos(theta)^2.
            # Signed version preserves the sign of the dot product.
            return dot_squared / norm_product_pos

        raise NotImplementedError(f"Unknown connector: {self.connector}")

    def forward(self, X_gene_tensor:torch.Tensor, 
                 X_env_tensor:torch.Tensor, save_traits:bool=True) -> torch.Tensor:
        """Calculate bilinear predictions and store traits df.
        NOTE: Make sure that both X input arrays already have a bias column included
        """
        assert self.G is not None and self.E is not None, "G and E must not be None"
        projected_genes = X_gene_tensor @ self.G.T
        projected_env = X_env_tensor @ self.E.T
        predictions = self._connect(projected_genes, projected_env)
        # storing trait values for plotting
        if save_traits:
            gene_traits = projected_genes.detach().cpu().numpy()
            env_traits = projected_env.detach().cpu().numpy()
            gene_cols=[f"gene_trait_{i+1}" for i in range(self.num_traits)]
            env_cols=[f"env_trait_{i+1}" for i in range(self.num_traits)]
            gene_df = pd.DataFrame(gene_traits, columns=gene_cols)
            env_df = pd.DataFrame(env_traits, columns=env_cols)
            self.trait_values = pd.concat([gene_df, env_df], axis=1)
        return predictions

    def _loss(self, predictions, targets):
        """Calculate prediction error and L2 regularization."""
        assert self.G is not None and self.E is not None, "G and E must not be None"
        prediction_loss = None
        if self.loss_metric == "mape":
            epsilon = 1e-3
            pos_targets = torch.clamp(torch.abs(targets), min=epsilon)
            prediction_loss = torch.mean(torch.abs(predictions - targets) / pos_targets)
        elif self.loss_metric == "mse":
            prediction_loss = torch.mean((predictions - targets) ** 2)
        else:
            raise NotImplementedError(f"loss metric not implemented: {self.loss_metric}")
        gene_penalty = self.gene_regularization * torch.sum(self.G ** 2)
        env_penalty = self.env_regularization * torch.sum(self.E ** 2)
        return prediction_loss + gene_penalty + env_penalty

    def fit(self, X_gene:np.ndarray, X_env:np.ndarray, y:np.ndarray):
        """Fit the Bilinear model using Gradient Descent"""
        num_samples, num_gene_features = X_gene.shape
        num_env_features = X_env.shape[1]
        target = torch.tensor(y, dtype=torch.float32, device=self.device)
        X_gene_w_bias = self._add_bias(X_gene)
        X_env_w_bias = self._add_bias(X_env)
        X_gene_tensor = torch.tensor(X_gene_w_bias, dtype=torch.float32, device=self.device)
        X_env_tensor = torch.tensor(X_env_w_bias, dtype=torch.float32, device=self.device)
        # build model: fill G & E weight matrices with random Normal values
        torch.manual_seed(self.seed)
        # the +1 is for the added bias term.
        self.G = nn.Parameter(torch.randn(
            self.num_traits, num_gene_features + 1, device=self.device))
        self.E = nn.Parameter(torch.randn(
            self.num_traits, num_env_features + 1, device=self.device))

        optimizer = torch.optim.Adam([self.G, self.E], lr=self.learning_rate)
        self.loss_history = []
        # gradient descent
        for epoch in range(1, self.num_epochs+1):
            predictions = self.forward(X_gene_tensor, X_env_tensor, save_traits=False)
            loss = self._loss(predictions, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print_now = (self.num_epochs < 10_000) or (epoch % 500 == 0) or (epoch == self.num_epochs)
            if print_now:
                print(f"Epoch {epoch} Loss: {loss.item()}")
            self.loss_history.append(loss.item())
        # Refresh traits after the final optimizer step so they match final weights.
        with torch.no_grad():
            self.forward(X_gene_tensor, X_env_tensor, save_traits=True)
        return self

    @torch.no_grad()
    def predict(self, X_gene:np.ndarray, X_env:np.ndarray) -> np.ndarray:
        """Predict growth rate for new observations."""
        self.eval()
        X_gene_w_bias = self._add_bias(X_gene)
        X_env_w_bias = self._add_bias(X_env)
        X_gene_tensor = torch.tensor(X_gene_w_bias, dtype=torch.float32, device=self.device)
        X_env_tensor = torch.tensor(X_env_w_bias, dtype=torch.float32, device=self.device)
        predictions_tensor = self.forward(X_gene_tensor, X_env_tensor, save_traits=True)
        predictions_array = predictions_tensor.detach().cpu().numpy()
        return predictions_array
