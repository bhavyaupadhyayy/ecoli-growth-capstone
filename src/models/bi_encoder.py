
"""Bi-encoder genes-traits-environment model, fit with full gradient descent."""
from typing import get_args
import numpy as np
import pandas as pd
import torch
from torch import nn
from .literals import LossType, Connector

class BiEncoderGD(nn.Module):
    """Bi-Encoder Model trained with Gradient Descent."""

    def __init__(
            self,
            num_traits: int,
            seed=0,
            gene_regularization=0.0001,
            env_regularization=0.001,
            learning_rate=1e-3,
            num_epochs=1000,
            gene_hidden_layer_sizes: list | float = [0.5, 0.3],
            env_hidden_layer_sizes: list | float = [0.3],
            activation:str = "relu",
            loss_metric:LossType = "mse",
            connector:Connector = "dot",
            print_msgs=True,
        ):
        super().__init__()
        assert loss_metric in get_args(LossType), f"loss_metric ({loss_metric}) should be one of: {get_args(LossType)}"
        assert connector in get_args(Connector), f"connector ({Connector}) should be one of: {get_args(Connector)}"
        self.loss_metric = loss_metric
        # Model settings
        self.num_traits = num_traits
        self.gene_regularization = gene_regularization
        self.env_regularization = env_regularization
        self.learning_rate = learning_rate

        if isinstance(gene_hidden_layer_sizes, (float, int)):
            gene_hidden_layer_sizes = [gene_hidden_layer_sizes]
        if isinstance(env_hidden_layer_sizes, (float, int)):
            env_hidden_layer_sizes = [env_hidden_layer_sizes]

        # Encoder hyperparameters
        self.gene_hidden_layer_sizes = gene_hidden_layer_sizes
        self.env_hidden_layer_sizes = env_hidden_layer_sizes
        self.activation = activation

        # Validate hyperparameters
        hidden_sizes = {"gene": gene_hidden_layer_sizes, "env":env_hidden_layer_sizes}
        for size_type, sizes_list in hidden_sizes.items():
            for i, size in enumerate(sizes_list):
                descending_msg = f"each size in {size_type}_hidden_layer_sizes must be less than the last."
                float_msg = f"each size in {size_type}_hidden_layer_sizes must be a positive float between 0 and 1."
                assert 0 < size < 1, f"{float_msg}\n\tWas: {sizes_list}"
                if i > 0:
                    assert sizes_list[i] < sizes_list[i-1], f"{descending_msg}\n\tWas: {sizes_list}"

        # Device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Training settings/history
        self.seed = seed
        self.num_epochs = num_epochs
        self.loss_history = None

        # Encoders (initialized in fit once input dimensions are known)
        self.gene_encoder = None
        self.env_encoder = None

        # Trait values for plotting
        self.trait_values = None

        self.print_msgs = print_msgs

    def _get_activation(self):
        """Return the requested activation function."""
        activations = {
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid,
            "gelu": nn.GELU,
            "leaky_relu": nn.LeakyReLU,
            "elu": nn.ELU,
        }
        if isinstance(self.activation, str):
            name = self.activation.lower()
            if name not in activations:
                raise ValueError(
                    f"Unknown activation: {self.activation}. "
                    f"Available options: {list(activations.keys())}"
                )
            return activations[name]()
        if isinstance(self.activation, type) and issubclass(
            self.activation, nn.Module
        ):
            return self.activation()
        raise ValueError(
            "activation must be a supported string or nn.Module class."
        )

    def _build_encoder(self, input_size: int, hidden_sizes:list):
        """Build an encoder with a configurable number of hidden layers. 
        The output layer is the traits vector."""
        layers = []
        prev_size = input_size
        if self.print_msgs:
            print("Encoder dimensions:", end="\n\t")
            print(f"{input_size} -> ", end="")
        for proportion in hidden_sizes:
            hidden_size = max(1, int(prev_size * proportion))
            if self.print_msgs:
                print(f"{hidden_size} -> ", end="")
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(self._get_activation())
            prev_size = hidden_size

        if self.print_msgs:
            print(self.num_traits)
        # final layer should not include an activation function
        layers.append(nn.Linear(prev_size, self.num_traits))

        
        encoder = nn.Sequential(*layers)
        return encoder

    def forward(self, X_gene_tensor: torch.Tensor, 
                X_env_tensor: torch.Tensor, save_traits:bool=True) -> torch.Tensor:
        """Calculate bilinear predictions using the two encoders."""
        assert self.gene_encoder is not None, "gene_encoder must not be None"
        assert self.env_encoder is not None, "env_encoder must not be None"
        # Encode gene and environment inputs independently
        gene_traits = self.gene_encoder(X_gene_tensor)
        env_traits = self.env_encoder(X_env_tensor)
        # prediction = dot product of traits outputted by the encoders
        predictions = (gene_traits * env_traits).sum(dim=1)
        # Store trait values for plotting
        if save_traits:
            gene_values = gene_traits.detach().cpu().numpy()
            env_values = env_traits.detach().cpu().numpy()
            gene_cols = [f"gene_trait_{i+1}" for i in range(self.num_traits)]
            env_cols = [f"env_trait_{i+1}" for i in range(self.num_traits)]
            gene_df = pd.DataFrame(gene_values, columns=gene_cols)
            env_df = pd.DataFrame(env_values, columns=env_cols)
            self.trait_values = pd.concat([gene_df, env_df], axis=1)
        return predictions

    def _loss(self, predictions, targets, print_now=False):
        """Calculate prediction error and L2 regularization."""
        assert self.gene_encoder is not None, "gene_encoder must not be None"
        assert self.env_encoder is not None, "env_encoder must not be None"
        prediction_loss = None
        if self.loss_metric == "mape":
            epsilon = 1e-3
            pos_targets = torch.clamp(torch.abs(targets), min=epsilon)
            prediction_loss = torch.mean(torch.abs(predictions - targets) / pos_targets)
        elif self.loss_metric == "mse":
            prediction_loss = torch.mean((predictions - targets) ** 2)
        else:
            raise NotImplementedError(f"loss metric not implemented: {self.loss_metric}")
        # L2 regularization of encoder parameters
        gene_penalty = self.gene_regularization * sum(
            torch.sum(param ** 2)
            for param in self.gene_encoder.parameters()
        )
        env_penalty = self.env_regularization * sum(
            torch.sum(param ** 2)
            for param in self.env_encoder.parameters()
        )
        if print_now and self.print_msgs:
            print(f"prediction_loss: {prediction_loss.item():.4f}, gene_penalty: {gene_penalty:.4f}, env_penalty: {env_penalty:.4f}", end  = " | ")
        return prediction_loss + gene_penalty + env_penalty

    def fit(self, X_gene: np.ndarray, X_env: np.ndarray, y: np.ndarray,):
        """Fit the bi-encoder model using Gradient Descent."""
        num_samples, num_gene_features = X_gene.shape
        _, num_env_features = X_env.shape
        target = torch.tensor(y, dtype=torch.float32, device=self.device).reshape(-1)
        X_gene_tensor = torch.tensor(X_gene, dtype=torch.float32, device=self.device)
        X_env_tensor = torch.tensor(X_env, dtype=torch.float32, device=self.device)
        # Initialize encoders
        torch.manual_seed(self.seed)
        self.gene_encoder = self._build_encoder(
            num_gene_features, self.gene_hidden_layer_sizes).to(self.device)
        self.env_encoder = self._build_encoder(
            num_env_features, self.env_hidden_layer_sizes).to(self.device)
        # Optimizer includes all encoder parameters
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        self.loss_history = []
        # Gradient descent
        self.train()
        for epoch in range(1, self.num_epochs + 1):
            print_now = (
                (self.num_epochs < 5_000 and epoch % 100 == 0)
                or epoch % 500 == 0
                or epoch == self.num_epochs
            ) and self.print_msgs
            predictions = self.forward(X_gene_tensor, X_env_tensor, save_traits=False)
            loss = self._loss(predictions, target, print_now=print_now)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if print_now:
                print(f"Epoch {epoch} Loss: {loss.item()}")
            self.loss_history.append(loss.item())
        # Refresh trait values after the final optimizer step
        self.eval()
        with torch.no_grad():
            self.forward(X_gene_tensor, X_env_tensor, save_traits=True)
        return self

    @torch.no_grad()
    def predict(self, X_gene: np.ndarray, X_env: np.ndarray,) -> np.ndarray:
        """Predict growth rate for new observations."""
        self.eval()
        X_gene_tensor = torch.tensor(X_gene, dtype=torch.float32, device=self.device)
        X_env_tensor = torch.tensor(X_env, dtype=torch.float32, device=self.device)
        predictions_tensor = self.forward(X_gene_tensor, X_env_tensor, save_traits=True)
        return predictions_tensor.cpu().numpy()
