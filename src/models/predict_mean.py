
import numpy as np


class MeanBaseline:
    """Baseline model that predicts the mean training growth rate."""

    def __init__(
        self,
        num_traits: int,
        seed=0,
        loss_metric: str = "mse", # unused. Here for api
    ):
        if loss_metric not in ("mse", "mape"):
            raise ValueError("loss_metric must be 'mse' or 'mape'")

        self.num_traits = num_traits
        self.seed = seed
        self.loss_type = loss_metric

        self.mean = None
        self.traits = None
        self.is_fitted = False

    def forward(self, X_gene, X_env, save_traits: bool = True):
        """Predict the training mean for every sample."""

        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before forward().")

        predictions = np.full(
            len(X_gene),
            self.mean,
            dtype=float,
        )

        return predictions

    def fit(
        self,
        X_gene: np.ndarray,
        X_env: np.ndarray,
        y: np.ndarray,
    ):
        """Calculate and store the mean of the training targets."""

        y = np.asarray(y, dtype=float).reshape(-1)

        if len(y) == 0:
            raise ValueError("Training targets cannot be empty.")

        if not np.isfinite(y).all():
            raise ValueError("Training targets must be finite.")

        self.mean = float(np.mean(y))
        self.is_fitted = True

        return self

    def predict(
        self,
        X_gene: np.ndarray,
        X_env: np.ndarray,
    ) -> np.ndarray:
        """Predict the training mean for every input sample."""

        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predict().")

        return self.forward(X_gene, X_env)