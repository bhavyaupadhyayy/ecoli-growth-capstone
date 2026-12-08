"""
Adapters for Mitra-v2, TabPFN-v2, and TabDPT.
X_gene and X_env are concatenated column-wise.

Dependencies:
    pip install "autogluon.tabular[mitra,tabpfn,tabdpt]"  # Mitra/TabDPT + AG
    pip install tabpfn                                # TabPFN-v2 direct API

Mitra-v2 additionally uses AutoGluon's MITRA model integration and the
Mitra-v2 Hugging Face checkpoints.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.utils.multiclass import type_of_target
# from tabpfn import TabPFNClassifier, TabPFNRegressor
# from tabpfn.constants import ModelVersion
# from autogluon.tabular import TabularPredictor


def _join_features(X_gene: np.ndarray, X_env: np.ndarray) -> np.ndarray:
    """Combine gene and trait/environment features without scaling."""
    X_gene = np.asarray(X_gene)
    X_env = np.asarray(X_env)

    if X_gene.ndim == 1:
        X_gene = X_gene.reshape(-1, 1)
    if X_env.ndim == 1:
        X_env = X_env.reshape(-1, 1)
    if X_gene.ndim != 2 or X_env.ndim != 2:
        raise ValueError("X_gene and X_env must be 1D or 2D arrays.")
    if X_gene.shape[0] != X_env.shape[0]:
        raise ValueError(
            f"Row mismatch: X_gene has {X_gene.shape[0]} rows, "
            f"X_env has {X_env.shape[0]} rows."
        )

    return np.concatenate((X_gene, X_env), axis=1)


def _infer_problem_type(y: np.ndarray) -> str:
    """Infer classification vs regression from the target."""
    y = np.asarray(y).reshape(-1)
    target_kind = type_of_target(y)
    if target_kind in ("binary", "multiclass"):
        return "classification"
    if target_kind in ("continuous", "continuous-multioutput"):
        return "regression"
    raise ValueError(
        f"Unsupported target type {target_kind!r}; y must be a "
        "1D classification or regression target."
    )


def _validate_training_data(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).reshape(-1)
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X has {X.shape[0]} rows but y has {y.shape[0]} values."
        )
    if X.shape[1] == 0:
        raise ValueError("At least one input feature is required.")
    if not np.isfinite(X).all():
        raise ValueError("Input features contain NaN or infinite values.")
    if not np.isfinite(y).all():
        raise ValueError("Target contains NaN or infinite values.")
    return y


class _AutoGluonFoundationModel:
    """Shared AutoGluon wrapper used by Mitra-v2 and TabDPT."""

    MODEL_NAME = ""
    MODEL_PARAMS: dict[str, Any] = {}

    def __init__(
        self,
        num_traits: int,
        seed: int = 0,
        time_limit: Optional[int] = None,
        path: Optional[str] = None,
        verbosity: int = 4,
        **model_params: Any, # unused, just here for API with train_and_test
    ):
        self.num_traits = num_traits
        self.seed = seed
        self.time_limit = time_limit
        self.path = path
        self.verbosity = verbosity
        self.model_params = {**self.MODEL_PARAMS}
        self.predictor = None
        self.problem_type_: Optional[str] = None
        self.feature_count_: Optional[int] = None

    def fit(
        self,
        X_gene: np.ndarray,
        X_env: np.ndarray,
        y: np.ndarray,
    ):
        from autogluon.tabular import TabularPredictor

        X = _join_features(X_gene, X_env)
        y = _validate_training_data(X, y)
        self.problem_type_ = _infer_problem_type(y)
        self.feature_count_ = X.shape[1]

        # AutoGluon requires named columns. These names do not alter values.
        columns = [f"feature_{i}" for i in range(X.shape[1])]
        train_data = pd.DataFrame(X, columns=columns)
        label_column = "__target__"
        train_data[label_column] = y

        predictor_path = self.path
        if predictor_path is None:
            predictor_path = tempfile.mkdtemp(
                prefix=f"{self.__class__.__name__.lower()}_"
            )

        self.predictor = TabularPredictor(
            label=label_column,
            problem_type=self.problem_type_,
            path=predictor_path,
            verbosity=self.verbosity,
        )

        self.predictor.fit(
            train_data=train_data,
            hyperparameters={self.MODEL_NAME: dict(self.model_params)},
            time_limit=self.time_limit,
        )
        return self

    def predict(
        self,
        X_gene: np.ndarray,
        X_env: np.ndarray,
    ) -> np.ndarray:
        if self.predictor is None:
            raise RuntimeError("Call fit() before predict().")

        X = _join_features(X_gene, X_env)
        if X.shape[1] != self.feature_count_:
            raise ValueError(
                f"Expected {self.feature_count_} features, got {X.shape[1]}."
            )
        if not np.isfinite(X).all():
            raise ValueError("Input features contain NaN or infinite values.")

        columns = [f"feature_{i}" for i in range(X.shape[1])]
        test_data = pd.DataFrame(X, columns=columns)
        return np.asarray(self.predictor.predict(test_data))


class MitraV2(_AutoGluonFoundationModel):
    """
    Mitra-v2 adapter.

    Uses AutoGluon's MITRA model with the Mitra-v2 Hugging Face checkpoint.
    The checkpoint is selected automatically for classification/regression.
    """

    MODEL_NAME = "MITRA"

    def fit(
        self,
        X_gene: np.ndarray,
        X_env: np.ndarray,
        y: np.ndarray,
    ):
        # Mitra-v2 publishes separate classification and regression checkpoints.
        y_array = np.asarray(y).reshape(-1)
        problem_type = _infer_problem_type(y_array)

        checkpoint = (
            "autogluon/mitra-classifier-2"
            if problem_type == "classification"
            else "autogluon/mitra-regressor-2"
        )
        self.model_params.setdefault("hf_model", checkpoint)
        self.model_params.setdefault("fine_tune", False)
        return super().fit(X_gene, X_env, y_array)


class TabPFNV2:
    """
    TabPFN-v2 adapter using Prior Labs' version-pinned estimator.

    TabPFN-v2 is selected explicitly so an installed newer TabPFN default
    (for example v3.x) is not used accidentally.
    """

    def __init__(
        self,
        num_traits: int,
        seed: int = 0,
        n_estimators: int = 4,
        device: str = "auto",
        **model_params: Any, # unused, just here for API with train_and_test
    ):
        self.num_traits = num_traits
        self.seed = seed
        self.n_estimators = n_estimators
        self.device = device
        self.estimator = None
        self.problem_type_: Optional[str] = None
        self.feature_count_: Optional[int] = None

    def fit(
        self,
        X_gene: np.ndarray,
        X_env: np.ndarray,
        y: np.ndarray,
    ):
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.constants import ModelVersion
        X = _join_features(X_gene, X_env)
        y = _validate_training_data(X, y)
        self.problem_type_ = _infer_problem_type(y)
        self.feature_count_ = X.shape[1]

        estimator_class = (
            TabPFNClassifier
            if self.problem_type_ == "classification"
            else TabPFNRegressor
        )
        self.estimator = estimator_class.create_default_for_version(
            ModelVersion.V2,
            n_estimators=self.n_estimators,
            random_state=self.seed,
            device=self.device,
        )
        self.estimator.fit(X, y)
        return self

    def predict(
        self,
        X_gene: np.ndarray,
        X_env: np.ndarray,
    ) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("Call fit() before predict().")

        X = _join_features(X_gene, X_env)
        if X.shape[1] != self.feature_count_:
            raise ValueError(
                f"Expected {self.feature_count_} features, got {X.shape[1]}."
            )
        if not np.isfinite(X).all():
            raise ValueError("Input features contain NaN or infinite values.")

        return np.asarray(self.estimator.predict(X))


class TabDPT(_AutoGluonFoundationModel):
    """TabDPT adapter using AutoGluon's native TABDPT integration."""

    MODEL_NAME = "TABDPT"
