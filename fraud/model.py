"""The logistic regression model: training, saving, loading and scoring.

The saved model is a small JSON file holding the scaler's means and spreads,
one coefficient per feature, the intercept and the chosen threshold. Scoring a
transaction is then just arithmetic, which is easy to audit and does not
depend on a particular scikit-learn version.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import config
from .data import Standardiser, build_features


def fraud_weight_ratio(weight, y_train) -> float:
    """How many genuine transactions one fraud is worth during training.

    For "balanced", scikit-learn gives each class the weight n / (2 * n_class),
    so the ratio between them is (#genuine / #fraud).
    """
    y = np.asarray(y_train)
    if weight == "balanced":
        n_fraud = int(y.sum())
        if n_fraud == 0:
            raise ValueError("training data has no fraud")
        return float((len(y) - n_fraud) / n_fraud)
    return float(weight)


def fit_logistic(X: np.ndarray, y, weight) -> LogisticRegression:
    """Fit a logistic regression with the given fraud weight (1 = no weighting)."""
    class_weight = "balanced" if weight == "balanced" else {0: 1.0, 1: float(weight)}
    model = LogisticRegression(
        class_weight=class_weight,
        # Regularisation is left at scikit-learn's default (a mild L2 penalty).
        max_iter=5000,
        random_state=config.SEED,
    )
    return model.fit(X, np.asarray(y))


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class FraudModel:
    """Everything needed to score a transaction, in plain numbers."""

    features: list[str]
    mean: list[float]
    scale: list[float]
    coefficients: list[float]
    intercept: float
    fraud_weight: float
    threshold: float
    costs: dict = field(default_factory=dict)
    notes: str = ""

    @classmethod
    def from_fitted(cls, scaler: Standardiser, model: LogisticRegression, fraud_weight: float,
                    threshold: float, costs: dict, notes: str = "") -> "FraudModel":
        return cls(
            features=list(config.FEATURES),
            mean=[float(v) for v in scaler.mean_],
            scale=[float(v) for v in scaler.scale_],
            coefficients=[float(v) for v in model.coef_[0]],
            intercept=float(model.intercept_[0]),
            fraud_weight=float(fraud_weight),
            threshold=float(threshold),
            costs=costs,
            notes=notes,
        )

    def linear_score(self, transactions: pd.DataFrame) -> np.ndarray:
        X = build_features(transactions)[self.features].to_numpy(dtype=float)
        Z = (X - np.asarray(self.mean)) / np.asarray(self.scale)
        return Z @ np.asarray(self.coefficients) + self.intercept

    def score(self, transactions: pd.DataFrame) -> np.ndarray:
        """The model's fraud score between 0 and 1 (inflated by the class weight)."""
        return sigmoid(self.linear_score(transactions))

    def contributions(self, transaction: pd.DataFrame) -> pd.Series:
        """How much each feature pushed one transaction's log-odds up or down."""
        X = build_features(transaction)[self.features].to_numpy(dtype=float)[0]
        z = (X - np.asarray(self.mean)) / np.asarray(self.scale)
        return pd.Series(z * np.asarray(self.coefficients), index=self.features)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FraudModel":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
