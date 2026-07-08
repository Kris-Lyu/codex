from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
try:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    HAS_SKLEARN = True
except ModuleNotFoundError:  # pragma: no cover - used in minimal local runtimes
    HAS_SKLEARN = False

TaskType = Literal["regression", "classification"]


@dataclass
class TreePredictionModel:
    """RandomForest MVP model with an interface ready for LightGBM/XGBoost replacement."""

    task_type: TaskType
    random_seed: int = 42
    n_estimators: int = 200
    model: object = field(init=False)
    fallback_value: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if not HAS_SKLEARN:
            self.model = None
            return
        estimator = (
            RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.random_seed, n_jobs=-1, min_samples_leaf=5)
            if self.task_type == "regression"
            else RandomForestClassifier(n_estimators=self.n_estimators, random_state=self.random_seed, n_jobs=-1, min_samples_leaf=5)
        )
        self.model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("estimator", estimator),
            ]
        )

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "TreePredictionModel":
        """Fit model after dropping missing targets."""
        mask = y.notna()
        if not HAS_SKLEARN:
            clean_y = y.loc[mask].astype(float)
            if self.task_type == "classification":
                self.fallback_value = float(clean_y.mean()) if not clean_y.empty else 0.5
            else:
                self.fallback_value = float(clean_y.median()) if not clean_y.empty else 0.0
            return self
        self.model.fit(x.loc[mask], y.loc[mask].astype(int if self.task_type == "classification" else float))
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Predict target value or class label."""
        if not HAS_SKLEARN:
            if self.task_type == "classification":
                return np.full(len(x), int(self.fallback_value >= 0.5))
            return np.full(len(x), self.fallback_value)
        return self.model.predict(x)

    def predict_proba_positive(self, x: pd.DataFrame) -> np.ndarray:
        """Return positive-class probabilities for classification."""
        if self.task_type != "classification":
            raise ValueError("predict_proba_positive is only available for classification models.")
        if not HAS_SKLEARN:
            return np.full(len(x), self.fallback_value)
        proba = self.model.predict_proba(x)
        if proba.shape[1] == 1:
            return np.full(len(x), float(self.model.classes_[0]))
        positive_idx = list(self.model.classes_).index(1)
        return proba[:, positive_idx]


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, task_type: TaskType) -> dict[str, float]:
    """Evaluate regression or classification predictions."""
    mask = y_true.notna()
    if not mask.any():
        return {}
    y = y_true.loc[mask]
    pred = y_pred[mask.to_numpy()]
    if task_type == "regression":
        return {
            "mse": float(mean_squared_error(y, pred)) if HAS_SKLEARN else float(np.mean((y.to_numpy() - pred) ** 2)),
            "mae": float(mean_absolute_error(y, pred)) if HAS_SKLEARN else float(np.mean(np.abs(y.to_numpy() - pred))),
        }
    metrics = {
        "accuracy": float(accuracy_score(y.astype(int), pred.astype(int)))
        if HAS_SKLEARN
        else float((y.astype(int).to_numpy() == pred.astype(int)).mean())
    }
    try:
        metrics["auc"] = float(roc_auc_score(y.astype(int), pred)) if HAS_SKLEARN else np.nan
    except ValueError:
        metrics["auc"] = np.nan
    return metrics
