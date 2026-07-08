from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.models.tree_model import TreePredictionModel


def numeric_feature_matrix(df: pd.DataFrame, feature_list: list[str]) -> pd.DataFrame:
    """Select configured numeric features and coerce missing configured columns."""
    out = pd.DataFrame(index=df.index)
    for col in feature_list:
        out[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.NA
    return out.replace([np.inf, -np.inf], np.nan).astype(float)


def train_tree_models(master: pd.DataFrame, model_config: dict[str, Any]) -> dict[str, TreePredictionModel]:
    """Train MVP RandomForest models for configured 30/60 day targets."""
    feature_list = model_config.get("feature_list", [])
    x = numeric_feature_matrix(master, feature_list)
    seed = int(model_config.get("random_seed", 42))
    models: dict[str, TreePredictionModel] = {}
    for horizon in model_config.get("prediction_horizons", [30, 60]):
        reg_target = f"future_{horizon}d_excess_return_vs_benchmark"
        clf_target = f"future_{horizon}d_outperform_benchmark_label"
        if reg_target in master:
            models[f"reg_{horizon}d"] = TreePredictionModel("regression", random_seed=seed).fit(x, master[reg_target])
        if clf_target in master:
            models[f"clf_{horizon}d"] = TreePredictionModel("classification", random_seed=seed).fit(x, master[clf_target])
    return models
