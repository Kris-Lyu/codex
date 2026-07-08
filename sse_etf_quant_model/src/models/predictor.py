from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.models.baseline_model import BaselineRuleBasedModel
from src.models.model_trainer import numeric_feature_matrix, train_tree_models
from src.models.ranking_model import rank_by_score


def predict_latest(master: pd.DataFrame, model_config: dict[str, Any]) -> pd.DataFrame:
    """Train on historical labeled rows and predict the latest available date."""
    latest_date = pd.to_datetime(master["date"]).max()
    latest = master[pd.to_datetime(master["date"]) == latest_date].copy()
    train = master[pd.to_datetime(master["date"]) < latest_date].copy()
    baseline = BaselineRuleBasedModel().predict(latest)
    if train.empty:
        out = baseline
        out["predicted_30d_excess_return"] = out["final_score"]
        out["predicted_60d_excess_return"] = out["final_score"]
        out["outperform_benchmark_probability_30d"] = 0.5
        out["outperform_benchmark_probability_60d"] = 0.5
    else:
        models = train_tree_models(train, model_config)
        x_latest = numeric_feature_matrix(latest, model_config.get("feature_list", []))
        out = baseline
        for horizon in model_config.get("prediction_horizons", [30, 60]):
            reg_key = f"reg_{horizon}d"
            clf_key = f"clf_{horizon}d"
            out[f"predicted_{horizon}d_excess_return"] = (
                models[reg_key].predict(x_latest) if reg_key in models else out["final_score"]
            )
            out[f"predicted_{horizon}d_return"] = out[f"predicted_{horizon}d_excess_return"]
            out[f"outperform_benchmark_probability_{horizon}d"] = (
                models[clf_key].predict_proba_positive(x_latest) if clf_key in models else 0.5
            )
    out["predicted_score"] = out.get("predicted_60d_excess_return", out["final_score"])
    out["risk_score"] = out.get("risk_score", np.nan)
    out = rank_by_score(out, "predicted_score")
    return out.sort_values(["rank_in_pool", "etf_code"])

