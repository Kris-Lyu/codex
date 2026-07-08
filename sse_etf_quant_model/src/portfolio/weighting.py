from __future__ import annotations

import numpy as np
import pandas as pd


def _cap_single_weights(weights: pd.Series, max_weight: float) -> pd.Series:
    capped = weights.clip(upper=max_weight)
    total = capped.sum()
    return capped / total if total > 0 else capped


def build_target_weights(
    predictions: pd.DataFrame,
    top_n: int,
    method: str,
    max_single_etf_weight: float,
    max_total_equity_weight: float,
) -> pd.DataFrame:
    """Build ETF weights using equal, inverse-vol, or score weighting."""
    selected = predictions.sort_values("rank_in_pool").head(top_n).copy()
    if selected.empty:
        return selected.assign(target_weight=0.0)
    if method == "volatility_inverse" and "volatility_60d" in selected:
        raw = 1 / selected["volatility_60d"].replace(0, np.nan)
        weights = raw.fillna(raw.median()).clip(lower=0)
    elif method == "score_weighted":
        raw = selected["predicted_score"] - selected["predicted_score"].min()
        weights = raw + 1e-6
        if float(weights.sum()) <= 1e-6 * len(weights):
            weights = pd.Series(1.0, index=selected.index)
    else:
        weights = pd.Series(1.0, index=selected.index)
    weights = weights / weights.sum()
    weights = _cap_single_weights(weights, max_single_etf_weight)
    selected["target_weight"] = weights * max_total_equity_weight
    return selected

