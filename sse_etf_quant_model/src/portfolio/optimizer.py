from __future__ import annotations

import pandas as pd


def normalize_weights(df: pd.DataFrame, weight_col: str = "target_weight") -> pd.DataFrame:
    """Normalize positive weights to sum to their current gross exposure."""
    out = df.copy()
    total = out[weight_col].clip(lower=0).sum()
    if total > 0:
        out[weight_col] = out[weight_col].clip(lower=0) / total
    return out

