from __future__ import annotations

import pandas as pd


def rank_by_score(df: pd.DataFrame, score_col: str = "predicted_60d_excess_return") -> pd.DataFrame:
    """Simple MVP ranking by predicted excess return."""
    out = df.copy()
    out["rank_in_pool"] = out.groupby("date")[score_col].rank(ascending=False, method="min")
    return out

