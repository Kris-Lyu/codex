from __future__ import annotations

import pandas as pd


def rank_ic(df: pd.DataFrame, pred_col: str, target_col: str) -> float:
    """Compute mean daily Spearman rank IC."""
    values = []
    for _, group in df[[pred_col, target_col, "date"]].dropna().groupby("date"):
        if group[pred_col].nunique() > 1 and group[target_col].nunique() > 1:
            values.append(group[pred_col].corr(group[target_col], method="spearman"))
    return float(pd.Series(values).mean()) if values else float("nan")

