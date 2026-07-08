from __future__ import annotations

import pandas as pd


def apply_industry_weight_limit(df: pd.DataFrame, max_industry_weight: float) -> pd.DataFrame:
    """Scale down industries whose target weights exceed the configured cap."""
    out = df.copy()
    if "industry" not in out.columns or out.empty:
        return out
    for industry, idx in out.groupby("industry").groups.items():
        total = out.loc[idx, "target_weight"].sum()
        if total > max_industry_weight and total > 0:
            out.loc[idx, "target_weight"] *= max_industry_weight / total
    return out

