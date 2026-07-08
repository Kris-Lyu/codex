from __future__ import annotations

import pandas as pd


def apply_liquidity_and_risk_filters(
    df: pd.DataFrame,
    min_amount_avg_20d: float,
    max_volatility_60d: float,
    max_drawdown_60d: float,
    max_abs_premium_discount_rate: float,
) -> pd.DataFrame:
    """Filter or penalize ETFs with poor liquidity and high risk."""
    out = df.copy()
    if "predicted_score" not in out.columns:
        out["predicted_score"] = out["final_score"] if "final_score" in out.columns else 0.0
    if "amount_avg_20d" in out:
        out = out[out["amount_avg_20d"].fillna(0) >= min_amount_avg_20d]
    if "premium_discount_rate" in out:
        out = out[out["premium_discount_rate"].abs().fillna(0) <= max_abs_premium_discount_rate]
    if "volatility_60d" in out:
        out.loc[out["volatility_60d"] > max_volatility_60d, "predicted_score"] *= 0.7
    if "max_drawdown_60d" in out:
        out.loc[out["max_drawdown_60d"].abs() > max_drawdown_60d, "predicted_score"] *= 0.7
    return out
