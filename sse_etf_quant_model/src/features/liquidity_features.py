from __future__ import annotations

import numpy as np
import pandas as pd


def add_liquidity_features(price_df: pd.DataFrame, liquidity_windows: list[int]) -> pd.DataFrame:
    """Build amount, volume, premium/discount, and shares-change features."""
    df = price_df.sort_values(["etf_code", "date"]).copy()
    grouped = df.groupby("etf_code", group_keys=False)
    for window in liquidity_windows:
        df[f"amount_avg_{window}d"] = grouped["amount"].transform(lambda s: s.rolling(window, min_periods=window).mean())
        amount_base = grouped["amount"].shift(window).replace(0, np.nan)
        volume_base = grouped["volume"].shift(window).replace(0, np.nan)
        df[f"amount_change_{window}d"] = df["amount"] / amount_base - 1
        df[f"volume_change_{window}d"] = df["volume"] / volume_base - 1
        if "shares_outstanding" in df and df["shares_outstanding"].fillna(0).gt(0).any():
            shares_base = grouped["shares_outstanding"].shift(window).replace(0, np.nan)
            df[f"shares_change_{window}d"] = (df["shares_outstanding"] / shares_base - 1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        else:
            df[f"shares_change_{window}d"] = 0.0
    keep_cols = ["date", "etf_code", "premium_discount_rate"] + [
        c for c in df.columns if c.startswith(("amount_avg_", "amount_change_", "volume_change_", "shares_change_"))
    ]
    return df[keep_cols]
