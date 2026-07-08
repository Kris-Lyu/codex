from __future__ import annotations

import numpy as np
import pandas as pd


def add_price_trend_features(
    price_df: pd.DataFrame,
    return_windows: list[int],
    moving_average_windows: list[int],
    price_position_windows: list[int],
) -> pd.DataFrame:
    """Build return, moving-average distance, and range-position features."""
    df = price_df.sort_values(["etf_code", "date"]).copy()
    grouped = df.groupby("etf_code", group_keys=False)
    for window in return_windows:
        df[f"return_{window}d"] = grouped["close"].pct_change(window)
    for window in moving_average_windows:
        ma = grouped["close"].transform(lambda s: s.rolling(window, min_periods=window).mean())
        df[f"ma_{window}_distance"] = df["close"] / ma - 1
    for window in price_position_windows:
        rolling_low = grouped["low"].transform(lambda s: s.rolling(window, min_periods=window).min())
        rolling_high = grouped["high"].transform(lambda s: s.rolling(window, min_periods=window).max())
        denom = (rolling_high - rolling_low).replace(0, np.nan)
        df[f"price_position_{window}d"] = (df["close"] - rolling_low) / denom
    keep_cols = ["date", "etf_code"] + [c for c in df.columns if c.startswith(("return_", "ma_", "price_position_"))]
    return df[keep_cols]


def add_industry_rotation_features(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Rank ETF features within industry on each date."""
    df = feature_df.copy()
    if "industry" not in df.columns:
        df["industry"] = "unknown"
    specs = {
        "return_20d": "rank_return_20d_in_industry",
        "return_60d": "rank_return_60d_in_industry",
        "volatility_60d": "rank_volatility_60d_in_industry",
        "amount_change_20d": "rank_amount_change_20d_in_industry",
    }
    for src, dst in specs.items():
        if src in df.columns:
            ascending = src == "volatility_60d"
            df[dst] = df.groupby(["date", "industry"])[src].rank(pct=True, ascending=ascending)
    components = [
        c
        for c in ["rank_return_20d_in_industry", "rank_return_60d_in_industry", "rank_amount_change_20d_in_industry"]
        if c in df.columns
    ]
    df["industry_momentum_score"] = df[components].mean(axis=1) if components else 0.5
    return df

