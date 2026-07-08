from __future__ import annotations

import numpy as np
import pandas as pd


def _max_drawdown(values: pd.Series) -> float:
    running_max = values.cummax()
    drawdown = values / running_max - 1
    return float(drawdown.min())


def add_volatility_features(
    price_df: pd.DataFrame,
    volatility_windows: list[int],
    drawdown_windows: list[int],
    annualization_days: int = 252,
) -> pd.DataFrame:
    """Build volatility, downside volatility, drawdown, and return/vol features."""
    df = price_df.sort_values(["etf_code", "date"]).copy()
    df["daily_return"] = df.groupby("etf_code")["close"].pct_change()
    grouped_ret = df.groupby("etf_code")["daily_return"]
    grouped_close = df.groupby("etf_code")["close"]
    for window in volatility_windows:
        df[f"volatility_{window}d"] = grouped_ret.transform(
            lambda s: s.rolling(window, min_periods=window).std() * np.sqrt(annualization_days)
        )
        df[f"downside_volatility_{window}d"] = grouped_ret.transform(
            lambda s: s.where(s < 0, 0).rolling(window, min_periods=window).std() * np.sqrt(annualization_days)
        )
    for window in drawdown_windows:
        df[f"max_drawdown_{window}d"] = grouped_close.transform(
            lambda s: s.rolling(window, min_periods=window).apply(_max_drawdown, raw=False)
        )
    if "volatility_60d" in df.columns:
        df["return_to_volatility_60d"] = df.groupby("etf_code")["close"].pct_change(60) / df["volatility_60d"]
    keep_cols = ["date", "etf_code"] + [
        c for c in df.columns if c.startswith(("volatility_", "downside_volatility_", "max_drawdown_", "return_to_volatility_"))
    ]
    return df[keep_cols]

