from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def add_technical_features(price_df: pd.DataFrame, technical_config: dict) -> pd.DataFrame:
    """Add MyTT-style common technical indicators without adding a hard dependency."""
    df = price_df.sort_values(["etf_code", "date"]).copy()
    frames = []
    rsi_windows = technical_config.get("rsi_windows", [6, 14])
    boll_window = int(technical_config.get("bollinger_window", 20))
    macd_fast = int(technical_config.get("macd_fast", 12))
    macd_slow = int(technical_config.get("macd_slow", 26))
    macd_signal = int(technical_config.get("macd_signal", 9))
    atr_window = int(technical_config.get("atr_window", 14))
    kdj_window = int(technical_config.get("kdj_window", 9))
    for _, group in df.groupby("etf_code", sort=False):
        g = group.copy()
        close = g["close"]
        high = g["high"]
        low = g["low"]
        for window in rsi_windows:
            g[f"rsi_{window}"] = _rsi(close, int(window))
        ema_fast = _ema(close, macd_fast)
        ema_slow = _ema(close, macd_slow)
        g["macd_dif"] = ema_fast - ema_slow
        g["macd_dea"] = _ema(g["macd_dif"], macd_signal)
        g["macd_hist"] = 2 * (g["macd_dif"] - g["macd_dea"])
        mid = close.rolling(boll_window, min_periods=boll_window).mean()
        std = close.rolling(boll_window, min_periods=boll_window).std()
        upper = mid + 2 * std
        lower = mid - 2 * std
        band = (upper - lower).replace(0, np.nan)
        g["bollinger_percent_b"] = (close - lower) / band
        g["bollinger_bandwidth"] = band / mid.replace(0, np.nan)
        prev_close = close.shift(1)
        true_range = pd.concat(
            [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        g[f"atr_{atr_window}"] = true_range.rolling(atr_window, min_periods=atr_window).mean()
        g[f"atr_ratio_{atr_window}"] = g[f"atr_{atr_window}"] / close.replace(0, np.nan)
        low_n = low.rolling(kdj_window, min_periods=kdj_window).min()
        high_n = high.rolling(kdj_window, min_periods=kdj_window).max()
        rsv = (close - low_n) / (high_n - low_n).replace(0, np.nan) * 100
        g["kdj_k"] = rsv.ewm(alpha=1 / 3, adjust=False).mean()
        g["kdj_d"] = g["kdj_k"].ewm(alpha=1 / 3, adjust=False).mean()
        g["kdj_j"] = 3 * g["kdj_k"] - 2 * g["kdj_d"]
        daily_ret = close.pct_change()
        g["trend_consistency_20d"] = (daily_ret > 0).rolling(20, min_periods=20).mean()
        frames.append(g)
    out = pd.concat(frames, ignore_index=True) if frames else df
    technical_cols = [
        c
        for c in out.columns
        if c.startswith(("rsi_", "macd_", "bollinger_", "atr_", "kdj_", "trend_consistency_"))
    ]
    return out[["date", "etf_code"] + technical_cols]

