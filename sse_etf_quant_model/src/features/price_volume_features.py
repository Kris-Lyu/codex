from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling_slope(series: pd.Series, window: int) -> pd.Series:
    """Return a lightweight rolling slope using first/last points."""
    return (series - series.shift(window)) / float(window)


def add_price_volume_features(price_df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Build interpretable price-volume state features.

    The features encode common price/volume patterns as numeric model inputs.
    They are research factors, not standalone trading rules.
    """
    cfg = config or {}
    volume_window = int(cfg.get("volume_window", 20))
    position_window = int(cfg.get("position_window", 60))
    breakout_window = int(cfg.get("breakout_window", 20))
    price_change_threshold = float(cfg.get("price_change_threshold", 0.002))
    volume_expand_ratio = float(cfg.get("volume_expand_ratio", 1.25))
    volume_shrink_ratio = float(cfg.get("volume_shrink_ratio", 0.75))
    high_position_threshold = float(cfg.get("high_position_threshold", 0.8))
    low_position_threshold = float(cfg.get("low_position_threshold", 0.2))
    extreme_volume_ratio = float(cfg.get("extreme_volume_ratio", 2.0))
    sideways_range_threshold = float(cfg.get("sideways_range_threshold", 0.08))

    df = price_df.sort_values(["etf_code", "date"]).copy()
    amount_source = "amount" if "amount" in df.columns else "volume"
    frames = []

    for _, group in df.groupby("etf_code", sort=False):
        g = group.copy()
        close = pd.to_numeric(g["close"], errors="coerce")
        high = pd.to_numeric(g["high"], errors="coerce") if "high" in g.columns else close
        low = pd.to_numeric(g["low"], errors="coerce") if "low" in g.columns else close
        amount = pd.to_numeric(g[amount_source], errors="coerce").replace(0, np.nan)

        ret_1d = close.pct_change()
        amount_mean = amount.rolling(volume_window, min_periods=volume_window).mean().shift(1)
        amount_std = amount.rolling(volume_window, min_periods=volume_window).std().shift(1)
        amount_sum = amount.rolling(volume_window, min_periods=volume_window).sum()
        amount_ratio = amount / amount_mean.replace(0, np.nan)

        price_up = ret_1d > price_change_threshold
        price_down = ret_1d < -price_change_threshold
        volume_up = amount_ratio > volume_expand_ratio
        volume_down = amount_ratio < volume_shrink_ratio

        rolling_low = close.rolling(position_window, min_periods=position_window).min()
        rolling_high = close.rolling(position_window, min_periods=position_window).max()
        price_position = (close - rolling_low) / (rolling_high - rolling_low).replace(0, np.nan)

        prior_high = close.rolling(breakout_window, min_periods=breakout_window).max().shift(1)
        prior_low = close.rolling(breakout_window, min_periods=breakout_window).min().shift(1)
        breakout_up = close > prior_high
        breakdown_down = close < prior_low

        range_20d = close.rolling(volume_window, min_periods=volume_window).max() / close.rolling(
            volume_window, min_periods=volume_window
        ).min().replace(0, np.nan) - 1
        sideways_shrink = (range_20d < sideways_range_threshold) & volume_down

        signed_amount = np.sign(ret_1d.fillna(0.0)) * amount.fillna(0.0)
        obv_amount = signed_amount.cumsum()
        obv_slope = _rolling_slope(obv_amount, volume_window) / amount_sum.replace(0, np.nan)
        vpt = (ret_1d.fillna(0.0) * amount.fillna(0.0)).cumsum()
        vpt_slope = _rolling_slope(vpt, volume_window) / amount_sum.replace(0, np.nan)
        up_amount = amount.where(ret_1d > 0, 0.0).rolling(volume_window, min_periods=volume_window).sum()
        down_amount = amount.where(ret_1d < 0, 0.0).rolling(volume_window, min_periods=volume_window).sum()
        money_flow_balance = (up_amount - down_amount) / (up_amount + down_amount).replace(0, np.nan)

        g["pv_amount_ratio_20d"] = amount_ratio
        g["pv_amount_zscore_20d"] = (amount - amount_mean) / amount_std.replace(0, np.nan)
        g["pv_price_up_volume_up"] = (price_up & volume_up).astype(float)
        g["pv_price_up_volume_down"] = (price_up & volume_down).astype(float)
        g["pv_price_down_volume_up"] = (price_down & volume_up).astype(float)
        g["pv_price_down_volume_down"] = (price_down & volume_down).astype(float)
        g["pv_high_volume_up_risk"] = (
            price_up & volume_up & (price_position >= high_position_threshold) & (amount_ratio >= extreme_volume_ratio)
        ).astype(float)
        g["pv_low_volume_selloff_reversal_watch"] = (
            price_down & volume_up & (price_position <= low_position_threshold)
        ).astype(float)
        g["pv_high_shrink_up_warning"] = (price_up & volume_down & (price_position >= high_position_threshold)).astype(float)
        g["pv_low_shrink_down_exhaustion_watch"] = (
            price_down & volume_down & (price_position <= low_position_threshold)
        ).astype(float)
        g["pv_sideways_shrink_20d"] = sideways_shrink.astype(float)
        g["pv_breakout_up_volume_confirm"] = (breakout_up & volume_up).astype(float)
        g["pv_breakdown_down_volume_confirm"] = (breakdown_down & volume_up).astype(float)
        g["pv_low_volume_breakout_warning"] = (breakout_up & ~volume_up).astype(float)
        g["pv_low_volume_breakdown_warning"] = (breakdown_down & ~volume_up).astype(float)
        g["pv_obv_slope_20d"] = obv_slope
        g["pv_vpt_slope_20d"] = vpt_slope
        g["pv_money_flow_balance_20d"] = money_flow_balance
        g["pv_confirmation_score"] = (
            1.0 * g["pv_price_up_volume_up"]
            + 0.3 * g["pv_price_up_volume_down"]
            - 1.0 * g["pv_price_down_volume_up"]
            - 0.3 * g["pv_price_down_volume_down"]
            + 0.8 * g["pv_breakout_up_volume_confirm"]
            - 0.8 * g["pv_breakdown_down_volume_confirm"]
            - 0.6 * g["pv_high_volume_up_risk"]
        )
        frames.append(g)

    out = pd.concat(frames, ignore_index=True) if frames else df
    feature_cols = [c for c in out.columns if c.startswith("pv_")]
    return out[["date", "etf_code"] + feature_cols]
