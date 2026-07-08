from __future__ import annotations

import numpy as np
import pandas as pd


def _slope(values: pd.Series) -> float:
    arr = values.dropna().to_numpy(dtype=float)
    if len(arr) < 2:
        return np.nan
    x = np.arange(len(arr), dtype=float)
    return float(np.polyfit(x, arr, 1)[0])


def add_relative_features(price_df: pd.DataFrame, benchmark_codes: list[str], windows: list[int]) -> pd.DataFrame:
    """Build benchmark-relative features for arbitrary configured benchmark codes."""
    df = price_df.sort_values(["etf_code", "date"]).copy()
    df["daily_return"] = df.groupby("etf_code")["close"].pct_change()
    out_frames: list[pd.DataFrame] = []
    for benchmark_code in benchmark_codes:
        bench = df[df["etf_code"] == str(benchmark_code)][["date", "close", "daily_return"]].rename(
            columns={"close": "benchmark_close", "daily_return": "benchmark_daily_return"}
        )
        if bench.empty:
            continue
        merged = df.merge(bench, on="date", how="left")
        merged["benchmark_code"] = str(benchmark_code)
        grouped = merged.groupby("etf_code", group_keys=False)
        bench_return_by_date = bench.set_index("date")["benchmark_close"]
        for window in windows:
            own_ret = grouped["close"].pct_change(window)
            bench_ret = merged["date"].map(bench_return_by_date.pct_change(window))
            merged[f"excess_return_{window}d"] = own_ret - bench_ret
            rel_strength = merged["close"] / merged["benchmark_close"]
            merged[f"relative_strength_slope_{window}d"] = rel_strength.groupby(merged["etf_code"]).transform(
                lambda s: s.rolling(window, min_periods=window).apply(_slope, raw=False)
            )
        beta_parts = []
        corr_parts = []
        for _, group in merged.groupby("etf_code", sort=False):
            cov = group["daily_return"].rolling(60, min_periods=60).cov(group["benchmark_daily_return"])
            var = group["benchmark_daily_return"].rolling(60, min_periods=60).var()
            beta_parts.append(pd.Series(cov / var, index=group.index))
            corr_parts.append(
                pd.Series(
                    group["daily_return"].rolling(60, min_periods=60).corr(group["benchmark_daily_return"]),
                    index=group.index,
                )
            )
        merged["beta_to_benchmark_60d"] = pd.concat(beta_parts).sort_index() if beta_parts else np.nan
        merged["correlation_to_benchmark_60d"] = pd.concat(corr_parts).sort_index() if corr_parts else np.nan
        rel_curve = merged["close"] / merged["benchmark_close"]
        merged["relative_drawdown_60d"] = rel_curve.groupby(merged["etf_code"]).transform(
            lambda s: s / s.rolling(60, min_periods=60).max() - 1
        )
        cols = ["date", "etf_code", "benchmark_code"] + [
            c
            for c in merged.columns
            if c.startswith(("excess_return_", "relative_strength_slope_"))
            or c in {"beta_to_benchmark_60d", "correlation_to_benchmark_60d", "relative_drawdown_60d"}
        ]
        out_frames.append(merged[cols])
    if not out_frames:
        return pd.DataFrame(columns=["date", "etf_code", "benchmark_code"])
    return pd.concat(out_frames, ignore_index=True)
