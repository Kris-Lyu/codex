from __future__ import annotations

import pandas as pd


def to_datetime(series_or_value):
    """Convert values to pandas datetime."""
    return pd.to_datetime(series_or_value)


def get_rebalance_dates(dates: pd.Series, frequency: str) -> pd.DatetimeIndex:
    """Pick weekly or monthly rebalance dates from available trading dates."""
    trading_dates = pd.DatetimeIndex(pd.to_datetime(dates).drop_duplicates().sort_values())
    if trading_dates.empty:
        return trading_dates
    freq = "W-FRI" if frequency == "weekly" else "ME"
    selected = pd.Series(trading_dates, index=trading_dates).resample(freq).last().dropna()
    return pd.DatetimeIndex(selected.values)

