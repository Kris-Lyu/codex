from __future__ import annotations

import pandas as pd

from src.utils.date_utils import get_rebalance_dates


def select_rebalance_dates(dates: pd.Series, frequency: str) -> pd.DatetimeIndex:
    """Select rebalance dates from available trading dates."""
    return get_rebalance_dates(dates, frequency)

