from __future__ import annotations

import pandas as pd


def drawdown_series(portfolio_value: pd.Series) -> pd.Series:
    """Compute drawdown from a portfolio value series."""
    return portfolio_value / portfolio_value.cummax() - 1

