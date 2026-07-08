from __future__ import annotations

import pandas as pd


def calculate_turnover(prev_weights: pd.Series, new_weights: pd.Series) -> float:
    """Calculate one-way turnover from previous to new weights."""
    all_codes = prev_weights.index.union(new_weights.index)
    return float((new_weights.reindex(all_codes, fill_value=0) - prev_weights.reindex(all_codes, fill_value=0)).abs().sum())


def calculate_transaction_cost(turnover: float, transaction_cost_bps: float, slippage_bps: float) -> float:
    """Convert turnover and bps costs into return drag."""
    return turnover * (transaction_cost_bps + slippage_bps) / 10000.0

