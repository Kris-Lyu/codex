from __future__ import annotations

import pandas as pd

from src.risk.risk_metrics import performance_summary


def summarize_backtest(result: pd.DataFrame) -> dict[str, float]:
    """Summarize a backtest result DataFrame."""
    benchmark = result["benchmark_return"] if "benchmark_return" in result else None
    return performance_summary(result["daily_return"], benchmark)

