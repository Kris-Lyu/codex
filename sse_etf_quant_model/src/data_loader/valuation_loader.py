from __future__ import annotations

import numpy as np
import pandas as pd


def generate_mock_valuation_features(price_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create placeholder valuation features by ETF/date."""
    rng = np.random.default_rng(seed)
    base = price_df[["date", "etf_code"]].drop_duplicates().copy()
    n = len(base)
    base["pe_percentile"] = rng.uniform(0, 1, n)
    base["pb_percentile"] = rng.uniform(0, 1, n)
    base["ps_percentile"] = rng.uniform(0, 1, n)
    base["dividend_yield"] = rng.uniform(0, 0.04, n)
    base["roe"] = rng.uniform(0.03, 0.18, n)
    base["earnings_growth"] = rng.uniform(-0.1, 0.3, n)
    base["valuation_score"] = 1 - base[["pe_percentile", "pb_percentile", "ps_percentile"]].mean(axis=1)
    return base

