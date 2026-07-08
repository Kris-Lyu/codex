from __future__ import annotations

import pandas as pd


def merge_valuation_features(master: pd.DataFrame, valuation_features: pd.DataFrame) -> pd.DataFrame:
    """Merge ETF valuation features into the master table."""
    return master.merge(valuation_features, on=["date", "etf_code"], how="left")

