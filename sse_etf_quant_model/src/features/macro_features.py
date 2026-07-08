from __future__ import annotations

import pandas as pd


def merge_macro_features(master: pd.DataFrame, macro_features: pd.DataFrame) -> pd.DataFrame:
    """Merge date-level macro features into the master table."""
    return master.merge(macro_features, on="date", how="left")

