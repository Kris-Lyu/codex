from __future__ import annotations

import numpy as np
import pandas as pd


def generate_mock_macro_features(dates: pd.Series, seed: int = 42) -> pd.DataFrame:
    """Create placeholder macro features for MVP integration tests."""
    rng = np.random.default_rng(seed)
    unique_dates = pd.to_datetime(dates).drop_duplicates().sort_values()
    n = len(unique_dates)
    return pd.DataFrame(
        {
            "date": unique_dates,
            "cn_10y_yield": 0.025 + rng.normal(0, 0.001, n),
            "shibor": 0.02 + rng.normal(0, 0.001, n),
            "dr007": 0.018 + rng.normal(0, 0.001, n),
            "m2_growth": 0.08 + rng.normal(0, 0.005, n),
            "social_financing_growth": 0.09 + rng.normal(0, 0.006, n),
            "pmi": 50 + rng.normal(0, 1, n),
            "cny_usd": 7.1 + rng.normal(0, 0.04, n),
            "us_10y_yield": 0.04 + rng.normal(0, 0.002, n),
            "dxy": 103 + rng.normal(0, 1, n),
            "vix": 18 + rng.normal(0, 3, n),
        }
    )

