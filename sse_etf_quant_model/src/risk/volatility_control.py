from __future__ import annotations

import pandas as pd


def scale_to_volatility_target(weights: pd.Series, realized_vol: float, target_vol: float) -> pd.Series:
    """Scale weights down when realized volatility exceeds target."""
    if realized_vol <= 0 or target_vol <= 0:
        return weights
    scale = min(1.0, target_vol / realized_vol)
    return weights * scale

