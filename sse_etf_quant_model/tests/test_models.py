from __future__ import annotations

import pandas as pd

from src.models.baseline_model import BaselineRuleBasedModel


def test_baseline_model_outputs_rank() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "etf_code": ["A", "B"],
            "excess_return_60d": [0.1, -0.1],
            "return_20d": [0.05, 0.01],
            "return_60d": [0.08, 0.02],
            "amount_avg_20d": [100, 50],
            "volatility_60d": [0.2, 0.3],
            "max_drawdown_60d": [-0.1, -0.2],
        }
    )
    out = BaselineRuleBasedModel().predict(df)
    assert "rank_in_pool" in out.columns
    assert out["final_score"].notna().all()

