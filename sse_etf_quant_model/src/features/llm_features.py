from __future__ import annotations

import numpy as np
import pandas as pd


def generate_mock_llm_scores(price_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create placeholder LLM scores until real agents are connected."""
    rng = np.random.default_rng(seed)
    cols = ["date", "etf_code"]
    if "industry" in price_df.columns:
        cols.append("industry")
    base = price_df[cols].drop_duplicates().copy()
    n = len(base)
    base["llm_policy_score"] = rng.uniform(0.35, 0.75, n)
    base["llm_news_sentiment_score"] = rng.uniform(0.35, 0.75, n)
    base["llm_industry_prosperity_score"] = rng.uniform(0.35, 0.75, n)
    base["llm_risk_score"] = rng.uniform(0.1, 0.55, n)
    base["llm_theme_heat_score"] = rng.uniform(0.2, 0.8, n)
    base["llm_crowding_warning_score"] = rng.uniform(0.1, 0.6, n)
    base["llm_summary"] = "Mock LLM score for MVP research only."
    return base

