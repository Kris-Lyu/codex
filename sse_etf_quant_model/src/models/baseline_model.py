from __future__ import annotations

import numpy as np
import pandas as pd


def _rank_score(df: pd.DataFrame, col: str, ascending: bool = True) -> pd.Series:
    if col not in df.columns:
        return pd.Series(0.5, index=df.index)
    return df.groupby("date")[col].rank(pct=True, ascending=ascending).fillna(0.5)


class BaselineRuleBasedModel:
    """Interpretable rule-based ETF ranking model."""

    def predict(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """Score ETFs using normalized feature groups and return rankings."""
        df = feature_df.copy()
        df["relative_strength_score"] = _rank_score(df, "excess_return_60d", ascending=True)
        df["trend_score"] = df[
            [c for c in ["return_20d", "return_60d", "ma_60_distance", "price_position_120d"] if c in df.columns]
        ].rank(pct=True).mean(axis=1)
        df["liquidity_score"] = _rank_score(df, "amount_avg_20d", ascending=True)
        df["risk_score"] = (
            _rank_score(df, "volatility_60d", ascending=False) * 0.5
            + _rank_score(df, "max_drawdown_60d", ascending=True) * 0.5
        )
        for col in ["industry_momentum_score", "valuation_score", "llm_industry_prosperity_score"]:
            if col not in df.columns:
                df[col] = 0.5
        df["final_score"] = (
            0.30 * df["relative_strength_score"].fillna(0.5)
            + 0.25 * df["trend_score"].fillna(0.5)
            + 0.15 * df["liquidity_score"].fillna(0.5)
            + 0.10 * df["industry_momentum_score"].fillna(0.5)
            + 0.10 * df["valuation_score"].fillna(0.5)
            + 0.10 * df["llm_industry_prosperity_score"].fillna(0.5)
            - 0.20 * df["risk_score"].fillna(0.5)
        )
        df["final_score"] = df["final_score"].replace([np.inf, -np.inf], np.nan).fillna(0)
        df["rank_in_pool"] = df.groupby("date")["final_score"].rank(ascending=False, method="min")
        return df

