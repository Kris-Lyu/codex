from __future__ import annotations

import pandas as pd


def generate_strategy_explanation(predictions: pd.DataFrame, portfolio_weights: pd.DataFrame, risk_metrics: dict[str, float]) -> str:
    """Generate a deterministic natural-language report until real LLM support is added."""
    top = predictions.sort_values("rank_in_pool").head(5)["etf_code"].astype(str).tolist() if not predictions.empty else []
    return (
        "# ETF Strategy Explanation\n\n"
        f"Top-ranked ETFs this period: {', '.join(top) if top else 'N/A'}.\n\n"
        "The current MVP combines relative strength, trend, liquidity, valuation, placeholder LLM scores, and risk penalties. "
        "All outputs are model research results, not investment advice.\n\n"
        f"Risk metrics: {risk_metrics}\n"
    )

