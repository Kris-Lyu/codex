from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


RISK_NOTICE = (
    "Risk Notice: This system is for quantitative research only. Model predictions and backtests do not represent "
    "certain returns or investment advice."
)


def save_prediction_report(predictions: pd.DataFrame, path: str | Path) -> Path:
    """Save prediction_report.csv."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "date",
        "etf_code",
        "etf_name",
        "industry",
        "benchmark_code",
        "predicted_7d_return",
        "predicted_30d_return",
        "predicted_60d_return",
        "predicted_7d_excess_return",
        "predicted_30d_excess_return",
        "predicted_60d_excess_return",
        "outperform_benchmark_probability_7d",
        "outperform_benchmark_probability_30d",
        "outperform_benchmark_probability_60d",
        "rank_in_pool",
        "risk_score",
        "target_weight",
        "model_confidence",
    ]
    out = predictions.copy()
    if "target_weight" not in out:
        out["target_weight"] = 0.0
    if "model_confidence" not in out:
        prob_cols = [c for c in out.columns if c.startswith("outperform_benchmark_probability_")]
        out["model_confidence"] = out[prob_cols].mean(axis=1) if prob_cols else 0.5
    for col in cols:
        if col not in out:
            out[col] = pd.NA
    out[cols].to_csv(path, index=False)
    return path


def save_backtest_report(backtest: pd.DataFrame, path: str | Path) -> Path:
    """Save backtest_report.csv."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    backtest.to_csv(path, index=False)
    return path


def save_model_evaluation_report(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Save model_evaluation_report.csv."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "model_name",
        "target",
        "train_period",
        "test_period",
        "mse",
        "mae",
        "accuracy",
        "auc",
        "rank_ic",
        "information_coefficient",
        "top_quantile_return",
        "bottom_quantile_return",
    ]
    out = pd.DataFrame(rows)
    for col in cols:
        if col not in out:
            out[col] = pd.NA
    out[cols].to_csv(path, index=False)
    return path


def save_strategy_summary(
    path: str | Path,
    configs: dict[str, Any],
    metrics: dict[str, float] | None = None,
) -> Path:
    """Save a Markdown strategy summary with mandatory risk notice."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    etf_codes = [item.get("code") for item in configs["etf_pool"].get("etf_pool", []) if item.get("is_active", True)]
    benchmark = configs["benchmark"].get("benchmarks", {}).get("primary")
    text = f"""# SSE Tech ETF 30-60 Day Rotation Model

## Strategy Objective
Predict 30/60 trading-day relative ETF performance, rank configurable ETF pools, construct constrained research portfolios, and backtest against configurable benchmarks.

## Data Scope
The MVP reads local CSV/Parquet ETF daily data. If no local data exists, it creates deterministic mock data for pipeline validation.

## ETF Pool
{", ".join(map(str, etf_codes))}

## Benchmark
Primary benchmark: {benchmark}

## Features
Price trend, volatility/risk, liquidity, benchmark-relative strength, industry rotation, mock macro, mock valuation, and mock LLM scores.

## Models
Baseline interpretable score plus RandomForest regression/classification fallback for prediction mode.

## Backtest Results
{metrics or {}}

## Risk Notice
{RISK_NOTICE}

## Next Steps
Connect real market data, add vendor-adjusted NAV/valuation data, implement walk-forward tree-model retraining in backtest, and replace mock LLM scores with audited agent outputs.
"""
    path.write_text(text, encoding="utf-8")
    return path
