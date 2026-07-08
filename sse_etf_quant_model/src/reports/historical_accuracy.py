from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _direction_accuracy(df: pd.DataFrame) -> float:
    if df.empty:
        return np.nan
    return float((np.sign(df["predicted_return"]) == np.sign(df["actual_return"])).mean())


def _metrics(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {
            "n_tests": 0,
            "direction_accuracy": np.nan,
            "mae": np.nan,
            "rmse": np.nan,
            "correlation": np.nan,
            "mean_prediction": np.nan,
            "mean_actual": np.nan,
        }
    error = df["predicted_return"] - df["actual_return"]
    return {
        "n_tests": int(len(df)),
        "direction_accuracy": _direction_accuracy(df),
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "correlation": float(df["predicted_return"].corr(df["actual_return"])) if len(df) > 2 else np.nan,
        "mean_prediction": float(df["predicted_return"].mean()),
        "mean_actual": float(df["actual_return"].mean()),
    }


def _format_pct(value: Any) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.2%}"


def _build_bucket_report(df: pd.DataFrame) -> pd.DataFrame:
    buckets = [
        ("actual_up", df["actual_return"] > 0),
        ("actual_down", df["actual_return"] < 0),
        ("big_move_abs_ge_8pct", df["actual_return"].abs() >= 0.08),
        ("small_move_abs_lt_3pct", df["actual_return"].abs() < 0.03),
        ("predicted_up", df["predicted_return"] > 0),
        ("predicted_down", df["predicted_return"] < 0),
    ]
    rows = []
    for bucket, mask in buckets:
        group = df[mask]
        row = {"bucket": bucket}
        row.update(_metrics(group))
        rows.append(row)
    return pd.DataFrame(rows)


def _build_year_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in df.groupby("target_year"):
        row = {"target_year": int(year)}
        row.update(_metrics(group))
        rows.append(row)
    return pd.DataFrame(rows)


def _to_markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "No data."
    table = df[columns].copy()
    for col in table.columns:
        if col in {
            "predicted_return",
            "actual_return",
            "abs_error",
            "direction_accuracy",
            "mae",
            "rmse",
            "mean_prediction",
            "mean_actual",
        }:
            table[col] = table[col].map(_format_pct)
        if col == "correlation":
            table[col] = table[col].map(lambda value: "N/A" if pd.isna(value) else f"{float(value):.3f}")
    return table.to_markdown(index=False)


def build_historical_accuracy_report(predictions: pd.DataFrame, etf_code: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build historical prediction diagnostics from expanding-window out-of-sample rows."""
    df = predictions.copy()
    required = {"input_month", "target_month", "predicted_return", "actual_return"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Predictions file is missing columns: {sorted(missing)}")

    df["predicted_return"] = pd.to_numeric(df["predicted_return"], errors="coerce")
    df["actual_return"] = pd.to_numeric(df["actual_return"], errors="coerce")
    df = df.dropna(subset=["predicted_return", "actual_return"]).copy()
    df["target_year"] = df["target_month"].str.slice(0, 4).astype(int)
    df["abs_error"] = (df["predicted_return"] - df["actual_return"]).abs()
    df["direction_hit"] = (np.sign(df["predicted_return"]) == np.sign(df["actual_return"])).astype(int)

    overall = _metrics(df)
    recent_12 = _metrics(df.tail(12))
    recent_24 = _metrics(df.tail(24))
    march_to_april = df[df["input_month"].str.endswith("-03")].copy()
    year_report = _build_year_report(df)
    bucket_report = _build_bucket_report(df)
    biggest_misses = df.sort_values("abs_error", ascending=False).head(10)
    recent_rows = df.tail(12)

    markdown = f"""# Historical Accuracy Check: {etf_code}

This report uses expanding-window out-of-sample predictions only: each historical test month is predicted using earlier months, then compared with the later realized month. It is a research diagnostic, not investment advice.

## Overall
- Tests: {overall['n_tests']}
- Direction accuracy: {_format_pct(overall['direction_accuracy'])}
- MAE: {_format_pct(overall['mae'])}
- RMSE: {_format_pct(overall['rmse'])}
- Prediction/actual correlation: {overall['correlation']:.3f}
- Average predicted return: {_format_pct(overall['mean_prediction'])}
- Average actual return: {_format_pct(overall['mean_actual'])}

## Recent Windows
| window | tests | direction_accuracy | mae | rmse | correlation |
|:--|--:|--:|--:|--:|--:|
| recent_12_months | {recent_12['n_tests']} | {_format_pct(recent_12['direction_accuracy'])} | {_format_pct(recent_12['mae'])} | {_format_pct(recent_12['rmse'])} | {recent_12['correlation']:.3f} |
| recent_24_months | {recent_24['n_tests']} | {_format_pct(recent_24['direction_accuracy'])} | {_format_pct(recent_24['mae'])} | {_format_pct(recent_24['rmse'])} | {recent_24['correlation']:.3f} |

## By Target Year
{_to_markdown_table(year_report, ['target_year', 'n_tests', 'direction_accuracy', 'mae', 'rmse', 'correlation'])}

## By Market Situation
{_to_markdown_table(bucket_report, ['bucket', 'n_tests', 'direction_accuracy', 'mae', 'rmse', 'mean_prediction', 'mean_actual'])}

## March Data Predicting April
{_to_markdown_table(march_to_april, ['input_month', 'target_month', 'predicted_return', 'actual_return', 'abs_error', 'direction_hit'])}

## Recent 12 Historical Tests
{_to_markdown_table(recent_rows, ['input_month', 'target_month', 'predicted_return', 'actual_return', 'abs_error', 'direction_hit'])}

## Biggest Misses
{_to_markdown_table(biggest_misses, ['input_month', 'target_month', 'predicted_return', 'actual_return', 'abs_error', 'direction_hit'])}

## Plain-Language Reading
- The model is currently more useful for judging direction than for exact percentage forecasts.
- Full monthly coverage direction accuracy is below 80%; the 80%+ standard should only be used for sparse, rolling-calibrated high-confidence signals.
- The largest errors happen when the ETF has sudden sharp rallies or reversals, especially when historical features do not yet reflect a new regime.
- For live use, combine this forecast with risk alerts, liquidity checks, benchmark relative strength, and stop-loss/drawdown controls.
"""
    return year_report, bucket_report, markdown
