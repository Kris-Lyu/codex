from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data_loader.data_cleaner import REQUIRED_PRICE_COLUMNS


def build_data_quality_report(
    price_df: pd.DataFrame,
    max_missing_ratio: float = 0.2,
    max_abs_daily_return: float = 0.2,
) -> pd.DataFrame:
    """Create per-ETF data quality checks for standardized daily prices."""
    if price_df.empty:
        return pd.DataFrame(
            [
                {
                    "etf_code": "ALL",
                    "rows": 0,
                    "status": "fail",
                    "issue_count": 1,
                    "issues": "empty_price_data",
                }
            ]
        )
    missing_required = REQUIRED_PRICE_COLUMNS - set(price_df.columns)
    if missing_required:
        return pd.DataFrame(
            [
                {
                    "etf_code": "ALL",
                    "rows": len(price_df),
                    "status": "fail",
                    "issue_count": len(missing_required),
                    "issues": f"missing_required_columns:{sorted(missing_required)}",
                }
            ]
        )
    df = price_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    rows: list[dict[str, Any]] = []
    numeric_cols = ["open", "high", "low", "close", "volume", "amount", "nav", "premium_discount_rate", "shares_outstanding"]
    for code, group in df.sort_values(["etf_code", "date"]).groupby("etf_code"):
        issues: list[str] = []
        duplicates = int(group.duplicated(["date"]).sum())
        if duplicates:
            issues.append(f"duplicate_dates={duplicates}")
        missing_ratio = float(group[numeric_cols].isna().mean().mean()) if set(numeric_cols).issubset(group.columns) else 1.0
        if missing_ratio > max_missing_ratio:
            issues.append(f"missing_ratio={missing_ratio:.2%}")
        non_positive_close = int((group["close"] <= 0).sum())
        if non_positive_close:
            issues.append(f"non_positive_close={non_positive_close}")
        high_low_errors = int(((group["high"] < group["low"]) | (group["high"] < group["close"]) | (group["low"] > group["close"])).sum())
        if high_low_errors:
            issues.append(f"ohlc_inconsistent={high_low_errors}")
        daily_return = group["close"].pct_change()
        abnormal_returns = int((daily_return.abs() > max_abs_daily_return).sum())
        if abnormal_returns:
            issues.append(f"abnormal_daily_return={abnormal_returns}")
        zero_amount = int((group["amount"].fillna(0) <= 0).sum())
        if zero_amount:
            issues.append(f"zero_or_missing_amount={zero_amount}")
        rows.append(
            {
                "etf_code": code,
                "rows": len(group),
                "start_date": group["date"].min(),
                "end_date": group["date"].max(),
                "missing_ratio": missing_ratio,
                "duplicate_dates": duplicates,
                "non_positive_close": non_positive_close,
                "ohlc_inconsistent": high_low_errors,
                "abnormal_daily_return": abnormal_returns,
                "zero_or_missing_amount": zero_amount,
                "status": "pass" if not issues else "warn",
                "issue_count": len(issues),
                "issues": "; ".join(issues),
            }
        )
    return pd.DataFrame(rows)


def save_data_quality_report(report: pd.DataFrame, csv_path: str | Path, md_path: str | Path) -> tuple[Path, Path]:
    """Save data quality CSV and a short Markdown summary."""
    csv_out = Path(csv_path)
    md_out = Path(md_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(csv_out, index=False)
    status_counts = report["status"].value_counts().to_dict() if "status" in report else {}
    total_issues = int(report["issue_count"].fillna(0).sum()) if "issue_count" in report else 0
    markdown = f"""# Data Quality Summary

Status counts: {status_counts}

Total issues: {total_issues}

This report validates standardized ETF daily prices before feature engineering. Warnings are not automatically fatal, but they should be reviewed before drawing research conclusions.
"""
    md_out.write_text(markdown, encoding="utf-8")
    return csv_out, md_out

