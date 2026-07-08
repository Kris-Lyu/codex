from __future__ import annotations

from pathlib import Path

import pandas as pd


def _fmt_pct(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:.2%}"


def save_trend_reports(snapshot: pd.DataFrame, csv_path: str | Path, md_path: str | Path) -> tuple[Path, Path]:
    """Save ETF trend/risk snapshot as CSV and readable Markdown."""
    csv_out = Path(csv_path)
    md_out = Path(md_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    snapshot.to_csv(csv_out, index=False)
    top_risk = snapshot.sort_values("risk_points", ascending=False).head(10)
    top_trend = snapshot.sort_values("trend_score", ascending=False).head(10)
    lines = ["# ETF Trend And Risk Monitor", ""]
    if not snapshot.empty:
        lines.append(f"Latest date: {pd.to_datetime(snapshot['date']).max().date()}")
        lines.append("")
    lines.append("## Strongest Trends")
    for _, row in top_trend.iterrows():
        lines.append(
            f"- {row['etf_code']} {row.get('etf_name', '')}: "
            f"5d {_fmt_pct(row['return_5d'])}, 30d {_fmt_pct(row['return_30d'])}, "
            f"60d {_fmt_pct(row['return_60d'])}, trend {row['trend_label']}, risk {row['risk_level']}"
        )
    lines.append("")
    lines.append("## Risk Alerts")
    risky = top_risk[top_risk["risk_points"] > 0]
    if risky.empty:
        lines.append("No active risk alerts.")
    else:
        for _, row in risky.iterrows():
            lines.append(
                f"- {row['etf_code']} {row.get('etf_name', '')}: {row['risk_level']} | "
                f"vol20 {_fmt_pct(row['annualized_volatility_20d'])}, "
                f"dd60 {_fmt_pct(row['max_drawdown_60d'])} | {row['alerts']}"
            )
    lines.append("")
    lines.append("Risk Notice: This is a quantitative research alert, not investment advice.")
    md_out.write_text("\n".join(lines), encoding="utf-8")
    return csv_out, md_out

