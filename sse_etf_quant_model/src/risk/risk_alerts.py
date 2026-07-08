from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_return(close: pd.Series, window: int) -> float:
    if len(close) <= window:
        return np.nan
    return float(close.iloc[-1] / close.iloc[-window - 1] - 1)


def _max_drawdown(close: pd.Series) -> float:
    if close.empty:
        return np.nan
    drawdown = close / close.cummax() - 1
    return float(drawdown.min())


def build_etf_trend_snapshot(
    price_df: pd.DataFrame,
    benchmark_code: str | None = None,
    alert_config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build latest trend/risk snapshot for every ETF in the price table."""
    cfg = alert_config or {}
    df = price_df.sort_values(["etf_code", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    benchmark_returns: dict[str, float] = {}
    if benchmark_code:
        bench = df[df["etf_code"].astype(str) == str(benchmark_code)]["close"]
        benchmark_returns = {
            "return_20d": _safe_return(bench, 20),
            "return_30d": _safe_return(bench, 30),
            "return_60d": _safe_return(bench, 60),
        }
    rows = []
    for code, group in df.groupby("etf_code", sort=False):
        g = group.sort_values("date").copy()
        close = g["close"].astype(float)
        daily_ret = close.pct_change()
        return_5d = _safe_return(close, 5)
        return_20d = _safe_return(close, 20)
        return_30d = _safe_return(close, 30)
        return_60d = _safe_return(close, 60)
        vol20 = float(daily_ret.tail(20).std() * np.sqrt(252)) if daily_ret.tail(20).notna().sum() >= 10 else np.nan
        vol60 = float(daily_ret.tail(60).std() * np.sqrt(252)) if daily_ret.tail(60).notna().sum() >= 20 else np.nan
        dd60 = _max_drawdown(close.tail(60))
        amount_avg_20d = float(g["amount"].tail(20).mean()) if "amount" in g else np.nan
        premium = float(g["premium_discount_rate"].iloc[-1]) if "premium_discount_rate" in g else 0.0
        latest_ret = float(daily_ret.iloc[-1]) if pd.notna(daily_ret.iloc[-1]) else 0.0
        trend_score = (
            0.20 * np.nan_to_num(return_5d)
            + 0.25 * np.nan_to_num(return_20d)
            + 0.25 * np.nan_to_num(return_30d)
            + 0.30 * np.nan_to_num(return_60d)
        )
        if trend_score > 0.12 and return_20d > 0:
            trend_label = "strong_up"
        elif trend_score > 0.03:
            trend_label = "up"
        elif trend_score < -0.12 and return_20d < 0:
            trend_label = "strong_down"
        elif trend_score < -0.03:
            trend_label = "down"
        else:
            trend_label = "neutral"
        alerts: list[str] = []
        risk_points = 0
        if vol20 >= float(cfg.get("volatility_20d_critical", 0.65)):
            alerts.append("CRITICAL:20d_volatility_too_high")
            risk_points += 3
        elif vol20 >= float(cfg.get("volatility_20d_warning", 0.45)):
            alerts.append("WARN:20d_volatility_high")
            risk_points += 1
        if vol60 >= float(cfg.get("volatility_60d_critical", 0.60)):
            alerts.append("CRITICAL:60d_volatility_too_high")
            risk_points += 3
        elif vol60 >= float(cfg.get("volatility_60d_warning", 0.40)):
            alerts.append("WARN:60d_volatility_high")
            risk_points += 1
        if abs(dd60) >= float(cfg.get("drawdown_60d_critical", 0.25)):
            alerts.append("CRITICAL:60d_drawdown_too_deep")
            risk_points += 3
        elif abs(dd60) >= float(cfg.get("drawdown_60d_warning", 0.15)):
            alerts.append("WARN:60d_drawdown_deep")
            risk_points += 1
        if amount_avg_20d <= float(cfg.get("amount_avg_20d_critical", 10_000_000)):
            alerts.append("CRITICAL:liquidity_too_low")
            risk_points += 3
        elif amount_avg_20d <= float(cfg.get("amount_avg_20d_warning", 50_000_000)):
            alerts.append("WARN:liquidity_low")
            risk_points += 1
        if abs(latest_ret) >= float(cfg.get("single_day_abs_return_critical", 0.12)):
            alerts.append("CRITICAL:single_day_move_extreme")
            risk_points += 3
        elif abs(latest_ret) >= float(cfg.get("single_day_abs_return_warning", 0.08)):
            alerts.append("WARN:single_day_move_large")
            risk_points += 1
        if abs(premium) >= float(cfg.get("premium_discount_abs_critical", 0.05)):
            alerts.append("CRITICAL:premium_discount_extreme")
            risk_points += 3
        elif abs(premium) >= float(cfg.get("premium_discount_abs_warning", 0.02)):
            alerts.append("WARN:premium_discount_large")
            risk_points += 1
        if return_20d <= float(cfg.get("trend_reversal_20d_threshold", -0.05)) and return_60d >= float(
            cfg.get("trend_reversal_60d_threshold", 0.10)
        ):
            alerts.append("WARN:short_term_reversal_after_medium_uptrend")
            risk_points += 1
        if benchmark_returns:
            excess20 = return_20d - benchmark_returns.get("return_20d", np.nan)
            excess60 = return_60d - benchmark_returns.get("return_60d", np.nan)
            if excess20 <= float(cfg.get("benchmark_underperform_20d_warning", -0.03)):
                alerts.append("WARN:20d_underperform_benchmark")
                risk_points += 1
            if excess60 <= float(cfg.get("benchmark_underperform_60d_warning", -0.05)):
                alerts.append("WARN:60d_underperform_benchmark")
                risk_points += 1
        if risk_points >= 6:
            risk_level = "CRITICAL"
        elif risk_points >= 3:
            risk_level = "HIGH"
        elif risk_points >= 1:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        rows.append(
            {
                "date": g["date"].iloc[-1],
                "etf_code": code,
                "etf_name": g["etf_name"].iloc[-1] if "etf_name" in g else code,
                "exchange": g["exchange"].iloc[-1] if "exchange" in g else "",
                "industry": g["industry"].iloc[-1] if "industry" in g else "",
                "close": float(close.iloc[-1]),
                "return_5d": return_5d,
                "return_20d": return_20d,
                "return_30d": return_30d,
                "return_60d": return_60d,
                "annualized_volatility_20d": vol20,
                "annualized_volatility_60d": vol60,
                "max_drawdown_60d": dd60,
                "amount_avg_20d": amount_avg_20d,
                "premium_discount_rate": premium,
                "latest_daily_return": latest_ret,
                "trend_score": trend_score,
                "trend_label": trend_label,
                "risk_points": risk_points,
                "risk_level": risk_level,
                "alerts": "; ".join(alerts),
            }
        )
    return pd.DataFrame(rows).sort_values(["risk_points", "trend_score"], ascending=[False, False])

