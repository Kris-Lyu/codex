from __future__ import annotations

import numpy as np
import pandas as pd


def cumulative_return(returns: pd.Series) -> float:
    return float((1 + returns.fillna(0)).prod() - 1)


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    if returns.empty:
        return float("nan")
    return float((1 + cumulative_return(returns)) ** (periods_per_year / len(returns)) - 1)


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    return float(returns.std() * np.sqrt(periods_per_year))


def max_drawdown_from_returns(returns: pd.Series) -> float:
    nav = (1 + returns.fillna(0)).cumprod()
    drawdown = nav / nav.cummax() - 1
    return float(drawdown.min())


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    excess = returns - risk_free_rate / periods_per_year
    vol = annualized_volatility(excess, periods_per_year)
    return float(annualized_return(excess, periods_per_year) / vol) if vol else float("nan")


def sortino_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    downside = returns.where(returns < 0, 0)
    downside_vol = downside.std() * np.sqrt(periods_per_year)
    return float(annualized_return(returns, periods_per_year) / downside_vol) if downside_vol else float("nan")


def calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    dd = abs(max_drawdown_from_returns(returns))
    return float(annualized_return(returns, periods_per_year) / dd) if dd else float("nan")


def performance_summary(returns: pd.Series, benchmark_returns: pd.Series | None = None) -> dict[str, float]:
    """Compute core portfolio performance metrics."""
    metrics = {
        "cumulative_return": cumulative_return(returns),
        "annualized_return": annualized_return(returns),
        "annualized_volatility": annualized_volatility(returns),
        "sharpe_ratio": sharpe_ratio(returns),
        "sortino_ratio": sortino_ratio(returns),
        "max_drawdown": max_drawdown_from_returns(returns),
        "calmar_ratio": calmar_ratio(returns),
        "win_rate": float((returns > 0).mean()),
    }
    if benchmark_returns is not None:
        aligned = pd.concat([returns, benchmark_returns], axis=1).dropna()
        if not aligned.empty:
            excess = aligned.iloc[:, 0] - aligned.iloc[:, 1]
            portfolio_nav = (1 + aligned.iloc[:, 0]).cumprod()
            benchmark_nav = (1 + aligned.iloc[:, 1]).cumprod()
            metrics["excess_return_vs_benchmark"] = float(portfolio_nav.iloc[-1] / benchmark_nav.iloc[-1] - 1)
            tracking_error = annualized_volatility(excess)
            metrics["information_ratio"] = float(annualized_return(excess) / tracking_error) if tracking_error else float("nan")
    return metrics
