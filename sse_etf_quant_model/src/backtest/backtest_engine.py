from __future__ import annotations

from typing import Any

import pandas as pd

from src.backtest.rebalance import select_rebalance_dates
from src.backtest.transaction_cost import calculate_transaction_cost, calculate_turnover
from src.models.baseline_model import BaselineRuleBasedModel
from src.models.model_trainer import numeric_feature_matrix, train_tree_models
from src.models.ranking_model import rank_by_score
from src.portfolio.allocation_rules import apply_industry_weight_limit
from src.portfolio.weighting import build_target_weights
from src.risk.drawdown_control import drawdown_series
from src.risk.liquidity_filter import apply_liquidity_and_risk_filters


class BacktestEngine:
    """Walk-forward ETF rotation backtest engine."""

    def __init__(self, backtest_config: dict[str, Any], model_config: dict[str, Any] | None = None) -> None:
        self.config = backtest_config
        self.model_config = model_config or {}
        self.baseline_model = BaselineRuleBasedModel()

    def _filter_benchmark(self, df: pd.DataFrame) -> pd.DataFrame:
        benchmark_code = str(self.config.get("benchmark_code", ""))
        if benchmark_code and "benchmark_code" in df.columns:
            filtered = df[df["benchmark_code"].astype(str) == benchmark_code].copy()
            if not filtered.empty:
                return filtered
        return df.copy()

    def _score_with_walk_forward_tree(
        self,
        master: pd.DataFrame,
        current: pd.DataFrame,
        current_idx: int,
        dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Train only on labels whose full horizon is observable before the rebalance date."""
        baseline = self.baseline_model.predict(current)
        horizons = self.model_config.get("prediction_horizons", [30, 60])
        max_horizon = max(int(h) for h in horizons)
        if current_idx <= max_horizon:
            baseline["predicted_score"] = baseline["final_score"]
            return baseline
        cutoff_date = dates[current_idx - max_horizon]
        train = self._filter_benchmark(master[pd.to_datetime(master["date"]) <= cutoff_date])
        min_train_days = int(self.config.get("walk_forward_min_train_days", 252))
        if train["date"].nunique() < min_train_days:
            baseline["predicted_score"] = baseline["final_score"]
            return baseline
        models = train_tree_models(train, self.model_config)
        x_current = numeric_feature_matrix(current, self.model_config.get("feature_list", []))
        scored = baseline.copy()
        for horizon in horizons:
            reg_key = f"reg_{horizon}d"
            clf_key = f"clf_{horizon}d"
            scored[f"predicted_{horizon}d_excess_return"] = (
                models[reg_key].predict(x_current) if reg_key in models else scored["final_score"]
            )
            scored[f"predicted_{horizon}d_return"] = scored[f"predicted_{horizon}d_excess_return"]
            scored[f"outperform_benchmark_probability_{horizon}d"] = (
                models[clf_key].predict_proba_positive(x_current) if clf_key in models else 0.5
            )
        score_horizon = 60 if 60 in horizons else horizons[-1]
        scored["predicted_score"] = scored.get(f"predicted_{score_horizon}d_excess_return", scored["final_score"])
        return rank_by_score(scored, "predicted_score")

    def _score_rebalance(
        self,
        master: pd.DataFrame,
        date: pd.Timestamp,
        current_idx: int,
        dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        current = self._filter_benchmark(master[pd.to_datetime(master["date"]) == date])
        if current.empty:
            return current
        if self.config.get("signal_model", "baseline") == "walk_forward_tree":
            return self._score_with_walk_forward_tree(master, current, current_idx, dates)
        scored = self.baseline_model.predict(current)
        scored["predicted_score"] = scored["final_score"]
        return scored

    def run(self, master: pd.DataFrame, price_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Run baseline or walk-forward-tree ETF rotation backtest with transaction costs."""
        dates = pd.DatetimeIndex(pd.to_datetime(price_df["date"]).drop_duplicates().sort_values())
        rebalance_dates = set(select_rebalance_dates(pd.Series(dates), self.config.get("rebalance_frequency", "monthly")))
        returns = price_df.sort_values(["etf_code", "date"]).copy()
        returns["asset_return"] = returns.groupby("etf_code")["close"].pct_change().fillna(0)
        ret_pivot = returns.pivot(index="date", columns="etf_code", values="asset_return").fillna(0)
        benchmark_code = str(self.config.get("benchmark_code"))
        benchmark_returns = ret_pivot[benchmark_code] if benchmark_code in ret_pivot else pd.Series(0, index=ret_pivot.index)
        prev_weights = pd.Series(dtype=float)
        current_weights = pd.Series(dtype=float)
        pending_weights: pd.Series | None = None
        rows = []
        weight_rows = []
        for current_idx, date in enumerate(dates):
            if pending_weights is not None:
                current_weights = pending_weights.copy()
                pending_weights = None
            if date in rebalance_dates:
                scored = self._score_rebalance(master, date, current_idx, dates)
                scored = apply_liquidity_and_risk_filters(
                    scored,
                    float(self.config.get("min_amount_avg_20d", 0)),
                    float(self.config.get("max_volatility_60d", 1)),
                    float(self.config.get("max_drawdown_60d", 1)),
                    float(self.config.get("max_abs_premium_discount_rate", 1)),
                )
                selected = build_target_weights(
                    scored,
                    int(self.config.get("top_n_etfs", 3)),
                    self.config.get("weighting_method", "equal_weight"),
                    float(self.config.get("max_single_etf_weight", 0.2)),
                    float(self.config.get("max_total_equity_weight", 0.8)),
                )
                selected = apply_industry_weight_limit(selected, float(self.config.get("max_industry_weight", 0.5)))
                new_weights = selected.set_index("etf_code")["target_weight"] if not selected.empty else pd.Series(dtype=float)
                turnover = calculate_turnover(prev_weights, new_weights)
                cost = calculate_transaction_cost(
                    turnover,
                    float(self.config.get("transaction_cost_bps", 0)),
                    float(self.config.get("slippage_bps", 0)),
                )
                pending_weights = new_weights.copy()
                prev_weights = new_weights.copy()
                for _, row in selected.iterrows():
                    weight_rows.append(
                        {
                            "date": date,
                            "etf_code": row["etf_code"],
                            "predicted_score": row.get("predicted_score", row.get("final_score", 0)),
                            "predicted_30d_excess_return": row.get("predicted_30d_excess_return"),
                            "predicted_60d_excess_return": row.get("predicted_60d_excess_return"),
                            "target_weight": row["target_weight"],
                        }
                    )
            else:
                turnover = 0.0
                cost = 0.0
            day_returns = ret_pivot.loc[date] if date in ret_pivot.index else pd.Series(dtype=float)
            gross_return = float((current_weights * day_returns.reindex(current_weights.index, fill_value=0)).sum())
            daily_return = gross_return - cost
            rows.append(
                {
                    "date": date,
                    "daily_return": daily_return,
                    "benchmark_return": float(benchmark_returns.loc[date]) if date in benchmark_returns.index else 0.0,
                    "turnover": turnover,
                }
            )
        result = pd.DataFrame(rows)
        result["portfolio_value"] = (1 + result["daily_return"]).cumprod()
        result["benchmark_value"] = (1 + result["benchmark_return"]).cumprod()
        result["excess_return"] = result["daily_return"] - result["benchmark_return"]
        result["drawdown"] = drawdown_series(result["portfolio_value"])
        return result, pd.DataFrame(weight_rows)
