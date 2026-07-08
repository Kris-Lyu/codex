from __future__ import annotations

from src.backtest.backtest_engine import BacktestEngine
from src.data_loader.price_loader import generate_mock_price_data
from src.features.feature_pipeline import build_master_table


def test_walk_forward_tree_backtest_runs_with_fallback_model() -> None:
    etf_pool = {
        "etf_pool": [
            {"code": "100001", "name": "A", "exchange": "SSE", "industry": "tech", "is_active": True},
            {"code": "100002", "name": "B", "exchange": "SSE", "industry": "tech", "is_active": True},
        ]
    }
    benchmark = {"benchmarks": {"primary": "900001", "alternatives": []}, "benchmark_mode": "single"}
    feature_config = {
        "return_windows": [5, 20, 60],
        "volatility_windows": [20, 60],
        "moving_average_windows": [20, 60],
        "drawdown_windows": [60],
        "benchmark_relative_windows": [20, 60],
        "liquidity_windows": [20, 60],
        "price_position_windows": [60],
    }
    model_config = {
        "prediction_horizons": [30, 60],
        "top_quantile": 0.3,
        "feature_list": ["return_20d", "return_60d", "volatility_60d", "excess_return_60d"],
    }
    prices = generate_mock_price_data(etf_pool, benchmark, end_date="2021-06-30")
    master = build_master_table(prices, feature_config, benchmark, model_config)
    config = {
        "rebalance_frequency": "monthly",
        "signal_model": "walk_forward_tree",
        "walk_forward_min_train_days": 80,
        "top_n_etfs": 1,
        "weighting_method": "equal_weight",
        "max_single_etf_weight": 0.8,
        "max_total_equity_weight": 0.8,
        "max_industry_weight": 0.8,
        "benchmark_code": "900001",
        "transaction_cost_bps": 1,
        "slippage_bps": 1,
    }
    result, weights = BacktestEngine(config, model_config).run(master.dropna(subset=["benchmark_code"]), prices)
    assert not result.empty
    assert "portfolio_value" in result.columns
    assert not weights.empty

