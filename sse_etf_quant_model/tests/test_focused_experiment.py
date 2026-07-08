from __future__ import annotations

from src.data_loader.price_loader import generate_mock_price_data
from src.experiments.focused_etf_experiment import build_monthly_515880_dataset


def test_build_monthly_focus_dataset() -> None:
    etf_pool = {
        "etf_pool": [
            {"code": "515880", "name": "A", "exchange": "SSE", "industry": "tech", "is_active": True},
            {"code": "588030", "name": "B", "exchange": "SSE", "industry": "tech", "is_active": True},
        ]
    }
    benchmark = {"benchmarks": {"primary": "515800", "alternatives": []}, "benchmark_mode": "single"}
    feature_config = {
        "return_windows": [5, 20, 60],
        "volatility_windows": [20, 60],
        "moving_average_windows": [20, 60],
        "drawdown_windows": [60],
        "benchmark_relative_windows": [20, 60],
        "liquidity_windows": [20, 60],
        "price_position_windows": [60],
    }
    prices = generate_mock_price_data(etf_pool, benchmark, end_date="2024-12-31")
    samples = build_monthly_515880_dataset(prices, feature_config, benchmark, etf_pool, "515880")
    assert not samples.empty
    assert "next_month_return" in samples.columns

