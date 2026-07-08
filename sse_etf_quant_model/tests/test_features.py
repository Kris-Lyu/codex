from __future__ import annotations

from src.data_loader.price_loader import generate_mock_price_data
from src.features.feature_pipeline import build_feature_table


def test_feature_table_uses_configured_benchmark() -> None:
    etf_pool = {"etf_pool": [{"code": "100001", "name": "A", "exchange": "SSE", "industry": "tech", "is_active": True}]}
    benchmark = {"benchmarks": {"primary": "900001", "alternatives": []}, "benchmark_mode": "single"}
    feature_config = {
        "return_windows": [5, 20],
        "volatility_windows": [20],
        "moving_average_windows": [20],
        "drawdown_windows": [20],
        "benchmark_relative_windows": [20],
        "liquidity_windows": [20],
        "price_position_windows": [20],
    }
    prices = generate_mock_price_data(etf_pool, benchmark, end_date="2020-05-31")
    features = build_feature_table(prices, feature_config, benchmark)
    assert "900001" in set(features["benchmark_code"].dropna().astype(str))


def test_feature_table_includes_price_volume_state_features() -> None:
    etf_pool = {"etf_pool": [{"code": "100001", "name": "A", "exchange": "SSE", "industry": "tech", "is_active": True}]}
    benchmark = {"benchmarks": {"primary": "900001", "alternatives": []}, "benchmark_mode": "single"}
    feature_config = {
        "return_windows": [5, 20],
        "volatility_windows": [20],
        "moving_average_windows": [20],
        "drawdown_windows": [20],
        "benchmark_relative_windows": [20],
        "liquidity_windows": [20],
        "price_position_windows": [20],
        "price_volume": {
            "volume_window": 20,
            "position_window": 20,
            "breakout_window": 10,
        },
    }
    prices = generate_mock_price_data(etf_pool, benchmark, end_date="2020-05-31")
    features = build_feature_table(prices, feature_config, benchmark)
    assert "pv_price_up_volume_up" in features.columns
    assert "pv_price_down_volume_up" in features.columns
    assert "pv_confirmation_score" in features.columns
    assert features["pv_confirmation_score"].notna().any()
