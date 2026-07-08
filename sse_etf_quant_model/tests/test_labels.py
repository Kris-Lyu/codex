from __future__ import annotations

from src.data_loader.price_loader import generate_mock_price_data
from src.labels.target_builder import build_target_labels


def test_target_labels_have_future_columns() -> None:
    etf_pool = {"etf_pool": [{"code": "100001", "name": "A", "exchange": "SSE", "industry": "tech", "is_active": True}]}
    benchmark = {"benchmarks": {"primary": "900001", "alternatives": []}, "benchmark_mode": "single"}
    prices = generate_mock_price_data(etf_pool, benchmark, end_date="2020-05-31")
    labels = build_target_labels(prices, "900001", horizons=[30, 60])
    assert "future_30d_excess_return_vs_benchmark" in labels.columns
    assert "future_60d_outperform_benchmark_label" in labels.columns

