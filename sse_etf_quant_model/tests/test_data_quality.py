from __future__ import annotations

from src.data_loader.data_quality import build_data_quality_report
from src.data_loader.price_loader import generate_mock_price_data


def test_data_quality_report_passes_mock_data() -> None:
    etf_pool = {"etf_pool": [{"code": "100001", "name": "A", "exchange": "SSE", "industry": "tech", "is_active": True}]}
    benchmark = {"benchmarks": {"primary": "900001", "alternatives": []}, "benchmark_mode": "single"}
    prices = generate_mock_price_data(etf_pool, benchmark, end_date="2020-04-30")
    report = build_data_quality_report(prices)
    assert not report.empty
    assert set(report["status"]) == {"pass"}

