from __future__ import annotations

from src.data_loader.provider_factory import create_data_provider
from src.data_loader.providers.mock_provider import MockDataProvider


def test_provider_factory_returns_mock_provider() -> None:
    etf_pool = {"etf_pool": []}
    benchmark = {"benchmarks": {"primary": "900001", "alternatives": []}, "benchmark_mode": "single"}
    provider = create_data_provider(etf_pool, benchmark, {"data_source": "mock"})
    assert isinstance(provider, MockDataProvider)

