from __future__ import annotations

from typing import Any

from src.data_loader.providers import AkShareProvider, BaseDataProvider, LocalFileProvider, MockDataProvider


def create_data_provider(
    etf_pool_config: dict[str, Any],
    benchmark_config: dict[str, Any],
    data_config: dict[str, Any] | None = None,
) -> BaseDataProvider:
    """Create a data provider from config without leaking vendor details downstream."""
    cfg = data_config or {}
    source = cfg.get("data_source", "local_file")
    if source == "akshare":
        return AkShareProvider(etf_pool_config, benchmark_config, cfg)
    if source == "mock":
        return MockDataProvider(etf_pool_config, benchmark_config, cfg)
    return LocalFileProvider(etf_pool_config, benchmark_config, cfg)

