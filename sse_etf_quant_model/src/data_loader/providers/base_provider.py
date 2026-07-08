from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class BaseDataProvider(ABC):
    """Base class for ETF daily price data providers."""

    def __init__(
        self,
        etf_pool_config: dict[str, Any],
        benchmark_config: dict[str, Any],
        data_config: dict[str, Any] | None = None,
    ) -> None:
        self.etf_pool_config = etf_pool_config
        self.benchmark_config = benchmark_config
        self.data_config = data_config or {}

    @abstractmethod
    def load_daily_prices(self) -> pd.DataFrame:
        """Return standardized etf_daily_price records."""

