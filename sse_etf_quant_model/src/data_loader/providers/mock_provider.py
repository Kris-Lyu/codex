from __future__ import annotations

import pandas as pd

from src.data_loader.price_loader import generate_mock_price_data
from src.data_loader.providers.base_provider import BaseDataProvider


class MockDataProvider(BaseDataProvider):
    """Generate deterministic mock data for pipeline and CI validation."""

    def load_daily_prices(self) -> pd.DataFrame:
        return generate_mock_price_data(
            self.etf_pool_config,
            self.benchmark_config,
            start_date=self.data_config.get("start_date", "2020-01-01"),
            end_date=self.data_config.get("end_date"),
            seed=int(self.data_config.get("random_seed", 42)),
        )

