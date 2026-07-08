from __future__ import annotations

import pandas as pd

from src.data_loader.price_loader import load_price_data
from src.data_loader.providers.base_provider import BaseDataProvider


class LocalFileProvider(BaseDataProvider):
    """Load standardized ETF daily prices from local CSV/Parquet files."""

    def load_daily_prices(self) -> pd.DataFrame:
        data_dir = self.data_config.get("raw_data_dir", "data/raw")
        return load_price_data(data_dir)

