from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader.data_cleaner import clean_price_data


def load_price_data(data_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Load local CSV/Parquet ETF daily price files from a directory."""
    root = Path(data_dir)
    frames: list[pd.DataFrame] = []
    for path in sorted(root.glob("*.csv")):
        try:
            frame = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            continue
        if not frame.empty:
            frames.append(frame)
    for path in sorted(root.glob("*.parquet")):
        try:
            frame = pd.read_parquet(path)
        except Exception:
            continue
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return clean_price_data(pd.concat(frames, ignore_index=True))


def generate_mock_price_data(
    etf_pool_config: dict[str, Any],
    benchmark_config: dict[str, Any],
    start_date: str = "2020-01-01",
    end_date: str | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic mock prices so the MVP can run without vendor data."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end_date) if end_date else pd.Timestamp.today().normalize()
    dates = pd.bdate_range(start=start_date, end=end)
    pool = etf_pool_config.get("etf_pool", [])
    benchmark_codes = [benchmark_config.get("benchmarks", {}).get("primary", "")]
    benchmark_codes.extend(benchmark_config.get("benchmarks", {}).get("alternatives", []))
    records = []
    metadata = {str(item["code"]): item for item in pool}
    all_codes = list(dict.fromkeys([str(item["code"]) for item in pool] + [str(c) for c in benchmark_codes if c]))
    for idx, code in enumerate(all_codes):
        meta = metadata.get(
            code,
            {
                "code": code,
                "name": f"benchmark {code}",
                "exchange": "SSE",
                "industry": "benchmark",
            },
        )
        drift = 0.00015 + idx * 0.00002
        vol = 0.012 + (idx % 4) * 0.002
        returns = rng.normal(drift, vol, len(dates))
        close = 1.0 * np.cumprod(1.0 + returns)
        open_price = close * (1 + rng.normal(0, 0.002, len(dates)))
        high = np.maximum(open_price, close) * (1 + np.abs(rng.normal(0, 0.004, len(dates))))
        low = np.minimum(open_price, close) * (1 - np.abs(rng.normal(0, 0.004, len(dates))))
        volume = rng.integers(2_000_000, 80_000_000, len(dates))
        amount = volume * close
        shares = 1_000_000_000 + np.cumsum(rng.normal(0, 2_000_000, len(dates)))
        for i, date in enumerate(dates):
            records.append(
                {
                    "date": date,
                    "etf_code": code,
                    "etf_name": meta.get("name", code),
                    "exchange": meta.get("exchange", "SSE"),
                    "industry": meta.get("industry", "unknown"),
                    "open": open_price[i],
                    "high": high[i],
                    "low": low[i],
                    "close": close[i],
                    "volume": float(volume[i]),
                    "amount": float(amount[i]),
                    "nav": close[i] * (1 + rng.normal(0, 0.001)),
                    "premium_discount_rate": rng.normal(0, 0.002),
                    "shares_outstanding": max(float(shares[i]), 1.0),
                }
            )
    return clean_price_data(pd.DataFrame(records))


def load_or_mock_price_data(
    etf_pool_config: dict[str, Any],
    benchmark_config: dict[str, Any],
    data_dir: str | Path = "data/raw",
    seed: int = 42,
) -> pd.DataFrame:
    """Load local data, falling back to mock research data if the directory is empty."""
    loaded = load_price_data(data_dir)
    if not loaded.empty:
        return loaded
    return generate_mock_price_data(etf_pool_config, benchmark_config, seed=seed)
