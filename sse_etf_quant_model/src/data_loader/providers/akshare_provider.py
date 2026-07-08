from __future__ import annotations

from typing import Any

import pandas as pd

from src.data_loader.data_cleaner import clean_price_data
from src.data_loader.providers.base_provider import BaseDataProvider
from src.utils.config_loader import active_etf_codes, benchmark_codes, etf_metadata_frame


AKSHARE_ETF_COLUMN_MAP = {
    "日期": "date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
}


class AkShareProvider(BaseDataProvider):
    """Optional AkShare provider for Eastmoney-sourced ETF historical bars."""

    fetch_errors: list[str]

    def _akshare(self) -> Any:
        try:
            import akshare as ak  # type: ignore
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "AkShare is not installed. Install it with `pip install akshare`, "
                "or use data_source=local_file/mock."
            ) from exc
        return ak

    def load_daily_prices(self) -> pd.DataFrame:
        ak = self._akshare()
        self.fetch_errors = []
        start = str(self.data_config.get("start_date", "2020-01-01")).replace("-", "")
        end_value = self.data_config.get("end_date")
        end = str(end_value).replace("-", "") if end_value else pd.Timestamp.today().strftime("%Y%m%d")
        adjust = str(self.data_config.get("adjust", ""))
        meta = etf_metadata_frame(self.etf_pool_config)
        meta_by_code = meta.set_index("code").to_dict(orient="index") if not meta.empty else {}
        codes = list(dict.fromkeys(active_etf_codes(self.etf_pool_config) + benchmark_codes(self.benchmark_config)))
        frames = []
        for code in codes:
            try:
                raw = ak.fund_etf_hist_em(symbol=str(code), period="daily", start_date=start, end_date=end, adjust=adjust)
            except Exception as exc:  # provider boundary: keep one vendor failure from killing the batch
                self.fetch_errors.append(f"{code}: {type(exc).__name__}: {exc}")
                continue
            if raw.empty:
                self.fetch_errors.append(f"{code}: empty response")
                continue
            frame = raw.rename(columns=AKSHARE_ETF_COLUMN_MAP)
            frame["etf_code"] = str(code)
            frame["etf_name"] = meta_by_code.get(str(code), {}).get("name", str(code))
            frame["exchange"] = meta_by_code.get(str(code), {}).get("exchange", "SSE")
            frame["industry"] = meta_by_code.get(str(code), {}).get("industry", "unknown")
            if "nav" not in frame:
                frame["nav"] = frame["close"]
            if "premium_discount_rate" not in frame:
                frame["premium_discount_rate"] = 0.0
            if "shares_outstanding" not in frame:
                frame["shares_outstanding"] = 0.0
            frames.append(frame)
        if not frames:
            return pd.DataFrame()
        return clean_price_data(pd.concat(frames, ignore_index=True))
