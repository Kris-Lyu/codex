from __future__ import annotations

import pandas as pd


REQUIRED_PRICE_COLUMNS = {
    "date",
    "etf_code",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
}


def clean_price_data(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize ETF daily price data and sort by code/date."""
    missing = REQUIRED_PRICE_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required price columns: {sorted(missing)}")
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["etf_code"] = out["etf_code"].astype(str)
    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "nav",
        "premium_discount_rate",
        "shares_outstanding",
    ]
    for col in numeric_cols:
        if col not in out.columns:
            out[col] = 0.0 if col in {"nav", "premium_discount_rate", "shares_outstanding"} else pd.NA
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.sort_values(["etf_code", "date"]).drop_duplicates(["etf_code", "date"])

