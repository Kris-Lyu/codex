from __future__ import annotations

from typing import Any

import pandas as pd

from src.data_loader.data_cleaner import clean_price_data


SPOT_COLUMN_MAP = {
    "代码": "etf_code",
    "名称": "etf_name",
    "最新价": "close",
    "开盘价": "open",
    "最高价": "high",
    "最低价": "low",
    "成交量": "volume",
    "成交额": "amount",
    "IOPV实时估值": "nav",
    "基金折价率": "premium_discount_rate",
    "最新份额": "shares_outstanding",
}


def fetch_etf_spot_snapshot() -> pd.DataFrame:
    """Fetch all-ETF spot snapshot from AkShare/Eastmoney."""
    try:
        import akshare as ak  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("AkShare is required for real-time ETF spot data.") from exc
    return ak.fund_etf_spot_em()


def _safe_number(value: Any) -> float | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(numeric) if pd.notna(numeric) else None


def normalize_spot_snapshot(spot_df: pd.DataFrame, codes: list[str] | None = None) -> pd.DataFrame:
    """Normalize Eastmoney spot fields into daily price schema columns."""
    if spot_df is None or spot_df.empty:
        return pd.DataFrame()
    df = spot_df.copy()
    df["代码"] = df["代码"].astype(str).str.zfill(6)
    if codes:
        wanted = {str(code).zfill(6) for code in codes}
        df = df[df["代码"].isin(wanted)].copy()
    if df.empty:
        return pd.DataFrame()

    out = df.rename(columns={k: v for k, v in SPOT_COLUMN_MAP.items() if k in df.columns})
    if "数据日期" in df.columns:
        out["date"] = pd.to_datetime(df["数据日期"])
    else:
        out["date"] = pd.Timestamp.today().normalize()
    if "exchange" not in out:
        out["exchange"] = out["etf_code"].map(lambda code: "SSE" if str(code).startswith("5") else "SZSE")
    if "industry" not in out:
        out["industry"] = "unknown"
    if "nav" not in out:
        out["nav"] = out["close"]
    if "premium_discount_rate" in out:
        out["premium_discount_rate"] = pd.to_numeric(out["premium_discount_rate"], errors="coerce") / 100.0
    else:
        out["premium_discount_rate"] = 0.0
    if "shares_outstanding" not in out:
        out["shares_outstanding"] = 0.0
    keep = [
        "date",
        "etf_code",
        "etf_name",
        "exchange",
        "industry",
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
    for col in keep:
        if col not in out:
            out[col] = 0.0 if col in {"nav", "premium_discount_rate", "shares_outstanding"} else pd.NA
    return clean_price_data(out[keep])


def apply_spot_snapshot_to_prices(
    price_df: pd.DataFrame,
    spot_df: pd.DataFrame,
    codes: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Overlay same-day spot OHLCV rows onto historical prices.

    If a spot row has the same code/date as an existing row, it replaces the
    stale/intraday historical row. If the spot date is newer, it is appended.
    Older spot rows are ignored.
    """
    prices = clean_price_data(price_df) if price_df is not None and not price_df.empty else pd.DataFrame()
    spot = normalize_spot_snapshot(spot_df, codes)
    if spot.empty:
        return prices, pd.DataFrame()

    existing_meta = {}
    if not prices.empty:
        meta_cols = ["etf_name", "exchange", "industry"]
        for code, rows in prices.sort_values("date").groupby("etf_code"):
            latest = rows.iloc[-1]
            existing_meta[str(code)] = {col: latest.get(col) for col in meta_cols if col in rows.columns}
    for idx, row in spot.iterrows():
        meta = existing_meta.get(str(row["etf_code"]), {})
        for col, value in meta.items():
            if pd.isna(row.get(col)) or row.get(col) in {"unknown", ""}:
                spot.loc[idx, col] = value

    reports = []
    if prices.empty:
        out = spot.copy()
    else:
        out = prices.copy()
        out["date"] = pd.to_datetime(out["date"])
        for _, row in spot.iterrows():
            code = str(row["etf_code"])
            date = pd.to_datetime(row["date"])
            code_rows = out[out["etf_code"].astype(str) == code]
            previous_latest = code_rows.sort_values("date").iloc[-1] if not code_rows.empty else None
            if previous_latest is not None and date < pd.to_datetime(previous_latest["date"]):
                continue
            mask = (out["etf_code"].astype(str) == code) & (pd.to_datetime(out["date"]) == date)
            action = "replace" if mask.any() else "append"
            old_close = _safe_number(out.loc[mask, "close"].iloc[0]) if mask.any() else None
            old_amount = _safe_number(out.loc[mask, "amount"].iloc[0]) if mask.any() else None
            row_df = pd.DataFrame([row])
            if mask.any():
                for col in row_df.columns:
                    out.loc[mask, col] = row_df.iloc[0][col]
            else:
                out = pd.concat([out, row_df], ignore_index=True)
            reports.append(
                {
                    "etf_code": code,
                    "date": date,
                    "action": action,
                    "old_close": old_close,
                    "new_close": _safe_number(row["close"]),
                    "old_amount": old_amount,
                    "new_amount": _safe_number(row["amount"]),
                }
            )
    return clean_price_data(out), pd.DataFrame(reports)
