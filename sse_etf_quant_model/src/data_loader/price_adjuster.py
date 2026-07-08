from __future__ import annotations

import pandas as pd


PRICE_COLUMNS = ["open", "high", "low", "close", "nav"]


def adjust_detected_price_splits(
    price_df: pd.DataFrame,
    lower_threshold: float = -0.4,
    upper_threshold: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a research-adjusted price series for large split-like jumps.

    This is a fallback when vendor-adjusted ETF prices are unavailable. It scales
    all prior OHLC/NAV values by the detected jump ratio so return calculations
    do not treat a split-like price-base change as an economic drawdown.
    """
    df = price_df.sort_values(["etf_code", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    logs = []
    for code, idx in df.groupby("etf_code").groups.items():
        code_rows = df.loc[idx].sort_values("date").copy()
        returns = code_rows["close"].pct_change()
        jump_mask = (returns < lower_threshold) | (returns > upper_threshold)
        for jump_idx in code_rows.loc[jump_mask].index:
            previous_idx = code_rows.index[code_rows.index.get_loc(jump_idx) - 1]
            prev_close = float(df.loc[previous_idx, "close"])
            current_close = float(df.loc[jump_idx, "close"])
            if prev_close <= 0 or current_close <= 0:
                continue
            factor = current_close / prev_close
            prior_mask = (df["etf_code"].astype(str) == str(code)) & (df["date"] < df.loc[jump_idx, "date"])
            for col in PRICE_COLUMNS:
                if col in df.columns:
                    df.loc[prior_mask, col] = df.loc[prior_mask, col] * factor
            logs.append(
                {
                    "etf_code": code,
                    "adjustment_date": df.loc[jump_idx, "date"],
                    "previous_close": prev_close,
                    "current_close": current_close,
                    "factor_applied_to_prior_prices": factor,
                    "raw_return": current_close / prev_close - 1,
                }
            )
    return df, pd.DataFrame(logs)

