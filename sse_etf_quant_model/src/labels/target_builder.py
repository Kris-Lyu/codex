from __future__ import annotations

import pandas as pd


def build_target_labels(
    price_df: pd.DataFrame,
    benchmark_code: str,
    horizons: list[int] | tuple[int, ...] = (30, 60),
    top_quantile: float = 0.3,
) -> pd.DataFrame:
    """Build future-return labels using only data after each row date."""
    df = price_df.sort_values(["etf_code", "date"]).copy()
    df["benchmark_code"] = str(benchmark_code)
    bench = df[df["etf_code"] == str(benchmark_code)][["date", "close"]].rename(columns={"close": "benchmark_close"})
    out = df[["date", "etf_code", "benchmark_code", "close"]].merge(bench, on="date", how="left")
    for horizon in horizons:
        future_close = out.groupby("etf_code")["close"].shift(-horizon)
        out[f"future_{horizon}d_return"] = future_close / out["close"] - 1
        bench_future = bench.copy()
        bench_future[f"future_{horizon}d_benchmark_return"] = (
            bench_future["benchmark_close"].shift(-horizon) / bench_future["benchmark_close"] - 1
        )
        bench_ret = out["date"].map(bench_future.set_index("date")[f"future_{horizon}d_benchmark_return"])
        out[f"future_{horizon}d_excess_return_vs_benchmark"] = out[f"future_{horizon}d_return"] - bench_ret
        ret_col = f"future_{horizon}d_return"
        rank_col = f"future_{horizon}d_rank_in_pool"
        out[rank_col] = out.groupby("date")[ret_col].rank(ascending=False, method="min")
        pct_rank = out.groupby("date")[ret_col].rank(pct=True, ascending=False)
        out[f"future_{horizon}d_top_quantile_label"] = (pct_rank <= top_quantile).astype("Int64")
        out[f"future_{horizon}d_outperform_benchmark_label"] = (
            out[f"future_{horizon}d_excess_return_vs_benchmark"] > 0
        ).astype("Int64")
    label_cols = ["date", "etf_code", "benchmark_code"] + [
        c for c in out.columns if c.startswith("future_")
    ]
    return out[label_cols]
