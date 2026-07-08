from __future__ import annotations

from typing import Any

import pandas as pd

from src.data_loader.macro_loader import generate_mock_macro_features
from src.data_loader.valuation_loader import generate_mock_valuation_features
from src.features.liquidity_features import add_liquidity_features
from src.features.llm_features import generate_mock_llm_scores
from src.features.macro_features import merge_macro_features
from src.features.price_features import add_industry_rotation_features, add_price_trend_features
from src.features.price_volume_features import add_price_volume_features
from src.features.relative_features import add_relative_features
from src.features.technical_features import add_technical_features
from src.features.valuation_features import merge_valuation_features
from src.features.volatility_features import add_volatility_features
from src.labels.target_builder import build_target_labels
from src.utils.config_loader import benchmark_codes


def build_feature_table(
    price_df: pd.DataFrame,
    feature_config: dict[str, Any],
    benchmark_config: dict[str, Any],
) -> pd.DataFrame:
    """Build the ETF master feature table without labels."""
    price_meta_cols = ["date", "etf_code", "etf_name", "exchange", "industry"]
    meta = price_df[[c for c in price_meta_cols if c in price_df.columns]].drop_duplicates(["date", "etf_code"])
    trend = add_price_trend_features(
        price_df,
        feature_config.get("return_windows", [5, 20, 60, 120]),
        feature_config.get("moving_average_windows", [20, 60, 120]),
        feature_config.get("price_position_windows", [60, 120]),
    )
    vol = add_volatility_features(
        price_df,
        feature_config.get("volatility_windows", [20, 60]),
        feature_config.get("drawdown_windows", [60, 120]),
        feature_config.get("annualization_days", 252),
    )
    liq = add_liquidity_features(price_df, feature_config.get("liquidity_windows", [20, 60]))
    tech = add_technical_features(price_df, feature_config.get("technical", {}))
    price_volume = add_price_volume_features(price_df, feature_config.get("price_volume", {}))
    rel = add_relative_features(
        price_df,
        benchmark_codes(benchmark_config),
        feature_config.get("benchmark_relative_windows", [20, 60, 120]),
    )
    master = meta.merge(trend, on=["date", "etf_code"], how="left")
    master = master.merge(vol, on=["date", "etf_code"], how="left")
    master = master.merge(liq, on=["date", "etf_code"], how="left")
    master = master.merge(tech, on=["date", "etf_code"], how="left")
    master = master.merge(price_volume, on=["date", "etf_code"], how="left")
    master = master.merge(rel, on=["date", "etf_code"], how="left")
    master = add_industry_rotation_features(master)
    macro = generate_mock_macro_features(price_df["date"])
    valuation = generate_mock_valuation_features(price_df)
    llm = generate_mock_llm_scores(price_df)
    master = merge_macro_features(master, macro)
    master = merge_valuation_features(master, valuation)
    llm_keys = ["date", "etf_code"] + (["industry"] if "industry" in llm.columns and "industry" in master.columns else [])
    master = master.merge(llm, on=llm_keys, how="left")
    return master.sort_values(["date", "etf_code", "benchmark_code"], na_position="last")


def build_master_table(
    price_df: pd.DataFrame,
    feature_config: dict[str, Any],
    benchmark_config: dict[str, Any],
    model_config: dict[str, Any],
) -> pd.DataFrame:
    """Build features plus future labels for model training and backtesting."""
    features = build_feature_table(price_df, feature_config, benchmark_config)
    primary_benchmark = str(benchmark_config.get("benchmarks", {}).get("primary"))
    horizons = model_config.get("prediction_horizons", [30, 60])
    labels = build_target_labels(
        price_df=price_df,
        benchmark_code=primary_benchmark,
        horizons=horizons,
        top_quantile=float(model_config.get("top_quantile", 0.3)),
    )
    return features.merge(labels, on=["date", "etf_code", "benchmark_code"], how="left")
