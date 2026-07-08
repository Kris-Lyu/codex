from __future__ import annotations

from src.data_loader.price_loader import generate_mock_price_data
import pandas as pd

from src.experiments.etf_prediction_pipeline import build_validation_gated_decisions, ensure_focus_etf_in_pool
from src.experiments.horizon_walk_forward import (
    build_horizon_walk_forward_predictions,
    summarize_horizon_walk_forward,
)
from src.features.feature_pipeline import build_master_table


def _mock_configs() -> tuple[dict, dict, dict, dict]:
    etf_pool = {
        "etf_pool": [
            {"code": "100001", "name": "A", "exchange": "SSE", "industry": "tech", "is_active": True},
            {"code": "100002", "name": "B", "exchange": "SSE", "industry": "tech", "is_active": True},
        ]
    }
    benchmark = {"benchmarks": {"primary": "900001", "alternatives": []}, "benchmark_mode": "single"}
    feature_config = {
        "return_windows": [5, 20, 60],
        "volatility_windows": [20, 60],
        "moving_average_windows": [20, 60],
        "drawdown_windows": [60],
        "benchmark_relative_windows": [20, 60],
        "liquidity_windows": [20, 60],
        "price_position_windows": [60],
    }
    model_config = {
        "prediction_horizons": [30, 60],
        "top_quantile": 0.3,
        "feature_list": ["return_20d", "return_60d", "volatility_60d", "excess_return_60d"],
        "random_seed": 42,
    }
    return etf_pool, benchmark, feature_config, model_config


def test_ensure_focus_etf_in_pool_adds_available_code() -> None:
    etf_pool, benchmark, _, _ = _mock_configs()
    extra_pool = {"etf_pool": etf_pool["etf_pool"] + [{"code": "100003", "name": "C", "exchange": "SSE"}]}
    prices = generate_mock_price_data(extra_pool, benchmark, end_date="2020-12-31")
    updated = ensure_focus_etf_in_pool(etf_pool, prices, "100003")
    assert "100003" in {str(item["code"]) for item in updated["etf_pool"]}


def test_horizon_walk_forward_predictions_run() -> None:
    etf_pool, benchmark, feature_config, model_config = _mock_configs()
    prices = generate_mock_price_data(etf_pool, benchmark, end_date="2021-12-31")
    master = build_master_table(prices, feature_config, benchmark, model_config)
    predictions = build_horizon_walk_forward_predictions(
        master=master.dropna(subset=["benchmark_code"]),
        price_df=prices,
        focus_etf="100001",
        feature_list=model_config["feature_list"],
        horizons=(30,),
        min_train_rows=80,
    )
    summary = summarize_horizon_walk_forward(predictions)
    assert not predictions.empty
    assert not summary.empty
    assert "direction_accuracy" in summary.columns


def test_validation_gated_decisions_flag_low_confidence() -> None:
    prediction_row = pd.Series({"predicted_30d_return": 0.05, "predicted_60d_return": 0.12})
    horizon_summary = pd.DataFrame(
        {
            "target": ["future_30d_return", "future_60d_return"],
            "horizon": [30, 60],
            "n_tests": [30, 30],
            "direction_accuracy": [0.51, 0.62],
            "mae": [0.1, 0.2],
            "correlation": [0.1, 0.2],
        }
    )
    decisions = build_validation_gated_decisions(prediction_row, horizon_summary)
    assert decisions.loc[decisions["horizon"] == 30, "validation_status"].iloc[0] == "LOW_CONFIDENCE"
    assert decisions.loc[decisions["horizon"] == 60, "validation_status"].iloc[0] == "VALIDATED"
