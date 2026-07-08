from __future__ import annotations

import pandas as pd

from src.web.single_etf_server import HTML, build_prediction_payload


def test_dashboard_html_has_predict_endpoint() -> None:
    assert "/api/predict" in HTML
    assert "ETF Quant Forecast" in HTML


def test_build_prediction_payload_shapes_result(tmp_path) -> None:
    summary = tmp_path / "summary.md"
    summary.write_text("# Summary", encoding="utf-8")
    result = {
        "prediction_row": pd.Series(
            {
                "predicted_30d_return": 0.01,
                "predicted_60d_return": 0.02,
                "predicted_7d_return": 0.005,
                "rank_in_pool": 1,
                "model_confidence": 0.5,
            }
        ),
        "trend_row": pd.Series(
            {
                "date": pd.Timestamp("2024-01-01"),
                "close": 1.23,
                "trend_label": "neutral",
                "risk_level": "LOW",
                "alerts": "",
            }
        ),
        "focused_result": {
            "latest": {"predicted_next_month_return": 0.03},
            "comparison": pd.DataFrame(
                {
                    "model_name": ["m"],
                    "feature_set": ["f"],
                    "n_tests": [10],
                    "direction_accuracy": [0.6],
                    "mae": [0.1],
                    "rmse": [0.2],
                    "correlation": [0.3],
                }
            ),
            "latest_model_forecasts": pd.DataFrame({"predicted_next_month_return": [0.03, 0.05]}),
        },
        "validation_decisions": pd.DataFrame({"horizon": [30], "validation_status": ["LOW_CONFIDENCE"]}),
        "horizon_summary": pd.DataFrame({"target": ["future_30d_return"], "n_tests": [10]}),
        "monthly_trend_series": [{"month": "2024-01", "actual": 100, "predicted": 101}],
        "summary_path": summary,
        "output_paths": {"prediction_csv": tmp_path / "prediction.csv"},
    }
    payload = build_prediction_payload(result, "515880")
    assert payload["etf_code"] == "515880"
    assert payload["forecasts"]["predicted_7d_return"] == 0.005
    assert payload["forecasts"]["focused_ensemble_next_month_return"] == 0.04
    assert payload["monthly_trend_series"]
    assert payload["report_markdown"] == "# Summary"


def test_build_prediction_payload_handles_insufficient_focused_history(tmp_path) -> None:
    summary = tmp_path / "summary.md"
    summary.write_text("# Short History", encoding="utf-8")
    result = {
        "prediction_row": pd.Series({"predicted_30d_return": -0.02, "predicted_60d_return": 0.1}),
        "trend_row": pd.Series({"date": pd.Timestamp("2024-01-01"), "close": 1.0, "risk_level": "MEDIUM"}),
        "focused_result": {
            "latest": {"predicted_next_month_return": float("nan")},
            "comparison": pd.DataFrame(),
            "latest_model_forecasts": pd.DataFrame(),
        },
        "validation_decisions": pd.DataFrame({"horizon": [30], "validation_status": ["LOW_CONFIDENCE"]}),
        "horizon_summary": pd.DataFrame(),
        "summary_path": summary,
        "output_paths": {"prediction_csv": tmp_path / "prediction.csv"},
    }
    payload = build_prediction_payload(result, "159530")
    assert payload["etf_code"] == "159530"
    assert payload["focused_model"]["model_name"] is None
    assert payload["forecasts"]["focused_next_month_return"] is None
