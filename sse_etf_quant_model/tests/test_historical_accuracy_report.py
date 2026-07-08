from __future__ import annotations

import pandas as pd

from src.reports.historical_accuracy import build_historical_accuracy_report


def test_build_historical_accuracy_report() -> None:
    predictions = pd.DataFrame(
        {
            "input_month": ["2024-01", "2024-02", "2024-03", "2024-04"],
            "target_month": ["2024-02", "2024-03", "2024-04", "2024-05"],
            "predicted_return": [0.02, -0.01, 0.03, -0.02],
            "actual_return": [0.03, -0.04, 0.01, 0.02],
        }
    )
    year_report, bucket_report, markdown = build_historical_accuracy_report(predictions, "515880")
    assert not year_report.empty
    assert not bucket_report.empty
    assert "Historical Accuracy Check: 515880" in markdown
    assert "March Data Predicting April" in markdown
