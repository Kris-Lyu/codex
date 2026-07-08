from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reports.historical_accuracy import build_historical_accuracy_report

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate readable historical prediction accuracy diagnostics.")
    parser.add_argument("--predictions", required=True, help="Selected-model monthly prediction CSV.")
    parser.add_argument("--etf-code", default="515880")
    parser.add_argument("--output-dir", default="reports/experiments/split_adjusted")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = pd.read_csv(args.predictions)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    year_report, bucket_report, markdown = build_historical_accuracy_report(predictions, args.etf_code)
    prefix = args.etf_code
    year_report.to_csv(output_dir / f"{prefix}_historical_accuracy_by_year.csv", index=False)
    bucket_report.to_csv(output_dir / f"{prefix}_historical_accuracy_by_bucket.csv", index=False)
    (output_dir / f"{prefix}_historical_accuracy_summary.md").write_text(markdown, encoding="utf-8")
    print(output_dir / f"{prefix}_historical_accuracy_summary.md")


if __name__ == "__main__":
    main()
