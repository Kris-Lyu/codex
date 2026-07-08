from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader.data_quality import build_data_quality_report, save_data_quality_report
from src.data_loader.price_adjuster import adjust_detected_price_splits
from src.data_loader.price_loader import load_price_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adjust split-like ETF price jumps for research experiments.")
    parser.add_argument("--input-dir", default="data/raw_akshare")
    parser.add_argument("--output", default="data/processed/etf_daily_price_split_adjusted.csv")
    parser.add_argument("--log-output", default="reports/experiments/price_split_adjustments.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prices = load_price_data(args.input_dir)
    adjusted, log = adjust_detected_price_splits(prices)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    adjusted.to_csv(output, index=False)
    log_output = Path(args.log_output)
    log_output.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(log_output, index=False)
    quality = build_data_quality_report(adjusted)
    save_data_quality_report(
        quality,
        "reports/experiments/adjusted_data_quality_report.csv",
        "reports/experiments/adjusted_data_quality_summary.md",
    )
    print(f"Saved adjusted prices to {output}")
    print(f"Detected adjustments: {len(log)}")
    if not log.empty:
        print(log.to_string(index=False))


if __name__ == "__main__":
    main()

