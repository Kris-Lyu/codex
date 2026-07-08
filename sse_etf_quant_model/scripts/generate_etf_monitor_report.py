from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader.price_loader import load_price_data
from src.reports.trend_report import save_trend_reports
from src.risk.risk_alerts import build_etf_trend_snapshot
from src.utils.config_loader import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ETF 5d/30d/60d trend and risk alert report.")
    parser.add_argument("--data-dir", default="data/processed_split_adjusted")
    parser.add_argument("--benchmark", default="config/benchmark.yaml")
    parser.add_argument("--risk-config", default="config/risk_alert_config.yaml")
    parser.add_argument("--csv-output", default="reports/monitor/etf_trend_risk_report.csv")
    parser.add_argument("--md-output", default="reports/monitor/etf_trend_risk_report.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prices = load_price_data(args.data_dir)
    if prices.empty:
        raise ValueError(f"No price data found in {args.data_dir}")
    benchmark_config = load_yaml(args.benchmark)
    risk_config = load_yaml(args.risk_config)
    benchmark_code = str(benchmark_config.get("benchmarks", {}).get("primary", ""))
    snapshot = build_etf_trend_snapshot(prices, benchmark_code=benchmark_code, alert_config=risk_config)
    csv_path, md_path = save_trend_reports(snapshot, args.csv_output, args.md_output)
    print(f"Saved trend/risk CSV: {csv_path}")
    print(f"Saved trend/risk Markdown: {md_path}")
    print(snapshot[["etf_code", "return_5d", "return_30d", "return_60d", "trend_label", "risk_level", "alerts"]].to_string(index=False))


if __name__ == "__main__":
    main()

