from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader.data_quality import build_data_quality_report, save_data_quality_report
from src.data_loader.provider_factory import create_data_provider
from src.utils.config_loader import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download or load ETF daily price data through a configured provider.")
    parser.add_argument("--etf-pool", default="config/etf_pool.yaml")
    parser.add_argument("--benchmark", default="config/benchmark.yaml")
    parser.add_argument("--data-config", default="config/data_config.yaml")
    parser.add_argument("--source", choices=["local_file", "akshare", "mock"], default=None)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--adjust", default=None)
    parser.add_argument("--output", default="data/raw/etf_daily_price.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    etf_pool = load_yaml(args.etf_pool)
    benchmark = load_yaml(args.benchmark)
    data_config = load_yaml(args.data_config)
    if args.source:
        data_config["data_source"] = args.source
    if args.start_date:
        data_config["start_date"] = args.start_date
    if args.end_date:
        data_config["end_date"] = args.end_date
    if args.adjust is not None:
        data_config["adjust"] = args.adjust
    provider = create_data_provider(etf_pool, benchmark, data_config)
    prices = provider.load_daily_prices()
    fetch_errors = getattr(provider, "fetch_errors", [])
    if fetch_errors:
        print("Provider warnings:")
        for item in fetch_errors:
            print(f"- {item}")
        error_path = Path(data_config.get("fetch_error_path", "reports/data_fetch_errors.txt"))
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text("\n".join(fetch_errors) + "\n", encoding="utf-8")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if prices.empty and output.exists():
        print(f"No rows fetched. Existing output preserved: {output}")
        return
    if output.suffix == ".parquet":
        try:
            prices.to_parquet(output, index=False)
        except ImportError:
            fallback = output.with_suffix(".csv")
            prices.to_csv(fallback, index=False)
            output = fallback
    else:
        prices.to_csv(output, index=False)
    report = build_data_quality_report(
        prices,
        max_missing_ratio=float(data_config.get("max_missing_ratio", 0.2)),
        max_abs_daily_return=float(data_config.get("max_abs_daily_return", 0.2)),
    )
    save_data_quality_report(
        report,
        data_config.get("quality_report_path", "reports/data_quality_report.csv"),
        data_config.get("quality_summary_path", "reports/data_quality_summary.md"),
    )
    print(f"Saved {len(prices)} rows to {output}")
    print(f"Data quality status: {report['status'].value_counts().to_dict() if not report.empty else {}}")


if __name__ == "__main__":
    main()
