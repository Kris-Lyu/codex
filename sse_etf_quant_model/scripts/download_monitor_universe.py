from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader.data_quality import build_data_quality_report, save_data_quality_report
from src.data_loader.provider_factory import create_data_provider
from src.utils.config_loader import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a broader ETF monitor universe history.")
    parser.add_argument("--universe", default="config/monitor_universe.yaml")
    parser.add_argument("--benchmark", default="config/benchmark.yaml")
    parser.add_argument("--data-config", default="config/data_config.yaml")
    parser.add_argument("--source", choices=["akshare", "mock", "local_file"], default="akshare")
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--adjust", default="")
    parser.add_argument("--output", default="data/monitor_universe/etf_daily_price.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    universe = load_yaml(args.universe)
    benchmark = load_yaml(args.benchmark)
    data_config = load_yaml(args.data_config)
    data_config["data_source"] = args.source
    data_config["start_date"] = args.start_date
    data_config["adjust"] = args.adjust
    provider = create_data_provider(universe, benchmark, data_config)
    prices = provider.load_daily_prices()
    fetch_errors = getattr(provider, "fetch_errors", [])
    if fetch_errors:
        err_path = Path("reports/monitor/monitor_universe_fetch_errors.txt")
        err_path.parent.mkdir(parents=True, exist_ok=True)
        err_path.write_text("\n".join(fetch_errors) + "\n", encoding="utf-8")
        print(f"Provider warnings saved: {err_path}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(out, index=False)
    quality = build_data_quality_report(prices)
    save_data_quality_report(
        quality,
        "reports/monitor/monitor_universe_data_quality.csv",
        "reports/monitor/monitor_universe_data_quality.md",
    )
    print(f"Saved monitor universe history: {out}")
    print(f"Rows: {len(prices)}")
    print(quality[["etf_code", "rows", "status", "issues"]].to_string(index=False))


if __name__ == "__main__":
    main()

