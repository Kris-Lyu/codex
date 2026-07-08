from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader.data_quality import build_data_quality_report, save_data_quality_report
from src.data_loader.price_adjuster import adjust_detected_price_splits
from src.data_loader.provider_factory import create_data_provider
from src.data_loader.spot_overlay import apply_spot_snapshot_to_prices, fetch_etf_spot_snapshot
from src.utils.config_loader import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Safely update ETF history from AkShare/Eastmoney and rebuild adjusted data.")
    parser.add_argument("--etf-pool", default="config/etf_pool.yaml")
    parser.add_argument("--benchmark", default="config/benchmark.yaml")
    parser.add_argument("--data-config", default="config/data_config.yaml")
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--raw-output", default="data/raw_akshare/etf_daily_price.csv")
    parser.add_argument("--adjusted-output", default="data/processed/etf_daily_price_split_adjusted.csv")
    parser.add_argument("--model-data-output", default="data/processed_split_adjusted/etf_daily_price.csv")
    parser.add_argument("--min-rows", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    etf_pool = load_yaml(args.etf_pool)
    benchmark = load_yaml(args.benchmark)
    data_config = load_yaml(args.data_config)
    data_config["data_source"] = "akshare"
    data_config["start_date"] = args.start_date

    provider = create_data_provider(etf_pool, benchmark, data_config)
    prices = provider.load_daily_prices()
    fetch_errors = getattr(provider, "fetch_errors", [])
    if fetch_errors:
        error_path = Path("reports/data_fetch_errors.txt")
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text("\n".join(fetch_errors) + "\n", encoding="utf-8")
        print("Provider warnings:")
        for item in fetch_errors:
            print(f"- {item}")

    if len(prices) < args.min_rows:
        print(f"Update aborted: fetched only {len(prices)} rows, below min_rows={args.min_rows}. Existing data was preserved.")
        raise SystemExit(2)

    try:
        spot = fetch_etf_spot_snapshot()
        prices, overlay_report = apply_spot_snapshot_to_prices(prices, spot)
        if not overlay_report.empty:
            overlay_report.to_csv("reports/experiments/daily_update_spot_overlay.csv", index=False)
            print("Applied Eastmoney spot overlay:")
            print(overlay_report.to_string(index=False))
    except Exception as exc:
        print(f"Spot overlay skipped: {type(exc).__name__}: {exc}")

    raw_output = Path(args.raw_output)
    raw_output.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(raw_output, index=False)

    adjusted, split_log = adjust_detected_price_splits(prices)
    adjusted_output = Path(args.adjusted_output)
    adjusted_output.parent.mkdir(parents=True, exist_ok=True)
    adjusted.to_csv(adjusted_output, index=False)

    model_output = Path(args.model_data_output)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(adjusted_output, model_output)

    quality = build_data_quality_report(adjusted)
    save_data_quality_report(
        quality,
        "reports/experiments/daily_update_data_quality.csv",
        "reports/experiments/daily_update_data_quality.md",
    )
    split_log.to_csv("reports/experiments/daily_update_split_adjustments.csv", index=False)
    print(f"Updated raw data: {raw_output} ({len(prices)} rows)")
    print(f"Updated adjusted model data: {model_output} ({len(adjusted)} rows)")
    print(f"Data quality status: {quality['status'].value_counts().to_dict() if not quality.empty else {}}")


if __name__ == "__main__":
    main()
