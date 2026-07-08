from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader.price_loader import load_price_data
from src.experiments.etf_prediction_pipeline import run_single_etf_prediction_pipeline
from src.utils.config_loader import load_configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the reusable single-ETF research forecast pipeline.")
    parser.add_argument("--etf", required=True, help="ETF code to forecast, for example 515880.")
    parser.add_argument("--data-dir", default="data/processed_split_adjusted")
    parser.add_argument("--output-dir", default="reports/single_etf")
    parser.add_argument("--min-train-months", type=int, default=30)
    parser.add_argument("--config", default="config/model_config.yaml")
    parser.add_argument("--etf-pool", default="config/etf_pool.yaml")
    parser.add_argument("--benchmark", default="config/benchmark.yaml")
    parser.add_argument("--feature-config", default="config/feature_config.yaml")
    parser.add_argument("--backtest-config", default="config/backtest_config.yaml")
    parser.add_argument("--data-config", default="config/data_config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = load_configs(
        args.config,
        args.etf_pool,
        args.benchmark,
        args.feature_config,
        args.backtest_config,
        args.data_config,
    )
    price_df = load_price_data(args.data_dir)
    if price_df.empty:
        raise ValueError(f"No price data found in {args.data_dir}.")

    result = run_single_etf_prediction_pipeline(
        price_df=price_df,
        configs=configs,
        focus_etf=args.etf,
        output_dir=args.output_dir,
        min_train_months=args.min_train_months,
    )
    row = result["prediction_row"]
    latest = result["focused_result"]["latest"]
    trend = result["trend_row"]
    print(f"ETF: {args.etf}")
    print(f"Summary: {result['summary_path']}")
    print(f"Latest close: {trend.get('close', 'N/A')}")
    print(f"Trend: {trend.get('trend_label', 'N/A')} | Risk: {trend.get('risk_level', 'N/A')}")
    print(f"30d forecast: {float(row.get('predicted_30d_return')):.2%}")
    print(f"60d forecast: {float(row.get('predicted_60d_return')):.2%}")
    print(f"Next-month focused forecast: {float(latest['predicted_next_month_return']):.2%}")
    print("Research output only, not investment advice.")


if __name__ == "__main__":
    main()
