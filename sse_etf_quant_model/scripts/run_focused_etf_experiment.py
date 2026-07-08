from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader.price_loader import load_price_data
from src.experiments.focused_etf_experiment import run_focused_etf_experiment
from src.utils.config_loader import load_configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run focused month-ahead prediction experiments for one ETF.")
    parser.add_argument("--focus-etf", default="515880")
    parser.add_argument("--data-dir", default="data/raw_akshare")
    parser.add_argument("--min-train-months", type=int, default=30)
    parser.add_argument("--config", default="config/model_config.yaml")
    parser.add_argument("--etf-pool", default="config/etf_pool.yaml")
    parser.add_argument("--benchmark", default="config/benchmark.yaml")
    parser.add_argument("--feature-config", default="config/feature_config.yaml")
    parser.add_argument("--backtest-config", default="config/backtest_config.yaml")
    parser.add_argument("--data-config", default="config/data_config.yaml")
    parser.add_argument("--output-dir", default="reports/experiments")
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
        raise ValueError(f"No price data found in {args.data_dir}. Download data first.")
    result = run_focused_etf_experiment(
        price_df=price_df,
        feature_config=configs["feature"],
        benchmark_config=configs["benchmark"],
        etf_pool_config=configs["etf_pool"],
        focus_etf=args.focus_etf,
        min_train_months=args.min_train_months,
        output_dir=args.output_dir,
    )
    comparison = result["comparison"]
    latest = result["latest"]
    print("Selected model:")
    print(comparison.head(1).to_string(index=False))
    print(
        f"Latest forecast for {args.focus_etf}: "
        f"{latest['input_month']} -> {latest['target_month']} = "
        f"{latest['predicted_next_month_return']:.2%}"
    )
    print(f"Summary: {result['summary_path']}")


if __name__ == "__main__":
    main()

