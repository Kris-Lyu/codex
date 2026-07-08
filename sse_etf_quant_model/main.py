from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.backtest.backtest_engine import BacktestEngine
from src.backtest.performance import summarize_backtest
from src.data_loader.data_quality import build_data_quality_report, save_data_quality_report
from src.data_loader.price_loader import generate_mock_price_data
from src.data_loader.provider_factory import create_data_provider
from src.features.feature_pipeline import build_master_table
from src.models.model_trainer import train_tree_models
from src.models.predictor import predict_latest
from src.portfolio.allocation_rules import apply_industry_weight_limit
from src.portfolio.weighting import build_target_weights
from src.reports.chart_generator import save_nav_chart
from src.reports.report_generator import (
    save_backtest_report,
    save_model_evaluation_report,
    save_prediction_report,
    save_strategy_summary,
)
from src.reports.trend_report import save_trend_reports
from src.risk.liquidity_filter import apply_liquidity_and_risk_filters
from src.risk.risk_alerts import build_etf_trend_snapshot
from src.utils.config_loader import active_etf_codes, load_configs
from src.utils.logger import get_logger


LOGGER = get_logger("sse_etf_quant_model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SSE Tech ETF 30-60 Day Rotation Model")
    parser.add_argument("--config", default="config/model_config.yaml")
    parser.add_argument("--etf-pool", default="config/etf_pool.yaml")
    parser.add_argument("--benchmark", default="config/benchmark.yaml")
    parser.add_argument("--feature-config", default="config/feature_config.yaml")
    parser.add_argument("--backtest-config", default="config/backtest_config.yaml")
    parser.add_argument("--data-config", default="config/data_config.yaml")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--mode", choices=["train", "predict", "backtest", "report"], default="backtest")
    return parser.parse_args()


def build_data(configs: dict, data_dir: str = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    data_config = dict(configs.get("data", {}))
    data_config["raw_data_dir"] = data_dir or data_config.get("raw_data_dir", "data/raw")
    data_config["random_seed"] = int(configs["model"].get("random_seed", 42))
    provider = create_data_provider(configs["etf_pool"], configs["benchmark"], data_config)
    price_df = provider.load_daily_prices()
    if price_df.empty and data_config.get("fallback_to_mock", True):
        LOGGER.info("No local/provider data found. Falling back to deterministic mock data.")
        price_df = generate_mock_price_data(
            configs["etf_pool"],
            configs["benchmark"],
            start_date=data_config.get("start_date", "2020-01-01"),
            end_date=data_config.get("end_date"),
            seed=int(configs["model"].get("random_seed", 42)),
        )
    quality = build_data_quality_report(
        price_df,
        max_missing_ratio=float(data_config.get("max_missing_ratio", 0.2)),
        max_abs_daily_return=float(data_config.get("max_abs_daily_return", 0.2)),
    )
    save_data_quality_report(
        quality,
        data_config.get("quality_report_path", "reports/data_quality_report.csv"),
        data_config.get("quality_summary_path", "reports/data_quality_summary.md"),
    )
    master = build_master_table(price_df, configs["feature"], configs["benchmark"], configs["model"])
    candidate_codes = active_etf_codes(configs["etf_pool"])
    if candidate_codes:
        master = master[master["etf_code"].astype(str).isin(candidate_codes)].copy()
    Path("data/features").mkdir(parents=True, exist_ok=True)
    try:
        master.to_parquet("data/features/master_table.parquet", index=False)
    except ImportError:
        master.to_csv("data/features/master_table.csv", index=False)
    return price_df, master


def run_monitor(configs: dict, price_df: pd.DataFrame) -> pd.DataFrame:
    risk_config_path = Path("config/risk_alert_config.yaml")
    risk_config = {}
    if risk_config_path.exists():
        from src.utils.config_loader import load_yaml

        risk_config = load_yaml(risk_config_path)
    benchmark_code = str(configs["benchmark"].get("benchmarks", {}).get("primary", ""))
    snapshot = build_etf_trend_snapshot(price_df, benchmark_code=benchmark_code, alert_config=risk_config)
    save_trend_reports(snapshot, "reports/monitor/etf_trend_risk_report.csv", "reports/monitor/etf_trend_risk_report.md")
    return snapshot


def run_train(configs: dict, master: pd.DataFrame) -> None:
    models = train_tree_models(master.dropna(subset=["benchmark_code"]), configs["model"])
    save_model_evaluation_report(
        [{"model_name": name, "target": name, "train_period": "config", "test_period": "not_evaluated"} for name in models],
        "reports/model_evaluation/model_evaluation_report.csv",
    )
    LOGGER.info("Trained %s MVP tree models.", len(models))


def run_predict(configs: dict, master: pd.DataFrame) -> pd.DataFrame:
    predictions = predict_latest(master.dropna(subset=["benchmark_code"]), configs["model"])
    filtered = apply_liquidity_and_risk_filters(
        predictions,
        float(configs["backtest"].get("min_amount_avg_20d", 0)),
        float(configs["backtest"].get("max_volatility_60d", 1)),
        float(configs["backtest"].get("max_drawdown_60d", 1)),
        float(configs["backtest"].get("max_abs_premium_discount_rate", 1)),
    )
    weights = build_target_weights(
        filtered,
        int(configs["backtest"].get("top_n_etfs", 3)),
        configs["backtest"].get("weighting_method", "score_weighted"),
        float(configs["backtest"].get("max_single_etf_weight", 0.2)),
        float(configs["backtest"].get("max_total_equity_weight", 0.8)),
    )
    weights = apply_industry_weight_limit(weights, float(configs["backtest"].get("max_industry_weight", 0.5)))
    predictions = predictions.merge(weights[["etf_code", "target_weight"]], on="etf_code", how="left")
    predictions["target_weight"] = predictions["target_weight"].fillna(0.0)
    save_prediction_report(predictions, "reports/predictions/prediction_report.csv")
    LOGGER.info("Saved prediction report.")
    return predictions


def run_backtest(configs: dict, master: pd.DataFrame, price_df: pd.DataFrame) -> dict[str, float]:
    engine = BacktestEngine(configs["backtest"], configs["model"])
    result, weights = engine.run(master.dropna(subset=["benchmark_code"]), price_df)
    metrics = summarize_backtest(result)
    save_backtest_report(result, "reports/backtest/backtest_report.csv")
    weights.to_csv("reports/backtest/portfolio_weights.csv", index=False)
    save_nav_chart(result, "reports/backtest/nav_chart.png")
    LOGGER.info("Backtest metrics: %s", metrics)
    return metrics


def main() -> None:
    args = parse_args()
    configs = load_configs(args.config, args.etf_pool, args.benchmark, args.feature_config, args.backtest_config, args.data_config)
    price_df, master = build_data(configs, args.data_dir)
    metrics: dict[str, float] | None = None
    if args.mode == "train":
        run_train(configs, master)
    elif args.mode == "predict":
        run_predict(configs, master)
    elif args.mode == "backtest":
        metrics = run_backtest(configs, master, price_df)
    elif args.mode == "report":
        predictions = run_predict(configs, master)
        metrics = run_backtest(configs, master, price_df)
        run_monitor(configs, price_df)
        LOGGER.info("Generated report inputs with %s predictions.", len(predictions))
    save_strategy_summary("reports/strategy_summary.md", configs, metrics)
    LOGGER.info("Done. Outputs are research artifacts only, not investment advice.")


if __name__ == "__main__":
    main()
