from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader.data_quality import build_data_quality_report, save_data_quality_report
from src.experiments.focused_etf_experiment import run_focused_etf_experiment
from src.experiments.horizon_walk_forward import (
    build_horizon_model_walk_forward_predictions,
    filter_selected_horizon_predictions,
    forecast_latest_selected_horizons,
    save_horizon_walk_forward_report,
    select_best_horizon_models,
    summarize_horizon_model_candidates,
    summarize_horizon_walk_forward,
)
from src.features.feature_pipeline import build_master_table
from src.models.predictor import predict_latest
from src.reports.historical_accuracy import build_historical_accuracy_report
from src.risk.risk_alerts import build_etf_trend_snapshot
from src.utils.config_loader import active_etf_codes


def _fmt_pct(value: Any) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.2%}"


def _fmt_num(value: Any, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.{digits}f}"


def _direction_label(value: Any) -> str:
    if value is None or pd.isna(value):
        return "未知"
    if float(value) > 0.01:
        return "偏强"
    if float(value) < -0.01:
        return "偏弱"
    return "中性"


def _risk_label(value: Any) -> str:
    mapping = {"LOW": "低", "MEDIUM": "中等", "HIGH": "高"}
    return mapping.get(str(value), str(value) if value is not None else "N/A")


def _trend_label(value: Any) -> str:
    mapping = {
        "strong_up": "强上涨",
        "up": "上涨",
        "neutral": "中性",
        "down": "下跌",
        "strong_down": "强下跌",
    }
    return mapping.get(str(value), str(value) if value is not None else "N/A")


def _forecast_lines(prediction_row: pd.Series, horizons: list[int]) -> str:
    lines = []
    for horizon in horizons:
        value = prediction_row.get(f"predicted_{horizon}d_return")
        lines.append(f"- {horizon} 个交易日预测：{_fmt_pct(value)}，方向：{_direction_label(value)}")
    return "\n".join(lines)


def _horizons_from_prediction(prediction_row: pd.Series) -> list[int]:
    horizons = []
    for col in prediction_row.index:
        if col.startswith("predicted_") and col.endswith("d_return"):
            raw = col.removeprefix("predicted_").removesuffix("d_return")
            if raw.isdigit():
                horizons.append(int(raw))
    return sorted(set(horizons)) or [7, 30, 60]


def ensure_focus_etf_in_pool(
    etf_pool_config: dict[str, Any],
    price_df: pd.DataFrame,
    focus_etf: str,
) -> dict[str, Any]:
    """Return an ETF pool config that contains the focus ETF without mutating user config."""
    code = str(focus_etf)
    codes_in_price = set(price_df["etf_code"].astype(str)) if "etf_code" in price_df.columns else set()
    if code not in codes_in_price:
        raise ValueError(f"ETF {code} is not available in the loaded price data.")

    updated = deepcopy(etf_pool_config)
    pool = list(updated.get("etf_pool", []))
    if code not in {str(item.get("code")) for item in pool}:
        row = price_df[price_df["etf_code"].astype(str) == code].sort_values("date").tail(1).iloc[0]
        pool.append(
            {
                "code": code,
                "name": str(row.get("etf_name", f"ETF {code}")),
                "exchange": str(row.get("exchange", "")),
                "industry": str(row.get("industry", "unknown")),
                "category": "focus",
                "is_active": True,
                "start_date": str(pd.to_datetime(price_df[price_df["etf_code"].astype(str) == code]["date"]).min().date()),
                "notes": "Added automatically by single ETF prediction pipeline.",
            }
        )
    else:
        for item in pool:
            if str(item.get("code")) == code:
                item["is_active"] = True
    updated["etf_pool"] = pool
    return updated


def _write_historical_accuracy(
    selected_predictions: pd.DataFrame,
    focus_etf: str,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    year_report, bucket_report, markdown = build_historical_accuracy_report(selected_predictions, focus_etf)
    year_path = output_dir / f"{focus_etf}_historical_accuracy_by_year.csv"
    bucket_path = output_dir / f"{focus_etf}_historical_accuracy_by_bucket.csv"
    md_path = output_dir / f"{focus_etf}_historical_accuracy_summary.md"
    year_report.to_csv(year_path, index=False)
    bucket_report.to_csv(bucket_path, index=False)
    md_path.write_text(markdown, encoding="utf-8")
    return year_report, bucket_report, md_path


def _write_insufficient_history_report(focus_etf: str, output_dir: Path, reason: str) -> Path:
    md_path = output_dir / f"{focus_etf}_historical_accuracy_summary.md"
    markdown = f"""# Historical Accuracy Check: {focus_etf}

Not enough historical samples were available to run the focused monthly validation.

Reason: {reason}

This usually happens for newer ETFs. The pipeline can still show cross-sectional forecasts, trend state, and risk alerts, but the focused next-month model should be treated as unavailable instead of forced.
"""
    md_path.write_text(markdown, encoding="utf-8")
    pd.DataFrame().to_csv(output_dir / f"{focus_etf}_historical_accuracy_by_year.csv", index=False)
    pd.DataFrame().to_csv(output_dir / f"{focus_etf}_historical_accuracy_by_bucket.csv", index=False)
    return md_path


def _empty_focused_result(focus_etf: str, output_dir: Path, reason: str) -> dict[str, Any]:
    summary_path = output_dir / f"{focus_etf}_experiment_summary.md"
    markdown = f"""# Focused ETF Experiment: {focus_etf}

Focused next-calendar-month modeling was skipped.

Reason: {reason}

The ETF may have too little completed monthly history for a reliable expanding-window validation. This is a research constraint, not a system failure.
"""
    summary_path.write_text(markdown, encoding="utf-8")
    return {
        "comparison": pd.DataFrame(),
        "selected_predictions": pd.DataFrame(),
        "latest": {
            "as_of_date": pd.NaT,
            "input_month": "N/A",
            "target_month": "N/A",
            "predicted_next_month_return": np.nan,
            "feature_importance": pd.DataFrame(),
        },
        "actionable_signal_summary": pd.DataFrame(),
        "actionable_signal_report": pd.DataFrame(),
        "latest_model_forecasts": pd.DataFrame(),
        "summary_path": summary_path,
        "error": reason,
    }


def _extract_focus_row(df: pd.DataFrame, focus_etf: str) -> pd.Series:
    rows = df[df["etf_code"].astype(str) == str(focus_etf)]
    if rows.empty:
        return pd.Series(dtype=object)
    return rows.iloc[0]


def build_validation_gated_decisions(
    prediction_row: pd.Series,
    horizon_summary: pd.DataFrame,
    horizons: tuple[int, ...] | list[int] | None = None,
    min_tests: int = 20,
    min_direction_accuracy: float = 0.55,
) -> pd.DataFrame:
    """Combine raw forecasts with walk-forward evidence before assigning confidence."""
    rows = []
    active_horizons = list(horizons) if horizons is not None else _horizons_from_prediction(prediction_row)
    for horizon in active_horizons:
        target = f"future_{horizon}d_return"
        summary_rows = horizon_summary[horizon_summary["target"] == target] if not horizon_summary.empty else pd.DataFrame()
        stats = summary_rows.iloc[0] if not summary_rows.empty else pd.Series(dtype=object)
        forecast = prediction_row.get(f"predicted_{horizon}d_return", np.nan)
        n_tests = int(stats.get("n_tests", 0)) if pd.notna(stats.get("n_tests", np.nan)) else 0
        direction_accuracy = float(stats.get("direction_accuracy", np.nan)) if pd.notna(stats.get("direction_accuracy", np.nan)) else np.nan
        is_validated = n_tests >= min_tests and pd.notna(direction_accuracy) and direction_accuracy >= min_direction_accuracy
        if pd.isna(forecast):
            raw_direction = "unknown"
        elif forecast > 0.01:
            raw_direction = "bullish"
        elif forecast < -0.01:
            raw_direction = "bearish"
        else:
            raw_direction = "neutral"
        rows.append(
            {
                "horizon": horizon,
                "raw_forecast": forecast,
                "raw_direction": raw_direction,
                "walk_forward_tests": n_tests,
                "walk_forward_direction_accuracy": direction_accuracy,
                "walk_forward_mae": stats.get("mae", np.nan),
                "walk_forward_correlation": stats.get("correlation", np.nan),
                "validation_status": "VALIDATED" if is_validated else "LOW_CONFIDENCE",
                "decision": raw_direction if is_validated else "research_only_no_standalone_edge",
            }
        )
    return pd.DataFrame(rows)


def build_monthly_trend_series(
    focused_result: dict[str, Any],
    price_df: pd.DataFrame,
    focus_etf: str,
    selected_horizon_predictions: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Build chart data for monthly actual trend versus out-of-sample predicted trend."""
    if selected_horizon_predictions is not None and not selected_horizon_predictions.empty:
        monthly = selected_horizon_predictions[
            selected_horizon_predictions["target"].astype(str) == "future_30d_return"
        ].copy()
        if monthly.empty:
            monthly = selected_horizon_predictions[
                selected_horizon_predictions["target"].astype(str) == "future_7d_return"
            ].copy()
        if not monthly.empty:
            monthly = monthly.sort_values("as_of_date").tail(24)
            return [
                {
                    "month": pd.to_datetime(row["as_of_date"]).to_period("M").strftime("%Y-%m"),
                    "actual": float(row["actual_return"] * 100) if pd.notna(row["actual_return"]) else None,
                    "predicted": float(row["predicted_return"] * 100) if pd.notna(row["predicted_return"]) else None,
                    "actual_return": float(row["actual_return"]) if pd.notna(row["actual_return"]) else None,
                    "predicted_return": float(row["predicted_return"]) if pd.notna(row["predicted_return"]) else None,
                    "is_future": False,
                }
                for _, row in monthly.iterrows()
            ]

    selected = focused_result.get("selected_predictions", pd.DataFrame())
    if selected is not None and not selected.empty:
        rows = selected.sort_values("target_month").copy()
        rows = rows.tail(24)
        chart = [
            {
                "month": str(row["target_month"]),
                "actual": float(row["actual_return"] * 100) if pd.notna(row["actual_return"]) else None,
                "predicted": float(row["predicted_return"] * 100) if pd.notna(row["predicted_return"]) else None,
                "actual_return": float(row["actual_return"]) if pd.notna(row["actual_return"]) else None,
                "predicted_return": float(row["predicted_return"]) if pd.notna(row["predicted_return"]) else None,
                "is_future": False,
            }
            for _, row in rows.iterrows()
        ]
        return chart

    prices = price_df[price_df["etf_code"].astype(str) == str(focus_etf)].copy()
    if prices.empty:
        return []
    prices["date"] = pd.to_datetime(prices["date"])
    prices["month"] = prices["date"].dt.to_period("M").astype(str)
    month_end = prices.sort_values("date").groupby("month", as_index=False).tail(1).tail(24)
    first_close = month_end["close"].iloc[0]
    return [
        {
            "month": str(row["month"]),
            "actual": float(row["close"] / first_close * 100),
            "predicted": None,
            "actual_return": None,
            "predicted_return": None,
            "is_future": False,
        }
        for _, row in month_end.iterrows()
    ]


def _build_summary_markdown(
    focus_etf: str,
    prediction_row: pd.Series,
    trend_row: pd.Series,
    focused_result: dict[str, Any],
    horizon_summary: pd.DataFrame,
    validation_decisions: pd.DataFrame,
    quality_report: pd.DataFrame,
    output_paths: dict[str, Path],
) -> str:
    comparison = focused_result.get("comparison", pd.DataFrame())
    best = comparison.iloc[0] if not comparison.empty else pd.Series(dtype=object)
    latest = focused_result["latest"]
    action_summary = focused_result["actionable_signal_summary"]
    action = action_summary.iloc[0] if not action_summary.empty else pd.Series(dtype=float)
    latest_forecasts = focused_result["latest_model_forecasts"]
    ensemble = latest_forecasts["predicted_next_month_return"].mean() if not latest_forecasts.empty else np.nan

    latest_close = trend_row.get("close", np.nan)
    latest_date = trend_row.get("date", prediction_row.get("date", "N/A"))
    alerts = trend_row.get("alerts", "")
    quality_status = quality_report["status"].value_counts().to_dict() if not quality_report.empty else {}
    horizons = _horizons_from_prediction(prediction_row)

    return f"""# ETF 量化预测报告：{focus_etf}

本报告由本地 ETF 量化研究管线生成，只代表模型研究结果，不构成投资建议，也不代表确定收益。

## 当前状态
- 数据日期：{latest_date}
- 最新收盘价：{_fmt_num(latest_close, 4)}
- 趋势状态：{_trend_label(trend_row.get('trend_label'))}
- 风险等级：{_risk_label(trend_row.get('risk_level'))}
- 风险预警：{alerts if str(alerts).strip() else '暂无'}
- 数据质量：{quality_status}

## 最新预测
{_forecast_lines(prediction_row, horizons)}
- 下个自然月专项预测：{_fmt_pct(latest.get('predicted_next_month_return'))}
- 下个自然月多模型平均：{_fmt_pct(ensemble)}
- 当前 ETF 池排名：{prediction_row.get('rank_in_pool', 'N/A')}
- 模型置信度：{_fmt_pct(prediction_row.get('model_confidence'))}

## 专项模型
- 模型：{best.get('model_name', 'N/A')}
- 特征组：{best.get('feature_set', 'N/A')}
- 历史测试次数：{int(best.get('n_tests', 0)) if pd.notna(best.get('n_tests', np.nan)) else 0}
- 方向准确率：{_fmt_pct(best.get('direction_accuracy'))}
- 平均绝对误差：{_fmt_pct(best.get('mae'))}
- RMSE：{_fmt_pct(best.get('rmse'))}
- 预测/实际相关性：{_fmt_num(best.get('correlation'), 3)}
- 专项模型状态：{'可用' if not comparison.empty else '历史不足'}

## 高置信信号纪律
- 目标准确率阈值：{_fmt_pct(action.get('target_accuracy'))}
- 历史可执行信号准确率：{_fmt_pct(action.get('actionable_accuracy'))}
- 可执行信号覆盖率：{_fmt_pct(action.get('coverage'))}
- 已测试可执行信号数：{int(action.get('actionable_signals', 0)) if pd.notna(action.get('actionable_signals', np.nan)) else 0}

## 7/30/60 交易日样本外验证
{horizon_summary.to_markdown(index=False) if not horizon_summary.empty else 'Not enough rows for 30/60 trading-day validation.'}

## 验证闸门结论
{validation_decisions.to_markdown(index=False) if not validation_decisions.empty else 'No validation-gated decision available.'}

## 输出文件
- 统一预测 CSV：{output_paths['prediction_csv']}
- 验证闸门 CSV：{output_paths['validation_decision_csv']}
- 专项实验报告：{focused_result['summary_path']}
- 历史准确性报告：{output_paths['historical_accuracy_md']}
- 7/30/60 验证报告：{output_paths['horizon_validation_md']}
- 数据质量报告：{output_paths['quality_md']}

## 使用规则
- 先看样本外验证，再看预测点位。
- 方向稳定和风险控制优先于激进涨幅。
- 80%+ 只能用于滚动校准后的少数高置信信号，不能包装成全覆盖准确率。
- 新特征必须改善 walk-forward 验证，或明显提升风险解释能力。
"""


def run_single_etf_prediction_pipeline(
    price_df: pd.DataFrame,
    configs: dict[str, dict[str, Any]],
    focus_etf: str,
    output_dir: str | Path = "reports/single_etf",
    min_train_months: int = 30,
) -> dict[str, Any]:
    """Run the full reusable single-ETF research pipeline."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    local_configs = deepcopy(configs)
    local_configs["etf_pool"] = ensure_focus_etf_in_pool(local_configs["etf_pool"], price_df, focus_etf)

    quality = build_data_quality_report(price_df)
    quality_csv, quality_md = save_data_quality_report(
        quality,
        output / f"{focus_etf}_data_quality.csv",
        output / f"{focus_etf}_data_quality.md",
    )

    master = build_master_table(
        price_df,
        local_configs["feature"],
        local_configs["benchmark"],
        local_configs["model"],
    )
    candidate_codes = active_etf_codes(local_configs["etf_pool"])
    if candidate_codes:
        master = master[master["etf_code"].astype(str).isin(candidate_codes)].copy()

    predictions = predict_latest(master.dropna(subset=["benchmark_code"]), local_configs["model"])
    prediction_row = _extract_focus_row(predictions, focus_etf)
    prediction_csv = output / f"{focus_etf}_unified_prediction.csv"

    benchmark_code = str(local_configs["benchmark"].get("benchmarks", {}).get("primary", ""))
    trend_snapshot = build_etf_trend_snapshot(price_df, benchmark_code=benchmark_code, alert_config={})
    trend_row = _extract_focus_row(trend_snapshot, focus_etf)
    trend_csv = output / f"{focus_etf}_trend_risk.csv"
    trend_snapshot.to_csv(trend_csv, index=False)

    try:
        focused_result = run_focused_etf_experiment(
            price_df=price_df,
            feature_config=local_configs["feature"],
            benchmark_config=local_configs["benchmark"],
            etf_pool_config=local_configs["etf_pool"],
            focus_etf=focus_etf,
            min_train_months=min_train_months,
            output_dir=output,
        )
        _, _, historical_md = _write_historical_accuracy(
            focused_result["selected_predictions"],
            focus_etf,
            output,
        )
    except Exception as exc:
        reason = str(exc)
        focused_result = _empty_focused_result(focus_etf, output, reason)
        historical_md = _write_insufficient_history_report(focus_etf, output, reason)

    horizons = tuple(local_configs["model"].get("prediction_horizons", [7, 30, 60]))
    horizon_predictions_all_models = build_horizon_model_walk_forward_predictions(
        master=master.dropna(subset=["benchmark_code"]),
        price_df=price_df,
        focus_etf=focus_etf,
        feature_list=local_configs["model"].get("feature_list", []),
        horizons=horizons,
        random_seed=int(local_configs["model"].get("random_seed", 42)),
    )
    candidate_summary = summarize_horizon_model_candidates(horizon_predictions_all_models)
    selected_horizon_models = select_best_horizon_models(candidate_summary)
    candidate_summary_csv = output / f"{focus_etf}_horizon_candidate_summary.csv"
    selected_horizon_models_csv = output / f"{focus_etf}_selected_horizon_models.csv"
    candidate_summary.to_csv(candidate_summary_csv, index=False)
    selected_horizon_models.to_csv(selected_horizon_models_csv, index=False)
    horizon_predictions = filter_selected_horizon_predictions(horizon_predictions_all_models, selected_horizon_models)
    latest_horizon_forecasts = forecast_latest_selected_horizons(
        master=master.dropna(subset=["benchmark_code"]),
        price_df=price_df,
        focus_etf=focus_etf,
        feature_list=local_configs["model"].get("feature_list", []),
        selected_models=selected_horizon_models,
        random_seed=int(local_configs["model"].get("random_seed", 42)),
    )
    if not latest_horizon_forecasts.empty:
        prediction_row = prediction_row.copy()
        for _, row in latest_horizon_forecasts.iterrows():
            horizon = int(row["horizon"])
            prediction_row[f"predicted_{horizon}d_return"] = float(row["predicted_return"])
            prediction_row[f"predicted_{horizon}d_excess_return"] = float(row["predicted_return"])
            predictions.loc[predictions["etf_code"].astype(str) == str(focus_etf), f"predicted_{horizon}d_return"] = float(
                row["predicted_return"]
            )
            predictions.loc[
                predictions["etf_code"].astype(str) == str(focus_etf), f"predicted_{horizon}d_excess_return"
            ] = float(row["predicted_return"])
    predictions.to_csv(prediction_csv, index=False)
    horizon_summary = summarize_horizon_walk_forward(horizon_predictions)
    _, horizon_summary_csv, horizon_md = save_horizon_walk_forward_report(
        horizon_predictions,
        horizon_summary,
        output / f"{focus_etf}_horizon_walk_forward_predictions.csv",
        output / f"{focus_etf}_horizon_walk_forward_summary.csv",
        output / f"{focus_etf}_horizon_walk_forward_summary.md",
    )
    validation_decisions = build_validation_gated_decisions(prediction_row, horizon_summary, horizons=horizons)
    validation_decision_csv = output / f"{focus_etf}_validation_gated_decision.csv"
    validation_decisions.to_csv(validation_decision_csv, index=False)
    monthly_trend_series = build_monthly_trend_series(focused_result, price_df, focus_etf, horizon_predictions)

    output_paths = {
        "prediction_csv": prediction_csv,
        "validation_decision_csv": validation_decision_csv,
        "historical_accuracy_md": historical_md,
        "horizon_validation_md": horizon_md,
        "horizon_validation_summary_csv": horizon_summary_csv,
        "horizon_candidate_summary_csv": candidate_summary_csv,
        "selected_horizon_models_csv": selected_horizon_models_csv,
        "quality_csv": quality_csv,
        "quality_md": quality_md,
        "trend_csv": trend_csv,
    }
    summary = _build_summary_markdown(
        focus_etf,
        prediction_row,
        trend_row,
        focused_result,
        horizon_summary,
        validation_decisions,
        quality,
        output_paths,
    )
    summary_path = output / f"{focus_etf}_single_etf_forecast_summary.md"
    summary_path.write_text(summary, encoding="utf-8")

    return {
        "master": master,
        "predictions": predictions,
        "prediction_row": prediction_row,
        "trend_snapshot": trend_snapshot,
        "trend_row": trend_row,
        "focused_result": focused_result,
        "horizon_predictions": horizon_predictions,
        "horizon_predictions_all_models": horizon_predictions_all_models,
        "horizon_candidate_summary": candidate_summary,
        "selected_horizon_models": selected_horizon_models,
        "latest_horizon_forecasts": latest_horizon_forecasts,
        "horizon_summary": horizon_summary,
        "validation_decisions": validation_decisions,
        "monthly_trend_series": monthly_trend_series,
        "quality_report": quality,
        "summary_path": summary_path,
        "output_paths": output_paths,
    }
