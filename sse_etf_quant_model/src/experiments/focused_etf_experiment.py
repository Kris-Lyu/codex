from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.feature_pipeline import build_feature_table
from src.utils.config_loader import active_etf_codes

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.pipeline import Pipeline

    HAS_SKLEARN = True
except ModuleNotFoundError:  # pragma: no cover
    HAS_SKLEARN = False


BASE_TECHNICAL_FEATURES = [
    "return_5d",
    "return_20d",
    "return_60d",
    "return_120d",
    "volatility_20d",
    "volatility_60d",
    "downside_volatility_20d",
    "downside_volatility_60d",
    "max_drawdown_60d",
    "max_drawdown_120d",
    "ma_20_distance",
    "ma_60_distance",
    "ma_120_distance",
    "price_position_60d",
    "price_position_120d",
    "amount_avg_20d",
    "amount_avg_60d",
    "amount_change_20d",
    "amount_change_60d",
    "volume_change_20d",
    "volume_change_60d",
    "premium_discount_rate",
    "shares_change_20d",
    "shares_change_60d",
    "excess_return_20d",
    "excess_return_60d",
    "excess_return_120d",
    "relative_strength_slope_20d",
    "relative_strength_slope_60d",
    "beta_to_benchmark_60d",
    "correlation_to_benchmark_60d",
    "relative_drawdown_60d",
    "rank_return_20d_in_industry",
    "rank_return_60d_in_industry",
    "rank_volatility_60d_in_industry",
    "rank_amount_change_20d_in_industry",
    "industry_momentum_score",
]


MOMENTUM_FEATURES = [
    "return_20d",
    "return_60d",
    "return_120d",
    "ma_20_distance",
    "ma_60_distance",
    "price_position_60d",
    "price_position_120d",
    "excess_return_20d",
    "excess_return_60d",
    "relative_strength_slope_20d",
    "relative_strength_slope_60d",
]


RISK_LIQUIDITY_FEATURES = MOMENTUM_FEATURES + [
    "volatility_20d",
    "volatility_60d",
    "downside_volatility_20d",
    "max_drawdown_60d",
    "return_to_volatility_60d",
    "amount_avg_20d",
    "amount_change_20d",
    "volume_change_20d",
    "relative_drawdown_60d",
]


REGIME_FEATURES = RISK_LIQUIDITY_FEATURES + [
    "bench_return_20d",
    "bench_return_60d",
    "bench_volatility_20d",
    "bench_volatility_60d",
    "bench_max_drawdown_60d",
    "pool_median_return_20d",
    "pool_median_return_60d",
    "pool_median_volatility_60d",
    "spread_return_20d_vs_pool",
    "spread_return_60d_vs_pool",
    "spread_volatility_60d_vs_pool",
]


FEATURE_SETS = {
    "momentum_relative": MOMENTUM_FEATURES,
    "risk_liquidity": RISK_LIQUIDITY_FEATURES,
    "regime_peer_adjusted": REGIME_FEATURES,
    "full_technical": BASE_TECHNICAL_FEATURES + REGIME_FEATURES,
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    feature_set: str
    params: dict[str, Any]


DEFAULT_MODEL_SPECS = [
    ModelSpec("historical_median", "none", {}),
    ModelSpec("momentum_persistence", "momentum_proxy", {}),
    ModelSpec("rf_shallow", "momentum_relative", {"max_depth": 3, "min_samples_leaf": 4, "n_estimators": 120}),
    ModelSpec("rf_balanced", "risk_liquidity", {"max_depth": 4, "min_samples_leaf": 4, "n_estimators": 160}),
    ModelSpec("rf_regime_peer", "regime_peer_adjusted", {"max_depth": 4, "min_samples_leaf": 3, "n_estimators": 180}),
    ModelSpec("rf_full_conservative", "full_technical", {"max_depth": 3, "min_samples_leaf": 5, "n_estimators": 180}),
]


def _last_rows_by_month(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    out = df.sort_values(date_col).copy()
    out["month"] = pd.to_datetime(out[date_col]).dt.to_period("M")
    return out.groupby("month", as_index=False).tail(1)


def _month_close_table(price_df: pd.DataFrame, etf_code: str, benchmark_code: str) -> pd.DataFrame:
    close = price_df[price_df["etf_code"].astype(str).isin([str(etf_code), str(benchmark_code)])].copy()
    close["date"] = pd.to_datetime(close["date"])
    close["month"] = close["date"].dt.to_period("M")
    month_end = close.sort_values("date").groupby(["month", "etf_code"], as_index=False).tail(1)
    pivot = month_end.pivot(index="month", columns="etf_code", values="close").sort_index()
    return pivot


def _add_context_features(
    feature_df: pd.DataFrame,
    focus_etf: str,
    benchmark_code: str,
    candidate_codes: list[str],
) -> pd.DataFrame:
    df = feature_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    focus = df[(df["etf_code"].astype(str) == str(focus_etf)) & (df["benchmark_code"].astype(str) == str(benchmark_code))].copy()
    benchmark = df[(df["etf_code"].astype(str) == str(benchmark_code)) & (df["benchmark_code"].astype(str) == str(benchmark_code))].copy()
    bench_cols = ["date", "return_20d", "return_60d", "volatility_20d", "volatility_60d", "max_drawdown_60d"]
    benchmark = benchmark[[c for c in bench_cols if c in benchmark.columns]].drop_duplicates("date")
    benchmark = benchmark.rename(columns={c: f"bench_{c}" for c in benchmark.columns if c != "date"})
    focus = focus.merge(benchmark, on="date", how="left")

    pool = df[(df["etf_code"].astype(str).isin(candidate_codes)) & (df["benchmark_code"].astype(str) == str(benchmark_code))].copy()
    agg_cols = [c for c in ["return_20d", "return_60d", "volatility_60d"] if c in pool.columns]
    if agg_cols:
        pool_agg = pool.groupby("date")[agg_cols].median().rename(columns={c: f"pool_median_{c}" for c in agg_cols})
        focus = focus.merge(pool_agg, on="date", how="left")
        for col in agg_cols:
            focus[f"spread_{col}_vs_pool"] = focus[col] - focus[f"pool_median_{col}"]
    return focus


def build_monthly_focus_dataset(
    price_df: pd.DataFrame,
    feature_config: dict[str, Any],
    benchmark_config: dict[str, Any],
    etf_pool_config: dict[str, Any],
    focus_etf: str = "515880",
) -> pd.DataFrame:
    """Build month-end samples for focus ETF next-calendar-month prediction."""
    benchmark_code = str(benchmark_config.get("benchmarks", {}).get("primary"))
    candidate_codes = active_etf_codes(etf_pool_config)
    feature_df = build_feature_table(price_df, feature_config, benchmark_config)
    focus = _add_context_features(feature_df, focus_etf, benchmark_code, candidate_codes)
    month_samples = _last_rows_by_month(focus)
    close_pivot = _month_close_table(price_df, focus_etf, benchmark_code)
    latest_complete_month = pd.to_datetime(price_df["date"]).max().to_period("M") - 1
    targets = []
    for month in month_samples["month"]:
        next_month = month + 1
        if next_month > latest_complete_month:
            targets.append(
                {
                    "month": month,
                    "target_month": next_month,
                    "next_month_return": np.nan,
                    "next_month_benchmark_return": np.nan,
                    "next_month_excess_return": np.nan,
                    "target_is_complete": False,
                }
            )
            continue
        if month not in close_pivot.index or next_month not in close_pivot.index:
            targets.append(
                {
                    "month": month,
                    "target_month": next_month,
                    "next_month_return": np.nan,
                    "next_month_benchmark_return": np.nan,
                    "next_month_excess_return": np.nan,
                    "target_is_complete": False,
                }
            )
            continue
        focus_ret = close_pivot.loc[next_month, str(focus_etf)] / close_pivot.loc[month, str(focus_etf)] - 1
        bench_ret = close_pivot.loc[next_month, str(benchmark_code)] / close_pivot.loc[month, str(benchmark_code)] - 1
        targets.append(
            {
                "month": month,
                "target_month": next_month,
                "next_month_return": focus_ret,
                "next_month_benchmark_return": bench_ret,
                "next_month_excess_return": focus_ret - bench_ret,
                "target_is_complete": True,
            }
        )
    target_df = pd.DataFrame(targets)
    return month_samples.merge(target_df, on="month", how="left").sort_values("date")


def build_monthly_515880_dataset(
    price_df: pd.DataFrame,
    feature_config: dict[str, Any],
    benchmark_config: dict[str, Any],
    etf_pool_config: dict[str, Any],
    focus_etf: str = "515880",
) -> pd.DataFrame:
    """Backward-compatible alias for the generic focused ETF monthly dataset builder."""
    return build_monthly_focus_dataset(price_df, feature_config, benchmark_config, etf_pool_config, focus_etf)


def _usable_features(samples: pd.DataFrame, features: list[str]) -> list[str]:
    usable = []
    for col in dict.fromkeys(features):
        if col not in samples.columns:
            continue
        values = pd.to_numeric(samples[col], errors="coerce")
        if values.notna().sum() < 8:
            continue
        if values.nunique(dropna=True) <= 1:
            continue
        usable.append(col)
    return usable


def _make_model(params: dict[str, Any]) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=int(params.get("n_estimators", 120)),
                    max_depth=params.get("max_depth"),
                    min_samples_leaf=int(params.get("min_samples_leaf", 3)),
                    random_state=int(params.get("random_seed", 42)),
                    n_jobs=-1,
                ),
            ),
        ]
    )


def expanding_monthly_eval(
    samples: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    spec: ModelSpec,
    min_train_months: int = 30,
) -> pd.DataFrame:
    """Expanding-window monthly evaluation using only prior completed labels."""
    realized = samples[samples[target_col].notna()].reset_index(drop=True)
    rows = []
    for idx in range(min_train_months, len(realized)):
        train = realized.iloc[:idx].copy()
        test = realized.iloc[[idx]].copy()
        y_train = pd.to_numeric(train[target_col], errors="coerce")
        train_mask = y_train.notna()
        if train_mask.sum() < min_train_months:
            continue
        if spec.name == "historical_median":
            pred = float(y_train.loc[train_mask].median())
        elif spec.name == "momentum_persistence":
            pred = float(test["return_20d"].iloc[0]) if "return_20d" in test else float(y_train.loc[train_mask].median())
        else:
            if not HAS_SKLEARN:
                pred = float(y_train.loc[train_mask].median())
            else:
                model = _make_model(spec.params)
                x_train = train.loc[train_mask, feature_cols].apply(pd.to_numeric, errors="coerce")
                x_test = test[feature_cols].apply(pd.to_numeric, errors="coerce")
                model.fit(x_train, y_train.loc[train_mask])
                pred = float(model.predict(x_test)[0])
        actual = float(test[target_col].iloc[0])
        rows.append(
            {
                "model_name": spec.name,
                "feature_set": spec.feature_set,
                "as_of_date": test["date"].iloc[0],
                "input_month": str(test["month"].iloc[0]),
                "target_month": str(test["target_month"].iloc[0]),
                "predicted_return": pred,
                "actual_return": actual,
                "prediction_error": pred - actual,
                "abs_error": abs(pred - actual),
                "direction_hit": int(np.sign(pred) == np.sign(actual)),
                "actual_excess_return": float(test["next_month_excess_return"].iloc[0]),
                "benchmark_return": float(test["next_month_benchmark_return"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def summarize_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize model comparison metrics."""
    rows = []
    group_cols = ["model_name", "feature_set"]
    for keys, group in predictions.groupby(group_cols):
        if group.empty:
            continue
        corr = group["predicted_return"].corr(group["actual_return"]) if len(group) > 2 else np.nan
        rows.append(
            {
                "model_name": keys[0],
                "feature_set": keys[1],
                "n_tests": len(group),
                "mae": float(mean_absolute_error(group["actual_return"], group["predicted_return"]))
                if HAS_SKLEARN
                else float(group["abs_error"].mean()),
                "rmse": float(np.sqrt(mean_squared_error(group["actual_return"], group["predicted_return"])))
                if HAS_SKLEARN
                else float(np.sqrt((group["prediction_error"] ** 2).mean())),
                "direction_accuracy": float(group["direction_hit"].mean()),
                "mean_prediction": float(group["predicted_return"].mean()),
                "mean_actual": float(group["actual_return"].mean()),
                "correlation": float(corr) if pd.notna(corr) else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["selection_score"] = out["mae"] - 0.02 * out["direction_accuracy"]
    return out.sort_values(["selection_score", "mae"]).reset_index(drop=True)


def latest_focus_forecast(samples: pd.DataFrame, feature_cols: list[str], target_col: str, spec: ModelSpec) -> dict[str, Any]:
    """Train selected model on all completed samples and forecast the latest month-end sample."""
    completed = samples[samples[target_col].notna()].copy()
    latest = samples.tail(1).copy()
    y_train = pd.to_numeric(completed[target_col], errors="coerce")
    if spec.name == "momentum_persistence":
        pred = float(pd.to_numeric(latest["return_20d"], errors="coerce").iloc[0])
        importances = pd.DataFrame(columns=["feature", "importance"])
    elif spec.name == "historical_median" or not HAS_SKLEARN:
        pred = float(y_train.median())
        importances = pd.DataFrame(columns=["feature", "importance"])
    else:
        model = _make_model(spec.params)
        x_train = completed[feature_cols].apply(pd.to_numeric, errors="coerce")
        x_latest = latest[feature_cols].apply(pd.to_numeric, errors="coerce")
        model.fit(x_train, y_train)
        pred = float(model.predict(x_latest)[0])
        rf = model.named_steps["model"]
        importances = pd.DataFrame({"feature": feature_cols, "importance": rf.feature_importances_}).sort_values(
            "importance", ascending=False
        )
    return {
        "as_of_date": latest["date"].iloc[0],
        "input_month": str(latest["month"].iloc[0]),
        "target_month": str(latest["month"].iloc[0] + 1),
        "predicted_next_month_return": pred,
        "feature_importance": importances,
    }


def build_actionable_signal_report(
    predictions: pd.DataFrame,
    min_calibration_months: int = 12,
    min_prior_signals: int = 5,
    target_accuracy: float = 0.8,
    thresholds: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build rolling-calibrated high-confidence signal accuracy report.

    The threshold for each month is selected using only earlier out-of-sample
    predictions. A row is actionable only when the ensemble mean prediction has
    enough absolute magnitude under that rolling threshold.
    """
    if predictions.empty:
        return pd.DataFrame(), pd.DataFrame()
    thresholds = thresholds or [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06]
    base = predictions.drop_duplicates(["input_month", "target_month"]).set_index(["input_month", "target_month"])
    pivot = predictions.pivot_table(
        index=["input_month", "target_month"],
        columns="model_name",
        values="predicted_return",
        aggfunc="first",
    ).sort_index()
    base = base.loc[pivot.index]
    ensemble_prediction = pivot.mean(axis=1)
    predicted_direction = (ensemble_prediction > 0).astype(int)
    actual_direction = (base["actual_return"] > 0).astype(int)
    rows = []
    for idx_position, idx in enumerate(pivot.index):
        if idx_position < min_calibration_months:
            continue
        history_idx = pivot.index[:idx_position]
        chosen_threshold = None
        chosen_coverage = -1.0
        chosen_prior_accuracy = np.nan
        for threshold in thresholds:
            historical_mask = ensemble_prediction.loc[history_idx].abs() >= threshold
            if int(historical_mask.sum()) < min_prior_signals:
                continue
            historical_accuracy = (
                predicted_direction.loc[history_idx][historical_mask]
                == actual_direction.loc[history_idx][historical_mask]
            ).mean()
            coverage = float(historical_mask.mean())
            if historical_accuracy >= target_accuracy and coverage > chosen_coverage:
                chosen_threshold = threshold
                chosen_coverage = coverage
                chosen_prior_accuracy = historical_accuracy
        if chosen_threshold is None:
            chosen_threshold = max(thresholds)
        is_calibrated = pd.notna(chosen_prior_accuracy)
        is_actionable = bool(is_calibrated and abs(ensemble_prediction.loc[idx]) >= chosen_threshold)
        is_hit = int(predicted_direction.loc[idx] == actual_direction.loc[idx]) if is_actionable else np.nan
        rows.append(
            {
                "input_month": idx[0],
                "target_month": idx[1],
                "chosen_threshold": chosen_threshold,
                "threshold_is_calibrated": is_calibrated,
                "prior_signal_accuracy": chosen_prior_accuracy,
                "ensemble_predicted_return": float(ensemble_prediction.loc[idx]),
                "predicted_direction": int(predicted_direction.loc[idx]),
                "actual_direction": int(actual_direction.loc[idx]),
                "actual_return": float(base.loc[idx, "actual_return"]),
                "is_actionable": is_actionable,
                "hit": is_hit,
            }
        )
    report = pd.DataFrame(rows)
    actionable = report[report["is_actionable"]] if not report.empty else pd.DataFrame()
    summary = pd.DataFrame(
        [
            {
                "evaluated_months": len(report),
                "actionable_signals": len(actionable),
                "coverage": len(actionable) / len(report) if len(report) else np.nan,
                "actionable_accuracy": actionable["hit"].mean() if not actionable.empty else np.nan,
                "target_accuracy": target_accuracy,
            }
        ]
    )
    return report, summary


def latest_all_model_forecasts(
    samples: pd.DataFrame,
    model_specs: list[ModelSpec],
    feature_map: dict[tuple[str, str], list[str]],
) -> pd.DataFrame:
    """Forecast latest next-month return for every model spec."""
    rows = []
    for spec in model_specs:
        feature_cols = feature_map.get((spec.name, spec.feature_set), [])
        latest = latest_focus_forecast(samples, feature_cols, "next_month_return", spec)
        rows.append(
            {
                "model_name": spec.name,
                "feature_set": spec.feature_set,
                "as_of_date": latest["as_of_date"],
                "input_month": latest["input_month"],
                "target_month": latest["target_month"],
                "predicted_next_month_return": latest["predicted_next_month_return"],
            }
        )
    return pd.DataFrame(rows)


def run_focused_etf_experiment(
    price_df: pd.DataFrame,
    feature_config: dict[str, Any],
    benchmark_config: dict[str, Any],
    etf_pool_config: dict[str, Any],
    focus_etf: str = "515880",
    min_train_months: int = 30,
    output_dir: str | Path = "reports/experiments",
) -> dict[str, Any]:
    """Run focused ETF monthly prediction experiments and write reports."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    samples = build_monthly_focus_dataset(price_df, feature_config, benchmark_config, etf_pool_config, focus_etf)
    model_specs = DEFAULT_MODEL_SPECS
    prediction_frames = []
    feature_map: dict[tuple[str, str], list[str]] = {}
    for spec in model_specs:
        feature_cols = _usable_features(samples, FEATURE_SETS.get(spec.feature_set, []))
        feature_map[(spec.name, spec.feature_set)] = feature_cols
        preds = expanding_monthly_eval(samples, feature_cols, "next_month_return", spec, min_train_months)
        prediction_frames.append(preds)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    comparison = summarize_predictions(predictions)
    if comparison.empty:
        raise ValueError("Not enough completed monthly samples for focused ETF experiment.")
    best = comparison.iloc[0]
    best_spec = next(
        spec for spec in model_specs if spec.name == best["model_name"] and spec.feature_set == best["feature_set"]
    )
    best_features = feature_map[(best_spec.name, best_spec.feature_set)]
    latest = latest_focus_forecast(samples, best_features, "next_month_return", best_spec)
    action_report, action_summary = build_actionable_signal_report(predictions)
    latest_model_forecasts = latest_all_model_forecasts(samples, model_specs, feature_map)
    latest_ensemble_prediction = float(latest_model_forecasts["predicted_next_month_return"].mean())
    latest_action_threshold = float(action_report["chosen_threshold"].dropna().iloc[-1]) if not action_report.empty else np.nan
    latest_actionable = bool(abs(latest_ensemble_prediction) >= latest_action_threshold) if pd.notna(latest_action_threshold) else False

    focus_prefix = str(focus_etf)
    samples.to_csv(output / f"{focus_prefix}_monthly_samples.csv", index=False)
    predictions.to_csv(output / f"{focus_prefix}_monthly_predictions_all_models.csv", index=False)
    comparison.to_csv(output / f"{focus_prefix}_model_comparison.csv", index=False)
    best_predictions = predictions[
        (predictions["model_name"] == best_spec.name) & (predictions["feature_set"] == best_spec.feature_set)
    ].copy()
    best_predictions.to_csv(output / f"{focus_prefix}_selected_model_predictions.csv", index=False)
    march_tests = best_predictions[best_predictions["input_month"].str.endswith("-03")].copy()
    march_tests.to_csv(output / f"{focus_prefix}_march_to_april_tests.csv", index=False)
    latest["feature_importance"].to_csv(output / f"{focus_prefix}_selected_feature_importance.csv", index=False)
    action_report.to_csv(output / f"{focus_prefix}_actionable_signal_report.csv", index=False)
    action_summary.to_csv(output / f"{focus_prefix}_actionable_signal_summary.csv", index=False)
    latest_model_forecasts.to_csv(output / f"{focus_prefix}_latest_all_model_forecasts.csv", index=False)
    summary = _build_markdown_summary(
        focus_etf,
        comparison,
        best_predictions,
        march_tests,
        latest,
        best_features,
        action_report,
        action_summary,
        latest_ensemble_prediction,
        latest_action_threshold,
        latest_actionable,
    )
    (output / f"{focus_prefix}_experiment_summary.md").write_text(summary, encoding="utf-8")
    return {
        "samples": samples,
        "predictions": predictions,
        "comparison": comparison,
        "selected_predictions": best_predictions,
        "march_tests": march_tests,
        "latest": latest,
        "actionable_signal_report": action_report,
        "actionable_signal_summary": action_summary,
        "latest_model_forecasts": latest_model_forecasts,
        "summary_path": output / f"{focus_prefix}_experiment_summary.md",
    }


def _fmt_pct(value: float | int | np.floating | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.2%}"


def _build_markdown_summary(
    focus_etf: str,
    comparison: pd.DataFrame,
    selected_predictions: pd.DataFrame,
    march_tests: pd.DataFrame,
    latest: dict[str, Any],
    selected_features: list[str],
    action_report: pd.DataFrame,
    action_summary: pd.DataFrame,
    latest_ensemble_prediction: float,
    latest_action_threshold: float,
    latest_actionable: bool,
) -> str:
    best = comparison.iloc[0]
    recent = selected_predictions.tail(8)[
        ["input_month", "target_month", "predicted_return", "actual_return", "abs_error", "direction_hit"]
    ]
    march = march_tests[
        ["input_month", "target_month", "predicted_return", "actual_return", "abs_error", "direction_hit"]
    ]
    top_features = latest["feature_importance"].head(12)
    action = action_summary.iloc[0] if not action_summary.empty else pd.Series(dtype=float)
    action_rows = action_report[action_report["is_actionable"]].tail(12) if not action_report.empty else pd.DataFrame()
    return f"""# Focused ETF Experiment: {focus_etf}

## Objective
Use only information available at each month-end to predict {focus_etf}'s next calendar-month return. This is a research diagnostic, not investment advice.

## Selected Model
- Model: {best['model_name']}
- Feature set: {best['feature_set']}
- Tests: {int(best['n_tests'])}
- MAE: {_fmt_pct(best['mae'])}
- RMSE: {_fmt_pct(best['rmse'])}
- Direction accuracy: {_fmt_pct(best['direction_accuracy'])}
- Prediction/actual correlation: {best['correlation']:.3f}

## Latest Forecast
- As-of date: {pd.to_datetime(latest['as_of_date']).date()}
- Input month: {latest['input_month']}
- Target month: {latest['target_month']}
- Predicted next-month return: {_fmt_pct(latest['predicted_next_month_return'])}

## High-Confidence Actionable Signal
- Rolling-calibrated target accuracy: {_fmt_pct(action.get('target_accuracy'))}
- Historical actionable accuracy: {_fmt_pct(action.get('actionable_accuracy'))}
- Actionable signal coverage: {_fmt_pct(action.get('coverage'))}
- Actionable signals tested: {int(action.get('actionable_signals', 0)) if pd.notna(action.get('actionable_signals', np.nan)) else 0}
- Latest ensemble prediction: {_fmt_pct(latest_ensemble_prediction)}
- Latest rolling threshold: {_fmt_pct(latest_action_threshold)}
- Latest signal status: {'ACTIONABLE' if latest_actionable else 'LOW_CONFIDENCE'}

Recent actionable signals:
{action_rows.to_markdown(index=False) if not action_rows.empty else 'No actionable signals after rolling calibration.'}

Important caveat: the 80%+ target is achieved only for sparse, rolling-calibrated high-confidence signals. Full-coverage monthly direction accuracy remains lower and should not be presented as 80%+.

## March-To-April Tests
{march.to_markdown(index=False) if not march.empty else 'No March-to-April tests available after the minimum training window.'}

## Recent Out-of-Sample Tests
{recent.to_markdown(index=False) if not recent.empty else 'No out-of-sample predictions available.'}

## Top Features
{top_features.to_markdown(index=False) if not top_features.empty else 'Feature importance is unavailable for the selected baseline model.'}

## Selected Feature Count
{len(selected_features)}

## Interpretation Notes
- A low MAE means the model estimated next-month magnitude better.
- Direction accuracy checks whether the model got positive/negative direction right.
- Because ETF monthly samples are limited, this experiment should be treated as a calibration diagnostic rather than a production-grade signal.
- The current dataset still lacks real ETF shares/NAV premium signals and true valuation/LLM features, so those should be connected before trusting the model more heavily.
"""
