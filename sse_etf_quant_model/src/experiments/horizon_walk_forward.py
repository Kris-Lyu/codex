from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.model_trainer import numeric_feature_matrix
from src.models.tree_model import TreePredictionModel

try:
    from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    HAS_SKLEARN = True
except ModuleNotFoundError:  # pragma: no cover
    HAS_SKLEARN = False


@dataclass(frozen=True)
class HorizonModelSpec:
    name: str
    kind: str
    params: dict[str, Any]


DEFAULT_HORIZON_MODEL_SPECS = [
    HorizonModelSpec("historical_median", "median", {}),
    HorizonModelSpec("momentum_proxy", "momentum", {}),
    HorizonModelSpec("ridge_stable", "ridge", {"alpha": 10.0}),
    HorizonModelSpec("gbr_shallow", "gradient_boosting", {"n_estimators": 80, "max_depth": 2, "learning_rate": 0.03}),
    HorizonModelSpec("rf_conservative", "random_forest", {"n_estimators": 160, "max_depth": 4, "min_samples_leaf": 5}),
    HorizonModelSpec("extra_trees_conservative", "extra_trees", {"n_estimators": 160, "max_depth": 4, "min_samples_leaf": 5}),
]


def _month_end_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("date").copy()
    out["month"] = pd.to_datetime(out["date"]).dt.to_period("M")
    return out.groupby("month", as_index=False).tail(1).drop(columns=["month"])


def _proxy_feature_for_horizon(horizon: int) -> str:
    if horizon <= 10:
        return "return_5d"
    if horizon <= 45:
        return "return_20d"
    return "return_60d"


def _make_candidate_pipeline(spec: HorizonModelSpec, random_seed: int) -> Pipeline:
    if spec.kind == "ridge":
        estimator = Ridge(alpha=float(spec.params.get("alpha", 10.0)))
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("estimator", estimator),
            ]
        )
    if spec.kind == "gradient_boosting":
        estimator = GradientBoostingRegressor(
            n_estimators=int(spec.params.get("n_estimators", 80)),
            max_depth=int(spec.params.get("max_depth", 2)),
            learning_rate=float(spec.params.get("learning_rate", 0.03)),
            random_state=random_seed,
        )
    elif spec.kind == "extra_trees":
        estimator = ExtraTreesRegressor(
            n_estimators=int(spec.params.get("n_estimators", 160)),
            max_depth=spec.params.get("max_depth", 4),
            min_samples_leaf=int(spec.params.get("min_samples_leaf", 5)),
            random_state=random_seed,
            n_jobs=-1,
        )
    else:
        estimator = RandomForestRegressor(
            n_estimators=int(spec.params.get("n_estimators", 160)),
            max_depth=spec.params.get("max_depth", 4),
            min_samples_leaf=int(spec.params.get("min_samples_leaf", 5)),
            random_state=random_seed,
            n_jobs=-1,
        )
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("estimator", estimator)])


def _predict_candidate(
    spec: HorizonModelSpec,
    train: pd.DataFrame,
    test_row: pd.Series,
    feature_list: list[str],
    target: str,
    horizon: int,
    random_seed: int,
) -> float:
    y_train = pd.to_numeric(train[target], errors="coerce")
    train_mask = y_train.notna()
    fallback = float(y_train.loc[train_mask].median()) if train_mask.any() else 0.0
    if spec.kind == "median" or not train_mask.any():
        return fallback
    if spec.kind == "momentum":
        proxy_col = _proxy_feature_for_horizon(horizon)
        value = pd.to_numeric(pd.Series([test_row.get(proxy_col)]), errors="coerce").iloc[0]
        return float(value) if pd.notna(value) else fallback
    if not HAS_SKLEARN:
        return fallback
    model = _make_candidate_pipeline(spec, random_seed)
    x_train = numeric_feature_matrix(train.loc[train_mask], feature_list)
    x_test = numeric_feature_matrix(pd.DataFrame([test_row]), feature_list)
    model.fit(x_train, y_train.loc[train_mask])
    return float(model.predict(x_test)[0])


def build_horizon_walk_forward_predictions(
    master: pd.DataFrame,
    price_df: pd.DataFrame,
    focus_etf: str,
    feature_list: list[str],
    horizons: tuple[int, ...] = (30, 60),
    min_train_rows: int = 350,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Evaluate trading-day horizon predictions with a label-availability gap.

    For a test date T and horizon H, training rows are cut off at T-H trading
    days. This avoids training on labels that would not have been known at T.
    """
    if master.empty or price_df.empty:
        return pd.DataFrame()

    df = master.copy()
    df["date"] = pd.to_datetime(df["date"])
    prices = price_df.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    trading_dates = sorted(prices["date"].drop_duplicates())
    date_to_pos = {date: idx for idx, date in enumerate(trading_dates)}

    focus_rows = df[df["etf_code"].astype(str) == str(focus_etf)].copy()
    if focus_rows.empty:
        return pd.DataFrame()
    test_rows = _month_end_rows(focus_rows)

    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        targets = [
            f"future_{horizon}d_return",
            f"future_{horizon}d_excess_return_vs_benchmark",
        ]
        for target in targets:
            if target not in df.columns:
                continue
            realized_tests = test_rows[test_rows[target].notna()].copy()
            for _, test_row in realized_tests.iterrows():
                test_date = test_row["date"]
                test_pos = date_to_pos.get(test_date)
                if test_pos is None or test_pos < horizon:
                    continue
                train_cutoff = trading_dates[test_pos - horizon]
                train = df[(df["date"] <= train_cutoff) & df[target].notna()].copy()
                if len(train) < min_train_rows:
                    continue

                model = TreePredictionModel("regression", random_seed=random_seed, n_estimators=200)
                x_train = numeric_feature_matrix(train, feature_list)
                x_test = numeric_feature_matrix(pd.DataFrame([test_row]), feature_list)
                model.fit(x_train, train[target])
                predicted = float(model.predict(x_test)[0])
                actual = float(test_row[target])
                target_end = trading_dates[test_pos + horizon] if test_pos + horizon < len(trading_dates) else pd.NaT
                rows.append(
                    {
                        "etf_code": str(focus_etf),
                        "target": target,
                        "horizon": horizon,
                        "as_of_date": test_date,
                        "train_cutoff": train_cutoff,
                        "target_end_approx": target_end,
                        "predicted_return": predicted,
                        "actual_return": actual,
                        "prediction_error": predicted - actual,
                        "abs_error": abs(predicted - actual),
                        "direction_hit": int(np.sign(predicted) == np.sign(actual)),
                    }
                )
    return pd.DataFrame(rows).sort_values(["target", "as_of_date"]).reset_index(drop=True)


def build_horizon_model_walk_forward_predictions(
    master: pd.DataFrame,
    price_df: pd.DataFrame,
    focus_etf: str,
    feature_list: list[str],
    horizons: tuple[int, ...] = (7, 30, 60),
    model_specs: list[HorizonModelSpec] | None = None,
    min_train_rows: int = 350,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Evaluate multiple candidate models for each horizon using walk-forward validation."""
    if master.empty or price_df.empty:
        return pd.DataFrame()
    specs = model_specs or DEFAULT_HORIZON_MODEL_SPECS
    df = master.copy()
    df["date"] = pd.to_datetime(df["date"])
    prices = price_df.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    trading_dates = sorted(prices["date"].drop_duplicates())
    date_to_pos = {date: idx for idx, date in enumerate(trading_dates)}
    focus_rows = df[df["etf_code"].astype(str) == str(focus_etf)].copy()
    if focus_rows.empty:
        return pd.DataFrame()
    test_rows = _month_end_rows(focus_rows)
    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        target = f"future_{horizon}d_return"
        if target not in df.columns:
            continue
        realized_tests = test_rows[test_rows[target].notna()].copy()
        for _, test_row in realized_tests.iterrows():
            test_date = test_row["date"]
            test_pos = date_to_pos.get(test_date)
            if test_pos is None or test_pos < horizon:
                continue
            train_cutoff = trading_dates[test_pos - horizon]
            train = df[(df["date"] <= train_cutoff) & df[target].notna()].copy()
            if len(train) < min_train_rows:
                continue
            target_end = trading_dates[test_pos + horizon] if test_pos + horizon < len(trading_dates) else pd.NaT
            actual = float(test_row[target])
            for spec in specs:
                predicted = _predict_candidate(spec, train, test_row, feature_list, target, horizon, random_seed)
                rows.append(
                    {
                        "etf_code": str(focus_etf),
                        "target": target,
                        "horizon": horizon,
                        "model_name": spec.name,
                        "as_of_date": test_date,
                        "train_cutoff": train_cutoff,
                        "target_end_approx": target_end,
                        "predicted_return": predicted,
                        "actual_return": actual,
                        "prediction_error": predicted - actual,
                        "abs_error": abs(predicted - actual),
                        "direction_hit": int(np.sign(predicted) == np.sign(actual)),
                    }
                )
    return pd.DataFrame(rows).sort_values(["horizon", "model_name", "as_of_date"]).reset_index(drop=True)


def summarize_horizon_walk_forward(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize horizon walk-forward prediction accuracy."""
    if predictions.empty:
        return pd.DataFrame()
    rows = []
    for keys, group in predictions.groupby(["target", "horizon"]):
        corr = group["predicted_return"].corr(group["actual_return"]) if len(group) > 2 else np.nan
        rows.append(
            {
                "target": keys[0],
                "horizon": int(keys[1]),
                "n_tests": int(len(group)),
                "direction_accuracy": float(group["direction_hit"].mean()),
                "mae": float(group["abs_error"].mean()),
                "rmse": float(np.sqrt((group["prediction_error"] ** 2).mean())),
                "correlation": float(corr) if pd.notna(corr) else np.nan,
                "mean_prediction": float(group["predicted_return"].mean()),
                "mean_actual": float(group["actual_return"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["horizon", "target"]).reset_index(drop=True)


def summarize_horizon_model_candidates(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize candidate model validation metrics by horizon."""
    if predictions.empty:
        return pd.DataFrame()
    rows = []
    for keys, group in predictions.groupby(["target", "horizon", "model_name"]):
        corr = group["predicted_return"].corr(group["actual_return"]) if len(group) > 2 else np.nan
        direction_accuracy = float(group["direction_hit"].mean())
        mae = float(group["abs_error"].mean())
        positive_corr = max(float(corr), 0.0) if pd.notna(corr) else 0.0
        validation_score = mae - 0.04 * direction_accuracy - 0.02 * positive_corr
        rows.append(
            {
                "target": keys[0],
                "horizon": int(keys[1]),
                "model_name": keys[2],
                "n_tests": int(len(group)),
                "direction_accuracy": direction_accuracy,
                "mae": mae,
                "rmse": float(np.sqrt((group["prediction_error"] ** 2).mean())),
                "correlation": float(corr) if pd.notna(corr) else np.nan,
                "mean_prediction": float(group["predicted_return"].mean()),
                "mean_actual": float(group["actual_return"].mean()),
                "validation_score": validation_score,
            }
        )
    return pd.DataFrame(rows).sort_values(["horizon", "validation_score", "mae"]).reset_index(drop=True)


def select_best_horizon_models(candidate_summary: pd.DataFrame, min_tests: int = 12) -> pd.DataFrame:
    """Select one candidate model per horizon from sample-out validation metrics."""
    if candidate_summary.empty:
        return pd.DataFrame()
    rows = []
    for horizon, group in candidate_summary.groupby("horizon"):
        valid = group[group["n_tests"] >= min_tests].copy()
        pool = valid if not valid.empty else group.copy()
        rows.append(pool.sort_values(["validation_score", "mae"], ascending=True).iloc[0])
    return pd.DataFrame(rows).sort_values("horizon").reset_index(drop=True)


def filter_selected_horizon_predictions(
    predictions: pd.DataFrame,
    selected_models: pd.DataFrame,
) -> pd.DataFrame:
    """Keep only validation rows for the selected model of each horizon."""
    if predictions.empty or selected_models.empty:
        return pd.DataFrame()
    keys = selected_models[["horizon", "target", "model_name"]].copy()
    return predictions.merge(keys, on=["horizon", "target", "model_name"], how="inner")


def forecast_latest_selected_horizons(
    master: pd.DataFrame,
    price_df: pd.DataFrame,
    focus_etf: str,
    feature_list: list[str],
    selected_models: pd.DataFrame,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Forecast latest row using the selected candidate model for each horizon."""
    if master.empty or price_df.empty or selected_models.empty:
        return pd.DataFrame()
    df = master.copy()
    df["date"] = pd.to_datetime(df["date"])
    prices = price_df.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    trading_dates = sorted(prices["date"].drop_duplicates())
    date_to_pos = {date: idx for idx, date in enumerate(trading_dates)}
    focus_rows = df[df["etf_code"].astype(str) == str(focus_etf)].sort_values("date")
    if focus_rows.empty:
        return pd.DataFrame()
    latest = focus_rows.iloc[-1]
    latest_date = latest["date"]
    latest_pos = date_to_pos.get(latest_date)
    if latest_pos is None:
        return pd.DataFrame()
    spec_map = {spec.name: spec for spec in DEFAULT_HORIZON_MODEL_SPECS}
    rows = []
    for _, selected in selected_models.iterrows():
        horizon = int(selected["horizon"])
        target = str(selected["target"])
        if latest_pos < horizon:
            continue
        train_cutoff = trading_dates[latest_pos - horizon]
        train = df[(df["date"] <= train_cutoff) & df[target].notna()].copy()
        if train.empty:
            continue
        spec = spec_map.get(str(selected["model_name"]), DEFAULT_HORIZON_MODEL_SPECS[0])
        predicted = _predict_candidate(spec, train, latest, feature_list, target, horizon, random_seed)
        rows.append(
            {
                "horizon": horizon,
                "target": target,
                "model_name": spec.name,
                "as_of_date": latest_date,
                "train_cutoff": train_cutoff,
                "predicted_return": predicted,
            }
        )
    return pd.DataFrame(rows).sort_values("horizon").reset_index(drop=True)


def save_horizon_walk_forward_report(
    predictions: pd.DataFrame,
    summary: pd.DataFrame,
    csv_path: str | Path,
    summary_csv_path: str | Path,
    markdown_path: str | Path,
) -> tuple[Path, Path, Path]:
    """Save detailed and summarized trading-day horizon validation reports."""
    csv_out = Path(csv_path)
    summary_out = Path(summary_csv_path)
    md_out = Path(markdown_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(csv_out, index=False)
    summary.to_csv(summary_out, index=False)

    recent = predictions.tail(12) if not predictions.empty else pd.DataFrame()
    markdown = f"""# 7/30/60 Trading-Day Walk-Forward Check

This validation uses only labels that would have been known on each historical prediction date. It is designed to reduce look-ahead bias.

## Summary
{summary.to_markdown(index=False) if not summary.empty else 'No validation rows were generated.'}

## Recent Tests
{recent.to_markdown(index=False) if not recent.empty else 'No recent validation rows.'}

## Interpretation
- This report checks whether the model's trading-day direction and magnitude were historically useful.
- Low sample counts should be treated as weak evidence.
- High historical accuracy is not a guarantee of future returns.
"""
    md_out.write_text(markdown, encoding="utf-8")
    return csv_out, summary_out, md_out
