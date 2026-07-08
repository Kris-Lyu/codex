from __future__ import annotations

import json
import os
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from src.data_loader.data_cleaner import clean_price_data
from src.data_loader.price_adjuster import adjust_detected_price_splits
from src.data_loader.price_loader import load_price_data
from src.data_loader.spot_overlay import apply_spot_snapshot_to_prices, fetch_etf_spot_snapshot
from src.experiments.etf_prediction_pipeline import build_monthly_trend_series, run_single_etf_prediction_pipeline
from src.utils.config_loader import active_etf_codes, benchmark_codes, load_configs


DEFAULT_DATA_DIR = "data/processed_split_adjusted"
DEFAULT_OUTPUT_DIR = "reports/single_etf"
DEFAULT_FETCH_START_DATE = "2020-01-01"
JOB_TTL_SECONDS = 3600

JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()

AKSHARE_ETF_COLUMN_MAP = {
    "日期": "date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
}


def _json_default(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if pd.isna(value):
            return None
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if pd.isna(value) if not isinstance(value, (list, tuple, dict, str, bytes)) else False:
        return None
    return str(value)


def _sanitize_json(value: Any) -> Any:
    """Recursively convert pandas/numpy missing values into strict JSON nulls."""
    if isinstance(value, dict):
        return {str(key): _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, (pd.Timestamp, Path, np.integer, np.floating)):
        return _json_default(value)
    if isinstance(value, float) and pd.isna(value):
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _series_to_dict(series: pd.Series) -> dict[str, Any]:
    if series is None or series.empty:
        return {}
    return {str(key): _json_default(value) for key, value in series.to_dict().items()}


def _dataframe_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _format_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _infer_exchange(code: str) -> str:
    """Infer an ETF exchange from the common China ETF code prefix."""
    normalized = str(code)
    if normalized.startswith("5"):
        return "SSE"
    if normalized.startswith("1"):
        return "SZSE"
    return "UNKNOWN"


def _fetch_akshare_histories(codes: list[str], start_date: str) -> tuple[pd.DataFrame, list[str]]:
    """Fetch ETF histories for missing codes using AkShare/Eastmoney."""
    if not codes:
        return pd.DataFrame(), []
    try:
        import akshare as ak  # type: ignore
    except ModuleNotFoundError:
        return pd.DataFrame(), ["AkShare is not installed. Install akshare to fetch ETF codes not present locally."]

    end = pd.Timestamp.today().strftime("%Y%m%d")
    start = start_date.replace("-", "")
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    for code in codes:
        try:
            raw = ak.fund_etf_hist_em(symbol=str(code), period="daily", start_date=start, end_date=end, adjust="")
        except Exception as exc:
            errors.append(f"{code}: {type(exc).__name__}: {exc}")
            continue
        if raw.empty:
            errors.append(f"{code}: empty response")
            continue
        frame = raw.rename(columns=AKSHARE_ETF_COLUMN_MAP)
        frame["etf_code"] = str(code)
        frame["etf_name"] = f"ETF {code}"
        frame["exchange"] = _infer_exchange(str(code))
        frame["industry"] = "unknown"
        frame["nav"] = frame.get("nav", frame["close"])
        frame["premium_discount_rate"] = frame.get("premium_discount_rate", 0.0)
        frame["shares_outstanding"] = frame.get("shares_outstanding", 0.0)
        frames.append(frame)
    if not frames:
        return pd.DataFrame(), errors
    return clean_price_data(pd.concat(frames, ignore_index=True)), errors


def _load_prices_for_web_request(data_dir: str, etf_code: str, configs: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Load local prices and fetch missing request codes on demand."""
    prices = load_price_data(data_dir)
    required = [str(etf_code)]
    required.extend(active_etf_codes(configs.get("etf_pool", {})))
    required.extend(benchmark_codes(configs.get("benchmark", {})))
    required = list(dict.fromkeys(code for code in required if code))
    existing = set(prices["etf_code"].astype(str).unique()) if not prices.empty else set()
    missing = [code for code in required if code not in existing]
    warnings: list[str] = []
    if missing and os.getenv("ETF_WEB_ENABLE_AKSHARE_FETCH", "1") != "0":
        fetched, fetch_errors = _fetch_akshare_histories(
            missing,
            os.getenv("ETF_WEB_FETCH_START_DATE", DEFAULT_FETCH_START_DATE),
        )
        warnings.extend(fetch_errors)
        if not fetched.empty:
            prices = pd.concat([prices, fetched], ignore_index=True) if not prices.empty else fetched
            prices, _ = adjust_detected_price_splits(clean_price_data(prices))
    if os.getenv("ETF_WEB_ENABLE_SPOT_OVERLAY", "1") != "0":
        try:
            spot = fetch_etf_spot_snapshot()
            prices, overlay_report = apply_spot_snapshot_to_prices(prices, spot, required)
            if not overlay_report.empty:
                warnings.extend(
                    f"spot overlay {row.etf_code} {row.action}: {row.old_close} -> {row.new_close}"
                    for row in overlay_report.itertuples(index=False)
                )
        except Exception as exc:
            warnings.append(f"spot overlay skipped: {type(exc).__name__}: {exc}")
    return prices, warnings


def _cleanup_jobs() -> None:
    """Remove old async web jobs from memory."""
    cutoff = time.time() - JOB_TTL_SECONDS
    with JOBS_LOCK:
        stale = [job_id for job_id, job in JOBS.items() if float(job.get("created_at", 0.0)) < cutoff]
        for job_id in stale:
            JOBS.pop(job_id, None)


def _set_job(job_id: str, **values: Any) -> None:
    with JOBS_LOCK:
        job = JOBS.setdefault(job_id, {"created_at": time.time(), "status": "running"})
        job.update(values)


def _get_job(job_id: str) -> dict[str, Any] | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return dict(job) if job is not None else None


def _read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _load_cached_prediction_payload(etf_code: str, data_dir: str, output_dir: str) -> dict[str, Any] | None:
    """Build a web payload from existing model outputs when available."""
    root = Path(output_dir)
    prediction_csv = root / f"{etf_code}_unified_prediction.csv"
    trend_csv = root / f"{etf_code}_trend_risk.csv"
    summary_path = root / f"{etf_code}_single_etf_forecast_summary.md"
    if not prediction_csv.exists() or not trend_csv.exists() or not summary_path.exists():
        return None

    prediction_df = _read_csv_if_exists(prediction_csv)
    trend_df = _read_csv_if_exists(trend_csv)
    if prediction_df.empty or trend_df.empty:
        return None

    prediction_match = prediction_df[prediction_df["etf_code"].astype(str) == str(etf_code)]
    trend_match = trend_df[trend_df["etf_code"].astype(str) == str(etf_code)]
    prediction = prediction_match.iloc[0] if not prediction_match.empty else prediction_df.iloc[0]
    trend = trend_match.iloc[0] if not trend_match.empty else trend_df.iloc[0]

    decisions = _read_csv_if_exists(root / f"{etf_code}_validation_gated_decision.csv")
    horizon_summary = _read_csv_if_exists(root / f"{etf_code}_horizon_walk_forward_summary.csv")
    selected_models = _read_csv_if_exists(root / f"{etf_code}_selected_horizon_models.csv")
    candidate_summary = _read_csv_if_exists(root / f"{etf_code}_horizon_candidate_summary.csv")
    horizon_predictions = _read_csv_if_exists(root / f"{etf_code}_horizon_walk_forward_predictions.csv")
    comparison = _read_csv_if_exists(root / f"{etf_code}_model_comparison.csv")
    forecasts = _read_csv_if_exists(root / f"{etf_code}_latest_all_model_forecasts.csv")
    best = comparison.iloc[0] if not comparison.empty else pd.Series(dtype=object)
    if not forecasts.empty and pd.notna(best.get("model_name", np.nan)):
        latest_match = forecasts[forecasts["model_name"].astype(str) == str(best.get("model_name"))]
        latest = latest_match.iloc[0] if not latest_match.empty else forecasts.iloc[0]
    else:
        latest = pd.Series(dtype=object)
    ensemble = forecasts["predicted_next_month_return"].mean() if "predicted_next_month_return" in forecasts else np.nan
    prices = load_price_data(data_dir)
    monthly_trend_series = build_monthly_trend_series(
        {"selected_predictions": pd.DataFrame()},
        prices,
        etf_code,
        horizon_predictions,
    )

    return {
        "etf_code": etf_code,
        "summary_path": str(summary_path),
        "report_markdown": summary_path.read_text(encoding="utf-8"),
        "latest": {
            "date": _json_default(trend.get("date")),
            "close": _format_float(trend.get("close")),
            "trend_label": trend.get("trend_label"),
            "risk_level": trend.get("risk_level"),
            "alerts": trend.get("alerts", ""),
        },
        "forecasts": {
            "predicted_7d_return": _format_float(prediction.get("predicted_7d_return")),
            "predicted_30d_return": _format_float(prediction.get("predicted_30d_return")),
            "predicted_60d_return": _format_float(prediction.get("predicted_60d_return")),
            "focused_next_month_return": _format_float(latest.get("predicted_next_month_return")),
            "focused_ensemble_next_month_return": _format_float(ensemble),
            "rank_in_pool": _format_float(prediction.get("rank_in_pool")),
            "model_confidence": _format_float(prediction.get("model_confidence")),
        },
        "focused_model": {
            "model_name": best.get("model_name"),
            "feature_set": best.get("feature_set"),
            "n_tests": _format_float(best.get("n_tests")),
            "direction_accuracy": _format_float(best.get("direction_accuracy")),
            "mae": _format_float(best.get("mae")),
            "rmse": _format_float(best.get("rmse")),
            "correlation": _format_float(best.get("correlation")),
        },
        "validation_decisions": _dataframe_to_records(decisions),
        "horizon_summary": _dataframe_to_records(horizon_summary),
        "selected_horizon_models": _dataframe_to_records(selected_models),
        "horizon_candidate_summary": _dataframe_to_records(candidate_summary),
        "monthly_trend_series": monthly_trend_series,
        "prediction_row": _series_to_dict(prediction),
        "trend_row": _series_to_dict(trend),
        "output_paths": {
            "prediction_csv": str(prediction_csv),
            "validation_decision_csv": str(root / f"{etf_code}_validation_gated_decision.csv"),
            "historical_accuracy_md": str(root / f"{etf_code}_historical_accuracy_summary.md"),
            "horizon_validation_md": str(root / f"{etf_code}_horizon_walk_forward_summary.md"),
            "summary": str(summary_path),
        },
        "data_warnings": [],
        "data_dir": data_dir,
    }


def _run_prediction_request(
    etf_code: str,
    data_dir: str,
    output_dir: str,
    min_train_months: int,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Run the model pipeline and return the JSON payload used by the web UI."""
    if not force_refresh:
        cached = _load_cached_prediction_payload(etf_code, data_dir, output_dir)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

    configs = load_configs()
    prices, data_warnings = _load_prices_for_web_request(data_dir, etf_code, configs)
    if prices.empty:
        raise ValueError(f"No price data found in {data_dir}, and on-demand fetch did not return usable data.")
    available_codes = set(prices["etf_code"].astype(str).unique())
    if etf_code not in available_codes:
        raise ValueError(f"ETF {etf_code} is not available in local data or on-demand fetched data.")
    result = run_single_etf_prediction_pipeline(
        price_df=prices,
        configs=configs,
        focus_etf=etf_code,
        output_dir=output_dir,
        min_train_months=min_train_months,
    )
    payload = build_prediction_payload(result, etf_code)
    payload["data_warnings"] = data_warnings
    payload["data_dir"] = data_dir
    payload["cache_hit"] = False
    return payload


def _run_prediction_job(
    job_id: str,
    etf_code: str,
    data_dir: str,
    output_dir: str,
    min_train_months: int,
    force_refresh: bool = False,
) -> None:
    """Background wrapper for long model runs triggered from the public web UI."""
    try:
        payload = _run_prediction_request(etf_code, data_dir, output_dir, min_train_months, force_refresh)
        _set_job(job_id, status="done", result=payload, finished_at=time.time())
    except Exception as exc:  # pragma: no cover - defensive async boundary
        _set_job(job_id, status="error", error=str(exc), finished_at=time.time())


def build_prediction_payload(result: dict[str, Any], etf_code: str) -> dict[str, Any]:
    """Convert pipeline objects to a browser-friendly JSON payload."""
    prediction = result["prediction_row"]
    trend = result["trend_row"]
    focused = result["focused_result"]
    summary_path = Path(result["summary_path"])
    report_markdown = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
    latest = focused["latest"]
    comparison = focused["comparison"]
    best = comparison.iloc[0] if not comparison.empty else pd.Series(dtype=object)
    forecasts = focused["latest_model_forecasts"]
    ensemble = forecasts["predicted_next_month_return"].mean() if not forecasts.empty else np.nan
    decisions = result["validation_decisions"]
    output_paths = {key: str(path) for key, path in result["output_paths"].items()}
    output_paths["summary"] = str(summary_path)

    return {
        "etf_code": etf_code,
        "summary_path": str(summary_path),
        "report_markdown": report_markdown,
        "latest": {
            "date": _json_default(trend.get("date")),
            "close": _format_float(trend.get("close")),
            "trend_label": trend.get("trend_label"),
            "risk_level": trend.get("risk_level"),
            "alerts": trend.get("alerts", ""),
        },
        "forecasts": {
            "predicted_7d_return": _format_float(prediction.get("predicted_7d_return")),
            "predicted_30d_return": _format_float(prediction.get("predicted_30d_return")),
            "predicted_60d_return": _format_float(prediction.get("predicted_60d_return")),
            "focused_next_month_return": _format_float(latest.get("predicted_next_month_return")),
            "focused_ensemble_next_month_return": _format_float(ensemble),
            "rank_in_pool": _format_float(prediction.get("rank_in_pool")),
            "model_confidence": _format_float(prediction.get("model_confidence")),
        },
        "focused_model": {
            "model_name": best.get("model_name"),
            "feature_set": best.get("feature_set"),
            "n_tests": _format_float(best.get("n_tests")),
            "direction_accuracy": _format_float(best.get("direction_accuracy")),
            "mae": _format_float(best.get("mae")),
            "rmse": _format_float(best.get("rmse")),
            "correlation": _format_float(best.get("correlation")),
        },
        "validation_decisions": _dataframe_to_records(decisions),
        "horizon_summary": _dataframe_to_records(result["horizon_summary"]),
        "selected_horizon_models": _dataframe_to_records(result.get("selected_horizon_models", pd.DataFrame())),
        "horizon_candidate_summary": _dataframe_to_records(result.get("horizon_candidate_summary", pd.DataFrame())),
        "monthly_trend_series": result.get("monthly_trend_series", []),
        "prediction_row": _series_to_dict(prediction),
        "trend_row": _series_to_dict(trend),
        "output_paths": output_paths,
    }


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ETF Quant Forecast</title>
  <style>
    :root {
      --bg: #f5f5f7;
      --panel: #ffffff;
      --line: rgba(0, 0, 0, .08);
      --text: #1d1d1f;
      --muted: #6e6e73;
      --good: #0a7f4f;
      --warn: #b56a00;
      --bad: #b3261e;
      --blue: #0071e3;
      --ink: #1d1d1f;
      --shadow: 0 18px 55px rgba(0, 0, 0, .08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 15px;
    }
    .shell { max-width: 1240px; margin: 0 auto; padding: 28px; }
    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 16px;
    }
    h1 { font-size: 28px; margin: 0; letter-spacing: 0; font-weight: 720; }
    .status { color: var(--muted); font-size: 13px; min-height: 18px; }
    .hero {
      margin-bottom: 18px;
      padding: 22px;
      border-radius: 24px;
      background: linear-gradient(135deg, #ffffff, #f0f4f8);
      box-shadow: var(--shadow);
      border: 1px solid rgba(255, 255, 255, .8);
    }
    .hero-title { font-size: 20px; font-weight: 680; margin-bottom: 6px; }
    .hero-copy { color: var(--muted); max-width: 760px; line-height: 1.55; }
    .controls {
      display: grid;
      grid-template-columns: minmax(160px, 220px) minmax(220px, 1fr) auto;
      gap: 10px;
      margin-top: 16px;
      align-items: end;
    }
    label { display: block; color: var(--muted); font-size: 12px; margin-bottom: 6px; }
    input {
      width: 100%;
      min-height: 38px;
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 8px 12px;
      background: #fff;
      color: var(--text);
      font-size: 15px;
    }
    button {
      min-height: 38px;
      border: 1px solid var(--blue);
      border-radius: 999px;
      padding: 8px 18px;
      background: var(--blue);
      color: #fff;
      font-size: 14px;
      cursor: pointer;
      white-space: nowrap;
    }
    button:disabled { opacity: .55; cursor: wait; }
    .grid { display: grid; gap: 12px; }
    .metrics { grid-template-columns: repeat(5, minmax(0, 1fr)); }
    .main { grid-template-columns: 1.05fr .95fr; align-items: start; margin-top: 12px; }
    .card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 22px;
      padding: 18px;
      box-shadow: 0 8px 28px rgba(0, 0, 0, .045);
    }
    .metric-label { color: var(--muted); font-size: 12px; margin-bottom: 6px; }
    .metric-value { font-size: 24px; font-weight: 700; letter-spacing: 0; }
    .metric-sub { color: var(--muted); font-size: 12px; margin-top: 4px; min-height: 16px; }
    .good { color: var(--good); }
    .warn { color: var(--warn); }
    .bad { color: var(--bad); }
    .muted { color: var(--muted); }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; border-bottom: 1px solid var(--line); padding: 8px 6px; vertical-align: top; }
    th { color: var(--muted); font-weight: 600; }
    .section-title { font-size: 15px; margin: 0 0 10px; }
    .chart-wrap { height: 360px; }
    .future-chart-wrap { height: 300px; margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--line); }
    canvas { width: 100%; height: 100%; display: block; }
    .legend { display: flex; gap: 14px; color: var(--muted); font-size: 12px; margin-top: 8px; }
    .dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }
    .report {
      margin: 0;
      font-size: 14px;
      line-height: 1.62;
      max-height: 540px;
      overflow: auto;
      color: var(--ink);
    }
    .report h2 { font-size: 18px; margin: 14px 0 8px; }
    .report h3 { font-size: 15px; margin: 12px 0 6px; }
    .report ul { margin: 0 0 10px 18px; padding: 0; }
    .report li { margin: 4px 0; }
    .report p { margin: 8px 0; color: var(--muted); }
    .path { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; color: var(--muted); }
    @media (max-width: 820px) {
      .shell { padding: 16px; }
      .topbar { display: block; }
      .controls, .metrics, .main { grid-template-columns: 1fr; }
      .metric-value { font-size: 21px; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <div class="topbar">
      <h1>ETF 量化预测</h1>
      <div id="status" class="status">就绪</div>
    </div>

    <section class="hero">
      <div class="hero-title">输入 ETF 代码，运行同一套样本外验证模型。</div>
      <div class="hero-copy">数据目录通常不需要换；只要目录里包含该 ETF 的历史行情，直接改 ETF code 即可。结果会同时给出 7/30/60 日预测、风险预警和验证闸门。</div>
      <form id="form" class="controls">
        <div>
          <label for="etf">ETF code</label>
          <input id="etf" name="etf" value="515880" autocomplete="off">
        </div>
        <div>
          <label for="dataDir">Data directory</label>
          <input id="dataDir" name="dataDir" value="data/processed_split_adjusted" autocomplete="off">
        </div>
        <button id="runBtn" type="submit">Run Forecast</button>
      </form>
    </section>

    <section class="grid metrics">
      <div class="card"><div class="metric-label">7D Forecast</div><div id="m7" class="metric-value muted">--</div><div id="d7" class="metric-sub"></div></div>
      <div class="card"><div class="metric-label">30D Forecast</div><div id="m30" class="metric-value muted">--</div><div id="d30" class="metric-sub"></div></div>
      <div class="card"><div class="metric-label">60D Forecast</div><div id="m60" class="metric-value muted">--</div><div id="d60" class="metric-sub"></div></div>
      <div class="card"><div class="metric-label">Next Month</div><div id="mn" class="metric-value muted">--</div><div id="model" class="metric-sub"></div></div>
      <div class="card"><div class="metric-label">Risk</div><div id="risk" class="metric-value muted">--</div><div id="trend" class="metric-sub"></div></div>
    </section>

    <section class="grid main">
      <div class="grid">
        <div class="card">
          <h2 class="section-title">历史验证与未来两个月走势</h2>
          <div class="chart-wrap"><canvas id="trendChart" width="900" height="360"></canvas></div>
          <div class="future-chart-wrap"><canvas id="futureChart" width="900" height="320"></canvas></div>
          <div class="legend"><span><span class="dot" style="background:#1d1d1f"></span>真实月收益</span><span><span class="dot" style="background:#0071e3"></span>校准预测/未来路径</span></div>
        </div>
        <div class="card">
          <h2 class="section-title">验证闸门</h2>
          <table>
            <thead><tr><th>周期</th><th>原始预测</th><th>历史命中率</th><th>状态</th><th>结论</th></tr></thead>
            <tbody id="decisionRows"><tr><td colspan="5" class="muted">尚未运行</td></tr></tbody>
          </table>
        </div>
        <div class="card">
          <h2 class="section-title">7/30/60 样本外验证</h2>
          <table>
            <thead><tr><th>目标</th><th>样本数</th><th>命中率</th><th>MAE</th><th>相关性</th></tr></thead>
            <tbody id="horizonRows"><tr><td colspan="5" class="muted">尚未运行</td></tr></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2 class="section-title">中文研究报告</h2>
        <article id="report" class="report"><p>尚未运行。</p></article>
        <div id="summaryPath" class="path"></div>
      </div>
    </section>
  </main>

  <script>
    const $ = (id) => document.getElementById(id);
    const pct = (v) => v === null || v === undefined || Number.isNaN(Number(v)) ? "N/A" : (Number(v) * 100).toFixed(2) + "%";
    const cls = (v) => Number(v) > 0.01 ? "good" : Number(v) < -0.01 ? "bad" : "muted";
    const esc = (s) => String(s ?? "").replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
    const targetName = (s) => String(s || "").replace("future_7d_return", "7日收益").replace("future_30d_return", "30日收益").replace("future_60d_return", "60日收益").replace("future_7d_excess_return_vs_benchmark", "7日超额").replace("future_30d_excess_return_vs_benchmark", "30日超额").replace("future_60d_excess_return_vs_benchmark", "60日超额");
    const statusName = (s) => s === "VALIDATED" ? "通过" : s === "LOW_CONFIDENCE" ? "低置信" : (s || "N/A");
    const decisionName = (s) => ({bullish:"偏强", bearish:"偏弱", neutral:"中性", research_only_no_standalone_edge:"仅研究参考"}[s] || s || "N/A");

    function renderRows(rows) {
      if (!rows || rows.length === 0) return '<tr><td colspan="5" class="muted">N/A</td></tr>';
      return rows.map(r => `<tr>
        <td>${esc(r.horizon ?? r.target)}D</td>
        <td class="${cls(r.raw_forecast)}">${pct(r.raw_forecast)}</td>
        <td>${pct(r.walk_forward_direction_accuracy)}</td>
        <td>${esc(statusName(r.validation_status))}</td>
        <td>${esc(decisionName(r.decision))}</td>
      </tr>`).join("");
    }

    function renderHorizon(rows) {
      if (!rows || rows.length === 0) return '<tr><td colspan="5" class="muted">N/A</td></tr>';
      return rows.map(r => `<tr>
        <td>${esc(targetName(r.target))}</td>
        <td>${esc(r.n_tests)}</td>
        <td>${pct(r.direction_accuracy)}</td>
        <td>${pct(r.mae)}</td>
        <td>${r.correlation === null || r.correlation === undefined ? "N/A" : Number(r.correlation).toFixed(3)}</td>
      </tr>`).join("");
    }

    function renderMarkdown(text) {
      if (!text) return "<p>无报告。</p>";
      const lines = text.split(/\r?\n/);
      let html = "";
      let inList = false;
      for (const line of lines) {
        if (line.startsWith("## ")) {
          if (inList) { html += "</ul>"; inList = false; }
          html += `<h2>${esc(line.slice(3))}</h2>`;
        } else if (line.startsWith("# ")) {
          if (inList) { html += "</ul>"; inList = false; }
          html += `<h2>${esc(line.slice(2))}</h2>`;
        } else if (line.startsWith("- ")) {
          if (!inList) { html += "<ul>"; inList = true; }
          html += `<li>${esc(line.slice(2))}</li>`;
        } else if (line.trim().startsWith("|")) {
          continue;
        } else if (line.trim()) {
          if (inList) { html += "</ul>"; inList = false; }
          html += `<p>${esc(line)}</p>`;
        }
      }
      if (inList) html += "</ul>";
      return html;
    }

    function calibrateRows(rows) {
      return rows.map((r, i) => {
        const lookback = rows.slice(Math.max(0, i - 6), i).filter(x => Number.isFinite(x.actual) && Number.isFinite(x.predicted));
        const bias = lookback.length ? lookback.reduce((s, x) => s + (x.actual - x.predicted), 0) / lookback.length : 0;
        const errVol = lookback.length ? Math.sqrt(lookback.reduce((s, x) => s + Math.pow(x.actual - x.predicted - bias, 2), 0) / lookback.length) : 0;
        const cap = Math.max(6, errVol * 1.6);
        return {...r, calibrated: Math.max(-cap, Math.min(cap, r.predicted + bias * 0.55))};
      });
    }

    function horizonMae(data, h) {
      const row = (data?.validation_decisions || []).find(x => String(x.horizon) === String(h));
      const v = Number(row?.walk_forward_mae);
      return Number.isFinite(v) ? v : 0.08;
    }

    function addTradingDays(date, days) {
      const out = new Date(date.getTime());
      let left = days;
      while (left > 0) {
        out.setDate(out.getDate() + 1);
        const day = out.getDay();
        if (day !== 0 && day !== 6) left--;
      }
      return out;
    }

    function buildFuturePath(data) {
      const baseDate = data?.latest?.date ? new Date(data.latest.date) : new Date();
      const close = Number(data?.latest?.close);
      const f = data?.forecasts || {};
      return [
        {label: "今天", days: 0, ret: 0, mae: 0},
        {label: "+7日", days: 7, ret: Number(f.predicted_7d_return), mae: horizonMae(data, 7)},
        {label: "+30日", days: 30, ret: Number(f.predicted_30d_return), mae: horizonMae(data, 30)},
        {label: "+60日", days: 60, ret: Number(f.predicted_60d_return), mae: horizonMae(data, 60)}
      ].filter(p => Number.isFinite(p.ret) && Number.isFinite(close)).map(p => {
        const band = Math.min(0.28, Math.max(0.015, p.mae * 0.65));
        return {
          ...p,
          date: addTradingDays(baseDate, p.days),
          price: close * (1 + p.ret),
          upper: close * (1 + p.ret + band),
          lower: close * (1 + p.ret - band)
        };
      });
    }

    function drawAxis(ctx, w, h, pad, minV, maxV, unit, decimals) {
      const y = v => pad.t + (maxV - v) * ((h - pad.t - pad.b) / (maxV - minV));
      ctx.font = "12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
      ctx.textBaseline = "middle";
      ctx.strokeStyle = "#e5e5ea";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 5; i++) {
        const v = minV + (maxV - minV) * (i / 5), yy = y(v);
        ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke();
        ctx.fillStyle = "#86868b"; ctx.textAlign = "right"; ctx.fillText(v.toFixed(decimals) + unit, pad.l - 10, yy);
      }
      return y;
    }

    function drawTrendChart(rows, data) {
      rows = calibrateRows((rows || []).slice(-24).map(r => ({
        month: String(r.month || ""),
        actual: Number(r.actual),
        predicted: Number(r.predicted),
        hit: Number(r.hit)
      })).filter(r => Number.isFinite(r.actual) && Number.isFinite(r.predicted)));
      const canvas = $("trendChart");
      const ctx = canvas.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(640, Math.floor(rect.width * dpr));
      canvas.height = Math.max(330, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const w = canvas.width / dpr, h = canvas.height / dpr, pad = {l: 62, r: 18, t: 42, b: 58};
      ctx.clearRect(0, 0, w, h); ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
      if (!rows || rows.length < 2) {
        ctx.fillStyle = "#6e6e73"; ctx.fillText("历史预测样本不足，暂无趋势对比图。", 24, 42);
        drawFutureChart(data);
        return;
      }
      const values = rows.flatMap(r => [r.actual, r.calibrated, 0]);
      let minV = Math.min(...values), maxV = Math.max(...values);
      const span = Math.max(1, maxV - minV), extra = Math.max(4, span * .16);
      minV = Math.floor((minV - extra) / 5) * 5; maxV = Math.ceil((maxV + extra) / 5) * 5;
      const y = drawAxis(ctx, w, h, pad, minV, maxV, "%", 1);
      const x = i => pad.l + (i + .5) * ((w - pad.l - pad.r) / rows.length);
      const y0 = y(0);
      ctx.strokeStyle = "#8e8e93"; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(w - pad.r, y0); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#6e6e73"; ctx.textAlign = "left"; ctx.fillText("历史月度收益率", pad.l, 16);
      const slot = (w - pad.l - pad.r) / rows.length, barW = Math.max(8, Math.min(22, slot * .48));
      rows.forEach((r, i) => {
        const yy = y(r.actual), bx = x(i) - barW / 2;
        ctx.fillStyle = r.actual >= 0 ? "#1d1d1f" : "#c7c7cc";
        ctx.fillRect(bx, Math.min(yy, y0), barW, Math.max(1, Math.abs(y0 - yy)));
      });
      ctx.strokeStyle = "#0071e3"; ctx.lineWidth = 2.8; ctx.beginPath();
      rows.forEach((r, i) => { if (i === 0) ctx.moveTo(x(i), y(r.calibrated)); else ctx.lineTo(x(i), y(r.calibrated)); });
      ctx.stroke();
      ctx.fillStyle = "#86868b"; ctx.textAlign = "right"; ctx.textBaseline = "top";
      const step = w < 560 ? 4 : 2;
      rows.forEach((r, i) => {
        if (i % step !== 0 && i !== rows.length - 1) return;
        ctx.save(); ctx.translate(x(i) + 4, h - pad.b + 28); ctx.rotate(-Math.PI / 5); ctx.fillText(String(r.month).slice(2), 0, 0); ctx.restore();
      });
      drawFutureChart(data);
    }

    function drawFutureChart(data) {
      const points = buildFuturePath(data);
      const canvas = $("futureChart");
      const ctx = canvas.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(640, Math.floor(rect.width * dpr));
      canvas.height = Math.max(260, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const w = canvas.width / dpr, h = canvas.height / dpr, pad = {l: 62, r: 18, t: 38, b: 52};
      ctx.clearRect(0, 0, w, h); ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
      if (points.length < 2) {
        ctx.fillStyle = "#6e6e73"; ctx.fillText("未来路径样本不足。", 24, 42);
        return;
      }
      const values = points.flatMap(p => [p.lower, p.price, p.upper]);
      let minV = Math.min(...values), maxV = Math.max(...values);
      const extra = Math.max(0.01, (maxV - minV) * .16); minV -= extra; maxV += extra;
      const y = drawAxis(ctx, w, h, pad, minV, maxV, "", 3);
      const x = i => pad.l + i * ((w - pad.l - pad.r) / Math.max(1, points.length - 1));
      ctx.fillStyle = "#6e6e73"; ctx.textAlign = "left"; ctx.fillText("未来两个月价格路径", pad.l, 14);
      ctx.fillStyle = "rgba(0,113,227,.14)"; ctx.beginPath();
      points.forEach((p, i) => { if (i === 0) ctx.moveTo(x(i), y(p.upper)); else ctx.lineTo(x(i), y(p.upper)); });
      [...points].reverse().forEach((p, revI) => { const i = points.length - 1 - revI; ctx.lineTo(x(i), y(p.lower)); });
      ctx.closePath(); ctx.fill();
      ctx.strokeStyle = "#0071e3"; ctx.lineWidth = 3; ctx.beginPath();
      points.forEach((p, i) => { if (i === 0) ctx.moveTo(x(i), y(p.price)); else ctx.lineTo(x(i), y(p.price)); });
      ctx.stroke();
      points.forEach((p, i) => {
        ctx.beginPath(); ctx.arc(x(i), y(p.price), 4, 0, Math.PI * 2); ctx.fillStyle = "#fff"; ctx.fill(); ctx.strokeStyle = "#0071e3"; ctx.lineWidth = 2; ctx.stroke();
        ctx.fillStyle = "#1d1d1f"; ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText(p.price.toFixed(3), x(i), y(p.price) - 8);
        ctx.fillStyle = "#86868b"; ctx.textBaseline = "top"; ctx.fillText(p.label, x(i), h - pad.b + 18);
      });
    }

    function resetResults(message) {
      $("m7").textContent = "--";
      $("m7").className = "metric-value muted";
      $("m30").textContent = "--";
      $("m30").className = "metric-value muted";
      $("m60").textContent = "--";
      $("m60").className = "metric-value muted";
      $("mn").textContent = "--";
      $("mn").className = "metric-value muted";
      $("risk").textContent = "--";
      $("risk").className = "metric-value muted";
      $("d7").textContent = "";
      $("d30").textContent = "";
      $("d60").textContent = "";
      $("model").textContent = "";
      $("trend").textContent = "";
      $("decisionRows").innerHTML = '<tr><td colspan="5" class="muted">' + esc(message || "No run yet") + '</td></tr>';
      $("horizonRows").innerHTML = '<tr><td colspan="5" class="muted">' + esc(message || "No run yet") + '</td></tr>';
      $("summaryPath").textContent = "";
      drawTrendChart([], null);
    }

    async function waitForJob(jobId) {
      const maxChecks = 120;
      for (let i = 0; i < maxChecks; i++) {
        await new Promise(resolve => setTimeout(resolve, i < 2 ? 1200 : 3000));
        const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        const job = await res.json();
        if (!res.ok) throw new Error(job.error || "Job status failed");
        if (job.status === "done") return job.result;
        if (job.status === "error") throw new Error(job.error || "Model job failed");
        $("status").textContent = `后台计算中，已等待 ${Math.round((i + 1) * 3)} 秒...`;
      }
      throw new Error("模型计算超时，请稍后刷新或缩短 ETF 池。");
    }

    $("form").addEventListener("submit", async (event) => {
      event.preventDefault();
      $("runBtn").disabled = true;
      $("status").textContent = "已提交后台任务，正在做样本外验证...";
      resetResults("运行中...");
      $("report").innerHTML = "<p>模型运行中...</p>";
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            etf: $("etf").value.trim(),
            data_dir: $("dataDir").value.trim(),
            async: true,
            force_refresh: false
          })
        });
        let data = await res.json();
        if (res.status === 202 && data.job_id) {
          data = await waitForJob(data.job_id);
        } else if (!res.ok) {
          throw new Error(data.error || "Request failed");
        }
        $("m7").textContent = pct(data.forecasts.predicted_7d_return);
        $("m7").className = "metric-value " + cls(data.forecasts.predicted_7d_return);
        $("m30").textContent = pct(data.forecasts.predicted_30d_return);
        $("m30").className = "metric-value " + cls(data.forecasts.predicted_30d_return);
        $("m60").textContent = pct(data.forecasts.predicted_60d_return);
        $("m60").className = "metric-value " + cls(data.forecasts.predicted_60d_return);
        $("mn").textContent = pct(data.forecasts.focused_next_month_return);
        $("mn").className = "metric-value " + cls(data.forecasts.focused_next_month_return);
        $("risk").textContent = data.latest.risk_level || "N/A";
        $("risk").className = "metric-value " + (data.latest.risk_level === "LOW" ? "good" : data.latest.risk_level === "HIGH" ? "bad" : "warn");
        const d7 = (data.validation_decisions || []).find(r => Number(r.horizon) === 7);
        const d30 = (data.validation_decisions || []).find(r => Number(r.horizon) === 30);
        const d60 = (data.validation_decisions || []).find(r => Number(r.horizon) === 60);
        $("d7").textContent = d7 ? statusName(d7.validation_status) : "";
        $("d30").textContent = "rank " + (data.forecasts.rank_in_pool ?? "N/A");
        $("d60").textContent = d60 ? statusName(d60.validation_status) : "";
        $("model").textContent = `${data.focused_model.model_name || "model"} | acc ${pct(data.focused_model.direction_accuracy)}`;
        $("trend").textContent = `${data.latest.trend_label || "N/A"} | close ${data.latest.close ?? "N/A"}`;
        $("decisionRows").innerHTML = renderRows(data.validation_decisions);
        $("horizonRows").innerHTML = renderHorizon(data.horizon_summary);
        drawTrendChart(data.monthly_trend_series, data);
        $("report").innerHTML = renderMarkdown(data.report_markdown || "无报告。");
        $("summaryPath").textContent = data.summary_path || "";
        $("status").textContent = data.cache_hit ? "完成（使用最新缓存）" : "完成";
      } catch (err) {
        $("status").textContent = "错误";
        resetResults("错误");
        $("report").innerHTML = `<p>${esc(err.message)}</p>`;
      } finally {
        $("runBtn").disabled = false;
      }
    });
  </script>
</body>
</html>
"""


class SingleETFRequestHandler(BaseHTTPRequestHandler):
    server_version = "SingleETFQuant/0.1"

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(_sanitize_json(payload), ensure_ascii=False, default=_json_default, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self) -> None:
        body = HTML.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html()
            return
        if parsed.path == "/api/health":
            self._send_json({"status": "ok", "service": "single_etf_dashboard"})
            return
        if parsed.path == "/api/etfs":
            query = parse_qs(parsed.query)
            data_dir = query.get("data_dir", [DEFAULT_DATA_DIR])[0]
            try:
                prices = load_price_data(data_dir)
                codes = sorted(prices["etf_code"].astype(str).unique().tolist()) if not prices.empty else []
                self._send_json(
                    {
                        "codes": codes,
                        "data_dir": data_dir,
                        "akshare_fetch_enabled": os.getenv("ETF_WEB_ENABLE_AKSHARE_FETCH", "1") != "0",
                    }
                )
            except Exception as exc:  # pragma: no cover - defensive HTTP boundary
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if parsed.path.startswith("/api/jobs/"):
            _cleanup_jobs()
            job_id = parsed.path.rsplit("/", 1)[-1]
            job = _get_job(job_id)
            if not job:
                self._send_json({"error": "job not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_json(job)
            return
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            body = json.loads(raw or "{}")
            etf_code = str(body.get("etf", "")).strip()
            if not etf_code:
                self._send_json({"error": "ETF code is required."}, HTTPStatus.BAD_REQUEST)
                return
            data_dir = str(body.get("data_dir") or DEFAULT_DATA_DIR)
            output_dir = str(body.get("output_dir") or DEFAULT_OUTPUT_DIR)
            min_train_months = int(body.get("min_train_months") or 30)
            use_async = bool(body.get("async", False))
            force_refresh = bool(body.get("force_refresh", False))

            if use_async:
                _cleanup_jobs()
                job_id = uuid.uuid4().hex
                _set_job(job_id, status="running", etf_code=etf_code, created_at=time.time())
                worker = threading.Thread(
                    target=_run_prediction_job,
                    args=(job_id, etf_code, data_dir, output_dir, min_train_months, force_refresh),
                    daemon=True,
                )
                worker.start()
                self._send_json({"job_id": job_id, "status": "running"}, HTTPStatus.ACCEPTED)
                return

            self._send_json(_run_prediction_request(etf_code, data_dir, output_dir, min_train_months, force_refresh))
        except Exception as exc:  # pragma: no cover - defensive HTTP boundary
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"{self.address_string()} - {format % args}")


def run_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Run the local single ETF dashboard server."""
    server = ThreadingHTTPServer((host, port), SingleETFRequestHandler)
    print(f"ETF dashboard: http://{host}:{port}")
    server.serve_forever()
    return server
