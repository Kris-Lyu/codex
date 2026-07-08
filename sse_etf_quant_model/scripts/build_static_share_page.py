from __future__ import annotations

import argparse
import html
from pathlib import Path
from typing import Iterable

import pandas as pd


REPORT_DIR = Path("reports/single_etf")


def pct(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.2f}%"


def num(value: float | int | None, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.{digits}f}"


def css_class(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "muted"
    value = float(value)
    if value > 0.01:
        return "good"
    if value < -0.01:
        return "bad"
    return "muted"


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def translate_status(value: str | None) -> str:
    return {
        "VALIDATED": "通过",
        "LOW_CONFIDENCE": "低置信",
        "bullish": "偏强",
        "bearish": "偏弱",
        "neutral": "中性",
        "research_only_no_standalone_edge": "仅研究参考",
    }.get(str(value), str(value or "N/A"))


def markdown_to_html(text: str) -> str:
    lines = text.splitlines()
    out: list[str] = []
    in_list = False
    for raw in lines:
        line = raw.rstrip()
        if not line:
            if in_list:
                out.append("</ul>")
                in_list = False
            continue
        if line.startswith("|"):
            continue
        if line.startswith("# "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{html.escape(line[2:])}</h3>")
        elif line.startswith("## "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{html.escape(line[3:])}</h3>")
        elif line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{html.escape(line[2:])}</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p>{html.escape(line)}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def points_to_path(points: list[tuple[float, float]]) -> str:
    if not points:
        return ""
    head, *tail = points
    path = f"M {head[0]:.2f} {head[1]:.2f}"
    for x, y in tail:
        path += f" L {x:.2f} {y:.2f}"
    return path


def svg_monthly_chart(monthly: pd.DataFrame) -> str:
    if monthly.empty:
        return '<div class="empty-chart">历史验证样本不足</div>'
    rows = monthly.tail(24).copy()
    rows["actual"] = rows["actual_return"].astype(float) * 100
    rows["predicted"] = rows["predicted_return"].astype(float) * 100
    values = rows[["actual", "predicted"]].to_numpy().ravel().tolist() + [0.0]
    lo, hi = min(values), max(values)
    pad = max(4.0, (hi - lo) * 0.18)
    lo, hi = lo - pad, hi + pad
    if hi == lo:
        hi += 1
        lo -= 1

    width, height = 900, 360
    left, right, top, bottom = 70, 24, 34, 70
    plot_w, plot_h = width - left - right, height - top - bottom

    def x_pos(i: int) -> float:
        return left + (i + 0.5) * (plot_w / max(len(rows), 1))

    def y_pos(v: float) -> float:
        return top + (hi - v) * plot_h / (hi - lo)

    grid = []
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        y = y_pos(v)
        grid.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" />'
            f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end">{v:.1f}%</text>'
        )

    zero = y_pos(0)
    slot = plot_w / max(len(rows), 1)
    bar_w = min(22, max(8, slot * 0.46))
    bars = []
    pred_points: list[tuple[float, float]] = []
    labels = []
    for i, row in enumerate(rows.itertuples(index=False)):
        actual = float(row.actual)
        predicted = float(row.predicted)
        x = x_pos(i)
        y = y_pos(actual)
        cls = "pos" if actual >= 0 else "neg"
        bars.append(
            f'<rect class="{cls}" x="{x-bar_w/2:.2f}" y="{min(y, zero):.2f}" '
            f'width="{bar_w:.2f}" height="{max(1, abs(zero-y)):.2f}" />'
        )
        pred_points.append((x, y_pos(predicted)))
        if i % 2 == 0 or i == len(rows) - 1:
            label = str(row.target_month)[2:]
            labels.append(
                f'<text class="x-label" transform="translate({x:.2f},{height-28}) rotate(-35)" '
                f'text-anchor="end">{html.escape(label)}</text>'
            )

    circles = "".join(
        f'<circle class="pred-dot" cx="{x:.2f}" cy="{y:.2f}" r="3.5" />'
        for x, y in pred_points
    )
    return f"""
    <svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="历史月度收益验证图">
      <g class="grid-lines">{''.join(grid)}</g>
      <line class="zero" x1="{left}" y1="{zero:.2f}" x2="{width-right}" y2="{zero:.2f}" />
      <g>{''.join(bars)}</g>
      <path class="pred-line" d="{points_to_path(pred_points)}" />
      {circles}
      <g>{''.join(labels)}</g>
      <text class="legend" x="{left}" y="20">黑柱=真实月收益，蓝线=模型预测</text>
    </svg>
    """


def svg_future_path(row: pd.Series, decisions: pd.DataFrame) -> str:
    close = float(row.get("close", row.get("predicted_score", 0)) or 0)
    if close <= 0:
        return '<div class="empty-chart">未来路径样本不足</div>'

    def mae(horizon: int) -> float:
        if decisions.empty:
            return 0.08
        matched = decisions.loc[decisions["horizon"].astype(int) == horizon, "walk_forward_mae"]
        return float(matched.iloc[0]) if not matched.empty else 0.08

    points = [
        ("今天", 0, close, close, close),
        ("+7日", 7, close * (1 + float(row.get("predicted_7d_return", 0))), mae(7), close),
        ("+30日", 30, close * (1 + float(row.get("predicted_30d_return", 0))), mae(30), close),
        ("+60日", 60, close * (1 + float(row.get("predicted_60d_return", 0))), mae(60), close),
    ]

    shaped = []
    for label, _days, price, err, base in points:
        band = min(0.28, max(0.015, err * 0.65))
        ret = price / base - 1
        shaped.append((label, price, base * (1 + ret + band), base * (1 + ret - band)))

    values = [x for _, price, upper, lower in shaped for x in (price, upper, lower)]
    lo, hi = min(values), max(values)
    pad = max(0.01, (hi - lo) * 0.16)
    lo, hi = lo - pad, hi + pad

    width, height = 900, 300
    left, right, top, bottom = 70, 24, 34, 58
    plot_w, plot_h = width - left - right, height - top - bottom

    def x_pos(i: int) -> float:
        return left + i * plot_w / max(len(shaped) - 1, 1)

    def y_pos(v: float) -> float:
        return top + (hi - v) * plot_h / (hi - lo)

    grid = []
    for i in range(4):
        v = lo + (hi - lo) * i / 3
        y = y_pos(v)
        grid.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" />'
            f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end">{v:.3f}</text>'
        )

    mid_points = [(x_pos(i), y_pos(price)) for i, (_, price, _, _) in enumerate(shaped)]
    upper_points = [(x_pos(i), y_pos(upper)) for i, (_, _, upper, _) in enumerate(shaped)]
    lower_points = [(x_pos(i), y_pos(lower)) for i, (_, _, _, lower) in enumerate(reversed(shaped))]
    band_path = points_to_path(upper_points + lower_points) + " Z"
    labels = []
    for i, (label, price, _upper, _lower) in enumerate(shaped):
        x, y = x_pos(i), y_pos(price)
        labels.append(
            f'<circle class="future-dot" cx="{x:.2f}" cy="{y:.2f}" r="4" />'
            f'<text class="price-label" x="{x:.2f}" y="{y-10:.2f}" text-anchor="middle">{price:.3f}</text>'
            f'<text class="x-label" x="{x:.2f}" y="{height-24}" text-anchor="middle">{label}</text>'
        )
    return f"""
    <svg class="chart future" viewBox="0 0 {width} {height}" role="img" aria-label="未来两个月价格路径图">
      <g class="grid-lines">{''.join(grid)}</g>
      <path class="future-band" d="{band_path}" />
      <path class="pred-line" d="{points_to_path(mid_points)}" />
      {''.join(labels)}
      <text class="legend" x="{left}" y="20">蓝线=未来两个月模型价格路径，浅蓝=样本外误差区间</text>
    </svg>
    """


def metric_card(label: str, value: str, value_class: str, subline: str = "") -> str:
    return (
        '<div class="metric-card">'
        f'<div class="label">{html.escape(label)}</div>'
        f'<div class="value {value_class}">{html.escape(value)}</div>'
        f'<div class="subline">{html.escape(subline)}</div>'
        "</div>"
    )


def table_from_decisions(decisions: pd.DataFrame) -> str:
    if decisions.empty:
        return "<p class=\"muted\">暂无验证闸门数据。</p>"
    rows = []
    for row in decisions.itertuples(index=False):
        rows.append(
            "<tr>"
            f"<td>{int(row.horizon)}天</td>"
            f'<td class="{css_class(row.raw_forecast)}">{pct(row.raw_forecast)}</td>'
            f"<td>{pct(row.walk_forward_direction_accuracy)}</td>"
            f"<td>{html.escape(translate_status(row.validation_status))}</td>"
            f"<td>{html.escape(translate_status(row.decision))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>周期</th><th>预测</th><th>历史命中率</th><th>状态</th><th>结论</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def code_section(code: str) -> str:
    unified = load_csv(REPORT_DIR / f"{code}_unified_prediction.csv")
    risk = load_csv(REPORT_DIR / f"{code}_trend_risk.csv")
    decisions = load_csv(REPORT_DIR / f"{code}_validation_gated_decision.csv")
    monthly = load_csv(REPORT_DIR / f"{code}_selected_model_predictions.csv")
    summary_path = REPORT_DIR / f"{code}_single_etf_forecast_summary.md"

    if unified.empty:
        return f'<section id="etf-{code}" class="panel"><h2>{html.escape(code)}</h2><p>暂无数据。</p></section>'

    unified = unified[unified["etf_code"].astype(str) == code]
    if unified.empty:
        return f'<section id="etf-{code}" class="panel"><h2>{html.escape(code)}</h2><p>暂无该 ETF 的预测行。</p></section>'

    row = unified.iloc[0]
    if not risk.empty and "etf_code" in risk:
        risk = risk[risk["etf_code"].astype(str) == code]
    risk_row = risk.iloc[0] if not risk.empty else row
    name = str(row.get("etf_name", code))
    risk_level = str(risk_row.get("risk_level", row.get("risk", "N/A")))
    trend = str(risk_row.get("trend_label", row.get("trend", "N/A")))
    alerts = str(risk_row.get("alerts", row.get("alerts", "")))
    report = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""

    cards = "".join(
        [
            metric_card("最新价格", num(risk_row.get("close", None), 3), "muted", f"数据日 {row.get('date', 'N/A')}"),
            metric_card("7天预测", pct(row.get("predicted_7d_return", None)), css_class(row.get("predicted_7d_return", None))),
            metric_card("30天预测", pct(row.get("predicted_30d_return", None)), css_class(row.get("predicted_30d_return", None))),
            metric_card("60天预测", pct(row.get("predicted_60d_return", None)), css_class(row.get("predicted_60d_return", None))),
            metric_card("风险等级", risk_level, "bad" if risk_level == "HIGH" else "warn" if risk_level == "MEDIUM" else "good", trend),
            metric_card("近60日涨幅", pct(row.get("return_60d", None)), css_class(row.get("return_60d", None)), "60日最大回撤 " + pct(row.get("max_drawdown_60d", None))),
        ]
    )
    return f"""
    <section id="etf-{html.escape(code)}" class="panel">
      <div class="section-head">
        <div>
          <p class="eyebrow">ETF {html.escape(code)}</p>
          <h2>{html.escape(name)}</h2>
        </div>
        <a class="back-link" href="#top">回到顶部</a>
      </div>
      <div class="metrics">{cards}</div>
      <div class="alert-box"><strong>风险预警：</strong>{html.escape(alerts if alerts and alerts != 'nan' else '暂无特殊预警')}</div>
      <div class="content-grid">
        <article class="card wide">
          <h3>历史验证</h3>
          {svg_monthly_chart(monthly)}
        </article>
        <article class="card wide">
          <h3>未来两个月路径</h3>
          {svg_future_path(row, decisions)}
        </article>
        <article class="card">
          <h3>验证闸门</h3>
          {table_from_decisions(decisions)}
        </article>
        <article class="card report">
          <h3>中文研究报告</h3>
          {markdown_to_html(report)}
        </article>
      </div>
    </section>
    """


def build_page(codes: Iterable[str]) -> str:
    codes = list(codes)
    nav = "".join(f'<a href="#etf-{html.escape(code)}">{html.escape(code)}</a>' for code in codes)
    sections = "\n".join(code_section(code) for code in codes)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ETF 量化研究看板</title>
  <style>
    :root {{ --bg:#f5f5f7; --panel:#fff; --text:#1d1d1f; --muted:#6e6e73; --line:#d8d8d2; --blue:#0071e3; --green:#18794e; --red:#b42318; --amber:#a15c00; }}
    * {{ box-sizing:border-box; }}
    html {{ scroll-behavior:smooth; }}
    body {{ margin:0; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","Segoe UI",Arial,sans-serif; }}
    .shell {{ max-width:1180px; margin:0 auto; padding:36px 24px 72px; }}
    header {{ text-align:center; padding:26px 0 24px; }}
    .eyebrow {{ color:var(--muted); font-size:14px; margin:0 0 8px; }}
    h1 {{ margin:10px 0 12px; font-size:clamp(34px,6vw,64px); line-height:1.04; font-weight:760; letter-spacing:0; }}
    h2 {{ margin:0; font-size:clamp(26px,4vw,42px); letter-spacing:0; }}
    h3 {{ margin:0 0 14px; font-size:20px; }}
    .sub {{ max-width:820px; margin:0 auto; color:var(--muted); font-size:18px; line-height:1.55; }}
    .nav {{ display:flex; flex-wrap:wrap; gap:10px; justify-content:center; margin:24px 0 0; }}
    .nav a,.back-link {{ border:1px solid var(--line); background:#fff; color:var(--text); border-radius:999px; min-height:38px; padding:9px 16px; text-decoration:none; font-weight:650; }}
    .panel {{ margin-top:24px; padding:26px; background:rgba(255,255,255,.78); border:1px solid var(--line); border-radius:28px; box-shadow:0 18px 60px rgba(0,0,0,.06); }}
    .section-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:18px; margin-bottom:20px; }}
    .metrics {{ display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:12px; }}
    .metric-card,.card {{ background:var(--panel); border:1px solid #e5e5df; border-radius:20px; padding:18px; }}
    .label {{ color:var(--muted); font-size:13px; margin-bottom:8px; }}
    .value {{ font-size:28px; font-weight:760; letter-spacing:0; }}
    .subline {{ margin-top:7px; color:var(--muted); font-size:13px; min-height:18px; }}
    .good {{ color:var(--green); }} .bad {{ color:var(--red); }} .warn {{ color:var(--amber); }} .muted {{ color:var(--muted); }}
    .alert-box {{ margin-top:14px; padding:14px 16px; border-radius:16px; background:#fff7ed; color:#7c2d12; line-height:1.5; }}
    .content-grid {{ display:grid; grid-template-columns:1.1fr .9fr; gap:14px; margin-top:14px; align-items:start; }}
    .wide {{ grid-column:1 / 2; }}
    .report {{ grid-column:2 / 3; grid-row:1 / span 3; max-height:1050px; overflow:auto; line-height:1.6; }}
    .report h3 {{ margin:18px 0 8px; }} .report p,.report li {{ color:var(--muted); }}
    table {{ width:100%; border-collapse:collapse; font-size:14px; }}
    th,td {{ text-align:left; padding:10px 8px; border-bottom:1px solid #e9e9e5; }}
    th {{ color:var(--muted); font-weight:650; }}
    .chart {{ width:100%; height:auto; display:block; }}
    .grid-lines line {{ stroke:#e5e5ea; }} .grid-lines text,.x-label,.legend,.price-label {{ fill:#6e6e73; font-size:13px; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif; }}
    .zero {{ stroke:#8e8e93; stroke-dasharray:5 5; }}
    rect.pos {{ fill:#1d1d1f; }} rect.neg {{ fill:#c7c7cc; }}
    .pred-line {{ fill:none; stroke:var(--blue); stroke-width:3; stroke-linejoin:round; stroke-linecap:round; }}
    .pred-dot,.future-dot {{ fill:#fff; stroke:var(--blue); stroke-width:2; }}
    .future-band {{ fill:rgba(0,113,227,.13); }}
    .empty-chart {{ min-height:220px; display:grid; place-items:center; color:var(--muted); }}
    .notice {{ margin-top:24px; color:var(--muted); font-size:13px; line-height:1.6; text-align:center; }}
    @media (max-width:980px) {{ .metrics,.content-grid {{ grid-template-columns:1fr; }} .wide,.report {{ grid-column:auto; grid-row:auto; }} .section-head {{ flex-direction:column; }} }}
  </style>
</head>
<body>
  <main id="top" class="shell">
    <header>
      <p class="eyebrow">SSE Tech ETF 30-60 Day Rotation Model · 纯静态公开版</p>
      <h1>ETF 量化研究看板</h1>
      <p class="sub">这是可分享的缓存研究结果页：无需脚本也能打开，适合 html2link。实时输入任意 ETF 并调用东方财富/AkShare 更新数据，需要部署后端服务。</p>
      <nav class="nav" aria-label="ETF 快速跳转">{nav}</nav>
    </header>
    {sections}
    <p class="notice">风险提示：本页面只展示量化研究输出，不构成投资建议，不代表确定收益。模型结果应与风险、流动性、估值、市场环境一起看。</p>
  </main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--codes", nargs="+", default=["515880", "588030", "159530", "588200"])
    parser.add_argument("--output", default="reports/share/etf_quant_public_static.html")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_page(args.codes), encoding="utf-8")
    print(f"Wrote {output} with {len(args.codes)} ETF sections.")


if __name__ == "__main__":
    main()
