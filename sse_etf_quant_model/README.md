# SSE Tech ETF 30-60 Day Rotation Model

面向中国 A 股 ETF 的量化研究、预测、回测和 AI 投研解释 MVP。系统重点支持科技行业 ETF 研究，但 ETF 池、benchmark、行业分类、模型参数、回测参数都由 YAML 配置驱动，不写死任何 ETF 代码。

> Risk Notice: 本项目只用于量化研究和系统原型验证，不是投资建议系统，不连接实盘交易，不代表确定收益。

## 项目结构

```text
sse_etf_quant_model/
├── config/                  # ETF 池、benchmark、模型、特征、回测配置
├── data/
│   ├── raw/                 # 本地 CSV / Parquet 日行情
│   ├── processed/           # 清洗后数据
│   ├── features/            # master_table 输出
│   └── external/            # 宏观、估值、文本等外部数据预留
├── notebooks/               # 数据检查、特征、训练、回测分析 notebook 占位
├── reports/
│   ├── backtest/            # backtest_report.csv、组合权重、净值图
│   ├── predictions/         # prediction_report.csv
│   ├── single_etf/          # 任意单 ETF 预测、验证和风险报告
│   └── model_evaluation/    # model_evaluation_report.csv
├── src/
│   ├── data_loader/         # 行情、宏观、估值数据读取和 mock
│   │   └── providers/       # local_file / akshare / mock 数据源适配层
│   ├── features/            # 趋势、波动、流动性、相对基准、LLM mock 特征
│   ├── labels/              # 未来 30/60 日收益、超额收益、排名标签
│   ├── models/              # baseline、RandomForest/fallback、预测排序
│   ├── portfolio/           # 等权、波动率倒数、分数加权和约束
│   ├── risk/                # 回撤、波动率、Sharpe、Sortino、Calmar、过滤器
│   ├── backtest/            # 周/月调仓、成本滑点、净值和指标
│   ├── llm_agent/           # 新闻、政策、研报、风险事件、报告 Agent 接口预留
│   ├── reports/             # CSV、Markdown、图表报告生成
│   └── utils/               # 配置读取、日志、日期工具
├── tests/                   # 基础单元测试
└── main.py                  # CLI 入口：train / predict / backtest / report
```

## 配置文件

- `config/etf_pool.yaml`: ETF code、name、exchange、industry、category、is_active、start_date、notes。
- `config/benchmark.yaml`: 支持 `single` 或 `multi` benchmark，primary 和 alternatives 都可配置。
- `config/model_config.yaml`: 预测周期、模型类型、target 类型、训练区间、walk-forward 方法、特征列表和随机种子。
- `config/backtest_config.yaml`: 调仓频率、Top N、单 ETF 权重、行业权重、总仓位、交易成本、滑点、现金配置和风控阈值。
- `config/feature_config.yaml`: 收益、波动率、均线、回撤、相对基准、流动性窗口。
- `config/data_config.yaml`: 数据源、缓存目录、下载日期、质量检查阈值和报告路径。

## 数据输入

第一阶段使用 pandas DataFrame。将本地 ETF 日行情 CSV 或 Parquet 放到 `data/raw/`。最低必需列：

```text
date, etf_code, open, high, low, close, volume, amount
```

推荐完整列：

```text
date, etf_code, etf_name, exchange, industry,
open, high, low, close, volume, amount,
nav, premium_discount_rate, shares_outstanding
```

如果 `data/raw/` 为空，系统会自动生成 deterministic mock 数据，方便从 0 跑通管线。mock 数据只用于工程验证，不用于研究结论。

## 数据源适配层

系统核心不直接绑定东方财富、AkShare、Wind 或本地文件。所有数据源都通过 provider 标准化为同一张 `etf_daily_price` 表。

当前 provider：

- `local_file`: 从 `data/raw/` 读取 CSV / Parquet。
- `mock`: 生成 deterministic mock 数据，用于管线验证。
- `akshare`: 可选接入 AkShare 的 ETF 历史行情接口，适合快速研究原型。AkShare 本身不是本项目的强依赖，接口变化时只需要维护 provider 层。

下载或缓存数据：

```bash
python3 scripts/download_etf_data.py \
  --source mock \
  --output data/raw/mock_etf_daily_price.csv
```

如果安装了 AkShare，可以尝试：

```bash
python3 scripts/download_etf_data.py \
  --source akshare \
  --start-date 2020-01-01 \
  --output data/raw/etf_daily_price.csv
```

每次下载会生成：

- `reports/data_quality_report.csv`
- `reports/data_quality_summary.md`

## 每日趋势、数据更新与风险监控

生成当前数据中所有 ETF 的 5 日、20 日、30 日、60 日趋势和风险预警：

```bash
python3 scripts/generate_etf_monitor_report.py \
  --data-dir data/processed_split_adjusted
```

输出：

- `reports/monitor/etf_trend_risk_report.csv`
- `reports/monitor/etf_trend_risk_report.md`

如果要监控不止当前 3 个候选 ETF，可以维护 `config/monitor_universe.yaml` 并下载更大的历史池：

```bash
python3 scripts/download_monitor_universe.py \
  --source akshare \
  --output data/monitor_universe/etf_daily_price.csv

python3 scripts/generate_etf_monitor_report.py \
  --data-dir data/monitor_universe
```

拉取全市场 ETF 当日快照：

```bash
python3 scripts/fetch_etf_spot_snapshot.py
```

安全更新历史数据：

```bash
python3 scripts/daily_update_data.py
```

该脚本通过 AkShare/东方财富口径拉取 ETF 历史行情，并重建分拆修正数据。如果接口失败或返回行数过少，会保留旧数据，不会覆盖成空文件。

## 安装

推荐 Python 3.10+。

```bash
cd /Users/lvkris/Documents/量化/sse_etf_quant_model
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

LightGBM / XGBoost 是后续可选依赖；当前 MVP 默认使用 sklearn RandomForest。如果运行环境没有 sklearn，代码会退化成简单统计 fallback，保证 CLI 能完成 smoke run。

## 运行

```bash
python3 main.py \
  --config config/model_config.yaml \
  --etf-pool config/etf_pool.yaml \
  --benchmark config/benchmark.yaml \
  --mode backtest
```

也可以单独运行：

```bash
python3 main.py --mode train
python3 main.py --mode predict
python3 main.py --mode backtest
python3 main.py --mode report
```

输出文件：

- `data/features/master_table.parquet` 或 `data/features/master_table.csv`
- `reports/predictions/prediction_report.csv`
- `reports/backtest/backtest_report.csv`
- `reports/backtest/portfolio_weights.csv`
- `reports/backtest/nav_chart.png`，如果未安装 matplotlib 会生成 `nav_chart.txt`
- `reports/model_evaluation/model_evaluation_report.csv`
- `reports/strategy_summary.md`

## 任意单 ETF 预测

今天的研究流程已经固化成 `scripts/predict_single_etf.py`。以后只要历史数据里有这个 ETF 代码，就可以直接跑统一管线：

```bash
python3 scripts/predict_single_etf.py \
  --etf 515880 \
  --data-dir data/processed_split_adjusted \
  --output-dir reports/single_etf
```

它会自动完成：

- 数据质量检查。
- 临时把目标 ETF 加入研究池。
- 生成 7/30/60 交易日预测。
- 生成目标 ETF 的月度专项模型。
- 用历史月份做样本外准确性验证。
- 用 7/30/60 交易日标签可得性约束做 walk-forward 检验。
- 输出趋势、波动和风险预警。
- 生成统一 Markdown 总结。

主要输出：

- `reports/single_etf/{ETF}_single_etf_forecast_summary.md`
- `reports/single_etf/{ETF}_unified_prediction.csv`
- `reports/single_etf/{ETF}_historical_accuracy_summary.md`
- `reports/single_etf/{ETF}_horizon_walk_forward_summary.md`
- `reports/single_etf/{ETF}_trend_risk.csv`

模型纪律：

- 只用样本外结果评价模型，不用训练集准确率自我安慰。
- 不承诺未来收益确定性；追求的是滚动验证下更高的方向命中率、更低误差和更可控风险。
- `80%+` 只能用于滚动校准后的少数高置信信号，不能包装成全覆盖准确率。
- 新增特征必须改善 walk-forward 验证，或者明显提升风险解释能力，否则不进入主模型。

## 轻量本地前端

启动浏览器工具：

```bash
python3 scripts/serve_single_etf_dashboard.py --port 8765
```

打开：

```text
http://127.0.0.1:8765
```

页面里输入 ETF code 和数据目录，点击 `Run Forecast`。它调用的还是同一套 `run_single_etf_prediction_pipeline`，输出会同步写到 `reports/single_etf/`。

页面会展示：

- 7D / 30D / 60D Forecast。
- 当前趋势和风险预警。
- 最近 24 个月真实月度收益率 vs 样本外预测月度收益率。
- 7/30/60 样本外验证闸门。
- 中文研究报告。

## 公开动态网站部署

`html2link.dev` 只能托管 HTML / ZIP / PDF 等静态文件，适合分享某一次报告快照；它不能运行 Python 模型，也不能让别人输入 ETF 后实时训练和预测。

要做成“别人输入 ETF 代码就可以 Run”的网站，必须运行 Python 后端。当前项目已经支持两种方式：

### 本地动态网站

```bash
python3 scripts/serve_single_etf_dashboard.py --host 127.0.0.1 --port 8765
```

打开 `http://127.0.0.1:8765`。如果目标 ETF 不在本地数据中，Web API 会在 `ETF_WEB_ENABLE_AKSHARE_FETCH=1` 时尝试通过 AkShare/东方财富口径补拉该 ETF 和 benchmark 的历史数据。

### 云部署

Docker 部署：

```bash
docker build -t sse-etf-quant-web .
docker run --rm -p 8765:8765 \
  -e HOST=0.0.0.0 \
  -e PORT=8765 \
  -e ETF_WEB_ENABLE_AKSHARE_FETCH=1 \
  sse-etf-quant-web
```

支持 Render / Railway / Fly.io / Heroku 风格平台：

- `Dockerfile`: Docker 平台入口。
- `Procfile`: `web: python scripts/serve_single_etf_dashboard.py --host 0.0.0.0 --port $PORT`
- 健康检查：`/api/health`

生产环境建议：

- 使用固定云服务器或命名 Cloudflare Tunnel，不依赖临时 tunnel。
- 给 `/api/predict` 增加访问频率限制，因为每次预测会运行模型和历史验证。
- 每日收盘后运行 `scripts/daily_update_data.py` 更新本地缓存。
- 对外展示继续保留“研究结果，不构成投资建议”的风险提示。

## MVP 模型逻辑

Baseline score:

```text
final_score =
0.30 * relative_strength_score
+ 0.25 * trend_score
+ 0.15 * liquidity_score
+ 0.10 * industry_momentum_score
+ 0.10 * valuation_score
+ 0.10 * llm_industry_prosperity_score
- 0.20 * risk_score
```

Tree model:

- 回归：`future_7d_excess_return_vs_benchmark`
- 回归：`future_30d_excess_return_vs_benchmark`
- 回归：`future_60d_excess_return_vs_benchmark`
- 分类：`future_7d_outperform_benchmark_label`
- 分类：`future_30d_outperform_benchmark_label`
- 分类：`future_60d_outperform_benchmark_label`

Single ETF horizon model:

- 针对 7/30/60 交易日分别做 walk-forward 验证。
- 候选算法包括 historical median、momentum proxy、Ridge、GradientBoosting、RandomForest、ExtraTrees。
- 每个周期只采用样本外验证分数更稳的模型。
- 如果命中率、样本数或误差不过关，预测会被验证闸门标为低置信。

Ranking MVP:

- 按预测超额收益 / `predicted_score` 排名。

## 回测设计

- 支持 weekly / monthly 调仓。
- 每个调仓日使用当日可得特征进行排序，默认信号在下一交易日生效，避免同日收益泄漏。
- 组合支持 equal weight、volatility inverse、score weighted。
- 回测考虑 transaction cost 和 slippage。
- 输出累计收益、年化收益、年化波动率、Sharpe、Sortino、Calmar、最大回撤、胜率、换手率、超额收益和信息比率。

`config/backtest_config.yaml` 中的 `signal_model` 支持：

- `baseline`: 使用可解释规则评分，稳定快速。
- `walk_forward_tree`: 每个调仓日只使用已完整实现 30/60 日标签的历史样本训练模型，再预测当期 ETF 排名。

## 重要研究约束

- ETF 池和 benchmark 必须来自 YAML。
- 不写死 `515800`，它只是示例代码。
- 标签使用未来数据生成，但训练/回测特征不引用未来标签。
- 时间序列训练不能随机切分。
- 当前 LLM、宏观和估值特征为接口与 mock，占位等待真实数据源和 Agent 接入。

## 下一步

1. 接入真实复权 ETF 行情、NAV、份额、溢折价和指数估值数据。
2. 将 AkShare provider 扩展为更完整的东方财富字段映射和错误重试机制。
3. 增加 RankIC、分层收益、行业暴露、换手归因和特征重要性报告。
4. 接入新闻、政策、研报、产业景气度和风险事件 LLM Agent。
5. 增加数据质量校验、缓存、数据库层和 API 服务。
