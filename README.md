# stock-panel-data

股票面板的数据层：每天产出一个 `out/today.json`，面板直接读这个文件的 raw 地址，不再经过多层中转。

## 目录结构

```
panel/            取数、点位/打分/去重、模型调用、每日任务、交易日历
data/             watchlist.txt、trading_calendar.csv、industry_sw.csv、grade_state.json
out/              today.json、history.jsonl、scorecard.json（由每日任务提交回仓库）
tests/            pytest 测试，全部离线（合成数据 + mock，不发真实请求）
scripts/          update_industry_map.py（每月更新申万行业表）
.github/workflows/ daily.yml（工作日三次触发）、monthly.yml（每月更新行业表）
```

## 数据流

新浪快照 → 硬筛 → 5 因子打分 → 去重选 3 只 → 自选规则分 → 一次模型调用 → `today.json` → 成绩单回算

5 个因子：价值（PE/PB）、流动性（成交额）、动量（20/60 日涨幅）、活跃度（量比、换手）、稳定性（波动率）。去重规则：申万一级每行业 1 只，60 日收益率相关度 > 0.8 只留分高的。

## 本地运行

```bash
pip install -r requirements.txt
python -m panel.daily [--no-llm] [--date YYYY-MM-DD]
```

测试：

```bash
pip install -r requirements-dev.txt
pytest tests/
```

## 环境变量

| 变量 | 说明 |
|---|---|
| `LLM_CUSTOM_API_KEY` | 模型调用密钥，走仓库 Secret；缺失时降级为只出规则分，不报错 |
| `LLM_CUSTOM_BASE_URL` | 默认 `https://api.happykai.cn/v1` |
| `LLM_CUSTOM_MODEL` | 默认 `gpt-6.2-sol` |

## 交易日历

`data/trading_calendar.csv`：2026 年来自 exchange-calendars 的 XSHG（242 个交易日），2027 年按国务院国办发明电〔2026〕10 号（249 个交易日）。

## 安全

不要把任何密钥、token 写进代码、日志或报告。密钥只走仓库 Secret 或环境变量。
