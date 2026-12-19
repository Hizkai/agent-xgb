# agent-xgb

Agent 借鉴 XGBoost 原理自动生长语义打标体系，并在 CERT r5.2 insider-threat URL 数据上验证。
方法文档：`~/.orca/bots/orca/research/xgb-tagging-idea/method.md`（v1 终稿）。

**评价指标与统计协议（冻结预注册）见 [`docs/metrics.md`](docs/metrics.md) —— RSI 裁决的唯一依据。**
基线结果：[`reports/baseline.md`](reports/baseline.md) / `results/baseline.json`。

## 用 uv 运行

依赖由 [uv](https://docs.astral.sh/uv/) 管理（`pyproject.toml` + `uv.lock`，src 布局，包名 `agentxgb`，Python ≥ 3.11）。

```sh
# 0) 安装 uv（若没有）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 1) 同步环境（uv 会按 .python-version 自动取 Python 3.12）
uv sync

# macOS 额外一步：XGBoost 需要 OpenMP 运行时
brew install libomp

# 2) 测试
uv run pytest

# 3) 构建事件缓存（解析 ~5800 万条 URL 事件到 .cache/，不提交）
uv run python -m agentxgb.data --split all --stats          # 增量：已有缓存则跳过
uv run python -m agentxgb.data --split train --rebuild      # 强制重建

# 4) 跑基线（B0 结构 / B1 场景种子规则 / B2b Top-200 host 词袋 + XGBoost）
uv run python -m agentxgb.baselines
```

任何脚本都用 `uv run python ...` / `uv run pytest ...` 执行，不要直接用系统 Python。
新增依赖：`uv add <pkg>`（dev 依赖 `uv add --dev <pkg>`），提交 `pyproject.toml` 与 `uv.lock`。

## 数据（只读）

`/Users/hizkai/orca/agent-xgb/CERT_R52/`（可用环境变量 `AGENTXGB_DATA_DIR` 覆盖；缓存目录 `AGENTXGB_CACHE_DIR`）。
列：`sample_id`, `urls`（`~` 分隔）, `timestamps`（与 urls 逐位对齐）, `flag`。见数据集内 `DATA_SCHEMA.md`。

| split | 窗口 | 行 | 正例 | 角色 |
|---|---|---|---|---|
| train | 2010-01~08 | 2000 | 99 | 拟合 + 内部 2 折 OOF 做 select |
| test | 2010-09 | 1910 | 86 | holdout，只给评估器，只报聚合 |
| oot | 2010-10~2011-06 | 1888 | 76 | North Star 报告集，全项目只读 2 次 |

**防泄漏纪律**：test/oot 的 `flag` 只允许评估器在打分后读取；特征/词表/规则/超参一律只在 train 上拟合。
事件缓存不含 flag；`data.load_split` 默认不带标签。

## 代码布局

```
src/agentxgb/
  data.py        # parquet → 事件(sample_id, ts, host, path)，缓存/聚合/词表/session 切分
  evaluation.py  # 冻结指标 + 配对 bootstrap CI（W3/W4 必须复用，勿自写指标）
  baselines.py   # B0/B1/B2b 特征与训练协议
tests/           # pytest（合成夹具 + 真实数据冒烟）
docs/metrics.md  # 指标预注册 v1（冻结）
results/         # baseline.json（机器可读）
reports/         # baseline.md（人读报告）
```

W2 负责 `dsh/`、`scripts/dsh_*`、`src/agentxgb/dsh_agents.py`、`docs/dsh.md`（DeepSeek harness preset/plugin）；
W3/W4 下一阶段接入生长算法与验证实验。