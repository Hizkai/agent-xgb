# experiments/ — W4 验证与 RSI 实验

所有命令在仓库根目录用 `uv run python -m experiments.<module>` 运行（不要直接用系统 Python）。
**阶段 A 只读 train（events + train flag），绝不读 `test.flag` / `oot.flag`**；OOT 读取预算剩 1 次，只留给最终 Go/No-Go。
实验设计、判据与诚实边界见 [`docs/validation_plan.md`](../docs/validation_plan.md)。

## 依赖与前置

```sh
uv sync                                  # Python 3.12 + 依赖
uv run python -m agentxgb.data --split train   # 确认 .cache/events_train.parquet 存在
```

特征缓存写到 `.cache/w4/`（gitignored，可随时重建）。

## 阶段 A（现已可运行）

```sh
# 1) 独立稳固性读数（E6：OOF vs in-sample、审计三问、head/torso/tail、漂移、功效表）
uv run python -m experiments.exp_robustness
#   -> results/validation_stage_a.json  （人读报告：reports/validation_notes_stage_a.md）
#   首次会构建/缓存 train 4 个时间窗变体特征并做 W1 parity 校验（~12s）；
#   bootstrap 约 5–6 分钟。可加 --build-only 只建缓存、--skip-parity 跳过 W1 重建。

# 2) 压缩损失闸门（E1：教师 B2b OOF -> 标签桩学生，10/20/30/40 标签曲线）
uv run python -m experiments.exp_compression
#   -> results/gates_compression.json （人读报告：reports/gates_compression.md）
#   约 1 分钟（含 4 次 B=2000 配对 bootstrap）。

# 3) 测试
uv run pytest tests/test_rsi.py -q
```

## 阶段 B（W3 生长核心落地后）

```sh
# 查看 W3 模块是否就绪
uv run python -m experiments.run_gates status
uv run python -m experiments.run_growth_validation --status
uv run python -m experiments.run_rsi status

# 机制闸门：
uv run python -m experiments.run_gates calibration         # E2 -> results/gates_calibration.json
uv run python -m experiments.run_gates semantic-control    # E3 -> results/gates_semantic_control.json
uv run python -m experiments.run_gates smoke               # 仅合成 wiring 自检（不是闸门证据）

# 生长循环验证（E4）：B3 vs B1/B2b，G1–G5 门 + 两折方向 + 审计三问
uv run python -m experiments.run_growth_validation

# RSI（E5）：
uv run python -m experiments.run_rsi smoke                 # 合成 wiring 自检
uv run python -m experiments.run_rsi meta-layer proposals.json
```

`run_gates.py` / `run_growth_validation.py` / `run_rsi.py` 里已写好不依赖 W3 的门禁与统计函数
（`rsi.check_gates`、`gate_report_for_pair`、`run_gate_suite`、`rsi.meta_layer_eval`），
依赖 W3 的数据装载点均以 `TODO(stage B)` 标明。

## 模块一览

| 文件 | 作用 |
|---|---|
| `common.py` | 常量（冻结超参/种子/vocab）、train 标签与折、OOF 拟合、特征缓存、时间窗过滤 |
| `features.py` | 与 `agentxgb.baselines` 逐位一致的**按事件流**特征构造（用于缩短窗口 / 末月漂移） |
| `exp_robustness.py` | E6：OOF 复核、审计 Q1–Q3、分层、漂移 PSI、功效表 |
| `exp_compression.py` | E1：教师 B2b（train OOF）→ 标签桩加法模型压缩曲线 |
| `run_gates.py` | 阶段 B：E2 校准（Spearman）+ E3 语义 vs 同基数对照（骨架） |
| `run_growth_validation.py` | 阶段 B：E4 B3 vs B1/B2b 门禁与审计（G1–G5 具体实现 + 装载 TODO） |
| `run_rsi.py` | 阶段 B：E5 元层 LOO AUC、裁判校准、过程指标、RSI feasibility 边界 |

## 纪律

- 指标/CI 只用 `agentxgb.evaluation`（`docs/metrics.md` v1 冻结：2 折 `StratifiedKFold(2, shuffle, 42)`、XGB 固定超参、配对 bootstrap `B≥2000`、seed `20261220`）。
- `docs/metrics.md` 的阈值、定义、种子、切分**不改**；实验级判据写在 `docs/validation_plan.md`（预注册）。
- 任何脚本都不得读取 `test.flag` / `oot.flag` 参与特征、词表、规则、超参选择。
