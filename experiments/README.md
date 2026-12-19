# experiments/ — W4 验证与 RSI 实验

所有命令在仓库根目录用 `uv run python -m experiments.<module>` 运行（不要直接用系统 Python）。
**阶段 A / 阶段 B（E2–E5）只读 train（events + train flag），绝不读 `test.flag` / `oot.flag`**；
OOT 读取预算剩 1 次，只由 `experiments/final_oot_read.py --execute` 在最终里程碑读一次。
实验设计、判据与诚实边界见 [`docs/validation_plan.md`](../docs/validation_plan.md)。

## 依赖与前置

```sh
uv sync                                  # Python 3.12 + 依赖
uv run python -m agentxgb.data --split train   # 确认 .cache/events_train.parquet 存在
```

特征缓存写到 `.cache/w4/`（gitignored，可随时重建）；W3 OOF / namer 缓存写到 `.cache/agentxgb/`。

## 阶段 A（已执行）

```sh
# E6 独立稳固性读数（OOF vs in-sample、审计三问、head/torso/tail、漂移、功效表）
uv run python -m experiments.exp_robustness
#   -> results/validation_stage_a.json  （人读报告：reports/validation_notes_stage_a.md）
#   首次会构建/缓存 train 4 个时间窗变体特征并做 W1 parity 校验（~12s）；
#   bootstrap 约 5–6 分钟。可加 --build-only 只建缓存、--skip-parity 跳过 W1 重建。

# E1 压缩损失闸门（教师 B2b OOF -> 标签桩学生，10/20/30/40 标签曲线）
uv run python -m experiments.exp_compression
#   -> results/gates_compression.json （人读报告：reports/gates_compression.md）

# E2 机械预演（surrogate，非正式闸门）
uv run python -m experiments.exp_calibration_surrogate
```

## 阶段 B（W3 生长核心落地后，2026-12-20 已执行）

```sh
# 机制闸门（train only）：
uv run python -m experiments.exp_e2_calibration        # E2 -> results/gates_calibration.json（~9 min，含每候选 paired_delta）
uv run python -m experiments.exp_e3_semantic_control   # E3 -> results/gates_semantic_control.json（~30s）

# 生长验证（E4）：B3 vs B0/B1/B2b、真实 DSH namer 生长循环、审计三问、分层
uv run python -m experiments.exp_e4_growth
#   -> results/validation_e4_growth.json + results/validation_e4_growth_loop_*/ + results/validation_e4_case_library.jsonl

# RSI 可行性（E5）：
uv run python -m experiments.exp_e5_rsi                # -> results/validation_e5_rsi.json

# 最终模型 B3 的稳健性补充（R1/R4）：
uv run python -m experiments.exp_e6_robustness         # -> results/validation_e6_robustness.json

# 最终里程碑（OOT/test 各只读一次；预算仅剩 1 次 OOT）：
uv run python -m experiments.final_oot_read --dry-run  # 建 test/oot 特征缓存 + 校验，不读 flag
uv run python -m experiments.final_oot_read --execute  # 单次读取 -> results/final_oot_read.json（重复执行会被拒绝）
```

阶段 A 的骨架（`run_gates.py` / `run_growth_validation.py` / `run_rsi.py`）保留为接口与合成 wiring 自检
（`uv run python -m experiments.run_gates smoke` / `run_rsi smoke`）；正式实验用上面的 `exp_e*` 脚本。

## 模块一览

| 文件 | 作用 |
|---|---|
| `common.py` | 常量（冻结超参/种子/vocab）、train 标签与折、OOF 拟合、特征缓存、时间窗过滤 |
| `features.py` | 与 `agentxgb.baselines` 逐位一致的**按事件流**特征构造（用于缩短窗口 / 末月漂移） |
| `w3common.py` | 阶段 B 桥接：W3 种子 taxonomy/incidence/B3 特征、结果压缩、单模型 AUC bootstrap |
| `exp_robustness.py` | 阶段 A E6：OOF 复核、审计 Q1–Q3、分层、漂移 PSI、功效表 |
| `exp_compression.py` | 阶段 A E1：教师 B2b（train OOF）→ 标签桩加法模型压缩曲线 |
| `exp_calibration_surrogate.py` | 阶段 A E2 机械预演（非正式闸门） |
| `exp_e2_calibration.py` | 阶段 B 正式 E2：nested（主）+ oof（对照）Spearman 校准 + DSH namer probe |
| `exp_e3_semantic_control.py` | 阶段 B 正式 E3：种子语义分裂 + 异质性/矿工候选 vs 同基数对照 |
| `exp_e4_growth.py` | 阶段 B E4：B3 重算 + 真实 DSH 生长循环 + 审计三问 + 分层 |
| `exp_e5_rsi.py` | 阶段 B E5：RSI 过程指标 / 元层 feasibility / 裁判先行 / 回滚演练 |
| `exp_e6_robustness.py` | 阶段 B E6：B3 的用户不相交（OOF）、多 seed 噪声、末月漂移 PSI/压力测试 |
| `final_oot_read.py` | 最终里程碑：`--dry-run` / `--execute`（唯一一次 OOT/test 读取 + 用户不相交探针） |
| `run_gates.py` / `run_growth_validation.py` / `run_rsi.py` | 阶段 A 骨架函数（门禁/元层工具 + 合成 wiring 自检） |

## 纪律

- 指标/CI 只用 `agentxgb.evaluation`（`docs/metrics.md` v1 冻结：2 折 `StratifiedKFold(2, shuffle, 42)`、XGB 固定超参、配对 bootstrap `B≥2000`、seed `20261220`）。
- `docs/metrics.md` 的阈值、定义、种子、切分**不改**；实验级判据写在 `docs/validation_plan.md`（预注册）。
- 任何脚本都不得读取 `test.flag` / `oot.flag` 参与特征、词表、规则、超参选择。
