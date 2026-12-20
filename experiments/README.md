# experiments/ — 全项目实验模块（Phase 1 + campaign v2 + Phase 2 campaign2）

所有命令在仓库根目录用 `uv run python -m experiments.<module>` 运行（不要直接用系统 Python）。
三个阶段的实验目录：根目录（Phase 1，W4 验证与 RSI）、`campaign/`（campaign v2，合成 CERT resplit）、`campaign2/`（Phase 2，真实数据 Curlie + Civil Comments）。项目结项入口与最终结论见根 [`README.md`](../README.md)。

## Phase 1（W4 验证与 RSI，已交付 No-Go）

**阶段 A / 阶段 B（E2–E5）只读 train（events + train flag），绝不读 `test.flag` / `oot.flag`**；
OOT 读取预算 **2/2 已用尽**（基线第 1 次 + `experiments/final_oot_read.py --execute` 最终第 2 次，重复执行会被拒绝）。
实验设计、判据与诚实边界见 [`docs/validation_plan.md`](../docs/validation_plan.md)；最终裁决见 [`reports/validation_report.md`](../reports/validation_report.md)。

### 依赖与前置

```sh
uv sync                                  # Python 3.12 + 依赖
uv run python -m agentxgb.data --split train   # 确认 .cache/events_train.parquet 存在
```

特征缓存写到 `.cache/w4/`（gitignored，可随时重建）；W3 OOF / namer 缓存写到 `.cache/agentxgb/`。

### 阶段 A（已执行）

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

### 阶段 B（W3 生长核心落地后，2026-12-20 已执行）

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

# 最终里程碑（OOT/test 各只读一次；预算 2/2 已用尽）：
uv run python -m experiments.final_oot_read --dry-run  # 建 test/oot 特征缓存 + 校验，不读 flag
uv run python -m experiments.final_oot_read --execute  # 已执行一次 -> results/final_oot_read.json（重复执行会被拒绝）
```

阶段 A 的骨架（`run_gates.py` / `run_growth_validation.py` / `run_rsi.py`）保留为接口与合成 wiring 自检
（`uv run python -m experiments.run_gates smoke` / `run_rsi smoke`）；正式实验用上面的 `exp_e*` 脚本。

### 模块一览（Phase 1）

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

## campaign/（campaign v2：合成 CERT resplit，PROTOCOL_V2 → V2.2，无 L 级宣称）

协议链 [`docs/campaign/PROTOCOL_V2.md`](../docs/campaign/PROTOCOL_V2.md) / V2.1 / V2.2；最终报告 [`reports/campaign_v2_final.md`](../reports/campaign_v2_final.md)。
读账本 `results/campaign_v2_read_ledger.jsonl` **3/3 已用尽**；`read3_final_confirm.py --execute` 勿重跑（`--resume-read3` 仅限在案的那次 harness-bugfix 恢复，见报告 §1.3）。结果在 `results/campaign/`。

| 模块组 | 文件 | 作用 |
|---|---|---|
| 真实性审计 | `auth_check.py` | 数据合成性审计（DATA_AUTHENTICITY：模板 URL/植入场景/标签结构） |
| EDA | `eda1_common.py` / `eda1_paths.py` / `eda1_hosts.py` / `eda1_labels.py` / `eda1_temporal.py` / `eda1_scan.py` / `eda1_run_all.py` | EDA_1：路径/host/标签/时间窗扫描 |
| 强基线 | `model1_run.py` / `model1_features.py` / `model1_extra.py` / `model1_finalize.py` | MODEL_1：T1/T2 强基线里程碑（read1） |
| 行为/结构特征 | `beh2_features.py` / `beh2_compact.py` / `beh2_compact_d1.py` / `beh2_eval.py` | FEATURES_2 / CANDIDATE_SEARCH_2：行为/EDA/struct 块 |
| 语义块 | `c3_explore.py` / `c3_evaluate.py` / `c3_signal_tests.py` / `c3_round2*.py` / `c3_round3*.py` / `semantics_v2.py` / `semantics_v2_block.py` | SEMANTICS_1–3：语义谓词探索/评估/冻结（含 DSH、mcw、fold-local 变体） |
| Round 3 发现 | `round3_candidates.py` / `round3_fill.py` / `round3_foldlocal.py` / `round3_paired_seeds.py` / `r3_d1.py` / `r3_u.py` | D1/U 轨候选与配对 seeds |
| 冻结 | `freeze_features.py` / `c4_baseline_freeze.py` / `c4_write_freeze.py` / `c4_recompute_d1.py` | read2 基线冻结 / 候选冻结（A5 签署） |
| 最终确认 | `read3_final_confirm.py` | read3 最终确认（`--dry-run` / `--execute`；冻结哈希/账本/门禁校验；B=5000） |

## campaign2/（Phase 2：真实数据 Curlie + Civil Comments，PROTOCOL_V3 + annex）

主协议 [`docs/campaign2/PROTOCOL_V3_draft.md`](../docs/campaign2/PROTOCOL_V3_draft.md)；最终报告 [`reports/campaign2/FINAL.md`](../reports/campaign2/FINAL.md)。
**test 预算**：Civil **1/1 已用尽**（`civil_test_confirm.py --execute` 会被账本/freeze 门禁拒绝，勿重跑）；Curlie **0/1 保留**（T1 PIVOT、T2 SKIP，见 `docs/campaign2/DECISIONS_R4.md`）。发现期只用 train/val；数据缓存 `.cache/campaign2/`（gitignored）；结果在 `results/campaign2/`。

| 模块组 | 文件 | 作用 |
|---|---|---|
| 数据搜寻 | `dataset_scout.py` / `quick_baselines.py` | C2 R1：8 候选实测 scouting（下载验证/基线探针）→ `scout_summary.json` / `quick_baselines.json` |
| 通用 harness | `harness.py` | 数据集无关基线 runner（PROTOCOL_V3 §3.2；toy digits/sms-spam 自检） |
| Curlie 数据/审计 | `curlie_data.py` / `curlie_audit_extra.py` | 下载/统一帧/退化审计（test 只读 domain 列）；品牌 stem/TLD-only 等补充审计 |
| Curlie 基线 | `curlie_baselines.py` | 基线家族（7 模型/15 配置；最强 B_char_lr val macro-F1 0.4473，provisional） |
| Curlie 门禁 | `curlie_harness.py` | 数据门/账本/freeze/checkpoint/确认路径（`dry-run` / `ledger-status` / `validate-freeze`） |
| Curlie 语义 | `curlie_semantic.py` / `curlie_semantic_exp.py` / `curlie_semantic_report.py` | 谓词库 v1/v1.1（a-priori）+ 探索读数 |
| Curlie 语义 v2 | `curlie_semantic_v2.py` / `curlie_semantic_v2_report.py` | 概念聚合 v2（resid_A/B/C，全量 train 2 折 OOF） |
| Curlie 残差 | `curlie_residual_exp.py` | 残差 v0（150k train 子集，200 树；Δmacro-F1 +0.00326） |
| Curlie 收尾敏感性 | `curlie_residual_v2exp.py` | **计划中、未运行**：full-train OOF / 嵌套词法对照 / 多 seed 收尾敏感性（CPU 让位 Civil 关键路径；DECISIONS_R4 §3 / FINAL §3.3 在案）。发现级 only，test 绝不读 |
| Civil 数据 | `civil_data.py` | val + train shard-0 下载（hf-mirror）+ train200k 分层样本（seed42）+ 审计；**不下载 test** |
| Civil 基线 | `civil_baselines.py` | 基线家族（7 模型/25 配置；最强 B_charword_sgd val toxAP 0.691110） |
| Civil OOF | `civil_oof.py` | C2' 官方 3 折 OOF（StratifiedKFold(3, seed42)，每折 133,333 行同配方重拟合） |
| Civil B_emb | `civil_bemb.py` | Model2Vec 静态句嵌入参考线（potion-base-32M/8M + LR；强制披露） |
| Civil 语义 | `civil_semantic.py` / `civil_semantic_base.py` / `civil_semantic_exp.py` / `civil_semantic_report.py` | a-priori 语义谓词系统 v1（59 列，看数据前写定）+ 发现读数 |
| Civil 语义补充 | `civil_semantic_supp.py` | 嵌套折内词法选择 / 同支撑随机 / 行置换 / seeds（43 组配对；崩溃后日志恢复披露见 FINAL §2.4） |
| Civil 备用块 | `civil_semantic_fallback.py` | 备用 26 列语义块（**未用于候选**，透明计数披露） |
| Civil 残差 | `civil_residual_exp.py` / `civil_residual_stronglex.py` | C4 残差候选（57 列，val ΔtoxAP +0.01785）+ 强挖掘词法对照复核 |
| Civil 冻结 | `civil_method_freeze.py` | method freeze 构建/校验（v1_2 `8b7eb17f…`；拒绝覆盖已有 freeze） |
| Civil test 去重 | `civil_test_dedup.py` | 读取前 label-free 精确去重（768 行移除 → 96,552；哈希入注册） |
| Civil test 确认 | `civil_test_confirm.py` | pristine test 一次确认执行器（`--dry-run` / `--execute`；账本先行 + freeze→read ≥60min + checkpoint；预算 1/1 已用尽） |
| Civil 确认报告 | `civil_test_report.py` | 确认结果 → `reports/campaign2/CIVIL_TEST_CONFIRM.md` |

## 纪律

- 指标/CI 只用 `agentxgb.evaluation`（`docs/metrics.md` v1 冻结：2 折 `StratifiedKFold(2, shuffle, 42)`、XGB 固定超参、配对 bootstrap `B≥2000`、seed `20261220`；campaign2 用 multilabel v2，v1 未改）。
- `docs/metrics.md` 的阈值、定义、种子、切分**不改**；实验级判据写在 `docs/validation_plan.md`（Phase 1）/ `docs/campaign/PROTOCOL_V2*`（campaign v2）/ `docs/campaign2/PROTOCOL_V3_draft.md` + annex（campaign2），均预注册、不得事后调整。
- 任何脚本都不得读取 `test.flag` / `oot.flag`（Phase 1 / campaign v2）或 Civil/Curlie test 标签（campaign2）参与特征、词表、规则、超参选择；确认读取只走账本 + freeze 门禁的一次性执行器。