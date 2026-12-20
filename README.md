# agent-xgb

> **项目收尾入口（final · 2026-12-20）**。本仓库是「Agent 借鉴 XGBoost 原理自动生长语义打标体系」这一 idea 的完整实验档案：方法文档 → Phase 1（CERT 合成数据验证，**No-Go**）→ campaign v2（合成 CERT resplit 终局，**无 L 级宣称**）→ Phase 2 campaign2（真实数据 Curlie + Civil Comments，**Civil 单数据集确认显著；campaign 级单点显著、未复现，非「跑通」**）。全部裁决按预注册判据做出；本 README 只做入口与索引，不重写任何实验结论。分支 `Hizkai/agent-xgb`，已随项目收尾推送至公开仓库。

Agent 借鉴 XGBoost 原理（残差增益 / Newton 权重 / 增益−复杂度准则）自动生长语义打标体系，并用冻结的预注册验证器裁决。方法文档：[`docs/method.md`](docs/method.md)（v1 终稿，逐字收录、仓库自包含；其 §9.3 素材索引指向的 brainstorm/ 等研究笔记为本地文件，不在仓库内）。

## 最终结论（全项目总表）

| 阶段 | 数据 | 裁决（按预注册判据） | 最终报告 |
|---|---|---|---|
| **Phase 1**（W1–W4） | CERT r5.2 合成 URL benchmark（2000 用户 / 99 正例） | **No-Go**：六闸门 E1–E6 无一成立；生长产物 B3 不优于 host 词袋 B2b；RSI 本体不可建立 | [`reports/validation_report.md`](reports/validation_report.md) |
| **campaign v2**（Phase 1 终局） | 同一合成 CERT（resplit：T2 已知用户轨 / U 未见用户轨） | **无 L 级宣称**：L1 结构性不可达（T2 被 host 词袋饱和，B2c-tuned 0.9939）；U 轨 struct Δ+0.0484 < MDE80 0.0530（U1 FAIL）；语义块与 placebo 不可区分；结论限于合成 benchmark | [`reports/campaign_v2_final.md`](reports/campaign_v2_final.md) |
| **Phase 2 campaign2 · Civil Comments** | 真实 HF `google/civil_comments`（CC0-1.0） | **单数据集确认显著（P1+P3+P4）**：pristine test 一次读取，Δtoxicity-PR-AUC **+0.01670 [+0.01415, +0.01916]**（实测 MDE80 0.00356，≥max(0.01, MDE80)，p<1e-4；base 0.68245 → candidate 0.69915） | [`reports/campaign2/FINAL.md`](reports/campaign2/FINAL.md) §4 |
| **Phase 2 campaign2 · Curlie** | 真实 HF `tasksource/curlie-domains`（CC BY 4.0） | **DS 档（发现级统计可分辨小效应）**：Δmacro-F1 = +0.0033–0.0036 [CI 下界 >0]，语义增量封顶 **+0.004–0.005 < 0.01**，P1 不可达；T1 = PIVOT，test SKIP（预算 0/1 保留） | [`reports/campaign2/FINAL.md`](reports/campaign2/FINAL.md) §3 |
| **campaign 级（idea 级）** | — | **单点显著、未复现（single-point significant, not replicated）= idea 级 suggestive；不是「跑通」**（P2 需 ≥2 任务族同一方法哈希复现，未达成） | [`reports/campaign2/FINAL.md`](reports/campaign2/FINAL.md) §1/§7 |

**关键事实（读任何数字前必看）**

Phase 1 / campaign v2（合成 CERT）：

- **用户全重叠**：test/oot 用户 100% ⊆ train（0 未见用户）。外部高 AUC（B2b OOT 0.922）是「已知用户记忆 + 标签跨窗持续」；**用户不相交探针下所有模型 ≈ 随机（0.44–0.52）**。新用户泛化的诚实估计 = train OOF（基线/ B3 均 ≈0.54–0.57）。
- **统计功效**：正例 99（train）/ 86（test）/ 76（oot）；实测 MDE80 ≈ 0.025–0.088，ΔAUC 0.005–0.01 级改进在本数据上不可检测。
- **选择偏差**：oof 口径配对重训（同批用户挖掘+评估）虚高 ~3–7×；一切裁决用 **nested（用户不相交）** 口径。
- **OOT 预算 2/2 已用尽**（基线第 1 次 + 最终第 2 次），账本 `results/oot_read_ledger.jsonl`；campaign v2 读账本 3/3（`results/campaign_v2_read_ledger.jsonl`），read3 恢复披露（harness bugfix 续跑、冻结→读取 20 分 26 秒 < 60 分钟偏差）见 [`reports/campaign_v2_final.md`](reports/campaign_v2_final.md) §1.3。
- 数据是**模板合成**的（URL/场景线索/标签结构均为 benchmark 构造）；所有结论**不外推真实组织**（真实性审计：[`docs/campaign/DATA_AUTHENTICITY.md`](docs/campaign/DATA_AUTHENTICITY.md)）。

Phase 2 campaign2（真实数据）：

- **test 预算纪律**：Civil **1/1 已用尽**（freeze v1_2 签 12:40:31Z → 账本读取 13:41:12Z，间隔 60.68min ≥60；一次读取、无重读；账本 `results/campaign2/civil_test_ledger.jsonl`）；Curlie **0/1 保留**（T2 SKIP）。数字以 `results/campaign2/civil_test_confirm.json`（commit `ba65d25`）为准。
- **Civil 确认读数**：护栏 4-task macro-PR-AUC +0.02712 [+0.02158, +0.03217] / macro-F1 +0.01336 [+0.00564, +0.02090]（双护栏通过）；P4 seeds {42,43,44} 3/3 正（均值 +0.01658）；placebo 3/3 ≤0；test 去重后 n=96,552（移除 768 行 0.7891%，读取前 label-free 执行）。val→test 收缩如实记录：+0.01785（val）→ +0.01670（test）。
- **显著 ≠ 有意义**：Curlie Δ+0.0036 CI>0 且 ≥MDE80，但低于预注册最小有意义效应 0.01 → DS 档而非 P1；功效充足不能替代意义效应预注册。
- **强制限定**（详见 FINAL §5/§8）：拟合域 = train200k（全 train 未测）；B_emb 参考线为**静态** Model2Vec（val 0.5628，低于冻结经典基线 0.6911；test 32M − base −0.13189；candidate − B_emb32M +0.14859 [+0.14068, +0.15656]；**transformer 未跑，不得当作 embedding 上限**）；nested replication partial（严格双层嵌套 base 未做）；身份子群敏感性（性取向子群 FPR 0.1766→0.2330，n=802，描述性，不宣称偏差已消除）；外部效度限于英文评论 benchmark。
- **效应是任务依赖的**：语义 gap 大的全文本风险任务（Civil）+0.017 vs 语义 gap 小的域名字符串（Curlie）+0.004——这是 campaign 级未复现的结构性原因，也是核心正向知识（FINAL §6）。

## 项目全线（三阶段）

1. **Phase 1（W1–W4）**：在 CERT r5.2 合成 URL 数据上建冻结验证器（`docs/metrics.md` v1 + `docs/validation_plan.md` 预注册），跑 E1–E6 六闸门与最终 OOT 读取 → **No-Go**。交付含 QA（[`reports/delivery_qa.md`](reports/delivery_qa.md)）。
2. **campaign v2**：按 PROTOCOL_V2 → V2.1 → V2.2 预注册链 resplit（T2 已知用户跨时间 / U 未见用户），read1–read3 三次账本读取终局 → **无 L 级宣称**；正向知识为描述性（48 维 struct 块把 U 轨 OOF 从 ~0.55 提到 0.6541，但未过 MDE 门）。
3. **Phase 2 campaign2**：换**真实公开数据**（8 候选实测 scouting 入围 Curlie + Civil Comments 两个任务族），PROTOCOL_V3 + annex 预注册，残差阶段架构（禁拼接、≤60 语义列、稀有规则层）。Curlie 语义增量封顶 <0.01 → T1 PIVOT、test SKIP；Civil 冻结方法后 pristine test 一次确认 → P1+P3+P4 通过、P2 未达成 → campaign 级「单点显著、未复现」。全程零事后改判据，偏差/恢复/豁免全部在案（FINAL §2.4/§5/§8）。

## 文档索引

### 方法与 Phase 1 协议（docs/）

| 文档 | 内容 |
|---|---|
| [`docs/method.md`](docs/method.md) | **方法文档 v1 终稿**（逐字收录）：XGB 机制可搬/不可搬清单、两条路线（A 可读替身 / B 语义提升树）、验证器先于生成器、RSI 定义、风险与停止条件 |
| [`docs/metrics.md`](docs/metrics.md) | **冻结指标协议 v1**：North Star=OOT ROC-AUC、AP/Recall@K 护栏、配对 bootstrap、MDE、RSI 接受门 G1–G6、防泄漏纪律、用户重叠解读约束 |
| [`docs/validation_plan.md`](docs/validation_plan.md) | 预注册验证方案：E1–E6 判据、Go/No-Go 线、诚实边界（阶段 A 前写定，未事后调整） |
| [`docs/growth.md`](docs/growth.md) | W3 生长算法：taxonomy / 特征模板 / 残差 scoring / miner / 生长循环、oof vs nested 选择偏差审计 |
| [`docs/dsh.md`](docs/dsh.md) | W2 DeepSeek harness preset/plugin（本地 API `http://127.0.0.1:3425/v1`，DeepSeek-Flash） |
| [`docs/data_schema_cert.md`](docs/data_schema_cert.md) | CERT_R52 数据 schema（数据集内 `DATA_SCHEMA.md` 的仓库副本；数据本体本地只读，不在仓库） |

### campaign v2（docs/campaign/ + reports/campaign/）

| 文档 | 内容 |
|---|---|
| [`docs/campaign/PROTOCOL_V2.md`](docs/campaign/PROTOCOL_V2.md) / [`V2.1`](docs/campaign/PROTOCOL_V2.1.md) / [`V2.2`](docs/campaign/PROTOCOL_V2.2.md) | 预注册协议链：resplit（T2/U/D1–D3）、ceiling 退化条款、read2 基线冻结、read3 清单与 L 级裁决树 |
| [`docs/campaign/DATA_AUTHENTICITY.md`](docs/campaign/DATA_AUTHENTICITY.md) | 合成数据真实性审计（六项披露：模板 URL/植入场景/标签构造/外部效度边界） |
| [`docs/campaign/EDA_1.md`](docs/campaign/EDA_1.md) / [`FEATURES_2.md`](docs/campaign/FEATURES_2.md) / [`MODEL_1.md`](docs/campaign/MODEL_1.md) / [`CANDIDATE_SEARCH_2.md`](docs/campaign/CANDIDATE_SEARCH_2.md) / [`READ3_PREP.md`](docs/campaign/READ3_PREP.md) | 发现期记录：EDA、行为/结构特征、强基线、候选搜索、read3 准备 |
| [`docs/campaign/SEMANTICS_1.md`](docs/campaign/SEMANTICS_1.md) / [`SEMANTICS_2.md`](docs/campaign/SEMANTICS_2.md) / [`SEMANTICS_3.md`](docs/campaign/SEMANTICS_3.md)（+ `semantics_v2.json`） | 语义块三轮探索与冻结 |
| [`reports/campaign/BASELINE_FREEZE.md`](reports/campaign/BASELINE_FREEZE.md) | read2 基线冻结报告 |
| [`reports/campaign_v2_baseline_freeze.md`](reports/campaign_v2_baseline_freeze.md) | 基线冻结（B2c-tuned 等） |
| [`reports/campaign_v2_final.md`](reports/campaign_v2_final.md) | **campaign v2 最终报告**：L 级裁决表（无 L 级宣称）、read3 终值、恢复披露、正向知识 |

### Phase 2 campaign2（docs/campaign2/ + reports/campaign2/）

| 文档 | 内容 |
|---|---|
| [`docs/campaign2/PROTOCOL_V3_draft.md`](docs/campaign2/PROTOCOL_V3_draft.md) | **主协议 V3**：数据硬门 D1–D7、退化审计、功效模板、经典必赢对照 + B_emb 强制参考、P1–P4、档位、失败分支、宣称模板 |
| [`docs/campaign2/annex_curlie.md`](docs/campaign2/annex_curlie.md) / [`annex_civil_comments.md`](docs/campaign2/annex_civil_comments.md) / [`annex_iab_news.md`](docs/campaign2/annex_iab_news.md) | 三数据集预注册 annex（判据/指标/阈值政策/test 预算=1）；IAB 为备选未启动 |
| [`docs/campaign2/DATA_CANDIDATES.md`](docs/campaign2/DATA_CANDIDATES.md) | 8 候选实测 scouting（下载验证/基线探针/弃用原因） |
| [`docs/campaign2/ARCHITECTURE_V2.md`](docs/campaign2/ARCHITECTURE_V2.md) | Phase 1 失败复盘 + 残差阶段架构（禁拼接、≤60 语义列、稀有规则层） |
| [`docs/campaign2/HARNESS_R1.md`](docs/campaign2/HARNESS_R1.md) / [`CURLIE_HARNESS.md`](docs/campaign2/CURLIE_HARNESS.md) | 通用基线 harness / Curlie 门禁·账本·freeze·checkpoint·门判定·残差·规则层 |
| [`docs/campaign2/ROUND2_REVIEW.md`](docs/campaign2/ROUND2_REVIEW.md) | Round 2 合规审查 + Curlie 基线冻结 provisional + T1/T2 决策点预注册 |
| [`docs/campaign2/DECISIONS_R4.md`](docs/campaign2/DECISIONS_R4.md) | **T1 = PIVOT（带机制信号）** + DS 宣称档 + Civil 判据/时间表 + 预注册缺口披露 |
| [`docs/campaign2/DECISIONS_T2.md`](docs/campaign2/DECISIONS_T2.md) | **T2′ GO 确认** + annex-civil-v1.1 train200k 范围豁免（判据零修改）+ test 去重前置 + 最终宣称口径 |
| [`docs/campaign2/CURLIE_BASELINES.md`](docs/campaign2/CURLIE_BASELINES.md) / [`CURLIE_SEMANTIC_V1.md`](docs/campaign2/CURLIE_SEMANTIC_V1.md) / [`CURLIE_SEMANTIC_V2.md`](docs/campaign2/CURLIE_SEMANTIC_V2.md) / [`CURLIE_RESIDUAL_V1.md`](docs/campaign2/CURLIE_RESIDUAL_V1.md) | Curlie 发现链：基线家族、语义 v1/v1.1、概念聚合 v2、残差 v0 |
| [`docs/campaign2/CIVIL_BASELINES.md`](docs/campaign2/CIVIL_BASELINES.md) / [`CIVIL_OOF.md`](docs/campaign2/CIVIL_OOF.md) / [`CIVIL_BEMB.md`](docs/campaign2/CIVIL_BEMB.md) / [`CIVIL_SEMANTIC_V1.md`](docs/campaign2/CIVIL_SEMANTIC_V1.md)（+ [`_SUPP`](docs/campaign2/CIVIL_SEMANTIC_V1_SUPP.md)）/ [`CIVIL_RESIDUAL_V1.md`](docs/campaign2/CIVIL_RESIDUAL_V1.md) | Civil 发现链：基线冻结、3 折 OOF、Model2Vec 参考线、a-priori 语义 v1 + 嵌套/同支撑补充、残差候选 |
| [`reports/campaign2/FINAL.md`](reports/campaign2/FINAL.md) | **Phase 2 最终报告（定稿 final v1）**：档位裁决、Curlie/Civil 完整结果、未跑项清单、描述性知识、12 项强制披露 + 账本 + 选择计数 |
| [`reports/campaign2/CIVIL_TEST_CONFIRM.md`](reports/campaign2/CIVIL_TEST_CONFIRM.md) | Civil test 一次确认执行报告（P1–P4 机械判定） |

### Phase 1 报告（reports/）与机器可读结果（results/）

| 文档 | 内容 |
|---|---|
| [`reports/validation_report.md`](reports/validation_report.md) | **Phase 1 最终验证报告（No-Go）**：闸门总表、逐条判定、最终 OOT/test 读数、用户不相交探针 |
| [`reports/baseline.md`](reports/baseline.md) | 基线 B0/B1/B2b（OOT 第 1 次读取）+ 有效性审计（用户重叠混淆） |
| [`reports/gates_compression.md`](reports/gates_compression.md) | E1 压缩损失曲线（教师近随机 → 退化） |
| [`reports/gates_calibration.md`](reports/gates_calibration.md) | E2 正式校准（nested ρ=−0.117 未通过；oof +0.44 为选择偏差）；surrogate 预演见 `gates_calibration_surrogate.md` |
| [`reports/gates_semantic_control.md`](reports/gates_semantic_control.md) | E3 语义 vs 同基数对照（ΔG −3.08，CI 含 0） |
| [`reports/validation_e4_growth.md`](reports/validation_e4_growth.md) | E4 生长验证（B3 vs B0/B1/B2b、真实 DSH 循环 namer 0/6、审计三问） |
| [`reports/validation_e5_rsi.md`](reports/validation_e5_rsi.md) | E5 RSI 可行性（33 案例、元层/裁判样本不足、回滚演练） |
| [`reports/validation_e6_robustness.md`](reports/validation_e6_robustness.md) | E6 B3 稳健性（多 seed 噪声、末月 PSI/压力测试）；阶段 A 全量审计见 `validation_notes_stage_a.md` |
| [`reports/delivery_qa.md`](reports/delivery_qa.md) | Phase 1 最终交付 QA（协议完整性、41 项数字抽查、判据一致性、pytest） |
| `results/*.json` | Phase 1 机器可读结果（`baseline` / `gates_*` / `validation_*` / `final_oot_read`）；`oot_read_ledger.jsonl` 为 OOT 读取账本 |
| `results/campaign/` | campaign v2 结果（`read3_final_confirm.json`、`read3_bugfix.diff`、各轮发现 JSON/log）；账本 `results/campaign_v2_read_ledger.jsonl`（3/3）+ 冻结文件 `campaign_v2_{baseline,candidate}_freeze.json` |
| `results/campaign2/` | Phase 2 结果（`civil_test_confirm.json`、`civil_method_freeze.json`、`civil_test_dedup.json`、各基线/语义/残差 JSON）；账本 `civil_test_ledger.jsonl`（Civil 1/1；Curlie 0/1 无条目） |
| [`experiments/README.md`](experiments/README.md) | 实验模块索引（Phase 1 + campaign + campaign2，含未运行的收尾敏感性脚本） |

## 复现（uv）

依赖由 [uv](https://docs.astral.sh/uv/) 管理（`pyproject.toml` + `uv.lock`，src 布局，包名 `agentxgb`，Python ≥3.11，实际 3.12）。所有命令在仓库根目录用 `uv run ...` 执行，**不要直接用系统 Python**。

```sh
# 0) 环境
curl -LsSf https://astral.sh/uv/install.sh | sh   # 若没有 uv
uv sync                                          # 按 .python-version 取 Python 3.12 + 依赖
brew install libomp                              # macOS：XGBoost 需要 OpenMP 运行时

# 1) 事件缓存（解析 ~5800 万条 URL 事件到 .cache/，gitignored；增量，已有则跳过）
uv run python -m agentxgb.data --split all --stats
#   强制重建：--split train --rebuild

# 2) 基线（B0 结构 / B1 场景种子规则 / B2b Top-200 host 词袋 + XGBoost）
#    ⚠️ 会读 OOT/test flag（= OOT 第 1 次读取）。当前交付状态预算已用尽，
#    勿对已交付结果重跑；此命令仅用于全新复现（新账本/新预算）。
uv run python -m agentxgb.baselines

# 3) 生长循环（train only；缺省 nested 无偏重测）
uv run python -m agentxgb.loop --no-llm --force-retest                 # 不调 LLM 的机械校验
uv run python -m agentxgb.loop --rounds 1 --max-candidates 6 --force-retest  # 真实 DSH namer（需本地端点，见 docs/dsh.md / scripts/dsh_setup.sh）
uv run python scripts/w3_selection_bias_audit.py                       # oof vs nested 选择偏差审计

# 4) 阶段 A 实验（train only）
uv run python -m experiments.exp_robustness            # E6 阶段 A：审计三问/分层/漂移/功效表（~6 min）
uv run python -m experiments.exp_compression           # E1 压缩损失曲线
uv run python -m experiments.exp_calibration_surrogate # E2 机械预演（非正式闸门）

# 5) 阶段 B 实验 E2–E6（train only；namer probe 需本地 DSH 端点，可跳过）
uv run python -m experiments.exp_e2_calibration        # E2（~9–15 min；--skip-namer 跳过真实调用）
uv run python -m experiments.exp_e3_semantic_control   # E3（~30s）
uv run python -m experiments.exp_e4_growth             # E4（~6 min；--skip-loops 跳过生长循环）
uv run python -m experiments.exp_e5_rsi                # E5（<1s）
uv run python -m experiments.exp_e6_robustness         # E6（~1 min）

# 6) 最终里程碑 —— 已执行（OOT 第 2/2 次），勿重跑 --execute
uv run python -m experiments.final_oot_read --dry-run  # 只建特征缓存+校验，不读 flag
#   --execute 已执行一次，重复执行会被拒绝；--allow-reread 严禁使用

# 7) 测试（全套件 206 项收集；Phase 1 交付时 135 项；合成夹具 + 真实数据冒烟，不调 LLM）
uv run pytest
```

campaign v2 / campaign2 的模块级说明见 [`experiments/README.md`](experiments/README.md)。要点：

```sh
# campaign v2 最终确认 —— 账本 3/3 已用尽，勿重跑 --execute（--resume-read3 仅限在案的那次恢复）
uv run python -m experiments.campaign.read3_final_confirm --dry-run

# campaign2 数据准备（HF 下载经 hf-mirror；缓存 .cache/campaign2/，gitignored）
uv run python -m experiments.campaign2.curlie_data     # Curlie 下载/统一帧/退化审计（test 只读 domain 列）
uv run python -m experiments.campaign2.civil_data      # Civil val + train shard-0 + train200k 分层样本（不下载 test）

# campaign2 门禁干跑（不读 test）
uv run python -m experiments.campaign2.curlie_harness dry-run
uv run python -m experiments.campaign2.curlie_harness ledger-status

# Civil test 确认 —— 预算 1/1 已用尽；--execute 会被账本/freeze 门禁拒绝，勿重跑
uv run python -m experiments.campaign2.civil_test_confirm --dry-run
```

新增依赖：`uv add <pkg>`（dev：`uv add --dev <pkg>`），提交 `pyproject.toml` + `uv.lock`。

## 数据

**数据一律不入仓库**（`*.parquet`、`.cache/`、`CERT_R52/` 均 gitignored）。

### CERT_R52（Phase 1 / campaign v2，本地只读，不在仓库）

`/Users/hizkai/orca/agent-xgb/CERT_R52/`（本地数据路径，环境变量 `AGENTXGB_DATA_DIR` / `AGENTXGB_CACHE_DIR` 可覆盖）。列：`sample_id`, `urls`（`~` 分隔）, `timestamps`（逐位对齐）, `flag`；schema 文档见 [`docs/data_schema_cert.md`](docs/data_schema_cert.md)（数据集内 `DATA_SCHEMA.md` 的副本）。**合成 benchmark**（模板 URL + 植入场景，见 `docs/campaign/DATA_AUTHENTICITY.md`）。

| split | 窗口 | 行 | 正例 | 角色 |
|---|---|---|---|---|
| train | 2010-01~08 | 2000 | 99 | 拟合 + 2 折用户 OOF 做 select（一切接受决策） |
| test | 2010-09（1 个月，窗长漂移） | 1910 | 86 | holdout，只给评估器，只报聚合 |
| oot | 2010-10~2011-06 | 1888 | 76 | North Star 报告集，**全项目只读 2 次（已用尽）** |

### Curlie（Phase 2，真实公开数据）

HF [`tasksource/curlie-domains`](https://huggingface.co/datasets/tasksource/curlie-domains)（**CC BY 4.0**；Homepage2Vec/Curlie 域名级多标签 benchmark，Weiß & Baumann 2026，Zenodo 19943663；引用义务随最终报告）。仅 apex 域名字符串、无页面正文；14 个顶层类目 OvR binary（多标签），主指标 macro-F1@逐类 val 阈值；类目归类含主观噪声（披露）。规模：train 566,826 / val 161,950 / test 80,976；跨 split 域名重叠 0。下载经 hf-mirror，sha256 锁定；缓存 `.cache/campaign2/curlie/`。详见 [`docs/campaign2/annex_curlie.md`](docs/campaign2/annex_curlie.md)。

### Civil Comments（Phase 2，真实公开数据）

HF [`google/civil_comments`](https://huggingface.co/datasets/google/civil_comments)（**CC0-1.0**；Jigsaw 众包标注比例，≥0.5 二值化惯例，**非客观真值**；软标签损失披露）。实际 schema **7 targets + text**（任务简报写 8，以实际为准冻结）；主任务 toxicity/insult/obscene/identity_attack，稀有标签 descriptive。原生规模 train 1,804,874 / val 97,320 / test 97,320；**实际拟合域 = train200k 分层子样本**（seed42；train shard-0 902,437 行下载，shard-1 未下载，v1.1 豁免披露）。去重（预注册、label-free）：val 移除 782 行（0.8035%）→ 96,538；test 读取前移除 768 行（0.7891%）→ 96,552；近重复残余 0.0746% 披露；无用户 ID（实体重叠不可观测，披露）。内容含冒犯/攻击性文本，报告聚合-only、不转载原文。详见 [`docs/campaign2/annex_civil_comments.md`](docs/campaign2/annex_civil_comments.md) 与 FINAL §2.3/§4.1。

## 项目结构

```
├── pyproject.toml / uv.lock / .python-version    # uv 环境（Python 3.12）
├── docs/                    # method.md（方法 v1 终稿）/ metrics.md（冻结协议）/ validation_plan.md / growth.md / dsh.md / data_schema_cert.md
│   ├── campaign/            # campaign v2：PROTOCOL_V2{,.1,.2} / DATA_AUTHENTICITY / EDA / FEATURES / MODEL / SEMANTICS
│   └── campaign2/           # Phase 2：PROTOCOL_V3 / annex×3 / ARCHITECTURE_V2 / harness / ROUND2_REVIEW / DECISIONS_R4/T2 / CURLIE_* / CIVIL_*
├── dsh/agentxgb-bundle/     # W2：DeepSeek harness preset/plugin bundle（cordis.patch.yml 等）
├── scripts/                 # dsh_setup.sh / dsh_smoke.sh（W2）；w3_selection_bias_audit.py（W3）
├── src/agentxgb/
│   ├── data.py              # W1：parquet→事件解析/缓存/聚合/host 词表/session 切分（flag 不入缓存）
│   ├── evaluation.py        # W1：冻结指标 + 配对 bootstrap CI（所有 worker 复用，勿自写指标；multilabel v2 供 campaign2）
│   ├── baselines.py         # W1：B0/B1/B2b 特征与训练协议 + 有效性审计
│   ├── campaign.py          # campaign v2 harness（pools/folds/as-of 特征/D1/里程碑门）
│   ├── dsh_agents.py        # W2：DSH Python 客户端（stdlib only）
│   ├── taxonomy.py          # W3：TagNode 体系/匹配器/版本化
│   ├── features.py          # W3：标签×模板特征构造
│   ├── scoring.py           # W3：残差增益/placebo/同基数对照
│   ├── miner.py             # W3：束搜索矿工
│   ├── loop.py              # W3：生长循环 CLI（缺省 nested 重测）
│   └── rsi.py               # W4：G1–G5 门计算/校准/元层工具（纯函数）
├── experiments/             # Phase 1（阶段 A + E2–E6 + final_oot_read）+ campaign/ + campaign2/（见 experiments/README.md）
├── tests/                   # pytest（206 项收集；合成夹具 + 真实数据冒烟；不调 LLM）
├── results/                 # 机器可读结果 JSON + 账本（oot_read_ledger / campaign_v2_read_ledger / campaign2/civil_test_ledger）
└── reports/                 # 人读报告（Phase 1：validation_report.md；campaign v2：campaign_v2_final.md；Phase 2：campaign2/FINAL.md）
```

## 不要做（纪律）

Phase 1 / campaign v2（合成 CERT）：

1. **不要重读 OOT/test flag**：OOT 预算 2/2 已用尽；`final_oot_read --execute` 勿重跑、`--allow-reread` 严禁；`agentxgb.baselines` 会读 OOT/test flag，勿对已交付结果重跑。campaign v2 账本 3/3 已用尽，`read3_final_confirm --execute` 勿重跑。任何特征/词表/规则/超参不得接触 test/oot flag。
2. **不要用 oof 口径配对重训做接受/泛化证据**：同批用户挖掘+评估有选择偏差（虚高 ~3–7×）；裁决用缺省 `nested`；`--retest-mode oof` 只作排序/闸门参考。
3. **不要用外部 split 高 AUC 宣称泛化**：用户 100% 重叠；泛化宣称必须引用 train OOF 或用户不相交探针（见 `docs/metrics.md` §3 解读约束）。
4. **不要改 `docs/metrics.md` 的阈值/定义/种子/切分**：事后改判据 = 选择过拟合，按泄漏处理；实验级判据在 `docs/validation_plan.md` 预注册，同样不得事后调整。
5. **不要在 2000 用户/99 正例上追逐 ΔAUC < 0.02**：低于实测 MDE80 的差异只能记 suggestive；同批用户重复轮次/重复 bootstrap 不缩小 CI。
6. **不要自动晋升**：G6 人工签署是硬闸门；同模型自评不得作为唯一证据；低于 MDE 的单轮数字不得进入裁决。

Phase 2 campaign2（真实数据）：

7. **不要重读 Civil test**：预算 1/1 已用尽（`civil_test_confirm --execute` 会被账本/freeze 门禁拒绝，`--allow-early-read` 严禁）；Curlie test 0/1 保留，未重启裁决前不得读。任何特征/词表/规则/超参/阈值选择不得接触 test 标签。
8. **不要改冻结资产与预注册判据**：Civil method freeze v1_2（`8b7eb17f…`）/候选身份/阈值/对照身份已冻结；annex/V3 commit 后零事后改判据；val 事后选择禁入 test 确认（如 C3 59 列版不得在 test 上换用）；修订须升版并在受影响读取前 commit。
9. **不要绕过确认程序**：freeze→read ≥60min wall-clock、账本先行、checkpoint 分段落盘；重签必须读取前重建重签、旧版从未用于读取；一次读取、无重读。
10. **不要越过宣称档位**：campaign 级 = 单点显著、未复现（idea 级 suggestive），不得表述为「跑通」/复现/embedding 上限；显著 ≠ 有意义（<0.01 意义阈值只记 DS 档）；描述性知识与确认级宣称严格分离；聚合-only（不转载 Civil 评论原文）。

通用：

11. **不要绕过 uv**：一律 `uv run python ...` / `uv run pytest`；不要提交 `.cache/`、`.venv/`、`*.parquet`、`CERT_R52/`（本地只读数据目录）。