# agent-xgb

Agent 借鉴 XGBoost 原理（残差增益 / Newton 权重 / 增益−复杂度准则）自动生长语义打标体系，并在 CERT r5.2 insider-threat URL 数据上用冻结的预注册验证器裁决。方法文档：`~/.orca/bots/orca/research/xgb-tagging-idea/method.md`（v1 终稿）。

> ## 最终结论：**No-Go**（按预注册判据）
> 六个闸门（E1 压缩 / E2 校准 / E3 语义对照 / E4 生长 / E5 RSI / E6 稳健性）无一成立；生长产物 B3 不优于 host 词袋 B2b；RSI 本体不可建立。**完整裁决与证据：[`reports/validation_report.md`](reports/validation_report.md)**；交付一致性检查：[`reports/delivery_qa.md`](reports/delivery_qa.md)。

关键事实（读任何数字前必看）：

- **用户全重叠**：test/oot 用户 100% ⊆ train（0 未见用户）。外部高 AUC（B2b OOT 0.922）是「已知用户记忆 + 标签跨窗持续」；**用户不相交探针下所有模型 ≈ 随机（0.44–0.52）**。新用户泛化的诚实估计 = train OOF（基线/ B3 均 ≈0.54–0.57）。
- **统计功效**：正例 99（train）/ 86（test）/ 76（oot）；实测 MDE80 ≈ 0.025–0.088，ΔAUC 0.005–0.01 级改进在本数据上不可检测。
- **选择偏差**：oof 口径配对重训（同批用户挖掘+评估）虚高 ~3–7×；一切裁决用 **nested（用户不相交）** 口径。
- **OOT 预算 2/2 已用尽**（基线第 1 次 + 最终第 2 次），账本 `results/oot_read_ledger.jsonl`。

## 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/metrics.md`](docs/metrics.md) | **冻结指标协议 v1**：North Star=OOT ROC-AUC、AP/Recall@K 护栏、配对 bootstrap、MDE、RSI 接受门 G1–G6、防泄漏纪律、用户重叠解读约束 |
| [`docs/validation_plan.md`](docs/validation_plan.md) | 预注册验证方案：E1–E6 判据、Go/No-Go 线、诚实边界（阶段 A 前写定，未事后调整） |
| [`docs/growth.md`](docs/growth.md) | W3 生长算法：taxonomy / 特征模板 / 残差 scoring / miner / 生长循环、oof vs nested 选择偏差审计 |
| [`docs/dsh.md`](docs/dsh.md) | W2 DeepSeek harness preset/plugin（本地 API `http://127.0.0.1:3425/v1`，DeepSeek-Flash） |
| [`reports/validation_report.md`](reports/validation_report.md) | **最终验证报告（No-Go）**：闸门总表、逐条判定、最终 OOT/test 读数、用户不相交探针 |
| [`reports/baseline.md`](reports/baseline.md) | 基线 B0/B1/B2b（OOT 第 1 次读取）+ 有效性审计（用户重叠混淆） |
| [`reports/gates_compression.md`](reports/gates_compression.md) | E1 压缩损失曲线（教师近随机 → 退化） |
| [`reports/gates_calibration.md`](reports/gates_calibration.md) | E2 正式校准（nested ρ=−0.117 未通过；oof +0.44 为选择偏差）；surrogate 预演见 `gates_calibration_surrogate.md` |
| [`reports/gates_semantic_control.md`](reports/gates_semantic_control.md) | E3 语义 vs 同基数对照（ΔG −3.08，CI 含 0） |
| [`reports/validation_e4_growth.md`](reports/validation_e4_growth.md) | E4 生长验证（B3 vs B0/B1/B2b、真实 DSH 循环 namer 0/6、审计三问） |
| [`reports/validation_e5_rsi.md`](reports/validation_e5_rsi.md) | E5 RSI 可行性（33 案例、元层/裁判样本不足、回滚演练） |
| [`reports/validation_e6_robustness.md`](reports/validation_e6_robustness.md) | E6 B3 稳健性（多 seed 噪声、末月 PSI/压力测试）；阶段 A 全量审计见 `validation_notes_stage_a.md` |
| [`reports/delivery_qa.md`](reports/delivery_qa.md) | 最终交付 QA（协议完整性、41 项数字抽查、判据一致性、pytest） |
| `results/*.json` | 机器可读结果（`baseline` / `gates_*` / `validation_*` / `final_oot_read`）；`oot_read_ledger.jsonl` 为 OOT 读取账本 |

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

# 7) 测试（预期 135 passed）
uv run pytest
```

实验细节与模块说明见 [`experiments/README.md`](experiments/README.md)。新增依赖：`uv add <pkg>`（dev：`uv add --dev <pkg>`），提交 `pyproject.toml` + `uv.lock`。

## 数据（只读）

`/Users/hizkai/orca/agent-xgb/CERT_R52/`（环境变量 `AGENTXGB_DATA_DIR` / `AGENTXGB_CACHE_DIR` 可覆盖）。列：`sample_id`, `urls`（`~` 分隔）, `timestamps`（逐位对齐）, `flag`；见数据集内 `DATA_SCHEMA.md`。

| split | 窗口 | 行 | 正例 | 角色 |
|---|---|---|---|---|
| train | 2010-01~08 | 2000 | 99 | 拟合 + 2 折用户 OOF 做 select（一切接受决策） |
| test | 2010-09（1 个月，窗长漂移） | 1910 | 86 | holdout，只给评估器，只报聚合 |
| oot | 2010-10~2011-06 | 1888 | 76 | North Star 报告集，**全项目只读 2 次（已用尽）** |

## 项目结构

```
├── pyproject.toml / uv.lock / .python-version    # uv 环境（Python 3.12）
├── docs/                    # metrics.md（冻结协议）/ validation_plan.md / growth.md / dsh.md
├── dsh/agentxgb-bundle/     # W2：DeepSeek harness preset/plugin bundle（cordis.patch.yml 等）
├── scripts/                 # dsh_setup.sh / dsh_smoke.sh（W2）；w3_selection_bias_audit.py（W3）
├── src/agentxgb/
│   ├── data.py              # W1：parquet→事件解析/缓存/聚合/host 词表/session 切分（flag 不入缓存）
│   ├── evaluation.py        # W1：冻结指标 + 配对 bootstrap CI（所有 worker 复用，勿自写指标）
│   ├── baselines.py         # W1：B0/B1/B2b 特征与训练协议 + 有效性审计
│   ├── dsh_agents.py        # W2：DSH Python 客户端（stdlib only）
│   ├── taxonomy.py          # W3：TagNode 体系/匹配器/版本化
│   ├── features.py          # W3：标签×模板特征构造
│   ├── scoring.py           # W3：残差增益/placebo/同基数对照
│   ├── miner.py             # W3：束搜索矿工
│   ├── loop.py              # W3：生长循环 CLI（缺省 nested 重测）
│   └── rsi.py               # W4：G1–G5 门计算/校准/元层工具（纯函数）
├── experiments/             # W4：阶段 A + E2–E6 + final_oot_read（见 experiments/README.md）
├── tests/                   # pytest 135（合成夹具 + 真实数据冒烟；不调 LLM）
├── results/                 # 机器可读结果 JSON + oot_read_ledger.jsonl
└── reports/                 # 人读报告（最终：validation_report.md；QA：delivery_qa.md）
```

## 不要做（纪律）

1. **不要重读 OOT/test flag**：OOT 预算 2/2 已用尽；`final_oot_read --execute` 勿重跑、`--allow-reread` 严禁；`agentxgb.baselines` 会读 OOT/test flag，勿对已交付结果重跑。任何特征/词表/规则/超参不得接触 test/oot flag。
2. **不要用 oof 口径配对重训做接受/泛化证据**：同批用户挖掘+评估有选择偏差（虚高 ~3–7×）；裁决用缺省 `nested`；`--retest-mode oof` 只作排序/闸门参考。
3. **不要用外部 split 高 AUC 宣称泛化**：用户 100% 重叠；泛化宣称必须引用 train OOF 或用户不相交探针（见 `docs/metrics.md` §3 解读约束）。
4. **不要改 `docs/metrics.md` 的阈值/定义/种子/切分**：事后改判据 = 选择过拟合，按泄漏处理；实验级判据在 `docs/validation_plan.md` 预注册，同样不得事后调整。
5. **不要在 2000 用户/99 正例上追逐 ΔAUC < 0.02**：低于实测 MDE80 的差异只能记 suggestive；同批用户重复轮次/重复 bootstrap 不缩小 CI。
6. **不要自动晋升**：G6 人工签署是硬闸门；同模型自评不得作为唯一证据；低于 MDE 的单轮数字不得进入裁决。
7. **不要绕过 uv**：一律 `uv run python ...` / `uv run pytest`；不要提交 `.cache/`、`.venv/`、`*.parquet`。