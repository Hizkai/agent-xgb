# 交付 QA（最终交付检查）

> 2026-12-20 · W1（Lead）· 对象：`38b1d12`（W4 阶段 B）及全部已交付结果
> **范围：只读抽查。未改任何数值/阈值/裁决；未重读 test/oot flag；未重跑 `final_oot_read --execute`。**
> 方法：`reports/validation_report.md` 的陈述值 vs `results/*.json` 原值，按报告舍入精度比较（容差 = 末位半个单位）；判据文本逐条对照 `docs/metrics.md` / `docs/validation_plan.md`。

## 1. 冻结协议完整性 ✅

- `git diff --stat dbc7ab4 HEAD -- docs/metrics.md` → **空**：指标协议 v1 自 W1 提交后**未被修改**（阈值/定义/种子/切分冻结 intact；W1 当时的「解读约束增补」亦未再变动）。
- `docs/validation_plan.md` 为预注册实验级判据，其 G1–G6 与 `docs/metrics.md` §6.2 逐条一致（见 §4）。

## 2. 数字一致性抽查：41 项，40 PASS / 1 处显示级舍入差（§3）

| 组 | 报告陈述 | JSON 原值（来源） | 结果 |
|---|---|---|---|
| OOF AUC B0 | 0.5431 | 0.543111（baseline.json） | ✅ |
| OOF AUC B1 | 0.5658 | 0.565837（baseline.json） | ✅ |
| OOF AUC B2b | 0.5500 | 0.550029（baseline.json） | ✅ |
| OOF AUC B3 | 0.5500 | 0.550019（validation_e4_growth.json） | ✅ |
| E2 nested ρ / p_one / CI / n | −0.1166 / 0.7716 / [−0.440,+0.212] / 42 | −0.116613 / 0.771623 / [−0.440096,+0.211820] / 42（gates_calibration.json） | ✅ |
| E2 oof ρ / p_one | +0.4392 / 0.0019 | 0.439177 / 0.001900（同上） | ✅ |
| E3 G_sem / G_ctl | 36.56 / 35.37 | 36.561150 / 35.369273（gates_semantic_control.json） | ✅ |
| E3 G_rand | **39.65** | **39.644703**（同上） | ⚠️ 见 §3 |
| E3 ΔG / CI | −3.08 / [−28.64,+0.65] | −3.083552 / [−28.642279,+0.650141]（同上） | ✅ |
| E4 OOF Δ B3−B1 | −0.0158 [−0.076,+0.042] | −0.015818 [−0.076170,+0.041735]（validation_e4_growth.json） | ✅ |
| E4 OOF Δ B3−B2b | −0.0000 [−0.062,+0.061] | −0.000011 [−0.061723,+0.061273]（同上） | ✅ |
| E4 OOF Δ B3−B0 | +0.0069 [−0.054,+0.065] | +0.006908 [−0.053678,+0.065424]（同上） | ✅ |
| final OOT AUC B2b/B3/B1/B0 | 0.9220 / 0.8205 / 0.7777 / 0.6770 | 0.921968 / 0.820509 / 0.777666 / 0.677029（final_oot_read.json，含 CI 全对） | ✅ |
| final OOT Δ B3−B2b | −0.1015 [−0.1404,−0.0649] | −0.101458 [−0.140406,−0.064885]（同上） | ✅ |
| final OOT Δ B3−B1 | +0.0428 [−0.0034,+0.0905] | +0.042843 [−0.003406,+0.090543]（同上） | ✅ |
| final OOT Δ B3−B0 | +0.1435 [+0.0802,+0.2104] | +0.143481 [+0.080241,+0.210418]（同上） | ✅ |
| 探针 OOT AUC B3/B1/B2b/B0 | 0.4767 / 0.5110 / 0.4363 / 0.4905 | 0.476698 / 0.511045 / 0.436324 / 0.490506（同上，user_disjoint_half_train_models） | ✅ |
| 探针 test AUC B3/B1/B2b/B0 | 0.5028 / 0.5180 / 0.4669 / 0.5243 | 0.502837 / 0.517952 / 0.466895 / 0.524343（同上） | ✅ |
| 探针 OOT Δ B3−B2b / B3−B1 | +0.0404 [−0.030,+0.110] / −0.0343 [−0.095,+0.026] | +0.0404 [−0.0300,+0.1095] / −0.0343 [−0.0946,+0.0264]（同上） | ✅ |
| 探针 test Δ B3−B1 | −0.0151 [−0.083,+0.048] | −0.0151 [−0.0833,+0.0477]（同上） | ✅ |

**附加抽查（超出最低清单）**：

- E4 `baseline_crosscheck`：B0/B1/B2b 的 baseline.json 值 vs 重算值 abs_diff = 0.0 ✅。
- E1（gates_compression.json）：教师 OOF 0.5500；曲线 m=5/10/20/30/40 学生 OOF = 0.5800/0.5740/0.5773/0.5759/0.5584；gap@40 = −0.0083；in-sample 学生 0.7208→0.8921、gap@40 = 0.1079（报告 0.108）——与报告 §2/§3 E1 全部一致 ✅。
- E3 placebo p=0.005（JSON 0.004975）✅；G_rand q95 46.65（JSON 46.648150）✅。

## 3. 唯一发现的不一致（轻微 · 显示级 · 未改）

- **位置**：`reports/validation_report.md` §2 总表 E3 行与 §3 E3 要点：「`G_rand`（200 随机 host 组均值）= **39.65**」。
- **JSON 原值**：`results/gates_semantic_control.json` → `candidates[split:topic.cloud_storage].controls.G_rand = 39.644703`，两位小数应为 **39.64**。
- **性质**：显示舍入错误（差 0.0053）。**不影响任何裁决**：ΔG = 36.561150 − max(35.369273, 39.644703) = −3.083552，报告 ΔG −3.08 与 CI [−28.64,+0.65] 均由精确值算出、正确；E3「未通过」结论不变。
- **处理**：按任务要求**未改 W4 的数值**（JSON 与报告均未动）。建议 W4 后续纯显示修正 39.65→39.64（不构成裁决/协议变更）。

## 4. Go/No-Go 判据一致性 ✅（无私改阈值）

| 判据 | 冻结出处 | 报告执行 | 一致 |
|---|---|---|---|
| G1–G6（CI>0 / 两折同向 / Δ≥MDE80 且 ≥0.01 / ΔR@5% CI≥−0.05 / ΔAP CI≥−0.03 / 人工签署） | metrics.md §6.2 = validation_plan §3.4（逐字一致） | E4 按 G1–G5 判 ✗，G6 待人工 | ✅ |
| E2：ρ>0 且单侧置换 p<0.05 | validation_plan §3.2 | 以 **nested 为主**（ρ=−0.1166, p=0.7716 → 未通过）；oof +0.4392 明确标注为选择偏差伪相关、不采信 | ✅ |
| E3：ΔG 用户级 bootstrap CI 下界 >0 | validation_plan §3.3（method §5.6 第 4 步原样） | 无偏分裂 −3.08 [−28.64,+0.65] → 未通过；JSON `supported=false`、`fixed_unbiased_split_passed=false` 与报告一致 | ✅ |
| E3 细节 nuance | — | 报告如实区分「有偏 miner 候选 2/10 percentile>0、0/10 严格门」（JSON `passed_preregistered_any=true` 仅指有偏候选，未被当作通过依据）；严格门 0/11 | ✅ |
| E1：0.005/0.02 示意线 + 教师近随机强制解释条款 | validation_plan §3.1（method §6.3） | 教师 OOF 0.5500 → OOF gap −0.0083 判「退化满足、不能判定」；in-sample gap 0.108>0.02 → 函数保真不成立 | ✅ |
| Go 线：B3 vs B1 ≥0.01 且 CI>0；B3 不劣于 B2b | validation_plan §3.4（method §5.6） | OOF Δ−0.0158、test/OOT B3−B2b 显著为负 → 未满足 | ✅ |
| No-Go：打不过 B2b 且无可量化优势 | validation_plan §3.4 | 触发（B3 test/OOT 显著更差；无量化优势） | ✅ |
| MDE/种子/B：MDE80=2.8·SE_Δ、seed 20261220、B≥2000（最终 5000）、2 折 seed 42、XGB 固定超参 | metrics.md §5–§6 | 报告与 JSON meta 全部一致；未宣称任何低于 MDE 的差异 | ✅ |

**结论：No-Go 判定与冻结判据一致，未发现私改阈值或事后放宽。**

## 5. OOT 预算与泄漏纪律 ✅

- `results/oot_read_ledger.jsonl`：第 2 次读取 `label_read_start` / `label_read_completed` 留痕（2026-12-19T20:05→20:13Z）。
- `results/final_oot_read.json` meta：`oot_read_count=2 / oot_read_budget=2`、`flags_read_once=true`。
- 本 QA 只读已落盘 JSON 与 sample_id 元数据；未读 test/oot flag；未运行 `--execute`。
- 注意：`final_oot_read.py` 存在 `--allow-reread` 旁路参数——已在 README「不要做」中明确禁用。

## 6. 测试 ✅

`uv run pytest`：**135 passed**, 1 warning, 3 subtests passed（49.02s）。warning 来自 `test_evaluation` 的退化重采样预期用例（全单类样本跳过计数），非问题。

## 7. 结论

**交付一致性检查通过**：冻结协议未被修改；41 项关键数字 40 项精确一致，唯一差异为 E3 G_rand 的显示舍入（39.65 应为 39.64，不影响 ΔG/CI/裁决，未改）；Go/No-Go 判据与预注册一致；OOT 预算账本完整（2/2）；135 测试全绿。**No-Go 结论成立，交付可发布。**