# E5 · RSI 验证 — 可行性与过程指标（阶段 B）

> 生成：2026-12-20 · W4 阶段 B · 数据纪律：只用 train；**未读 `test.flag` / `oot.flag`**。
> 预注册：`docs/validation_plan.md` §3.5；机器可读：`results/validation_e5_rsi.json`。
> 复现：`uv run python -m experiments.exp_e5_rsi`

## 0. 总结

**RSI 本体（策略强化）在本数据集上不可建立，本报告只给 feasibility 与过程指标。** 真实 DSH namer 对所有候选弃权（0/11 通过；本阶段 6 次真实调用 0 ok / 6 abstain），案例库仅 11 个唯一候选、1 轮、0 个人工接受的提案 → 元层 Boosting 与裁判先行都**不满足最小样本条件**，不计算、不宣称；唯一实测的是资产版本化/回滚可复现与案例库/playbook 过程指标。

## 1. Feasibility 矩阵

| 分项 | 状态 | 依据 / 结果 |
|---|---|---|
| 资产版本化 + 回滚 | **可测（已测）** | 种子 taxonomy 保存→重载：`version` 一致（`d888889b5b0e3eb9`）、`joint_version` 一致（`569d02b66d1067e9`，as_of = train sha `9f4263d4573fd54d`）；正式真实循环的 round-1 快照 `taxonomy_round_1.json` 版本 == 种子（无编辑发生）；演练耗时 0.34s，成功 |
| 案例库 / playbook 闭环 | **可测（过程指标已测）** | 33 条案例（W3 smoke 16 + 本次 E4 17），11 个唯一 mined host 集 / 11 个唯一 prompt hash；1 轮；见下表 |
| 元层 Boosting | **仅 feasibility** | n_unique = 11（< ~150，method §5.7 估算 SE≈0.055 需 ~150 条）；n_rounds = 1（leave-one-round-out 无训练折）；**0 个 shadow / 人工接受的提案**（没有 accept 正例，label 失衡）。未计算 LOO AUC（算了就是伪造统计量） |
| 裁判先行（judge calibration） | **未运行 / 仅 feasibility** | 人工裁决 n=0（要求 n≥200、裁决 AUC≥0.8 且 CI 下界>0.7）；reviewer 未接入（同模型评审违反 method §5.6 红线且无人工抽检）→ 结论：不得自动晋升，维持人工签署 G6 |
| 产物强化（体系变好） | **仅里程碑** | 只在最终 OOT 一次裁决（见 `reports/validation_report.md`）；select 侧 B3 读数见 E4 |
| 策略强化（RSI 本体：跨时间/跨任务命中率提升） | **无法判定（仅 feasibility）** | 单一任务 + 单一 train 窗口 + 单一标签定义；test/oot 用户 100% 与 train 重叠（无未见用户/任务总体）；无 L3 线上反馈。**不得宣称 RSI 本体成立** |
| HITL 不变式 | **成立** | 循环从未自动晋升（0 shadow、0 自动 active）；G6 恒为「待人工签署」 |

## 2. 案例库 / playbook 过程指标（33 条案例，去重后 11 个候选）

| 指标 | 值 | 预注册目标 / 说明 |
|---|---|---|
| 案例行数 / 唯一 host 集 / 唯一 prompt hash | 33 / 11 / 11 | 多轮/多 run 重复评估同一批候选（duplicate share 0.667） |
| 轮次 | [1] | 每 run 只 1 轮；无多轮证据累积 |
| 裁决 `verdict` | rejected 27 / proposed 6 / **shadow 0** | proposed 全部为规则回退命名（非真实 semantic name）；无人工接受 |
| 命名来源 | dsh 6 / cache 5 / fallback_rule 22 | 真实 DSH + 缓存 = 11 条（对应 11 个唯一候选） |
| **真实命名通过率** | **0 / 11 = 0.0**（ok 0，abstain 11） | 预注册目标 ≥ 0.30 → **远未达标**；本阶段 6 次真实调用 0 ok / 6 abstain，0 error |
| 拒绝原因计数 | `R-NAMER-ABSTAIN` 11、`R-CTL` 16、`R-NAMER-FALLBACK` 6、`R-PLACEBO` 6 | 最常见拒绝原因是「未赢同基数对照」与「命名弃权」 |
| **被拒原因 → playbook 规则覆盖率** | **11 / 39 = 28.2%**（仅 `R-NAMER-ABSTAIN`→R-4 能映射） | 预注册目标 ≥ 80% → 未达标；`R-CTL` / `R-PLACEBO` / `R-NAMER-FALLBACK` 尚无规则 ID → playbook 需新增条目（如 R-6「同基数对照未过即拒」、R-7「低于 placebo 校正噪声底即拒」、R-8「规则回退命名不得进 shadow」） |
| 重复提案率 | 33 行 / 11 唯一 host 集（重复占比 0.667） | 跨 run 重复评估同一批候选；多轮探索退出的真实多轮尚未发生 |
| 代理指标失效率（红线 >50%） | **不可测** | 需要专家裁决「CV 增益>X 的提案是否有业务价值」，PoC 无人工标注；只登记定义 |

## 3. 元层 / 裁判先行（为何不计算统计量）

- **元层 Boosting**：method §5.7 要求用 `leave-one-round-out` 排序 AUC 的 95% CI 下界 > 0.5 或置换检验 p < 0.05；当前只有 **1 轮**（LOO 没有训练轮次）、**11 个唯一候选**（<100）、**0 个被接受正例**（proposed 均来自规则回退、无语义名）。因此 `meta_layer_eval` 在数学上不可识别，报告 `testable=false`，不输出 AUC/p。
- **裁判先行**：`n_human_adjudications = 0`；门槛要求 n≥200、裁决 AUC≥0.8 且 CI 下界>0.7（含 placebo 负样本）。未达门槛 → 不启动自动评审晋升；所有晋升路径仍由 G6 人工签署封锁。
- **人工签署**：本轮 0 shadow、0 active 变更；真实 DSH namer 6/6 abstain 使得循环完全不改体系（`d888889b5b0e3eb9` 不变）。

## 4. 结论

1. **RSI 尚未建立**：`rsI_established = false`。可测的只有工程资产（版本哈希/回滚一致）和过程指标（命名 0/11、playbook 覆盖 28.2%）。
2. **哪些只能是 feasibility**：元层 Boosting（样本量/轮次/正例均不够）、裁判先行（无人工裁决）、策略强化（单任务 + 用户全重叠 + 无 L3）、产物强化（仅最终 OOT 一次）。
3. **下一步（若要继续 RSI）**：① 真实多轮（≥3 轮、每轮 50 条候选→~150 条提案）；② 先做裁判校准（≥200 条人工裁决含 placebo 负样本，换评审模型 + 人工抽检 ≥10%）；③ playbook 补齐 `R-CTL`/`R-PLACEBO`/`R-NAMER-FALLBACK` 规则 ID；④ 多任务/多时间窗才有策略强化的可识别设计；⑤ 任何晋升仍需 G6 人工签署。

**诚实边界**：本报告没有计算/宣称任何 RSI 统计显著性或策略强化结论；33 条案例中 22 条是规则回退命名（非 LLM 语义名），11 条真实 DSH 响应全部 abstain；单任务、用户全重叠、无 L3 反馈；未读 test/oot flag。
