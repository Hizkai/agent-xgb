# 验证报告（阶段 B 最终 · 给 owner）

> 生成：2026-12-20 · W4（验证 / RSI 实验）· 指标协议：`docs/metrics.md` v1（冻结，未改任何阈值）
> 数据：CERT r5.2 URL 序列（train 2000 用户/99 正例 · test 1910/86 · oot 1888/76，用户 100% 重叠）
> 预注册方案：`docs/validation_plan.md`；阶段 A 读数：`reports/validation_notes_stage_a.md`、`reports/gates_compression.md`
> 阶段 B 明细：`reports/gates_calibration.md`、`reports/gates_semantic_control.md`、`reports/validation_e4_growth.md`、`reports/validation_e5_rsi.md`、`reports/validation_e6_robustness.md`
> **OOT 预算：2 次已用尽（基线第 1 次 + 本次最终第 2 次），账本：`results/oot_read_ledger.jsonl`；最终读数：`results/final_oot_read.json`（只读一次）。**

---

## 0. 一句话结论：**No-Go**（按预注册判据）

在冻结的验证协议下，**六个闸门没有任何一个成立**：E1 压缩闸门因教师近随机而退化（不能判定），E2 校准、E3 语义对照、E4 生长验证全部未通过，E5 RSI 仅完成可行性、RSI 本体不可建立，E6 稳健性显示 OOF 近随机 + 用户记忆。最终 OOT North Star 上 **B2b（0.922）> B3（0.821）> B1（0.778）> B0（0.677）**（B3 显著低于 B2b，与 B1 差异 CI 含 0），但**用户不相交探针**把所有模型打回随机（AUC 0.44–0.52）——**外部高 AUC 是「已知用户记忆 + 标签跨窗持续」，不是泛化**。**不建议按当前方法/数据继续投入生长路线 PoC**；若要转活，需要更多独立样本/时间窗、真正未被种子层占满的窄语义候选、人工评审与签署、以及更合适的任务/特征厚度（见 §6）。

---

## 1. 目标与指标回顾（简短，细节引用 `docs/metrics.md`）

- **要回答**：让 agent 借鉴 XGBoost 机制（残差增益 / Newton 权重）自动生长语义打标体系，并靠 RSI 持续强化，是否在真实数据上成立。两条路线：A 可读替身（≤30–40 标签压缩厚模型）、B 语义提升树/生长。
- **主指标（冻结）**：**OOT ROC-AUC = North Star**（最终一次性读数）；**select / 一切接受决策只用 train OOF ROC-AUC**（2 折用户分层、固定 XGB 超参、seed 42、配对 bootstrap B≥2000 / 最终 B=5000、seed 20261220）；护栏 AP 与 Recall@5%；接受门 G1–G6（CI>0 / 两折同向 / Δ≥MDE80 且 ≥0.01 / ΔR@5% CI 下界≥−0.05 / ΔAP CI 下界≥−0.03 / 人工签署）。
- **关键事实**（阶段 A 已确认）：test/oot 用户 100% ⊆ train（0 未见用户）→ 外部 AUC 是「已知用户跨时间排序」，不是新用户泛化；**新用户泛化的诚实估计 = train OOF**。train OOF 基线近随机（B0 0.5431 / B1 0.5658 / B2b 0.5500），in-sample 0.995–1.000；实测 OOF MDE80 ≈ 0.054–0.088，OOT/test MDE80 ≈ 0.025–0.039（ΔAUC 0.005 基本不可检测）。

---

## 2. 全部闸门结果总表

| 闸门 | 假设 | 主读数 | 预注册判据 | 结果 | 详细报告 |
|---|---|---|---|---|---|
| **E1 压缩损失**（路线 A） | ≤30–40 可读标签桩可压缩教师（掉 ≤0.005） | 教师 B2b OOF 0.5500；学生@40 OOF 0.5584（gap **−0.0083**，ΔCI [−0.060, +0.072]）；学生@5 已 0.580；in-sample 学生 0.892 vs 教师 1.000（gap **0.108**） | gap≤0.005 成立 / 0.005–0.02 部分 / >0.02 不成立（示意线） | **退化（无法判定）**：OOF 机械落入「成立」但教师近随机；函数保真口径 gap 0.108 > 0.02 → 不成立 | `reports/gates_compression.md` |
| **E2 校准闸门**（路线 B 前置） | Spearman(残差增益 G, 重训 ΔAUC) > 0 | **primary nested：ρ=−0.1166，单侧 p=0.7716，CI [−0.440, +0.212]，n=42**；oof 并行（有偏）：ρ=+0.4392 p=0.0019 | ρ>0 且单侧置换 p<0.05 | **未通过**（oof 的「通过」是同一批用户挖掘+评估的选择偏差伪相关：mined+0.676 → nested −0.064） | `reports/gates_calibration.md` |
| **E3 语义 vs 同基数对照** | 语义分裂增益 > 同基数非语义切分 | 无偏种子分裂（cloud_storage→3 子）：G_sem 36.56 vs G_ctl 35.37 / G_rand 39.64 → ΔG **−3.08**，CI **[−28.64, +0.65]**；10 个有偏 miner 候选 2/10 percentile>0、**0/10 严格门** | ΔG 用户级 bootstrap CI 下界 > 0 | **未通过**（语义分裂未赢过频次分位/随机对照；甚至低于随机分组均值） | `reports/gates_semantic_control.md` |
| **E4 生长验证 / B3** | B3 显著优于 B1 / B2b 并过 G1–G5 | B3 OOF **0.5500**（AP 0.0732，R@5% 0.081）vs B1 0.5658 / B2b 0.5500 / B0 0.5431；B3−B1 Δ **−0.0158** [−0.076, +0.042]；B3−B2b **−0.0000** [−0.062, +0.061]；B3−B0 +0.0069 [−0.054, +0.065]；G1–G4 全 ✗；真实 DSH 生长循环 **namer 0/6 通过**、0 shadow、体系不变 | G1–G5 + G6；Go 线 B3 vs B1 ≥0.01 等 | **未通过**（全部 CI 含 0，Δ ≪ MDE80 0.084–0.088；无候选可晋升；Go 判据不满足） | `reports/validation_e4_growth.md` |
| **E5 RSI** | 案例库/playbook/元层/裁判先行可验证、策略强化可度量 | 33 案例 / 11 唯一候选 / 1 轮 / 0 shadow；真实 DSH 命名 **0/11**；被拒原因→playbook 覆盖 **28.2%**；元层不可测（n=11、1 轮、0 接受正例）；裁判人工裁决 n=0；回滚演练成功 | 元层 p<0.05 或 LOO AUC CI下界>0.5；裁判 n≥200 & AUC≥0.8 & CI下界>0.7；策略强化需跨时间/任务 | **RSI 未建立**（仅工程可测项 + feasibility；不计算/不宣称元层与裁判） | `reports/validation_e5_rsi.md` |
| **E6 稳健性** | 增益非记忆/大户/短窗/漂移假象 | train OOF 近随机（B3 0.5500）vs in-sample 1.0000；top 1% 大户 0 正例、去大户 Δ 不变；前 50%/25% 窗 B3 OOF 0.5658/0.5212（CI 含 0）；1 个月窗 154/292 特征 PSI>0.25，压力测试 B3 0.550→0.500；多 seed B3 噪声 MDE80 0.028–0.030 | 见 validation_plan §3.6 | **无稳健增益可证实**；记忆/漂移/噪声画像与基线一致 | `reports/validation_e6_robustness.md` |
| **最终 OOT / test** | North Star + 用户重叠混淆 | **OOT**：B2b **0.922** > B3 **0.821** > B1 0.778 > B0 0.677；B3−B2b **−0.1015** [−0.140, −0.065]；B3−B1 +0.0428 [−0.003, +0.091]；B3−B0 +0.1435 [+0.080, +0.210]。**用户不相交探针**：OOT AUC 全部 ≈ 随机（B3 0.477 / B1 0.511 / B2b 0.436 / B0 0.491） | 一次性报告（不做接受决策） | **已知用户跨时间排序成立但不能当泛化**；B3 显著劣于 B2b；用户不相交时无任何模型有信号 | `results/final_oot_read.json` |

---

## 3. 各闸门要点

### E1 · 压缩损失（阶段 A，`reports/gates_compression.md`）

- 教师 = B2b（222 列 XGB，train OOF 0.5500）；学生 = 纯标签桩加法模型（B1 种子阈值 + Top-100 host 存在性共 115 候选，前向贪心 + Newton/IRLS λ=1.0）。
- 曲线：m=5/10/20/30/40 学生 OOF AUC = 0.5800 / 0.5740 / 0.5773 / 0.5759 / 0.5584（gap = −0.030/−0.024/−0.027/−0.026/−0.008，全部 CI 含 0）；in-sample 学生 0.7208 → 0.8921，教师 1.0000（in-sample gap 0.108）。
- **判读**：按 method §6.3 示意线，m=40 的 OOF gap −0.0083 ≤ 0.005 机械「成立」，但**教师本身近随机**（OOF 0.550），属于退化满足，**不能作为路线 A 成立证据**；OOF 早在 5 个标签就封顶（0.580），继续加标签只拟合教师记忆函数；in-sample gap 0.108 > 0.02 说明 40 个加法桩表达不了教师函数。

### E2 · 校准闸门（正式，`reports/gates_calibration.md`）

- main=B1（OOF 0.5658）；42 个候选 = 31 个窄矿工候选（两个 train 半集分别挖：mhr 0.20/0.15/0.10，覆盖 7.6–20%，nested 口径）+ 10 个固定语义种子标签（覆盖 32.7–92.9%）+ 1 个固定种子语义分裂（`topic.cloud_storage`）。
- **primary nested（无偏）**：ρ = **−0.1166**（p_one=0.772，CI [−0.440, +0.212]）→ **未通过**。mined-only ρ=−0.064；fixed-only ρ=+0.582（n=11，p=0.038 但 CI [−0.056,+0.908] 含 0，**仅 suggestive**）。
- **oof parallel（有偏）**：ρ = +0.4392（p=0.0019）；mined-only ρ=+0.6761 —— 典型选择偏差伪相关（同一批用户既挖候选又算 G/ΔAUC）。ΔAUC 点估计本身并无提升：mined nested 均值 −0.0043（sd 0.0110），fixed −0.0004（sd 0.0153），全部 ≪ MDE80 0.054。
- **DSH namer probe**：5 个窄矿工候选真实调用，**5/5 abstain**（0 ok / 0 error），弃权理由均为跨品类无共同语义。
- **结论**：便宜粗筛（残差增益排序未见用户 ΔAUC）**未获证实**；路线 B 的「先便宜粗筛」不合法。

### E3 · 语义 vs 同基数非语义对照（`reports/gates_semantic_control.md`）

- main=B3（OOF 0.5500）；无偏固定语义分裂 `topic.cloud_storage`（10 hosts）→ `cloud_drive`/`doc_sharing`/`file_sharing`，残差来自移除父特征组后重训：`G_split` 36.56；`G_ctl`（父内频次分位块，同基数）= 35.37；`G_rand`（200 随机 host 组均值）= **39.64**（q95 46.65）；**ΔG = −3.08，95% CI [−28.64, +0.65]** → **未通过**（CI 含 0，点估计为负）；placebo p=0.005（超过噪声底，说明任何细化都过 placebo）。
- 异质性分裂候选：0 个（B3 残差上）。窄 miner 派生候选 10 个（选择偏差）：placebo 9/10 过；percentile CI 下界 >0 仅 2/10；**严格门 ci_low_gate>0 为 0/10**（`ci_low_gate = min(percentile, normal)`，凸性使 percentile 上偏）。
- **结论**：「语义有用」未成立；只剩省人力/可解释/合规的工程价值主张（且未在本 PoC 量化）。

### E4 · 生长循环验证（`reports/validation_e4_growth.md`）

- B3 = B0（22）+ 种子 taxonomy 标签特征（270）= 292 列，OOF AUC **0.5500**（与 W3 smoke 完全一致）；vs B1 −0.0158 [−0.076, +0.042]、vs B2b −0.0000 [−0.062, +0.061]、vs B0 +0.0069 [−0.054, +0.065]；G1–G4 全未过，G5 在 B3−B2b/B0 过；所有 Δ 远小于 MDE80 0.084–0.088；两折方向不一致。
- **真实生长循环（nested 正式口径）**：6 个候选，真实 DSH namer **6 次真实调用全部 abstain（0/6 通过）** → 0 shadow、体系版本不变（`d888889b5b0e3eb9`）。
- **fallback 机械校验**：nested 强制重训 +0.0095 [−0.0401, +0.0560]（CI 含 0，stay_shadow）vs oof 强制重训 +0.0655 [+0.0319, +0.0981]（**有偏**，forced 不改裁决）→ 同一候选构造下选择偏差 ~7×；与 W3 审计（loop +0.074 vs nested +0.026/+0.025）一致。
- 审计三问（B3）：Q1 种子标签 16/30 覆盖 >95%、263/435 对 Jaccard >0.7（高度冗余），5 个场景标签与 B1 规则命中 Jaccard 0.91–1.00；Q2 top 1% 大户 0 正例、去大户后 Δ 不变、in-sample 仍 1.0；Q3 half/quarter B3 OOF 0.5658/0.5212（CI 含 0），in-sample 仍 1.0。
- 分层：tail 份额三档 B3−B1 Δ +0.032/−0.035/−0.036，CI 全含 0，无 head/tail 结论。

### E5 · RSI 可行性（`reports/validation_e5_rsi.md`）

- 33 条案例（16 W3 smoke + 17 E4），11 个唯一候选，1 轮，0 shadow、0 人工接受；真实 DSH/cache 命名 **0/11 通过**（全 abstain）；被拒原因→playbook 规则覆盖 **28.2%**（仅 `R-NAMER-ABSTAIN`→R-4 可映射，`R-CTL`/`R-PLACEBO`/`R-NAMER-FALLBACK` 尚无规则 ID）；重复提案占比 0.667（同一批候选重复评估）。
- **元层 Boosting**：n=11（<~150）、1 轮（LOO 无训练折）、0 接受正例 → **不可测，未计算**（不伪造统计量）。**裁判先行**：人工裁决 n=0（要求 n≥200、AUC≥0.8、CI 下界>0.7）→ 未运行，不得自动晋升（G6 待人工）。
- **资产版本化/回滚**：seed taxonomy 保存→重载 version `d888889b5b0e3eb9` 与 joint `569d02b66d1067e9` 一致；真实循环 round-1 快照 == 种子；回滚演练成功（0.34s）。
- **策略强化（RSI 本体）**：单任务 + 用户全重叠 + 无 L3 → **无法判定，仅 feasibility**；不得宣称 RSI 成立。

### E6 · 稳健性（`reports/validation_e6_robustness.md` + 阶段 A）

- 阶段 A 基线：OOF vs in-sample 复核 abs_diff=0.0；审计三问 Q1（B1 高频类目 88% 覆盖、Jaccard~0.8、与词袋共线）、Q2（top1% 大户 0 正例，去大户不变）、Q3（短窗增益不显著、记忆 1.0）、head/torso/tail 无梯度、1 个月窗 PSI 9–16/压力测试掉到随机、功效表（近同 seed MDE80≈0.033；Δ0.01 需 ~10.6× 独立样本，重复轮次不缩 CI）。
- 阶段 B B3：OOF 0.5500 vs in-sample 1.0000；多 seed MDE80 0.028–0.030；末月特征 PSI 154/292>0.25（中位 0.300，最大 16.0），压力测试 B3 0.5500→0.4998（ΔAUC −0.050 [−0.107,+0.013]，ΔAP −0.0247 [−0.0568,−0.0029]）。

### 用户重叠混淆（贯穿全程）

- test/oot 用户 **100% 与 train 重叠（0 未见用户，仅 sample_id 元数据）**；in-sample 0.995–1.000 vs OOF 0.54–0.57。
- 本报告在最终读取里额外做了**用户不相交探针**：对每个 split，用两个 half-train 模型（各仅见 1000 个 train 用户）给另一半用户的 test/oot 行打分（每个用户从未在拟合中出现）：
  - **OOT**：AUC B3 0.4767 / B1 0.5110 / B2b 0.4363 / B0 0.4905（全部 CI 跨 0.5；B3−B2b +0.0404 [−0.030, +0.110]；B3−B1 −0.0343 [−0.095, +0.026]）。
  - **test**：AUC B3 0.5028 / B1 0.5180 / B2b 0.4669 / B0 0.5243（B3−B1 −0.0151 [−0.083, +0.048]）。
- **含义**：普通外部读数（full-train 模型）的 0.82–0.92 是 **已知用户识别 + 标签跨窗持续**；一旦换成模型从未见过的用户，所有模型（含 B2b）都无信号（B2b 甚至低于随机，说明它对已见 host 画像过拟合）。**这正是 method「验证器先于生成器」「审计三问」要防的代理指标失真，在我们自己的最终里程碑上被实证。**

### 最终 OOT / test 读数（唯一一次；`results/final_oot_read.json`）

**OOT（North Star；n=1888，正例 76）**

| 模型 | ROC-AUC [95% CI] | AP | R@1% | R@2% | R@5% | R@100 | KS |
|---|---|---:|---:|---:|---:|---:|---:|
| **B2b**（Top-200 host 词袋） | **0.9220** [0.8730, 0.9625] | 0.7126 | 0.250 | 0.461 | 0.684 | 0.697 | 0.748 |
| **B3**（种子 taxonomy 特征） | **0.8205** [0.7684, 0.8687] | 0.2829 | 0.132 | 0.224 | 0.368 | 0.382 | 0.508 |
| B1（场景种子规则） | 0.7777 [0.7090, 0.8403] | 0.2858 | 0.171 | 0.211 | 0.355 | 0.355 | 0.491 |
| B0（结构） | 0.6770 [0.5991, 0.7509] | 0.2336 | 0.145 | 0.211 | 0.289 | 0.289 | 0.312 |

配对 Δ（B=5000，seed 20261220）：B3−B2b **−0.1015** [−0.1404, −0.0649]（MDE80 0.0542）；B3−B1 +0.0428 [−0.0034, +0.0905]（MDE80 0.0662）；B3−B0 +0.1435 [+0.0802, +0.2104]；B2b−B1 +0.1443 [+0.1001, +0.1938]；B2b−B0 +0.2449 [+0.1851, +0.3087]。

**test（1 个月窗，漂移混淆；n=1910，正例 86）**

| 模型 | ROC-AUC [95% CI] | AP | R@5% |
|---|---|---:|---:|
| B2b | 0.7413 [0.6923, 0.7904] | 0.1767 | 0.244 |
| B1 | 0.7017 [0.6452, 0.7540] | 0.1243 | 0.128 |
| B0 | 0.6639 [0.6030, 0.7211] | 0.0924 | 0.151 |
| B3 | 0.6473 [0.5943, 0.6990] | 0.0750 | 0.093 |

配对 Δ：B3−B2b **−0.0940** [−0.1503, −0.0379]；B3−B1 −0.0544 [−0.1157, +0.0084]；B3−B0 −0.0166 [−0.0870, +0.0570]；B2b−B1 +0.0396 [−0.0193, +0.1021]；B2b−B0 +0.0774 [+0.0208, +0.1352]。窗口漂移（1 个月 vs 8 个月）使 test 读数整体偏低、不可与 OOT 直接比（阶段 A 压力测试已实证）。

**读法**：OOT North Star 排序 **B2b > B3 > B1 > B0**；B3 比 B2b 差 0.10（CI 不含 0），比 B1 高 0.043 但 CI 略含 0；且三者（连同 B0）在用户不相交探针上全部回落到随机 → **OOT 排名只能解读为「已知用户跨时间稳定性」**，不能作为语义泛化或生长路线成功的证据。

---

## 4. Go / No-Go 逐条判定（method §5.6 / §7 / validation_plan）

| 判据 | 判定 | 依据 |
|---|---|---|
| 机制闸门 E1（压缩损失 ≤0.005） | **无法判定（退化）** | teacher OOF 0.550 近随机；OOF gap −0.008 是退化满足；in-sample gap 0.108 不成立 |
| 机制闸门 E2（Spearman 校准） | **未通过** | nested ρ=−0.117，p=0.77；oof 的 +0.44 是选择偏差 |
| 机制闸门 E3（语义 > 同基数对照） | **未通过** | 无偏语义分裂 ΔG −3.08，CI [−28.6, +0.65]；严格门 0/11 |
| E4 / Go：`B3 vs B1 ≥ 0.01` 且 CI 下界 > 0 | **未通过** | train OOF Δ −0.0158 [−0.076, +0.042]；test −0.0544 [−0.116, +0.008]；OOT +0.0428 [−0.003, +0.091]（CI 含 0） |
| E4 / Go：B3 不劣于 B2a / B2b | **未通过** | vs B2b：OOF −0.0000 CI 含 0；test −0.0940 显著更差；OOT −0.1015 显著更差；B2a 未单列（B0 为结构基线，B3−B0 OOF +0.007 CI 含 0） |
| E4 / Go：标签生长贡献（B3−B2b 净增量 > 0 + 可归因语义新列比例达标） | **未通过** | B3−B2b 净增量 0（CI 含 0）；真实循环 0 shadow / namer 0/6；无新增生长特征 |
| E4 / Go：B4 同工时人工对照（≥80% 或省 ≥50% 工时） | **无法判定** | 未组织人工对照 |
| E4 / Go：tier 一致性 κ ≥ 0.8 | **无法判定** | 未做多人标注 |
| E4 / Go：PSI < 0.25 | **未通过 / 不适用** | 1 个月窗特征 PSI 154/292 > 0.25；跨窗长不可比；未有候选级 PSI 门数据 |
| E4 / Go：成本可接受 | **通过** | 重训分钟级；DSH 真实调用 6（E4）+5（E2）+5（W3）=16 次，时间分钟级 |
| E3 / E2 的语义增量主张 | **未通过** | 见上；语义只剩工程价值（未量化） |
| E5：RSI 本体（跨时间/跨任务策略强化） | **无法判定（仅 feasibility）** | 单任务、用户全重叠、1 轮 11 候选 0 接受、无 L3、无人工裁决 |
| E5：元层 Boosting / 裁判先行 | **无法判定（样本不足）** | n=11<150 / 1 轮 / 0 正例；人工裁决 n=0<200 |
| No-Go 条件：打不过 B2b 且无可量化优势 | **触发** | B3 在 OOF 持平、test/OOT 显著更差；无成本/可读性优势被量化验证 |
| No-Go 条件：验证−测试增益差 > 50% | 未单独触发（无可比增益） | B3 vs B1 的 OOF Δ 与 test Δ 均不显著；选择偏差已在循环 oof/nested 对比中量化并只采信 nested |
| No-Go 条件：泄漏 / M6 反转 / κ<0.8 | 未发现泄漏；M6/κ 无数据 | 未读 OOT 直到最终一次；OOT 同窗长 8 个月，未见反转判据可算 |

### 最终判定：**No-Go（不继续当前生长路线 PoC）**

- **统计功效**：train OOF n=2000/99 正例，实测 MDE80 0.054–0.088（OOT/test 0.025–0.039）；所有 gate Δ 均远低于可检测阈值——即使方法有效，现有数据也不足以检测 0.01–0.02 级改进；任何「小提升」只能是 suggestive。
- **语义增量**：种子层已用 430/467 host 覆盖宽类目；剩余窄信号（leak_site 9 人、keylogger 3 人）覆盖率低于 0.5% 最小支撑；矿工在近随机残差下只能给出跨品类 host 混合体，DSH namer 0/16 真实调用全部弃权；无偏检验里语义分裂输给同基数对照。
- **结论可信度**：冻结协议、无泄漏（OOT 只用 2 次且 ledger 留痕）、用户重叠混淆被独立探针证实；「No-Go」是对**本数据 + 本方法 + 本配置**的诚实结论，不是实现异常。

---

## 5. 诚实边界

1. **OOT 读取**：全项目 2 次已用尽（基线 + 本次），`results/oot_read_ledger.jsonl` 记录本次 `oot_read_index=2`；结果文件落盘后不再改。
2. **样本量/功效**：train OOF 99 正例；OOT 76 / test 86；实测 MDE80 0.025–0.088；ΔAUC 0.005 不可检测；所有低于 MDE 的差异只记为 suggestive。同一批用户的重复轮次/重复 bootstrap 不缩小 CI；只有独立新用户/新时间窗才按 1/√R 累积。
3. **用户全重叠**：test/oot 用户 100% ⊆ train；外部 AUC 是「已知用户跨时间稳定性」；**用户不相交通道（本报告新增）显示所有模型 ≈ 随机**；任何泛化宣称必须引用 train OOF。
4. **教师近随机退化**：E1 的 OOF gap 小是因为教师本身 0.550；不能当路线 A 成功；in-sample 也表明 40 桩复现不了教师函数。
5. **候选池/语义偏移**：E2 固定语义标签覆盖 32.7–96.1%（偏离 0.5–20% 预注册理想），种子 taxonomy 没有更窄语义类目；E3 仅 1 个无偏分裂；异质性候选 0 个。
6. **RSI**：没有 L3、没有人工裁决、没有多轮/多任务；元层/裁判/策略强化均只 feasibility；不可宣称 RSI 或自动晋升。
7. **来源/设计**：单种子（42）、固定超参、单次 OOT；未做 B4 人工基线、未做 tier 多人一致性、未做约束编译/语义公理评估；未改 `docs/metrics.md` 任何阈值/种子/切分。

---

## 6. 下一步建议（若要转活）

1. **数据规模/切分（最高优先）**：需要更多**独立用户或时间窗**（按实测：检出 ΔAUC 0.02 需 ~2.6×（≈5.3k 用户）或 ρ≈0.99；0.01 需 ~10.6×（≈21k 用户））；并确保评估群体有**未见用户**（本数据全重叠，用户不相交探针是唯一诚实泛化读数）。
2. **重新设计语义候选**：种子层已占满宽类目；需要细粒度/品牌/路径级语义谓词（如 intent.job_hunt 这类）与不依赖 host 词袋的信号；先过 E3 同基数对照与 E2 nested 校准，再谈生长循环；不要把 oof 口径的 +0.065 当证据。
3. **路线 A**：需要一个在 select（train OOF）上非退化的强教师（当前 B0/B1/B2b/B3 全 0.54–0.57）；否则压缩损失闸门不可证伪。可先在更强特征集/任务上重测 E1。
4. **RSI**：先做裁判校准（≥200 条人工裁决含 placebo 负样本，换评审模型 + ≥10% 人工抽检）与真实多轮（≥3 轮、~150 条提案）再谈元层；playbook 需新增 `R-CTL`/`R-PLACEBO`/`R-NAMER-FALLBACK` 规则；所有晋升保留 G6 人工签署。
5. **增强项**：语义公理→XGB 约束（monotone/interaction）成本近零，可在任何更强模型上单独验证（看 score PSI / OOT 衰减）；但同样不能改变本数据统计功效不足的结论。
6. **不要再做的**：在 2000 用户/99 正例的 train OOF 上追逐 <0.02 的 ΔAUC、用 oof 配对重训接受候选、用外部 split 高 AUC 宣称泛化、或把同 model 的自动评审当晋升依据。

---

## 7. 交付物与复现

| 类别 | 文件 |
|---|---|
| 预注册方案 | `docs/validation_plan.md` |
| 阶段 A | `results/validation_stage_a.json`、`reports/validation_notes_stage_a.md`、`results/gates_compression.json`、`reports/gates_compression.md`、`results/gates_calibration_surrogate.json`、`reports/gates_calibration_surrogate.md` |
| E2 | `experiments/exp_e2_calibration.py`、`results/gates_calibration.json`、`reports/gates_calibration.md` |
| E3 | `experiments/exp_e3_semantic_control.py`、`results/gates_semantic_control.json`、`reports/gates_semantic_control.md` |
| E4 | `experiments/exp_e4_growth.py`、`results/validation_e4_growth.json`、`reports/validation_e4_growth.md`、`results/validation_e4_growth_loop_*/`、`results/validation_e4_case_library.jsonl` |
| E5 | `experiments/exp_e5_rsi.py`、`results/validation_e5_rsi.json`、`reports/validation_e5_rsi.md` |
| E6 | `experiments/exp_e6_robustness.py`、`results/validation_e6_robustness.json`、`reports/validation_e6_robustness.md` |
| 最终里程碑 | `experiments/final_oot_read.py`、`results/final_oot_read_dryrun.json`、`results/final_oot_read.json`、`results/oot_read_ledger.jsonl` |
| 工具/代码 | `src/agentxgb/rsi.py`、`experiments/{common,features,w3common}.py`、`tests/test_rsi.py`、`experiments/README.md` |

```sh
uv run python -m experiments.exp_e2_calibration        # E2（~15 min 含 paired_delta；可用 --skip-namer）
uv run python -m experiments.exp_e3_semantic_control   # E3（~30s）
uv run python -m experiments.exp_e4_growth             # E4（~6 min，含 3 个生长循环 run）
uv run python -m experiments.exp_e5_rsi                # E5（<1s）
uv run python -m experiments.exp_e6_robustness         # E6（~1 min）
uv run python -m experiments.final_oot_read --dry-run  # 已执行；不读 flag
# --execute 已执行一次（oot_read_count=2/2）；重复执行会被拒绝
uv run pytest
```

**最终声明**：本报告（`reports/validation_report.md`）与 `results/final_oot_read.json` 是最终版本；OOT 已读 2/2 次、之后不再读取；未改冻结协议，未 push。
