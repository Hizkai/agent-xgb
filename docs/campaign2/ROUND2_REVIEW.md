# ROUND2_REVIEW — Phase 2 Round 2 合规审查 + 基线冻结校验 + Round 3/4 计划

> 作者：C1（Protocol & 架构）· 2026-12-20 ~15:40 · 分支 `Hizkai/agent-xgb`，已随项目收尾推送至公开仓库
> 输入：`annex_curlie.md`（C1，`1f4fbf9`）、`CURLIE_BASELINES.md`（C2，`12222f0`）、`CURLIE_SEMANTIC_V1.md`（C3，`f87646c`）、`CURLIE_HARNESS.md`（C4，`ad3a468`）、`DATA_CANDIDATES.md`（C2，`a8a8dbd`）、`results/campaign2/curlie_baselines.json` / `curlie_audit*.json` / `curlie_harness_dryrun.json`。
> 性质：合规审查 + 裁决 + 预注册 Round 3 决策点。**不改 annex/V3 原文**；本文件的决策点是 annex 框架内的执行规则（annex §8.6 平台期转向授权 + V3 §4.5 失败分支的具体化），commit 即生效，先于 Round 3 实验。
> 产物：本文件 + `results/campaign2/curlie_baseline_freeze.json`（C1 校验生成，provisional，§2）。

---

## 0. 一页结论

1. **C2 基线工作整体合规、质量高**：全量加载 + 指纹一致 + 退化审计补全（跨 split 重叠 0、品牌敏感性无影响、TLD 非捷径）+ 阈值政策/指标按 annex。**4 项偏差**：B_charword 用 SGD 代 LR（**须补测**，唯一可能改变最强基线身份的偏差）；B_tfidf_xgb 用 SVD128 代 top-20k（披露即可，远低于最强）；B_emb 未跑（确认前必须补，基线冻结不需要）；网格在子样本选（披露即可）。
2. **C3 单标签子集发现可接受（披露充分），但全部数字是探索级**：临时基线 0.3703 与 C2 的 0.4473 差异由 **5 个因素**叠加（指标定义/词表规模/C/收敛/子集，§1.2），不是 annex 基线；v1/v1.1 必须在统一 harness + 全量 train/val + 冻结最强基线上重跑后才能进门裁决。负拼接增量（−0.0129）方向上与 Phase 1 A3 一致，但部分是优化假象，残差阶段重跑会澄清。
3. **C4 harness 满足 annex §9 全部确认组件**（门禁/账本/freeze/checkpoint/门判定/残差/规则层，197 tests passed，干跑不读 test）；待办：真 B_emb、C3 adapter、三对照封装、嵌套选择复现、确认干跑核对单。
4. **基线冻结校验通过（provisional）**：最强经典 = **B_char_lr（val macro-F1 0.4473）**，数字/阈值向量/argmax/无 test 声明全部核对一致；`curlie_baseline_freeze.json` 已生成（身份/配置/阈值 hash `7d571a49…`/选择计数 7 模型 15 配置/无 test 声明/条件）。**A5 前意见：有条件同意**——最终冻结等 B_charword_lr 补测（或预注册豁免）。
5. **Round 3 决策点已预注册**（§3）：T1 ~17:30 残差 v0 + 同预算词法对照 → CONTINUE / UPGRADE-ONLY / PIVOT 三分支；T2 ~19:15 每数据集 GO/SKIP 确认。**当前无任何档位可宣称**（可读替身保留率仅 51%，非劣退路也需残差 Δ≈0 证据）；诚实负结果 + 描述性知识是合格交付。

---

## 1. Round 2 合规审查

### 1.1 C2（CURLIE_BASELINES）相对 annex 的偏差与裁决

| # | 偏差 | annex 条款 | 影响评估 | **C1 裁决** |
|---|---|---|---|---|
| 1 | **B_charword 用 SGD log-loss（alpha 3e-6）代 LR（C 网格）**；理由：liblinear 在 100k×~78k 并集单次 >5min，全量不可行 | §4 B_charword = char+word TF-IDF + LR | **可能改变最强基线身份**：char 族 LR(C=10) 比 SGD 高 **+0.0120**（0.4473 vs 0.4353）；若同幅 uplift 转移到并集，B_charword_lr ≈ 0.4404+0.012 ≈ **0.4524 > 0.4473**。不确定 → 必须实测，不能假设 | **须补测**（最终冻结前）：C 网格在 100k/30k 子样本选（同 C2 政策），选定 C 全量 train 重拟合，solver 可用 **lbfgs（tol≤1e-4, max_iter≥200）** 或 liblinear；时间盒 45 分钟。若 val macro-F1 > 0.4473 → 最强 = B_charword，重生成冻结；若确实不可行 → **预注册豁免**（annex 升 v1.1，披露 SGD 替代 + uplift 不确定性，A5 前 commit）。反 strawman 原则（V3 §3.2）要求对照 = 预注册家族实测最强者 |
| 2 | **B_tfidf_xgb 用 char TF-IDF→SVD128→XGB（固定参数）代 top-20k TF-IDF + XGB 网格** | §4 B_tfidf_xgb | 0.2796 ≪ 0.4473，XGB 家族不可能成为最强；SVD128 仅解释 16.5% 方差，是弱代表 | **披露即可**。C4 harness 已实现 annex 版（top-20k + depth{4,6}×lr{0.05,0.1} 网格），可选补跑作家族完整性（描述性）；不补跑不影响最强判定。冻结文件记录 source_name 映射 |
| 3 | **B_emb 参考线未跑**（C4 有 SVD128→LR 近似，明确非预训练编码器） | §4 B_emb = 冻结预训练编码器 + LR，强制披露 | 不入经典族、不影响最强判定；但**确认电池必须含真 B_emb**（强跑通档 + 强制披露） | **确认前必须补**（C4：`uv add sentence-transformers`，冻结模型名/版本哈希；域名多语种 → 建议多语种 MiniLM 类小模型；编码 domain 字符串）。若下载不可行 → 近似线明确标注「非预训练」，**强跑通档不可用**，披露。基线冻结不依赖它 |
| 4 | 超参网格在 **100k/30k 子样本**选（annex 写「val 选小网格」）；并列容差 0.003 | §4 / §2.1 | 选择仍只用 train/val；终模型全量 train 重拟合、阈值完整 val 重选；容差 0.003 < 最强差距 0.0069，不影响 argmax | **披露即可**。子样本网格是算力优化，终值全量；容差规则记录在冻结文件 |

**合规确认（无偏差项）**：指纹三 split 一致；归一化按 annex（lowercase + 去 www，2 个边界域名 uz/coop 披露未删）；阈值政策（网格 0.05–0.95、并列取小、val 选定）与 C4 实现逐位对拍一致；主指标 macro-F1 + 全套辅指标；全量 train 拟合；**test 标签零读取**（仅 domain 列审计）；B_maj 用类先验（annex 原文如此）；退化审计补全（品牌同 stem 6.72%/6.86% + 去品牌敏感性 0.4474≈0.4473 → 无品牌泄漏；TLD-only 0.1752 ≪ 0.4473 → 非捷径主导；H1'/H2' 通过）。

### 1.2 C3（CURLIE_SEMANTIC_V1）：单标签子集 + 临时基线差异归因

**子集使用裁决：可接受（探索级），须重跑进门。**
- C3 用单标签子集（train 556,128 / val 158,902，去掉 1.89%/1.88% 多标签行）做快速发现迭代，**header 已披露**子集、临时基线、未收敛、无对照、v1.1 selection-bias。C3 在 annex/C2 发布前开工（时间交错），善意且透明，**无纪律违规**。
- 但 annex 任务口径 = **全量 14 OvR binary + macro-F1@val 阈值**；子集数字与 C2 全量数字**不可直接比**。**一切门裁决/冻结/报告必须用统一 harness + 全量 train/val + annex 指标重跑 v1/v1.1**（C4 adapter + 冻结最强基线）。
- v1.1 谓词 provenance=growth、看 train 误差设计（非 val）、与 a_priori 分开统计——**好纪律，保留**；同 val 反复评估的 winner's curse 由 pristine test 一次确认吸收（annex §3.2）。

**临时基线 0.3703 vs C2 0.4473（Δ≈0.077）五因素归因**（非单一原因，不可比）：

| # | 因素 | 证据 | 量级估计 |
|---|---|---|---|
| 1 | **指标定义**：C3 = 单标签 argmax 排他 macro-F1（无逐类调阈值）；annex/C2 = 14 OvR binary @ val 调阈值 | C2 同模型 macro-F1@0.5 = **0.3826** vs tuned **0.4473**（仅阈值政策就 +0.065）；C3 的 0.3703 接近未调阈值水平 | **主因**（~0.06 量级） |
| 2 | **词表规模**：C3 char TF-IDF 无 max_features 上限 → **48.5 万维**；C2 = 50k 上限 | C3 §2.1「48.5 万维稀疏矩阵」；C2 §3.3 max_features=50000 | 特征空间不同，方向不定 |
| 3 | **正则 C**：C3 C=1.0；C2 选定 C=10 | C2 子样本网格 C=1 0.3863 vs C=10 0.3950 | ~+0.009 |
| 4 | **收敛**：C3 lbfgs tol 1e-3 ≤100 轮（自述未收敛）；C2 liblinear max_iter=300 | C3 §2.1/§5.2 | 未定（组合模型更欠收敛 → 负 Δ 部分是优化假象） |
| 5 | **子集**：val 158,902（单标签）vs 161,950（全量） | 多标签 3,048 行移除，per-class support/macro 构成微变 | 小 |

**结论**：C3 的「强线性基线」不是 annex 基线；**−0.0129 拼接负增量是探索级信号**（方向与 Phase 1 A3 一致，但含优化假象），**+0.0606 弱 XGB 正增量不支撑任何宣称**（弱基线、绝对水平 0.2633 < 线性 0.37）。残差阶段 + 收敛基线重跑（Round 3 C4）会给出可裁决数字。C3 的自我判断（「本轮没有跑通」§0.6）**正确且诚实**。

### 1.3 C4（CURLIE_HARNESS）相对 annex §9 的符合性

| annex §9 / §7 / §8 要求 | 状态 | 证据 |
|---|---|---|
| test 物理隔离（发现加载 raise）+ 指纹锁（test 全哈希） | ✓ | `load_curlie_split("test")` 无条件 raise；篡改文件 → FingerprintError 且账本仍 0 |
| 账本先行追加 + budget=1 + 超预算/重复 raise | ✓ | 固定顺序：freeze 校验 → 哈希 → 预算 → **先 append** → 再读 parquet；单测 |
| freeze schema（method/candidate/thresholds_registry/selection_count/signoff/拒覆盖） | ✓ | `campaign2.curlie.method_freeze.v1`；DRY_RUN 签署真实模式拒绝；篡改拒绝 |
| checkpoint 化确认执行器（resume 不重读 test/不追加账本） | ✓ | 合成崩溃单测：账本保持 1 条；已完成模型不重调；换 freeze → FreezeError |
| judge_p1 = annex P1（CI>0 ∧ Δ≥max(0.01,MDE80) ∧ 护栏 −0.01 ∧ per-class 描述性） | ✓ | `judge_p1`/`judge_p1_from_paired` |
| judge_acceptance = annex §8.3（Δ>0 ∧ CI 下界>−0.005 ∧ 护栏） | ✓ | `judge_acceptance` |
| 残差阶段 base_margin 折内 OOF + ≤60 语义列 + ≤12 交互 + 禁拼接 | ✓ | base 平移 5 → logit 平移 5 单测；BudgetError |
| 规则层 support<30 路由 + precision/lift 审计 | ✓ | `partition_tag_columns`/`RuleLayer`/reason_codes |
| 多标签指标 = annex §2.2 + 阈值政策 + 共享重采样 + B≥2000/seed 20261220 | ✓ | 与 C2 逐位对拍；加权 mAP/AUC 与 sklearn 重复行等价单测；v1 零改动 |
| 干跑不读 test + 全量测试 | ✓ | dryrun `test_labels_read=false`、真实账本 0→0、真实 freeze 未创建；197 passed |

**待办（annex §9 尚未闭环项，Round 3 必须完成）**：
1. **真 B_emb**（冻结预训练编码器；当前 SVD128→LR 近似明确标注）——确认电池前。
2. **C3 tag-matrix adapter**（taxonomy.json → n×k DataFrame + tree/rare 分流；~30 行）——残差 v0 前。
3. **三对照统一封装**（placebo / 同支撑随机 / **同预算词法**，C3 侧评估器 + harness 接口）——T1 决策前。
4. **嵌套选择复现**（annex §8.5 必做支持分析，U6 机器）——冻结前；未完成 → 任何 L 宣称降一档 + 「pending」披露（§3.4）。
5. **确认干跑完整核对单**（合成夹具全流程 + 逐项打勾）——真实读取前。
6. **B_charword_lr 补测**（§1.1 裁决 1）+ 基线冻结最终化。
7. C2 baseline JSON 正式接入 freeze（`load_c2_baseline_report` 已支持；source_name 映射记录）。

**红线确认**：C4 未改 annex/V3/C2/C3 文件；未读 test 标签；未写真实账本/freeze；未 push。✓

---

## 2. 基线冻结（val-only）校验与 A5 前意见

### 2.1 数字核对（C1 实测，对 `curlie_baselines.json`）

| 项 | 报告值 | JSON 实测 | 判定 |
|---|---|---|---|
| 最强经典基线 | B_char_lr | `strongest_classic_baseline.name = B_char_lr` | ✓ |
| val macro-F1 | 0.4473 | **0.4472746820160029** | ✓ |
| micro-F1 / mAP / macro-AUC | 0.5363 / 0.4366 / 0.8447 | 0.5363012 / 0.4365724 / 0.8446715 | ✓ |
| 阈值向量（0..13） | [0.25,0.30,0.25,0.25,0.35,0.20,0.15,0.15,0.30,0.30,0.20,0.25,0.35,0.30] | 逐位一致 | ✓ |
| 家族 argmax | B_char_lr | 0.4473 > 0.4404(charword_sgd) > 0.4353(char_sgd) > 0.2796(xgb) > 0.2403(word) > 0.1975(struct) > 0.1106(maj) | ✓ |
| test 标签读取 | 未读 | `data.test_labels_read = false`；账本文件不存在（0 条） | ✓ |
| H1'（≤0.85）/ H2'（≥0.15, acc≥maj+0.10） | 通过 | 0.4473 ≤ 0.85；0.4473 ≥ 0.15；acc 0.5405 ≥ 0.3051+0.10 | ✓ |
| 指纹 | annex 一致 | train 9973792d… / val 0096b4fb… / test 554062ff…（C4 实测一致） | ✓ |

### 2.2 冻结文件（已生成，provisional）

`results/campaign2/curlie_baseline_freeze.json`（schema `campaign2.curlie.baseline_freeze.v1`，C1 用 C4 hash 机器 `agentxgb.evaluation.threshold_vector_hash` 生成，**val-only，无 test 访问**）：
- **身份**：B_char（source B_char_lr）；**特征配置**：char_wb TF-IDF(2–5, ≤50k, min_df=3, sublinear) + OvR LR(C=10, liblinear, max_iter=300, seed 42)，全量 train 拟合 / val 阈值；
- **阈值向量 hash**：`7d571a494e2491b4…`（14 维向量规范化 sha256）；
- **选择计数**：7 模型 / 15 配置（4 网格×3 + 3 固定）；
- **无 test 声明**：test_labels_read=false、账本 0 条、C1 生成时核验；
- **家族 as-run 全表 + 4 项偏差裁决**（§1.1）；
- **status = provisional** + 最终化条件（§2.3）。

### 2.3 最终化条件与 A5 前意见

**条件（最终冻结前）**：
1. **B_charword_lr 补测**（§1.1 裁决 1，C4，时间盒 45min，子样本选 C + 全量重拟合，lbfgs/liblinear）：若 > 0.4473 → 最强改 B_charword、重生成；若不可行 → 预注册豁免（annex v1.1 + 披露，A5 前 commit）。
2. C4 `load_c2_baseline_report` 接入交叉核对（source_name 映射）。
3. 协调者 **A5 最终签署**（本文件是 C1 前确认意见，不是 A5）。

**C1 A5 前意见：有条件同意（CONDITIONAL APPROVE）。** B_char_lr 是**已运行家族**的实测最强（0.4473，数字/阈值/argmax/无 test 全部核对一致），headroom/floor 通过，可作残差 v0 的 base 先行开工；**最终 A5 签署等 B_charword_lr 结果（或豁免）**，以免最强基线身份事后被质疑（反 strawman）。B_emb 真编码器是确认前条件，不是基线冻结条件。

---

## 3. Round 3 计划与决策点（预注册）

### 3.1 正在做（Round 3 开局状态）

- **C4**：残差阶段候选 v0（C3 v1/v1.1 谓词经 adapter → tree/rare 分流 → ResidualStage on 冻结最强 base，全量 train/val + annex 指标）+ 三对照接口。
- **C3**：语义 v2（dark-matter 切片 / L4 embedding 簇 / L5 LLM 蒸馏方向）+ **同预算词法对照**（硬门）。
- **C2**：Civil Comments 下载/schema 核定/审计/基线（第二任务族）。
- **C1**：本审查 + 基线冻结 provisional + 决策点裁决。

### 3.2 T1 决策点（~17:30，残差 v0 + 对照就绪时）

输入（全部全量 val、annex 指标、冻结 base、统一 harness）：`Δ_resid` = 残差候选 − base 的 Δmacro-F1 [CI]；`Δ(sem−lex)` = 语义块 − 同预算词法块 [CI]；placebo Δ。

| 分支 | 判据（预注册） | 动作 |
|---|---|---|
| **CONTINUE-CURLIE** | Δ_resid ≥ 0.005 ∧ CI 下界 > 0 ∧ **Δ(sem−lex) CI 下界 > 0** ∧ placebo 不显著为正 | Curlie 语义生长继续（≤2 轮 × ≤6 候选，dark-matter/L4/L5）；冲 P1+P3 |
| **UPGRADE-ONLY** | Δ_resid > 0 ∧ CI 下界 > 0，但 Δ(sem−lex) CI 含 0 | 词法冗余未排除 → 只准谓词形式升级（L4/L5）或转向；**不得作语义宣称**；系统增量仍可冲 P1（跑通档不要求 P3），但报告必须写明「增量可能来自额外词法特征」 |
| **PIVOT** | Δ_resid < 0.005 ∨ CI 含 0，**且** Δ(sem−lex) CI 含 0 | **Curlie 语义增量（当前架构）不成立** → 转 Civil Comments（第二族）和/或 Curlie 架构转向（§3.3）；Curlie 出探索级阴性报告 |

### 3.3 PIVOT 分支路径（协调者 T1 选择，判据不松）

- **B1 Civil Comments 残差 v0**：C2 基线冻结 + C3 毒性/意图谓词 → 残差阶段；不同任务族（风险语义 vs 域名主题），语义结构不同（意图/上下文 vs 主题词根），是 P2 复现的第二族候选。
- **B2 Curlie 架构转向**：dark-matter 挖掘（教师−语义学生切片，设计 B）+ L4 embedding 簇命名 + L5 LLM 判定蒸馏 + 规则层（稀有精确谓词）；针对小类（Kids/Home/News/Science，macro 缺口）。
- **B3 可读替身专线**（设计 B，L-A 档）：≤60 列语义学生蒸馏教师，目标保留率 ≥90%（当前 51%，差距大，需 dark-matter 蒸馏而非手写词表）。

### 3.4 T2 决策点（~19:15–19:30，每数据集确认 GO/SKIP）

- **GO**：最优候选 val Δ 点估计 ≥ 0.005 ∧ CI 下界 > 0 ∧ 接受门过 ∧ A5 签署 → 方法冻结 → ≥60min → test 1 读（B=5000，checkpoint）。
- **SKIP**：无候选满足 → **不读 test**（保留预算），出发现级阴性报告；该数据集无 L 宣称。理由：用阴性候选读 pristine test 只会浪费唯一确认机会（P1 必败），预注册 SKIP 避免无谓读取。
- **嵌套选择复现义务**（annex §8.5）：冻结前完成程序级外层 Δ+CI；**未完成 → 任何 L 宣称降一档 + 「nested replication pending」披露**；程序级 CI 含 0 → 降格 suggestive（annex 原文）。

### 3.5 各档位可行性（诚实评估，当前数字）

| 档位 | 当前状态 | 可达路径 |
|---|---|---|
| **跑通**（P1+P2+P4） | **0 数据集过 P1**（Curlie 拼接负、残差未测；Civil 未开始） | 残差 v0 突破 + ≥2 族复现（同一方法哈希） |
| **跑通+机制**（+P3） | P3 未测；拼接负 → 难 | 残差正 + **sem−lex CI 下界>0**（硬门）+ placebo |
| **强跑通**（+≥B_emb） | B_emb 未跑 | 真编码器；域名短文本上 B_emb 可能弱（可赢），Civil 文本上预期强（难） |
| **可读替身**（L-A） | **当前失败**：sem_xgb 0.2296 / base 0.4473 = **51.3%**（v1.1）；规则投票 48.2% ≪ 90% | dark-matter 蒸馏（设计 B），非手写词表 |
| **非劣+工程价值**（退路） | 需残差 Δ≈0 且 CI 下界 ≥ −0.005 + 紧凑/可读/省人力定量证据 | 残差非劣时可用，但**系统仍含 50k 维 base** → 紧凑性宣称仅限语义 overlay（60 可读列）；须附 agent vs 人工工时证据；措辞不得冒充增量 |
| **描述性知识**（恒可写） | ✓ | 语义弱但真实（规则投票 Δ+0.18 vs majority；弱 XGB +0.07）；拼接稀释复现 Phase 1 A3；小类 = macro 缺口；TLD 非捷径（0.175 vs 0.447）；品牌无泄漏 |

**诚实结论**：若 T1 PIVOT 且 Civil 也阴性 → campaign 出**无 L 级宣称**的诚实负结果 + 描述性知识 + 架构教训（V3 §4.5）。这是合格交付，不得为「能宣称」放松判据或换弱对照。

---

## 4. Round 3/4 时间表（now 15:40 → 22:23）+ 降级规则

| 时段 | C1 | C2 | C3 | C4 |
|---|---|---|---|---|
| 15:40–16:00 | **本审查 + provisional 冻结 commit** | Civil 下载/schema 启动 | adapter 对接 | B_charword_lr 补测启动（45min 盒） |
| 16:00–16:45 | 冻结最终化裁决 | Civil 审计 + 基线 | 语义 v2 / 词法对照实现 | B_charword_lr → 冻结最终化；残差 v0 准备 |
| 16:45–17:30 | T1 裁决准备 | Civil 基线冻结 | 三对照（placebo/同支撑/词法） | **残差 v0 全量 val + 对照** |
| **17:30–17:45** | **T1 决策点**（CONTINUE/UPGRADE/PIVOT） | — | — | — |
| 17:45–19:15 | 轮报互审 | Civil 残差 v0（若 PIVOT） | 分支工作（生长/架构/可读替身） | 真 B_emb（uv add + 冻结哈希）；嵌套复现 |
| **19:15–19:30** | **T2 GO/SKIP 裁决** | — | — | 方法 freeze build |
| 19:30–20:30 | A5 前意见 | — | — | **A5 签署 → ≥60min 缓冲** + 确认干跑核对单 |
| 20:30–21:15 | 裁决监督 | — | — | **确认读取**（GO 数据集，test 1 读，B=5000，checkpoint） |
| 21:15–22:00 | 宣称审查 | — | — | 最终报告（档位 + 披露 + 诚实阴性） |
| 22:00–22:23 | QA/交付 | — | — | 缓冲 |

**预注册降级规则（时间盒溢出时，判据不松）**：
1. B_charword_lr 不可行 → 豁免 + annex v1.1 披露（A5 前）。
2. B_emb 编码器下载失败 → 近似线标注「非预训练」，强跑通档不可用。
3. 嵌套复现未完成 → L 宣称降一档 + pending 披露。
4. 确认滑出 22:00 → 协调者决定延长或交付发现级报告（确认 pending）；**不得为赶时间降 B/改阈值/缩护栏**。
5. Civil 下载/schema 失败 → IAB News 顶上（annex C，注意 LLM 标签噪声 + 组切分）；仍失败 → 单数据集探索级报告。

---

## 5. 行动项（按角色）

- **C4**：① B_charword_lr 补测（45min 盒）→ 通知 C1 最终化冻结；② C3 adapter；③ 残差 v0 全量 val + 三对照接口；④ 真 B_emb（冻结模型哈希）；⑤ 嵌套选择复现；⑥ 确认干跑核对单；⑦ freeze build + checkpoint 确认执行。
- **C3**：① v1/v1.1 经 adapter 在冻结 base 上重跑（全量、annex 指标）；② **同预算词法对照**（T1 硬门输入）+ placebo/同支撑；③ 语义 v2（dark-matter/L4/L5）；④ provenance 分统计。
- **C2**：① Civil Comments 下载/schema 核定（7 vs 8 标签）/审计/基线冻结；② IAB 备选准备；③ 协助 B_charword_lr 特征并集。
- **C1**：① 本审查 + provisional 冻结（已交付）；② B_charword_lr 结果裁决 + 冻结最终化；③ T1/T2 裁决；④ A5 前意见；⑤ 宣称审查。
- **协调者**：① A5 最终签署（等 B_charword_lr）；② T1 分支选择；③ 降级规则决策；④ 排程。

---

## 6. 红线与不变条款

- test 标签零读取（账本 0 条保持到确认）；发现只用 train/val；冻结后零判据修改；一切指标经 `agentxgb.evaluation`（multilabel v2，v1 未改）；聚合-only；不 push（campaign 期间约束；已随项目收尾推送至公开仓库）。
- annex/V3/ARCHITECTURE_V2 原文不改；本文件决策点是框架内执行规则；修订升版 + 受影响读取前 commit。
- **反 strawman 对称适用**：最强基线 = 预注册家族实测最强（B_charword_lr 补测正是为此）；不得用弱基线/临时基线宣称显著。
- 负结果是合格交付；描述性知识与 L 级宣称严格分离。

**审查结论：Round 2 三方工作合规、透明、可复现；基线冻结 provisional 通过（有条件）；Round 3 决策点与时间表已预注册。当前无 L 级宣称，残差阶段 + 同预算词法对照是下一个裁决关键。**