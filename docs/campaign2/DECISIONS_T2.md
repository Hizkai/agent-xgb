# DECISIONS_T2 — T2′ GO 确认 + annex-civil-v1.1 范围豁免（预注册）+ 最终宣称口径 + FINAL.md 结构/时间表

> 作者：C1'（Protocol & 架构）· 2026-12-20 ~20:25 · 分支 `Hizkai/agent-xgb`，已随项目收尾推送至公开仓库
> 协调者决定记录：**T2′ = GO**（协调者已判，~20:20）；C4 正在冻结候选 + 确认脚本 dry-run + 准备一次性 test 读取（budget 1，B=5000，seeds{42,43,44}）。
> 输入：`CIVIL_SEMANTIC_V1.md` + `civil_semantic_v1.json`（C3'，`2d06db4`）、`CIVIL_RESIDUAL_V1.md` + `civil_residual_v1.json` / `civil_residual_v1_stronglex.json`（C4，`cd17fcc`）、`CIVIL_OOF.md` + `civil_oof.json`（C2'，`e2178b4`）、`civil_baseline_freeze.json`、`DECISIONS_R4.md`（`c2e7ef5`）、annex B / V3 / ROUND2_REVIEW。
> 性质：**预注册修订 + 执行裁决**。§2 是 annex-civil-v1.1 范围修订（仅 fit-domain 与参考线补齐条款，**判据零修改**），按 V3 变更控制 **commit 即生效、先于 freeze 与 test 读取**；其余为框架内执行口径。当前账本 0 条、Civil test 未下载、method freeze 未创建——本文件先于一切确认资产。

---

## 0. 一页结论

1. **T2′ GO 确认成立**：val ΔtoxAP +0.01785 [+0.01544, +0.02032]（≈5.1×MDE80 0.00352，≥0.01 现实 P1 路径），4/4 主任务 AP CI>0，双护栏 CI 下界>0，P3b 两种词法对照 CI 下界>0（保守口径 +0.0090），placebo 3/3 严格≤0，P4 3/3 正。GO 筛选（DECISIONS_R4 §3.1）全过。
2. **范围裁决：批准 train200k scope exemption（annex-civil-v1.1，§2）**。全 train refit 在剩余时间（shard-1 下载 + 1.8M 去重 + 重拟合 + 复核）大概率击穿 21:00 freeze 硬截止 → 确认滑出 22:00。豁免对称（候选与基线同 train200k）、判据零修改、freeze 前 commit（本文件）。**test 读取前必须对 test 做 vs train200k 的 normalized exact 去重**（annex §1 train-priority 规则在 test split 的执行，§2.2）。
3. **宣称口径（§3）**：若 test P1 过 → 可宣称「**Civil Comments 单数据集确认显著（P1+P3+P4）**」；**P2 未达成**（Curlie 同方法语义封顶 +0.004<0.01，DS 档、test SKIP）→ campaign 级结论 = V3 §4.5「**单点显著、未复现**」（idea 级 suggestive），**不得称「跑通」「跑通+机制」「强跑通」**。机制宣称须精确到「概念级词表聚合」（frame/组合列 null），词法优势引用保守口径 +0.0090，nested replication pending 强制披露。若 test 未过 → 按 §3.4 机械判定树表述，不得重读、不得事后改判据。
4. **冻结候选身份 = C4 candidate v1（57 列，annex §5 稀有路由后）**，非 C3 的 59 列版（差 ~0.0003 已定位披露）；阈值 [0.30, 0.25, 0.30, 0.15]（hash `8d65e8ed…`）；不得在 test 上换用 59 列或 31 列 lexicon 版（val 事后选择不得进确认，C3 §5 建议同此）。
5. **时间表（§4）**：A5 目标 ≤20:45、硬截止 21:00 → ≥60min 缓冲 → ~21:50 test 1 读 → ~22:10 裁决 → 22:23 交付。**Fallback**：A5 滑过 21:00 → 默认 SKIP 交付发现级 FINAL.md（confirmation pending，账本 0/1，预算保留），协调者/owner 可明示延长；不得为赶时间降 B/改阈值/缩护栏。

---

## 1. T2′ GO 确认（证据 vs 判据）

| GO 条件（DECISIONS_R4 §3.1 / ROUND2_REVIEW §3.4） | 实测（val，dedup 96,538，B=2000，seed 20261220） | 判定 |
|---|---|---|
| val Δ 点估计 ≥ 0.005 | +0.01785（C4 v1）；+0.0181（C3 resid_A，59 列敏感性） | ✓ |
| CI 下界 > 0 | +0.01544 | ✓ |
| 现实 P1 路径（val ≳ 0.01） | 0.01785 ≈ 1.8×0.01；CI 下界 0.01544 仍 >0.01，容许 val→test 收缩 | ✓ |
| 接受门（Δ>0 ∧ CI 下界>−0.005 ∧ 双护栏） | macro AP +0.02575 [+0.02021,+0.03126]；macro-F1 +0.01362 [+0.00590,+0.02122]；micro-F1 同向正（无 Curlie 式 trade-off） | ✓ |
| P3b 硬门（同预算词法，CI 下界>0） | C4 词法（57 列 MI）：+0.01354 [+0.01099,+0.01602]；**强词法（C3 resid_C 59 列挖掘，C4 引擎复核）：+0.00902 [+0.00653,+0.01162]** | ✓（保守口径 +0.0090） |
| P3c placebo | C4 行置换 3 seeds 全 ≤0（CI 上界<0，均值 −0.00074）；C3 行置换 −0.0028、同支撑随机 −0.0009（均 CI<0） | ✓ |
| P4 多 seed（val） | {42,43,44} = +0.01785/+0.01787/+0.01787，3/3 正，均值 +0.01786 | ✓（test 同批重复核） |
| A5 签署 | 协调者 GO 已判；正式签署待 freeze build（§4） | 待执行 |

**冻结身份（freeze 必须逐项锁定）**：
- 候选 = `B_charword_sgd`（冻结 base，阈值 4-primary [0.25,0.25,0.05,0.10]，hash `27ebcbe1…`；7-label hash `bc62980a…`）+ 57 列 a-priori 语义残差层（C3 `civil-semantic-v1` 模块 hash `17d12952…`，block hash `4e2b98a1…`，去 2 稀有列）+ ResidualStage 固定配置（200 树/depth4/lr0.05/subsample0.8/colsample0.8/mcw5/λ1/hist）；规则层 accepted 0。
- 候选阈值 **[0.30, 0.25, 0.30, 0.15]**（hash `8d65e8ed…`），test 只用冻结阈值；主指标 PR-AUC 阈值无关，F1 护栏用冻结阈值。
- 同批对照（annex A §9.3 继承）：base（3 seeds）+ **C4 lexical_control（57 列，预注册支持性对照）** + placebo（≥1 seed，建议 3）+ B_emb（若 §2.3 补齐）+ 经典家族终值（描述性）；C3 resid_C 强词法可作第二支持性对照（时间允许时）。
- 选择计数入 freeze：C3 侧 15 比较/9 块 + C4 侧 7–9 比较 + stronglex 2 + fallback 块披露（26 列 +0.0111，未用于候选）；rare 路由与 block 选用均在见 val 前确定（C4 §8.1）。
- freeze schema：现 harness 为 Curlie 14 类，C4 需适配 4-primary/7-label Civil schema（C4 §9.2 已列）；freeze 引用本文件（v1.1 豁免）+ baseline freeze + 方法哈希。

---

## 2. annex-civil-v1.1 范围修订（预注册 · commit 即生效 · 先于 freeze/test 读取）

> 依 V3 变更控制与 DECISIONS_R4 §3.1 预注册路径 (b)。**仅修订 fit-domain 与参考线补齐条款；P1/P3/P4、接受门、护栏、阈值政策、MDE 机器、test 预算=1 全部零修改。** 原文 annex B 不改，本节为其 v1.1 增补。

### 2.1 fit-domain 豁免（train200k scope）

- **裁决：批准**。确认拟合域 = **train200k（shard-0 分层 seed42）**，候选与全部基线/对照对称同域（冻结 base 即 train200k 拟合 → 非 strawman；V3 §8.1 对等低资源变体原则）。
- **理由**：全 train 路径需 shard-1 下载（~194MB，hf-mirror 带宽受限史）+ 1.8M 行精确去重 + 7 目标重拟合 + 全量复核，现实耗时 45–90min 且下载风险不可控 → freeze 击穿 21:00 硬截止 → 确认滑出 22:00 → GO 失效。豁免是 DECISIONS_R4 预注册的两条路径之一，非事后追认。
- **替代说法（全 train 优先条款）**：若 C4 能在 **20:50 前**确证 shard-1 下载 + 全 train 去重 + 重拟合 + 复核全部完成且不挤压缓冲，则走 annex 原文全 train 路径（更优）；否则默认本豁免。选择权在 C4/协调者，两条路径均已预注册。
- **强制披露**：freeze 与 FINAL.md 必须写明「确认拟合域 = train200k（全 1.8M 的 ~11%）；全 train 性能未测（基线与候选同域缩放，Δ 在全 train 下可能不同）；shard-1 未下载；本结果外推限于该拟合域」。baseline freeze 的 `scope_note`「确认需全 train refit」条件由本修订取代（引用本文件 commit）。
- **去重范围**：val 去重已按 annex 执行（782 行移除，0.8035%）；全 train 去重豁免，但 **test 去重不可豁免**（§2.2）。

### 2.2 test 读取前去重（annex §1 规则在 test split 的执行，非新判据）

- C4 在 test 下载后、哈希锁定/读取前：对 test 按 **NFKC + lowercase + 折叠空白** 归一化，与 train200k 做精确匹配；**train-priority，移除 test 命中行**，记录移除数/占比/唯一文本数入 freeze 与报告（确定性、label-free，先于任何 test 标签评估）。
- 无论命中率是否 >0.1% 均执行移除（annex 规则的保守执行；val 侧 0.80% 已示该数据重复不可忽略）；近重复（MinHash）test 审计为可选描述项，不作门。
- 去重后 test 文件 sha256 入注册表 + 哈希锁；账本记录 dedup 后 N。**这是读取前置条件，缺此不得读。**

### 2.3 B_emb / B_tfidf_xgb 参考线：时间盒尝试 + 预注册豁免

- **B_emb（强制披露参考线）**：C4 时间盒尝试（≤20:50，冻结编码器 + LR，模型名/版本哈希入 freeze；不得延误 freeze）。可行 → 同批 test 评估，候选若低于它必须明写「未达 embedding 水平」。
- **不可行 → 本 v1.1 预注册豁免**：B_emb 参考线 pending（原因：时间/下载），**强跑通档不可用**（本就因 P2 缺不可达），宣称明确限定「经典基线对照档，未对 embedding 水平作任何陈述」；FINAL.md 披露缺口 + 后续补齐义务。不得隐藏缺口（V3 §5.3）。
- **B_tfidf_xgb（家族完整性）**：同时间盒尝试；不可行 → 披露「未跑；最强经典身份限于**已运行家族**实测最强（7 基线）」，并明示风险（XGB 族在 Civil 未测，若其更强则最强身份存疑——Curlie 先例 XGB 远低于线性，但不得假设转移）。措辞用「最强经典基线（已运行家族）」。
- 嵌套选择复现：确认前不可能完成 → 按 ROUND2_REVIEW §3.4 预注册降级：**任何 L 宣称降一档 + 「nested replication pending」披露**（本案已无 L 档可宣，披露仍强制；程序级 CI 含 0 则机制宣称降 suggestive）。

### 2.4 生效声明

本修订随本文件 commit 生效，先于 freeze 与 test 读取；确认阶段开始后零修订。豁免项（fit-domain / B_emb / B_tfidf_xgb / nested）全部在 FINAL.md §8 披露清单逐项出现。

---

## 3. 最终宣称口径

### 3.1 若 test P1 通过：可宣称 / 不可宣称

**机械判定（test，B=5000，一次读取）**：P1 = ΔtoxAP CI 下界>0 ∧ Δ≥max(0.01, 实测 MDE80) ∧ 护栏（4-task macro-PR-AUC 与 macro-F1 Δ CI 下界≥−0.01）；P4 = seeds{42,43,44} ≥2/3 正 + 均值>0；P3 = 发现级消融 + 词法硬门 + placebo/同支撑（已过，§1）+ test 同批词法对照支持性读数。

**可宣称**：
1. 「**在 Civil Comments 上，冻结候选相对冻结最强经典基线（已运行家族）在 pristine test 上达到预注册 P1 确认显著**」——这是数据集级确认事实（test 一次读取吸收 winner's curse），可称「单数据集确认显著（P1+P3+P4）」。
2. 「**P3 机制归因成立（发现级硬门 + test 支持性对照）**」，但必须精确：起作用的形式是**概念级词表聚合**（lexicon 31 列 +0.0174；frame 28 列 +0.0007 ns）；词法净优势引用**保守口径 +0.0090 [+0.0065, +0.0116]**（强挖掘词法对照），不得只引弱对照 +0.0135；附 nested replication pending + 词法选择非嵌套（对语义主张保守方向）披露。
3. P4 稳健（test 3 seeds 读数）+ 4/4 主任务同向（test per-task 表）。

**不可宣称**：
- **「跑通」「跑通+机制」「强跑通」**——全部要求 P2（≥2 任务族、同一方法哈希）。Curlie 同方法语义封顶 +0.004<0.01（DS 档，test SKIP）→ P2 结构性未达成。
- 任何「复现」「跨任务泛化」「idea 已验证」表述。campaign 级结论 = **V3 §4.5「单点显著、未复现」= idea 级 suggestive**，必须讨论数据集特异性（Curlie 是同一方法族的反例：语义 gap 小的任务上效应低于意义阈值 → 效应是任务依赖的，不是方法普适）。
- 「达到 embedding 水平」（B_emb 未跑/未达时）；「全 train 性能」（train200k 域）；「身份偏差已解决」（子群描述性）。

**层级辨析（预注册口径的精确化）**：V3 §4.5 的「suggestive 级」限定的是 **idea 级/跨任务主张**；Civil 单数据集的 test P1 判决本身是**确认级机械事实**，两者并存不矛盾——「单数据集确认显著 + idea 级单点未复现（suggestive）」是唯一合规的组合表述。

### 3.2 措辞模板（test 通过时填空）

> 在 Civil Comments（HF `google/civil_comments`，CC0-1.0，众包比例 ≥0.5 二值化）上，按预注册 PROTOCOL_V3 + annex-civil-v1/v1.1（train200k 范围豁免披露），冻结方法 ⟨hash⟩（冻结 B_charword_sgd + 57 列 a-priori 语义残差层，阈值 [0.30,0.25,0.30,0.15]）相对冻结最强经典基线（已运行家族）B_charword_sgd，在 pristine held-out test（只读 1 次，B=5000，seed 20261220，去重移除 ⟨N⟩ 行披露，freeze→读取间隔 ⟨≥60min 实测⟩）：**Δtoxicity-PR-AUC = ⟨Δ⟩ [⟨CI⟩]（实测 MDE80=⟨m⟩），CI 下界>0 且 Δ≥max(0.01, MDE80)**；护栏 4-task macro-PR-AUC ⟨Δ⟩[⟨CI⟩] / macro-F1 ⟨Δ⟩[⟨CI⟩] 非劣；P4 seeds ⟨3/3…⟩。P3 机制：概念级词表聚合（消融 lexicon +0.0174 / frame ns）；同预算词法硬门保守口径 +0.0090 [+0.0065,+0.0116]（强挖掘对照）；placebo 3/3≤0 + 同支撑随机≤0；test 同批词法对照 ⟨读数⟩；**nested replication pending**。**P2 未达成**（Curlie 同方法封顶 +0.004<0.01，DS 档，test SKIP）→ campaign 结论 =「**单点显著、未复现**」（V3 §4.5，idea 级 suggestive），**非「跑通」**。限定：经典对照（B_emb ⟨读数/豁免披露⟩）；train200k 拟合域（全 train 未测）；身份子群敏感性（性取向 subgroup FPR 0.177→0.233，n=802，描述性）；选择计数 ⟨C3 15 + C4 9 + stronglex 2 + fallback 披露⟩；外部效度限于英文评论 benchmark。

### 3.3 强制披露清单（缺一不得发布宣称；V3 §5.2 + annex B §6 + 本案特定）

1. 数据来源/许可/标注噪声（众包比例二值化）；schema 7 targets（简报 8 的差异）；severe_toxicity val 0 正例不入复合；threat/sexual_explicit 仅 descriptive。
2. 基线家族全表 + 最强选择规则 + **B_tfidf_xgb 未跑（若豁免）+ B_emb 读数或豁免**（不得隐藏）。
3. 预注册链 commit/时间戳（V3 `5354291`、annex B `1f4fbf9`、ROUND2_REVIEW `2ff2ee2`、DECISIONS_R4 `c2e7ef5`、本文件）；方法哈希；**test 账本 1/1**；freeze→读取间隔实测。
4. 选择计数（C3 15 比较/9 块、C4 7–9、stronglex 2、fallback 26 列块未用）+ winner's curse 讨论 + **nested replication pending**。
5. 功效：val/test 正例数、实测 MDE80 表（val 0.00352 / test 实测）；val 数字一律标发现级。
6. 谓词 provenance：**全 a-priori、无标签选择**（本案优点，如实写）；rare 路由 2 列（train support 25/6，见 val 前定）；词法对照为挖掘（不对称、对语义主张保守）；frame/组合列 null → 机制 = 概念聚合。
7. **train200k 范围豁免（v1.1）** + shard-1 未下载 + 全 train 去重豁免 + **test vs train200k 去重移除数** + base OOF 规模失配（133k/折 vs 200k，轻）。
8. 身份词偏差：子群表（性取向 FPR 升/漏报降，n=802；id_any 整体 FPR 0.0363→0.0379）；不宣称偏差已消除；内容安全聚合-only。
9. 无用户 ID（实体重叠不可观测）；残余近重复 val 0.0746%；test 近重复审计（若做）。
10. 恢复/偏差披露：429 中断、T1 延迟、OOF fallback（未用于候选）、C4 fallback 块（未用）、B_emb/B_tfidf_xgb 豁免（若触发）、任何 harness 事故。
11. 外部效度：英文评论平台 benchmark、train200k 域、不外推真实部署；P2 缺 → 数据集特异性讨论（Curlie 反例）。
12. Curlie 完整结果（DS 档措辞，DECISIONS_R4 §2.1 模板）+ SKIP 决定 + 账本 0/1。

### 3.4 若 test 未过：机械判定树 + 表述

| test 结果 | 判定 | 表述 |
|---|---|---|
| CI 含 0 | P1 FAIL | 「发现 val +0.01785 [+0.01544,+0.02032] 未在 pristine test 确认（test Δ=⟨…⟩[⟨…⟩]）；选择乐观/winner's curse 如实讨论；idea 未在测试任务上验证（V3 §4.5 全阴性，Curlie 亦未过）」 |
| CI>0 但 Δ<max(0.01,MDE80) | P1 FAIL（小效应） | 「test 确认统计可分辨但低于最小有意义效应（DS 档确认版）；不构成 P1；不得称显著增量」 |
| 主指标过但护栏破（macro-AP 或 macro-F1 CI 下界<−0.01） | P1 FAIL | 如实报护栏失败 + 逐任务分解；不得只报主指标 |
| P1 过但 P4 败（seeds <2/3 正或均值≤0） | 档位降级 | 「单点显著但稳健性未过」→ suggestive，披露 seed 表 |
| P1 过但 test 词法对照反转（sem−lex CI 含 0/负） | P3 机制宣称撤回 | 只保留系统级增量表述，机制归因不成立（V3 §4.5 P3 负分支） |

**共同红线**：test 预算已耗（1/1），**不得重读**；不得事后改判据/阈值/特征；不得把 val 数字当确认；恢复仅限 harness bugfix + 协调者授权 + 同冻结哈希 + 披露（annex A §9.4）。最终报告按 V3 §5.3 诚实失败模板 + 功效分析 + 描述性知识（概念聚合机制、Curlie/Civil 量级差、frame null、去重发现）。

---

## 4. `reports/campaign2/FINAL.md` 8 节结构 + 时间表（20:25 → 22:23）

### 4.1 八节结构（预注册；C1 主笔，C2/C3/C4 供数）

1. **执行摘要 + 档位裁决**：test P1 判决（或 fallback pending）；P2 缺 →「单点显著、未复现」（idea 级 suggestive）或全阴性/pending 分支；账本状态（1/1 或 0/1）；一句话结论。
2. **协议与预注册链**：V3 + annex A/B + **v1.1 豁免** + ROUND2_REVIEW + DECISIONS_R4 + 本文件（commit 哈希表）；零事后改判据声明；429 中断/T1 延迟披露。
3. **Curlie 完整结果（DS 档）**：基线冻结 B_char_lr 0.4473（hash 7d571a49…）；残差 v0 +0.00326 / v2 resid_A +0.0036；P3b +0.0025–0.0030 小正；组合 null；placebo≈0；规则≈0；Games 集中 + micro trade-off；限制（子集 OOF/120 树/v1.1 selection-bias）；test SKIP（0/1，预算保留）；DECISIONS_R4 §2.1 模板措辞。
4. **Civil 结果（主体）**：数据卡/审计/去重（782 行 val）；基线冻结 B_charword_sgd toxAP 0.6911（hash bc62980a…，train200k 域）；C2' 3 折 OOF；C3 语义 v1（59 列 a-priori）+ C4 残差 v1（57 列）val 全表 + 三对照 + 强词法复核 + per-task + 子群/长度分层；GO 决定与 v1.1 豁免；**test 确认全表**（若读）：P1–P4 机械判定、Δ/CI/实测 MDE80、护栏、per-task、3 seeds、同批对照、freeze→read 间隔、dedup 移除数。
5. **未跑/失败项**：B_emb / B_tfidf_xgb（状态）；全 train/shard-1；nested replication；C4 同支撑随机（C3 已补）；Curlie v2exp（未跑）；L4/L5、dark-matter、可读替身（Curlie 51–62% / Civil A_alone val 79%，均 <90%）；IAB News（未启动）；frame/上下文谓词 null（方向先验未兑现）。
6. **描述性知识 + 架构教训**：概念级聚合是两数据集共同活性机制（量级任务依赖：Curlie +0.004 vs Civil +0.018）；残差>拼接；frame/组合在两个任务均 null；同预算词法对照=每轮固定对照（强/弱两版都报）；char>word、union 增量；去重必要性（0.80%）；a-priori 块无 val 选择=最干净冻结；显著≠有意义。
7. **结论 + 下一步**：V3 §4.5 模板；后续优先级 = 全 train refit + nested replication + B_emb 补齐 → 第二任务族（语义 gap 更大）冲 P2 → frame 谓词方向修复 → 可读替身蒸馏（79%→90% 路径）。
8. **强制披露清单**（§3.3 逐项打勾）+ 账本 + 选择计数总表 + 恢复/偏差日志。

### 4.2 时间表

| 时段 | C1' | C2' | C3' | C4' |
|---|---|---|---|---|
| 20:25–20:40 | **本文件 commit（先于 freeze）**；宣称口径就绪 | test 下载协助/指纹复核 | FINAL §3/§6 素材（Curlie+机制） | **test 下载 + §2.2 去重 + 哈希锁 + 注册表**；Civil freeze build（§1 身份清单）；dry-run 核对单；B_emb/B_tfidf_xgb 时间盒（≤20:50，不延误 freeze）；**test 批模型全部 train 侧预拟合**（读取窗口只做 predict+bootstrap） |
| 20:40–20:50 | A5 前意见（本文件即意见） | — | — | **协调者 A5 签署（目标 ≤20:45，硬截止 21:00）** |
| 20:50–21:50 | FINAL 骨架 + Curlie/Civil 发现节 | 指纹/账本核对 | 披露清单素材 | **≥60min wall-clock 缓冲**（零判据/特征/阈值改动）；checkpoint 续跑验证 |
| ~21:50–22:10 | 裁决监督 | — | — | **test 1 读**（账本先行，B=5000，候选 3 seeds + base + 词法 + placebo + B_emb(若有) + 家族终值同批）→ P1–P4 机械判定 |
| 22:10–22:23 | **宣称审查（§3 口径）** | — | — | FINAL.md 定稿 + QA 交付 |

### 4.3 Fallback（确认来不及）

- **触发**：A5 滑过 21:00，或读取/评估预计滑出 22:23，或 harness 事故无法在缓冲内修复。
- **动作**：默认 **SKIP 交付**——FINAL.md 按 8 节结构出**发现级报告（confirmation pending）**：Civil val +0.01785 表述为「发现 val 满足 P1 判据、待确认」（不得称确认显著）；campaign 结论 = idea 未验证（确认 pending）；账本保持 0/1、test 预算保留；已冻结资产不废弃。
- **延长选项**：协调者/owner 可明示延长 deadline → 同冻结哈希继续确认（预注册恢复条款），不得借延长改判据。
- **禁止**：为赶时间降 B/改阈值/缩护栏/跳过 §2.2 去重/跳过 dry-run（DECISIONS_R4 §4.1 硬规则继承）。

---

## 5. 红线（不变）

test 只读 1 次（账本先行、budget=1、checkpoint）；冻结后零判据/阈值/特征修改；发现只用 train/val；一切指标经 `agentxgb.evaluation`；聚合-only（不转载评论原文）；不 push（campaign 期间约束；已随项目收尾推送至公开仓库）；反 strawman 对称（候选与基线同 train200k 域）；豁免全部预注册于 freeze 前（本文件）；负结果/未确认是合格交付；描述性知识与确认级宣称严格分离。

**裁决结论：T2′ GO 确认；annex-civil-v1.1 train200k 范围豁免批准（test 去重不可豁免）；冻结候选 = C4 v1（57 列）；test 过 → 「单数据集确认显著（P1+P3+P4），单点显著、未复现（idea 级 suggestive），非跑通」；test 未过 → §3.4 机械表述；A5 硬截止 21:00，逾期默认发现级交付。**