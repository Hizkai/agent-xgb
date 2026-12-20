# Phase 2 最终报告（FINAL）— agent+xgb 语义生长体系：Curlie + Civil Comments

> 状态：**定稿（final v1）· 2026-12-20 ~22:00 · C1'（Protocol & 架构）主笔**
> **test 确认已完成**：Civil method freeze v1_2 签 12:40:31Z（20:40:31 +0800）→ 账本读取 **13:41:12Z（21:41:12）**，间隔 **60.68min ≥60**；一次读取（read_index=1，budget 1/1）；C4 结果 commit `ba65d25`（`results/campaign2/civil_test_confirm.json` + `reports/campaign2/CIVIL_TEST_CONFIRM.md` + `results/campaign2/civil_test_ledger.jsonl`）。checkpoint manifest 在案、resumed=false、无重读。
> **占位符已全部填入**（原 `⟨TEST_CONFIRM⟩` 字段清单见 §4.4 结果表）；数字以 `civil_test_confirm.json` 为准。档位按 DECISIONS_T2 §3 verdict tree 判定：**P1 PASS → 单数据集确认显著（P1+P3+P4）；P2 FAIL → campaign 级「单点显著、未复现」（idea 级 suggestive）；非「跑通」**。
> 分支 `Hizkai/agent-xgb`，已随项目收尾推送至公开仓库。聚合-only：本报告不转载任何评论原文/域名样本清单以外的个体数据。

---

## 1. 执行摘要 + 档位裁决

**一句话**：按预注册 PROTOCOL_V3 + annex A/B，agent 生长的 a-priori 语义谓词残差层在 **Civil Comments** 的 pristine held-out test（一次读取，B=5000）上取得 **Δtoxicity-PR-AUC +0.01670 [+0.01415, +0.01916]**（实测 MDE80 0.00356，≥max(0.01, MDE80)，p<1e-4；base 0.68245 → candidate 0.69915），**P1+P3+P4 全部通过**；在 **Curlie** 上同一方法族的语义增量封顶 **+0.004–0.005 < 0.01**，判 P1 不可达、test SKIP（预算保留）→ **P2 跨任务族复现未达成**。

**档位裁决（DECISIONS_T2 §3 verdict tree，P1-PASS 分支命中）**：

| 级 | 裁决 |
|---|---|
| **数据集级（Civil Comments）** | **单数据集确认显著（single-dataset confirmatory significance，P1+P3+P4）**：test Δtox-AP CI 下界 +0.01415>0 ∧ Δ≥max(0.01, 0.00356) ∧ 双护栏 CI 下界>−0.01；P3 消融/词法硬门/placebo 过；P4 seeds 3/3 正 |
| **campaign 级（idea 级）** | **「单点显著、未复现」（single-point significant, not replicated；V3 §4.5）= idea 级 suggestive**。**不是「跑通」**（P2 需 ≥2 任务族同一方法哈希：Curlie 未确认且数据集级方法哈希不同、IAB 未跑）；不是「跑通+机制」「强跑通」 |
| 未命中分支 | test 未过 / confirmation pending 分支未触发（记录于 DECISIONS_T2 §3.4，备查） |

**P2 缺失是结构性的**：Curlie（域名主题族）与 Civil（评论风险族）是预注册的两个任务族；同一方法（概念级语义聚合 + 残差阶段）在 Curlie 上效应低于意义阈值（DS 档），故无论 Civil test 结果如何，「跨任务族复现」在本 campaign 内不成立。效应是**任务依赖**的：语义 gap 大的全文本风险任务上 +0.018，语义 gap 小的域名字符串上 +0.004。

**B_emb 参考线（强制披露，test 同批）**：Model2Vec 静态句嵌入 potion-base-32M val toxicity-AP **0.5628**，**低于**冻结经典基线 0.6911（Δ−0.1283）；**test 同批**：32M − base **−0.13189**、8M − base −0.20143；**candidate − B_emb32M = +0.14859 [+0.14068, +0.15656]**（候选高于该静态参考线）。**限定**：该线是静态蒸馏嵌入、非 transformer 上下文编码器（后者未跑，§5），不得当作 embedding 上限；「强跑通」档本就因 P2 缺不可达，「候选 ≥ B_emb」仅对静态线成立。

---

## 2. 协议与预注册链

### 2.1 Phase 1 回顾（一句）

Phase 1（campaign v2，合成 CERT）按预注册 PROTOCOL_V2.2 终局**无 L 级宣称**：struct 块 U 轨 Δ+0.0484 < MDE80 0.0530、语义块与 placebo 不可区分、T2 被 host 词袋饱和（0.9939），全部结论限于合成 benchmark（`reports/campaign_v2_final.md`）。

### 2.2 Phase 2 预注册链（commit 即生效，先于受影响读取）

| 文件 | commit | 内容 |
|---|---|---|
| `PROTOCOL_V3_draft.md` | `5354291` | 主协议：数据硬门 D1–D7、退化审计、功效模板、经典必赢对照 + B_emb 强制参考、P1–P4、档位、失败分支、宣称模板 |
| `annex_curlie.md` / `annex_civil_comments.md` / `annex_iab_news.md` | `1f4fbf9` | 三数据集 annex（判据/指标/阈值政策/test 预算=1）；IAB 为备选未启动 |
| `DATA_CANDIDATES.md` | `a8a8dbd` | 8 候选实测 scouting（下载验证/基线探针/弃用原因） |
| `ARCHITECTURE_V2.md` | `f232043` | Phase 1 失败复盘 + 残差阶段架构（禁拼接、≤60 语义列、稀有规则层） |
| `CURLIE_HARNESS.md` | `ad3a468` | 门禁/账本/freeze/checkpoint/门判定/残差/规则层（197 tests） |
| `ROUND2_REVIEW.md` | `2ff2ee2` | Round 2 合规审查 + Curlie 基线冻结 provisional + **T1/T2 决策点预注册** |
| `DECISIONS_R4.md` | `c2e7ef5`（20:23 前 19:40） | **T1 = PIVOT（带机制信号）** + DS 宣称档 + Civil 判据/时间表 + 预注册缺口披露 |
| `DECISIONS_T2.md` | `248a15b`（20:23:44） | **T2′ GO 确认** + **annex-civil-v1.1 train200k 范围豁免**（判据零修改）+ test 去重前置 + 最终宣称口径 + 本报告 8 节结构 |
| Civil method freeze v1_2 | `8b7eb17f…`（签 20:40:31） | 冻结候选/阈值/对照/选择计数/数据指纹；method_hash `baad2300…` |
| `CIVIL_TEST_CONFIRM.md` + `civil_test_confirm.json` + civil test ledger | `ba65d25`（C4，读取 21:41:12） | test 一次确认执行 + P1–P4 机械判定 + 账本 1/1 |

**零事后改判据声明**：P1/P3/P4、接受门、护栏、阈值政策、MDE 机器、test 预算自 annex commit 后未改；v1.1 仅修订 fit-domain 与参考线补齐条款（豁免全部预注册于 freeze 前）；T1 分支表缺口（sem−lex CI>0 落点）如实披露并以封顶论证裁决，未改写判据。

### 2.3 数据集选择与真实性（DATA_AUTHENTICITY 相关）

- **选择过程（C2 实测，非预选）**：8 候选按 V3 §2 硬门逐项实测。**弃用/降级原因全记录**：PhiUSIIL（URL-only acc 0.996/AUC 0.9989 → D4 饱和弃用）、DBpedia14/Banking77（简单基线近满分 → headroom 小，只作对照）、FredZhang 恶意 URL（自曝 10–15% 误标 + 基线预计 0.9+）、bedead 行业 13M（长尾噪声 + 无官方 split）、IAB News（**GPT-5-nano 生成标签非人工核验** + 无官方 test → 备选未启动）。入围 **Curlie + Civil Comments**（≥2 任务族，为 P2）。
- **真实性**：Phase 2 两数据集均为**真实公开数据，非合成**（与 Phase 1 合成 CERT 的关键区别）。Curlie = HF `tasksource/curlie-domains`（CC BY 4.0，人工编辑目录类目，Weiß & Baumann 2026，Zenodo 19943663；归类主观噪声披露）；Civil = HF `google/civil_comments`（CC0-1.0，Jigsaw 众包标注比例，≥0.5 二值化惯例，非客观真值；软标签损失披露）。下载经 hf-mirror（HF 直连超时），sha256 全锁定入注册表。
- **退化审计（实测）**：Curlie 跨 split 域名重叠 **0**、split 内重复 0、品牌同 stem 敏感性 0.4474≈0.4473（无品牌泄漏）、TLD-only 0.1752 ≪ 0.4473（非捷径主导）；Civil 长度/大写/感叹号捷径弱（AUC 0.49–0.52）、**跨 split 精确重复触发预注册去重**（val 782 行 0.8035% 移除；test 768 行 0.7891% 移除，读取前 label-free 执行）、MinHash 近重复 dedup val 残余 0.0746%（披露未再删）、无用户 ID（实体重叠不可观测，披露）。
- **schema 差异披露**：任务简报写 Civil 8 标签，实际 schema **7 targets + text**（以实际为准冻结）；`severe_toxicity` val 0 正例不入复合指标；`threat`（224）/`sexual_explicit`（201）仅 descriptive。

### 2.4 运行偏差与恢复披露（时间线级）

1. **Qoder 配额耗尽（HTTP 429）**：原 C1 会话 ~16:20 后中断，换模型重开（C1'）；T1 原定 ~17:30 延迟至 ~19:40 裁决；期间 Curlie 无新证据，裁决输入不变。
2. **freeze 重签链（Civil，读取前完成，旧版从未用于读取）**：v1（`f597d162…`，签 20:24:32，DECISIONS_T2 commit 后 48s，未含 §2.2 去重注册/v1.1 引用/B_emb）→ v1_1（`1312a807…`，签 20:31:05，B_emb 为 8M 中间快照）→ **v1_2（`8b7eb17f…`，签 20:40:31，含 test 去重注册 + v1.1 引用 + 定稿 B_emb 32M primary/8M sensitivity）**。重签原因 = B_emb 二进制定稿晚于首签（CIVIL_BEMB.md 建议选项 a：重建重签，不静默混用两套哈希）；**任何版本下均未读 test**；生效版 v1_2，签署→读取间隔 **60.68min ≥60**（签 12:40:31Z → 账本读取 13:41:12Z，实测）。
3. **C3 supp 崩溃恢复**：首次运行算完全部 43 组配对 bootstrap 后、写 JSON 前因汇总 KeyError 崩溃；数字取自该次运行**日志**（点估计+百分位 CI），拟合部分同脚本重算；**SE/MDE80/p 未落盘**，supp 表中 MDE80 为 CI 宽度反推近似（†，2.8×宽度/3.92）。如实披露，不冒充完整统计落盘。
4. **备用产物未用于候选（透明计数）**：C4 fallback 2 折 OOF（C2' 3 折落盘后弃用）、C3 备用 OOF 脚本（未读）、C4 fallback 26 列语义块（val +0.0111，C3 模块落盘后弃用，未写入 results）——全部披露以防「多次试块」winner's curse 不透明。

---

## 3. Curlie 完整结果（DS 档：小显著但低于最小意义效应）

### 3.1 数据与基线

- 14 个 OvR binary（多标签），主指标 **macro-F1@逐类 val 阈值**；train 566,826 / val 161,950 / test 80,976；仅域名字符串、无页面正文；多语种 TLD 分布披露。
- **冻结最强经典基线 B_char_lr**：char_wb 2–5 TF-IDF（≤50k，min_df=3，sublinear）+ OvR LR（C=10，liblinear，max_iter=300，seed42），全量 train 拟合；val **macro-F1 0.4473**（micro 0.5363 / mAP 0.4366 / macro-AUC 0.8447）；阈值向量 hash `7d571a49…`；家族 argmax：charword_sgd 0.4404 > char_sgd 0.4353 > xgb 0.2796 > word 0.2403 > struct 0.1975 > maj 0.1106；H1'/H2' 通过（headroom ≈0.55）。
- **冻结状态 = provisional（如实披露）**：B_charword_lr 补测（ROUND2_REVIEW 裁决 1）未执行 → 按预注册豁免路径处理，最强身份限于**已运行家族**；子样本网格/SVD128 代 XGB 等 4 项偏差裁决见 ROUND2_REVIEW §1.1。B_emb（Curlie）未跑。

### 3.2 语义候选读数（全部 val，test 未读）

| 阶段 | 读数 | 判定 |
|---|---|---|
| v1/v1.1（探索级，单标签子集 + 临时基线 0.3703） | sem_xgb 独立 0.2296；拼接 −0.0129（部分优化假象）；弱 XGB +0.0606/+0.0716 | 不可比 annex 口径；ROUND2_REVIEW 五因素归因 |
| **残差 v0（C4，150k train 子集，200 树）** | Δmacro-F1 **+0.00326 [+0.00192, +0.00462]**，MDE80 0.00196；micro −0.00239（护栏内 trade-off）；sem−lex **+0.00254 [+0.00105, +0.00398]**；placebo 2 seeds ≈0；规则 +0.00001；Games +0.0192 | 接受门 True；**P1-val False（<0.01）** |
| **语义 v2（C3，全量 train 2 折 OOF，120 树）** | resid_A（先验概念 top-60）**+0.0036 [+0.0025, +0.0047]**，MDE80 0.0016；resid_B（组合）+0.0004 ns；resid_C（词法）+0.0006 ns；B−C −0.0002；**A−C +0.0030 [+0.0021, +0.0039]**；concat_A +0.0027（LR 收敛后拼接为正但仍<残差）；规则 60 条 +0.0000 | 概念聚合是唯一活性形式；**预期上限 ≈+0.005** |

### 3.3 T1 裁决与收尾（DECISIONS_R4，`c2e7ef5`）

- **T1 = PIVOT（带机制信号）**：最优 Δ 0.0036 < 0.005（CONTINUE 第一条件败）；封顶 ≈0.005 < 0.01 → P1 数学不可达；80.7% 域名单 token、组合谓词 null、规则覆盖薄 → 结构性天花板。**预注册缺口披露**：字面 PIVOT 触发（sem−lex CI 含 0）未满足——sem−lex 显著为正；裁决基于封顶论证（annex §8.6 + V3 §4.5 授权），判据零修改。
- **test SKIP**：T2 GO 筛选（val Δ≥0.005）不满足；账本 **0/1**，预算保留。v2exp 收尾敏感性（full-train OOF/嵌套词法/多 seed）**未运行**（CPU 让位 Civil 关键路径）。
- **DS 档措辞（预注册模板）**：

> 在 Curlie（发现 val 161,950 行；test 未读，T2 SKIP、预算保留）上，冻结候选（B_char_lr + ≤60 列语义残差层 + 规则层）相对最强经典基线（已运行家族）Δmacro-F1 = +0.0033–0.0036 [CI 下界 >0]（B=2000，MDE80 0.0016–0.0020）：**统计可分辨的小幅正增量，低于预注册最小有意义效应 0.01，不构成 P1**。同预算词法对照 Δ(sem−lex)=+0.0025–0.0030（CI>0）与 placebo≈0 支持「概念聚合非词法冗余」的发现级机制信号；组合谓词与规则层 null。限制：v0 train 子集 OOF 规模失配、v2 120 树/2 折、v1.1 selection-bias、选择计数在案。结论档 = **DS（发现级统计可分辨小效应）+ 描述性知识**。

- **可读替身（L-A）不可达**：独立语义学生保留率 51.3%（跨口径）/62.0%（同口径）≪90%；规则投票 48.2%；dark-matter 蒸馏未做。
- **非劣+工程价值**：统计非劣满足（v0 CI 下界 +0.0019 ≥ −0.005），但量化工程证据（人审可读性/工时）未采集 → 不正式宣称，仅定性描述（DECISIONS_R4 §2.3）。

---

## 4. Civil Comments 结果（主体）

### 4.1 数据、审计与基线冻结

- HF `google/civil_comments`（CC0-1.0）；**实际 schema 7 targets**；train shard-0 902,437 行下载（**shard-1 未下载**），**train200k 分层样本**（seed42，4 主任务 16 层，标签率与 shard-0 一致至 1e-4）；val 97,320 → **dedup 96,538**（782 行精确重复移除，0.8035%，train-priority 预注册规则）；近重复残余 0.0746% 披露。
- **test 读取前去重（v1.1 §2.2，label-free）**：raw test 97,320（sha `410f803f…`，下载 20:20:35）→ 移除与 train200k 归一化精确重复 **768 行（0.7891%，463 个唯一文本）** → **dedup test 96,552 行**；keep_mask/row_index/text parquet 哈希入 `civil_test_dedup.json`；`labels_read=false`（去重只读 text 列）。
- **冻结最强经典基线（已运行家族）= B_charword_sgd**：char_wb(3,5)+word(1,2) TF-IDF 各 ≤50k（min_df=3，sublinear，L2）并集 100k 维 + 7 per-target SGD（log_loss，alpha=3e-6，max_iter=50，tol=1e-4，seed42）；train200k 拟合；val **toxicity-AP 0.691110** / 4-task macro-AP 0.541975 / macro-AUC 0.954704 / macro-F1 0.533464；阈值 [0.25,0.05,0.05,0.05,0.25,0.10,0.05]（hash `bc62980a…`；4-primary [0.25,0.25,0.05,0.10] hash `27ebcbe1…`）；7 模型/25 配置；并列 B_charword_lr 0.690865（Δ0.00024 ≪ MDE，按主指标取 SGD）。家族：char_sgd 0.6791 / char_lr 0.6734 / word_sgd 0.6605 / word_lr 0.6532 / maj 0.0791。**B_tfidf_xgb 未跑**（freeze 记录 status=missing，最强身份限于已运行家族 + 风险披露）。
- **train OOF（C2' 官方 3 折）**：StratifiedKFold(3, seed42) 按 toxicity；每折 133,333 行重拟合完全同配方；OOF toxAP 0.67104；val 重放 max|diff|=0.0；fallback 2 折未用于候选。

### 4.2 语义候选与三对照（发现期 val，B=2000，seed 20261220）

**候选身份（冻结）**：C4 `civil_semantic_residual_v1` = 冻结 base + **57 列 a-priori 语义残差层**（C3 `civil-semantic-v1` 59 列，模块 hash `17d12952…`；annex §5 稀有路由剔 2 列：`thr_will_harm_you` support25/precision0.44 拒绝、`ctx_blockquote_attack` support6 负向排除；block hash `4e2b98a1…`）+ ResidualStage（XGB OvR 200 树/depth4/lr0.05/subsample0.8/colsample0.8/mcw5/λ1/hist）；规则层 accepted 0；候选阈值 **[0.30, 0.25, 0.30, 0.15]**（hash `8d65e8ed…`）；seeds {42,43,44}。C3 的 59 列版为敏感性读数（差 ~0.0003 已定位），**不得在 test 上换用**（val 事后选择禁入确认）。

| 比较（val） | Δtoxicity-AP [95% CI] | MDE80 | 备注 |
|---|---|---|---|
| **C4 candidate − base（主）** | **+0.01785 [+0.01544, +0.02032]** | 0.00352 | P1-val 诊断 True；≈5.1×MDE80 |
| C3 resid_A（59 列）− base | +0.0181 [+0.0156, +0.0205] | 0.0035 | 同向一致 |
| 4-task macro-AP（护栏） | +0.02575 [+0.02021, +0.03126] | 0.00806 | CI 下界>0 |
| 4-task macro-F1（护栏） | +0.01362 [+0.00590, +0.02122] | 0.01087 | CI 下界>0 |
| 4-task micro-F1 | +0.01186 [+0.00772, +0.01586] | — | 同向正，无 Curlie 式 trade-off |
| per-task AP | tox +0.01785 / insult +0.01678 / obscene +0.04286 / id_attack +0.02551 | — | **4/4 CI 下界>0** |
| C4 lexical（57 列 MI）− base | +0.00431 [+0.00294, +0.00564] | 0.00195 | 4-task macro-AP −0.00230 ns |
| **P3b：semantic − C4 lexical** | **+0.01354 [+0.01099, +0.01602]** | 0.00360 | 弱对照口径 |
| **P3b 保守：semantic − C3 resid_C（59 列强挖掘词法，C4 引擎复核）** | **+0.00902 [+0.00653, +0.01162]** | — | macro-AP +0.01730 [+0.01053, +0.02407] |
| **P3b 嵌套（C3 supp，折内词表+选择+拟合）** | **+0.0085 [+0.0062, +0.0109]** | ≈0.0034† | nested_sem − base +0.0181 [+0.0157, +0.0206]；nested_lex − base +0.0096；train OOF sem−lex +0.0116 [+0.0099, +0.0133]；top-59 折间重合 44/36/43 |
| P3c placebo（C4 行置换 3 seeds） | −0.00059 / −0.00094 / −0.00068 | — | 3/3 严格≤0，CI 上界<0 |
| P3c 同支撑随机（C3 supp 10+1 抽样） | 均值 −0.0005，0/11 正 | — | sem−placebo 均值 +0.0186，10/10 CI>0 |
| P3c 行置换（C3 supp 5+1 抽样） | 均值 −0.0020，0/6 正 | — | sem−placebo 均值 +0.0198，5/5 CI>0 |
| P4 multi-seed（C4） | +0.01785 / +0.01787 / +0.01787 | — | 3/3 正，均值 +0.01786 |
| P4 multi-seed（C3 supp） | sem +0.0181/+0.0181/+0.0180；sem−lex +0.0092/+0.0091/+0.0089 | — | 3/3 正 |
| 机制消融（C3） | lexicon 31 列 +0.0174 [+0.0150, +0.0198]；frame 28 列 +0.0007 ns；struct 8 列 +0.0021 | — | **活性成分 = 概念级词表聚合** |
| 可读替身读数（C3 A_alone，无 base） | toxAP 0.5459 = base 的 **79%** | — | <90%，L-A 不可达（val 读数） |

**身份子群敏感性（描述性，annex B §6.2）**：id_any（n=18,732）identity_attack FPR 0.0363→0.0379（无整体放大）；**性取向子群（n=802）FPR 0.1766→0.2330、FNR 0.5045→0.3874**（val 阈值下小子群移动）；不宣称偏差已消除。长度分层：三层均正，长评论层最大（tox +0.0227；与 L2-TF-IDF 稀释稀有强指示词的解释一致，未单独验证）。

### 4.3 B_emb 参考线（强制披露）

- **Model2Vec 静态句嵌入**（真实预训练、蒸馏自 sentence-transformers；token 查表均值池化，**非 transformer、非上下文**；非 TF-IDF/SVD 代理）：primary `minishlab/potion-base-32M`（512d，revision `1e5a03f8…`，safetensors sha `99f6c332…`，C=10）val **toxAP 0.562799** / macro-AP 0.426238 / macro-F1 0.443889；sensitivity `potion-base-8M`（256d，C=1）0.491069。6 配置，独立于经典家族计数；冻结 LR npz + val 概率供 test 同批。
- **两线均低于经典基线**（32M Δ−0.1283）：本任务上静态嵌入+LR 不敌 char+word TF-IDF+SGD；候选（0.7090）高于该静态线。**transformer 编码器未跑**（环境无 torch/sentence-transformers，296k 条 CPU 推理超时间盒）→ 不得当作 embedding 上限；「候选 ≥ B_emb」若仅据静态线须注明 transformer 未测（强跑通档本就因 P2 缺不可达）。
- freeze 一致性：20:31 首签含 8M 中间快照 → **v1_2 重签纳入定稿 32M/8M**（§2.4.2），不混用两套哈希。

### 4.4 test 一次确认（已完成 · commit `ba65d25` · 数字以 `civil_test_confirm.json` 为准）

**程序（预注册，annex A §9 继承，已执行）**：freeze v1_2（`8b7eb17f…`，签 12:40:31Z）→ 60.68min wall-clock 缓冲 → 干跑核对单 → 账本先行追加（`results/campaign2/civil_test_ledger.jsonl`，dataset=civil，read_index=1，budget_max=1，**读取 13:41:12Z**）→ 同批评估：候选 3 seeds + base + C4 lexical + placebo 3 seeds + B_emb（32M/8M）；B=5000，seed 20261220，percentile 95%，共享重采样，checkpoint 分段落盘（manifest 在案，resumed=false，无重读）；dedup test **96,552 行**（768/97,320 移除）；冻结阈值 only；read 后零 test 访问。test 正例（dedup 后）：toxicity **7,736**（8.0123%）/ insult 5,743 / obscene 538 / identity_attack 685；severe_toxicity 0、threat 218、sexual_explicit 239（descriptive）。

**确认结果（原占位字段逐项填入）**：

| 字段 | test 实测（n=96,552，B=5000） |
|---|---|
| **main** | **Δtoxicity-PR-AUC +0.01670 [+0.01415, +0.01916]**；SE 0.00127；**实测 MDE80 0.00356**；p<1e-4；base **0.68245** → candidate **0.69915**（相对 +2.45%） |
| **guard** | 4-task macro-PR-AUC **+0.02712 [+0.02158, +0.03217]**；4-task macro-F1 **+0.01336 [+0.00564, +0.02090]**（双护栏 CI 下界 ≫ −0.01，通过） |
| **pertas** | AP Δ [CI]：toxicity **+0.01670 [+0.01415, +0.01916]** / insult **+0.01609 [+0.01322, +0.01890]** / obscene **+0.06104 [+0.04354, +0.07776]** / identity_attack **+0.01463 [+0.00382, +0.02486]**（**4/4 CI 下界>0**）；F1 Δ：tox +0.01298 [+0.00820, +0.01778]、insult +0.01220 [+0.00599, +0.01845]、obscene +0.02193 [−0.00294, +0.04583]、id_attack +0.00633 [−0.00918, +0.02247]（稀有任务 F1 CI 宽，descriptive） |
| **seeds** | {42,43,44} Δtox-AP **+0.01670 / +0.01655 / +0.01650**（3/3 正，均值 **+0.01658**；CI 下界均 >0.0139）→ **P4 PASS** |
| **ctrl** | **P3b test 支持性**：semantic − C4 lexical **+0.01321 [+0.01068, +0.01571]**（MDE80 0.00361）；lexical − base +0.00349 [+0.00216, …]；**placebo 3/3 ≤0**：−0.00084 [−0.00140, −0.00029] / −0.00109 / −0.00082（均不显著为正）；**B_emb 同批**：32M − base **−0.13189**、8M − base −0.20143、**candidate − B_emb32M +0.14859 [+0.14068, +0.15656]** |
| **verdict** | **P1 PASS**（CI 下界>0 ∧ Δ≥max(0.01, MDE80) ∧ 双护栏）；**P3 PASS**（消融 CI 下界 +0.01415；词法硬门 test+val 双口径 CI>0；placebo test 3/3 ≤0 + val 0/17 抽样为正）；**P4 PASS**；**P2 FAIL**（Curlie 未确认、方法哈希数据集级不同、IAB 未跑）→ 档位 = **单数据集确认显著（P1+P3+P4）；campaign 级「单点显著、未复现」（idea 级 suggestive）；非「跑通」** |
| **ledger** | read_index=1 / budget 1/1；读取 **13:41:12Z（21:41:12）**；freeze→read **60.68min ≥60**；candidate_hash `6af844aa…`、阈值 hash `8d65e8ed…`、freeze_hash `8b7eb17f…` 入账本；checkpoint resumed=false、无恢复/重读事件 |
| **敏感性** | raw-full test（97,320 行，不去重）Δtox-AP **+0.01662 [+0.01413, +0.01909]**——与主分析（dedup）一致，去重不驱动结论 |

**最终宣称措辞（P1-PASS 分支，DECISIONS_T2 §3.2 模板定稿）**：

> 在 Civil Comments（HF `google/civil_comments`，CC0-1.0，众包比例 ≥0.5 二值化）上，按预注册 PROTOCOL_V3 + annex-civil-v1/v1.1（train200k 范围豁免披露），冻结方法 `baad2300…`（冻结 B_charword_sgd + 57 列 a-priori 语义残差层，阈值 [0.30,0.25,0.30,0.15]）相对冻结最强经典基线（已运行家族）B_charword_sgd，在 pristine held-out test（只读 1 次，B=5000，seed 20261220，去重移除 768 行披露，freeze→读取间隔 60.68min）：**Δtoxicity-PR-AUC = +0.01670 [+0.01415, +0.01916]（实测 MDE80=0.00356），CI 下界>0 且 Δ≥max(0.01, MDE80)**；护栏 4-task macro-PR-AUC +0.02712 [+0.02158, +0.03217] / macro-F1 +0.01336 [+0.00564, +0.02090] 非劣；P4 seeds 3/3 正（均值 +0.01658）。P3 机制：概念级词表聚合（lexicon +0.0174 / frame ns）；同预算词法硬门保守口径 **+0.0085（嵌套）/ +0.0090（强挖掘对照）**（val CI>0），test 同批 semantic − lexical +0.01321 [+0.01068, +0.01571]；placebo val 0/17 抽样为正 + test 3/3 ≤0；**nested replication partial（严格双层嵌套 base 未做，pending 披露）**。**P2 未达成**（Curlie 同方法封顶 +0.004<0.01，DS 档，test SKIP）→ campaign 结论 =「**单点显著、未复现**」（V3 §4.5，idea 级 suggestive），**非「跑通」**。限定：经典对照（B_emb 静态线 val 0.5628 / test −0.13189 vs base，候选高于静态线 +0.14859，transformer 未测）；train200k 拟合域（全 train 未测）；身份子群敏感性（性取向 FPR 升，描述性）；选择计数 §8.3；外部效度限于英文评论 benchmark。

**未触发分支备查**：DECISIONS_T2 §3.4 的 test 未过判定树（CI 含 0 / 小效应 / 护栏破 / P4 败 / 词法反转）均未触发；test 预算已耗（1/1），无重读、无事后判据修改。val→test 收缩如实记录：+0.01785（val）→ +0.01670（test），收缩 ~6.4%，CI 下界仍 >0.01，winner's curse 被一次确认吸收。

---

## 5. 未跑 / 失败项清单（诚实全记录）

| 项 | 状态 | 影响/披露 |
|---|---|---|
| Civil 全 train refit + shard-1 下载 + 全 train 去重 | **未做**（v1.1 豁免，时间盒） | 确认域 = train200k（全 1.8M 的 ~11%）；Δ 在全 train 下未测 |
| **严格双层嵌套 base**（内层 base 重拟合） | **未做**（supp 嵌套用 C2' OOF，其 base 见过内层行） | nested replication **partial**：折内词法选择已嵌套（+0.0085 CI>0）；程序级完整嵌套 pending → 预注册降级披露（本案无 L 宣称，披露仍强制） |
| **C3 supp SE/MDE80/p 落盘** | **缺失**（崩溃后日志恢复；†MDE80 为 CI 反推近似） | supp 统计量不完整披露；v1 主报告 14 组 MDE80/p 完整 |
| transformer B_emb（MiniLM/BGE 类） | **未跑**（无 torch + 时间盒） | 静态 Model2Vec 线非 embedding 上限；强跑通档不可用（亦因 P2） |
| Civil B_tfidf_xgb | **未跑**（freeze status=missing） | 最强身份限于已运行 7 基线；更强未跑 XGB 的风险披露 |
| Curlie B_charword_lr 补测 | **未做** | Curlie 冻结保持 provisional；最强限于已运行家族（豁免披露） |
| Curlie B_emb / v2exp 收尾敏感性 | 未跑 | Curlie 数字以 v0+v2 + 限制披露收尾 |
| C4 侧同支撑随机对照 | 未做（C3 侧 10+1 抽样已补）；test 批未预注册 | P3c 证据以 C3 侧为准 |
| 嵌套选择复现（完整程序级，annex §8.5） | partial（见上） | pending 披露 |
| L4 embedding 簇 / L5 LLM 蒸馏 / dark-matter 蒸馏 | 未做 | 语义形式探索限于 L1 词法/L2 概念聚合 |
| 可读替身（L-A） | **失败/不可达**：Curlie 51–62%、Civil A_alone val 79%（均 <90%） | 不宣称；蒸馏留作后续 |
| frame/上下文谓词（否定/引号/转述/not-all/威胁句式） | **先验方向未兑现**（frame 28 列 +0.0007 ns；上下文行边际仍更毒） | v1 明确缺陷记录；修复方向见 §7 |
| IAB News（annex C 备选） | 未启动 | LLM 标签噪声 + 无官方 split；P2 第二族候选留作后续 |
| monotone constraints / 规则层增量 | 未加 / accepted 0（两数据集） | 稀有精确谓词覆盖/精度不足 |
| Curlie 生长轮（T1 后） | PIVOT 停止 | 判据不松，封顶论证在案 |

---

## 6. 描述性知识 + 架构教训（正向知识，与 L 级宣称严格分离）

1. **概念级聚合是跨数据集的活性机制，量级任务依赖**：把大量表面形式（多语种词干/攻击性词条）聚成少量概念列，残差树在同预算下拿到更多统计功效——Curlie +0.0036（A−C +0.0030）、Civil +0.018（lexicon 31 列承担几乎全部）。同一机制，语义 gap 决定量级（0.004 vs 0.018，~5×）。
2. **残差阶段 > 拼接**：Curlie LR 收敛后拼接 +0.0027 < 残差 +0.0036；Phase 1 A3「拼接稀释」部分是优化假象，但残差结构仍优——annex §5 禁拼接条款得到支持。
3. **组合/句式/上下文谓词在两个任务均 null**：域名单 token 占 80.7% → 共现空间小且挖掘过拟合（.de+缩写）；Civil frame 28 列 +0.0007 ns、上下文先验负方向未被边际数据证实（含攻击词的引用/否定行仍更毒）。**「非加性形式」的先验不等于增量**；方向先验需数据校验。
4. **同预算词法对照是必备固定对照**：弱对照（MI 选）+0.0135、强挖掘对照 +0.0090、嵌套折内 +0.0085——三个口径都 CI>0 但量级差 ~1.6×；**只报弱对照会夸大机制优势**，保守口径应引强/嵌套版。词法对照自身在 Civil 值 +0.0088（稀有强指示词被 L2-TF-IDF 稀释），在 Curlie 仅 +0.0006 ns——基线覆盖度决定词法冗余度。
5. **a-priori 块 + 无 val 选择 = 最干净冻结**：Civil 59 谓词写于看数据前、无标签选择/剪枝，rare 路由见 val 前定；与 Curlie v1.1（train 误差后生长，selection-bias）形成对照。选择计数透明（§8.3）是 winner's curse 可审计的前提。
6. **char > word、union 再增益**（Civil：char +0.0186 over word，union +0.0120 over char）；**静态句嵌入不敌 char+word 线性**（0.5628 vs 0.6911）——风险语义任务上 BoW 远未饱和，「embedding 必强」假设不成立（至少静态线）。
7. **去重必要性实证**：val 0.80% / test 0.79% 跨 split 精确重复（引用/转发/模板评论）；不去重会记忆泄漏。近重复残余 0.075% 披露。
8. **显著 ≠ 有意义**：Curlie Δ+0.0036 CI>0、≥MDE80，但 <0.01 意义阈值 → DS 档而非 P1。功效充足（81k test）不能替代意义效应预注册；这是 Phase 2 对 Phase 1「MDE 门槛」教训的补全。
9. **规则层覆盖薄**：稀有精确谓词（support<30）两数据集合计增量 ≈0——审计接口走通但 macro 指标对薄覆盖不敏感。
10. **流程教训**：freeze 重签链（B_emb 定稿晚于首签）靠「读取前重建重签 + 旧版从未用于读取」合规吸收；supp 崩溃靠日志恢复但统计量落盘不全——**checkpoint 应覆盖统计量而不仅拟合**；429 中断靠换模型重开 + 延迟披露吸收。

---

## 7. 结论 + 下一步

**结论（定稿，P1-PASS 分支）**：

> 按预注册 PROTOCOL_V3，agent 生长的 a-priori 概念级语义残差层在 Civil Comments 上取得**单数据集确认显著**（P1+P3+P4，pristine test 1 读，B=5000，Δtoxicity-AP +0.01670 [+0.01415, +0.01916] ≥ max(0.01, MDE80 0.00356)）；**P2 跨任务族复现未达成**（Curlie 同方法族 DS 档小效应 +0.004<0.01、test SKIP），campaign 级结论 =「**单点显著、未复现**」（V3 §4.5，idea 级 suggestive），**非「跑通」**。idea 的普适性未验证；效应的任务依赖性（语义 gap：全文本风险任务 +0.017 vs 域名字符串 +0.004）是核心限定。正向知识（描述性）见 §6。

**合格交付声明**：预注册链零事后改判据；test 预算纪律（Curlie 0/1 保留、Civil 1/1 一次读取、freeze→read 60.68min）；全部偏差/恢复/豁免（429、T1 延迟、freeze 重签链、supp 崩溃、train200k 豁免、B_emb 静态限定、nested partial）在案。

**下一步（优先级）**：
1. **补齐确认资产**：全 train（shard-1）refit + 全 train 去重；transformer B_emb（MiniLM/BGE）；严格双层嵌套 base + 程序级嵌套复现；C3 supp 统计量完整落盘。
2. **冲 P2**：第二个语义 gap 大的全文本任务族（IAB News 需先解决 LLM 标签核验 + 官方 split；或 SST-5/Ohsumed 类细粒度主题），同一方法哈希复现。
3. **frame 谓词方向修复**：否定/引号/转述需真正区分作者攻击与引用（v1 缺陷），再谈增量；威胁句式覆盖扩充。
4. **可读替身蒸馏**：Civil A_alone 79% → 90% 路径（dark-matter 教师−学生蒸馏，设计 B），独立 L-A 档。
5. **Curlie 若重启**：仅概念聚合 grow/prune（封顶 ≈0.005，不冲 P1）；或换全文本域名任务（有页面正文）。

---

## 8. 强制披露清单 + 账本 + 选择计数 + 恢复日志

### 8.1 十二项强制披露（DECISIONS_T2 §3.3 逐项）

| # | 项 | 状态/位置 |
|---|---|---|
| 1 | 来源/许可/标注噪声；schema 7 vs 8；severe_toxicity 0 正例；threat/sexual_explicit descriptive | §2.3/§4.1 ✓ |
| 2 | 基线家族全表 + 最强选择规则 + B_tfidf_xgb 未跑 + B_emb 读数/限定 | §4.1/§4.3/§5 ✓ |
| 3 | 预注册链 commit/时间戳 + 方法哈希 + test 账本 + freeze→read 间隔 | §2.2/§4.4；账本 1/1（13:41:12Z）、间隔 60.68min、C4 commit `ba65d25` ✓ |
| 4 | 选择计数 + winner's curse + nested partial/pending | §8.3/§5 ✓ |
| 5 | 功效：正例数（val tox 7,635 / test dedup 后 **7,736**）、实测 MDE80（val 0.00352 / test **0.00356**）；val 数字一律发现级 | §4.2/§4.4 ✓ |
| 6 | provenance：全 a-priori 无标签选择；rare 路由 2 列（见 val 前）；词法对照挖掘（不对称、保守方向）；frame null → 机制=概念聚合 | §4.2/§6 ✓ |
| 7 | train200k 豁免（v1.1，`248a15b`）+ shard-1 未下载 + 全 train 去重豁免 + **test 去重 768 行** + base OOF 失配（133k/折 vs 200k，轻） | §2.2/§4.1/§5 ✓ |
| 8 | 身份子群表（性取向 FPR 0.177→0.233，n=802；id_any 0.0363→0.0379）；不宣称偏差消除；聚合-only | §4.2 ✓ |
| 9 | 无用户 ID；近重复 val 0.0746%；test 近重复审计未做（披露） | §2.3/§5 ✓ |
| 10 | 恢复/偏差：429、T1 延迟、freeze 重签链、supp 崩溃+日志恢复+†MDE80、OOF/fallback 块未用、B_emb 快照→重签 | §2.4 ✓ |
| 11 | 外部效度：英文评论 benchmark、train200k 域、不外推真实部署；P2 缺 → 数据集特异性（Curlie 反例） | §1/§7 ✓ |
| 12 | Curlie 完整结果（DS 模板）+ SKIP + 账本 0/1 | §3 ✓ |

### 8.2 test 账本

| 数据集 | 预算 | 已读 | 状态 |
|---|---|---|---|
| Curlie | 1 | **0** | T2 SKIP（DECISIONS_R4），预算保留 |
| Civil Comments | 1 | **1**（`results/campaign2/civil_test_ledger.jsonl`，read_index=1） | freeze v1_2 签 12:40:31Z → 读取 **13:41:12Z**（60.68min）；账本先行；checkpoint resumed=false，无重读 |

### 8.3 选择计数总表（winner's curse 透明）

| 侧 | 计数 |
|---|---|
| Curlie 基线 | 7 模型 / 15 配置（子样本网格，终值全量；provisional） |
| Curlie 语义 | v1/v1.1 谓词版本 2；v2 三块 + concat×2 + 规则 60；residual v0 特征集 3 / 配置 5 / residual fits 4 / 规则 4 |
| Civil 基线 | 7 模型 / 25 配置（val 主指标选，0.002 容差取正则更强） |
| Civil C3 | v1：14–15 组配对比较 / 9 块；supp：43 组（38 主指标）+ 嵌套 3 折 + 同支撑 10 抽 + 行置换 5 抽 + seeds 3 |
| Civil C4 | 特征集 5 / 配置 6 / residual fits 7 / 规则 2 / 谓词版本 1；stronglex 复核 2；fallback 26 列块（未用，披露） |
| Civil B_emb | 6 配置（32M/8M × C 3），独立计数 |
| 同一 val 多次比较 | C3 14+43、C4 ~9+2、B_emb 网格——全部发现级；test 一次读取吸收 |

### 8.4 恢复/偏差日志（汇总）

见 §2.4（429/T1 延迟/freeze v1→v1_1→v1_2 重签链/supp 崩溃恢复/备用产物未用）。**test 执行期无 harness 事故**：checkpoint manifest 在案、resumed=false、一次读取、无恢复条款触发、间隔 60.68min 达标（`civil_test_confirm.json` checkpoint/test_read 节）。

---

**定稿状态**：§1–§8 全部定稿，占位符已按 `civil_test_confirm.json`（commit `ba65d25`）填完；档位按 DECISIONS_T2 §3 verdict tree P1-PASS 分支判定（单数据集确认显著 P1+P3+P4；campaign 级单点显著、未复现；非跑通）。C1 宣称审查通过（措辞合 §3.2 模板、12 项披露齐全、无 run-through/复现/embedding 上限越界表述）；待协调者 QA 后交付。