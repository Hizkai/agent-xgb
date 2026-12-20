# Annex A — Curlie（`tasksource/curlie-domains`）预注册附件

> 状态：**预注册 · commit 即生效，先于 Curlie 一切实验**（含基线正式冻结）。
> 版本：annex-curlie-v1 · 2026-12-20 · 作者：C1（Protocol & 架构）
> 母协议：`docs/campaign2/PROTOCOL_V3_draft.md`（commit `5354291`，下称 V3）；架构依据：`docs/campaign2/ARCHITECTURE_V2.md`（C3，commit `f232043`）；数据搜寻：`docs/campaign2/DATA_CANDIDATES.md`（C2，commit `a8a8dbd`）。
> 本附件是 V3 §2.5 要求的数据集 annex；与 V3 冲突处以本附件为准（仅限 Curlie）；判据一经 commit 不得事后修改，修订升 annex-curlie-v2 并声明作废范围。
> **test 读取预算 = 1**（确认里程碑）；账本 `results/campaign2_test_ledger.jsonl`。

---

## 0. 决策摘要

| 项 | 规定 |
|---|---|
| 任务 | apex domain → 14 个 Curlie 顶层类目，**14 个独立 OvR binary（多标签）** |
| 主指标 | **macro-F1（14 类）**，逐类阈值在 val 上选定并随方法哈希冻结；辅：micro-F1、mAP、macro-AUC、exact-match、per-class |
| 划分 | 原生 train 566,826 / val 161,950 / test 80,976；**train 拟合、val 发现/选择、test pristine 只读 1 次**；终拟合 = train only（不做 train+val 重拟合，§3.3） |
| 最强经典基线 | §4 家族在 **val** 上 macro-F1 最高者（并列取更简），确认前冻结；B_emb 为强制披露参考线 |
| 候选 | 最强经典基线 + **agent 语义残差层**（ARCHITECTURE_V2 设计 A/B/C；≤60 列语义块，base_margin 残差阶段，稀有精确标签走规则层） |
| 显著判据 P1 | test 上 Δmacro-F1 配对 bootstrap **CI 下界 > 0** 且 **Δ ≥ max(0.01, 实测 MDE80)**；护栏 micro-F1/mAP 非劣 |
| 机制判据 P3 | 消融 + **同预算词法对照**（硬门）+ placebo/同支撑随机对照 |
| 功效 | test macro-F1 配对 MDE80 估计 **0.002–0.006**（待实测）；Δ 目标 0.01 ≈ 2–5× MDE，功效充足 |
| 退化审计 | C1 已实测：**跨 split 域名重叠 = 0**、split 内重复 = 0、空值 = 0（§1.3）；C2 发现前形式化补全 |

---

## 1. 数据卡、哈希与退化审计

### 1.1 数据卡（实测）

- **来源**：HF `tasksource/curlie-domains`（Homepage2Vec/Curlie 域名级多标签 benchmark，Weiß & Baumann 2026，Zenodo 19943663）；**CC BY 4.0**；引用义务随最终报告。
- **字段**：`domain`（apex 域名，无协议/路径）、`labels`（list[int] 0–13）。无页面正文——任务迫使语义谓词落在**域名词根/TLD/结构**上（契合 idea）。
- **规模**：train 566,826 / val 161,950 / test 80,976；parquet 10.7/3.3/1.7 MB。
- **指纹（sha256[:16]，C1 实测 2026-12-20，缓存 `.cache/campaign2/curlie/`）**：
  - train `9973792d9b592814` · val `0096b4fb4ec36f7a` · test `554062ff0661841d`（test 全哈希 `554062ff0661841d8a5170d1fb4cf512d289e2b634a9eace76e760899ff747a7`，与 C2 scout 副本一致）。
  - 完整哈希入 `results/campaign2/datasets.json` 注册表；**test 文件哈希锁定，确认脚本校验一致后才读**。
- **类目映射（id → 名称，与 C2 抽样核对一致）**：0 Arts · 1 Business · 2 Computers · 3 Games · 4 Health · 5 Home · 6 Kids and Teens · 7 News · 8 Recreation · 9 Reference · 10 Science · 11 Shopping · 12 Society · 13 Sports。
- **多标签**：train 10,698（1.89%）/ val 3,048（1.88%）/ test 1,454（1.80%）；标签数 1/2/3/4（test：79,522/1,411/40/3）。
- **归一化政策（预注册，确定性、label-free）**：小写（已全小写）；去前导 `www.`（train 实测 13 行）；punycode/IDN 按字面保留；不做词干化/翻译。所有模型同一归一化。

### 1.2 类目分布（C1 实测，聚合计数；功效与稀有类披露用）

| id | 类目 | train | val | test |
|---:|---|---:|---:|---:|
| 0 | Arts | 50,476 | 14,514 | 7,283 |
| 1 | Business | 172,452 | 49,489 | 24,713 |
| 2 | Computers | 34,539 | 9,897 | 4,733 |
| 3 | Games | 8,385 | 2,436 | 1,180 |
| 4 | Health | 35,417 | 10,045 | 4,984 |
| 5 | Home | 8,409 | 2,458 | 1,174 |
| 6 | Kids and Teens | 5,958 | 1,770 | 768 |
| 7 | News | 6,509 | 1,905 | 921 |
| 8 | Recreation | 48,317 | 13,756 | 6,994 |
| 9 | Reference | 17,937 | 5,103 | 2,589 |
| 10 | Science | 22,562 | 6,589 | 3,286 |
| 11 | Shopping | 47,325 | 13,287 | 6,880 |
| 12 | Society | 79,580 | 22,572 | 11,353 |
| 13 | Sports | 40,017 | 11,290 | 5,618 |

每类 train 正例 ≥ 5,958（拟合充足）；test 最稀有类 Kids and Teens 768 / News 921（per-class 宣称功效受限，§6）。类不均衡显著（Business 30.5% vs Kids and Teens 0.95%）→ **macro 口径为主，禁止只看 accuracy**。

### 1.3 退化审计（C1 实测 2026-12-20，仅聚合；C2 发现前形式化补全并附日期附录）

| 检查 | 结果 | 判定 |
|---|---|---|
| split 内重复域名 | train/val/test 均 **0** | 通过 |
| **跨 split 域名重叠** | train∩val = train∩test = val∩test = **0** | **H5 实体不相交通过**（域名 = 实体；原生 split 即 group-disjoint） |
| 空 domain / 空 labels | 均 **0** | 通过 |
| 标签持续/跨窗结构 | 无时间窗、每域名一行一标 | **H7 通过**（无 Phase 1 式持续退化） |
| 行存在性-标签关联 | 无缺席结构（每域名恰一行） | 通过 |
| 标签来源 | Curlie/DMOZ 人工编辑目录类目 | 真实语义；目录归类有主观噪声 → 披露（§11），非合成植入 |
| 多语言/IDN | TLD 分布 com 222k / de 73k / org 52k / jp 20k / ru 17k / uk 17k / nl 16k… | 跨语言词根歧义 → 披露；归一化政策固定 |
| www 前缀 | train 13 行 | 归一化去除（§1.1） |

**C2 发现前必补（预注册检查项，结果追加为 annex 日期附录，不改判据）**：
1. **近重复/品牌重叠**：同注册词干不同 TLD（example.com vs example.co.uk）跨 split 计数——属合法泛化非泄漏，但须披露规模；若同一注册域变体跨 split 比例 > 1%，追加「去品牌变体」敏感性读数（描述性）。
2. **捷径单特征探针**：TLD-only、长度、数字数、连字符数、点段数的单特征 macro-F1/各类 AUC——若 TLD-only 已接近最强基线，如实披露「任务被 TLD 捷径主导」，语义增量主张须在该背景下讨论（B_struct 基线已含这些特征，对照不吃亏）。
3. **H3 语义 gap 探针**：冻结 domain-string embedding + LR vs char/word TF-IDF + LR 的 val Δmacro-F1。**软化裁决（预注册理由）**：H3 在 V3/C3 中是数据集级硬门，但域名短文本上 embedding 未必赢 char-ngram；**候选级「同预算词法对照」（P3b）是更强、更直接的语义-非冗余检验**，故 H3 降为测量+披露项：Δ < 0.02 时 campaign 继续，但任何语义宣称必须过 P3b，且报告写明数据集级语义 gap 弱。
4. **headroom/floor 正式复核**（§1.4）：基线冻结时以正式家族数字复核 H1'/H2'。

### 1.4 headroom / floor（多分类量纲适配，预注册）

C3 的 H1/H2（≤0.90 / ≥0.60）是二分类 AP/AUC 量纲；14 类 macro-F1 不可直接套用。**适配（写死）**：
- **H1'（headroom）**：最强经典基线 val macro-F1 **≤ 0.85** 且 `1 − F1 ≥ 4×预期MDE80`。
- **H2'（floor）**：最强经典基线 val macro-F1 **≥ 0.15**（≈4.5× majority macro-F1 0.033）且 accuracy ≥ majority + 0.10。
- 快速探针（C2，单标签代理 75/25，非正式）：char-TFIDF+SGD acc **0.481** / macro-F1 **0.312**；majority acc 0.305 / macro-F1 ≈ 0.033 → H1'/H2' 大幅通过（正式数字以基线冻结为准）。**headroom ≈ 0.5–0.7，是 Phase 1 T2（0.0061）的 ~100 倍。**

---

## 2. 任务口径与指标

### 2.1 任务定义

- **14 个独立 OvR binary**（多标签；不假设互斥，不用 multinomial softmax 作主口径）。每模型输出 14 个概率分。
- **阈值政策（预注册）**：逐类阈值在 **val** 上最大化该类 F1，网格 {0.05, 0.10, …, 0.95}，并列取最小阈值；阈值向量随方法哈希冻结；**基线与候选同一政策**（对称）。确认时 test 只用冻结阈值。
- 敏感性（描述性，不作门）：固定 0.5 阈值；单标签子集（test 79,522 行）上的 accuracy/macro-F1。

### 2.2 指标（主/辅/护栏）

| 指标 | 定义 | 角色 |
|---|---|---|
| **macro-F1@冻结阈值** | 14 类 F1 的算术平均（每类 F1 = 2PR/(P+R)，P/R 按该类 binary） | **主指标** |
| micro-F1 | 全局 TP/FP/FN 汇总 | 护栏 |
| mAP | 14 类 AP（阶梯式，sklearn 口径）平均，阈值无关 | 护栏 + 稳健性 |
| macro-AUC | 14 类 OvR ROC-AUC 平均 | 报告 |
| exact-match accuracy | 预测集合 = 标签集合（全量 + 单标签子集） | 报告 |
| per-class F1/P/R | 逐类 | 报告（稀有类只作 suggestive） |
| hamming accuracy | 逐位匹配率 | 报告 |

- 确定性：行序按 domain 字典序；并列打破沿用 `evaluation`（−score, row_key）；row_key = domain（split 内唯一，已审计）。
- 统计机器：`agentxgb.evaluation` 扩展（C4：macro-F1/micro-F1/mAP/exact-match + 配对 bootstrap；`groups=None` 与 v1 逐字节一致 + 单测）；**重采样单位 = 行（域名）**（实体不相交已审计，行 = 簇）；B ≥ 2000（确认 5000），seed 20261220，percentile 95%，共享重采样，SE_Δ/MDE80=2.8·SE_Δ。
- 每次评估随报 n、每类 n_pos、阈值向量哈希。

---

## 3. 划分、pristine test 与拟合政策

### 3.1 角色

| split | 角色 | 访问 |
|---|---|---|
| train 566,826 | 拟合（含折内 nested 选择） | agent 可见（特征/挖掘/训练标签） |
| val 161,950 | **发现评估/选择/阈值**（可反复） | agent 可见聚合；逐样本分数不出评估器 |
| test 80,976 | **pristine 确认，全 campaign 只读 1 次** | 哈希锁定 + 门禁；发现代码物理不可读（raise）；账本先行 |

### 3.2 发现期嵌套结构

- 自动选择步骤（阈值、prune、超参、标签接受）在 **train 内层折**做（`StratifiedKFold`/按类分层，seed 42，折哈希落盘）；**val = 外层发现估计**（train 全量拟合 → val 打分）。
- val 被反复用于候选排序 → winner's curse 由 **pristine test 一次确认**吸收（V3 第一支柱）；选择计数 K×R 全记录；**嵌套选择复现**（§8.4）为必做支持分析。

### 3.3 拟合政策（声明）

- **终拟合 = train only**。**不做 train+val 重拟合**（val 已承担选择/阈值职能，重拟合会引入双 dipping 歧义；566k train 已充足）。此声明预注册，确认脚本不得改。
- fold-local 全链路：词表/IDF/归一化统计/阈值/prune/簇中心只在拟合集内拟合；base OOF（残差阶段的 base_margin）必须折内计算。

---

## 4. 基线家族（预注册；最强经典 = 必赢对照）

| ID | 定义 | 超参/网格（val 选，小网格） |
|---|---|---|
| B_maj | 每类先验概率（train 频率）→ 阈值政策 | 无 |
| B_char | char TF-IDF（2–5 gram，vocab ≤ 50k）+ LR（OvR） | C ∈ {0.1, 1, 10} |
| B_word | word TF-IDF（1–2 gram，vocab ≤ 50k）+ LR | C ∈ {0.1, 1, 10} |
| B_charword | char+word 并集 TF-IDF + LR | C ∈ {0.1, 1, 10} |
| B_tfidf_xgb | TF-IDF top-20k（词频选，折内）+ XGB OvR | depth ∈ {4,6}, n_est ≤ 300, lr ∈ {0.05,0.1}（hist，稀疏输入） |
| B_struct | 结构域名特征（长度、TLD one-hot、数字/连字符/点数、段数、元音比、数字后缀等）+ XGB | 同上小网格 |
| **B_emb（参考线）** | 冻结编码器（模型名/版本哈希冻结）对 domain 字符串 embedding + LR | C ∈ {0.1,1,10}；**强制同批 test 评估与披露，不入必赢对照**（V3 §3.2 理由） |

- **最强经典基线** = 经典族（B_maj…B_struct）**val macro-F1 最高者**（并列取特征/参数更简），基线冻结时哈希锁定；确认对照 = 它。
- 全部基线同一归一化/阈值/评估政策；基线实现与网格结果入 `results/campaign2/curlie_baseline_freeze.json` + 报告。
- 基线冻结**不读 test**（全部 val 数字）；test 上基线终值在确认里程碑与候选同批一次算出。

---

## 5. 候选系统（agent+xgb；ARCHITECTURE_V2 落地）

- **结构**：`候选 = 冻结最强经典基线（base）+ agent 语义残差层`。残差阶段：`base_margin = logit(base_oof)`（逐类 OvR logit，折内），XGB（或预注册模型头）只在**语义列 + 少量交互**上拟合残差。**禁止**把语义块与 base 大特征族直接拼接竞争（Phase 1 A3）。
- **语义块预算**：≤ 2 列/标签（hit、weight/count），整块 **≤ 60 列**；支撑 < 30 的稀有精确标签**只进规则层**（单调 logit 偏置/置顶，带精度审计），不进树特征（Phase 1 A4）；方向已知标签加 monotone constraint。
- **谓词来源（provenance 四分类，分开报）**：先验（Curlie 类目文档/域名词根知识）、远监督（train 类目投影）、LLM 提案（dark-matter 切片 → 提案，缓存，≤6/轮）、挖掘（教师−学生 dark matter，设计 B）。L1 词法 / L2 结构语义 / L3 远监督 / L4 embedding 簇 / L5 LLM 蒸馏均可用；**LLM 不在推理路径**，特征全部确定性本地代码。
- **标签先验政策**：种子可来自公开类目定义与领域知识；**train 标签可用于挖掘/远监督（发现期合法）**；看过 train 标签设计的谓词标 selection-bias；val 标签只用于选择/阈值；**test 标签零接触直至确认**。
- **生长闭环（设计 C）**：propose→compile（matcher+单测+anchors）→盲评 critic→evaluate（嵌套+三对照）→curate（grow/prune/merge/retire，版本哈希）→playbook；状态 = `taxonomy.json` + `case_library.jsonl` + `playbook.md`；每轮一个可回滚版本。
- **方法版本哈希** = 生长引擎 + 特征接口 + 预算 + 阈值政策 + 模型头超参策略（**不含**数据集-specific 标签清单——标签体系按数据集生长，provenance 记录）；跨数据集复现（P2）要求同一方法哈希。

---

## 6. 功效 / MDE（估计，待实测；不得用估计裁决）

- **test（n=80,976）**：逐类 F1 的 SE ≈ sqrt(F1(1−F1)/n_pos,c)（delta 法近似；bootstrap 实测为准）。稀有类主导：Kids and Teens（768）SE ≈ 0.018、News（921）≈ 0.016；大类 Business（24,713）≈ 0.003。macro-F1 SE ≈ (1/14)·sqrt(Σ SE_c²) ≈ **0.001–0.003**（类间相关会略抬高，取保守上界）。
- **配对 Δ**（候选与基线共享 base、错误高度相关，ρ≈0.9–0.97）：SE_Δ ≈ **0.0005–0.002** → **MDE80 ≈ 0.002–0.006**。
- **val（n=161,950）**：SE 约再降 ~30%；发现期可分辨 Δ ≥ ~0.005。
- **最小意义效应（预注册）= Δmacro-F1 ≥ 0.01**（≈2–5× 预期 MDE80；相对基线 0.3–0.6 约 2–3% 相对提升）。**功效结论：本数据集对 0.01 级效应功效充足**（Phase 1 的 5–10 倍改善，来自 81k test × 每类 ≥768 正例）。
- **per-class 功效边界**：稀有类（test 正例 <1,200）F1 CI 半宽 ~±0.03–0.04 → 稀有类单独宣称只作 suggestive；macro 是主裁决量。
- 正式 MDE：基线冻结时 val 实测（B=2000）；确认时 test 实测（B=5000）；一切裁决用实测。

---

## 7. 成功判据（Curlie 版 P1–P4，预注册）

### P1 · 单数据集显著（确认里程碑，test 一次读取，B=5000）

冻结候选 − 冻结最强经典基线，**Δmacro-F1**：
1. 配对 bootstrap **95% CI 下界 > 0**；
2. **Δ ≥ max(0.01, 实测 MDE80)**；
3. 护栏：**Δmicro-F1 CI 下界 ≥ −0.01** 且 **ΔmAP CI 下界 ≥ −0.01**；
4. per-class 灾难旗标（描述性，非门）：任一类 ΔF1 点估计 < −0.05 → 报告必须逐类讨论。

### P2 · 复现

P1 在 **≥2 个不同任务族**数据集成立（Curlie = 域名主题分类；第二族 = Civil Comments 风险语义 / IAB News 内容分类，见 annex B/C），**同一冻结方法哈希**；每数据集 test 各只读 1 次。方法演进处理按 V3 §4.2。

### P3 · 机制归因（语义主张硬门）

- **(a) 消融**：发现嵌套 CV 上 Δ(候选 − 去语义残差层) CI 下界 > 0（结构上 = 语义层 vs base）；
- **(b) 同预算词法对照（硬门）**：同列数预算的词法残差块（按与 base 残差的互信息选 top-N 词/char-bigram，折内选）——**Δ(语义块 − 词法对照) CI 下界 > 0**（发现嵌套 CV；确认时词法对照作为预注册对照同批 test 评估，支持性报告）；
- **(c) placebo**：用户/行级 shuffled 语义块 Δ ≤ 0（不显著为正）；同支撑随机谓词对照不显著优于语义块；placebo 门用 `1−α/(K·R)` 分位校正。
- P3 全过 → 可宣称「语义生长机制本身有贡献」；只过 (a) → 只能宣称「该特征组有增量」（可能词法冗余）。

### P4 · 稳健与合规

模型 seeds {42, 43, 44}：≥2/3 Δ > 0 且均值 > 0；退化审计零未决项；选择计数/恢复披露完整；test 账本 1/1；fold-local 单测全绿。

### 宣称档位（V3 §4.3 映射）

| 档 | 条件 | 措辞限定 |
|---|---|---|
| **跑通** | P1 + P2 + P4 | 经典对照；B_emb 读数强制披露 |
| **跑通+机制** | + P3 | 语义归因成立 |
| **强跑通** | + 候选 ≥ B_emb（同 P1 判据） | 达到 embedding 参考水平 |
| **可读替身（L-A，独立档）** | ≤60 列语义学生在 test 保留 base ≥90% macro-F1 + 可读性审计（定义/matcher/anchors 人审） | **不宣称增量**；与准确率档分开 |
| **非劣+工程价值（退路）** | Δ CI 下界 ≥ −0.005（macro-F1）+ 紧凑性/可读性/省人力定量证据 | 不得表述为增量显著 |

失败分支按 V3 §4.5（全阴性 → 「idea 未在测试任务上验证」+ 功效分析；单点 → 「未复现」；P3 负 → 系统/机制分离表述）。

---

## 8. 发现纪律

1. **通道**：一切选择只用 train（折内）+ val（聚合）；test 零接触；跨数据集信息不得使任何 test 变发现通道。
2. **轮次**（~45–60 分钟）：提案→编译→嵌套评估→门裁决→curate→轮报（Δ+CI+护栏+三对照+接受理由+案例库）。
3. **接受门（vs 当前 main，val/嵌套）**：Δmacro-F1 点估计 > 0 且 CI 下界 > −0.005；护栏非劣；语义候选附三对照；晋升/冻结需协调者签署（HITL）。
4. **选择计数**：所有特征集/标签/配置/架构版本计数入冻结文件；K×R 透明；不挑最好看的单轮数。
5. **嵌套选择复现（必做支持分析）**：把「标签/特征集 argmax 选择程序」放进 train 内嵌套 CV（内层选择/外层估计），报程序级外层 Δ+CI（Phase 1 U6 机器）；程序级 CI 含 0 → 最终宣称必须降格 suggestive 并写明。
6. **平台期**：连续 3 轮无接受且最优 Δ < 0.005 → 协调者决定转向（架构/谓词形式/任务可转，**判据不可松**）。
7. **预算**：每轮 LLM ≤ 6 提案（缓存）、XGB 拟合 ≤ 200 次/轮（残差层 ≤60 列，秒级）；base 拟合缓存复用。
8. 中途不得改判据/阈值政策/指标定义；修订走 annex-v2 + 受影响读取前 commit。

---

## 9. 确认里程碑程序（一次 test 读取）

1. **冻结**（读取前 ≥60 分钟，wall-clock 排进日程）：`results/campaign2/curlie_method_freeze.json` = 方法哈希 + 标签 spec/阈值向量 + base 身份哈希 + 选择计数 + 分支记录；协调者 A5 签署。
2. **干跑**：合成夹具全流程（门禁/账本/哈希校验/checkpoint 续跑）；真实 test 读取前核对单逐项打勾。
3. **读取**：账本先行追加（dataset=curlie, read_index=1, budget=1, candidate_hash）；**同批评估**：候选（3 seeds）+ 最强经典基线（3 seeds）+ 词法对照 + placebo + B_emb + 全基线家族终值；全配对 Δ/CI/MDE80 + 护栏 + per-class；checkpoint 分段落盘（崩溃续跑不重读 test）。
4. **恢复条款（预注册）**：仅 harness bugfix + 协调者授权 + 同冻结哈希 + 如实披露（Phase 1 read3 格式）；禁止任何结果驱动的特征/模型/阈值/判据修改；checkpoint 机制应使重读不必要。
5. **裁决**：P1–P4 机械判定 → 档位 → 最终报告（V3 §5 模板 + §11 披露）。read 后零 test 访问。

---

## 10. 时间线与 Round 2/3 分工（建议）

| 时段 | C2（Data） | C3（Semantic） | C4（Harness/Model） | C1（Protocol） |
|---|---|---|---|---|
| Round 2 前半（~0.5 天） | §1.3 补全审计（近重复/捷径/H3）+ 注册表哈希；Civil/IAB 下载与 split 冻结 | taxonomy v0（≤40 标签：先验+LLM 提案缓存）+ matcher/anchors | evaluation 多标签扩展 + 残差接口 + 门禁/账本/checkpoint + 单测/干跑 | annex B/C；审计附录验收 |
| Round 2 后半（~0.5 天） | 基线家族 val 冻结（§4）+ headroom/floor 复核 | MVP：残差阶段 val 评估 + 三对照（ARCHITECTURE_V2 §4） | 基线拟合/缓存；嵌套 CV 机器 | 基线冻结验收；最强基线判定 |
| Round 3（~1–1.5 天） | Civil/IAB 审计 + 基线 | RSI grow/prune ≤2 轮 × ≤6 候选；dark-matter 切片 | 嵌套选择复现；确认脚本干跑 | 轮报互审；平台期裁决 |
| 确认（~0.5 天） | 数据指纹复核 | 冻结标签 spec | 冻结→签署→≥60min→test 1 读/数据集 | P1–P4 裁决；最终报告审查 |

总计 ~2.5–3 天（协调者排程）；Curlie 先行（最干净、headroom 最大），Civil/IAB 并行准备为 P2 复现。

---

## 11. Curlie 特定披露清单（最终报告必含，V3 §5.2 补充）

1. 标签 = 人工编辑目录类目，**归类主观噪声**存在；非合成植入，但非「客观真值」。
2. **仅域名、无页面正文**：词根歧义/多语言（de/jp/ru/uk/nl TLD 占比高）；语义谓词上限受域名信息量约束。
3. 品牌/注册人级重叠不可观测（域名级已审计不相交）；同品牌跨 TLD 变体规模披露（C2 附录）。
4. TLD/结构捷径探针结果（若 TLD 主导，语义增量须在该背景下表述）。
5. H3 数据集级语义 gap 实测值（若 <0.02，写明并以 P3b 为准）。
6. 阈值在 val 选定（选择乐观的一部分）；test 一次确认吸收；选择计数 + 嵌套复现程序级 Δ。
7. B_emb 参考线同批读数（达到/未达到）；经典对照限定。
8. 外部效度：目录分类 benchmark 内结论，不外推到真实组织风险检测；CC BY 4.0 引用。

---

## 12. 生效清单

- [x] 本附件 commit（先于 Curlie 一切实验；test 哈希已锁定）。
- [ ] C2：§1.3 补全审计附录 + 注册表；C4：harness 扩展 + 干跑；C3：taxonomy v0。
- [ ] 基线冻结（val，不读 test）→ 最强经典基线哈希。
- [ ] 发现轮次 → 方法冻结 + A5 → 确认（test 1 读）→ P1–P4 → 报告。

**本附件不改 V3/ARCHITECTURE_V2 原文；一切以实测为准，估计值不得用于裁决。**