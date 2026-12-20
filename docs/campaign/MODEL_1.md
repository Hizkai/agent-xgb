# MODEL_1 — C4 Round 1 强基线与建模报告（特征 / 模型 / 增量）

> 生成：2026-12-20 · 协议：`docs/campaign/PROTOCOL_V2.md`（v2，C1 预注册，commit `9b35e0a`）+ `metrics_version: v1`（`agentxgb.evaluation` 定义未改）· 种子：model=42, bootstrap=20261220, U 折种子 {42, 20261220, 7} · 脚本：`experiments/campaign/model1_*.py` · 结果：`results/campaign/model1_*.json` · oot 读取：`results/campaign_v2_read_ledger.jsonl` read_index=1（本轮 T1/T2 里程碑一次性聚合读）
>
> **角色边界**：本轮为 Round 1「强基线与建模」探索。一切特征/模型选择只用了 U 轨（train+test 池 3910 行）与 D3（train 2 折）；T1/T2 仅作里程碑读数，不参与任何选择。

## 0. 结论速览（TL;DR）

- **最强新用户泛化基线 = 48 维扩展结构特征 `struct` + 固定 XGB（无需任何词表/IDF/SVD 拟合，天然满足 fold-local 纪律）**：
  - **U 轨**（train+test 池 3910 行 / 185 正例行 / 2000 用户 / 99 正例用户；5 折用户分组 CV × 3 种子；用户整簇 bootstrap）：seed 42 **AUC 0.6541** [0.5976, 0.7073]，AP 0.2346，Recall@5% 0.211，user-mean AUC **0.7029**；3 种子均值 **0.6392 ± 0.0296**（0.6541 / 0.6051 / 0.6583）。
  - **D3 旧协议**（train 2000 行 2 折 OOF，seed 42，可与 v1 数字对照）：**AUC 0.6493**，AP 0.2002（两折 0.639 / 0.652）；v1 已发布基线为 B0 0.5431 / B1 0.5658 / B2b 0.5500 —— 本轮扩展结构特征在同协议下把 OOF 从 ~0.55 提到 **~0.65**（+0.10 量级，远超 v1 实测 MDE80 0.054–0.088）。
- **host 词袋 / path token 语义块在未见用户（U）上全部为负增量**（固定 XGB）：host_only 0.5758、path_only 0.4982（≈随机）、struct+host 0.6327（Δ −0.0215, CI 含 0）、struct+path 0.5907（Δ −0.0635, CI [−0.1179, −0.0113]）、struct+host+path 0.6054、all_base 0.6004、all_base+hist 0.5935。紧凑 host 摘要 0.6473、紧凑 path 关键词 0.5942、as-of 历史特征 0.6400、seed 规则 0.6248 —— 均未超过 `struct`。
- **小网格调参无增益**：`struct` 上 7 组 XGB 配置 AUC 0.6031–0.6541，最佳即固定协议超参 `d4_n400_lr05`（0.6541）；重正则/深树（mcw20+λ10+col0.5）反而降到 0.6031（U 折间噪声大，选参不可过信）。
- **线性 TF-IDF / 集成**（见 §3.5）：纯 host+path-token 的 23k 维稀疏 TF-IDF 线性模型在 U 上≈随机（最佳 AUC 0.4870）；加入 48 维标准化 `struct` 后 LR 达 **0.6088** [0.5660, 0.6535]（user-mean 0.6732）；仅 `struct` 的 LR 0.6326；XGB+LR rank-average 集成 0.6429（Δ −0.0112 vs XGB，CI 含 0；但 AP 0.2437 > XGB 0.2346、R@5% 0.232 > 0.211）。D3 上 LR / 集成（0.6826 / 0.6811）略高于 XGB `struct` 0.6493，但配对 Δ CI 含 0（+0.0333 [−0.0326, +0.0925]），不构成显著改进。
- **里程碑读数 T1 / T2**（只读聚合，见 §3.6）：**T1（train→test，已知用户）**：`struct` XGB **0.6876** [0.6318, 0.7380] / AP 0.1134（参考 v1 B2b test 0.7413）；但 `struct+host+path` 固定 XGB 在 T1 达 **0.8871**（身份/路径特征对已知用户跨时间极强）。**T2（train+test→oot，v2 主轨）**：`struct` XGB **0.9321** [0.9042, 0.9578] / AP 0.6728；**`all_base`（struct+host+path+seed）固定 XGB = 0.9898** / AP 0.9641 / R@5% 0.947（显著优于 struct，Δ(struct − all_base) = −0.0577, CI [−0.0888, −0.0282]），接近 B_persist 上限 1.0。**风险提示**：若把 0.9898 定为「最强基线」，v2 S1 的 Δ ≥ max(0.02, 实测 MDE) 在数学上不可达（AUC ≤ 1，最大 Δ = 0.0102），需在基线冻结前由协调者明确该强基线是否进入预注册基线家族（不可事后改判据）；同时 T2 高分是已知用户 cohort 识别，不是新用户泛化。
- **建议**：把 `struct`（48 维，或未来更精炼的结构/时间行为子集）作为后续轮次的**最强基线起点**；语义/host 候选必须在 **U 轨增量 > 0（整簇 CI）** 且不破坏 D3 的前提下才值得进入 T2 确认；不要再把 1000+ 维 host/path 词袋直接拼进强基线（会稀释信号）。历史轨迹特征与 host 身份特征主要服务于已知用户 T2 识别，不能当作新用户泛化增量。

## 1. 特征工程（`experiments/campaign/model1_features.py`）

全部特征从事件缓存 `(sample_id, ts, host, path)` 构造，**不看任何 flag**；每 split 独立聚合本窗事件（不跨窗），`hs_` 历史特征严格 as-of（见下）。词表/IDF/SVD 只在 **train split 事件**上拟合（label-free）。数据指纹：train `9f4263d4573fd54d` / test `831ee5c5eeff974f` / oot `c6e2ce2256b4a6e1`。

| 特征类 | 前缀 | 维度 | 内容 |
|---|---|---:|---|
| 扩展结构/行为 | `st_` | 48 | B0 22 维超集：事件/活跃天/session/span、活跃天占比、事件率（per active day / session / span day）、gap 分布（mean/median/p90/max/std/long/short/very-short frac）、小时分布（night/work/evening/after-hours/weekend/last7d/trend、sin/cos 均值、`hour_entropy`、活跃小时数）、日级 burst（`max_day_events`、`std_day_events`、`day_burst_ratio`）、session burst（max/std/single-event frac、`sessions_per_active_day`）、host 集中度（top1/3/5/10 share、entropy、HHI、singleton frac、`host_multi_day_frac`）、夜间/周末活跃天占比 |
| Host | `ho_` | 962 | 全部 467 个 train host 的 `log1p` 计数全量袋（含尾部 host，B2b 只看 Top-200 会漏掉 wikileaks/indeed/4shared 等场景尾部 host）；Top-200 host 份额 `count/n_events`；稀有/未见 host 汇总（df≤20、df≤5、train 未见 host 的事件数与占比）；IDF 加权份额/均值/max/min；host 名前缀 token（50 个，按 train 用户 df）；Top-15 host 两两共现 `min(share_a, share_b)`（105 维）；Top-50 host 相邻事件转移 bigram（train 用户 df 选 Top-120，含自转移 frac、distinct pairs 等聚合共 124 维） |
| Path / token | `pa_` | 434 | 唯一路径 6541 条（全 split union 做**无标签** path 词表 tokenization）。路径结构（深度、长度、数字数/最长数字串、数字后缀、title 词数、扩展名 php/html/aspx/jsp/asp/htm 占比、唯一路径数/重复率/top1 份额/path entropy）；**raw+ROT13 解码**词 token（按非字母数字切开，train 用户 df 选 Top-300 份额，含 `pa_tok_entropy`/tfidf 聚合）；**ROT13 解码关键词** 30 个（keylog/spyware/job/career/dropbox/wikileak/upload/email/… 共享占比 + distinct）；token TF-IDF **SVD 48** 维（train 2000 用户拟合，EVR 0.485）；ROT13 解码 char 4-gram TF-IDF **SVD 32** 维（EVR 0.421） |
| 场景种子 | `se_` | 20 | 复用 `agentxgb.baselines.seed_rule_features`（B1 五类场景 host/关键词规则 × n_events/n_hosts/hit/frac） |
| as-of 历史 | `hs_` | 22 | **严格更早窗口**（train<test<oot）的 label-free 聚合：历史窗数、历史事件量、历史各结构/路径/host 摘要均值、当前−历史差分/比值、当前 vs 历史 host profile 余弦/Jaccard、新 host 占比；train 行无历史 → NaN（XGB 原生处理）。**不使用未来窗口、不使用任何 flag**（符合 PROTOCOL_V2 §3.5；未采用非 as-of 跨窗特征） |

实现备注：
- path 第三/四段内容为 ROT13 编码（如 `NNXrlybttre` → `AAKeylogger`，`WboUhagvat` → `JobHunting`），同时保留 raw 与 ROT13 解码 token 并做关键词子串命中。
- host 与 path 是 1:1（唯一 host-path 数 = 唯一 path 数 = 6541），path token 实际上几乎唯一属于单个 host；这是 path token 泛化到未见用户困难的结构性原因之一。
- **与 PROTOCOL_V2 的偏差（如实披露）**：词表/IDF/SVD 在 **train split 事件**上拟合，尚未实现 §3.3/§3.5.3 要求的 **fold-local** 重拟合；`struct` 类不依赖任何拟合统计量，因此不受此偏差影响。path tokenization 表来自三 split 唯一路径 union（仅字符串切分，无统计量、无 flag；token 词表/IDF/SVD 仍仅 train 拟合）。

## 2. 评估协议（按 PROTOCOL_V2，`experiments/campaign/model1_run.py` / `model1_extra.py` / `model1_finalize.py`）

| 轨 | 数据 | 折/拟合 | 用途 |
|---|---|---|---|
| **U（发现，主选择）** | train+test 池：3910 行 / 185 正例行 / 2000 用户 / 99 正例用户（已断言池内同用户标签恒定） | `StratifiedGroupKFold(5, shuffle, random_state=seed)`，group=`sample_id`，seeds **{42, 20261220, 7}**（主读数 42）；折哈希 42=`7cf0b5d7…`、20261220=`cca3c972…`、7=`033244c4…`；用户整簇 bootstrap（B=2000） | 特征/模型选择、增量裁决 |
| **D3（旧协议可比）** | train 2000 行 / 99 正例 | `StratifiedKFold(2, shuffle, random_state=42)` | 与 v1 OOF 数字对照 |
| **T1（里程碑）** | fit train(2000) → score test(1910) | 全量拟合，无早停 | v1 可比诊断，**不参与选择** |
| **T2（里程碑，v2 主轨）** | fit train+test(3910) → score oot(1888) | 全量拟合；oot flag 在 ledger 追加后读一次 | 已知用户跨时间确认读数，**不参与选择** |

- 指标：`agentxgb.evaluation.evaluate / paired_delta`（`metrics_version: v1`）；池化行键 `"{user}::{window}"`（§4.1）。
- **池化不确定性**：因 `evaluation.paired_delta` 按行重采样，对一用户多行的 U 轨不适用，池化 AUC 的 CI 与配对 Δ 用**用户整簇 bootstrap**（有放回抽 2000 个用户、整簇复制其所有行；ROC-AUC 定义与 `evaluate` 完全一致，B=2000，seed 20261220）。D3/T1/T2 用 `paired_delta` / `single_ci`。
- **里程碑 oot 读取**：`model1_finalize.py` 在读取 oot flag 前向 `results/campaign_v2_read_ledger.jsonl` 追加 `read_index=1`（`candidate_hash="model1_r1_struct"`，aggregate_only=true，budget_max=3）；本轮之前无 oot 读取（中途被中止的进程停在 T2 之前，未读 oot flag）。
- **MDE 现实**：U 整簇配对 Δ 实测 SE_Δ ≈ 0.02–0.03（MDE80 ≈ 0.06–0.08）；本轮特征类差（如 struct+path − struct −0.064）大于 MDE；小 Δ（<0.03）只能记 suggestive。

## 3. 结果

### 3.1 U 轨特征类消融（固定 XGB，seed 42；3910 行）

| 特征集 | 维度 | ROC-AUC | 整簇 95% CI | AP | R@5% | user-mean AUC | 5 折 AUC |
|---|---:|---:|---|---:|---:|---:|---|
| **struct** | 48 | **0.6541** | [0.5976, 0.7073] | 0.2346 | 0.211 | **0.7029** | 0.631 / 0.708 / 0.526 / 0.737 / 0.688 |
| host_only | 962 | 0.5758 | [0.5243, 0.6275] | 0.0629 | 0.081 | 0.5883 | 0.569 / 0.560 / 0.579 / 0.639 / 0.530 |
| path_only | 434 | 0.4982 | [0.4417, 0.5544] | 0.0469 | 0.043 | 0.5134 | 0.413 / 0.459 / 0.492 / 0.632 / 0.509 |
| struct+host | 1010 | 0.6327 | [0.5729, 0.6923] | 0.1748 | 0.232 | 0.6692 | 0.599 / 0.601 / 0.594 / 0.731 / 0.650 |
| struct+path | 482 | 0.5907 | [0.5230, 0.6574] | 0.1341 | 0.216 | 0.6340 | 0.549 / 0.552 / 0.545 / 0.754 / 0.568 |
| struct+host+path | 1444 | 0.6054 | [0.5401, 0.6675] | 0.1496 | 0.222 | 0.6513 | 0.570 / 0.570 / 0.593 / 0.703 / 0.597 |
| all_base (`+se_`) | 1464 | 0.6004 | [0.5351, 0.6649] | 0.1433 | 0.216 | 0.6432 | 0.540 / 0.575 / 0.588 / 0.721 / 0.587 |
| all_base+hist (`+hs_`) | 1486 | 0.5935 | [0.5284, 0.6608] | 0.1463 | 0.200 | 0.6396 | 0.540 / 0.563 / 0.564 / 0.718 / 0.590 |

按窗口分层（同 OOF 分数）：`struct` train 行 AUC 0.690 / test 行 0.612；`host_only` 0.593 / 0.555；`path_only` 0.500 / 0.496。

**U 整簇配对 Δ（vs struct，seed 42；B=2000）**

| 比较 | ΔAUC | 95% CI | SE_Δ | MDE80 |
|---|---:|---|---:|---:|
| struct+host − struct | −0.0215 | [−0.0716, +0.0273] | 0.0255 | 0.0715 |
| struct+path − struct | **−0.0635** | [−0.1179, −0.0113] | 0.0272 | 0.0761 |
| struct+host+path − struct | −0.0487 | [−0.1048, +0.0059] | 0.0285 | 0.0797 |
| struct+host+path − struct+host | −0.0272 | [−0.0578, +0.0045] | 0.0157 | 0.0439 |
| all_base − struct+host+path | −0.0051 | [−0.0229, +0.0129] | 0.0092 | 0.0258 |
| all_base+hist − all_base | −0.0068 | [−0.0265, +0.0129] | 0.0102 | 0.0286 |

**U 多种子稳定性（关键集，固定 XGB）**

| 特征集 | seed 42 | seed 20261220 | seed 7 | 均值 ± sd |
|---|---:|---:|---:|---:|
| struct | 0.6541 | 0.6051 | 0.6583 | **0.6392 ± 0.0296** |
| struct+host+path | 0.6054 | 0.5983 | 0.5997 | 0.6012 ± 0.0038 |
| all_base+hist | 0.5935 | 0.6057 | 0.6174 | 0.6056 ± 0.0119 |

### 3.2 紧凑块 / 子集消融（U seed 42，固定 XGB；`model1_extra.json`）

| 特征集 | 维度 | ROC-AUC | 整簇 95% CI | user-mean AUC |
|---|---:|---:|---|---:|
| **struct** | 48 | **0.6541** | [0.5976, 0.7073] | 0.7029 |
| struct+ho_compact（仅 host 摘要/稀有/未见/IDF，不含逐 host 袋） | 63 | 0.6473 | [0.5892, 0.7037] | 0.6931 |
| struct+hist | 70 | 0.6400 | [0.5808, 0.6966] | 0.6778 |
| struct+seed | 68 | 0.6248 | [0.5640, 0.6808] | 0.6741 |
| struct+hist+seed | 90 | 0.6230 | [0.5637, 0.6807] | 0.6686 |
| struct+ho_compact+pa_compact+hist | 139 | 0.6037 | [0.5423, 0.6666] | 0.6459 |
| struct+ho_compact+pa_compact | 117 | 0.6030 | [0.5407, 0.6670] | 0.6393 |
| struct+pa_compact（路径结构+关键词，不含 token 袋/SVD） | 102 | 0.5942 | [0.5326, 0.6563] | 0.6319 |

紧凑块相对 `struct` 的 U 整簇配对 Δ：`struct+ho_compact` −0.0068 [−0.0297, +0.0178]（中性）；`struct+hist` −0.0141 [−0.0372, +0.0080]（中性/含 0）；`struct+pa_compact` **−0.0600 [−0.1004, −0.0200]**（显著更差）。

### 3.3 XGB 小网格（`struct`，U seed 42；`model1_tuning.json`）

| 配置 | U AUC | 说明 |
|---|---:|---|
| **fixed_d4_n400_lr05** | **0.6541** | 协议固定超参（depth4, n400, lr0.05, mcw5, sub0.8, col0.8, λ1） |
| d4_n400_lr05_mcw10_lam5_c05 | 0.6521 | 更强正则 + col0.5 |
| d3_n400_lr03_mcw10_lam5 | 0.6507 | 浅树/慢学习率/强正则 |
| d3_n300_lr05_mcw5_lam1 | 0.6492 | 浅树 300 棵 |
| d2_n300_lr05_mcw5_lam1 | 0.6454 | 极浅树 |
| d3_n300_lr05_mcw5_lam1_c05 | 0.6442 | 浅树 + col0.5 |
| d3_n400_lr05_mcw20_lam10_c05_s07 | 0.6031 | 过度正则/欠拟合 |

3 种子（最佳配置 = 固定超参）：0.6541 / 0.6051 / 0.6583，均值 0.6392 ± 0.0296。**调参未带来增益**，固定 XGB 超参在 `struct` 上已是最佳。

### 3.4 D3 旧协议 train 2 折 OOF（固定 XGB，seed 42；与 v1 同协议可比）

| 特征集 | 维度 | ROC-AUC | AP | 两折 AUC |
|---|---:|---:|---:|---|
| **struct** | 48 | **0.6493** | **0.2002** | 0.639 / 0.652 |
| host_only（见 §3.1；D3 未单列，见 JSON 若需） | — | — | — | — |
| struct+host | 1010 | 0.6251 | 0.1260 | 0.630 / 0.622 |
| struct+path | 482 | 0.6218 | 0.1069 | 0.634 / 0.612 |
| struct+host+path | 1444 | 0.6170 | 0.1188 | 0.615 / 0.619 |
| all_base | 1464 | 0.6338 | 0.1144 | 0.624 / 0.642 |

对照 v1 已发布基线（同一 2 折 OOF 口径，但特征集不同）：B0 0.5431 / AP 0.0665；B1 0.5658 / AP 0.0842；B2b 0.5500 / AP 0.0662。`struct` 相对 B0 提升 **+0.1062 AUC**（AP 0.200 vs 0.067）；D3 配对 Δ（struct+host+path − struct）= −0.0323 [−0.0857, +0.0183]。注：由于未保存 v1 B0/B1/B2b 逐样本 OOF 分数，无法对 published B0 做配对 CI；该对比仅作绝对水平参照。

### 3.5 线性 TF-IDF 与集成（U / D3）

**U seed 42（3910 行；用户整簇 bootstrap 见 §2）**

| 模型 | C | U ROC-AUC | U user-mean AUC | U AP | 说明 |
|---|---:|---:|---:|---:|---|
| LR host+path TF-IDF | 0.005 | 0.4839 | 0.4833 | 0.0454 | 23,139 维稀疏；≈随机 |
| LR host+path TF-IDF | 0.01 | 0.4853 | 0.4839 | 0.0453 | |
| LR host+path TF-IDF | 0.02 | 0.4870 | 0.4858 | 0.0455 | 最佳 C |
| LR TF-IDF + `st_` | 0.005 | 0.5868 | 0.6673 | 0.1797 | TF-IDF + 48 维标准化 `st_` |
| LR TF-IDF + `st_` | 0.01 | 0.6018 | 0.6736 | 0.2067 | |
| LR TF-IDF + `st_` | 0.02 | **0.6088** | 0.6732 | 0.2187 | 最佳 C；整簇 CI [0.5660, 0.6535] |
| LR 仅 `st_`（标准化，extra） | 0.01 | 0.6326 | — | 0.2289 | C=0.1: 0.6307；C=1.0: 0.6240 |
| XGB `struct` + LR 仅 `st_` 集成（extra） | — | 0.6591 | — | 0.2432 | Δ vs XGB +0.0050 [−0.0238, +0.0323] |
| XGB `struct` + LR TF-IDF+`st_` 集成 | — | 0.6429 | 0.6983 | **0.2437** | Δ vs XGB −0.0112 [−0.0313, +0.0093]；AP/R@5% 略高 |

**D3（train 2 折 OOF，2000 行 / 99 正例；`lr_best` = TF-IDF+`st_` C=0.02）**

| 模型 | ROC-AUC | AP | R@5% | 两折 AUC |
|---|---:|---:|---:|---|
| XGB `struct`（固定） | 0.6493 | 0.2002 | 0.263 | 0.639 / 0.652 |
| LR TF-IDF+`st_` | **0.6826** | 0.2645 | 0.242 | 0.684 / 0.686 |
| 集成 XGB+LR | 0.6811 | **0.2730** | 0.273 | 0.675 / 0.686 |

D3 配对 Δ（`evaluation.paired_delta`，B=2000）：LR−XGB +0.0333 [−0.0326, +0.0925]（MDE80 0.0890）；集成−XGB +0.0319 [−0.0021, +0.0619]（MDE80 0.0459）→ 方向为正但 **不显著**（CI 含 0；< MDE）。
解读：D3 上 guest identity/TF-IDF 与结构化特征有互补迹象，但 U 上纯 TF-IDF≈随机且 LR/集成都未超过 XGB `struct`；线性模型不是当前最强路径，只作对照。

### 3.6 T1 / T2 里程碑（oot 读取 1 次，aggregate-only）

**T1（fit train 2000 → test 1910；86 正例）**

| 模型 | ROC-AUC | 95% CI (B=2000) | AP | R@5% |
|---|---:|---|---:|---:|
| XGB `struct`（=xgb_best） | **0.6876** | [0.6318, 0.7380] | 0.1134 | 0.128 |
| LR TF-IDF+`st_` | 0.6060 | [0.5397, 0.6730] | 0.1630 | 0.151 |
| 集成 XGB+LR | 0.6674 | — | 0.1480 | 0.151 |
| *参照 v1（train-only）* B0 / B1 / B2b | 0.6639 / 0.7017 / 0.7413 | — | 0.0924 / 0.1243 / 0.1767 | 0.151 / 0.128 / 0.244 |

T1 特征类（固定 XGB，train fit → test；`model1_extra.json`）：

| 特征集 | 维度 | T1 AUC | T1 AP |
|---|---:|---:|---:|
| struct | 48 | 0.6876 | 0.1134 |
| struct+hist | 70 | 0.6923 | 0.1206 |
| struct+ho_compact | 63 | 0.7051 | 0.1169 |
| struct+pa_compact | 102 | 0.7964 | 0.1690 |
| struct+ho_compact+pa_compact+hist | 139 | 0.8002 | 0.1696 |
| struct+host+path | 1444 | **0.8871** | **0.2938** |

**T2（fit train+test 3910 → oot 1888；76 正例；v2 主轨，oot 读取 1 次）**

| 模型 | ROC-AUC | 95% CI (B=2000) | AP | R@5% |
|---|---:|---|---:|---:|
| XGB `struct`（=xgb_best） | 0.9321 | [0.9042, 0.9578] | 0.6728 | 0.618 |
| LR TF-IDF+`st_` | 0.7776 | [0.6978, 0.8456] | 0.4263 | 0.421 |
| 集成 XGB+LR | 0.8778 | [0.8300, 0.9195] | 0.5900 | 0.605 |
| **XGB `all_base`（struct+host+path+seed，固定超参）** | **0.9898** | 未单算 CI（见配对 Δ） | **0.9641** | **0.947** |
| *参照 v1（train-only）* B0 / B1 / B2b | 0.6770 / 0.7777 / 0.9220 | — | 0.2336 / 0.2858 / 0.7126 | 0.289 / 0.355 / 0.684 |
| *诊断上限* B_persist（train flag 泄漏参考线，不作模型） | 1.0000 | — | — | — |

T2 配对 Δ（`evaluation.paired_delta`，B=2000）：
- `ensemble − xgb_best`: ΔAUC −0.0543 [−0.0926, −0.0209]（MDE80 0.0506），ΔAP −0.0827 → 集成显著更差，单一 XGB `struct`/`all_base` 更好。
- `struct − all_base`: ΔAUC **−0.0577** [−0.0888, −0.0282]（MDE80 0.0427），ΔAP −0.2913 → 全特征固定模型显著优于纯结构（即 `all_base` 0.9898）。
- `xgb_best − xgb_struct_fixed`: 0.0000（二者为同一模型/配置）。

**T2 解读约束（写死，PROTOCOL_V2 §3.2/§6.3）**：T2 是**已知用户跨时间**排序（oot 用户 100% ⊆ train+test），标签完全持续；`all_base` 0.9898 来自 host/path 用户识别 + 标签跨窗持续，**不是新用户泛化**（新用户泛化看 U：0.6541）。B_persist 上限 = 1.0。T2 数字与 v1 OOT（train-only 拟合）**不可直接互比**（v2 拟合用了 train+test 的 185 正例行）。**给协调者的关键提醒**：若 `all_base`/强特征进入「最强基线」集合，0.9898 下 S1 的 Δ ≥ max(0.02, MDE) 超过 AUC=1.0 上限（最大 Δ=0.0102），须在基线冻结前明确其归属（基线家族 vs 候选主线）；不得事后改判据。

### 3.7 特征重要性（T2 模型 gain top-20）

（T2 模型 fit train+test；48 个 `struct` 特征 gain 分布较均匀，top-20 如下）

| rank | feature | gain |
|---:|---|---:|
| 1 | `st_day_burst_ratio` | 0.1022 |
| 2 | `st_night_active_day_frac` | 0.0451 |
| 3 | `st_night_frac` | 0.0423 |
| 4 | `st_n_active_hours` | 0.0283 |
| 5 | `st_events_per_active_day` | 0.0240 |
| 6 | `st_median_gap_s` | 0.0226 |
| 7 | `st_hour_cos_mean` | 0.0222 |
| 8 | `st_log_n_events` | 0.0222 |
| 9 | `st_weekend_frac` | 0.0219 |
| 10 | `st_host_entropy` | 0.0215 |
| 11 | `st_host_hhi` | 0.0213 |
| 12 | `st_sessions_per_active_day` | 0.0212 |
| 13 | `st_p90_gap_s` | 0.0211 |
| 14 | `st_hour_sin_mean` | 0.0209 |
| 15 | `st_last7d_frac` | 0.0205 |
| 16 | `st_frac_long_gaps` | 0.0202 |
| 17 | `st_std_gap_s` | 0.0200 |
| 18 | `st_single_event_session_frac` | 0.0199 |
| 19 | `st_trend` | 0.0199 |
| 20 | `st_events_per_session` | 0.0195 |

其余 28 个 `struct` 特征 gain ≈ 0.019；host/path 特征在 T2 模型 `all_base` 中的 gain 见 `model1_final.json`（`xgb_fixed_all_base` 未单列重要性，其 T2 AUC 0.9898 说明身份/路径块对已知用户贡献大）。U 单变量 top：`st_day_burst_ratio` 0.578、`st_max_gap_s` 0.574、`st_night_frac` 0.565、`st_std_day_events` 0.564（train 单变量：0.625 / 0.597 / 0.577 / 0.591）。

## 4. 哪些特征有效（关键发现）

1. **扩展结构/行为特征是唯一稳定泛化信号**（U 0.654，D3 0.649，user-mean 0.703；fold 与多种子方向一致）。单个特征都很弱（train 单变量 AUC 最高：`st_day_burst_ratio` 0.625、`st_max_gap_s` 0.597、`st_std_day_events` 0.591、`st_night_frac` 0.577、`st_night_active_day_frac` 0.576；U 单变量最高仅 0.578），但 48 维组合起来形成稳健的**弥散行为画像**（活跃节律/日级 burst/间隔分布/主机集中度）。这类特征无需词表拟合、窗口长度稳健版本齐全，适合作为后续基线底座。
2. **host 身份词袋不是新用户泛化来源**：host_only 0.576（略高于随机，CI 含低值），拼到 struct 上 Δ −0.0215（CI 含 0）；v1 B2b OOF 0.550 与「用户全重叠 → 外部高 AUC 主要靠记忆已知用户」一致。host 袋的价值在 T2（已知用户跨时间）而非 U。
3. **path token / ROT13 语义块对未见用户≈噪声**：path_only 0.498；拼接 struct 后显著变差（struct+path Δ −0.0635，CI 下界 < 0）；即使压缩到路径结构+关键词块（102 维）也只到 0.594。原因可能是 path 与 host 1:1、topic 词是跨用户共享的随机 wiki 标题/主题拼接，缺少跨用户可迁移的语义方向；C3 EDA 的 unit 富集显著性未转化为可泛化的 token 特征增量。
4. **seed 场景规则、紧凑 host 摘要、as-of 历史特征均未超 struct**：seed 0.625、ho_compact 0.647、hist 0.640（均是 fixed XGB 直接拼接，未做重调参）。历史特征在 U 中只覆盖 test 行（train 行无历史 NaN），且目前仅 22 维摘要，未能带来增量；不能据此断言历史轨迹无价值（样本/定义限制），但至少在 U 轨当前形式上不成立。
5. **已知用户 vs 新用户的分野（T1/T2 vs U）**：T2 上纯 `struct` 0.9321 [0.9042,0.9578]，`all_base`（加 host/path/seed）0.9898 / AP 0.9641 / R@5% 0.947，配对 Δ(struct−all_base) −0.0577 [−0.0888,−0.0282]（MDE 0.0427）→ 身份/host/path 特征在**已知用户跨时间**上贡献巨大（T1 同样：struct 0.6876 → struct+host+path 0.8871）；但在 U 新用户轨上同一批特征全部为负/中性增量。这正是 v1「用户全重叠」混淆在新协议两轨上的直接量化；T2 不得当作新用户泛化，且 B_persist 上限 = 1.0。`all_base` 的 0.9898 已接近天花板，意味着后续候选若以它为基线几乎无提升空间（见 §5.1 风险提示）。
6. **统计功效**：U 整簇配对 Δ 的 MDE80 约 0.06–0.08（B=2000 中间读数）；本轮特征类间差异（尤其 struct vs struct+path）远超 MDE，但小 Δ（<0.03）不可宣称。U 折间差异大（struct 五折 0.526–0.737），说明 99 正例用户下单折偶然性高，必须多 seed + 整簇 CI。

## 5. 下一步建议（Round 2+）

1. **把 `struct` / `all_base` 纳入/升级为最强基线家族，并处理 S1 阈值风险**：`struct` 不依赖任何词表/IDF/SVD 拟合（fold-local 天然满足），U 0.654 / D3 0.649 明显强于 v1 的 B0/B1/B2b（~0.55）；严格 T2 口径下 `all_base` 0.9898 已近 B_persist=1.0。建议协调者在基线冻结前决定：(a) 把扩展结构 + 全量特征强基线纳入预注册基线家族（则最强基线 T2≈0.99，S1 的 Δ≥0.02 数学上不可达，campaign 结论会自然落在「基线已近天花板 / 无显著增量」）；或 (b) 明确它是候选主线/参照而非预注册基线家族（仍须如实披露 0.9898 的存在，且不可事后修改预注册判据）。无论哪种，都必须避免用 0.55 级弱基线做 T2 比较。
2. **在结构特征上继续生长（最高性价比）**：补充周期/节律（自相关、工作日 vs 周末分布、active-hour 曲线形状）、session 内间隔/时长分位数、事件量分位、host 多样性随时间的趋势/突变、夜间/周末×burst 交互；先用 U（3 种子+整簇 CI）与 D3 双轨筛选，再谈 T2。注意 U 的 MDE ~0.06，避免追逐小 Δ。
3. **语义/host 特征改成「紧凑、高支撑、可解释」而非大词袋**：host/path 大块会稀释结构信号；若要在 U 上做语义增量，优先考虑 (a) 少量高支撑场景/尾部 host 指示 + 交互（与 struct 组合，固定小维度），(b) 在结构残差上做条件分组（例如「夜间 + 特定场景 host」），(c) 对 host/path token 块使用强正则/特征选择并验证在 struct 之上的配对 Δ CI > 0。当前证据：直接把 962 host / 434 path 维拼进模型在 U 上不成立。
4. **历史特征**：先做 as-of 历史的规范化变体（仅对有历史的 test/oot 行训练/评估的专门模型，或历史特征与结构特征分层模型），并在 T2 上单独做去历史消融（§6.2 S5）；当前 22 维摘要放在 U 全池里与 NaN 混合无增量。
5. **补全协议 harness（PROTOCOL_V2 §8）**：本轮未实现 `src/agentxgb/campaign.py`、`evaluation.py` 的 `groups=` 扩展与 fold-local 词表重拟合；基线冻结前应补齐（`evaluation` 扩展需保证 `groups=None` 与 v1 逐字节一致 + 单测）。本报告的 U 数字用用户整簇 bootstrap 近似，最终确认 B=5000 并冻结候选哈希。
6. **模型**：固定 XGB（depth4/lr0.05/400 棵）在 `struct` 上已是小网格最佳；暂不需要更深/更多树。线性 TF-IDF 与集成结果见 §3.5，可作为对照但不是最强路径。

## 6. 复现与产物

```sh
# 1) 特征构建（label-free；缓存 .cache/campaign/model1_feats_*.parquet，~21s）
uv run python -m experiments.campaign.model1_features --force
# 2) U 特征类消融 + 多种子 + 整簇 Δ + D3（本会话只跑到 --ablation-only；完整脚本还会做 tuning/linear/T2 并读 oot，勿重复运行）
uv run python -m experiments.campaign.model1_run --ablation-only
# 3) 紧凑块 / 子集消融 + 最优集调参（model1_extra.json）
uv run python -m experiments.campaign.model1_extra
# 4) 线性 TF-IDF / 集成 + 最终 U/D3 + T1/T2 里程碑（唯一 oot 读取，写 ledger；已执行，重跑会再读 oot 并追加 read_index=2）
uv run python -m experiments.campaign.model1_finalize
```

产物：
- `results/campaign/model1_ablation.json`（U 8 类消融、多种子、整簇 Δ、D3）
- `results/campaign/model1_extra.json`（紧凑块消融、最优集调参、D3/T1 补充）
- `results/campaign/model1_tuning.json`（最优特征集网格 + 多种子）
- `results/campaign/model1_linear.json`（TF-IDF 线性模型）
- `results/campaign/model1_final.json`（最终 U/D3 对比、T1/T2 里程碑、特征重要性、偏差披露）
- `results/campaign/model1_features_meta.json`（特征类定义/维度/数据指纹）
- `results/campaign_v2_read_ledger.jsonl`（oot 读取 1 次记录）

**偏差与诚实边界**：
- 词表/IDF/SVD 未做 fold-local 重拟合（PROTOCOL_V2 §3.3/§3.5.3）；仅影响 host/path 块，`struct` 不受影响。U 数字为 Round-1 强基线探索读数，不是冻结候选的最终确认。
- 本轮 T1/T2 为里程碑聚合读数（B=2000 中间值；最终确认按 §4.2 用 B=5000）；T2 不得解读为新用户泛化（PROTOCOL_V2 §3.2）；B_persist 诊断上限 = 1.0。
- 报告不含任何逐样本分数/标签；所有指标经 `agentxgb.evaluation`。
