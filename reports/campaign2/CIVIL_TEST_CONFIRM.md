# CIVIL_TEST_CONFIRM — Phase 2 Round 4：Civil Comments pristine-test 一次性确认

> 作者：C4（Modeling/Harness）· 2026-12-20 · 分支 `Hizkai/agent-xgb` · 未 push
> 协议链：`PROTOCOL_V3_draft.md` · `annex_civil_comments.md` + `annex-civil-v1.1`（`DECISIONS_T2.md` commit `248a15b`）· `ROUND2_REVIEW.md` · `DECISIONS_R4.md` · `CIVIL_RESIDUAL_V1.md` / `CIVIL_SEMANTIC_V1.md` / `CIVIL_BASELINES.md` / `CIVIL_OOF.md` / `CIVIL_BEMB.md`
> 冻结：`results/campaign2/civil_method_freeze.json`（schema `campaign2.civil.method_freeze.v1_2`，freeze_hash `8b7eb17fa2d54673fbfa5de56e98af8903af4c4a2b01296e6af1769e985fb3f3`，method_hash `baad2300a456b9c9ac68183ac0f10a140d20fd9d41989dbdc0de85094aa9dae0`）
> 结果：`results/campaign2/civil_test_confirm.json`；账本：`results/campaign2/civil_test_ledger.jsonl`（**civil 1/1**）
> 纪律：**test 标签只读 1 次**（账本先行，budget=1）；阈值全部冻结自 val；无重读、无事后判据/阈值/特征修改；聚合 only

---

## 0. 结论速览（test，B=5000，seed 20261220，配对共享重采样）

- **机械判定**：**P1 = True** · **P3 = True** · **P4 = True** · **P2 = False** → **Civil single-dataset confirmation significant (P1+P3+P4) — campaign-level: single-point significant, not replicated (idea-level suggestive, V3 §4.5; P2 not met); NOT run-through**
- **主指标 Δtoxicity PR-AUC（candidate seed42 − base `B_charword_sgd`）**：**+0.01670**，95% CI **[+0.01415, +0.01916]**，SE_Δ **0.00127**，实测 **MDE80 0.00356**，p = 0；点估计 base **0.68245** → candidate **0.69915**
- 判据：CI 下界>0 ∧ Δ ≥ max(0.01, MDE80=0.00356) = 0.01000 → **PASS**
- **护栏**：Δ4-task macro-PR-AUC **+0.02712** [+0.02158, +0.03217]（下界 ≥ −0.01 → PASS）；Δ4-task macro-F1 **+0.01336** [+0.00564, +0.02090]（下界 ≥ −0.01 → PASS）
- **P3(a) 消融**（去语义 = base）：Δtox-AP CI 下界 **+0.01415** → PASS；**P3(b) 同预算词法对照**（C4 lexical）：semantic − lexical Δtox-AP **+0.01321** [+0.01068, +0.01571] → PASS；**P3(c) placebo**：0/3 显著正（all ≤0: True）→ PASS
- **P4 多 seed**：seeds 42/43/44 Δtox-AP = +0.01670 / +0.01655 / +0.01650（3/3 正，均值 +0.01658）→ PASS；账本 1/1、审计零未决
- **P2（第二任务族复现）**：**FAIL** — Curlie 同方法语义封顶 +0.00326 < 0.01（DS 档、test SKIP、账本 0/1、不同数据集特定方法哈希）；IAB News 未启动。**campaign 级结论 = 单点显著、未复现（V3 §4.5，idea 级 suggestive），非「跑通」**
- **B_emb 参考线（同批）**：potion-base-32M primary（val tox AP 0.5628 / C=10）test vs base Δtox-AP **-0.13189** [-0.13973, -0.12400]；candidate − B_emb(32M) **+0.14859** [+0.14068, +0.15656]
  - potion-base-8M sensitivity（val tox AP 0.4911 / C=1）vs base Δtox-AP **-0.20143** [-0.21047, -0.19236]
- **范围/去重**：fit domain = train200k（v1.1 范围豁免，commit `248a15b`）；test 读取前 label-free 去重 vs train200k 移除 **768/97320 (0.79%)** → primary analysis n = **96552**（raw 敏感性与长度敏感性见 §3.5）
- **sign→read 间隔**：**60.7 分钟**（≥60 要求；freeze signed 2026-12-20T12:40:31+00:00）

### 宣称口径（按 DECISIONS_T2 §3 机械选择）

> 在 **Civil Comments**（HF `google/civil_comments`，CC0-1.0，众包比例 ≥0.5 二值化）上，按预注册 PROTOCOL_V3 + annex-civil-v1/v1.1（train200k 范围豁免披露），冻结方法 `baad2300a456b9c9ac68183ac0f10a140d20fd9d41989dbdc0de85094aa9dae0`（冻结 `B_charword_sgd` + 57 列 a-priori 语义残差层，阈值 `[0.30, 0.25, 0.30, 0.15]`）相对冻结最强经典基线（已运行家族）`B_charword_sgd`，在 pristine held-out test（只读 1 次，B=5000，seed 20261220，去重移除 768 行披露，freeze→读取间隔 60.7 分钟）：
> **Δtoxicity-PR-AUC = +0.01670 [+0.01415, +0.01916]（实测 MDE80=0.00356），CI 下界>0 且 Δ≥max(0.01, MDE80)**；护栏 4-task macro-PR-AUC +0.02712 [+0.0216, +0.0322] / macro-F1 +0.01336 [+0.0056, +0.0209] 非劣；P4 seeds 3/3 正（均值 +0.01658）。
> P3 机制：概念级词表聚合（C3 val 消融 lexicon +0.0174 / frame null）；同预算词法硬门 test 支持性读数 semantic − C4 lexical = +0.01321 [+0.01068, +0.01571]；placebo 3/3≤0；**nested replication pending**（C3 val nested：semantic − nested lexical +0.0085 [+0.0062, +0.0109]）。**P2 未达成**（Curlie 同方法封顶 +0.004<0.01，DS 档，test SKIP）→ campaign 结论 =「**单点显著、未复现**」（V3 §4.5，idea 级 suggestive），**非「跑通」/「跑通+机制」/「强跑通」**。
> 限定：经典基线对照（B_emb 参考线 32M/8M 同批读数：candidate − B_emb(32M) Δtox-AP +0.14859 [+0.1407, +0.1566]；模型为 Model2Vec 静态预训练编码器，非 transformer，不得当作 transformer 上限）；train200k 拟合域（全 train 未测）；identity 子群敏感性（C3 val 描述性：性取向 subgroup FPR 0.177→0.233，n=802）；选择计数 C3 15 比较/9 块 + C3 supp 43 比较 + C4 5 特征集/6 配置/7 fit + stronglex 2 + fallback 26 列块未用；外部效度限于英文评论 benchmark。

---

## 1. 冻结、范围、去重与执行纪律

### 1.1 冻结文件与签署链

- `results/campaign2/civil_method_freeze.json`：schema **`campaign2.civil.method_freeze.v1_2`**，status `frozen`，freeze_hash `8b7eb17fa2d54673fbfa5de56e98af8903af4c4a2b01296e6af1769e985fb3f3`，method_hash `baad2300a456b9c9ac68183ac0f10a140d20fd9d41989dbdc0de85094aa9dae0`，candidate component_hash `6af844aa3023979d634b99781cf8e3cb0e7870b769741d23b7ca6565f903bab1`，candidate thresholds_hash `8d65e8ed2fcc2204d81bf4fac7071178d692f817aec3300d051714845a721886`，base thresholds_hash_primary `27ebcbe12f2ce53e6460f57a0e205cd099d6d392c7536f74d3835ff12facc922`。
- 协调者 A5 签署：`orca助手（协调者）`，ts `2026-12-20T12:40:31+00:00`，note「re-sign for final B_emb hashes; A5 authorization renewed 2026-12-20T12:40Z」。
- **签署/版本变更记录（披露）**：
  - `v1`：freeze_hash `f597d162c84d9807d3c449dccb4ef419d829272b0e2b8dca26d2c4b57d500cab`，signed_ts `2026-12-20T12:24:32+00:00` — v1 signed 48s after DECISIONS_T2 commit 248a15b, before §2.2 pre-read test dedup registry, v1.1 scope citation and B_emb line were incorporated; never used for any test read.
  - `v1_1`：freeze_hash `1312a807c615adbf4f447f9b93ed71dcb6abddbc80957626d3f88a280c92960e`，signed_ts `2026-12-20T12:31:05+00:00` — v1_1 carried a preliminary B_emb 8M-only snapshot (params 813586..., val_prob 3259af..., thresholds [0.2,0.2,0.1,0.15]); C2 then finalized the two-encoder B_emb line (commit 9006975: 32M primary + 8M sensitivity, new artifacts/thresholds) and overwrote those files; v1_2 re-signs with final B_emb hashes (coordinator renewed A5 at 12:40Z); no test labels read before supersession.
- 冻结成分（v1_2，最终）：base = `B_charword_sgd`（C2 冻结身份/7 阈值 `[0.25,0.05,0.05,0.05,0.25,0.10,0.05]`；主任务 4 阈值 `[0.25,0.25,0.05,0.10]`）；train base_margin = C2' 3 折 OOF；语义 = C3 `civil-semantic-v1` 59 谓词 → **57 列树块**（2 稀有列 support 25/6 走规则层；规则层 accepted 0）；ResidualStage 固定配置（200 树/depth4/lr0.05/subsample 0.8/colsample 0.8/mcw5/λ1/hist）；候选阈值 **`[0.30, 0.25, 0.30, 0.15]`**（seed 42；seed 43 `[0.30,0.35,0.30,0.15]`、seed 44 `[0.30,0.25,0.25,0.15]`）；全部阈值在 test 上未重选。
- **B_emb 最终参考线（freeze 内嵌，registry_hash `6255ee41a128bd45847ee4f67cb0560141d50622a9cd4584df7c9a757046d0f7`）**：`potion-base-32M` primary（C=10，thresholds primary `[0.25, 0.25, 0.15, 0.1]`，val tox AP 0.5628 / 4-task macro AP 0.4262 / macro-F1 0.4439）与 `potion-base-8M` sensitivity（C=1，val tox AP 0.4911）；Model2Vec 静态句嵌入（distilled from sentence-transformers；非 transformer 推理，非 TF-IDF/SVD 代理）；来源 `CIVIL_BEMB.md` + C2 commit `9006975`，json sha `11dd4e56a8ab23a4…`。**supersession**：freeze v1.1 曾含 8M-only 初步快照（params `813586…`、val_prob `3259af…`、thresholds `[0.2,0.2,0.1,0.15]`）；C2 在 freeze 后收敛为 32M+8M 并覆盖旧产物；本次重签（协调者 12:40Z 续授权）更新 B_emb 字段（v1_1 已含去重 registry 与范围修订；**候选/阈值/范围/对照零改动**）；未发生任何 test 标签读取。
- **范围豁免（annex-civil-v1.1，DECISIONS_T2 §2.1）**：commit `248a15b (docs/campaign2/DECISIONS_T2.md, 2026-12-20 20:23:44 +0800; committed before this freeze)`；fit domain = **train200k**（native train shard 0 分层 seed42），candidate 与全部基线/对照对称同域；**全 1.8M train 未拟合、shard 1 未下载、全 train 去重豁免**；外推限于该拟合域。
- **测试集预去重（DECISIONS_T2 §2.2，label-free，读取前）**：raw test `97320` 行 → 与 train200k normalized exact 匹配移除 **768 行 (0.7891%)** → primary **96552 行**；registry `results/campaign2/civil_test_dedup.json`；keep_mask sha `8901e758a5b39395…`，dedup_text sha `ce6bb75fa619f8d6…`；标签列在账本追加前未读。
- **数据指纹**：raw test `410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08`（20800265 B）；train200k `58b7cc0c…`；validation_dedup `3983983b…`；val_prob `0b5945bb…`。

### 1.2 账本与单次读取

- 账本 `results/campaign2/civil_test_ledger.jsonl`：**dataset=`civil`，read_index=1，budget_max=1**（civil 条目 **1/1**）；先 append（flush+fsync）后解析 test 标签；ledger entry 记录 freeze_hash、method_hash、candidate_hash、thresholds_hash、raw test sha、dedup 文本 sha、dedup 移除/保留行数、B_emb registry hash。
- 读取时间戳 `2026-12-20T13:41:12+00:00`；sign→read **3641 s = 60.68 min**（要求 ≥60 min；未使用 early-read override）。
- checkpoint：`.cache/campaign2/civil_test_confirm/`（manifest + test 数组 + 逐模型中位概率 + 逐比较 eval JSON）；`resumed_from_checkpoint=False`、`recovered_after_ledger=False`；正常单次读取，无崩溃恢复。
- **dry-run（读前）**：freeze hash/签名/指纹、dedup registry、ledger 0 条、result 不存在、base val 重放 max|diff|=0.0（同一 `fit_predict` 路径）、candidate seeds 42/43/44 val 复现 max|diff|≈3e-8、lexical 选定列与 val 复现一致、placebo seed42 val 复现、B_emb 32M/8M val 重放 max|diff| 4.2e-7/3.0e-7、B=5000 引擎冒烟 → 全 PASS（`dry_run_ok.json`）。
- **pytest**：确认前全量套件 206 passed（exit 0）。

### 1.3 本次确认使用的模型（全部阈值冻结自 val）

| 模型 | 4 主任务阈值 [tox, insult, obscene, id_attack] | 说明 |
|---|---|---|
| base `B_charword_sgd` | [0.25, 0.25, 0.05, 0.1] | C2 冻结最强经典（已运行家族） |
| candidate seed42（primary） | [0.3, 0.25, 0.3, 0.15] | 57 列语义残差 XGB |
| candidate seed43/44（P4） | [0.3, 0.35, 0.3, 0.15] / [0.3, 0.25, 0.25, 0.15] | 多 seed 稳健性 |
| C4 lexical control | [0.25, 0.25, 0.15, 0.15] | 同预算 57 列词法残差（预注册对照） |
| B_emb 32M primary / 8M sens | [0.25, 0.25, 0.15, 0.1] / [0.25, 0.2, 0.1, 0.15] | 参考线（非门） |
| placebo 42/43/44 | [0.25, 0.25, 0.05, 0.15] / [0.25, 0.25, 0.1, 0.1] / [0.25, 0.25, 0.05, 0.1] | 行置换语义块 |

---

## 2. Test 退化审计（aggregate-only）

- 行数：raw **97320** → primary（去重后）**96552**；空/缺失文本 **0**；含任一标签行 7951（8.23%）；含任一主任务标签 7919；多主标签行 6272；多标签行 6565。

| target | test 正例（primary） | 正例率 |
|---|---:|---:|
| toxicity | 7736 | 8.0123% |
| severe_toxicity | 0 | 0.0000% |
| obscene | 538 | 0.5572% |
| threat | 218 | 0.2258% |
| insult | 5743 | 5.9481% |
| identity_attack | 685 | 0.7095% |
| sexual_explicit | 239 | 0.2475% |

- 文本质量（primary）：char 长度 min/p01/p50/p99/max = 1/14/203/999/1535；word p50/p99 = 35/179；URL 占比 2.83%。
- 捷径探针 AUC vs toxicity：char_length 0.486605、uppercase_ratio 0.503951、exclamation 0.525635、url 0.491938。
- **精确去重（预注册 §2.2 执行 + 读后复核）**：raw 97320；与 train200k normalized exact 匹配移除 **768**（0.7891%，唯一文本 463）；primary 96552；test 内部重复 raw 573 / primary 268；与 dedup val 精确重合 529；读后重算 mask 与预读 mask 一致 = **True**。
- 近重复（MinHash）test 审计**未运行**（时间盒；披露）；无用户/作者 ID → 实体级重叠不可观测。
- top-1% 长度切片：阈值 char_length > 999，行数 596（0.62%），其中 toxicity 正例 24（占正例 0.3%）。

---

## 3. Test 结果（primary analysis n=96552；B=5000，seed 20261220，配对共享重采样）

### 3.1 主比较：candidate seed42 vs 冻结最强经典 base `B_charword_sgd`

| 指标 | base | candidate | Δ [a−b] | 95% CI | MDE80 | SE_Δ | p |
|---|---:|---:|---:|---|---:|---:|---:|
| **toxicity PR-AUC（主指标）** | 0.68245 | 0.69915 | **+0.01670** | [+0.01415, +0.01916] | 0.00356 | 0.00127 | 0 |
| toxicity F1@frozen thr | 0.62384 | 0.63683 | **+0.01298** | [+0.00820, +0.01778] | 0.00683 | 0.00244 | 0 |
| toxicity ROC-AUC | 0.93560 | 0.94240 | **+0.00680** | [+0.00587, +0.00776] | 0.00134 | 0.00048 | 0 |
| 4-task macro PR-AUC（护栏） | 0.53076 | 0.55787 | **+0.02712** | [+0.02158, +0.03217] | 0.00759 | 0.00271 | 0 |
| 4-task macro-F1（护栏） | 0.53318 | 0.54654 | **+0.01336** | [+0.00564, +0.02090] | 0.01083 | 0.00387 | 0.0004 |
| 4-task micro-F1 | 0.60882 | 0.62291 | **+0.01409** | [+0.01002, +0.01832] | 0.00590 | 0.00211 | 0 |
| 4-task macro ROC-AUC | 0.95527 | 0.96257 | **+0.00731** | [+0.00576, +0.00899] | 0.00228 | 0.00082 | 0 |
| 4-task exact-match | 0.92303 | 0.92417 | **+0.00114** | [+0.00024, +0.00205] | 0.00127 | 0.00046 | 0.0108 |
| 4-task hamming accuracy | 0.97054 | 0.97069 | **+0.00016** | [-0.00017, +0.00049] | 0.00048 | 0.00017 | 0.368 |

### 3.2 per-task（candidate seed42 vs base）

| 任务 | base AP | cand AP | ΔAP | 95% CI | MDE80 | base F1 | cand F1 | ΔF1 | 95% CI | ΔAUC | 阈值 base→cand |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---|
| toxicity | 0.68245 | 0.69915 | **+0.01670** | [+0.01415, +0.01916] | 0.00356 | 0.62384 | 0.63683 | +0.01298 | [+0.00820, +0.01778] | +0.00680 [+0.0059, +0.0078] | 0.25→0.30 |
| insult | 0.69449 | 0.71058 | **+0.01609** | [+0.01322, +0.01890] | 0.00406 | 0.63627 | 0.64848 | +0.01220 | [+0.00599, +0.01845] | +0.00595 [+0.0049, +0.0070] | 0.25→0.25 |
| obscene | 0.44992 | 0.51097 | **+0.06104** | [+0.04354, +0.07776] | 0.02450 | 0.49844 | 0.52037 | +0.02193 | [-0.00294, +0.04583] | +0.01046 [+0.0062, +0.0154] | 0.05→0.30 |
| identity_attack | 0.29616 | 0.31079 | **+0.01463** | [+0.00382, +0.02486] | 0.01499 | 0.37417 | 0.38050 | +0.00633 | [-0.00918, +0.02247] | +0.00602 [+0.0025, +0.0097] | 0.10→0.15 |

### 3.3 全部同批比较（Δtoxicity PR-AUC 为主列；4-task 为 macro-F1 fast / 全指标）

| 对比 | Δtox-AP | 95% CI | MDE80 | Δ4-task macro-F1 | 95% CI |
|---|---:|---|---:|---:|---|
| **candidate seed42 − base（主）** | +0.01670 | [+0.01415, +0.01916] | 0.00356 | +0.01336 | [+0.00564, +0.02090] |
| candidate seed43 − base | +0.01655 | [+0.01400, +0.01901] | 0.00355 | +0.01468 | [+0.00700, +0.02231] |
| candidate seed44 − base | +0.01650 | [+0.01395, +0.01896] | 0.00356 | +0.01306 | [+0.00578, +0.02018] |
| C4 lexical control − base | +0.00349 | [+0.00216, +0.00485] | 0.00195 | -0.00472 | [-0.01226, +0.00305] |
| **P3(b) semantic − lexical（C4）** | +0.01321 | [+0.01068, +0.01571] | 0.00361 | +0.01808 | [+0.00934, +0.02687] |
| placebo seed42 − base | -0.00084 | [-0.00140, -0.00029] | 0.00079 | -0.00549 | [-0.01134, +0.00030] |
| placebo seed43 − base | -0.00109 | [-0.00162, -0.00055] | 0.00076 | -0.00514 | [-0.01202, +0.00148] |
| placebo seed44 − base | -0.00082 | [-0.00132, -0.00033] | 0.00070 | -0.00235 | [-0.00686, +0.00221] |
| B_emb(32M primary) − base | -0.13189 | [-0.13973, -0.12400] | 0.01109 | -0.09239 | [-0.10422, -0.08012] |
| candidate − B_emb(32M) | +0.14859 | [+0.14068, +0.15656] | 0.01124 | +0.10575 | [+0.09358, +0.11759] |
| B_emb(8M sensitivity) − base | -0.20143 | [-0.21047, -0.19236] | 0.01282 | n/a | n/a |

### 3.4 点估计（primary analysis，冻结阈值）

| 模型 | tox PR-AUC | 4-task macro AP | macro-F1 | micro-F1 | macro ROC-AUC | exact | hamming | tox Recall@1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base B_charword_sgd | 0.68245 | 0.53076 | 0.53318 | 0.60882 | 0.95527 | 0.92303 | 0.97054 | 0.1211 |
| candidate seed42 | 0.69915 | 0.55787 | 0.54654 | 0.62291 | 0.96257 | 0.92417 | 0.97069 | 0.1222 |
| candidate seed43 | 0.69900 | 0.55736 | 0.54786 | 0.62169 | 0.96243 | 0.92496 | 0.97169 | 0.1223 |
| candidate seed44 | 0.69895 | 0.55788 | 0.54624 | 0.62206 | 0.96251 | 0.92382 | 0.97054 | 0.1223 |
| C4 lexical control | 0.68594 | 0.52660 | 0.52846 | 0.61311 | 0.95513 | 0.92224 | 0.97015 | 0.1219 |
| B_emb 32M primary | 0.55056 | 0.41191 | 0.44079 | 0.51221 | 0.92450 | 0.90277 | 0.96189 | 0.1139 |
| B_emb 8M sensitivity | 0.48102 | 0.34439 | 0.37596 | 0.45735 | 0.90364 | 0.89461 | 0.95721 | 0.1077 |
| placebo 42 | 0.68161 | 0.52475 | 0.52769 | 0.60848 | 0.95375 | 0.92093 | 0.96991 | 0.1210 |
| placebo 43 | 0.68137 | 0.52894 | 0.52804 | 0.60890 | 0.95347 | 0.92127 | 0.96997 | 0.1213 |
| placebo 44 | 0.68163 | 0.52562 | 0.53083 | 0.60791 | 0.95414 | 0.91978 | 0.96952 | 0.1211 |

### 3.5 敏感性（descriptive；非主裁决）

- **raw 全 test（去重前 n=97320）**：candidate − base Δtox-AP **+0.01662** [+0.01413, +0.01909]；4-task point macro AP cand 0.55875 vs base 0.53195。
- **剔除 top-1% 长度（n=95956，排除 596）**：point tox AP cand 0.70008 vs base 0.68340；4-task point macro AP cand 0.55882 vs base 0.53173；macro-F1 cand 0.54746 vs base 0.53410。

---

## 4. 门判定（机械）与档位

### 4.1 P1（annex B §5）

| 检查 | 结果 |
|---|---|
| tox_ap_ci_lower_gt_zero | True |
| tox_ap_delta_ge_min_effect | True |
| tox_ap_delta_ge_mde80 | True |
| tox_ap_delta_ge_max_min_effect_mde80 | True |
| guardrail_4task_macro_pr_auc_ci_lower_ge_floor | True |
| guardrail_4task_macro_f1_ci_lower_ge_floor | True |
| **P1 passed** | **True** |

- Δtox-AP = **+0.01670** [+0.01415, +0.01916]；min_effect 0.01；MDE80 0.00356；p 0
- 护栏：4-task macro PR-AUC Δ +0.02712 [+0.02158, +0.03217]；4-task macro-F1 Δ +0.01336 [+0.00564, +0.02090]

### 4.2 P3（机制三对照）

- **P3(a) 消融（去语义 = base）**：Δtox-AP +0.01670 [+0.01415, +0.01916]，CI 下界>0 → **True**
- **P3(b) 同预算词法对照（C4 lexical, 57 列）**：Δ(semantic − lexical) tox AP **+0.01321** [+0.01068, +0.01571]（MDE80 0.00361）；4-task macro-F1 Δ +0.01808；CI 下界>0 → **True**
- **P3(c) placebo（行置换语义块，train seed ps / dedup test seed ps+2000）**：

| seed | Δtox-AP vs base | 95% CI | MDE80 | 显著正? | ≤0? |
|---:|---:|---|---:|---|---|
| 42 | -0.00084 | [-0.00140, -0.00029] | 0.00079 | False | True |
| 43 | -0.00109 | [-0.00162, -0.00055] | 0.00076 | False | True |
| 44 | -0.00082 | [-0.00132, -0.00033] | 0.00070 | False | True |

均值 -0.00092；no_significant_positive=True；all_le_zero=True → **True**；**P3 passed = True**

### 4.3 P4（稳健与合规）

- seeds 42/43/44 Δtox-AP = +0.01670 / +0.01655 / +0.01650；CI 下界 +0.01415 / +0.01400 / +0.01395；3/3 正，均值 +0.01658 → **True**；ledger 1/1 = True；audit zero unresolved = True

### 4.4 P2（第二任务族复现）

- **False** — Curlie was not confirmed (T1=PIVOT; test SKIP; DS-tier Δmacro-F1 +0.00326 below min effect 0.01) and uses a different dataset-specific method hash; IAB News not run. Single task-family confirmation only.

### 4.5 档位与 B_emb 参考线

- **档位**：`Civil single-dataset confirmation significant (P1+P3+P4) — campaign-level: single-point significant, not replicated (idea-level suggestive, V3 §4.5; P2 not met); NOT run-through`
- `strong_run_through_available = False` — strong run-through tier requires P1 + P2 + candidate >= B_emb with same criteria; P2 is not met (single task family). B_emb reference lines (32M primary + 8M sensitivity, Model2Vec static pretrained encoders) are reported same-batch.
- B_emb 参考线（同批，非门）：32M primary vs base Δtox-AP -0.13189 [-0.13973, -0.12400]；candidate − B_emb(32M) Δtox-AP +0.14859 [+0.14068, +0.15656]；candidate_ge_bemb_point_toxicity = True。B_emb 为 Model2Vec 静态预训练编码器（非 transformer；不得当作 transformer 编码器上限）。
- `nested_replication_pending = True` — lexical control feature selection is non-nested (full train OOF MI); per DECISIONS_R4 this lowers/pends any L-tier claim

---

## 5. 强制披露与限制

1. Scope: fit domain = train200k (native train shard 0 stratified sample); annex-civil-v1.1 scope exemption approved in DECISIONS_T2 §2.1 (commit 248a15b, committed before this freeze); full 1.8M train refit not performed; shard 1 not downloaded; Δ may differ at full train.
2. Pre-read label-free test dedup per DECISIONS_T2 §2.2: 768/97,320 rows removed (0.7891%; 463 unique normalized texts) matching train200k; primary analysis n=96,552; raw full-test sensitivity reported.
3. B_emb reference lines evaluated same-batch (real pretrained frozen Model2Vec static encoders; non-transformer token-lookup inference): potion-base-32M primary (val tox AP 0.5628, C=10) and potion-base-8M sensitivity (val tox AP 0.4911, C=1); finalized by C2 (commit 9006975) and embedded in freeze v1_2 (mirrored at results/campaign2/civil_bemb_test_freeze.json, registry_hash 6255ee41…); evaluated same-batch on dedup test with frozen thresholds; does not alter the frozen candidate.
4. B_tfidf_xgb baseline missing (not run by C2); strongest-classic identity limited to the 7 evaluated baselines (已运行家族); risk disclosed.
5. C3 stronger lexical control (resid_C) evaluated on val only (c4_semantic - resid_C +0.00902 [+0.00653,+0.01162]); test batch uses pre-registered C4 lexical control; C3 same-support random not evaluated on test (val-only -0.00093).
6. lexical control feature selection non-nested (full train OOF MI); nested replication pending (lowers/pends any L-tier claim).
7. base_margin mismatch: train OOF from 133,333-row folds vs full 200k base for val/test.
8. placebo seeds: 3 (42,43,44); thresholds frozen from val; train shuffle seed ps, dedup-test shuffle seed ps+2000.
9. identity_attack bias (annex B §6.2): C3 predicates are composition/context-based, not identity-term-only; C3 val subgroup analysis showed FPR increase in sexual-orientation subgroup (descriptive); no subgroup claim on test.
10. severe_toxicity has 0 val positives (excluded from macro); threat/sexual_explicit ~200 val positives are descriptive only; crowd-annotator fraction binarised at 0.5.
11. no user/author ID: entity-level overlap unobservable; row-level bootstrap assumed; near-duplicate MinHash not run on test (exact dedup run pre-read and verified post-read).
12. **freeze 版本链**：v1 `f597d162…` (12:24:32Z) → v1_1 `1312a807…` (12:31:05Z) → **v1_2 `8b7eb17f…` (12:40:31Z, 最终 B_emb 32M+8M 内嵌，协调者 12:40Z 续授权重签)**；全部 supersession 发生在任何 test 标签读取之前（ledger 0）；候选/阈值/范围/对照零改动，详见 §1.1。
13. **harness bugfix（在最终 freeze v1_2 之前完成并随 v1_2 锁定）**：执行器 B_emb 打分自包含（用冻结 encoder+params，避开 C2 `score_parquet` 的 `.npy.tmp` 文件名 bug）；validator 仅校验非 B_emb 指纹 + freeze 内嵌 B_emb 规格；`civil_test_confirm.py` SHA `0919e5c8…` 与 freeze v1_2 `confirm_script_sha256` 一致；候选/阈值/特征/判据零改动；test 标签读取前完成。
14. 说明：freeze v1 由 C4 在 12:24:32Z 签发（早于 v1.1/v1.2 重签），从未用于任何 test 读取；v1_2 文件内 `supersedes` 记录两代（v1、v1_1）的 hash/时间/原因。
15. test labels parsed 1/1 after ledger append; ledger records raw sha + dedup artifact sha + dedup rows N; checkpointed execution; no threshold/feature/criterion changes after freeze.
16. **C3 补充 val 证据（非 test）**：嵌套词法对照（3 折折内选择）nested semantic − nested lexical tox AP +0.0085 [+0.0062, +0.0109]；nested lexical − base +0.0096 [+0.0080, +0.0113]；语义 seeds 43/44 − base +0.0181/+0.0180；同支撑随机 10 draws Δ ∈ [−0.0012, −0.0002]，洗牌 5 draws Δ ∈ [−0.0031, −0.0012]；机制分解（lexicon 31 列 +0.0174，frame 28 列 +0.0007 ns）——**test 批仅评估完整 57 列块，未做 test 上 lexicon/frame 消融**（披露）。
17. **强词法对照（C3 resid_C 59 列）**：val-only 支持性读数 semantic − resid_C tox AP +0.00902 [+0.00653, +0.01162]（`civil_residual_v1_stronglex.json`）；test 批未重跑 resid_C（时间盒）；test 批使用预注册 C4 lexical control。
18. **Curlie 背景（P2 缺失）**：Curlie 发现 val Δmacro-F1 +0.00326（B_char_lr + 语义残差）< 0.01，T1=PIVOT，test SKIP（账本 0/1，预算保留）；与 Civil 非同方法哈希，不构成复现。
19. **外部效度**：英文评论平台 benchmark；结论不外推真实部署或跨任务泛化；train200k 拟合域限制。

---

## 6. 复现与文件

```sh
# 1) 预读 label-free test 去重（仅 text 列）
uv run python -m experiments.campaign2.civil_test_dedup
# 2) 重建/校验 freeze（本次已锁定，勿覆盖）
uv run python -m experiments.campaign2.civil_method_freeze --validate
# 3) dry-run（不解析 test 标签/不写账本/不写结果）
uv run python -m experiments.campaign2.civil_test_confirm --dry-run
# 4) 单次 test 确认（账本先行；>=60min 缓冲后）
uv run python -m experiments.campaign2.civil_test_confirm --execute
# 5) 渲染报告
uv run python -m experiments.campaign2.civil_test_report
```

| 文件 | 内容 |
|---|---|
| `results/campaign2/civil_method_freeze.json` | 冻结 v1_2（候选/基线/对照/去重/B_emb 最终/签署/A5） |
| `results/campaign2/civil_test_dedup.json` | 预读 label-free test 去重 registry |
| `results/campaign2/civil_bemb_test_freeze.json` | freeze 内嵌 B_emb 最终 spec 镜像（registry_hash 一致） |
| `results/campaign2/civil_test_ledger.jsonl` | test 读取账本（civil 1/1） |
| `results/campaign2/civil_test_confirm.json` | 全部 test 比较/门/审计/披露 |
| `experiments/campaign2/civil_test_confirm.py` | 确认执行器（dry-run/execute/checkpoint/ledger） |
| `reports/campaign2/CIVIL_TEST_CONFIRM.md` | 本报告 |

运行时间：fit/execute 内部 `runtime_s` = 935.1s（不含 60min 等待）；环境 Python 3.12.15 / numpy 2.5.5 / pandas 3.1.2 / sklearn 1.10.0 / xgboost 3.4.1。

---

## 7. 附录：账本条目与关键哈希

```json
{
  "baseline_id": "B_charword_sgd",
  "baseline_thresholds_hash": "27ebcbe12f2ce53e6460f57a0e205cd099d6d392c7536f74d3835ff12facc922",
  "bemb_primary_model": "potion-base-32M",
  "bemb_registry_hash": "6255ee41a128bd45847ee4f67cb0560141d50622a9cd4584df7c9a757046d0f7",
  "budget_max": 1,
  "candidate_hash": "6af844aa3023979d634b99781cf8e3cb0e7870b769741d23b7ca6565f903bab1",
  "candidate_thresholds_hash": "8d65e8ed2fcc2204d81bf4fac7071178d692f817aec3300d051714845a721886",
  "dataset": "civil",
  "dataset_name": "civil_comments",
  "evaluator": "experiments/campaign2/civil_test_confirm.py",
  "freeze_hash": "8b7eb17fa2d54673fbfa5de56e98af8903af4c4a2b01296e6af1769e985fb3f3",
  "harness_version": "civil_test_confirm.v1_1",
  "method_hash": "baad2300a456b9c9ac68183ac0f10a140d20fd9d41989dbdc0de85094aa9dae0",
  "read_index": 1,
  "schema": "campaign2.test_ledger.v1",
  "signed_by": "orca助手（协调者）",
  "signed_ts": "2026-12-20T12:40:31+00:00",
  "test_bytes": 20800265,
  "test_dedup_keep_mask_sha256": "8901e758a5b3939561dd74146b032c24bbb1107d20ca73a829b0c07f765b71ad",
  "test_dedup_removed": 768,
  "test_dedup_rows": 96552,
  "test_dedup_rule": "DECISIONS_T2 §2.2 / annex B §1: NFKC + lowercase + collapse whitespace exact match vs train200k; train priority; test rows matching train200k removed unconditionally before hash lock/read; label-free",
  "test_dedup_text_sha256": "ce6bb75fa619f8d60fe71a85966146a6fc610a629d31f0535f5b4482928e3a49",
  "test_file_raw": "test-00000-of-00001.parquet",
  "test_rows_raw": 97320,
  "test_sha256": "410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08",
  "timestamp_utc": "2026-12-20T13:41:12+00:00"
}
```

