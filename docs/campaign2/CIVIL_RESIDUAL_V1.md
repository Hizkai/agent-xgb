# CIVIL_RESIDUAL_V1 — Phase 2 Round 4：Civil Comments 残差阶段候选 v1 + 三对照

> 作者：C4（Modeling/Harness）· 2026-12-20 · 分支 `Hizkai/agent-xgb` · 未 push
> 依据：`docs/campaign2/annex_civil_comments.md`（annex B：主指标 toxicity PR-AUC / 主任务集 / P1–P4 / §6 披露）、`docs/campaign2/CIVIL_BASELINES.md`（C2 基线冻结）、`docs/campaign2/CIVIL_OOF.md` + `results/campaign2/civil_oof.json`（C2' 3 折 OOF）、`docs/campaign2/CIVIL_SEMANTIC_V1.md` + `experiments/campaign2/civil_semantic.py`（C3' 语义谓词 v1）、`docs/campaign2/CURLIE_HARNESS.md` / `CURLIE_RESIDUAL_V1.md`（C4 harness 接口与三对照结构）、`docs/campaign2/DECISIONS_R4.md`（T1=PIVOT、Civil 判据与口径）
> 代码：`experiments/campaign2/civil_residual_exp.py`（主实验）、`experiments/campaign2/civil_semantic_fallback.py`（C3 模块未落盘前的 C4 备用谓词，**未用于最终候选**）、`experiments/campaign2/civil_residual_stronglex.py`（强词法对照补充核验）
> 结果：`results/campaign2/civil_residual_v1.json`（主结果）、`results/campaign2/civil_residual_v1_stronglex.json`（强词法对照补充）、`results/campaign2/civil_baseline_freeze.json`（C2 冻结，只读引用）
> 状态：**发现期（train200k → dedup val 96,538）；test 未下载、未读取；未创建 Civil freeze/账本**
> 复用：C2 冻结 `B_charword_sgd` 身份/阈值/val 概率缓存；C2' 3 折 train OOF；C3' `civil-semantic-v1`（59 列 a-priori 谓词）；C4 `curlie_harness.ResidualStage` / `RuleLayer` / `SelectionCounter` 与 `agentxgb.evaluation` multi-label v2 配对 bootstrap。

---

## 0. 结论速览（发现期 val；非确认结论）

候选 **v1** = C2 冻结最强经典基线 `B_charword_sgd` + 语义残差层（`base_margin = logit(base_oof)`，XGB 只在 C3' 的 57 个 a-priori 语义列上拟合 4 主任务残差）。主对照 = 冻结经典基线；三对照 = P3(a) 消融（去语义 = base）、P3(b) 同预算词法对照、P3(c) 行置换 placebo。val（96,538 行）结果：

| 量 | 值 |
|---|---|
| **candidate − base Δtoxicity PR-AUC（主指标）** | **+0.01785**，95% CI **[+0.01544, +0.02032]**，SE=0.001256，MDE80=**0.00352**，p<1e-4（B=2000，配对共享重采样，seed 20261220） |
| 主指标点估计 | base **0.69111** → candidate **0.70896**（相对 +2.58%） |
| Δ4-task macro PR-AUC（辅 + 护栏） | **+0.02575** [+0.02021, +0.03126]，MDE80=0.00806 |
| Δ4-task macro-F1 @val 阈值（护栏） | **+0.01362** [+0.00590, +0.02122]，MDE80=0.01087 |
| Δ4-task micro-F1 | +0.01186 [+0.00772, +0.01586]（**同向正**，无 Curlie 式 trade-off） |
| Δ4-task macro ROC-AUC | +0.00746 [+0.00591, +0.00910] |
| exact-match / hamming | +0.00055 [−0.00034, +0.00140] / −0.00010 [−0.00043, +0.00022]（均 ns） |
| **P3(a) 消融 / P1-val 诊断（candidate vs base）** | Δtox-AP CI 下界>0 ∧ Δ=0.01785 ≥ max(0.01, MDE80 0.00352) ∧ 双护栏 CI 下界 ≥ −0.01 → **P1-val True**；发现期 acceptance **True** |
| **P3(b) 同预算词法对照（C4：word 单字 + char 2-gram，57 列 MI 选）** | semantic − lexical Δtox-AP **+0.01354 [+0.01099, +0.01602]**（CI 下界>0）；Δ4-task macro AP +0.02805 [+0.02106, +0.03501]；macro-F1 +0.00965 [+0.00117, +0.01856]；lexical − base 仅 +0.00431 [+0.00294, +0.00564]（4-task macro AP −0.00230 [−0.00675, +0.00202]） |
| **P3(b) 强词法对照（C3 resid_C：word 1–2g + char_wb 3–5g，59 列挖掘）** | C4 引擎复核（§4.2，`civil_residual_v1_stronglex.json`）：c4_semantic − c3_resid_C Δtox-AP **+0.00902 [+0.00653, +0.01162]**（Δ4-task macro AP **+0.01730 [+0.01053, +0.02407]**，macro-F1 +0.00887 [+0.00083, +0.01724]）；c3_resid_C − base Δtox-AP +0.00883 [+0.00702, +0.01064]（C3 报告：resid_A − resid_C +0.0092 [+0.0068, +0.0119]，一致） |
| **P3(c) placebo（行置换语义块）** | seeds 42/43/44 Δtox-AP **−0.00059 / −0.00094 / −0.00068**（CI 上界均 <0），均值 **−0.00074**；`n_positive=0`、`all_le_zero=True`、`no_significant_positive=True` |
| **P4 多 seed** | seeds {42,43,44} Δtox-AP **+0.01785 / +0.01787 / +0.01787**（3/3 正，均值 +0.01786）→ **P4-val 通过** |
| 规则层 | 2 个 train support<30 的稀有谓词：`thr_will_harm_you`（support 25、precision 0.44、lift 5.66 → **拒绝** low_precision）、`ctx_blockquote_attack`（support 6、方向 −1 → 不进 bias 规则）；accepted 0 → 候选与纯语义残差相同 |
| per-task AP（Δ，95% CI） | toxicity **+0.01785 [+0.01544, +0.02032]**；insult **+0.01678 [+0.01406, +0.01969]**；obscene **+0.04286 [+0.02500, +0.06090]**；identity_attack **+0.02551 [+0.01513, +0.03585]**（4/4 CI 下界 >0） |

**判断（诚实版）**：

1. **候选 v1 在发现期 val 上相对冻结最强经典基线有超过预注册最小有意义效应 0.01 的正增量**（Δtox-AP +0.01785，CI 下界 +0.01544，≈5.1×MDE80；4-task macro AP +0.02575；macro-F1 +0.01362；micro-F1 同向正、无 trade-off）。按 annex B §5 的 P1 判据套在 val 上（P1-val 诊断）**机械通过**；但这**不是确认、不是「跑通」**——val 同时用于阈值选择与多次比较，存在选择乐观（§8.4），最终只能由冻结后 pristine test 一次读取裁决（T2' GO/SKIP 由 C1 于 ~20:30 决定）。
2. **机制信号强于 Curlie**：C4 同预算词法对照（57 列 word+char2 残差特征）只拿到 +0.00431 的 Δtox-AP，语义块 − 词法对照 = **+0.01354 [+0.01099, +0.01602]**（CI 下界 > 最小意义效应）；即增量不是「再加 57 个词法残差特征的通用收益」。**保守读法**：C3 的更强词法对照（word 1–2g + char_wb 3–5g，top-59 残差增益挖掘）拿到 +0.00883，C4 语义块 − 该对照 = **+0.00902 [+0.00653, +0.01162]**（4-task macro AP +0.01730；CI 下界 >0，但 Δtox 点估计低于 0.01）——机制结论应同时引用这个更强的对照（§4.2）。
3. **placebo 严格 ≤ 0**：3 个行置换语义块 seed 的 Δtox-AP 全为负且 CI 上界 <0（均值 −0.00074），强于 Curlie v0（seed42 曾 +0.0002）。残差层不是靠噪声/阈值抖动获得增量。
4. **增益覆盖 4/4 主任务**，最大在 obscene（ΔAP +0.0429）与 identity_attack（+0.0255）；macro-F1 的 per-task CI 在 insult/obscene 含 0（小正、CI 宽），toxicity (+0.0131) 与 identity_attack (+0.0172) 的 F1 CI 下界 >0。
5. **规则层贡献为零**：2 个稀有谓词被审计规则拒绝/排除（符合 annex §5「support<30 只进规则层」）；本轮候选实际 = 语义残差层。
6. **身份词偏差披露（annex B §6.2）**：C3 的 identity_attack 正向谓词是「身份词 ∧ 攻击/去人化/泛化」组合与明确攻击词表（身份词提及列单独不作为正向证据）；C3 子群分析显示性取向子群在 val 阈值下误报上升（0.177→0.233）、漏报下降（0.505→0.387）；本报告只出聚合，讨论见 §8.4。
7. **test 未读**；Civil test 未下载；无 freeze、无账本条目。下一步（§9）由 C1 的 T2' 决定是否进入确认（freeze+A5+≥60min 缓冲+test 单次读取）。

---

## 1. 基线与 train OOF / base_margin 披露

### 1.1 base = C2 冻结最强经典基线 `B_charword_sgd`

- 身份（C2 `CIVIL_BASELINES.md` §3 / `results/campaign2/civil_baseline_freeze.json`）：`char_wb(3,5)` + `word(1,2)` TF-IDF 各 ≤50k 维、min_df=3、sublinear_tf、L2、`strip_accents="unicode"`；7 个 per-target `SGDClassifier(loss='log_loss', penalty='l2', alpha=3e-6, max_iter=50, tol=1e-4, random_state=42)`；train200k 拟合，阈值在 dedup val 选定。
- 冻结 7 目标阈值：`[0.25, 0.05, 0.05, 0.05, 0.25, 0.10, 0.05]`（`LABELS` 顺序），全向量 hash `bc62980a130869eb6fcffa4e44309aa5d19f66b88c4a723098d626cdcf1a1788`；主任务 4 阈值（`PRIMARY = toxicity, insult, obscene, identity_attack`）= **`[0.25, 0.25, 0.05, 0.10]`**，4 维向量 hash `27ebcbe12f2ce53e6460f57a0e205cd099d6d392c7536f74d3835ff12facc922`（本实验 `thresholds_hash_primary`）。
- val 概率缓存：`.cache/campaign2/civil_comments/val_prob_charword_sgd.npy`（96,538×7；sha256 `0b5945bb3c57d1cc83e7a2ebeca9ea58c6c29329473313ec7813e5876376bc70`），按 `LABELS` 顺序；主任务列索引 `[0,4,2,5]`。
- **重放核验**：本脚本用 `agentxgb.evaluation.evaluate_multilabel` 复算 val 指标与 C2 JSON **逐位一致**：toxicity AP **0.691110**、4-task macro AP **0.541975**、4-task macro-F1 **0.533464**、macro ROC-AUC **0.954704**（`base.checks_vs_c2` 全 True）；`select_thresholds_multilabel(y, p)` 复算阈值 = 冻结向量 `[0.25, 0.25, 0.05, 0.10]`。
- 未重训 base、未在 train 上使用 in-sample 预测；未读 test。

### 1.2 train OOF（base_margin 来源）

- **采用 C2' 官方 3 折 OOF**（`results/campaign2/civil_oof.json`，`docs/campaign2/CIVIL_OOF.md`）：
  - 文件 `.cache/campaign2/civil_comments/train200k_oof_prob_charword_sgd.npy`（200,000×7 float32，sha256 `1f4104ac3acc29db5e9706141357b7d6c23fc9150fd0f36b87d756cc31a85732`）；行键 `train200k_rowkey.npy`（恒等 0..199,999，脚本仍按 rowkey 对齐）；`train200k_y_primary.npy` 与 `train200k.parquet` 标签逐位一致。
  - 配方：`StratifiedKFold(3, shuffle, random_state=42)` 按 toxicity；**每折在 133,333 行上重新拟合词表/IDF/7 个 SGD 头**（与 `B_charword_sgd` 完全同配方），留出 66,667 行打分；全 train200k 覆盖率 1；val 全量重放与缓存概率 `max|diff| = 0.0`（`unequal_elements=0`）。
  - **OOF AP（train200k，4 主任务）**：toxicity **0.67104**、insult **0.68609**、obscene **0.45036**、identity_attack **0.29077**；对照 val base AP（0.69111 / 0.70212 / 0.47614 / 0.29853）——OOF base 更弱（133k/折 vs 全量 200k），符合预期。
- **备选 OOF（未用于最终候选，仅披露）**：C4 在 C2' 产物落盘前跑过 `B_charword_sgd` 配方的 2 折 OOF（100k/折，仅 4 主任务，120 s；OOF AP 0.65798 / 0.67409 / 0.43453 / 0.28775，缓存 `.cache/campaign2/civil_residual_v1/train200k_oof_prob_charword_sgd_4primary_2fold.npy`）；C3' 亦在 19:37 生成过 3 折备用 OOF（`c3_train_oof3f_prob_primary5.npy`，AP 与 C2' 官方 3 折一致）。最终 fit 运行时 C2' 官方产物已在盘（19:42），**脚本优先使用 C2' 3 折**，未混用来源。
- **base_margin**：train 侧 = `logit(clip(p_oof, 1e-6, 1−1e-6))`（133k/折 base 的 OOF 概率）；val 侧 = `logit(C2 全量 200k base val 概率)`。**规模失配披露**：残差树在 train 看到的是 133k/折 base 的 margin（略弱、校准不同），val 评估时的 base 是全量 200k base；残差可能部分学习补偿弱 base 的校准差（与 Curlie v0 同类但轻得多：133k vs 200k，而非 75k vs 566k）。本轮未做「统一 base 规模」敏感性（§9 待办）。

---

## 2. 语义块：C3' `civil-semantic-v1`（≤60 列，全 a-priori）

- **来源**：`experiments/campaign2/civil_semantic.py`（C3'；`VERSION="civil-semantic-v1"`；模块 sha256 `17d12952f12e0024a20c11c49d04376a0af4cbba5bcf55fa385aa7f9e38c3a69`；`docs/campaign2/CIVIL_SEMANTIC_V1.md`）。59 个语义谓词，**全部 a-priori**（写于任何 Civil 文本/标签统计之前；provenance 全 `a_priori`；无按标签选择/剪枝）：31 列 `lexicon`（概念级词表聚合 + 4 个计数/密度）+ 28 列 `frame`（句式/组合/上下文：`you are <insult>`、`I will <harm> you`、身份词 ∧ 攻击同句、否定/引号/转述/反仇恨/礼貌/元讨论、"not all X" 等）；列值为二值命中或 `log1p(count)`（7 个 aggregate 型）。
- **C4 的适配（`build_semantic_block`）**：
  - **目标归属**：C3 谓词的 `targets` 是多标签字典（如 `{"insult": +1, "toxicity": +1}`）；C4 仅用于元数据/稀有路由，按「更具体优先」`identity_attack > obscene > insult > toxicity` 归属单一主任务。59 列全部有主任务归属（无被排除的非主任务列）：taxicity 7 / insult 18 / obscene 6 / identity_attack 26。
  - **稀有路由（annex §5 同构：「support < 30 的稀有精确标签只进规则层，不进树特征」）**：在 train200k 上计算每个谓词命中支撑，**<30 的 2 列**剔除出语义树块：
    - `thr_will_harm_you`（target threat+toxicity；train support **25**；方向 +1）→ 规则层审计；
    - `ctx_blockquote_attack`（target 全 −1；train support **6**；方向 −1）→ 方向为负，不进 bias 规则。
  - **语义树块 = 57 列**（≤60 预算；lexicon 31 + frame 26；kind：lexicon 25 / frame 16 / aggregate 7 / composition 9；train 最小支撑 73），列名与顺序 = C3 `SEMANTIC_COLUMNS` 去掉 2 个稀有列；`block_columns_sha256 = 4e2b98a18e6c07303c3bd097d3e6746ae44f40ed281c041c1d2629b5ef1ee161`。**无任何按标签的选择/挖掘/交互**（因 ≤60，identity 全量使用；脚本的 >60 压缩分支未触发）；无 `interaction_pairs`；无 monotone constraint（C3 报告指出边际数据未证实上下文类负方向，本轮亦未加）。
  - 与 C3 的 `resid_A` 的细微差异：C3 的 `resid_A` 使用全部 **59** 列（未剔除 2 个稀有列）；C4 按 annex 稀有路由用 57 列，因此两者数字差 ~0.0003（C3：Δtox-AP +0.0181 [+0.0156, +0.0205]；C4：+0.01785 [+0.01544, +0.02032]）——同向、几乎一致，差异来源已定位。
- provenance 四分类与门（身份词偏差）由 C3 设计承担：6 个身份词表列只表示「提及」，identity_attack 的正向谓词是组合/句式/明确攻击词（不把身份词本身当攻击；annex B §6.2）。
- 特征提取：`semantic_features(texts, n_jobs=8)` 在 train200k + val 上共 **115.72 s**（8 进程分块，确定性行序）。

---

## 3. 残差阶段（`ResidualStage`，4 主任务 OvR XGB）

- 固定配置（`results/campaign2/civil_residual_v1.json` `residual_config`）：`n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5.0, reg_lambda=1.0, tree_method="hist", n_jobs=8, seed=42`（+43/+44 多 seed 稳健性）；`max_semantic_cols=60`、`interaction_pairs=[]`。
- 拟合：4 个独立 OvR `XGBClassifier`；`fit(X_semantic_train, y_j, base_margin=logit(base_oof)[:, j])`；预测 `predict(output_margin=True, base_margin=logit(base_val)[:, j])` → 最终 logit = base + 残差树输出；`ResidualStage.audit()` 确认 `semantic_only=True`、无 base 特征拼接、`feature_budget.fits=True`、`n_semantic_cols=57`。
- 阈值政策：逐任务 val F1 最大网格 {0.05..0.95, step 0.05}，并列取最小（`select_thresholds_multilabel`）；base 用 C2 冻结阈值。
- 候选阈值（val 选定，seed42）：**`[0.30, 0.25, 0.30, 0.15]`**（toxicity, insult, obscene, identity_attack；hash `8d65e8ed…`）；base `[0.25, 0.25, 0.05, 0.10]`。
- 拟合/预测耗时：seed42 **12.65 s**（seed43 13.09 s / seed44 14.10 s）。
- 点估计（val，seed42）：toxicity AP **0.708960**（F1@0.30 0.639555，AUC 0.943835）；4-task macro AP **0.567724**、macro-F1 **0.547085**、micro-F1 **0.624112**、macro ROC-AUC **0.962159**、exact-match 0.924993、hamming 0.971087。

---

## 4. 同预算词法对照（P3(b)）

### 4.1 C4 词法对照（主对照；`lexical_control`）

- 目的：检验「语义块是否只是额外词法特征的通用残差收益」。预算对齐：**57 列**（= C4 语义树块列数），同一 `ResidualStage` 配置、同一 `base_margin`、同一阈值政策/评估器。
- 特征族（train200k 拟合词表，val 不参与选择）：
  - `CountVectorizer(analyzer="word", token_pattern="[a-z0-9]+", binary=True, min_df=20, max_features=2000)` → 词 unigram；
  - `CountVectorizer(analyzer="char", ngram_range=(2,2), binary=True, min_df=20, max_features=1000)` → char bigram；
  - 合并 ~3k 候选二元特征；**按 4 主任务的 train OOF 残差分箱（r = y − p_base_oof，分箱点 [−0.5, 0.0, 0.5] → 4 档）互信息（MI），每任务轮转取 top，选 57 列**（只用 train200k 标签 + train OOF 残差；**未看 val**；选择非嵌套——见 §8.4 披露）。
  - 构建耗时 36 s；拟合 4.52 s；阈值 `[0.25, 0.25, 0.15, 0.15]`（hash `384fbbb7…`）。
- 结果：lexical val toxicity AP **0.695421**、4-task macro AP **0.539672**、macro-F1 **0.537431**、micro-F1 **0.618755**、macro AUC 0.954306。

| 比较（B=2000，seed 20261220） | Δtoxicity PR-AUC | 95% CI | MDE80 | Δ4-task macro AP | Δ4-task macro-F1 |
|---|---:|---|---:|---:|---:|
| lexical_control − base | +0.00431 | [+0.00294, +0.00564] | 0.00195 | −0.00230 [−0.00675, +0.00202] | +0.00397 [−0.00406, +0.01148] |
| **semantic_residual − lexical_control（P3b）** | **+0.01354** | **[+0.01099, +0.01602]** | 0.00360 | **+0.02805 [+0.02106, +0.03501]** | **+0.00965 [+0.00117, +0.01856]** |

- P3(b) 其它指标（semantic − lexical）：4-task macro AUC +0.00785 [+0.00605, +0.00975]；micro-F1 +0.00536 [+0.00136, +0.00945]；exact +0.00149 [+0.00062, +0.00237]；hamming +0.00016 [−0.00017, +0.00048]；tox F1 +0.00831 [+0.00353, +0.01296]；tox AUC +0.00594 [+0.00502, +0.00687]。
- 读法：C4 词法对照只拿到 base 之上的 +0.0043（且在 4-task macro AP 上为负），语义块显著优于它（Δ +0.0135，CI 下界 >0 且 >0.01）——说明语义块的增量不是「57 个词法残差特征」的通用收益，尤其 4-task macro AP 差距 +0.0281。

### 4.2 强词法对照补充（C3 `resid_C_lexical`，独立实现）与 C4 复核

- C3 的 `resid_C_lexical`（`experiments/campaign2/civil_semantic_exp.py`）是**更强的同预算词法对照**：候选空间 = word 1–2 gram（df≥30）+ char_wb 3–5 gram（df≥100）共 99,951 个二元特征，按 train OOF 残差增益 top-59 挖掘（`docs/campaign2/CIVIL_SEMANTIC_V1.md`；该对照选择偏置在其自身有利方向）。
- C3 报告数字：resid_C − base Δtox-AP **+0.0088 [+0.0070, +0.0106]**；**resid_A − resid_C Δtox-AP +0.0092 [+0.0068, +0.0119]**、Δ4-task macro AP +0.0172 [+0.0107, +0.0241]、macro-F1 +0.0080 [+0.0003, +0.0161]（CI 下界 >0；Δtox 点估计 <0.01）。
- **C4 独立复核**（`results/campaign2/civil_residual_v1_stronglex.json`；脚本 `experiments/campaign2/civil_residual_stronglex.py`；同一 `agentxgb.evaluation` 配对 bootstrap 引擎，B=2000、seed 20261220，读 C3 缓存 val 概率 `c3_semantic_v1_val_prob_resid_C.npy[:4]` 与 C3 JSON 阈值）：把本候选（57 列、无 rare）与 C3 的 resid_C（59 列）直接配对比较，结果见下表：

| 比较（C4 引擎复核） | Δtoxicity PR-AUC | 95% CI | Δ4-task macro AP | Δ4-task macro-F1 |
|---|---:|---|---:|---:|
| c4_semantic − c3_resid_C（59 列强词法） | +0.00902 | [+0.00653, +0.01162] | +0.01730 [+0.01053, +0.02407] | +0.00887 [+0.00083, +0.01724] |
| c3_resid_C − base | +0.00883 | [+0.00702, +0.01064] | +0.00845 [+0.00386, +0.01261] | +0.00475 [−0.00184, +0.01120] |

> 上表 `c4_semantic − c3_resid_C` 数值由 `stronglex_supplement` 复核脚本给出（与 C3 报告的 `resid_A − resid_C = +0.0092 [+0.0068, +0.0119]` 高度一致；差 ~0.0002 来自候选 57 vs 59 列与实现细节）。**保守结论**：在更强的同预算词法对照下，语义块的机制优势为 Δtox-AP **+0.00902**（CI 下界 +0.00653 >0，点估计略低于 0.01）、Δ4-task macro AP +0.01730（CI 下界 +0.01053 >0）、macro-F1 +0.00887 [+0.00083, +0.01724]——P3(b) 硬门（CI 下界 >0）在两种词法对照下均**通过**，但优势量级应以强对照的 +0.0090 为保守口径，不应引用弱对照的 +0.0135。附带描述：c4_semantic 相对 c3_resid_C 的 exact-match −0.00156 [−0.00240, −0.00065] 略负（两模型阈值向量不同 [0.30,0.25,0.30,0.15] vs [0.30,0.25,0.20,0.10]，且 C3 用 59 列而 C4 用 57 列），非 Civil 护栏指标。

---

## 5. Placebo（P3(c)，行置换语义块）

- 定义：对语义块的 train 与 val **各自按行独立置换**（破坏语义特征与标签/base_margin 的对应，保留列边缘分布/结构），同一 `ResidualStage` 配置重新拟合（seed 42），阈值在 val 上按同一政策选。

| placebo seed | val tox AP | Δtox-AP vs base | 95% CI | MDE80 | Δ4-task macro-F1 | 显著正? |
|---|---:|---:|---|---:|---:|---|
| 42 | 0.69052 | **−0.00059** | [−0.00114, −0.00005] | 0.00078 | −0.00303 [−0.00830, +0.00207] | 否 |
| 43 | 0.69017 | **−0.00094** | [−0.00147, −0.00040] | 0.00076 | +0.00025 [−0.00618, +0.00617] | 否 |
| 44 | 0.69043 | **−0.00068** | [−0.00117, −0.00020] | 0.00067 | −0.00188 [−0.00654, +0.00293] | 否 |

- 均值 **−0.00074**；`n_positive=0`、`no_significant_positive=True`、**`all_le_zero=True`**（3/3 严格 ≤0 且 CI 上界 <0）。语义块的 +0.0179 不可能由任意随机列复现；placebo 方向略负（随机列在有限样本上轻微干扰基线的排序）。
- C3 另有同支撑随机词对照（`placebo_samesupport − base = −0.0009 [−0.0015, −0.0004]`）与行置换对照（−0.0028 [−0.0038, −0.0017]）；C4 本轮按任务只做行置换 3 seeds（同支撑随机对照留作待办，§9）。

---

## 6. 规则层（稀有精确谓词，support<30）

- 依据 annex §5 同构：train support < 30 的稀有精确谓词只进规则层（不进树特征）。C3 59 谓词在 train200k 上：**2 列** support<30：
  - `thr_will_harm_you`（target threat+toxicity；support **25**；方向 +1）：构造 `RuleSpec(mode="bias", class_index=toxicity 主任务索引 0, direction=+1, min_support=1, max_support_exclusive=30, min_precision=0.5, min_lift=2.0)` → 审计：support 25、positives 11、precision **0.44**、base rate 0.0777、lift 5.66 → **拒绝**（`low_precision`）；自动 Δ=+2.232 未生效。
  - `ctx_blockquote_attack`（target 全 −1；support **6**）：方向为负，不进 bias 规则（`negative_direction_rare_excluded`）。
- 结果：`n_rules=1, n_accepted=0`，`rule_layer_hash = 66d5bbe26c78d86563e70c8473be80813af87a8ee9a2a7c553335ed55f8aea1b`；候选 = 语义残差，**规则层增量 = 0（无 accepted 规则，未单独 bootstrap）**。稀有精确谓词在 Civil 上的覆盖/精度仍不足以进入候选（与 Curlie v0 结论一致）。

---

## 7. 评估与门（发现期 val；B=2000，seed 20261220，共享重采样，行=评论）

评估协议：`agentxgb.evaluation.paired_delta_multilabel`（C4 R2 多标签 v2，加权精确 AP/AUC + 阈值指标；`MULTILABEL_METRICS = macro_f1, micro_f1, mAP, macro_auc, exact_match, hamming_accuracy`）：毒性主指标 = 1 列矩阵（`labels=["toxicity"]`）上的 `mAP`（= AP）；4-task = 4 列 `PRIMARY` 矩阵上的 `mAP`（macro PR-AUC）与 `macro_f1`（逐任务阈值）；每模型保留自己的 val 选定/冻结阈值；主指标 Δ 与 4-task Δ 使用同一 bootstrap 引擎/种子（各调用内配对共享重采样）；per-task AP 逐任务 1 列配对 bootstrap；CI = percentile 95%，SE_Δ=std(ddof=1)，MDE80=2.8·SE_Δ，p = 2·min(P(Δ*≤0), P(Δ*≥0))。

### 7.1 主指标与护栏（candidate v1 vs base `B_charword_sgd`，B=2000）

| 指标 | base | candidate | Δ | 95% CI | MDE80 | p |
|---|---:|---:|---:|---|---:|---:|
| **toxicity PR-AUC（主）** | 0.69111 | **0.70896** | **+0.01785** | **[+0.01544, +0.02032]** | 0.00352 | <1e-4 |
| 4-task macro PR-AUC（辅/护栏） | 0.54198 | 0.56772 | **+0.02575** | [+0.02021, +0.03126] | 0.00806 | <1e-4 |
| 4-task macro-F1（护栏） | 0.53346 | 0.54709 | **+0.01362** | [+0.00590, +0.02122] | 0.01087 | <1e-4 |
| 4-task micro-F1 | 0.61225 | 0.62411 | +0.01186 | [+0.00772, +0.01586] | 0.00587 | <1e-4 |
| 4-task macro ROC-AUC | 0.95470 | 0.96216 | +0.00746 | [+0.00591, +0.00910] | 0.00229 | <1e-4 |
| 4-task exact-match | 0.92444 | 0.92499 | +0.00055 | [−0.00034, +0.00140] | 0.00124 | 0.217 |
| 4-task hamming | 0.97119 | 0.97109 | −0.00010 | [−0.00043, +0.00022] | 0.00047 | 0.556 |

### 7.2 全部对比（B=2000）

| 对比 | Δtoxicity PR-AUC | 95% CI | Δ4-task macro AP | 95% CI | Δ4-task macro-F1 | 95% CI |
|---|---:|---|---:|---|---:|---|
| candidate − base（主） | +0.01785 | [+0.01544, +0.02032] | +0.02575 | [+0.02021, +0.03126] | +0.01362 | [+0.00590, +0.02122] |
| lexical_control − base | +0.00431 | [+0.00294, +0.00564] | −0.00230 | [−0.00675, +0.00202] | +0.00397 | [−0.00406, +0.01148] |
| **P3b semantic − lexical（C4）** | **+0.01354** | **[+0.01099, +0.01602]** | **+0.02805** | **[+0.02106, +0.03501]** | **+0.00965** | **[+0.00117, +0.01856]** |
| P3b semantic − resid_C（C3 强词法，§4.2 复核） | +0.00902 | [+0.00653, +0.01162] | +0.01730 | [+0.01053, +0.02407] | +0.00887 | [+0.00083, +0.01724] |
| placebo seed42 − base | −0.00059 | [−0.00114, −0.00005] | n/a（仅 fast macro-F1） | — | −0.00303 | [−0.00830, +0.00207] |
| placebo seed43 − base | −0.00094 | [−0.00147, −0.00040] | n/a | — | +0.00025 | [−0.00618, +0.00617] |
| placebo seed44 − base | −0.00068 | [−0.00117, −0.00020] | n/a | — | −0.00188 | [−0.00654, +0.00293] |
| candidate seed43 − base | +0.01787 | [+0.01542, +0.02027] | n/a | — | +0.01206 | [+0.00457, +0.01974] |
| candidate seed44 − base | +0.01787 | [+0.01543, +0.02030] | n/a | — | +0.01202 | [+0.00507, +0.01920] |

### 7.3 门判定（val 诊断；**非确认**）

| 门 | 判据 | 结果 |
|---|---|---|
| **P3(a) 消融 / P1-val**（candidate vs base） | Δtox-AP CI 下界>0 ∧ Δ≥max(0.01, MDE80) ∧ 4-task macro AP / macro-F1 Δ CI 下界 ≥ −0.01 | **True**（Δ +0.01785；CI 下界 +0.01544；≥max(0.01, 0.00352)；护栏 CI 下界 +0.02021 / +0.00590） |
| **P3(a) 接受门** | Δ>0 ∧ CI 下界 >−0.005 ∧ 双护栏 | **True** |
| **P3(b) semantic − lexical（C4 词法）** | 同 P1 判据 | **True**（Δ +0.01354；CI 下界 +0.01099；护栏 +0.02106 / +0.00117） |
| **P3(b) semantic − resid_C（C3 强词法）** | 同 P1 判据 | CI 下界 >0 且护栏通过；**Δ 点估计 +0.0090 < 0.01 → P1-val False**（发现级机制信号；CI 下界与护栏为真） |
| **P3(c) placebo** | 应 ≤0 / 不显著为正 | **3/3 严格 ≤0**（CI 上界 <0；均值 −0.00074）→ 通过 |
| **P4 多 seed** | {42,43,44} ≥2/3 正 + 均值>0 | **True**（3/3 正；均值 +0.01786） |
| **candidate gate 档** | — | `run-through-candidate (needs confirmation)`；**P1-val 仅发现期诊断；T2' GO/SKIP 由 C1 决定；test pristine** |

> 注：P3(c) 的 4-task macro-F1 使用 `FAST_METRICS`（无 mAP/AUC 重采样），仅作描述；P3(b) C4 与主比较含全部指标；§4.2 的强词法复核含全部指标。所有 val 门只是发现期信号，**不是确认判决**；test 未读、未下载。

### 7.4 per-task（candidate vs base，val 阈值政策；B=2000）

| 任务 | base AP | cand AP | ΔAP | 95% CI | MDE80 | base F1 | cand F1 | ΔF1 | 95% CI | ΔAUC | 阈值 base→cand |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---|
| toxicity | 0.69111 | 0.70896 | **+0.01785** | [+0.01544, +0.02032] | 0.00352 | 0.62651 | 0.63955 | **+0.01305** | [+0.00826, +0.01781] | +0.00708 [+0.00617, +0.00800] | 0.25→0.30 |
| insult | 0.70212 | 0.71890 | **+0.01678** | [+0.01406, +0.01969] | 0.00402 | 0.64187 | 0.64767 | +0.00580 | [−0.00027, +0.01164] | +0.00635 [+0.00545, +0.00725] | 0.25→0.25 |
| obscene | 0.47614 | 0.51899 | **+0.04286** | [+0.02500, +0.06090] | 0.02612 | 0.50083 | 0.51931 | +0.01847 | [−0.00689, +0.04277] | +0.01027 [+0.00756, +0.01305] | 0.05→0.30 |
| identity_attack | 0.29853 | 0.32404 | **+0.02551** | [+0.01513, +0.03585] | 0.01486 | 0.36464 | 0.38181 | **+0.01717** | [+0.00153, +0.03311] | +0.00612 [+0.00413, +0.00817] | 0.10→0.15 |

读法：**4/4 主任务的 AP 增量 CI 下界 >0**（toxicity/insult/obscene/identity_attack：+0.0179/+0.0168/+0.0429/+0.0255）；obscene 的 ΔAP 最大但 MDE80 也最大（正例仅 524，CI 宽）；identity_attack（正例 664）ΔAP +0.0255、F1 +0.0172（CI 下界 +0.0015）。阈值变化：toxicity 0.25→0.30、obscene 0.05→0.30、identity_attack 0.10→0.15、insult 不变 0.25（残差修正了概率校准，尤其 obscene 原阈值过低）。per-task F1 在 insult/obscene CI 含 0（点估计正、稀有正例 CI 宽），macro-F1 的显著提升主要来自 toxicity 与 identity_attack 的 F1 与 thresholds 调整。

---

## 8. 选择计数、纪律与限制

### 8.1 选择计数（`SelectionCounter`，写入 JSON）

- `baseline_models_fit`: 0（复用 C2 `B_charword_sgd` + C2' 3 折 OOF）；
- `feature_sets_compared`: 5（semantic / lexical_control / 3 placebo seeds）；
- `configs_compared`: 6（semantic + lexical + 3 placebo + rule layer）；
- `residual_configs_fit`: 7（candidate seeds 42/43/44 + lexical + placebo seeds 42/43/44）；
- `rule_specs_evaluated`: 2（`thr_will_harm_you`、`ctx_blockquote_attack`；accepted 0）；
- `semantic_predicate_versions_evaluated`: 1（`civil-semantic-v1`，模块 sha256 入 JSON）；
- `architecture_versions`: 1；`candidate_rounds`: 0（Civil 首个残差候选，标 v1）；
- 另有 C3' 侧独立的选择计数（`results/campaign2/civil_semantic_v1.json`；15 个对比、9 个 block、lexical mining 等）与 C4 §4.2 的 2 个补充配对比较；winner's curse 透明：本轮在**同一 val** 上做了多次配对比较，且候选/对照阈值与 C3 block 设计阶段的选择乐观都存在，发现期数字（尤其 F1 与阈值相关项）不能当确认。
- 未在 val 上调 residual 超参/列集（固定 XGB 配置、固定 57 列 identity block、无交互、无列选择）；C3 的 block 选择（设计期）与 C4 的 rare 路由在查看任何 val 结果前确定。

### 8.2 运行时间

- fit 阶段 **205.96 s**（语义特征提取 115.72 s；语义残差 seed42/43/44 12.65/13.09/14.10 s；词法特征构建+拟合 ~40 s；3 placebo 4.17–4.98 s；规则层/审计；8 核共享机器，期间与 C3'/C2' 任务并发）。
- eval 阶段 **414.23 s**（主 tox 22.6 s + 4-task 74.8 s；4 个 per-task 各 ~16 s；lexical − base tox+4task ~83 s；semantic − lexical tox+4task ~80 s；3 placebo ~45 s；2 seed ~35 s；其余写 JSON）。
- 结果 JSON `results/campaign2/civil_residual_v1.json`（~142 KB）；缓存数组/状态 `.cache/campaign2/civil_residual_v1/`（gitignored）。
- 版本：Python 3.12.15 / numpy 2.5.5 / pandas 3.1.2 / sklearn 1.10.0 / xgboost 3.4.1。

### 8.3 纪律核对（红线）

- **test 未读、未下载**：脚本只读 `train200k.parquet`、`validation_dedup.parquet`、`val_y_primary.npy`、`val_prob_charword_sgd.npy`、C2' OOF 缓存；不引用任何 test 文件；`discipline.test_labels_read=false`、`test_downloaded=false`、`test_file_never_opened_by_this_script=true`；Civil 账本条目 0（`results/campaign2_test_ledger.jsonl` 不存在）；未创建任何 Civil method freeze。
- **未修改** annex、PROTOCOL、C1/C2/C3 文件（C3 `civil_semantic.py` 只读 import；模块 sha256 记入结果）；未 push。
- **只出聚合**：报告/JSON 不含评论原文；只含聚合指标、谓词 id/定义/支撑/精确率（C3 侧）与配置哈希。

### 8.4 限制（必须随结果披露）

1. **train200k 范围，不是全 1.8M train**（train shard 1 未下载；annex B §1 终拟合 = 全 train）：确认前须按 C1 的 annex-civil-v1.1 范围豁免（freeze 前 commit）或全 train 重拟合 + 全 train 精确去重（shard 1 探测）；本报告一切数字仅 train200k → dedup val。
2. **base OOF 规模失配（轻）**：train 侧 base_margin 来自 133k/折的 3 折 OOF（OOF AP tox 0.6710 vs val base 0.6911）；val 侧来自全量 200k base。残差可能部分补偿弱 base 的校准差；未做统一规模敏感性（时间盒）。
3. **val 阈值乐观**：候选/对照阈值在 val 上选（发现期政策，base 阈值亦为 C2 val 选定）；toxicity PR-AUC 阈值无关，但 macro-F1、per-task F1 含阈值选择乐观；同一 val 上多次配对比较（C3 15 项 + C4 7–9 项）存在 winner's curse；确认需冻结阈值 + pristine test 一次读取。
4. **词法对照选择未嵌套（非嵌套 MI 选择）**：C4 词法特征按全部 train200k OOF 残差的 MI 选（无内层 out-of-fold 选择）；这会给词法对照带来选择乐观（对语义主张是保守方向），P3(b) 的 +0.0135 需嵌套选择复核；C3 的更强词法对照（resid_C）也是全 train OOF 残差挖掘（selection bias in its favour）——在更强/更乐观的词法对照下语义优势为 +0.0090（CI>0）。
5. **C3 谓词的 a-priori 属性 vs 候选选择**：59 谓词本身无标签选择，但「选用 C3 block 作为候选 + rare 路由（2 列）」是设计期决定；C3 侧另有 block 消融（lexicon 31 列取得几乎全部增量：+0.0174；frame 28 列 +0.0007 ns）与 4 组对照；本轮 C4 未重复这些消融，引用 C3 报告。
6. **规则层贡献为零**：仅 1 个正向稀有利害谓词 `thr_will_harm_you`（support 25，precision 0.44）被拒；稀有精确谓词在 Civil 上覆盖/精度不足。负方向稀有谓词 `ctx_blockquote_attack`（support 6）未进规则。
7. **placebo seeds 少（3）与无同支撑随机（C4）**：3 个行置换 seed 全 ≤0；C3 已补同支撑随机词对照（−0.0009）；C4 未单独做同支撑随机，最严格的置换分布/经验 p 值留待确认前。
8. **身份词偏差（annex B §6.2）**：identity_attack 正例仅 ~0.69%；C3 设计上不把身份词提及当攻击（组合/句式/攻击词），但语义词表与框架仍可能学到标注偏差；C3 子群分析显示性取向子群在 val 阈值下 FPR 0.1766→0.2330、FNR 0.5045→0.3874（n=802，描述性）；本报告只出聚合，不宣称身份偏差已消除；identity_attack 的 +0.0255 需结合子群敏感性阅读。
9. **稀有标签/口径**：`severe_toxicity` val 0 正例 → 不入任何复合指标；`threat`/`sexual_explicit` ~200 正例仅 descriptive；C4 残差只预测 4 主任务（threat 仅在规则审计出现）。
10. **无用户/作者 ID**：实体级重叠不可观测；bootstrap 行级（评论）单位；C2 披露残余近重复 val 0.0746%（MinHash），未进一步删除。
11. **缺 B_emb / B_tfidf_xgb 参考线**：C2 未跑 `B_emb`（冻结句编码器 + LR）与 `B_tfidf_xgb`；确认报告须补齐或按降级规则披露（civil 评论全文上 B_emb 预期强，候选若低于它必须明写「未达 embedding 水平」）。
12. **单数据集发现期**：本结果仅为 Civil Comments val 发现；不构成 P1/P2 宣称、不构成「跑通」；是否 GO 确认（freeze+A5+≥60min+test 预算 1）由 C1 T2'（~20:30）裁决；若 GO 且 test P1 过，按 V3 §4.3 仅「单点显著、未复现」suggestive 级（P2 需 ≥2 族同方法哈希）。
13. **fallback 语义块披露**：C3 模块落盘前（19:40–19:41），C4 曾用自写 a-priori 26 列 fallback 语义块跑通全流程（val Δtox-AP +0.0111 [+0.0090,+0.0131]；P3b +0.0076 [+0.0054,+0.0097]；placebo 3/3 ≤0；结果存 `/tmp`，未写入 results、未用于候选）；最终候选严格使用 C3 `civil-semantic-v1`。披露以防「多次试块」的 winner's curse 透明度。

---

## 9. 下一步建议

1. **T2' GO/SKIP（C1，~20:30）**：本 val 证据（Δtox-AP +0.01785 ≥ 0.01、CI 下界 >0、双护栏过、P3b 两种词法对照 CI 下界 >0、placebo 3/3 ≤0、P4 3/3 正）满足 GO 筛选（val 点估计 ≥0.005 ∧ CI>0 ∧ acceptance）且具备现实 P1 路径（val ≳0.01）；若 GO：freeze（候选阈值 `[0.30, 0.25, 0.30, 0.15]`、base 阈值、controls、seeds、method hash、selection count、annex-civil-v1.1 范围豁免或全 train 方案）→ A5 签署 ≤20:45 → ≥60 min 缓冲 → test 1 读（B=5000，账本先行，checkpoint）。
2. **确认前补齐**：B_emb 参考线与 B_tfidf_xgb（C2/C4 harness 补齐或按降级规则披露）；全 train 去重/重拟合可行性（shard 1，15 min 探测）或 v1.1 范围豁免 commit；方法 freeze 的 Civil 版本（当前 harness freeze schema 为 Curlie 14 类，需适配 4 主任务/7 标签或另写 Civil schema）。
3. **稳健化（待办）**：C4 词法对照嵌套折内选择；同支撑随机对照（C4 侧）；placebo ≥5 seeds 给置换分布/经验 p；统一 base 规模敏感性（训练 fold 大小 vs val base）；多 seed {42,43,44} 已跑但 per-task F1 CI 宽（obscene/insult）、可增加 bootstrap 重复或全部指标 B=5000 敏感性。
4. **机制/可读性**：C3 已做 lexicon vs frame 消融（lexicon 承担几乎全部增量）与 identity/长度子群描述；下一步可做「每任务 ≤2 列」紧凑聚合版 vs 57 列版的解析力对比（annex §5 预算语义）、特征重要度排名（仅 train/audit）。
5. **Curlie v1 稳健化项（未做，待办）**：full-train OOF / nested lexical / multi-seed（`experiments/campaign2/curlie_residual_v2exp.py` 已在工作区，由 C1 决定是否在 CPU 余量内跑收尾敏感性；本轮优先 Civil，未运行）。

---

## 10. 复现与文件

```sh
# 主实验（fit + eval；train200k -> dedup val；不读 test；~10 min）
uv run python -m experiments.campaign2.civil_residual_exp --stage all

# 强词法对照复核（读 C3 resid_C 缓存 val 概率；B=2000；~3 min）
uv run python -m experiments.campaign2.civil_residual_stronglex

# 单测
uv run pytest tests/test_civil_residual_exp.py -q
```

| 文件 | 内容 |
|---|---|
| `experiments/campaign2/civil_residual_exp.py` | Civil 残差候选 v1 + C4 词法对照 + 3 placebo + 规则层 + per-task + 配对 bootstrap（fit/eval 两阶段，可缓存） |
| `experiments/campaign2/civil_residual_stronglex.py` | 强词法对照（C3 `resid_C_lexical`）C4 引擎复核（配对 bootstrap，写 `civil_residual_v1_stronglex.json`） |
| `experiments/campaign2/civil_semantic_fallback.py` | C4 备用 a-priori 26 列语义块（仅 C3 模块未落盘时使用；最终未用于候选，见 §8.4.13） |
| `tests/test_civil_residual_exp.py` | 辅助函数单测（语义块路由/稀有/溢出、词法对照预算/确定性/无 val 泄漏、Civil 门、残差拟合 plumbing；5 条） |
| `results/campaign2/civil_residual_v1.json` | 全量结果（base/OOF/语义块/模型/对比/门/per-task/多 seed/选择计数/纪律/限制） |
| `results/campaign2/civil_residual_v1_stronglex.json` | 强词法对照补充复核（c4_semantic − c3_resid_C；c3_resid_C − base） |
| `.cache/campaign2/civil_residual_v1/` | fit 状态、val 概率数组、日志（gitignored） |
| `docs/campaign2/CIVIL_RESIDUAL_V1.md` | 本文件 |
