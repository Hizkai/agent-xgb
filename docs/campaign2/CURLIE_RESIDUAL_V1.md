# CURLIE_RESIDUAL_V1 — Phase 2 Round 3：Curlie 残差阶段候选 v0 + 三对照

> 作者：C4（Modeling/Harness）· 2026-12-20 · 分支 `Hizkai/agent-xgb` · 未 push
> 依据：`docs/campaign2/annex_curlie.md`（§5 候选结构 / §2 指标 / §3.2 嵌套 / §7 P1–P4 / §8 纪律）、`docs/campaign2/CURLIE_BASELINES.md`（C2）、`docs/campaign2/CURLIE_SEMANTIC_V1.md`（C3）、`docs/campaign2/CURLIE_HARNESS.md`（C4 R2）
> 代码：`experiments/campaign2/curlie_residual_exp.py`；结果：`results/campaign2/curlie_residual_v1.json`；状态：**发现期（train 子集 → val）；test 标签从未读取；未创建真实 freeze/账本**
> 复用：C2 的 `B_char_lr` 身份/阈值/val 概率缓存；C3 `curlie_semantic.py`（v1.1）谓词特征；C4 `curlie_harness.ResidualStage` / `RuleLayer` / `SelectionCounter` 与 `agentxgb.evaluation` multi-label v2 配对 bootstrap。

---

## 0. 结论速览（发现期 val；非确认结论）

候选 **v0** = C2 冻结最强经典基线 `B_char_lr` + 语义残差层（`base_margin = logit(base_oof)`，XGB 只在语义列 + 少量交互上拟合残差）+ 稀有谓词规则层。val 结果：

| 量 | 值 |
|---|---|
| **candidate_v0 − B_char_lr Δmacro-F1** | **+0.00326**，95% CI **[+0.00192, +0.00462]**，SE=0.00070，MDE80=0.00196，p≈0.0000（B=2000，配对共享重采样，seed 20261220） |
| 主指标点估计 | base **0.44727** → candidate_v0 **0.45054**（相对 +0.73%） |
| 护栏 micro-F1 | Δ **−0.00239** [−0.00312, −0.00166]（annex 护栏下界 −0.01 → 通过；但为负） |
| 护栏 mAP | Δ **+0.00147** [+0.00081, +0.00214]（通过） |
| 其他 | macro-AUC +0.00157 [+0.00138, +0.00175]；exact-match −0.00383 [−0.00483, −0.00288]；hamming −0.00012 [−0.00025, −0.00001] |
| **P3(a) 消融（candidate_v0 vs base）** | CI 下界 >0、Δ≥MDE80，但 **Δ=0.00326 < 0.01 最小有意义效应 → P1-val 门 False**；发现期 acceptance 门（Δ>0、CI 下界>−0.005、护栏非劣）**True** |
| **P3(b) 同预算词法对照** | semantic_residual − lexical_control Δmacro-F1 **+0.00254 [+0.00105, +0.00398]**（CI 下界>0）；lexical_control − base **+0.00071 [−0.00050, +0.00195]**（null）；semantic − lexical micro-F1 **−0.00142 [−0.00215, −0.00068]**（护栏通过）；mAP 点差 **+0.00129**（P3b 未单独 bootstrap mAP CI） |
| **P3(c) 安慰剂（shuffled 语义块）** | seed42 **+0.00020** [−0.00087, +0.00129]；seed43 **−0.00024** [−0.00159, +0.00114]；两 seed 均 **不显著为正**（CI 含 0）；均值 −0.00002；但严格 `Δ≤0` 对 seed42 不成立（+0.0002 属噪声内），`all_le_zero=False`，需下轮增加 placebo seeds / 同支撑随机谓词对照 |
| **规则层** | 4 个罕见谓词（train support<30）审计：接受 2（`tld_semantic_shop` support 23 / precision 0.522 / lift 6.25；`tld_semantic_health` support 12 / precision 1.00 / lift 16.0），拒绝 2（`tld_semantic_science` p=0.286、`tld_semantic_games_sports` p=0.111，low_precision）；规则增量 Δmacro-F1 **+0.00001 [0.00000, +0.00002]**（几乎为零） |
| **per-class** | 最大增益 **Games +0.0192** [+0.0102, +0.0290]；其次 Health +0.0042 [+0.0011,+0.0072]、Computers +0.0040 [+0.0012,+0.0069]、Arts +0.0026 [+0.0004,+0.0049]、Society +0.0023 [+0.0007,+0.0039]；Kids and Teens +0.0050 [−0.0029,+0.0131]（不显著）；无显著负类（Recreation −0.0002、Reference −0.0001 CI 均含 0） |

**判断（诚实版）**：
1. **候选 v0 在发现期 val 上相对最强经典基线有小幅、统计上可分辨的正增量**（Δmacro-F1 +0.00326，CI 下界 >0，Δ≈1.7×MDE80），**但低于预注册最小有意义效应 0.01**（annex §6/§7）→ **P1-val 不通过；不是「跑通」**，只是 discovery 接受门通过。
2. **同预算词法对照**：语义残差块显著优于 34 列同预算词法残差块（Δ+0.00254，CI 下界>0），说明增量不只是「再加 34 个残差特征」的通用收益；但绝对效应仍小（+0.25 个百分点 macro-F1），且本轮的词法对照选择未做严格嵌套（§8 限制），是**弱正面**机制信号而非强结论。
3. **placebo ≈ 0**（两 seed 均不显著为正；seed42 点估计 +0.0002 噪声内正），**不支持**「残差层只是拟合噪声/阈值抖动」的替代解释；严格 ≤0 未完全满足，需更多 seeds。
4. **micro-F1 略降（−0.0024）而 macro-F1 升（+0.0033）**：残差层把决策阈值推向小类（Games/Health/Computers/Arts/Society 受益），大类的逐样本精确度略让渡；这是在护栏内（−0.01 下界）的 trade-off，报告必须同时披露。
5. **val 阈值是在 val 上选的**（annex 发现期政策），val 增益含选择乐观；**test 未读**；当前只是候选 v0 的发现期读数。下一步见 §9。

---

## 1. 基线与训练子集 / base_margin 披露

### 1.1 base = C2 冻结最强经典基线 `B_char_lr`

- 身份（C2 `CURLIE_BASELINES.md` §3.3 / `results/campaign2/curlie_baselines.json`）：`TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5), max_features=50000, min_df=3, sublinear_tf=True)` + `OneVsRestClassifier(LogisticRegression(C=10, solver="liblinear", max_iter=300, random_state=42))`；train 566,826 全量拟合，阈值在 val 选定（annex 政策）。
- 冻结阈值（顺序 0..13）：`[0.25, 0.30, 0.25, 0.25, 0.35, 0.20, 0.15, 0.15, 0.30, 0.30, 0.20, 0.25, 0.35, 0.30]`；`thresholds_hash = 7d571a494e2491b4883a155edc9231afacd5f409adaf3fd432ade096a0ea345d`。
- val 概率：`.cache/campaign2/curlie/val_prob_char_lr.npy`（161,950×14；sha256 `ad2c98f561b92a39…`）；与 harness 读取的 validation 行序/`val_y.npy`/`val_y_single.npy` **逐位一致**；本脚本用 `evaluate_multilabel` 复算 val 指标与 C2 JSON 完全一致（macro-F1 **0.447274682**、micro-F1 0.536301211、mAP 0.436572362、macro-AUC 0.844671479、exact-match 0.417622723、hamming 0.932064129）。
- 未重训 base、未在 train 上使用 base 的 in-sample 预测；未读 test。

### 1.2 train 子集与 fold-local base OOF（成本可行性披露）

- 全量 train 566,826 行上重拟合 `B_char_lr` 的折内 OOF 成本高（C2 单次全量拟合 ~172 s；两折 + 残差训练 + 多次对照在时间盒内不划算）。按任务允许的可行实现，取**确定性分层 train 子集**：
  - **n = 150,000**（train 的 26.5%），seed 42，按主标签 `y_single` 比例分层抽取；索引 sha256[:16] `654a35b5a89826ab`；各类计数见 `results/campaign2/curlie_residual_v1.json` `train_subset.class_counts`（Kids and Teens 1,598；News 1,723；Games 2,225；Business 45,643）。
  - **base OOF**：在该子集内做 **2 折内层 CV**（StratifiedKFold on primary label，seed 42；每折 75,000 训 / 75,000 评估），**逐折重新拟合与 `B_char_lr` 完全相同的 char TF-IDF + OvR LR C=10 配方**；得到每行 OOF 概率 → `base_oof_logits = logit(clip(p, 1e-6, 1−1e-6))`；耗时 **28.86 s**（2 折）。
  - **val 侧 base logits**：使用 C2 全量 train（566,826）拟合的 `B_char_lr` val 概率缓存 → `logit(clip(p))`。
- **重要披露（base_margin 分布差）**：残差阶段训练时看到的 base_margin 来自 **75k 行/折**的 base（较弱、校准不同），而 val 评估时 base_margin 来自 **566k 全量** base（更强）。残差树学到的修正量可能部分是在补偿弱 base 的校准误差；这既可能高估也可能低估真实全量 OOF 下的残差收益。下一轮应做全量 train 的折内 OOF（或 train 子集上统一的 base 规模）并做敏感性对照（§9）。
- 所有残差/对照**仅在 train 子集拟合**；**val 只用于外层发现估计与阈值选择**，不参与任何拟合/特征选择（lexical 特征选择用 train OOF 残差，见 §4）。

---

## 2. 语义块（C3 谓词 v1.1 → ≤60 列紧凑表示）

- **来源**：`experiments/campaign2/curlie_semantic.py`，`CURLIE_SEM_VERSION=v1.1`（115 个谓词；`PREDICATE_META` 含 expected_class/kind/provenance）。**选择偏置披露**：C3 的 v1.1 是看过 train 误差后生长/retire 的版本（C3 报告与 provenance 已标注）；候选 v0 直接采用 v1.1，**不是纯 a-priori 集合**；v1 未在本轮残差阶段对照。选择计数记 1 个语义谓词版本被评估。
- **train 全量谓词支撑与稀有路由**（在完整 train 566,826 上计算，依据 annex §5「支撑<30 的稀有精确标签只进规则层，不进树特征」）：
  - 总 115 → **树特征谓词 111**（最小 support=36），**稀有谓词 4**（全部剔除出语义树块 → RuleLayer）：
    `tld_semantic_shop`（support 23，expected Shopping）、`tld_semantic_health`（12，Health）、`tld_semantic_science`（14，Science）、`tld_semantic_games_sports`（18，Games）；均 `kind=tld, provenance=a_priori`。
  - 语义特征提取：`cs.semantic_features` 在完整 train 上 3.19 s。
- **紧凑语义列（每类至多 2 列 hit/weight；总 28 列 ≤60）**：对每个 expected class c，汇总其 111 个树谓词中属于该类者：
  - `sem_c{C:02d}_hit` = 该类任一树谓词命中（0/1）；
  - `sem_c{C:02d}_weight` = `log1p(命中该类树谓词个数)`。
  - 14 类 × 2 = **28 列**（每类 2 列，符合 annex §5「≤2 列/标签」；无单列超过 60 预算）。
- **少量交互（6 对，固定语义先验，非 val/标签调参）**：`Business×Society`、`Computers×Science`、`Arts×Society`、`Recreation×Sports`、`Home×Society`、`Shopping×Business`（跨类共现的固定对）。`ResidualStage` 设计矩阵 = 28 语义列 + 6 交互乘积 = **34 输入列**（预算上限 60+12 之内）。
- 说明：按类聚合会损失单个谓词的身份信息（如 `tld_edu` 与 `kw_*` 合并进同一类的 hit/count）；这是 annex 紧凑接口的直接落地，后续可用「每类 2 列聚合 + 剩余预算内单谓词」的 v1 块做对照（§9）。

---

## 3. 残差阶段（`ResidualStage`）

- 固定配置（`results/campaign2/curlie_residual_v1.json` `residual_config`）：`n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5.0, reg_lambda=1.0, tree_method="hist", n_jobs=8, seed=42`（与 C4 `default_method_spec.residual_xgb` 一致）。
- 拟合方式：14 个独立 OvR XGB 二分类器；`fit(X_semantic_train, y_train_j, base_margin=base_oof_logits[:, j])`；预测 `predict(output_margin=True, base_margin=base_val_logits[:, j])` → 最终 logit = base + 残差树输出，阈值政策同 annex（val 上逐类 F1 最大，网格 0.05..0.95，并列取小）；`ResidualStage.audit()` 确认 `semantic_only=True`、无 base 特征拼接、`feature_budget.fits=True`。
- 训练/预测耗时：8.30 s；val macro-F1 **0.45053**（base 0.44727，点差 +0.00326），mAP 0.43805（base 0.43657）。
- 阈值向量（val 选定，记录于 JSON `models.semantic_residual.thresholds` + `thresholds_hash`）；阈值选择与评估同在 val（发现期乐观，披露）。

---

## 4. 同预算词法对照（P3(b)）

- 目的：检验「语义块是否只是 34 个额外词汇特征的通用残差收益」。预算对齐：**34 列**（与语义块 28+6 相同），同样 `ResidualStage` 配置（无交互），同样 `base_margin`、阈值政策、评估器。
- 词法候选特征（只用 train 子集拟合词表，不用 val）：
  - `CountVectorizer(analyzer="word", token_pattern="[a-z0-9]+", binary=True, min_df=20, max_features=2000)` → 341 维词 token；
  - `CountVectorizer(analyzer="char", ngram_range=(2,2), binary=True, min_df=20, max_features=1000)` → 890 维 char-bigram；
  - 合并 1,231 个候选二元特征。
- 「与 base 残差互信息选 top-N」实现：对每个类 c 计算连续残差 `r_c = y_c − p_base_oof_c`，按固定分箱 `[-0.5, 0.0, 0.5]` 离散为 4 档（大负残差≈高置信 FP；大正残差≈漏判正例；近 0≈已拟合），计算每个二元特征与残差档的完整 2×4 列联表互信息（nats，含 feature=0 单元）；按类轮转（每轮每类取其在 MI 排序中下一个尚未选中的特征）至 **34 列（2–3 列/类）**。选择只用 train 子集 + train OOF 残差，**未看 val**。
- 选出的 34 个特征混合了类别相关词根/TLD 词与常见字符 bigram（例：`c:mu`→0、`w:org`→1、`c:ft`→2、`c:ga`→3、`c:.d`→4、`w:nl`→5、`w:cz`→6、`c:ws`→7、`c:ub`→8、`w:edu`→9、`c:.o`→10、`w:com`→11、`c:rg`→12、`c:lf`→13 等，2–3 列/类；完整 34 项见 JSON `lexical_control.selected`）。
- 结果：lexical_control val macro-F1 **0.44799**（vs base +0.00071 [−0.00050,+0.00195]，null）；micro-F1 0.53533（vs base −0.00098）；mAP 0.43676（vs base +0.00019 点差）。
- **P3(b) 主比较**：`semantic_residual − lexical_control` Δmacro-F1 **+0.00254 [+0.00105, +0.00398]**，MDE80=0.00209，CI 下界 >0；micro-F1 Δ −0.00142 [−0.00215,−0.00068]（护栏下界 −0.01 通过）；mAP 点差 +0.00129（P3b 未做独立 mAP bootstrap，见 §7 注）。
- 披露：本轮词法特征选择在**全部 train 子集 OOF 残差**上进行（未做内层嵌套折的 out-of-fold 选择）；这可能给词法对照带来选择乐观（若乐观，对语义主张是保守方向）；下轮需嵌套选择/稳定性复核。

---

## 5. Placebo（P3(c)，shuffled 语义块）

- 定义：对 `sem_tr` 与 `sem_va` 各自独立按行置换（破坏语义特征与标签/base_margin 的对应关系，保留边缘分布/列结构），用同样 `ResidualStage` 配置与交互重新拟合；阈值在 val 上按同一政策选。
- 结果（val，Δmacro-F1 vs base，B=2000）：

| seed | val macro-F1 | Δmacro-F1 | 95% CI | MDE80 | 显著正? |
|---|---:|---:|---|---:|---|
| 42 | 0.44747 | **+0.00020** | [−0.00087, +0.00129] | 0.00155 | 否（CI 含 0） |
| 43 | 0.44703 | **−0.00024** | [−0.00159, +0.00114] | 0.00196 | 否（CI 含 0） |

- 均值 −0.00002；**shuffled 语义块 ≈ 0**，未出现显著正增量；seed42 点估计 +0.0002 属噪声内的微小正值（严格 `all_le_zero=False`）。因此「语义残差层的 +0.0029（相对词法）/+0.0033（相对 base）」不是任意随机列都能复现的；但按 annex 更严格的 P3(c)「Δ ≤ 0（不显著为正）」需下轮跑 ≥5 个 placebo seeds（以及同支撑随机谓词对照）给出置换分布/经验 p 值，本轮只报告 2 seeds 且不宣称 P3(c) 完整通过。

---

## 6. 规则层（稀有精确谓词，support<30）

`RuleLayer` 在完整 train（566,826×14）上审计 4 个 support<30 谓词（automatic logit bias `Δ = logit(precision) − logit(base_rate)`，direction=+1；门槛 `min_precision=0.5, min_lift=2.0`）：

| 谓词 | 类别 | support | positives | precision | base rate | lift | 接受? | 原因 | Δ |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `tld_semantic_shop` | 11 Shopping | 23 | 12 | 0.522 | 0.0835 | 6.25 | ✅ | accepted | +2.483 |
| `tld_semantic_health` | 4 Health | 12 | 12 | 1.000 | 0.0625 | 16.00 | ✅ | accepted | +16.524 |
| `tld_semantic_science` | 10 Science | 14 | 4 | 0.286 | 0.0398 | 7.18 | ❌ | low_precision | — |
| `tld_semantic_games_sports` | 3 Games | 18 | 2 | 0.111 | 0.0148 | 7.51 | ❌ | low_precision | — |

- `rule_layer_hash = 72579cfca49ef41b50820318966338ee067c00b9401b17281092a522e6c3e847`；2 条 accepted 的 logit bias 应用到 semantic_residual val logits 后再按 val 选阈值得到 `candidate_v0`。
- 规则层增量（candidate_v0 − semantic_residual）：Δmacro-F1 **+0.00001 [0.00000, +0.00002]**、micro-F1 约 0（规则在 val 仅命中 7 行（`tld_semantic_shop` 5 + `tld_semantic_health` 2），影响噪声级）；**规则层接口与审计已走通，但 v0 上实际贡献几乎为零**。稀有 tag 未进入树特征（符合 annex §5）。

---

## 7. 评估与门（发现期 val；B=2000，seed 20261220，共享重采样，行=domain）

评估协议：`agentxgb.evaluation.evaluate_multilabel` / `paired_delta_multilabel`（C4 R2）；14 类 OvR；主指标 macro-F1 @ 每模型 val 阈值；配对 bootstrap B=2000、percentile 95%、SE_Δ/MDE80=2.8·SE_Δ；所有比较用相同随机种子/相同行重采样序列（同批共享索引）；per-class F1 Δ 及 CI 同批 bootstrap。

### 7.1 主指标与护栏（candidate_v0 vs B_char_lr）

| 指标 | base | candidate_v0 | Δ | 95% CI | MDE80 | p_two_sided |
|---|---:|---:|---:|---|---:|---:|
| **macro-F1** | 0.44727 | **0.45054** | **+0.00326** | **[+0.00192, +0.00462]** | 0.00196 | <1e-4 |
| micro-F1（护栏） | 0.53630 | 0.53391 | **−0.00239** | [−0.00312, −0.00166] | 0.00105 | <1e-4 |
| mAP（护栏） | 0.43657 | 0.43804 | **+0.00147** | [+0.00081, +0.00214] | 0.00094 | <1e-4 |
| macro-AUC | 0.84467 | 0.84624 | +0.00157 | [+0.00138, +0.00175] | 0.00026 | <1e-4 |
| exact-match | 0.41762 | 0.41379 | −0.00383 | [−0.00483, −0.00288] | 0.00137 | <1e-4 |
| hamming accuracy | 0.93206 | 0.93194 | −0.00012 | [−0.00025, −0.00001] | 0.00017 | 0.044 |

### 7.2 全部对比（Δmacro-F1，B=2000）

| 对比 | Δmacro-F1 | 95% CI | MDE80 |
|---|---:|---|---:|
| candidate_v0 − B_char_lr（主） | +0.00326 | [+0.00192, +0.00462] | 0.00196 |
| semantic_residual − B_char_lr | +0.00326 | [+0.00192, +0.00461] | 0.00196 |
| candidate_v0 − semantic_residual（规则层增量） | +0.00001 | [+0.00000, +0.00002] | 0.00002 |
| lexical_control − B_char_lr | +0.00071 | [−0.00050, +0.00195] | 0.00174 |
| **semantic_residual − lexical_control（P3b）** | **+0.00254** | **[+0.00105, +0.00398]** | 0.00209 |
| placebo_shuffled_seed42 − B_char_lr | +0.00020 | [−0.00087, +0.00129] | 0.00155 |
| placebo_shuffled_seed43 − B_char_lr | −0.00024 | [−0.00159, +0.00114] | 0.00196 |

### 7.3 门判定（`curlie_harness.judge_acceptance` / `judge_p1`，val）

| 门 | 判据 | 结果 |
|---|---|---|
| **P3(a) 消融 / 接受门**（candidate_v0 vs base，val） | Δ>0 且 CI 下界>−0.005 且护栏（micro-F1/mAP）CI 下界 ≥−0.01 | **True**（Δ=+0.00326；micro CI 下界 −0.00312；mAP CI 下界 +0.00081） |
| **P1-val（预注册 P1 判据套在 val 上，仅诊断）** | CI 下界>0 且 Δ≥max(0.01, MDE80) 且护栏 | **False**（Δ 0.00326 < 0.01；其余满足） |
| **P3(b) semantic − lexical**（acceptance） | Δ>0、CI 下界>−0.005、micro 护栏（mAP CI 未 bootstrap） | **True**（Δ +0.00254，CI 下界 +0.00105；micro CI 下界 −0.00215 ≥ −0.01） |
| **P3(b) P1-val** | 同 P1 判据 | **False**（Δ 0.00254 < 0.01） |
| **P3(c) placebo** | 应 ≤0 / 不显著为正 | 两 seed 均**不显著为正**（CI 含 0）；严格 all_le_zero=False（seed42 +0.0002） |

> 注：P3(b) 的 mAP 点差为 +0.00129（semantic 0.43805 vs lexical 0.43676），但本轮未为 P3b 单独跑 mAP 的配对 bootstrap CI（主比较已含 mAP 护栏 CI）；下一轮补。所有 val 门只是发现期信号，**不是确认判决**；test 未读。

### 7.4 逐类 F1（candidate_v0 vs base，val 阈值政策；按 Δ 升序）

| 类目 | base F1 | candidate_v0 F1 | Δ | 95% CI |
|---|---:|---:|---:|---|
| Recreation | 0.4886 | 0.4885 | −0.0002 | [−0.0024, +0.0022] |
| Reference | 0.5143 | 0.5142 | −0.0001 | [−0.0034, +0.0033] |
| Business | 0.6415 | 0.6417 | +0.0002 | [−0.0012, +0.0016] |
| Home | 0.3148 | 0.3156 | +0.0008 | [−0.0069, +0.0084] |
| Shopping | 0.3937 | 0.3948 | +0.0011 | [−0.0010, +0.0032] |
| Sports | 0.6053 | 0.6071 | +0.0018 | [−0.0007, +0.0043] |
| News | 0.3365 | 0.3388 | +0.0022 | [−0.0075, +0.0120] |
| Society | 0.5974 | 0.5997 | +0.0023 | [+0.0007, +0.0039] |
| Science | 0.3037 | 0.3061 | +0.0025 | [−0.0010, +0.0059] |
| Arts | 0.4374 | 0.4401 | +0.0026 | [+0.0004, +0.0049] |
| Computers | 0.4171 | 0.4211 | +0.0040 | [+0.0012, +0.0069] |
| Health | 0.5485 | 0.5527 | +0.0042 | [+0.0011, +0.0072] |
| Kids and Teens | 0.2415 | 0.2466 | +0.0050 | [−0.0029, +0.0131] |
| Games | 0.4216 | 0.4407 | **+0.0192** | [+0.0102, +0.0290] |

读法：增益覆盖 12/14 类，最大且显著的在 **Games**（+1.9 个百分点，CI 不含 0；per-class AP +0.0118、AUC +0.0032，主要是排序改善）以及 Health/Computers/Arts/Society；Kids and Teens 点估计 +0.5 但 CI 含 0（稀有类方差大；且 AP 略降 −0.004，F1 升主要来自阈值从 0.15→0.20 与排序）；Recreation/Reference 基本持平，无严重负类。macro-F1 提升来自多个小类的共同改善，而不是单类撬动；semantic thresholds 在 Business 0.30→0.35、Kids 0.15→0.20、News 0.15→0.25、Reference 0.30→0.35、Sports 0.30→0.35 上调，对应小类/中类 F1 改善。micro-F1 下降（−0.0024）与 exact-match 下降（−0.0038）与「宏观更均衡、部分大类阈值收紧」一致；hamming 几乎不变。

---

## 8. 选择计数、纪律与限制

### 8.1 选择计数（`SelectionCounter`，写入 JSON）

- `baseline_models_fit`: 0（复用 C2 `B_char_lr`；仅重新做 2 个内层折的 base OOF 以构造 base_margin，记录在 `base.train_oof`）；
- `feature_sets_compared`: 3（semantic aggregate / lexical control / placebo shuffled）；
- `configs_compared`: 5（base reuse + semantic residual + lexical + placebo×2 + rule: 见 events）；`residual_configs_fit`: 4；`rule_specs_evaluated`: 4；
- `architecture_versions`: 1；`candidate_rounds`: 0（v0 首轮）；`semantic_predicate_versions_evaluated`: 1（C3 v1.1）；
- 未做 val 上的超参/列集 argmax；固定语义聚合方案/固定 6 交互/固定 XGB 配置；词法对照按 train OOF MI 选 34 列（见限制）。

### 8.2 运行时间

- fit 阶段 **122.2 s**（base OOF 47.8 s、语义特征 6.1 s、residual 4 次 20.2/18.4/13.1/11.3 s、词法特征构建 2.9 s、规则层/评估等；拟合时与其它并行任务共享 CPU，时间略高于空载）；eval 阶段 **529.9 s**（主比较含 mAP/AUC 排序 bootstrap 499.8 s + 其余 6 个比较各 ~5 s；见结果 JSON `eval_runtime_s`）；本机 8 核、无并发重任务；所有中间数组/状态缓存于 `.cache/campaign2/curlie_residual_v1/`（gitignored）。

### 8.3 纪律核对（红线）

- **test 标签未读**：全程只 `load_curlie_split("train"/"validation")`；本脚本没有引用 `test.parquet` / `test_domains`；`discipline.test_labels_read=false`；真实账本 `results/campaign2_test_ledger.jsonl` 在 fit 前后均为 0 条、eval 后仍 0 条（文件不存在）；真实 freeze `results/campaign2/curlie_method_freeze.json` 未创建。
- **未修改** annex、PROTOCOL、C2/C3 文件；未 push。

### 8.4 限制（必须随结果披露）

1. **train 子集 + base OOF 规模不匹配**：残差训练用 150k 子集（26.5%）；base_margin 的 OOF 来自 75k/折的 `B_char_lr`，而 val base_margin 来自 566k 全量 base；train/val 的 base margin 分布/校准不同，残差可能部分学习补偿弱 base。需下一轮用全量 train 的折内 OOF（或一致的 base 规模）复核，并报告 base OOF 质量。
2. **C3 v1.1 选择偏置**：v1.1 谓词是看过 train 误差后的生长版本；v1（a-priori）未在残差阶段对照；语义块本身是 C3 的产物且按类聚合损失单谓词身份。
3. **词法对照选择未嵌套**：34 个词法特征按全部 train 子集 OOF 残差的 MI 选择（未做内层 out-of-fold 选择）；可能使词法对照偏乐观（对语义主张保守方向），但 P3(b) 的 +0.00254 需嵌套选择复核。MI 分箱/round-robin 方案是本轮实现选择，未在 val 调参。
4. **val 阈值乐观**：候选/对照阈值均在 val 上选，评估也在 val；P1-val 本就因 Δ<0.01 不过，但点估计/CI 仍含选择乐观，不能当确认；test 确认必须冻结阈值 + 一次性读取（未做）。
5. **placebo seeds 少**：仅 2 seeds；seed42 点估计 +0.0002 非严格 ≤0；需 ≥5 seeds、shuffled 语义列与同支撑随机谓词对照，给置换分布；当前只能说「不显著为正」。
6. **主/辅指标 trade-off**：macro-F1 +0.0033 但 micro-F1 −0.0024、exact-match −0.0038；护栏通过（micro CI 下界 −0.0031 > −0.01）但必须披露「为小类让渡部分微平均准确度」。
7. **效应量 < 最小有意义效应**：+0.0033（相对 +0.73%）< annex 预注册 0.01；即使 P3(b)/acceptance 门过，也只是「小幅正向发现期信号」，不构成「跑通」或 P1/P2 宣称；RSI 生长轮需要把有效应做大或转向别的语义形式。
8. **规则层贡献 ~0**：4 个稀有谓词中 2 个接受但只影响极少行；稀有精确谓词的覆盖太薄，无法显著影响 macro-F1。
9. **B_emb 参考线缺失**：本轮未跑冻结 embedding 参考线（C2/C4 harness 仍只有 SVD 近似）；最终披露必须补。
10. **缺多 seed 稳健性**：模型 seed 只跑 42；annex P4 要求 {42,43,44}（至少 ≥2/3 正方向）；确认前需补。

---

## 9. 下一步建议

1. **修 base_margin 实现**：在可接受成本下做全量 train（或统一规模的 train 子集）折内 OOF；比较「train 子集/全量 val base」不一致对 Δ 的影响（可作为敏感性分析）；同时评估 base OOF 本身的 macro-F1 与校准。
2. **增强语义块**：在 ≤60 预算内尝试（a）28 列聚合的 `hit + count` 以外加入高精度单谓词（例如每类 top-k 个 support≥30 的谓词）；（b）C3 v1 vs v1.1 对照；（c）L4 embedding 簇 / L5 LLM 判定蒸馏的语义列（C3）；目标是把 Δmacro-F1 推向 ≥0.01。
3. **严格化控件**：P3(b) 做嵌套折内词法选择与同预算（34 列）多次重采样；P3(c) ≥5 placebo seeds + 同支撑随机谓词 + 置换 p 值；补 P3b 的 mAP CI。
4. **多 seed 与稳健性**：{42,43,44}；base OOF/fold 配置固定；按类稳定性检查（Games 的 +0.019 是否跨 seed 稳定）。
5. **RSI/dark-matter 方向**：v0 的增益集中在 Games/Health/Computers/Arts/Society 与小类；应由 C3 在 dark-matter 切片上提案新谓词（重点 Games/Kids/News/Science），下一轮做 grow/prune；若下一轮仍 <0.01，按 annex §8.6 进入平台期/转向讨论。
6. **确认准备**：只有达到预注册最小有意义效应并完成冻结/≥60min/A5 签署后才读 test；本轮未触碰任何确认资产。

---

## 10. 复现与文件

```bash
# fit（train 子集 OOF + 语义/词法/placebo 残差 + 规则层；不读 test；~67s）
uv run python -m experiments.campaign2.curlie_residual_exp --stage fit \
    --n-train-subset 150000

# eval（val 配对 bootstrap B=2000；主比较含 mAP/AUC；~8 min；不读 test）
uv run python -m experiments.campaign2.curlie_residual_exp --stage eval \
    --bootstrap 2000 --bootstrap-seed 20261220

# 或一次跑完
uv run python -m experiments.campaign2.curlie_residual_exp --stage all
```

| 文件 | 内容 |
|---|---|
| `experiments/campaign2/curlie_residual_exp.py` | 残差候选 v0 + 词法对照 + placebo + 规则层 + 配对 bootstrap（fit/eval 两阶段，可缓存） |
| `results/campaign2/curlie_residual_v1.json` | 全量结果（base/子集/语义块/模型/对比/门/per-class/选择计数/纪律；~108 KB） |
| `.cache/campaign2/curlie_residual_v1/` | fit 状态、val 概率数组、日志（gitignored） |
| `tests/test_curlie_residual_exp.py` | 辅助函数单测（MI 独立/相关、分层子集、语义聚合、残差分箱；4 条；全量 pytest 201 passed） |
| `docs/campaign2/CURLIE_RESIDUAL_V1.md` | 本文件 |
