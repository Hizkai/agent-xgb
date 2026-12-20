# CURLIE_SEMANTIC_V2 — 语义谓词 v2（与强基线互补）+ 同预算词法对照

> C3（Semantic）· Phase 2 Round 3 · 2026-12-20
> 协议：`docs/campaign2/annex_curlie.md`（14 个 OvR binary；主指标 macro-F1 @ 逐类 val 阈值；train 拟合、val 发现、**test 未读**）。
> 基线：C2 的最强经典基线 `B_char_lr`（`docs/campaign2/CURLIE_BASELINES.md`）。评估 / 残差阶段 / 规则层：C4 的 `curlie_harness.py` 与 `agentxgb.evaluation` 多标签 v2。
> 代码：`experiments/campaign2/curlie_semantic_v2.py`（实验）、`curlie_semantic_v2_report.py`（本文件生成器）；结果：`results/campaign2/curlie_semantic_v2.json`。

---

## 0. 结论速览

1. **基线对齐完成**：C4 评估器在 C2 的 val 概率上复算 macro-F1 **{{B_CHAR_LR_MACRO_F1}}** / micro-F1 {{B_CHAR_LR_MICRO_F1}} / mAP {{B_CHAR_LR_MAP}}，阈值向量与 C2 一致；我按同一配置重拟合的 val 概率与 C2 缓存最大差 2.98e-08。上一轮 provisional 0.3703 的差异来自**阈值政策与多标签口径**（C2 的 `@0.5` 读数 0.3826 与之接近），以及未收敛的 lbfgs multinomial（§1）。
2. **三个 ≤60 列的语义块在残差阶段（`base_margin` = logit(base OOF)，XGB 120 棵）**：
   - `resid_A`（先验谓词 top-60）：macro-F1 {{RESID_A_MACRO_F1}}，Δ {{DA_MACRO}}；
   - `resid_B`（挖掘的组合谓词 top-60：token 对 + TLD×token）：macro-F1 {{RESID_B_MACRO_F1}}，Δ {{DB_MACRO}}；
   - `resid_C`（同预算词法对照 top-60：单词 + token 内 char bigram）：macro-F1 {{RESID_C_MACRO_F1}}，Δ {{DC_MACRO}}。
3. **P3b 硬门（语义块 − 词法对照）**：`resid_B − resid_C` Δmacro-F1 {{DBC_MACRO}}（MDE80 {{DBC_MDE}}）。
4. **拼接诊断（LR 已修好：liblinear OvR，alpha=0.1 ≡ C=10，max_iter=300）**：`concat_A − B_char_lr` {{DCONA_MACRO}}；`concat_B − B_char_lr` {{DCONB_MACRO}}。
5. **规则层**（稀有精确谓词，支撑 5–29，精确率 ≥0.8，lift ≥2）：见 §3.4；`resid_A+rules − resid_A` {{DRULES_MACRO}}。
6. **结论**：在 Curlie 域名字符串上，语义谓词对强 char-ngram 线性基线**没有有意义增量**。最好的块（先验概念谓词 top-60）Δmacro-F1 {{DA_MACRO}}：统计显著、高于实测 MDE80（{{DA_MDE}}），但低于 annex 的最小有意义效应 0.01；组合谓词 {{DB_MACRO}}、同预算词法对照 {{DC_MACRO}} 都不显著；规则层 {{DRULES_MACRO}}。原因与决策依据见 §4。

---

## 1. 基线对齐：上一轮 0.3703 与 C2 0.4473 的差异原因

| # | 差异 | 上一轮（C3 R2，provisional） | 本轮（C2 `B_char_lr`） |
|---|---|---|---|
| 1 | 评估口径 | 单标签子集（val 158,902 行），multinomial argmax | 完整 val（161,950 行），14 个 OvR，**逐类 val 阈值**（annex §2.1） |
| 2 | 阈值 | 无（argmax） | 每类在 {0.05…0.95} 上最大化 F1；C2 的 `@0.5` 敏感性读数 0.3826 |
| 3 | 线性模型 | lbfgs multinomial，C=1.0，tol 1e-3，**100 轮未收敛** | liblinear OvR，alpha=0.1（≡ C=10），max_iter=300（收敛） |
| 4 | 词表 | char_wb 2–5，min_df=3，**48.5 万维** | 同上但 **≤5 万维**（max_features=50000） |
| 5 | XGB 基线 | SVD(64)（EVR 0.075）+ 结构 → 0.2027 | C2 的 `B_tfidf_svd128_xgb` 0.2796（同属弱基线） |

对齐校验：

{{T_BASE}}

所以上一轮的「拼接负增量 −0.0129」里有一部分是**优化假象**（组合模型特征更多、同样 100 轮更欠收敛），本轮用收敛的 LR 重测（§3.5）。

---

## 2. 语义谓词 v2：什么形式与 char n-gram 互补

### 2.1 为什么是「组合」

char_wb 2–5 gram 的线性模型对每个 token / 子串的贡献是**可加的**：它能看见 `news`、`local`、`shop`、`sale`，但看不见「同时出现」。v2 的组合谓词 = 同一域名里两个 token 共现（`news + local`、`shop + sale`、`bank + loan`），或 **TLD × 词义**（`.de + schule`、`.ru + …`）。这是加性 n-gram 模型在形式上表达不了的交互项，也是本轮唯一有先验理由认为「不是词法冗余」的形式。层级（子域 vs SLD）在 Curlie 上不可用：只有 0.5% 的行有非 `www` 子域；否定 / 意图类谓词在域名字符串里没有对应物。

### 2.2 候选与挖掘（provenance = 挖掘，selection bias）

- 候选空间（train 支撑 ≥30）：**B = token 对 + TLD×token 共 587 个**（80.7% 的域名只有一个 token，所以共现对很少）；**C = 单词 + token 内 char bigram 共 1,661 个**；A = v1.1 的 115 个先验谓词。
- 挖掘：train 上 base 的 2 折 OOF 残差 `g = p − y`、`h = p(1−p)`，按 W3 的残差增益 `½G²/(H+λ)`（λ=1）逐类排序，`|w| ≤ 3`，按命中集 Jaccard ≥0.8 去重，每块取 **top-60**。三个块用**同一程序、同一预算**，差别只在候选空间。
- A 的谓词本身是先验的（v1.1），但「取哪 60 个」是挖掘；B、C 完全是挖掘。**val 没有参与挖掘**，所以 val 上的 Δ 是对「挖掘程序」的样本外读数；但三个块都在同一个 val 上比较，winner's curse 仍在（确认靠 pristine test）。

### 2.3 各块的 top 谓词

A（先验谓词，按残差增益）：

{{T_BLOCK_A}}

B（组合谓词）：

{{T_BLOCK_B}}

C（词法对照）：

{{T_BLOCK_C}}

---

## 3. 结果（val）

### 3.1 主表

{{T_MODELS}}

### 3.2 增量（配对 bootstrap，B=2000，行重采样，共享重采样）

{{T_DELTAS}}

### 3.3 逐类 F1

{{T_PERCLASS}}

读法：`resid_A` 的增益集中在 **Games**（+0.0154 [+0.0088, +0.0225]，唯一量级可观的类）与 Computers / Science / Society / Reference / Sports / Arts（+0.002–0.003，CI 不含 0）；C2 指出的稀有短板类 Kids / News / Home 点估计 +0.005 左右但 CI 含 0（正例少）；Business / Shopping / Recreation ≈ 0。`resid_B` / `resid_C` 在任何类上都没有超过 ±0.003。

### 3.4 规则层

{{T_RULES}}

### 3.5 拼接诊断（LR 修好）

见 §3.2 的 `concat_A − B_char_lr` / `concat_B − B_char_lr`。按 annex §5，**拼接不是候选结构**（候选 = base + 语义残差层），这里只用来回答「上一轮的负增量有多少是优化假象」。

---

## 4. 结论与给 C1 的决策依据

**结论：在 Curlie 域名字符串上，语义谓词对强 char-ngram 线性基线没有有意义增量。**

| 块（残差阶段，≤60 列） | Δmacro-F1 vs `B_char_lr` | 判读 |
|---|---|---|
| A 先验概念谓词 top-60 | {{DA_MACRO}}（MDE80 {{DA_MDE}}） | 统计显著、高于 MDE80，但 < annex 的最小有意义效应 0.01 |
| B 组合谓词（token 对 + TLD×token） | {{DB_MACRO}} | 不显著 |
| C 同预算词法对照（单词 + char bigram） | {{DC_MACRO}} | 不显著 |
| 规则层（稀有精确规则） | {{DRULES_MACRO}} | 无 |

**P3b 硬门（语义块 − 同预算词法对照）**

- 组合块 − 词法对照：{{DBC_MACRO}} → **不过**。
- 先验块 − 词法对照：{{DAC_MACRO}} → 过，但量级只有 0.003。

**原因分析**

1. **冗余**：char 2–5 gram 线性模型已经覆盖单词级信号——同预算的「单词 + token 内 char bigram」对照只值 {{DC_MACRO}}（不显著）。语义谓词里「词法那一半」几乎没有增量，这与 Phase 1 在 CERT 上的机制不同（CERT 是语义线索只覆盖一半正例）。
2. **覆盖 + 挖掘过拟合**：组合谓词的空间很小（支撑 ≥30 的 token 对 + TLD×token 只有 587 个），因为 80.7% 的域名只有一个 token，能表达的非加性交互本来就少；而且按 OOF 残差增益挖出来的高分项多是「.de + 两三个字母的缩写」（`hs`、`ra`、`edv`、`w`…，支撑 30–130），同一批 token 在词法对照里也排最前——它们在 val 上不泛化（两个块都不显著），是典型的「在小支撑上拟合 OOF 噪声」；支撑 5–29 的稀有精确规则取前 60 条（按精确率 × log 支撑排序）全部通过审计（如 `tischtennis`→Sports、`schachfreunde`→Games、`dr + praxis`→Health），但合计只动 {{DRULES_MACRO}}——单条规则覆盖的行太少，macro-F1 对此不敏感。
3. **唯一有贡献的是「概念级聚合」**：A 块把大量表面形式（多语种词干、TLD 组）映射到少数概念列，残差树在同样 60 列里拿到更多统计功效；这是 A − C = {{DAC_MACRO}} 的来源。在域名任务上，「语义」的价值不是新词或新组合，而是**把已有词聚成概念**。
4. **上一轮的「拼接负增量」主要是优化假象**：LR 收敛后拼接 A 块是正的（{{DCONA_MACRO}}），但仍小于残差阶段（{{DA_MACRO}}）。候选结构（base + 语义残差层）本身没有问题。

**给 C1 的决策依据**

- 按 annex P1（test 上 Δ ≥ max(0.01, 实测 MDE80)），当前语义候选**过不了门**：发现期最好的 Δ 是 0.0036；headroom 虽然大（base 0.4473），但语义块能拿到的空间只有 0.003–0.004。
- 建议把「Curlie 域名上语义谓词对强 char-ngram 线性基线无有意义增量」作为本数据集上的结论记录；Curlie 保留为「弱语义 gap」对照集。
- 若继续在 Curlie 上做语义生长，唯一有证据的方向是**概念级聚合**（扩充 / 合并 / 剪枝先验概念集，按残差增益与命中集重叠做 grow / prune），预期上限约 +0.005 macro-F1，不足以支撑 P1。语义生长的主战场建议移到语义 gap 更大的数据集（IAB News 正文 / Civil Comments，按 H3 检验）。
- 方法层面可复用的结论：拼接不是候选结构（annex §5），残差阶段在同一块上更好；挖掘「组合」谓词在单词级任务上无效；同预算词法对照是区分「概念聚合」与「词法冗余」的有效工具，应作为每轮的固定对照。

---

## 5. 边界

1. **test 未读**；全部读数是 train 拟合 → val。三个块的挖掘只用 train 的 OOF 残差，但都在同一个 val 上比较与挑选。
2. 残差阶段用了 120 棵树（C4 缺省 200），为时间盒；结论方向不依赖这个数，但绝对值应在 C4 缺省配置下复核。
3. 组合谓词的候选空间很小（587 个，支撑 ≥30）；支撑更低的共现对（5–29）只进规则层。
4. 本轮**没有**做 shuffled-placebo 与同支撑随机对照（P3c），也没有做嵌套选择复现；P3b 的词法对照是本轮唯一的机制对照。
5. 挖掘用的残差来自 2 折 OOF（每折 28 万行训练），比全量 base 弱，所以「base 已经会的东西」在残差里被高估了一点；这会**低估**语义块的上限。
6. 规则层的精确率 / lift 是在 train 上算的，阈值（≥0.8 / ≥2）是预注册的 annex 口径，不是调出来的。
