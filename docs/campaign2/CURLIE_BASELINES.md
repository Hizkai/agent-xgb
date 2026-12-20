# CURLIE_BASELINES — Phase 2 Round 2：Curlie 全量加载、退化审计与最强经典基线族

> 生成：2026-12-20 · 作者：C2（Data Scout / EDA）
> 数据：`tasksource/curlie-domains`（HF；CC BY 4.0；原生 train / validation / test）
> 脚本：`experiments/campaign2/curlie_data.py`、`curlie_baselines.py`、`curlie_audit_extra.py`
> 结果：`results/campaign2/curlie_audit.json`、`curlie_audit_extra.json`、`curlie_baselines.json`
> 纪律：**只读 train/val 标签做发现；test 只读 `domain` 列做审计，未读 test 标签**；所有 val 阈值在 val 上选定（annex §2.1/§3.2），test 留给确认；未修改 C4 harness / PROTOCOL / annex。

## 0. 结论速览

- **全量数据已落地并通过指纹校验**：train 566,826 / validation 161,950 / test 80,976；sha256[:16] 与 `annex_curlie.md` 一致（`9973792d9b592814` / `0096b4fb4ec36f7a` / `554062ff0661841d`）；缓存 `.cache/campaign2/curlie/`。
- **退化审计通过（两项需披露）**：
  - exact duplicate 跨/内 split 均为 **0**，空值 0，跨 split domain overlap 0；
  - 规范化（小写 + 去前导 `www.`）后出现 2 个无点边界域名：`uz`（来自 `www.uz`）、`coop`（来自 `www.coop`）——已披露，未改动事实；
  - 同 stem（首段字符串）跨 TLD 的 val 行占 **6.72%**（test 6.86%）；据此做的描述性敏感性 macro-F1 为 **0.4474**（完整 val 0.4473）→ **无品牌泄漏影响**；
  - TLD-only 捷径探针 macro-F1 **0.1752**（mAP 0.1176 / AUC 0.6247），**远低于最强基线 0.4473**；长度/点数/数字/连字符/段数的单特征 macro-|AUC| 仅 0.506–0.546 → 任务**不是 TLD/结构捷径主导**。
- **最强经典基线 = `B_char_lr`**：char TF-IDF（`char_wb` 2–5 gram，vocab ≤ 50k，min_df=3，sublinear_tf）+ **OvR LogisticRegression（liblinear，C=10）**。
  - val：**macro-F1 = 0.4473**、micro-F1 **0.5363**、mAP **0.4366**、macro-AUC **0.8447**、exact-match **0.4176**、accuracy **0.5405**（单标签行 0.5452；macro-F1@0.5 = 0.3826）。
  - 对比 majority（B_maj）macro-F1 **0.1106** / acc **0.3051**：headroom 0.553，满足 annex H1'（≤0.85）与 H2'（≥0.15 且 acc ≥ majority+0.10）。
- **Runner-ups**：`B_charword_sgd` 0.4404、`B_char_sgd` 0.4353（极快：7s）、`B_word_lr` 0.2403、`B_tfidf_svd128_xgb` 0.2796、`B_struct_xgb` 0.1975、`B_maj` 0.1106。
- **对 C3/C4 的交付**：最强经典基线配置、14 类 val 阈值、val 概率文件（`.cache/campaign2/curlie/val_prob_char_lr.npy`）与 `results/campaign2/curlie_baselines.json` 已就绪；所有 test 标签仍未读取。

---

## 1. 数据加载与统一帧

### 1.1 文件与指纹（实测）

| split | rows | 文件大小 | sha256[:16] | 用途 |
|---|---:|---:|---|---|
| train | 566,826 | 10,741,934 B | `9973792d9b592814` | 拟合 |
| validation | 161,950 | 3,275,164 B | `0096b4fb4ec36f7a` | 发现/选择/阈值 |
| test | 80,976 | 1,725,476 B | `554062ff0661841d` | **pristine；仅 domain 列已读** |

来源：`https://hf-mirror.com/datasets/tasksource/curlie-domains`（HF 直连超时，使用镜像；`curlie_data.py` 可复现下载）。字段：`domain`（apex domain，无页面正文）、`labels`（list[int] 0–13）。

### 1.2 统一帧（`.cache/campaign2/curlie/`）

- `unified_train.parquet` / `unified_validation.parquet`：列 = `domain`（规范化：小写、去前导 `www.`）、`y_0..y_13`（14 个 binary）、`y_single`（`labels[0]`，即 binary 向量 argmax；98.1% 行为单标签时即唯一标签）、`split`。
- `unified_trainval.parquet`：train + validation 合并（发现池；不含 test）。
- `test_domains.parquet`：仅 `domain` + `split='test'`（**test 标签未读**；供审计/未来确认脚本使用）。
- 类目映射（id → 名称）：`0 Arts, 1 Business, 2 Computers, 3 Games, 4 Health, 5 Home, 6 Kids and Teens, 7 News, 8 Recreation, 9 Reference, 10 Science, 11 Shopping, 12 Society, 13 Sports`。

### 1.3 类别分布（train 正例 / val 正例）

| 类目 | train | val | 占 train |
|---|---:|---:|---:|
| Arts | 50,476 | 14,514 | 8.9% |
| Business | 172,452 | 49,489 | 30.4% |
| Computers | 34,539 | 9,897 | 6.1% |
| Games | 8,385 | 2,436 | 1.5% |
| Health | 35,417 | 10,045 | 6.2% |
| Home | 8,409 | 2,458 | 1.5% |
| Kids and Teens | 5,958 | 1,770 | 1.1% |
| News | 6,509 | 1,905 | 1.1% |
| Recreation | 48,317 | 13,756 | 8.5% |
| Reference | 17,937 | 5,103 | 3.2% |
| Science | 22,562 | 6,589 | 4.0% |
| Shopping | 47,325 | 13,287 | 8.3% |
| Society | 79,580 | 22,572 | 14.0% |
| Sports | 40,017 | 11,290 | 7.1% |

- 多标签比例：train **10,698 (1.89%)**、val **3,048 (1.88%)**、test 1,454 (1.80%，C1 审计)；标签数分布 train `1/2/3/4 = 556128/10354/329/15`，val `158902/2938/107/3`。
- 不平衡显著（Business 30.4% vs Kids and Teens 1.1%）→ 主指标按 annex 使用 **macro-F1**，不能只看 accuracy。

---

## 2. 退化审计（annex §1.3 补全）

### 2.1 完整性 / 重复 / 域质量

| 检查 | train | validation | test（仅 domain） |
|---|---:|---:|---:|
| rows | 566,826 | 161,950 | 80,976 |
| unique domains | 566,826 | 161,950 | 80,976 |
| within-split duplicate domains | 0 | 0 | 0 |
| train∩val / train∩test / val∩test | — | 0 | 0 |
| null / whitespace / uppercase / slash / port / IPv4 | 0 | 0 | 0 |
| domain length min / p50 / p99 / max | — | — | 2 / 14 / 29 / 66 |
| no-dot domains（规范化后） | 1 (`uz`) | 1 (`coop`) | 0 |
| punycode `xn--` | — | — | 779（总计） |
| 原始 `www.` 行 | 13 | 2 | — |

> 规范化口径严格按 annex：lowercase + 去前导 `www.`。去 `www.` 后 `www.uz → uz`、`www.coop → coop` 两个边界值；它们在 train/val 各 1 行，**未从数据删除**；若 C1/C4 harness 对 length/no-dot 做过滤，需要一致处理并冻结。

### 2.2 TLD 分布（train）

`com` 222,572 (39.3%)、`de` 73,719、`org` 52,841、`jp` 20,218、`net` 16,757、`ru` 16,739、`uk` 16,651、`nl` 16,334、`it` 15,501、`ch` 9,412；train 共 **448 个唯一 TLD**，val 312、test 240（本审计实测）。

### 2.3 品牌/同 stem 跨 split（annex §1.3.1）

- `stem` 定义：第一个 `.` 之前的子串（近似注册名，未使用 PSL）。
- val 中 **10,875 / 161,950 = 6.72%** 行与 train 有同 stem（不同 TLD；如 `123recht.net` vs train `123recht.de`）；test 中 5,551 / 80,976 = **6.86%**；train 行与 val 同 stem 占 2.71%。
- **敏感性读数（描述性）**：`B_char_lr` 在去掉 val 同 stem 行后的 151,075 行上（阈值在该子集重选）macro-F1 **0.4474**、micro-F1 0.5362、mAP 0.4370、AUC 0.8450、acc 0.5400 —— 与完整 val（0.4473）几乎一致 → **同品牌跨 TLD 不是泄漏/捷径来源**；仍按 annex 披露 6.72% 规模。

### 2.4 捷径单特征探针（annex §1.3.2）

| 探针 | macro-F1 | micro-F1 | mAP | macro-AUC | accuracy | 说明 |
|---|---:|---:|---:|---:|---:|---|
| TLD-only（train TLD 类先验，Laplace-20） | **0.1752** | 0.2354 | 0.1176 | 0.6247 | 0.3427 | 448 个 train TLD；val 未见 TLD 35 行回退全局先验 |
| 最强基线 `B_char_lr`（对照） | **0.4473** | 0.5363 | 0.4366 | 0.8447 | 0.5405 | — |
| 数值特征：length | — | — | — | **0.5461**（macro |AUC|） | — | 14 类方向无关平均 |
| 数值特征：n_dots / n_segments | — | — | — | 0.5151 / 0.5151 | — | 同上 |
| 数值特征：n_digits / n_hyphens | — | — | — | 0.5056 / 0.5188 | — | 同上 |

> 结论：TLD-only 远低于最强基线（0.175 vs 0.447）；结构单特征 AUC ≈ 0.5–0.55，**任务不由 TLD/长度/数字等捷径主导**，语义词根/TLD 组合仍有大量空间。

### 2.5 headroom / floor 复核（annex §1.4）

- 最强经典 `B_char_lr` val **macro-F1 0.4473 ≤ 0.85** → **H1' 通过**；`1 − F1 = 0.553`，远大于 4×预期MDE。
- accuracy **0.5405** ≥ majority 0.3051 + 0.10（差 0.235）且 macro-F1 0.4473 ≥ 0.15（≈4× majority macro-F1 0.1106）→ **H2' 通过**。
- 预期 headroom 极大（Phase 1 T2 的 0.0061 不可同日而语）；后续 C3/C4 可在 val 上观察 Δmacro-F1 ≥ 0.01 的候选。

---

## 3. 最强经典基线族（train 拟合 → val 评估）

### 3.1 口径与阈值政策

- 严格按 `annex_curlie.md`：
  - 14 个独立 OvR binary；**主指标 macro-F1 @ 每类 val 阈值**（阈值网格 `0.05,0.10,…,0.95`；F1 最大，并列取最小阈值）；
  - 辅：micro-F1、mAP、macro-AUC、exact-match、hamming；`@0.5` 为敏感性；
  - accuracy：`argmax(14 probs)` 对 `y_single`（全量 + 单标签 98.1% 子集）；
  - **所有模型都在完整 train（566,826）拟合，val（161,950）阈值/评估**；test 标签未读。
- 超参数网格在固定 100k train / 30k val 子样本上比较（不接触 test），选定后**用全量 train 重拟合**；并列规则 `macro-F1 差 ≤ 0.003 时取更小/更简 C/alpha`（避免无意义选最大 C）。

### 3.2 基线结果（val）

| 模型 | 维度/特征 | macro-F1（主） | micro-F1 | mAP | macro-AUC | exact-match | acc（all / single） | macro-F1@0.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **B_char_lr ★** | char TF-IDF 2–5 ≤50k + OvR LR C=10 | **0.4473** | **0.5363** | **0.4366** | **0.8447** | **0.4176** | **0.5405 / 0.5452** | 0.3826 |
| B_charword_sgd | char+word union + SGD (alpha=3e-6) | 0.4404 | 0.5323 | 0.4268 | 0.8432 | 0.4044 | 0.5322 / 0.5366 | 0.2935 |
| B_char_sgd | char TF-IDF + SGD (alpha=3e-6) | 0.4353 | 0.5295 | 0.4196 | 0.8416 | 0.3966 | 0.5295 / 0.5340 | 0.2794 |
| B_tfidf_svd128_xgb | char TF-IDF→SVD128→XGB OvR | 0.2796 | 0.3713 | 0.2489 | 0.7448 | 0.1996 | 0.4027 / 0.4053 | 0.1232 |
| B_word_lr | word TF-IDF 1–2 ≤50k + OvR LR C=10 | 0.2403 | 0.3403 | 0.2069 | 0.6873 | 0.1119 | 0.3975 / 0.4002 | 0.1467 |
| B_struct_xgb | 结构域名 81 维 + XGB OvR | 0.1975 | 0.2981 | 0.1471 | 0.6638 | 0.0675 | 0.3497 / 0.3518 | 0.0420 |
| B_maj | 每类 train 先验（阈值政策） | 0.1106 | 0.1983 | 0.0728 | 0.5000 | 0.0000 | 0.3051 / 0.3059 | 0.0000 |

**说明**：

- `B_char_lr` 的 macro-F1（0.4473）与 `B_char_sgd`（0.4353）/ `B_charword_sgd`（0.4404）同属 char n-gram 线性家族；**LR C=10 略胜**，符合「char TF-IDF 线性是最强经典」预期。
- word TF-IDF（1–2 gram）vocab 很小（28,031，word token 主要是域名段），明显弱于 char n-gram（0.2403 vs 0.4473）。
- `B_tfidf_svd128_xgb`：char 50k → SVD(128) 仅解释 16.5% 方差，信息压缩损失大；XGB 弱于线性。
- `B_struct_xgb`：81 维（21 数值 + top-60 TLD one-hot）；结构信息有限，macro-F1 0.1975，但显著高于 majority。
- `B_char_lr` **未做 class_weight**；若要优化 macro-F1 可另试 balanced（本报告不把它算作主基线；annex 预注册 C 网格无 class_weight 变化）。

### 3.3 最强基线 `B_char_lr` 细节（供 C3/C4 复用）

- **特征**：`TfidfVectorizer(analyzer='char_wb', ngram_range=(2,5), max_features=50000, min_df=3, sublinear_tf=True)`，在 normalize 后的 domain 上 fit（train only；val transform）。
- **模型**：`OneVsRestClassifier(LogisticRegression(C=10, solver='liblinear', max_iter=300, random_state=42))`；14 个 binary（liblinear）；训练 566,826 × 14。
- **阈值**（`B_char_lr`，val 选定，顺序 0..13；写入 JSON）：
  `[0.25, 0.30, 0.25, 0.25, 0.35, 0.20, 0.15, 0.15, 0.30, 0.30, 0.20, 0.25, 0.35, 0.30]`
- **per-class val F1（tuned）**：Arts 0.4374、Business 0.6415、Computers 0.4171、Games 0.4216、Health 0.5485、Home 0.3148、Kids and Teens 0.2415、News 0.3365、Recreation 0.4886、Reference 0.5143、Science 0.3037、Shopping 0.3937、Society 0.5974、Sports 0.6053。
- **per-class mAP / AUC** 见 `results/campaign2/curlie_baselines.json`；稀有类（Kids/News/Science/Home）仍有提升空间，macro 主指标会被其拉低。
- **可复用缓存**（gitignored）：`.cache/campaign2/curlie/val_prob_char_lr.npy`（161,950×14 float32）、`val_prob_char_sgd.npy`、`val_prob_charword_sgd.npy`、`val_prob_word_lr.npy`、`val_prob_svd128_xgb.npy`、`val_prob_struct_xgb.npy`、`val_y.npy`、`val_y_single.npy`。

### 3.4 网格与选择记录

| 模型 | 网格（100k/30k 子样本 macro-F1） | 选定 | 全量 val macro-F1 |
|---|---|---|---:|
| B_char_lr | C=0.1: 0.2730 · C=1: 0.3863 · C=10: 0.3950 | **C=10** | **0.4473** |
| B_char_sgd | alpha=3e-7: 0.3721 · 3e-6: 0.4021 · 1e-5: 0.3872 | **3e-6** | 0.4353 |
| B_word_lr | C=0.1: 0.1800 · C=1: 0.2097 · C=10: 0.2180 | **C=10** | 0.2403 |
| B_charword_sgd | alpha=3e-7: 0.3610 · 3e-6: 0.4002 · 1e-5: 0.3847 | **3e-6** | 0.4404 |
| B_tfidf_svd128_xgb | 固定：SVD128、n_est=100、depth=6、lr=0.1 | — | 0.2796 |
| B_struct_xgb | 固定：81 维、n_est=120、depth=6、lr=0.1 | — | 0.1975 |

### 3.5 与 annex §4 的偏差披露

1. **B_charword**：annex 规定 char+word TF-IDF + LR（C 网格）。LR 在 100k×~78k 稀疏并集上单次 liblinear 拟合已耗时 >5 分钟，全量不可行；本报告改用 **SGD log-loss（alpha 网格，选定 3e-6）**，记为 `B_charword_sgd`（macro-F1 0.4404）。`B_char_lr` 仍按 annex 完整运行（liblinear C 网格，选定 10）。
2. **B_tfidf_xgb**：annex 写「TF-IDF top-20k + XGB OvR」；本报告使用 **char TF-IDF→SVD128→XGB OvR**（任务 prompt 允许 SVD/hashing 压缩）。XGB 基线显著弱于线性（0.2796），不影响最强基线判定。
3. **B_emb 参考线**：本 C2 轮次**未运行**冻结编码器 embedding + LR（需要独立冻结编码器/模型下载；由 C4/C3 的 harness 或专门 embedding worker 补；报告与确认必须披露）。
4. **网格选择**：annex 要求「val 选小网格」，本报告在 100k/30k 固定子样本上选 C/alpha（仍只用 train/val，无 test）；最终模型用**全量 train** 重拟合；阈值在完整 val 上重选（annex 阈值政策）。
5. `B_maj` 使用 train 类先验概率（annex §4），不是 one-hot 多数类；因此 macro-F1 0.1106（多数 one-hot 的 macro-F1 会更低），披露供对照。

---

## 4. 推荐（给 C3/C4）

1. **最强经典基线冻结候选 = `B_char_lr`**（char TF-IDF 2–5 ≤50k + OvR LR C=10）：
   - 训练：train 566,826；val 评估；**test 未读**；
   - val 主指标 **macro-F1 0.4473**（阈值向量见 §3.3），辅 micro-F1 0.5363 / mAP 0.4366 / macro-AUC 0.8447 / acc 0.5405；
   - 已保存 val 概率（`.cache/campaign2/curlie/val_prob_char_lr.npy`）与 `val_y.npy`，可供 C3/C4 做配对 Δ/CI（B=2000/5000）。
2. **快速迭代基线**：`B_char_sgd`（0.4353，全量训练/预测仅 ~7s；alpha=3e-6）或 `B_charword_sgd`（0.4404，~8s）可用于候选筛选；最终对照仍建议用 `B_char_lr` 以免被质疑基线弱。
3. **对语义生长候选的提示**：
   - 任务不是 TLD/结构捷径（TLD-only 0.1752；结构单特征 AUC≈0.5–0.55），char 线性 0.4473 仍有 >0.55 的 headroom；
   - 稀有类（Kids and Teens 0.2415 / News 0.3365 / Science 0.3037 / Home 0.3148）是 macro-F1 的主要短板，语义谓词若能改善稀有类，macro 增益可能明显；
   - 候选评估必须按 annex：**阈值在 val 上逐类选**、`macro-F1` 为主，且同时报告 mAP/AUC 与 per-class。
4. **C1 备注**：
   - 2 个 `www.` 边界域名（`uz`, `coop`）与 6.72% 同 stem 跨 TLD 已在 §2 披露；品牌敏感性无影响；
   - 若要严格对齐 annex §4，C4 harness 可再跑 `B_charword_lr`（LR）与 `B_emb`；本轮 C2 的 `B_charword_sgd`/`B_tfidf_svd128_xgb` 已作为等效/替代家族记录。

---

## 5. 复现与文件

```sh
# 1) 下载（若缓存缺失）并构建统一帧 + 审计
uv run python -m experiments.campaign2.curlie_data

# 2) 基线族（train → val；全量拟合；会写 results + val 概率缓存）
uv run python -m experiments.campaign2.curlie_baselines

# 3) annex §1.3 补全审计（品牌/捷径/单特征/敏感性）
uv run python -m experiments.campaign2.curlie_audit_extra
```

| 文件 | 内容 |
|---|---|
| `experiments/campaign2/curlie_data.py` | hf-mirror 下载、规范化、统一 parquet、退化/类别/TLD/重复审计（test 仅 domain） |
| `experiments/campaign2/curlie_baselines.py` | 完整基线族：B_maj / B_char_lr / B_char_sgd / B_word_lr / B_charword_sgd / B_tfidf_svd128_xgb / B_struct_xgb；val 阈值政策 + 网格 + 结果 JSON + val 概率缓存 |
| `experiments/campaign2/curlie_audit_extra.py` | 同 stem 品牌重叠、TLD 捷径、结构单特征 AUC、去品牌敏感性 |
| `results/campaign2/curlie_audit.json` | 数据规模/重复/长度/TLD/类别/多标签审计（test 无标签） |
| `results/campaign2/curlie_audit_extra.json` | 品牌重叠与捷径探针 |
| `results/campaign2/curlie_baselines.json` | 全部基线 val 指标、阈值向量、per-class F1/AP/AUC、网格、最强基线选择 |
| `.cache/campaign2/curlie/` | 原始 3 parquet + unified parquet + val 概率/标签缓存（gitignored） |

**边界声明**：未读 test 标签；所有超参/阈值/模型选择只用 train（拟合）+ val（发现）；test 仅以 `domain` 列参与重复/TLD 审计，未进入任何特征拟合或标签统计。`B_emb` 与 LR-union 的替代/未跑项已在 §3.5 披露。
