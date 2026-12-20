# CIVIL_BASELINES — Phase 2 Round 3：Civil Comments 数据准备、退化审计与经典基线族

> 生成：2026-12-20 · 作者：C2（Data Scout / EDA）
> 数据：HF `google/civil_comments`（CC0-1.0；原生 train / validation / test）
> 脚本：`experiments/campaign2/civil_data.py`、`experiments/campaign2/civil_baselines.py`
> 结果：`results/campaign2/civil_audit.json`、`results/campaign2/civil_baselines.json`
> 纪律：**test 未下载、未读取**；发现阶段只用 train shard 0 的固定 200k 分层子样本 + 去重后 validation；阈值/超参只用 val；未修改 C4 harness、PROTOCOL 或 annex。

## 0. 结论速览

- **实际 schema 是 7 个 float target + `text`（不是 8 个）**：`toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit`。`severe_toxicity` 极稀有：train shard 0（902,437 行）仅 **2** 个 ≥0.5 正例，validation 中 **0** 个 → 在 val 上 PR-AUC/AUC 不可定义，只能作描述性披露。
- **下载量**：`train-00000-of-00002.parquet`（902,437 行，193,527,147 B）+ `validation-00000-of-00001.parquet`（97,320 行，20,955,569 B），合计 **999,757 行 / 214,482,716 B（≈204.6 MiB）**；缓存 `.cache/campaign2/civil_comments/`。test 未下载/未读；train 第二分片未下载（任务允许 train 可用分片）。
- **200k 分层样本**：从 train shard 0 按 4 个 primary target 的 16 种二值模式做比例分层，seed 42；标签率与 shard 0 全量几乎一致（toxicity 7.7735% vs 7.7733%，insult 5.7520% vs 5.7516%）。
- **跨 split 精确重复触发预注册去重规则**：normalized exact 重复占 validation **782/97,320 = 0.8035%**（>0.1% 阈值；raw exact 为 691 行 / 0.710%）。按 annex「train 优先、val/test 移除」删除 782 行 val，得到正式发现 val **96,538 行（99.2%）**；残余 MinHash 近重复 val 仅 72 行（0.0746%）。
- **最强经典基线 = `B_charword_sgd`**（char_wb 3–5 + word 1–2 sublinear TF-IDF，各 50k，union 100k；SGD log-loss，alpha=3e-6）：
  - validation（dedup，96,538 行）：**toxicity PR-AUC = 0.6911**；4-task macro PR-AUC **0.5420**；macro ROC-AUC **0.9547**；macro-F1（val-tuned）**0.5335**；Recall@1% **0.3497**。
  - 相对 majority（toxicity PR-AUC 0.0791），headroom 充足（AP 距 1.0 仍有 0.309；macro-F1 距 1.0 有 0.467）。
- **并列提示**：`B_charword_lr`（C=1）toxicity PR-AUC **0.6909**、4-task macro PR-AUC **0.5398**、macro AUC **0.9554**、macro-F1 **0.5345**，与 `B_charword_sgd` 实质并列（Δtox AP = 0.00024，远小于 MDE）。按预注册「val 主指标最高」冻结建议：**`B_charword_sgd`**；`B_charword_lr` 作为并列敏感性基线保留。
- **headroom 判定**：toxicity ROC-AUC 0.9368 ≤ 0.95；4-task macro ROC-AUC 0.9547 略高于 0.95，但主指标 PR-AUC 0.6911 / macro-F1 0.5335 仍有明显 headroom。建议 C1 以任务等价指标（PR-AUC / macro-F1）记录 D4，并显式披露该边界。

---

## 1. 数据下载、schema 与统一帧

### 1.1 实际下载文件（hf-mirror）

| split / shard | 行数 | 文件大小 | sha256 | 用途 |
|---|---:|---:|---|---|
| train shard 0 | 902,437 | 193,527,147 B | `c20f01c3aecbdd942886cacb0ee67e995df33bc712a622fde75927ed3d6ccefe` | 200k 分层样本池 |
| validation | 97,320 | 20,955,569 B | `2e0eb65474e7e1290df8689fc93eea783160c898c09ae15382c0a9662367bd03` | 发现/选择；去重后评估 |
| test | 97,320（数据集卡） | 未下载 | — | **pristine，确认阶段单次读取；C2 未触碰** |
| train shard 1 | 902,437（数据集卡） | 未下载 | — | 受镜像带宽限制；本报告披露为范围限制 |

来源：`https://hf-mirror.com/datasets/google/civil_comments`（HF 直连超时，使用镜像）。`civil_data.py` 支持 `--download-only` 与断点续传的 4 MiB HTTP Range 分块下载。

### 1.2 schema 核定（与任务简报的 8 vs 7 差异）

下载后逐列核对：实际列为 **`text` + 7 个 float32 target**；HF 数据卡也只列 7 个 target。任务简报中的「8 个 float 标签」以实际 schema 为准：

`toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit`

二值化按 annex：`float >= 0.5 -> positive`；float 原值仅作标签构造，不作特征。`severe_toxicity` 在该数据切片上几乎不出现（train shard 0 2 例、train200k 2 例、val 0 例），不进入主复合指标。

### 1.3 200k 发现训练样本（seed 42）

- **池**：native train shard 0（902,437 行，占 native train 的 50%）；样本 **200,000 行**（shard 0 的 22.16%，全 train 的 ~11.1%）。
- **抽样**：按 `toxicity / insult / obscene / identity_attack` 四个 primary target 的 4-bit 模式做 16 层比例分层，不放回，`numpy.random.default_rng(42)`；只使用 train 标签。
- **代表性**：与 shard 0 全量标签率高度一致：

| target | shard 0 全量（902,437） | train200k | validation 原始（97,320） | validation dedup（96,538） |
|---|---:|---:|---:|---:|
| toxicity | 70,149 (7.7733%) | 15,547 (7.7735%) | 7,671 (7.8822%) | 7,635 (7.9088%) |
| severe_toxicity | 2 (0.0002%) | 2 (0.0010%) | 0 (0%) | 0 (0%) |
| obscene | 5,006 (0.5547%) | 1,109 (0.5545%) | 525 (0.5395%) | 524 (0.5428%) |
| threat | 2,095 (0.2321%) | 485 (0.2425%) | 224 (0.2302%) | 224 (0.2320%) |
| insult | 51,905 (5.7516%) | 11,504 (5.7520%) | 5,769 (5.9279%) | 5,734 (5.9396%) |
| identity_attack | 6,125 (0.6787%) | 1,357 (0.6785%) | 664 (0.6823%) | 664 (0.6878%) |
| sexual_explicit | 2,353 (0.2607%) | 553 (0.2765%) | 201 (0.2065%) | 201 (0.2082%) |

> 样本只在 shard 0 内分层，不是全 1.8M train 的严格全量分层样本；这是镜像带宽下的明确范围限制。最终确认拟合到全 train 时，C1/C4 必须重新对全 train 做精确去重并核对全量标签率。

### 1.4 统一缓存文件（`.cache/campaign2/civil_comments/`，gitignored）

- `train200k.parquet`：`text` + 7 个 float target + `y_<target>`（0/1）+ `split='train'`；200,000 行。
- `validation.parquet`：原始 validation（97,320 行）。
- `validation_dedup.parquet`：按预注册规则去除与 train200k normalized exact 重复后的正式发现 val（96,538 行），`sha256 = 3983983b0ee6e3a6418a8857695eb0e82ecc6311b38332c83b5b2cd4e396e84f`。
- `val_y.npy` / `val_y_primary.npy`：dedup val 的 7-target / 4-primary 二值标签矩阵。
- `val_prob_*.npy`：各基线的 val 概率（float32，按 `LABELS` 顺序；`B_charword_sgd` 为 `val_prob_charword_sgd.npy`）。

---

## 2. 退化审计（C2 实测，聚合-only）

### 2.1 标签结构、缺失与多标签

- 所有 7 个 target 在 train/val 中 **missing=0**；text **null=0 / empty=0 / whitespace-only=0**。
- train200k：至少一个 label ≥0.5 的行 **16,011 / 200,000 = 8.01%**；至少一个 primary label 的行 **15,931 = 7.97%**；primary 多标签行 **12,570 = 6.29%**；标签数分布 `0..5 = 183,989 / 2,843 / 11,931 / 1,105 / 123 / 9`。
- 常见软标签（0<label<0.5）并不少（例如 train200k toxicity 43,373 行、insult 38,240 行）；它们是众包标注比例，不应当作二值正例，但说明二值化损失了部分信号（披露）。
- 各 target 的 float 值大量集中在 0.0 和 0.1/0.1667/0.2/0.3/0.4/0.5 等标注比例上（属数据生成机制，非捷径；不作模型特征）。
- **不可用标签**：`severe_toxicity` 在 val 的 96,538 行中正例为 **0** → PR-AUC/AUC 无法定义，脚本输出 `null`；主指标与复合指标不包含它。`threat`（224 正例）与 `sexual_explicit`（201 正例）只作 descriptive / suggestive，不作裁决。

### 2.2 文本质量与捷径探针

| 检查 | train200k | validation dedup |
|---|---:|---:|
| char 长度 min / p01 / p50 / p99 / max | 1 / 11 / 207 / 999 / 1,737 | 1 / 12 / 204 / 999 / 1,971 |
| word 长度 p50 / p99 | 37 / 183 | 37 / 182 |
| 含 URL（`http(s)://` 或 `www.`） | 6,003 (3.00%) | 2,878 (2.98%) |
| char_length AUC vs toxicity | 0.4909 | 0.4909 |
| uppercase_ratio AUC vs toxicity | 0.4938 | 0.4995 |
| exclamation_count AUC vs toxicity | 0.5235 | 0.5211 |

→ 文本长度/大小写/感叹号不是毒性捷径；无空文本/标签缺失问题。数据集**没有 user/author ID**，因此实体级重叠不可观测；按 annex 披露，只能做行级去重审计。

### 2.3 跨 split 精确重复与预注册去重（触发）

| 检查（train200k vs validation） | 结果 | 判定 |
|---|---:|---|
| within-train raw / normalized 重复行 | 1,129 / 1,326 | 披露（train 内保留） |
| within-val raw / normalized 重复行 | 474 / 565 | 披露 |
| 跨 split **raw exact** val 行 | 691 / 97,320 = **0.710%** | >0.1% |
| 跨 split **normalized exact** val 行 | 782 / 97,320 = **0.8035%** | >0.1% → **触发** |
| normalized 共享唯一文本 / 对应 train 行 | 456 / 1,180 | 披露 |
| **按 annex 去重（train 优先）** | 移除 **782** 行 val，保留 train | val → **96,538** |

归一化规则：`NFKC + lowercase + 折叠空白`。去重后列 `validation_dedup.parquet` 供基线使用；未把 train 内重复行删除（annex 规则是 train 优先）。**注意**：本审计只对照 200k train 样本，是相对于全 train 的**下界**；若确认阶段用全 train 拟合，必须在 test 读取前对全 train 重做精确去重，并同步移除 val/test 命中行。

### 2.4 跨 split 近重复（MinHash LSH）

方法：4-word shingle；24-hash MinHash；6 bands × 4；对候选对算精确 Jaccard（阈值 0.80，至少 5 shingle）或 containment（0.90，至少 8 shingle）。

| 对照集 | 候选对 | Jaccard hits | containment hits | 命中 val 唯一行 | 占 val |
|---|---:|---:|---:|---:|---:|
| raw validation（97,320） | 20,533 | 1,179 | 1,254 | 264 | **0.2713%** |
| dedup validation（96,538） | 8,163 | 84 | 103 | 72 | **0.0746%** |

→ 精确去重后残余近重复 val 仅 0.075%；未按规则再删（annex 只预注册 exact >0.1% 的去重触发），但作为泄漏审计披露；若 C4 需要更保守的确认，可将这 72 行排除做敏感性检查（描述性）。

### 2.5 退化审计结论

- 标签缺失/空文本/无文本格式异常：**0**；长度与标点捷径弱；无 UID 重叠可审；**跨 split 精确重复触发并已按 annex 去重**。
- 任务不是「标签持续/跨窗嵌套」结构；native random split 合法（无时间字段）。
- 剩余风险：近重复 0.075%、train 内自然重复、众包比例二值化噪声、极端稀有标签（`severe_toxicity` val 0 正例）、以及本报告只覆盖 200k 发现样本而非全 1.8M train。

---

## 3. 经典基线族（200k train → 96,538 dedup val）

### 3.1 基线与超参

| ID | 特征 | 模型 | 预注册/实际网格 | 选中 |
|---|---|---|---|---|
| `B_maj` | train target prior | 常概率 | 无 | — |
| `B_word_sgd` | word TF-IDF 1–2 gram，min_df=3，max_features=50k，sublinear_tf | SGD log-loss（per-target） | alpha ∈ {1e-6, 3e-6, 1e-5, 3e-5, 1e-4} | `3e-6` |
| `B_word_lr` | 同上 | LogisticRegression（liblinear，per-target） | C ∈ {0.1, 1, 10} | `1` |
| `B_char_sgd` | char_wb 3–5 gram，min_df=3，max_features=50k，sublinear_tf | SGD log-loss | alpha ∈ {1e-6, 3e-6, 1e-5, 3e-5, 1e-4} | `3e-6` |
| `B_char_lr` | 同上 | LogisticRegression（liblinear） | C ∈ {0.1, 1, 10} | `1` |
| `B_charword_sgd` ★ | char+word union（100k 维） | SGD log-loss | alpha 同上 | `3e-6` |
| `B_charword_lr` | char+word union（100k 维） | LogisticRegression（liblinear） | C ∈ {0.1, 1, 10} | `1` |

- 网格选择规则：**只拟合 toxicity 单目标**于 200k train，按 val toxicity PR-AUC 选超参（并列容差 0.002 取更简/更正则）；随后用选中配置**重拟合 7 个 target**。所有阈值在 val 上按 F1 最大网格 `0.05..0.95` 选定（并列取最小阈值）。
- 没有使用 test；没有使用 val 调特征词表/IDF（TF-IDF 只在 train200k fit）。
- `B_tfidf_xgb` 与 `B_emb` 参考线本轮**未运行**（时间/范围限制，见 §5 披露）；本任务要求的 majority + TF-IDF word/char 线性 + 强 char+word 基线已完成。

### 3.2 主结果表（validation dedup，96,538 行）

| 模型 | toxicity PR-AUC（主） | 4-task macro PR-AUC | 4-task macro ROC-AUC | 4-task macro-F1（tuned） | macro-F1@0.5 | macro Recall@1% |
|---|---:|---:|---:|---:|---:|---:|
| `B_maj` | 0.0791 | 0.0377 | 0.5000 | 0.0647 | 0.0000 | 0.0087 |
| `B_word_sgd` | 0.6605 | 0.5094 | 0.9389 | 0.5157 | 0.3232 | 0.3383 |
| `B_word_lr` | 0.6532 | 0.4994 | 0.9378 | 0.4977 | 0.2679 | 0.3344 |
| `B_char_sgd` | 0.6791 | 0.5228 | 0.9515 | 0.5231 | 0.3690 | 0.3353 |
| `B_char_lr` | 0.6734 | 0.5158 | 0.9504 | 0.5151 | 0.3337 | 0.3322 |
| **`B_charword_sgd` ★** | **0.6911** | **0.5420** | **0.9547** | **0.5335** | **0.4037** | **0.3497** |
| `B_charword_lr` | 0.6909 | 0.5398 | **0.9554** | **0.5345** | 0.3758 | 0.3487 |

观察：

- char n-gram 比 word n-gram 强（toxicity PR-AUC +0.0186；macro PR-AUC +0.0134）；char+word union 再提供稳定增量（toxicity +0.0120；macro PR-AUC +0.0192）。
- SGD 与 LR 在 union 上实质并列：toxicity PR-AUC 差 0.00024，macro-F1 差 0.0010（LR 略高）；SGD 更快且主指标以 0.00024 略胜，按预注册主指标选 **`B_charword_sgd`**。若 C4 更重视概率校准或 macro-F1，可将 `B_charword_lr` 作为并列敏感性基线。
- 相对 majority，toxicity PR-AUC 从 0.0791 提升到 0.6911；4-task macro PR-AUC 从 0.0377 到 0.5420，说明 headroom 真实且很大。

### 3.3 最强基线 `B_charword_sgd` 的 per-target 细节（val dedup）

| target | val 正例 | 正例率 | PR-AUC | ROC-AUC | F1（tuned） | 阈值 | Recall@1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| toxicity | 7,635 | 7.9088% | 0.6911 | 0.9368 | 0.6265 | 0.25 | 0.1231 |
| severe_toxicity | 0 | 0% | — | — | 0.0000 | 0.05 | 0.0000 |
| obscene | 524 | 0.5428% | 0.4761 | 0.9666 | 0.5008 | 0.05 | 0.6660 |
| threat | 224 | 0.2320% | 0.2199 | 0.9495 | 0.3099 | 0.05 | 0.5670 |
| insult | 5,734 | 5.9396% | 0.7021 | 0.9500 | 0.6419 | 0.25 | 0.1624 |
| identity_attack | 664 | 0.6878% | 0.2985 | 0.9654 | 0.3646 | 0.10 | 0.4473 |
| sexual_explicit | 201 | 0.2082% | 0.2563 | 0.9465 | 0.3361 | 0.05 | 0.6517 |

阈值向量（按 `LABELS` 顺序）：`{toxicity: 0.25, severe_toxicity: 0.05, obscene: 0.05, threat: 0.05, insult: 0.25, identity_attack: 0.10, sexual_explicit: 0.05}`。

### 3.4 运行成本与可复现性

- 200k train + 96,538 val；8 核/16 GB 机器：完整线性基线族约 **576 s**（word TF-IDF ~24 s，char TF-IDF ~80 s，union 后 LR 最终 7-target 拟合 ~140 s）。
- 所有模型配置与网格结果在 `results/campaign2/civil_baselines.json`；val 概率缓存可直接给 C3/C4 做配对 Δ/CI，无需重训。

---

## 4. 推荐给 C3/C4 的冻结与使用方式

1. **冻结最强经典基线 = `B_charword_sgd`**：
   - 特征：`word (1,2)` + `char_wb (3,5)`，各 50k vocab、min_df=3、sublinear_tf；合并为 100k 维稀疏矩阵；
   - 头：7 个 per-target `SGDClassifier(loss='log_loss', alpha=3e-6, max_iter=50, tol=1e-4, random_state=42)`；
   - val 主指标：**toxicity PR-AUC = 0.6911**；4-task macro PR-AUC = 0.5420；macro-F1 = 0.5335；
   - 阈值冻结向量见 §3.3；val 概率文件 `.cache/campaign2/civil_comments/val_prob_charword_sgd.npy`；
   - 并列备选：`B_charword_lr`（val tox AP 0.6909；macro AUC 0.9554；macro F1 0.5345）。
2. **使用 dedup val**：C3/C4 的发现评估应使用 `validation_dedup.parquet`（96,538 行）及 `val_y.npy`；不要直接使用未去重的 `validation.parquet`（97,320 行）作为主发现读数，除非把 782 行差异作为敏感性单独报告。
3. **确认前必须补的披露/合规项**：
   - `severe_toxicity` 在 val 上 0 正例，不能进入主复合指标或做 AUC/AP 宣称；`threat`/`sexual_explicit` 正例仅 ~200，只能 descriptive；
   - 本报告用 train shard 0 的 200k 样本；确认拟合全 train 时，需按同一 normalized exact 规则对全 train 与 val/test 重做去重（本报告发现 val 命中 0.80%，是下界）；
   - `B_emb` 参考线与 `B_tfidf_xgb` 基线尚未由 C2 运行；按 annex §3，确认报告应补齐或用 C4 harness 补跑；
   - 无作者/用户 ID → 实体级重叠不可观测，已在报告中披露。
4. **指标口径**：主裁决为 test toxicity PR-AUC（单次读取），辅为 4-task macro PR-AUC / macro-F1；所有 Δ 用配对 bootstrap（B≥2000 discovery，B=5000 confirmation，seed 20261220），护栏/CI/MDE 机器沿用协议。

---

## 5. 披露与限制清单

1. **Schema 差异**：任务简报写「8 个 float 标签」，HF 实际数据卡与下载 parquet 均为 **7 个 target + text**；已以实际 schema 冻结。
2. **训练范围**：只下载/使用 train shard 0（902,437 行）并抽取 200,000 行分层样本；不是全 1.8M train，也未读取 test。最终全量拟合前需重新核对。
3. **去重范围**：精确重复检测对照 train200k，不是全 train；normalized 0.8035% 已触发 train-priority 去重并移除 782 行 val；确认阶段对全 train 重做。
4. **近重复**：MinHash 近重复在 raw val 0.2713%、dedup val 0.0746%；未进一步删除，作为残余泄漏披露。
5. **稀有标签**：`severe_toxicity` val 0 正例、train200k 仅 2 正例；`threat`/`sexual_explicit` val 约 200 正例，均不进入主复合指标。
6. **标注噪声**：target 是众包 annotator fraction，`>=0.5` 是惯例二值化而非客观真值；软标签占比不小。
7. **无用户 ID**：实体级重叠不可观测；native random split 合法（无时间字段）。
8. **未跑基线**：`B_emb`（冻结编码器 + LR）和 `B_tfidf_xgb` 本轮未运行；C3/C4 确认前补齐。
9. **内容安全**：报告/JSON 只含聚合统计，不转载评论原文。
10. **网格与阈值双用 val**：超参与阈值都在 val 上选（发现期允许）；test 仍 pristine，一次确认读取吸收 winner's curse。

---

## 6. 复现与文件

```sh
# 1) 下载（可断点续传）并构建 200k 样本 + dedup val + 审计
uv run python -m experiments.campaign2.civil_data

# 2) 基线族（200k train → dedup val；会写 results + val 概率缓存）
uv run python -m experiments.campaign2.civil_baselines
```

| 文件 | 内容 |
|---|---|
| `experiments/campaign2/civil_data.py` | hf-mirror 断点续传下载（val + train shard 0）、200k 分层样本、exact/near-dup 审计、预注册 dedup、统一 parquet |
| `experiments/campaign2/civil_baselines.py` | majority + word/char/union TF-IDF × SGD/LR 基线、val 阈值/网格、最强基线冻结、val 概率缓存 |
| `results/campaign2/civil_audit.json` | 文件哈希/行数、schema、标签分布、多标签、文本质量、exact/near-dup、shortcut 探针、dedup 记录 |
| `results/campaign2/civil_baselines.json` | 全部基线 val 指标、per-target 细节、阈值向量、网格记录、最强基线选择 |
| `.cache/campaign2/civil_comments/` | 原始 parquet（gitignored）、`train200k.parquet`、`validation.parquet`、`validation_dedup.parquet`、`val_y*.npy`、`val_prob_*.npy` |

**边界声明**：test 文件从未下载或读取；C2 未修改 C4 harness / PROTOCOL / annex。所有验证结果均来自 train 200k + dedup validation；任何“显著”宣称须等待 C3/C4 按 annex 的 pristine test 单次读取与配对 bootstrap 裁决。
