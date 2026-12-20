# DATA_CANDIDATES — Phase 2 Round 1：公开数据集搜寻与可下载性实测

> 生成：2026-12-20 · 作者：C2（Data Scout）
> 目标：为「agent 借鉴 XGBoost 思路生长语义打标体系（语义谓词/标签 → 特征 → XGB）+ RSI 迭代」寻找**有语义字段、有功效、有 headroom、公开可下载**的数据集。
> 脚本：`experiments/campaign2/dataset_scout.py`、`experiments/campaign2/quick_baselines.py`
> 结果：`results/campaign2/scout_summary.json`、`results/campaign2/quick_baselines.json`
> 缓存：`.cache/campaign2/`（gitignored；只缓存小样本/小 parquet，不留大文件）
> 约束：数据源只读；未 push。

## 0. 结论速览（Top 3 推荐）

| 排名 | 数据集 | 规模 | 标签/任务 | 为什么推荐 | 关键风险 |
|---:|---|---|---|---|---|
| **1** | **`tasksource/curlie-domains`** | 566,826 train / 161,950 val / 80,976 test | 域名 → Curlie 14 个顶层类目（多标签，98.2% 单标签） | 规模大、原生三分、CC BY 4.0、字段干净；**简单基线很弱**（单标签代理 char-TFIDF+SGD acc 0.481 / macro-F1 0.312 vs majority 0.305）→ headroom 极大；「域名/词根 → 类目」天然适合语义谓词生长 | 只有 domain 文本，无页面正文；多标签需 macro/micro-F1 口径；域名词汇跨语言 |
| **2** | **`mdonigian/iab-news-classification`** | 106,280 篇英文新闻（无官方 test） | 文章 → 35 个 IAB Content Taxonomy 3.1 Tier-1 类目 | 文本 + URL + domain 三类语义字段齐全；35 类真实内容分类体系；MIT；R@5/长尾类目适合语义标签增长；与「人工/LLM 语义类目生长」最贴合 | 标签为 GPT-5-nano 生成（非人工核验，有噪声）；主文本 row-group 58MB（本轮未全量下载）；无官方 split（需分层切分） |
| **3** | **`google/civil_comments`** | 1,804,874 train / 97,320 val / 97,320 test | 评论文本 → 8 个毒性/风险属性（多任务，float 0–1） | 1.8M 规模、CC0、原生三分；人工标注语义清晰（toxicity/insult/threat/obscene/identity_attack/…）；**简单基线 AUC 0.830 / macro-F1 0.614**，headroom 明确；适合语义谓词/规则增长与多标签风险打标 | 标签正例率低（toxicity 8.2%）；多任务需逐标签阈值/加权；文本含政治/攻击性内容，需内容安全规范 |

**一句话建议**：Phase 2 Round 2 先上 **Curlie**（最容易验证「语义谓词生长」在弱基线上是否有大增量，且数据最干净、切分现成）；并行准备 **IAB News**（真实内容分类 + 35 类 taxonomy）和 **Civil Comments**（大规模多标签风险语义）；其余如 `bedead/website-industry-13m` 作为超大规模备选，`PhiUSIIL` / `DBpedia14` / `Banking77` 因简单基线已接近满分（headroom 小）只作对照/补充。

---

## 1. 检索与验证方法（透明披露）

- 环境网络实测：`huggingface.co` 直连超时；使用 **`hf-mirror.com`** 访问 HF 数据/API（镜像可用，支持 `Range` 请求）。UCI 网页与 `archive.ics.uci.edu` 可访问（但大文件下载慢）；OpenML 可访问（需 UA）；Kaggle 需登录/API，不做直接下载。
- 大 parquet 不整文件下载：用自实现的 `HTTPRangeFile`（`dataset_scout.py`）只读 parquet footer / 指定列/前几行；CSV 大文件用 HTTP `Range` 读取前 600–800KB 采样。所有抽样行数/列数/缺失率/标签分布写入 `results/campaign2/scout_summary.json`。
- 抽样只用于确认字段、标签、规模与可下载性；**不修改任何源数据**；大文件不提交 git。
- UCI PhiUSIIL 原始 zip（54.2MB）经 `curl` 确认 HTTP 200，但下载速度约 10KB/s（60s 只拿到 ~0.6MB），未整包下载；改用同源清洗版 HF 镜像 `it4lia/PhiUSIIL_cleaned` 的 metadata parquet 抽样（label/url/tld），并用 UCI 页面核对原始 235,795 行/54 特征/134,850 legitimate/100,945 phishing/CC BY 4.0。

---

## 2. 候选总表（8 个）

| 数据集 | 来源 | 规模 / 行数 | 字段 | 标签/类目 | 许可 | 下载验证（实测） | 为什么合适 | 简单基线 / 难度 |
|---|---|---|---:|---|---|---|---|---|
| **Curlie domains** | [HF `tasksource/curlie-domains`](https://huggingface.co/datasets/tasksource/curlie-domains) | 566,826 / 161,950 / 80,976；test parquet 1.7MB | `domain`, `labels` (list[int] 0–13) | 14 顶层类目；2% 多标签（1/2/3/4 标签：79522/1411/40/3） | CC BY 4.0 | 下载 test.parquet 并全量读（80,976 行，0 missing） | 规模大 + 原生三切分 + 域名标签体系清晰 + **headroom 大** | 单标签代理 char-TFIDF+SGD **acc 0.481 / macro-F1 0.312**（majority 0.305）→ 容易提升 |
| **IAB News** | [HF `mdonigian/iab-news-classification`](https://huggingface.co/datasets/mdonigian/iab-news-classification) | 106,280（单一 train）；parquet 230MB | `url`, `domain`, `maintext`, `iab_category` | 35 个 IAB Tier-1 类目 | MIT | range 读全量 `iab_category`（106,280 行，0 missing）+ 前 8 行 url/domain；maintext 非空统计 0 | 文本 + URL + domain 三模态；35 类 taxonomy；106k 规模；与语义类目生长最贴合 | 未测（maintext 未全量下载）；35 类长尾 LLM 标签预期有 headroom |
| **Civil Comments** | [HF `google/civil_comments`](https://huggingface.co/datasets/google/civil_comments) | 1,804,874 / 97,320 / 97,320；test parquet 20.8MB | `text`, 8 个 float label（toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit） | 8 个风险/毒性属性（多任务） | CC0-1.0 | range 读 test 前 4 批（~8,192 行，8 列，0 missing）；另 12k 行做基线 | 1.8M 规模 + 人工语义标注 + 原生三分 + 强 headroom；适合多标签语义规则 | 12k 样本 toxicity 二分类：**AUC 0.830 / acc 0.929 / macro-F1 0.614**（majority acc 0.919）→ headroom 明确 |
| **Website Industry 13M** | [HF `bedead/website-industry-13m`](https://huggingface.co/datasets/bedead/website-industry-13m)（Kaggle DOI 10.34740/kaggle/dsv/9734207） | 13,642,052；CSV 543.7MB | `website`, `industry` | 长尾行业标签（样本 15k 中 344 个不同值；~5% null） | CC BY 4.0 | HTTP Range 读前 800KB 解析 **15,000 行**；缺失 733/15,000 (4.9%) | 超大规模、域名→行业；适合大规模域名词汇/语义规则生长；无切分可自切 | 未测；标签长尾/启发式映射噪声 + 无官方 split，需先做 top-K 归并/清洗 |
| **Malicious Website 2.4M** | [HF `FredZhang7/malicious-website-features-2.4M`](https://huggingface.co/datasets/FredZhang7/malicious-website-features-2.4M) | 2,436,727 URLs；911,180 feature rows；val URL CSV 33MB | `url`, `is_malicious`（+ `phishing_features_val.csv` 26 个 URL/网络特征） | 二分类（恶意/正常；含 defacement/malware/phishing 来源） | Apache-2.0 | Range 读 val 前 700KB（7,007 行，正例比例 44.96%）+ features 表头（26 列） | 规模大 + URL 文本 + 现成特征；可用于「语义 URL 规则 vs 特征模型」；可做多源/噪声鲁棒性 | 未跑；README 自曝 Kaggle 来源有 **10–15% 误标**；URL-only 基线预计较高（~0.9+），headroom 需实测 |
| **PhiUSIIL Phishing URL** | [UCI 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)；HF 清洗镜像 `it4lia/PhiUSIIL_cleaned` | 原始 235,795 行 / 54 特征；清洗镜像 235,370 行 | URL + domain + TLD + title + 54 URL/HTML 特征 | 二分类（phishing / legitimate） | CC BY 4.0 | 通过 range 读清洗 metadata 的 `label_str` 全量 + 前 8 行 url/tld（0 missing）；UCI 页面核对 134,850 legit / 100,945 phishing、54.2MB zip | 规模可用、字段最丰富（可做 URL 语义 vs 表格特征对照） | **URL-only char-TFIDF+SGD acc 0.996 / AUC 0.9989** → **接近天花板，headroom 很小**（仅适合做负对照/强基线） |
| **DBpedia 14** | [HF `fancyzhx/dbpedia_14`](https://huggingface.co/datasets/fancyzhx/dbpedia_14) | 560,000 train / 70,000 test；test parquet 13.3MB | `title`, `content`, `label` | 14 个 DBpedia ontology 类目（test 每类 5,000 均衡） | CC BY-SA 3.0 | 下载 test.parquet 全量读（70,000 行，0 missing，14 类） | 干净的语义标签体系、规模够；可用于验证语义谓词/模型的对照 | **TF-IDF+SGD acc 0.977 / macro-F1 0.977**（majority 0.071）→ 接近天花板，headroom 小 |
| **Banking77** | [HF `PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77) | 10,003 train / 3,080 test | `text`, `label` (77 intents) | 77 个细粒度银行意图（test 每类 40 均衡） | CC BY 4.0 | 下载 train/test parquet 全量读（0 missing，77 类） | 细粒度意图标签、语义清晰、平衡；适合少量精准验证 | **TF-IDF+SGD acc 0.911 / macro-F1 0.912**（majority 0.0187）→ headroom 小；行数也低于 1e4 目标 |

> 说明：`Baseline` 列为本轮**快速难度探针**（单次 75/25 或已有 split、默认参数 SGD/Logistic + TF-IDF），不是正式 benchmark 结果；仅用于判断「简单基线是否已接近满分」。完整数字见 `results/campaign2/quick_baselines.json`。

---

## 3. 逐个候选实测细节

### 3.1 `tasksource/curlie-domains`（Top 1）

- **来源/许可**：HF `tasksource/curlie-domains`；Homepage2Vec/Curlie 的域名级多标签分类 benchmark（Weiß & Baumann, 2026；Zenodo 19943663）；CC BY 4.0。
- **规模**：train 566,826 / validation 161,950 / test 80,976（README 与实测 test 一致）；3 个 parquet 仅 10.7MB / 3.3MB / 1.7MB。
- **字段**：`domain`（apex domain，无协议/路径）、`labels`（list[int]，0–13）。
- **类目**：Arts, Business, Computers, Games, Health, Home, Kids and Teens, News, Recreation, Reference, Science, Shopping, Society, Sports。
- **抽样（test 全量 80,976 行）**：0 missing；标签数/行：1 个 79,522（98.2%）、2 个 1,411、3 个 40、4 个 3；类目分布（test）：Business 24,713、Society 11,353、Arts 7,283、Recreation 6,994、Shopping 6,880、Sports 5,618、Health 4,984、Computers 4,733、Science 3,286、Reference 2,589、Games 1,180、Home 1,174、News 921、Kids and Teens 768。样本行：`0-1.ru → [1] (Business)`、`0-700.pl → [10] (Science)`、`001yourtranslationservice.com → [1]`。
- **为什么适合**：域名本身就是语义信号（TLD、品牌词、复合词、国家/语言、行业词如 `bank/insurance/hotel/news/shop`）；有 14 类清晰 taxonomy、原生 train/val/test、规模大；简单 char-TFIDF 只有 0.48 acc / 0.31 macro-F1（majority 0.305），**说明有大量语义结构可挖**；特别适合「先写语义谓词（TLD/词根/组合），再交给 XGB 学习谓词命中与交互」。
- **风险**：只有域名、无页面正文（词根歧义/多语言）；约 2% 多标签，需用 multi-label 指标或单标签子集（98.2%）；域名词汇有长尾/拼写变体。
- **建议用法**：用原生 train/val/test；训练时把 `labels` 转 14 个 binary + 单标签辅助任务；先做单标签子集快速迭代（验证语义谓词），再上完整多标签（macro/micro F1、mAP）；文本特征不可用页面正文——正好迫使 agent 写**可解释的词根/TLD/后缀规则**，契合 idea。

### 3.2 `mdonigian/iab-news-classification`（Top 2）

- **来源/许可**：HF `mdonigian/iab-news-classification`；MIT；标签由 GPT-5-nano 通过 OpenAI Batch API 按 IAB Content Taxonomy 3.1 Tier 1 生成（**非人工核验**，README 明示）。
- **规模**：106,280 行（单 train parquet，230MB）；字段 `url`, `domain`, `maintext`, `iab_category`；4 列在 row group 0 的 null_count 均为 0。
- **抽样证据**：用 HTTP Range 读完整 `iab_category` 列（全 106,280 行）+ 前 8 行 `url`/`domain`/`iab_category`（未下载 58MB 压缩的 maintext chunk；schema 和 null_count 已验证）。类别 35 个，top: Politics 16,867、Sports 11,401、Business and Finance 8,157、Entertainment 7,092、Medical Health 5,686、Crime 5,447、Technology & Computing 4,927、Food & Drink 4,740、Science 4,576、Travel 3,474、Home & Garden 3,417、Pop Culture 3,259、…、Careers 515、Communication 376、Holidays 199。
- **样本行**：`fodors.com` → Travel；`cbsnews.com` → Business and Finance；`indiatimes.com` → Food & Drink；`forbes.com` → Food & Drink / Science。
- **为什么适合**：文本 + URL + domain 三个语义来源，35 类真实 taxonomy（既有粗类也有稀有类：Careers/Holidays/Communication），能测试「语义谓词生长 + 长尾类目覆盖」；106k 行 + 35 类，统计功效比 CERT 的 99 正例大两个数量级；MIT 宽松。
- **风险/注意**：标签是 LLM 生成、不是人类 ground truth，存在噪声（尤其 PGC/跨类文章）；无官方 split，需固定 seed 做 70/15/15 或 80/10/10 **分层**切分并冻结 test；maintext 较大（未在本次完整下载；实际训练时一次读 230MB 可接受）。
- **建议用法**：固定 80/10/10 stratified split（或按域名 group split 防泄漏）；Baseline 用 TF-IDF/URL+domain 特征；语义谓词可用标题/URL 关键词/域名后缀/规范词干；对稀有类（<1k）用 macro-F1/每类召回观察，避免只看 accuracy。

### 3.3 `google/civil_comments`（Top 3）

- **来源/许可**：HF `google/civil_comments`（Civil Comments/Jigsaw；Kaggle Jigsaw Unintended Bias 来源）；CC0-1.0；1,804,874 train / 97,320 validation / 97,320 test。
- **字段**：`text` + 8 个 float32 标签（toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit）；样本数据 0 missing。
- **抽样**：HTTP Range 读 test parquet 前 4 个 batch（约 8,192 行；text 0 missing），正例率（标签 ≥0.5）：toxicity 8.18%、insult 6.1%、identity_attack 0.71%、obscene 0.62%、threat 0.20%、sexual_explicit 0.21%、severe_toxicity 0.0%（该样本稀有）。样本文本见 `scout_summary.json`（如 "This is malfeasance…"）。
- **简单基线（12k 样本，6 row groups）**：toxicity≥0.5 二分类，TF-IDF word(1,2)+SGD：**AUC 0.830、acc 0.929、macro-F1 0.614**（majority acc 0.919，正例率 8.07%）→ headroom 明显；且 8 个标签可做多任务/多标签。
- **为什么适合**：规模/功效顶级（1.8M）；人工语义标注质量高；8 个语义标签天然适合「风险语义谓词/词典/上下文规则 → 特征 → XGB」；原生 train/val/test 直接可用；CC0 无许可顾虑。
- **风险**：严重不平衡（threat/severe_toxicity 很稀有）→ 需按标签报告 PR-AUC/Recall@K 或重采样；多标签需明确是独立 binary 还是联合任务；含敏感/冒犯文本，需合规使用声明。
- **建议用法**：可先以 toxicity / insult / obscene / identity_attack 四个较常见标签做多任务；每个标签单独评估 AUC + PR-AUC；用 validation 选阈值、test 作 pristine；文本语义谓词（身份词、威胁句式、脏话词典、否定/引号上下文）非常适合 agent 迭代。

### 3.4 `bedead/website-industry-13m`

- **来源/许可**：HF `bedead/website-industry-13m`（Kaggle DOI 10.34740/kaggle/dsv/9734207）；CC BY 4.0；README 13,642,052 行、2 列、约 5% null；CSV 543.7MB。
- **抽样**：Range 读前 800KB → 解析 15,000 行：`industry` 缺失 733 行（4.9%，与卡片 ~5% 一致）；样本中 344 个不同 industry（长尾）；top：`it services and it consulting` 710、`advertising services` 644、`construction` 618、`business consulting and services` 461、`real estate` 383、`software development` 364、`retail` 359。
- **为什么适合**：13.6M 行、巨大规模，域名词汇 + 行业 label；如果做 top-K 归并（如 top-50/100 行业），是一个大规模 domain→industry 分类任务；可作为 Curlie 的超大规模补充/预训练语料。
- **风险**：标签由启发式映射/上下文匹配生成（README 承认 ambiguous/mislabeled）；长尾极重、~5% null、无官方 split；需要大量清洗与类别归并；仅 domain 字段（信息量有限）。

### 3.5 `FredZhang7/malicious-website-features-2.4M`

- **来源/许可**：HF `FredZhang7/malicious-website-features-2.4M`；Apache-2.0；README 称 2,436,727 个合法/恶意 URL，911,180 个网站带提取特征；`phishing_url_val.csv` 33MB，`phishing_features_val.csv` 29.8MB（另有 train 145.6MB/119MB）。
- **抽样**：Range 读 `phishing_url_val.csv` 前 700KB → 7,007 行；字段 `url,is_malicious`；样本正例率 **44.96%**；`phishing_features_val.csv` 表头含 26 列（URL/证书/页面特征：redirects, issuer, script_percentage, TTL, ip_address_count, abnormal_url, age_of_domain, page_rank_decimal, …）。
- **优势**：2.4M 规模、URL 文本 + 现成特征，适合检验「语义 URL 规则/LLM 标签 vs 传统特征」；Apache-2.0。
- **风险**：README 警告 Kaggle 来源有 **10–15% 误标**（且部分特征提取函数在 2023 已不可靠）；不同来源标签噪声不均；URL-only 模型预计接近高分，headroom 需先测；数据文件分 URL/feature 两套需按行对齐。

### 3.6 `PhiUSIIL Phishing URL Dataset`

- **来源/许可**：UCI ML Repository id=967（原始 235,795 行 / 54 特征；54.2MB zip；134,850 legitimate / 100,945 phishing；CC BY 4.0）；HF 清洗镜像 `it4lia/PhiUSIIL_cleaned`（235,370 行，19 元数据列；CC BY 4.0）。
- **抽样**：UCI zip 全量下载太慢（~10KB/s），改用 `phiusiil_clean_metadata.parquet` 的 HTTP Range 读全量 `label_str` + 前 8 行 `phiusiil_url`/`phiusiil_tld`：`legitimate` 134,850、`phishing` 100,520；metadata 0 missing（`timestamp` 列除外，235,370 全空）。
- **难度实测**：URL-only char-TFIDF (3–5)+SGD：**acc 0.9962 / macro-F1 0.9962 / AUC 0.9989**（majority 0.573）→ **接近天花板**；再加 54 个 URL/HTML 特征只会更高。
- **结论**：规模/许可/字段都好，但对「从语义标签生长+XGB」来说，**headroom 极小**，更适合作为「强基线对照/负向对照」，不建议作为主赛道；若做 URL 恶意检测的语义解释研究可作辅助。

### 3.7 `fancyzhx/dbpedia_14`

- **来源/许可**：HF `fancyzhx/dbpedia_14`；CC BY-SA 3.0；560,000 train / 70,000 test；字段 `title`, `content`, `label`（14 类，test 每类 5,000 均衡，0 missing）。
- **抽样**：下载 test.parquet（13.3MB）并全量读 70,000 行；样本：`TY KU`、`Odd Lot Entertainment`（label 0，Company）。
- **难度实测**：test 内部 70/30 分层切分，TF-IDF word(1,2)+SGD：**acc 0.977 / macro-F1 0.977**（majority 0.071）→ 接近天花板；14 类 ontology 清晰但任务偏易。
- **结论**：适合当「语义 taxonomy 清晰但已有强基线」的对照集，不作为主要 headroom 候选。

### 3.8 `PolyAI/banking77`

- **来源/许可**：HF `PolyAI/banking77`；CC BY 4.0；10,003 train / 3,080 test；77 个 bank intents；0 missing；test 每类 40 条均衡。
- **抽样**：train/test parquet 全量读；样本：`How do I locate my card?`（label 11）等。
- **难度实测**：TF-IDF word(1,2)+char(3–5)+SGD：**acc 0.911 / macro-F1 0.912**（majority 0.0187）→ 意外地容易（char n-gram 很强；该数据集已知存在模板化表达），且规模仅 13k，低于 1e4–1e5 目标。
- **结论**：只作小规模细粒度意图分类备选/对照；不推荐作为主候选。

---

## 4. 难度/headroom 对比（快速基线）

| 数据集 | 任务/口径 | Majority | 简单基线（TF-IDF+SGD） | 判断 |
|---|---|---:|---|---|
| Curlie（单标签代理） | 14 类，domain only，75/25 | acc 0.305 | **acc 0.481；macro-F1 0.312** | **headroom 大**，强烈推荐 |
| Civil Comments | toxicity≥0.5，12k 样本，75/25 | acc 0.919 | **AUC 0.830；acc 0.929；macro-F1 0.614** | **headroom 明确**，推荐 |
| IAB News | 35 类，未测（maintext 未全量下载） | — | — | 35 类 + LLM 标签，预期高 headroom；需下一轮实测 |
| PhiUSIIL | phishing vs legit，URL-only，75/25 | acc 0.573 | **acc 0.996；AUC 0.9989** | 接近天花板，不推荐主用 |
| DBpedia14 | 14 类，test 70/30 | acc 0.071 | **acc 0.977；macro-F1 0.977** | 接近天花板，只作对照 |
| Banking77 | 77 intents，官方 split | acc 0.0187 | **acc 0.911；macro-F1 0.912** | 接近天花板 + 13k 偏小 |
| bedead-13m / FredZhang-2.4M | 未测（大/噪声） | — | — | 需下一轮做子采样/清洗后测 |

> 探针脚本：`uv run python -m experiments.campaign2.quick_baselines`；完整 JSON：`results/campaign2/quick_baselines.json`。这些不是正式 benchmark 数字，只用于筛选。

---

## 5. Top 3 推荐与落地方法

### 5.1 推荐 1：`tasksource/curlie-domains`

**理由**：
1. **规模与切分最干净**：566k/162k/81k，原生 train/val/test，可直接定义 pristine test。
2. **headroom 最大**：单标签代理 char-TFIDF+SGD 仅 0.481 acc / 0.312 macro-F1（majority 0.305）——远未饱和，任何语义谓词/特征生长都容易看到可测 Δ。
3. **任务形态契合**：`domain → 14 类` 是一个天然「标签体系（taxonomy）+ 语义谓词（TLD/词根/品牌/行业词）」问题；不依赖页面正文，正好用 agent 的领域知识写规则，再交给 XGB 学习规则命中/交互。
4. **许可/体积友好**：CC BY 4.0；三个 parquet 共 ~16MB，几秒加载。

**加载/落地**：
```sh
# 已缓存 test.parquet；训练/验证可同理由 HF 下载（或直接用 hf-mirror）
curl -sL "https://hf-mirror.com/datasets/tasksource/curlie-domains/resolve/main/train.parquet" -o .cache/campaign2/curlie_train.parquet
curl -sL "https://hf-mirror.com/datasets/tasksource/curlie-domains/resolve/main/validation.parquet" -o .cache/campaign2/curlie_validation.parquet
```
```python
import pandas as pd
tr = pd.read_parquet(".cache/campaign2/curlie_train.parquet")
va = pd.read_parquet(".cache/campaign2/curlie_validation.parquet")
te = pd.read_parquet(".cache/campaign2/curlie_test.parquet")
# labels: list[int] 0..13 -> 14 binary targets（或先取 len==1 的 98.2% 单标签子集快速迭代）
```
建议：先做**单标签子集**（79,522 test rows）快速验证语义谓词生长；再用完整多标签（macro/micro-F1、mAP、per-class recall）做正式评估。注意 domain 文本需标准化为小写、去 `www.`（如需）、保留 TLD/子串信息。

### 5.2 推荐 2：`mdonigian/iab-news-classification`

**理由**：106,280 篇新闻、35 类 IAB Content Taxonomy；字段含 URL/domain/maintext（三模态）；MIT；35 类长尾分布适合观察「语义标签生长是否覆盖稀有类」；与「语义 taxonomy + 特征 + XGB」高度匹配。标签是 LLM 生成，但可作为大规模弱监督分类基准。

**加载**：
```sh
# 230MB single parquet；建议一次落本地缓存（或使用范围读取脚本）
curl -sL "https://hf-mirror.com/datasets/mdonigian/iab-news-classification/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet" -o .cache/campaign2/iab_news_train.parquet
```
```python
import pandas as pd
df = pd.read_parquet(".cache/campaign2/iab_news_train.parquet")  # 106,280 × 4
# 固定分层切分：train/val/test = 80/10/10（seed=42, stratify=iab_category）
# 注意：maintext 较长；建议对 maintext 做 512 words / 2KB 截断用于快速迭代
```
建议：按 `iab_category` 分层切 80/10/10 并冻结 test；先测 TF-IDF/URL+domain 简单基线建立 headroom；注意 LLM 标签噪声，少量人工抽检（可选）估计噪声率。

### 5.3 推荐 3：`google/civil_comments`

**理由**：1.8M 行、原生三切分、CC0、8 个人工语义标签；toxicity 简单基线 AUC 0.830 仍有大量 headroom；适合「风险语义谓词（身份词/侮辱/威胁/上下文）→ 特征 → XGB」的多任务语义打标；规模足以做低 MDE 实验。

**加载**：
```sh
curl -sL "https://hf-mirror.com/datasets/google/civil_comments/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet" -o .cache/campaign2/civil_train_0.parquet
curl -sL "https://hf-mirror.com/datasets/google/civil_comments/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet" -o .cache/campaign2/civil_val.parquet
curl -sL "https://hf-mirror.com/datasets/google/civil_comments/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet" -o .cache/campaign2/civil_test.parquet
```
建议：先取 toxicity/insult/obscene/identity_attack 四个较常见标签做多任务（severe_toxicity/threat 等稀有标签用 PR-AUC/Recall@K 单独报告）；用 validation 选阈值，test 保持 pristine；注意内容安全与许可（CC0 但文本本身可能冒犯）。

---

## 6. 被排除 / 不可用 / 降级的候选

| 候选 | 原因 |
|---|---|
| `fancyzhx/ag_news`（120k/7.6k，4 类） | HF metadata 标 `license: unknown`；且 4 类新闻主题过易（关键词/TF-IDF 通常 ~0.90+），headroom 低；仅作备选 |
| `VALUABLY-net/iab-taxonomy-multilang-content` | 数据文件大（train.csv 150MB / val 17MB）+ 392 个细粒度 IAB Tier-2；CC BY-SA 4.0 衍生；未实测；仅记录为备选（若 IAB News 的 35 类不够细可再看） |
| Kaggle `12M Website Domains with Industry Labels` / `Malicious URLs` | Kaggle 下载需登录/API token；已用 HF 等价镜像（`bedead/website-industry-13m`、`FredZhang7/malicious-website-features-2.4M`）完成抽样 |
| `surajshelke/malicious_url`、`EustassKidman/malicious-url` | HF repo 只有 README/.gitattributes，无数据文件（不可用） |
| `AmazonScience/massive`（1M utterances，52 语种，60 intents） | 每语言 ~19.5k（单语言偏小）；通过脚本/外部 S3 加载，非直链 parquet（本次未格式化验证）；可作多语言备选 |
| `TheBritishLibrary/web_archive_classification` | license 标 `other`、规模 10k–100k；与 CC 候选相比优先级低 |
| PhiUSIIL / DBpedia14 / Banking77 | 数据可下载，但快速基线分别 0.996 / 0.977 / 0.911 —— headroom 太小，降级为对照集而非主候选 |
| UCI PhiUSIIL 原始 zip | 可直链（HTTP 200，54.2MB），但实测下载 ~10KB/s（60s 仅 0.6MB）；本轮用 HF 清洗镜像抽样并核对 UCI 页面统计；若需原始 54 特征 zip，可离线镜像/断点续传获取 |

---

## 7. 复现与文件

```sh
uv run python -m experiments.campaign2.dataset_scout    # 抽样 8 个候选（~1–2 min）
uv run python -m experiments.campaign2.quick_baselines  # 快速难度探针（~1–2 min）
```

| 文件 | 内容 |
|---|---|
| `experiments/campaign2/dataset_scout.py` | HTTP Range parquet/CSV 采样、标签分布/缺失/样本汇总、被排除项 |
| `experiments/campaign2/quick_baselines.py` | 单标签代理 TF-IDF+SGD 快速基线（Curlie / Banking77 / DBpedia14 / PhiUSIIL URL-only / Civil Comments toxicity） |
| `results/campaign2/scout_summary.json` | 8 个候选的实测抽样结果（字段、标签分布、样本行、缺失、备注） |
| `results/campaign2/quick_baselines.json` | 快速基线数字 |
| `.cache/campaign2/` | 下载的小样本/小 parquet（gitignored，不提交） |

**未完成/下一轮建议**：
1. 对 **IAB News** 的主文本做一次全量下载与 TF-IDF/BERT baseline（本轮只验证了 schema/labels/url/domain；maintext 未全量读取）。
2. 对 **bedead-13m / FredZhang-2.4M** 做类别归并/清洗后的子采样 baseline（长尾行业 / 标签噪声）。
3. 若 Curlie 单标签代理不够，直接上完整 14 标签多标签评估；同时记录 per-class 指标（避免被 Business 大类主导）。
4. 候选数据固定后，把「语义谓词生长」迁移到新数据集，按 PROTOCOL 思路预注册 train/val/test、MDE、显著性口径（不要复用 CERT 的 99 正例功效结论）。
