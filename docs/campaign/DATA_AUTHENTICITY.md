# DATA_AUTHENTICITY — CERT_R52 合成性、语义可挖空间与外部效度核查

> 生成：2026-12-20 · 作者：C2（EDA / Data Sleuth）
> 对象：`/Users/hizkai/orca/agent-xgb/CERT_R52/`（`DATA_SCHEMA.md` + `train/test/oot_df.parquet`；只读）
> 脚本：`experiments/campaign/auth_check.py`；结果：`results/campaign/auth_check.json`
> 纪律：**没有读取 oot flag**（test/oot parquet 只读了 `sample_id` 列，用于在场模式）；标签统计只用 train（99/2000）。跨窗正例嵌套/持续引用已有 `EDA_1` / `PROTOCOL_V2` 的 C1 审计，不重读 oot flag。

## 0. 直接回答（给 owner）

**Q1：这份数据是不是合成数据集？**

**是，而且是两层合成：**

1. **公开的 CMU/SEI CERT Insider Threat Test Dataset 本身就是合成数据**（SEI 官方页面明确写 "collection of **synthetic** insider threat test datasets … synthetic background data and data from **synthetic** malicious actors"；2013 年论文《Bridging the Gap》也明确讨论 "use of synthetic data"）。CERT r5.2 属于这一测试数据集系列。
2. **我们这份 `CERT_R52` 又不是 CERT r5.2 的原始 HTTP 日志**：它的 `urls` 是**任务级再合成的 URL 序列**（Wikipedia 标题 + 随机词 + ROT13 拼接的 DMOZ 主题词 + 随机数字后缀 + 6 种扩展名）。它沿用了 CERT r5.2 的用户规模/时间跨度/标签与 5 类场景框架，但 URL 序列是专门生成的 benchmark 数据，不是真实浏览记录，也不是对 r5.2 `http.csv` 的简单清洗。

**Q2：是「纯随机合成」还是「合成 + implanted 语义线索」？**

**不是纯随机；是「大背景 filler/噪声 + 少量有意植入的场景语义 + 植入的 after-hours 行为」。** 但语义线索**稀疏且只覆盖约一半正例**：

- **强植入语义线索**（ROT13 场景 token、特殊目录、scenario host、after-hours）在 train 上全部远高于随机：
  - after-hours 00–05：**11/11 正例**（precision 100%，lift 20.2×，p=2.5e-15）
  - wikileaks 特例路径：**9/9**（100%，p=1.2e-12）
  - keylogger `AAKeylogger` + 厂商 host：**3/3**（100%，p=1.2e-4）
  - remote-access 高频（gotomeeting≥100 或 logmein≥20）：**15/119**（12.6%，lift 2.5×，p=5.2e-4）
  - JobHunting 晚期（首次在 7–8 月）：**17/152**（11.2%，lift 2.3×，p=9e-4）
  - early-stop-heavy：**8/35**（22.9%，lift 4.6×，p=2.1e-4）
  - 6 谓词 OR：**35/289**（precision 12.1%，recall 35.4%，p=7.4e-8）
  - 标签置换 placebo（B=2000）：上述线索的 observed positives 全部落在 null 尾部（empirical p ≤ 0.001）；噪声对照 `dropbox_any` 的 empirical p=0.210；说明**这些富集不是偶然**。
- **但语义线索覆盖有限**：broad semantic union（wiki ∪ keylog ∪ jobhunt_any ∪ remote_high）覆盖 **54/99 = 54.5%** 正例（738 用户，precision 7.3%）；剩下的 **45/99（45.5%）正例在 URL 字段里没有任何可检出的语义线索**——他们与负例在 host/token 上不可区分（top host precision 仅 5.5%，dropbox 35.6% vs 负例 33.9%，night/keylog/wiki 均为 0）。
- **普通词/普通 host 基本无标签信息**：465/467 个 host 至少被 1 个正例访问，单 host presence AUC 0.448–0.576；28,757 个 token 子串经 Bonferroni 后 **0 个显著**；filler 词表自带 `career/recruiting/unemployment/security/email/cloud` 等词，几乎都在 base rate 附近。唯一略强的是 `automotivetravel`（35/418=8.4%，置换 p=0.0005，精确超几何 p≈4.6e-4），但在 28,757 个候选里 Bonferroni 阈值 1.7e-6，按机会也会出现约 14 个同级结果，且不能带来模型增量。
- **语义在未见用户上不可泛化**：C3 `SEMANTICS_2` 的 15 维 `sem_` 块叠在 `struct` 上 U 轨 ΔAUC = **−0.0178 [−0.0457, +0.0095]**（3 seeds 均值 −0.0148），与 placebo 不可区分（−0.0194）；`sem` 单独 U seed42 仅 0.5816。C2 `FEATURES_2` 的 14 维 `eda_` 块 U Δ = **−0.0172 [−0.0396, +0.0059]**，D1 两切点反号。

> **一句话结论**：**数据「有」语义线索（不是纯随机），但这些线索主要是生成器植入的少数场景页，只覆盖约一半正例；泛化到未见用户时没有增量。因此「语义可挖空间有限但不是零」——有限到不足以支撑语义生长机制的有效性，但足以说明数据并非完全无信息。**

**Q3：对实验验证有影响吗？**

**有，影响在「外部效度」而不是「内部可复现性」。** 协议、统计纪律、相对比较（候选 vs 基线）、负结果是内部有效的；T2 0.93–0.99、B_persist=1.0、9/9 类场景谓词、标签完全持续/用户重叠/缺席结构则高度依赖合成结构；**不能外推到真实组织，也不能把 T2 称为泛化**。

---

## 1. 公开的 CMU/SEI CERT Insider Threat r5.2 是什么

### 1.1 已联网核实（2026-12-20）

| 来源 | 关键事实 | 层级 |
|---|---|---|
| SEI 官方页面：`https://www.sei.cmu.edu/library/insider-threat-test-dataset/`（2016-11-28 发布，DOI 10.1184/R1/12841247.v1） | 原文："The Insider Threat Test Dataset is a collection of **synthetic** insider threat test datasets that provide both background and malicious actor **synthetic** data."；"The CERT Division, in partnership with ExactData, LLC, and under sponsorship from DARPA I2O, generated a collection of **synthetic** insider threat test datasets." | **已核实（官方一手）** |
| Glasser & Lindauer 2013, *Bridging the Gap: A Pragmatic Approach to Generating Insider Threat Data*, IEEE Security and Privacy Workshops, DOI 10.1109/SPW.2013.37（摘要通过 OpenAlex 获取） | 论文明确："We outline the use of **synthetic data** to enable progress in one research program, while discussing the benefits and limitations of synthetic insider threat data, the meaning of realism in this context…" | **已核实（论文摘要）** |
| `DATA_SCHEMA.md` + 公开 r5.2 社区资料（多个 GitHub 项目） | r5.2 常见描述：**2000 用户、18 个月（2010-01~2011-06）、99 名恶意 insider、5 类场景**；包含 logon / email / file / http / device / psychometric / LDAP 等事件日志 + answer key。 | **部分核实**：DATA_SCHEMA/社区资料一致；KiltHub 的 r5.2 readme/answer key 本次未能直接抓取（DOI 页面返回空），精确字段/文件清单未从官方压缩包独立复核。 |

**结论**：公开 CERT r5.2 **本来就是合成的**（不是真实企业员工日志）。SEI 用生成器模拟背景员工 + 恶意行为者；其 "http" 日志是生成器产出的 HTTP 活动日志，不是真实网页抓取。

### 1.2 与「我们这份数据」的差异（关键）

`DATA_SCHEMA.md` 自己写的是："Derived from CMU CERT Insider Threat Dataset r5.2: 2000 enterprise employees × 18 months of web browsing records; 99 malicious insiders, covering 5 threat scenarios"。

但公开 r5.2 是逐事件多表日志；我们这份是**每用户每窗口一行、`urls` 用 `~` 连接、`timestamps` 用 `~` 连接、列只有 `sample_id,urls,timestamps,flag`** 的聚合表，且 URL 形态明显是模板化的（见 §2/§3）。这不是 r5.2 原始 `http.csv` 的 schema，也不是「把真实 URL 按用户拼接」就能得到的形态。

---

## 2. 我们这份数据的合成性证据

全部数字可在 `results/campaign/auth_check.json` 复现。

### 2.1 文件/字段事实

| 项 | 观察 |
|---|---|
| 文件 | `train_df.parquet` 2000 行 / `test_df.parquet` 1910 行 / `oot_df.parquet` 1888 行；列均为 `sample_id,urls,timestamps,flag` |
| 用户/时间 | 三窗并集 2000 用户；train 2010-01-02~2010-08-31，test 2010-09-01~09-30，oot 2010-10-01~2011-06-01 → 与 r5.2 的 2000 用户/18 个月框架吻合 |
| 正例 | train 99；嵌套结构（oot 76 ⊆ test 86 ⊆ train 99）与持续标签已由 `EDA_1`/C1 审计确认（本脚本未读 oot flag） |
| 用户 ID | 形如 `AAB1302`/`VRP0267`（3 大写字母 + 4 数字），与 CERT 数据集用户 ID 形态一致 |
| Parquet 元数据 | 只用 `pyarrow` 写出（created_by `parquet-cpp-arrow version 24.0.0`），无生成器署名/可追溯元数据 |

### 2.2 URL 模板：不可能是真实浏览记录

从 raw `train_df` 抽样 200 行 / 2,720,149 条 URL（只读前 10 个 batch）：

| 指标 | 数值 | 说明 |
|---|---:|---|
| `http://` 占比 | **100.0%** | 无 `https://`；真实抓取不会如此 |
| 含 `?` query 参数 | **0.0%** | 与 `DATA_SCHEMA` 的 "including …params" 不符 |
| 含 `#` fragment | 0.28% | 且 fragment 里也是 ROT13 token（如 `/p#yherfgrnzirtrgnoyr...`），是模板产物；cache 把 fragment 去掉后留下 `/p` 占位路径 |
| 命中标准模板 `http://host/Title/word/<token><digits>.<ext>` | **96.9%** | 其余为 `/WboUhagvat...`、`/jobs/...`、`/hotjobs/...`、`/free-keylogger/...`、`/products/SpectorPro_Windows/...`、`/Julian_Assange/...` 等特例 |
| 扩展名 | 6 种几乎均匀：php 1101、html 1067、aspx 1059、jsp 1038、asp 1026、htm 998 | 真实网站扩展名分布不会如此均衡 |
| 唯一路径 | 6300（host 467；Title 2740；mid 2759；decoded token 5778） | 平均每 host **13.46** 条路径；每条路径由一个 Wikipedia 标题 + 一个中间词 + 一个拼接 token 构成 |
| 标题—host 语义 | 随机无关：同一标题最多出现在 11 个不同 host（`Germanium`）；如 `gamestop.com/Ancient_Egyptian_literature/ostraca/...` | 真实网站 URL 不会把游戏零售站和古埃及文学随机拼接 |
| 数字后缀 | 路径末尾 9–10 位随机数字 + 扩展名 | 例如 `...855258665.jsp`；每个 path 一个随机号，无业务含义 |
| token 词表 | ROT13 后是 DMOZ 风格主题短语拼接（`security`, `network`, `virtualmachine`, `huntingstand`, `workmenscompensation`, `careerdevelopment`, …） | 普通 filler token 是拼接串；真正的场景词只有 3 个特例家族 |

### 2.3 共享全局 URL 池 + 独立序列：不是真实用户行为

- 所有用户共享同一个 6300-path 全局池：随机抽两用户，平均共享 **26.8 条**路径（median 24，max 107），Jaccard 0.091；每条 path 被 median 21 个用户访问，最多 1260 个用户。
- 用户级路径集合高度重叠（~156 条/人，从 6300 条中抽），但**长序列并不共享**：抽样 120 用户、每 100 步取一次 10-gram/20-gram，16,851 个 10-gram 和 16,844 个 20-gram 中**跨用户共享 = 0**。这像「每用户从共享模板池独立采样/排列」的生成器，而不是从真实访问日志切窗。
- 同一 URL 被反复访问：每用户 median 156 条 path、16,038 事件 → 平均每条 path 访问 ~100 次，top path 可达 ~1,962 次；`host_singleton_frac`/重复率极高。真实浏览不会反复访问同一个随机后缀的 `.aspx` 页面上千次。

### 2.4 事件量被量化成离散「模板档位」（最强合成痕迹）

用户总事件数并不是连续长尾，而是集中在少数精确值：

| 总事件数 | 用户数 |
|---:|---:|
| 16,055 | 269 |
| 1,690 | 245 |
| 4,901 | 208 |
| 27,378 | 207 |
| 19,266 | 68 |
| 32,110 | 29 |
| 24,167 | 25 |
| 15,960 | 22 |
| 1,680 | 21 |

用户-日事件数同样高度量化（train 共 ~338k 个 user-day）：

- `n=95`：**89,779** 天（占全部 user-day 的 **26.5%**）
- `n=10`：55,258 天；`n=29`：54,676；`n=162`：44,668；`n=114`：29,105；`n=143`：14,758；`n=90`：7,083；`n=48`：6,467；`n=100`：6,246；`n=190`：5,644
- 用户-日事件数是 5 的倍数的占 **52.2%**；`events/active_day` 的分位数是 `[9, 10, 29, 95, 114, 162, 472]`（中位数 95）
- 用户活跃天数中位数 169（几乎等于 2010-01~08 的工作日数 ~174），大量用户恰好 169 天；极端稀疏用户 22 天

这是「按档位生成活动量」的痕迹，而不是自然人类浏览的连续分布。

### 2.5 时间生成规律

- 事件几乎只落在工作日 06–20 时：**周末事件仅 2.08%**；9–14 时覆盖全部 2000 用户；00–05 时全 train 仅 **201 条事件**，但落在 **11 个用户**上——且这 11 人全是正例（见 §4）。
- 每人 ~95 events/active-day、~169 active days、固定 6 小时工作窗：像由「工作日 × 档位事件数」生成，再随机分配时间戳。
- 原始 0.28% URL 带 `#`，fragment 中出现 `/p#<ROT13 token><digits>.<ext>` 或 `nvegeniryp#<token>...` 模式；cache 按设计丢弃 fragment，于是留下了 `placeholder_p`/`no_ext` 这类骨架路径——生成器的拼接痕迹。

### 2.6 标签 / 场景结构是「按 CERT 答案键模拟」

- `DATA_SCHEMA` 的 5 个场景与 CERT r5.2 一致：wikileaks（场景 1）、job search（场景 2）、keylogger（场景 3）、远程登录+个人邮箱（场景 4）、Dropbox（场景 5）。
- 标签跨窗完全持续（C1 审计：同一用户出现于多窗时 `1→0=0, 0→1=0`）；**在场模式本身携带标签信息**：
  - `train+test`（oot 缺席）：22 人，**10 正例（45.5%）**，lift 9.2×，p=2.2e-8
  - `train` only（test/oot 都缺席）：90 人，13 正例（14.4%），lift 2.9×，p=3.3e-4
  - `train+test+oot`：1888 人，76 正例（4.0%）
  - 这符合 CERT 场景 2/5「离职/被裁后缺席」的模拟设定，但意味着「是否在 split 出现」与标签相关——**不能当特征**（缺席用户无法打分），且是合成窗口划分的产物。
- 特殊植入单元只有 **21 条 path**（train）：16 条 `WboUhagvat`/JobHunting 场景 path（job sites + defense contractors）、4 条 `NNXrlybttre`/AAKeylogger 厂商 path（softactivity/relytec/refog/spectorsoft）、1 条 `Gur_Erny_Fgbel_Nobhg_QGNN`/wikileaks story path。另有 `/hotjobs`、`/jobs/`、`/free-keylogger`、`/products/SpectorPro_Windows`、`/computer-monitoring`、`/keylogger`、`/wetest` 等明文目录。
- 这些 token 与 host 的对应关系是**手工设计**的：`JobHunting` 出现在 16 个 job/雇主 host 上；`AAKeylogger` 出现在 4 个 keylogger 厂商 host 上；`The_Real_Story_About_DTAA` 只出现在 wikileaks.org。普通 token 中 5449/5778 只属于 1 个 host。
- OOT 新增 4 个 host 全部是 keylogger 厂商（`actualkeylogger/dailykeylogger/webwatchernow/wellresearchedreviews`），test 则没有 keylogger 厂商 host——这也是 benchmark 划分/生成器层面的安排，不是自然网站漂移。

**综合判断**：`CERT_R52` 不是 CERT r5.2 原始数据，而是**基于 CERT r5.2 的用户/时间/标签/场景框架、重新合成的 URL 序列 benchmark**。它保留了 r5.2 的「2000 用户 / 18 个月 / 99 正例 / 5 场景」骨架，但 URL 层是模板生成的。没有生成器源码，不能断言具体由谁/如何生成；但上述证据排除了「真实浏览记录」或「r5.2 HTTP 日志的简单子集」。

---

## 3. 「纯随机」还是「合成 + 植入语义」：定量拆解

### 3.1 哪些是噪声/filler（几乎无标签信息）

| 证据 | 数值 | 结论 |
|---|---:|---|
| host presence AUC（467 个） | 0.448–0.576 | 与 99 正例下的噪声带一致；最高 `hp.com` 0.576 |
| 有 ≥1 正例的 host | **465 / 467** | 几乎每个 host 都被正例访问；host presence 不能区分 |
| 28,757 个 token 子串的 Bonferroni | **0 个显著**（α=1.7e-6） | 词级语义无稳健信号 |
| 最强词级候选 `automotivetravel` | 418 users / 35 pos（8.4%），置换 p=0.0005（精确超几何 p≈4.6e-4） | 28,757 候选、Bonferroni α=1.7e-6，按机会也应有 ~14 个同级结果；不构成可辩护语义 |
| filler 词 `career` / `recruiting` / `unemployment` / `security` / `email` / `cloud` | 用户 507/1268/432/860/613/697；正例率 4.3%/4.7%/5.1%/5.3%/5.2%/3.9% | 都在 base rate（4.95%）附近；泛化语义谓词会误伤大量负例 |
| `dropbox_any` | 683 users / 38 pos（5.6%），prec p=0.21；置换 p=0.210 | 场景 5 在 URL 层没有可检出信号 |
| 周末事件 | 195 users / 12 pos（6.2%，p=0.25） | 无信号 |
| 总事件量 / 活跃天数 | AUC 0.546 / 0.450 | 几乎随机 |

### 3.2 哪些是生成器植入的语义/行为线索

| 线索（train） | users | pos | precision | recall | lift | 超几何 p | 置换 empirical p |
|---|---:|---:|---:|---:|---:|---:|---:|
| `night_00_05`（任意事件 00–05） | 11 | 11 | **100%** | 11.1% | 20.2× | 2.5e-15 | 0.0005 |
| `wikileaks_special`（host 或 `Gur_Erny...`） | 9 | 9 | **100%** | 9.1% | 20.2× | 1.2e-12 | 0.0005 |
| `keylogger_special`（`NNXrlybttre`/厂商 host） | 3 | 3 | **100%** | 3.0% | 20.2× | 1.2e-4 | 0.001 |
| `jobhunt_any`（`WboUhagvat`） | 655 | 41 | 6.3% | 41.4% | 1.26× | 0.0397 | — |
| `jobhunt_late_JulAug`（首次在 7–8 月） | 152 | 17 | 11.2% | 17.2% | 2.26× | 9.0e-4 | 0.001 |
| `remote_high`（gotomeeting≥100 或 logmein≥20） | 119 | 15 | 12.6% | 15.2% | 2.55× | 5.2e-4 | 0.0005 |
| `early_stop_heavy`（末次<8/15 且 n>8000） | 35 | 8 | 22.9% | 8.1% | 4.62× | 2.1e-4 | 0.0005 |
| `employer_any`（6 个雇主 host） | 991 | 62 | 6.3% | 62.6% | 1.26× | 5.0e-3 | — |
| `union_eda6`（6 谓词 OR） | 289 | 35 | **12.1%** | 35.4% | 2.45× | 7.4e-8 | 0.0005 |
| `broad_semantic_union`（wiki ∪ keylog ∪ jobhunt ∪ remote） | 738 | 54 | 7.3% | **54.5%** | 1.48× | 1.9e-4 | 0.0005 |
| 噪声对照：`dropbox_any` | 683 | 38 | 5.6% | 38.4% | 1.12× | 0.210 | 0.2099 |

**置换 placebo 读法**：把 train 标签随机置换 B=2000 次后，night/wiki/keylogger 的 observed 正例数分别为 11/9/3，而 null 的 95 分位只有 2/2/1（null max 4/3/3）；jobhunt_late 17 vs null mean 7.4 / p95 12；remote 15 vs 5.9 / p95 10；early_stop_heavy 8 vs 1.7 / p95 4；union6 35 vs null mean 14.3 / p95 20；broad union 54 vs 36.6 / p95 44；`dropbox` 38 vs null mean 33.9 / p95 42（empirical p=0.210）。**说明植入线索确实与标签共变，非随机偶然。**

### 3.3 覆盖的正例 vs 未覆盖的正例：Dropbox/场景 5 有隐藏语义吗？

以 `broad_semantic_union`（wiki ∪ keylog ∪ jobhunt_any ∪ remote_high）为「语义线索覆盖」：

- 覆盖 **54/99** 正例；其余 **45/99** 未覆盖。
- 未覆盖正例的 URL 画像：
  - `dropbox_any`：**16/45 = 35.6%**；全部负例中 dropbox 访问率 **33.9%** → 无富集（差 1.7pp，属噪声）。
  - `employer_any`：15/45（33.3%）；night/keylog/wiki 均为 0。
  - 467 个 host 中，未覆盖正例（45 人）的 top host precision 最高只有 **5.5%**（`tudou.com` 5/91；接着 `indiatimes.com`/`citi.com` 5/101、`battle.net` 23/493…），都在 base rate 附近，没有语义上合理的场景 host。
  - 没有新的特殊 token/dir：特殊 token 只有 3 个家族（§2.6）；普通 filler token 对未覆盖正例的富集也在噪声范围。
  - 宽泛语义组也不富集（未覆盖正例 vs 负例）：email hosts 93.3% vs 90.4%，fileshare 95.6% vs 95.6%，remote_any 44.4% vs 43.7%，dropbox 35.6% vs 33.9%——场景 4/5 在 URL 层没有隐藏 host 语义。
- 结论：**未覆盖的 45 个正例在 URL 字段里像背景用户；没有证据表明存在未发现的第 5 个语义类目（Dropbox/场景 5 也没有）。** 一个合理解释：这些正例的标签/行为信息主要存在于 CERT r5.2 的其它模态（logon/email/file/device/psychometric）或用户的「非 URL 行为」里，URL 序列只保留了部分场景痕迹。

### 3.4 这些语义线索在未见用户上能泛化吗？

**不能。** 现有三组证据一致：

1. **C3 `SEMANTICS_2`**（15 维 `sem_` 块，含场景页命中/位置/占比与 remote 份额）：
   - U（train+test 池，5 折用户分组 × 3 seed，整簇 bootstrap）：`struct+sem` seed42 ΔAUC = **−0.0178 [−0.0457, +0.0095]**（3 seeds 均值 −0.0148，**3/3 为负**）；MDE80 0.0386。
   - 同一块换用户 placebo：ΔAUC = −0.0194 [−0.0386, −0.0000]，3 seeds 均值 −0.0146——**与真块不可区分**。
   - `sem_` 单独 U seed42 = 0.5816 [0.5268, 0.6370]，3 seed 均值 0.5827；D3 = 0.6124——高于随机但明显低于 `struct` 0.6392/0.6493。
   - 去掉场景页（21 个场景 unit）后，非场景正例（约 50 个）没有语义标签能区分（SEMANTICS_1：最小 p=0.0198，BH 后 q=1.0）。
2. **C2 `FEATURES_2`**（14 维 `eda_` 稀疏谓词块，本轮）：
   - `struct+eda` U seed42 ΔAUC = **−0.0172 [−0.0396, +0.0059]**；D3 −0.0030；D1 main +0.0043 / sens −0.0042（两切点反号）；A1 不过。
   - `struct+beh+eda` U Δ = −0.0020 [−0.0328, +0.0271]；D1 为负。
3. **T2（已知用户跨时间）**：`MODEL_1` 的 T2 0.9321（struct）/ 0.9898（all_base）来自**已知用户 cohort 识别 + 标签持续**（B_persist=1.0 上限），不是语义泛化；这不能拿来证明语义线索有外部效度（本轮未读 oot，仅引用已有里程碑）。

**语义可挖空间的量化判断**：

- **不是纯随机**：植入语义线索的富集极强（9/9、3/3、11/11、union 35/289，置换 p≤0.001），说明语义信号客观存在。
- **但可挖空间有限**：强线索只覆盖 **35.4%**（严格 6 谓词）到 **54.5%**（宽泛语义 union）正例；**45.5% 正例在 URL 层没有语义痕迹**；filler/word-bag 无稳健信号；未见用户上语义块 Δ ≤ 0 且与 placebo 不可区分。
- 因此更准确的表述是：**「语义可挖空间有限但不是零——它体现在少量生成器植入的场景页上，而不是可泛化的自然语义」**。

---

## 4. 对实验验证的影响矩阵

| 结果/结论 | 数值示例 | 内部可复现 | 依赖合成结构 | 能否外推 | 说明 |
|---|---|---:|---:|---:|---|
| 协议/统计纪律（pre-registration、用户分组 CV、整簇 bootstrap、MDE、选择偏差控制） | U/D1/D3 定义 | ✅ | 否 | ✅ 方法可复用 | 与数据集真实性无关，是方法层资产 |
| 相对模型比较（如 `struct` > host/path 词袋；`sem_`/`beh_`/`eda_` 无增量） | U 0.6541 vs 0.59 / Δ 等 | ✅ | 部分是 | ⚠️ 仅对本 benchmark 的数据生成过程 | 「在该基准下无增量」成立；不能推成「真实数据上无增量」 |
| 负结果 / 不可检出结论 | U MDE80 0.03–0.04；语义块/行为块 CI 含 0 | ✅ | 部分 | ⚠️ 有限 | 受 99 正例功效与合成噪声两者共同限制；不能宣称真实世界「无效」 |
| U 轨 `struct` 0.6541（D3 0.6493） | 48 维结构/行为 | ✅ | **强** | ❌ | 特征重要性由 day burst/night/gap/host 集中度驱动；这些在合成数据中由「档位事件量 + 植入 after-hours」放大 |
| T2 0.9321 / all_base 0.9898 / B_persist 1.0 | `MODEL_1` | ✅ | **极强** | ❌ | 用户 100% 重叠 + 标签完全持续 + 用户识别；已知用户跨时间不是泛化 |
| 标签持续/嵌套/缺席结构 | 76/99 三窗正；22 人 train+test 10 正（45.5%） | ✅ | **强** | ❌ | 合成窗口 + 离职/被裁模拟；缺席不可打分，也不能当特征 |
| 场景谓词 9/9、3/3、11/11、union 35/289 | EDA_1/本报告 | ✅ | **极强** | ❌ | 生成器有意植入的 21 条特殊 path + after-hours；是 benchmark 的地面真值线索，不是真实语义规律 |
| ROT13 / DMOZ 拼接 token 词表 / 数字后缀 / 6 种扩展名 | 6300 path / 5778 token | ✅ | **是** | ❌ | 合成模板结构；自然语言语义几乎不在 filler token 里 |
| early-stop / 末次事件早停 / 在场模式 | 8/35 等 | ✅ | **强** | ❌ | 由窗口截断 + 生成器活动天数档位 + 缺席模拟造成 |
| 事件量离散档位（16055/1690/4901/27378…） | 269/245/208/207 用户 | ✅ | **是** | ❌ | 生成器模板；若用于建模会学到「档位→标签」而非真实行为 |
| keylogger OOT 新 host（4 个） | actualkeylogger 等 | ✅ | **是** | ⚠️ | 生成器在 OOT 专门放了新厂商；只能说明「类别正则 vs 固定名单」的鲁棒性，不等于真实漂移 |

### 4.1 哪些结论仍然站得住

1. **方法层结论**：预注册协议、用户/时间分组 CV、整簇 bootstrap、MDE、选择偏差审计、nested vs OOF 区分——这些是通用统计/评估方法，不依赖数据真实性。
2. **Benchmark 内的相对结论**：在这一固定数据生成过程下，`struct`（结构/行为）显著优于 host/path 大词袋；`sem_`、`beh_`、`eda_` 在发现通道没有可检出增量；U 轨的诚实泛化读数接近 0.55–0.65。它们可作为「该 benchmark 上方法对比」的结论。
3. **负结果**：在给定 99 正例和 MDE 下，没有看到语义/行为块超过 MDE 的增量；这是数据上的真实观察，但外推需打「合成数据 + 统计功效」双折扣。
4. **数据质量/泄漏教训**：用户重叠、标签持续、缺席结构、train-selected 谓词选择偏差——这些是**有效的方法论警示**，可直接用于真实项目评审。

### 4.2 哪些结论不能外推

- **不能**把 T2 0.93–0.99 说成「新用户泛化」或「真实世界预警 AUC」；
- **不能**把 9/9、3/3、11/11 等场景谓词说成「真实语义理解/检测能力」；
- **不能**把 `struct` 0.65/U 的绝对水平与真实企业员工的行为分布直接对比；
- **不能**把「CERT r5.2」描述成真实用户数据；
- **不能**在没有真实企业数据复现的情况下宣称「agent+xgb 在真实 insider threat 检测中有效」。

---

## 5. 「显著效果」的宣称边界与建议措辞（L1/L2/L3）

按 `PROTOCOL_V2(.1)`：**L1** = 已知用户跨时间（T2）显著优于最强基线；**L2** = RSI/语义生长机制有显著贡献；**L3** = 新用户泛化改进（U）。在合成数据上，三者都必须附加「benchmark 内、不可外推到真实数据」的限定。

**建议的 L1 句（模板）**：

> "在合成基准 CERT_R52（基于 CMU/SEI CERT r5.2 用户/时间/场景框架重新生成的 URL 序列；见 DATA_AUTHENTICITY）上，按预注册 PROTOCOL_V2 协议，系统在 T2 主轨（已知用户跨时间）取得 ROC-AUC = X [CI]，相对冻结基线 ΔAUC = Y [CI]。该读数是合成数据上的已知用户 cohort 识别结果，不是新用户泛化，也不能外推到真实组织。"

**建议的 L2 句（模板）**：

> "在合成基准 CERT_R52 的发现通道上，[机制/特征组] 相对其消融/同基数对照的 ΔAUC = X [CI]；该机制贡献仅在 benchmark 内成立，且场景谓词存在 train 标签选择偏差披露，不能解释为真实语义推理能力。"

**建议的 L3 句（模板）**：

> "在合成基准 CERT_R52 的 U 轨（train+test 池、用户分组 CV、3 seed），系统相对基线的 ΔAUC = X [CI]（MDE80 = M）；这只能说明该方法在该合成 benchmark 的新用户划分上的相对表现；真实世界的新用户泛化仍需在真实企业日志上验证。"

**必须避免的句子**：

- "我们的语义谓词能在真实数据上检测 insider threat"；
- "OOT AUC 0.98 说明模型有强泛化能力"；
- "CERT r5.2 是真实员工浏览日志"；
- 任何不注明「合成 benchmark」的绝对效果宣称。

---

## 6. 建议在最终报告 / README 增加的「数据合成性与外部效度」披露清单

建议直接放入 `reports/campaign_v2_final.md` 与 README 的「数据」章节：

1. **数据来源**：公开 CMU/SEI CERT Insider Threat Test Dataset 本身是合成的（SEI 与 ExactData 合作生成；见 SEI 官方页面与 Glasser & Lindauer 2013）。r5.2 的 2000 用户 / 18 个月 / 99 恶意 / 5 场景框架与本数据一致；但本文件的 3 个 parquet 是任务级 URL benchmark，不是 r5.2 原始 `http.csv` 或原始多表日志。
2. **URL 是模板合成**：`http://host/Title/word/<ROT13 token><random digits>.<6 ext>`，100% http、无 query；6300 唯一路径、467 host；ROT13 后为 DMOZ 风格拼接词；用户共享同一 path 池；事件量呈离散档位（16055/1690/4901/27378… 与 user-day 95/10/29/162…）；周末事件仅 ~2%；这些都不是自然浏览分布。
3. **场景线索是植入的**：21 条特殊 path + 4 个 keylogger 厂商 host + after-hours 00–05 等；它们在 train 上高纯度高 lift（9/9、3/3、11/11、union 35/289），并被 label-permutation placebo 验证（p ≤ 0.001）；但覆盖有限（broad semantic union 54/99 = 54.5%；严格 union 35/99 = 35.4%），剩余 45 个正例在 URL 中无可见语义痕迹（Dropbox/场景 5 也无）。
4. **标签结构是 benchmark 构造**：用户跨窗 100% 重叠、正例嵌套 76 ⊆ 86 ⊆ 99、标签完全持续、缺席模式与标签强相关（train+test-only 22 人 10 正 = 45.5%）。T2 高分（0.93/0.99）与 B_persist=1.0 是「已知用户 cohort 识别」上限，不是泛化。
5. **语义/行为特征的外部效度**：语义块在 U 上 Δ −0.0178（C3）、行为/EDA 块在 U 上 Δ −0.0172/−0.0037（C2），D1/D3 也为中性或负；未见用户上无稳定语义增量。T2/已知用户上可能受益于用户记忆与场景页，但不能外推。
6. **结论边界**：所有数字的内部可复现性成立；外部效度未建立。若未来要在真实组织使用，必须在真实日志上重新做协议、特征与统计检验。

---

## 7. 验证实验（已执行，可复现）

脚本：`experiments/campaign/auth_check.py`（约 5–6 秒）；结果：`results/campaign/auth_check.json`。

它做了以下便宜但决定性的检验：

1. **模板率/编码检查**：raw 抽样 200 行 / 2.72M URL → 100% http、0% query、96.9% 标准模板、0.28% fragment。
2. **生成器量化**：统计用户总事件值的 top 12（16055×269 等）、user-day 的 top 12（95×89779 等）、5 的倍数占比 52.2%、95 占比 26.5%。
3. **共享池/独立序列**：随机用户对平均共享 26.8 条 path（Jaccard 0.091）；120 用户抽样 10/20-gram 跨用户共享 = 0。
4. **特殊单元**：3 个 ROT13 特例 token 家族 + 21 条 path + 16 个 JobHunting host + 4 个 keylogger 厂商 host。
5. **标签线索与置换 placebo**：9 个 clue（含噪声对照 dropbox）observed vs B=2000 标签置换 null；semantic clues empirical p ≤ 0.001，dropbox 0.210。
6. **未覆盖正例画像**：45 正例中 dropbox 35.6%（vs 负例 33.9%）、top host precision 5.5% → 无隐藏语义类目。

```sh
uv run python -m experiments.campaign.auth_check
```

**不确定性与未做的事**：

- 未能直接抓取 KiltHub 上 CERT r5.2 的 readme/answer key（DOI 页面返回空）；r5.2 的 2000 用户/18 个月/99 正例/5 场景细节依据 `DATA_SCHEMA` 与社区资料，未从官方压缩包独立逐项核对。
- 没有生成器源码，无法证明生成者/生成参数；结论基于统计/模板/结构证据。
- 没有读取 oot flag，也没有重做 T1/T2 读数；T2 数字引用 `MODEL_1`（其本身已按预算读取）。

---

## 8. 参考

1. Software Engineering Institute, *Insider Threat Test Dataset*, published 2016-11-28, DOI 10.1184/R1/12841247.v1. `https://www.sei.cmu.edu/library/insider-threat-test-dataset/`（访问 2026-12-20）— "synthetic insider threat test datasets … synthetic background data and data from synthetic malicious actors"；CERT Division + ExactData, LLC + DARPA I2O.
2. J. Glasser & B. Lindauer, *Bridging the Gap: A Pragmatic Approach to Generating Insider Threat Data*, 2013 IEEE Security and Privacy Workshops, DOI 10.1109/SPW.2013.37（摘要经 OpenAlex API 核对，访问 2026-12-20）.
3. 本项目：`docs/campaign/EDA_1.md`、`docs/campaign/MODEL_1.md`、`docs/campaign/SEMANTICS_1.md`、`docs/campaign/SEMANTICS_2.md`、`docs/campaign/FEATURES_2.md`、`docs/campaign/PROTOCOL_V2.md` / `PROTOCOL_V2.1.md`。
