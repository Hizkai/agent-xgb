# EDA_1 — 数据侦探：找「什么信号能把正例分出来」

> Round 1 · C2（EDA / Data Sleuth）· 2026-12-20
> 数据（只读）：`/Users/hizkai/orca/agent-xgb/CERT_R52/`（`.cache/` 事件缓存）
> 脚本：`experiments/campaign/eda1_*.py`；机器结果：`results/campaign/eda1_*.json`
> 纪律：所有**带标签**的统计只用 `train`（2000 行 / 99 正例）。`test`/`oot` 的 `flag` 只在 `eda1_labels.py` 中用于任务点 1 明确要求的跨窗重叠/持续性验证（纯聚合，不落盘单用户标签），**不参与任何特征发现或候选选择**。所有可利用规律只来自无标签字段（host/path/ts/用户行存在性）。

## 0. TL;DR（先看这里）

**能真正把正例分出来的不是普通 host 或普通 token 语义，而是生成器植入的「稀有场景路径/站点」+「夜间/时间行为」+「活动强度/时间定位」三类信号。**

| # | 信号（train 口径） | 支持（users / pos） | precision | recall | lift | p（未校正） | 判断 |
|---|---|---|---|---|---|---|---|
| 1 | 任意事件落在 **00:00–05:59** | 11 / 11 | **100%** | 11.1% | 20.2× | 2.5e-15 | 最强；after-hours 行为；样本很小 |
| 2 | **wikileaks 特例路径**（解码 `The_Real_Story_About_DTAA`）/ `wikileaks.org` | 9 / 9 | **100%** | 9.1% | 20.2× | 1.2e-12 | 强；场景 1 的明确植入 |
| 3 | **keylogger 特例 token** `AAKeylogger`（raw `NNXrlybttre`）+ 4 家 keylogger 厂商 host | 3 / 3 | **100%** | 3.0% | 20.2× | 1.2e-4 | 强但极小；OOT 换了 4 个新厂商 host |
| 4 | `early_stop_heavy`：末次事件 < 8/15 且 n_events > 8000 | 35 / 8 | 22.9% | 8.1% | 4.6× | 2.1e-4 | 有效但非独立：10 个早停正例全部被 1–3/JobHunting 覆盖 |
| 5 | `remote_high`：gotomeeting ≥ 100 或 logmein ≥ 20 事件 | 119 / 15 | 12.6% | 15.2% | 2.5× | 5.2e-4 | 访客内事件数 AUC 0.664 / 0.644；疑似场景 4 |
| 6 | `jobhunt_late`：`JobHunting` 路径首次出现在 7–8 月 | 152 / 17 | 11.2% | 17.2% | 2.3× | 9.0e-4 | 访客内 `f_last2m` AUC 0.618、`span` AUC 0.351（越短越正） |
| 7 | 任意事件在 **06:00** | 135 / 18 | 13.3% | 18.2% | 2.7× | 6.3e-5 | 弱–中；可能只是早到/延长 after-hours |
| 8 | 任一 defense-contractor/雇主 host（6 个） | 991 / 62 | 6.3% | 62.6% | 1.3× | 5.0e-3 | 很弱；只能当 JobHunting 的上下文 |

**合并（OR）** `night 00-05 | wikileaks | keylogger | early_stop_heavy | remote_high | jobhunt_late`：**289 users → 35 positives，precision 12.1%，recall 35.4%，lift 2.4×，p=7.4e-8**。

**明确不要浪费时间的伪方向**：

- 普通 host presence / 普通 host 事件数：**465/467** 个 host 至少被 1 个正例访问；单 host presence AUC 全在 **0.45–0.58** 噪声带（最高的 hp.com=0.576、livestrong.com=0.575、facebook.com=0.575）。
- 扩展名、路径深度、普通 token/词袋：**没有可泛化的语义信号**。28,757 个候选子串扫描经 Bonferroni 后 **0 个显著**；最热的 `automotivetravel`（418 users / 35 pos = 8.4%）、`linux`（746/53=7.1%）、`internettax`（164/18=11.0%）都只是弱线索。
- `career` / `recruiting` / `unemployment` / `hacking` / `security` / `email` / `cloud` 等词在**背景 filler 里就大量存在**（见 §2.4），任何泛化语义谓词都会大量打到负例。
- Dropbox 单独用（683/38=5.6%，p=0.21）、周末（195/12=6.2%，p=0.25）、原始事件总量（AUC 0.546）、活跃天数（AUC 0.450）都接近随机；**场景 5「Dropbox after layoff」在 train URL 字段里没有找到干净信号**。

**最大风险**：用户跨窗 100% 重叠（test/oot 用户 ⊆ train；所有 test/oot 正例 ⊆ train 正例）。上面所有数字都是 train 的 in-sample 统计，样本 3–17 个正例，且线索明显是**生成器合成痕迹**（ROT13 + DMOZ 风格词组拼接 + 特殊驼峰 token + 故意植入的夜间事件）。任何跨窗高分都可能是用户记忆；请按 C1 的新协议在 nested / 用户不相交口径下验证，不要直接用 test/oot 调阈值。

---

## 1. 标签结构、用户跨窗与 split 漂移

### 1.1 每 split 每用户一行

| split | 窗口 | rows | positives | pos_rate |
|---|---|---|---:|---:|
| train | 2010-01 ~ 2010-08（241 天） | 2000 | 99 | 4.95% |
| test | 2010-09（29 天） | 1910 | 86 | 4.50% |
| oot | 2010-10 ~ 2011-06（243 天） | 1888 | 76 | 4.03% |

### 1.2 用户跨窗（验证上一轮结论）

- 用户集合：test 1910 人、oot 1888 人均 **⊆ train 2000 人**（`test_not_in_train=0`、`oot_not_in_train=0`）。
- 正例集合：`test_pos ∖ train_pos = 0`，`oot_pos ∖ train_pos = 0` → **所有 test/oot 正例都 ⊆ train 正例**。
- 用户跨窗次数（在几个 split 中出现）：`3 窗 = 1888`，`2 窗 = 22`，`1 窗 = 90`（共 2000 人；另有 112 人不在 test/oot）。
- **正例持续比例（99 个唯一正例用户）**：`3 窗都正 = 76`，`2 窗正 = 10`，`1 窗正 = 13`；train 正例中有 **86.9%** 在 test 仍为正、**76.8%** 在 oot 仍为正。test 正例 86/86=100% 在 train 为正；oot 正例 76/76=100% 在 train 为正。

> 解读：标签是**用户级且跨窗持续**的，不是按窗口重新抽样。这解释了任何「用户记忆」特征在 test/oot 上虚高。后续验证必须区分「新用户泛化」与「老用户记忆」。

### 1.2b 在场模式与标签（只做结构说明；不是可用特征）

按「用户出现在哪些 split」分组，再看 train flag：

| 在场模式 | users | positives | pos_rate | lift | p |
|---|---:|---:|---:|---:|---:|
| `train+test+oot` | 1888 | 76 | 4.0% | 0.8× | 1.0 |
| `train` only（test/oot 都缺席） | 90 | 13 | **14.4%** | 2.9× | 3.3e-4 |
| `train+test`（oot 缺席） | 22 | 10 | **45.5%** | 9.2× | 2.2e-8 |

> **关键结构发现**：缺席本身与正例强相关——train+test 的 22 人里 10 个正例（45.5%），train-only 的 90 人里 13 个正例（14.4%）。这 23 个「在 oot 缺席」的正例正好解释了「99 个正例里 76 个在 oot 为正、23 个看不到」。
>
> **这不是可编码的特征**：缺席用户没有对应 split 的行，无法被打分；把「行存在性」当特征是结构性泄漏（等价于用离职/缺席泄露标签），并且不能在 T2 的 1888 行上使用。记录在此是为了让 C1/C4 正确解读评估集合：**OOT 主轨实际只在 76 个持续在场正例上计算 recall/AUC**，另外 23 个正例被结构性地排除在外。

### 1.3 train / test / oot 特征分布差异（无标签）

| 指标 | train | test | oot | 备注 |
|---|---:|---:|---:|---|
| events / user（median） | 16,038.5 | 1,995.0 | 15,838.0 | **test 只有 1 个月窗**，原始计数直接掉 ~8× |
| active days / user（median） | 169 | 21 | 167 | 同样是窗长效应 |
| events / active day（median） | 95.0 | 95.0 | 94.9 | **几乎不变** → 用 per-active-day 归一化最稳 |
| 窗口天数 | 241 | 29 | 243 | train/oot 约 8–9 个月 |
| unique hosts | 467 | 463 | 470 | test ⊂ train（少 4 个 keylogger 厂商）；oot +4 个新 host（见 §3.5） |
| unique paths | 6300 | 5513 | 6296 | test 少，因只有 1 个月 |
| decoded tokens | 5777 | 5162 | 5774 | token Jaccard：train–test 0.8815，train–oot 0.9489 |
| 新增路径 / token | — | 51 / 37 | 213 / 150 | 见 `eda1_labels.json` |

**可执行含义**：

- 所有计数类特征要么换成 **per-active-day / per-event share**，要么在各自的**窗口内**做相对位置（例如「最后 15 天」「最后 20% 窗口」），不能拿绝对计数或绝对月份直接比。
- test 没有 keylogger 厂商 host，也没有 keylogger 特例路径 → 该规则在 test 上**不可能触发**（recall=0），这不是 bug。

---

## 2. path / token 语义（重点）

### 2.1 路径结构与编码

train 共 6300 条唯一路径。生成器的主要形状：

| 形状 | 例子 | train 条数 | 含义 |
|---|---|---:|---|
| standard | `/<Wikipedia_Title>/<word>/<ROT13 token><digits>.<ext>` | 6270 | 背景 filler |
| `len1` | `/WboUhagvat1180707852.html` | 14 | **JobHunting** 种子路径（根级） |
| `len2` | `/jobs/WboUhagvat...`、`/hotjobs/WboUhagvat...` | 2 | 同上（带目录） |
| `len4` | `/free-keylogger/.../NNXrlybttre...`、`/products/SpectorPro_Windows/...`、`/Julian_Assange/assange/The_Real_Story_About_DTAA/Gur_Erny...` | 3 | keylogger / wikileaks 特例 |
| `no_ext` | `/Death_Valley_National_Park/timbisha/nvegeniryp` | 3 | filler（无扩展名） |
| `placeholder_p` | `/Albertosaurus/incrassatus/p` | 8 | 占位路径，无 token |

**ROT13 解码**：对全量 path token 做 ROT13 后，普通 token 是 **DMOZ 风格主题短语的拼接**（如 `bicyclehelmetcampgroundactivitiesworkmenscompensation` → `bicycle helmet campground activities workmens compensation`），不是自然句子。词表里天然包含 `security`、`network`、`virtualmachine`、`wideareanetwork`、`computeraidedmanufacturing`、`careerdevelopment`、`recruiting`、`unemployment`、`hacking`、`emailsupport`、`cloud`、`backup`、`internettax` 等。

**3 个特例 token 家族**（也是 train 里仅有的 21 条含大写/下划线的路径）：

| raw token | 解码 | 语义 | train users / events / hosts | test users | oot users |
|---|---|---|---:|---:|---:|
| `WboUhagvat` | **JobHunting** | 求职；出现在 16 个 job/雇主站 | 655 / 358,766 / 16 | 689 | 915 |
| `NNXrlybttre` | **AAKeylogger** | keylogger 厂商站 | 3 / 9 / 4 | **0** | 7 |
| `Gur_Erny_Fgbel_Nobhg_QGNN` | **The_Real_Story_About_DTAA** | wikileaks.org 专属 story 路径 | 9 / 19 / 1 | 3 | 18 |

说明：

- **没有 base64 / 其他编码证据**：token 字符集只有小写字母 + `c++`/`on-line` 的 `+ -`；0 个 token 含数字（数字被剥离在扩展名前的数字后缀里）；只有上述 3 个家族有 `A-Z_`。所有特例路径的**目录名**是明文（`hotjobs`、`jobs`、`free-keylogger`、`SpectorPro_Windows`、`computer-monitoring`、`keylogger`、`wetest`、`products`、`Julian_Assange`），只有 token 本身是 ROT13。
- **Title / mid 段**没有语义信号：搜索 `Wikileaks/Keylogger/Dropbox/Job/Resume/Unemployment/Layoff/CERT/Insider` 只命中 `Julian_Assange` 这条特例路径（三 split 相同）。
- **扩展名 / 路径深度** 无信号：六种扩展名各 ~1000 条路径，各扩展名事件正例率 5.1–5.5%（与 base 5.0% 持平）；standard pattern 5.29%，placeholder_p 7.95%（弱）。
- **数字后缀**：只是每条路径的唯一编号，未见可利用的标签信号（脚本未发现需要单独报告的规律）。

### 2.2 特例路径的使用（无标签，三 split 对照）

| 特例 | train | test | oot |
|---|---:|---:|---:|
| `JobHunting`（16 hosts） | 655 users / 358,766 ev | 689 / 101,600 | 915 / 1,051,132 |
| `AAKeylogger`（keylogger vendor hosts） | 3 / 9 | 0 / 0 | 7 / 29 |
| wikileaks Story path | 9 / 19 | 3 / 6 | 18 / 40 |
| `hotjobs` 目录 | 610 users | — | — |
| `/jobs/` 目录 | 391 users | — | — |
| `free-keylogger` / `SpectorPro_Windows` | 各 1 user | 0 | — |

> `WboUhagvat` 的 16 个 host：`aol.com, boeing.com, careerbuilder.com, craigslist.org, harris.com, hp.com, indeed.com, job-hunt.org, jobhuntersbible.com, linkedin.com, lockheedmartin.com, monster.com, northropgrumman.com, raytheon.com, simplyhired.com, yahoo.com`。
> 注意：**JobHunting 路径并不纯**——655 个用户里只有 41 个正例（6.3%）。它是背景 + 场景共享的路径；要配合时间集中度/雇主 host 才有一点 lift（见 §4.4）。

### 2.3 token 富集（train，用户级；样本 99 正例）

按超几何 p 值排序的前列（完整见 `eda1_paths.json`）：

| decoded token | users | pos | pos_rate | lift | p | 备注 |
|---|---:|---:|---:|---:|---:|---|
| `the_real_story_about_dtaa` | 9 | 9 | 100% | 20.2× | 1.2e-12 | wikileaks 特例 |
| `huntingstandsecuritytide` | 40 | 10 | 25.0% | 5.1× | 1.4e-5 | filler 组合；未过多重检验 |
| `aakeylogger` | 3 | 3 | 100% | 20.2× | 1.2e-4 | keylogger 特例 |
| `blackfridayshoppingfootballseaportsecuritypatch` | 47 | 9 | 19.1% | 3.9× | 3.5e-4 | filler 组合 |
| `cookingrosegardeningsecurity` | 22 | 6 | 27.3% | 5.5× | 4.9e-4 | filler 组合 |
| `countrymusicfieldhockeyinternettax` | 164 | 18 | 11.0% | 2.2× | 7.8e-4 | 含 `internettax` |
| `bowlingleaguesecurity` | 43 | 8 | 18.6% | 3.8× | 9.3e-4 | filler 组合 |
| `deerhuntinginvestmentshoppingwideareanetwork` | 17 | 5 | 29.4% | 5.9× | 1.0e-3 | filler 组合 |
| `standardsvirtualprivatenetwork` | 11 | 4 | 36.4% | 7.4× | 1.4e-3 | filler 组合 |

**多重检验警告**：train 有 **5777** 个唯一 token；Bonferroni α=0.05/5777≈8.7e-6。除了 `the_real_story_about_dtaa`（p=1.2e-12）和 `aakeylogger`（p=1.2e-4，但只有 3 个用户、且语义明确）外，其余都**不显著**。`security` 相关组合虽然反复上榜，但整体 `security` 子串（860 users）正例率只有 5.3%（p=0.27）——不能当作稳定主题信号。

**更稳健的子串扫描**（避免分词歧义）：取出现在 ≥8 个 token 中的 28,757 个子串，用户级超几何检验；Bonferroni α=1.74e-6，**0 个显著**。最高的是：

- `automotivetravel`：418 users / 35 pos（8.4%，lift 1.69）
- `etravel`：788 users / 57 pos（7.2%，lift 1.46）
- `huntingl` / `hunting` 系：1261 users / 78 pos（6.2%，lift 1.25）
- 直接数字：`linux` 746 users / 53 pos（7.1%，lift 1.45，p=5.5e-4）、`automotive` 418/35（8.4%，lift 1.69）、`internettax` 164/18（11.0%，lift 2.22，p=7.8e-4）。

> 结论：**词级语义只有 ~0.53–0.56 的单特征 AUC，且过不了多重检验**。如果后续要做语义特征，应严格限制在「特例 token/目录/host 上下文」，而不是全量词袋。

### 2.4 关键词「假朋友」：filler 词表自带语义噪声

| 关键词 | 含该词的 token 数 | 涉及用户 | 最佳 token（users / pos / p） |
|---|---:|---:|---|
| `job` | 1 | 655 | `jobhunting` 655 / 41 / 0.04 |
| `keylog` | 1 | 3 | `aakeylogger` 3 / 3 / 1.2e-4 |
| `resume` / `dropbox` / `wikileak` | 0 | 0 | 只在 host/path 特例中出现 |
| `career` | 22 | 507 | 22 个组合，正例率约 base；最佳 28/2（p=0.41） |
| `recruit` | 21 | 1268 | 正例率 ~4.7%（lift 0.96） |
| `unemploy` | 23 | 432 | 正例率 5.1%（lift 1.03） |
| `hack` | 20 | 397 | 正例率 6.8%（lift 1.37，p=0.042，未校正） |
| `security` | 44 | 860 | 正例率 5.3%（lift 1.08，p=0.27） |
| `email` | 15 | 613 | 正例率 5.2%（lift 1.05） |
| `cloud` | 17 | 697 | 正例率 3.9%（lift 0.78） |
| `backup` | — | 591 | 正例率 4.9%（lift 0.99） |

**给 C3 的硬约束**：`careerdevelopment`、`recruiting`、`unemployment`、`hacking`、`security`、`emailsupport`、`cloud` 等都是 filler 词表的一部分。语义谓词如果只匹配这些词，会同时命中大量负例（甚至 `cloud` 是反向的）。真正的场景词只有：`JobHunting`、`AAKeylogger`、`The_Real_Story_About_DTAA`、明文目录（`hotjobs/jobs/free-keylogger/SpectorPro_Windows/computer-monitoring/keylogger/wetest/products`）和特定 host。

### 2.5 token ↔ host 关系

| token 出现在几个 host | token 数（train） |
|---:|---:|
| 1 | **5449** |
| 2 | 212 |
| 3 | 69 |
| 4 | 38 |
| 5 | 8 |
| **16** | **1（`jobhunting`）** |

生成器给每个 host 只配少数几条路径（多数 host 1–15 条）；因此「token 与该 host 的专属性」本身就是合成特征。两个异常：`jobhunting` 在 16 个 host（跨 job 站 + 国防雇主），`aakeylogger` 在 4 个 host（keylogger 厂商）。`hotjobs`/`jobs` 目录也只出现在 JobHunting 路径里。

---

## 3. Host 维度

### 3.1 总体：host 几乎不能做单特征

- train 467 个 host；**465 个至少被 1 个正例访问**（只有 `cars.com` 0/6 和 `posterous.com` 0/21 是 0 正例）。
- 单 host **presence AUC** 范围 **0.448–0.576**（全在噪声带；99 正例下 AUC 的 SE≈0.036，467 个 host 的最大值本来就能到 ~0.58）。
  - 最高：hp.com 0.576、livestrong.com 0.575、facebook.com 0.575、avg.com 0.574、noaa.gov 0.572。
  - 最低：wunderground.com 0.448、feedburner.com 0.449、lowes.com 0.454。
- 单 host **事件数/分享**也类似：最高 hp.com / livestrong.com / facebook.com 等约 0.57；无实际区分力。

### 3.2 稀有、高纯 host（真正有用的一类）

| host | users | pos | pos_rate | p | 归属 |
|---|---:|---:|---:|---:|---|
| `wikileaks.org` | 9 | 9 | **100%** | 1.2e-12 | 场景 1 |
| `www.relytec.com` | 2 | 2 | **100%** | 2.4e-3 | keylogger 厂商 |
| `www.softactivity.com` | 2 | 2 | **100%** | 2.4e-3 | keylogger 厂商 |
| `www.refog.com` | 1 | 1 | **100%** | 0.0495 | keylogger 厂商 |
| `www.spectorsoft.com` | 1 | 1 | **100%** | 0.0495 | keylogger 厂商 |
| `blackhatworld.com` | 3 | 1 | 33.3% | 0.14 | 疑似 hacking，支撑不足 |

> 除 wikileaks 和 keylogger 厂商外，没有其他「稀有且纯度高」的 host。`cars.com`/`posterous.com` 的 0 正例只是样本少（6/21），不要当负向规则。

### 3.3 语义 host 组（组内 presence 与事件 share）

| 组 | 用户 | 正例 | pos_rate | lift | p | 备注 |
|---|---:|---:|---:|---:|---:|---|
| job_sites（8 个） | 1830 | 92 | 5.0% | 1.02 | 0.38 | 几乎人人都有；**不是信号** |
| employers（6 个） | 991 | 62 | 6.3% | 1.26 | 0.005 | 弱正 |
| dropbox | 683 | 38 | 5.6% | 1.12 | 0.21 | 单独无信号 |
| fileshare（9 个） | 1913 | 96 | 5.0% | 1.01 | 0.37 | 无 |
| email（6 个） | 1812 | 94 | 5.2% | 1.05 | 0.08 | 无 |
| remote_access（3 个） | 879 | 48 | 5.5% | 1.10 | 0.20 | 组合无；**分 host 看事件数有信号** |
| wikileaks | 9 | 9 | 100% | 20.2× | 1.2e-12 | 强 |
| keylogger_vendors（4 个） | 3 | 3 | 100% | 20.2× | 1.2e-4 | 强但极大 CI |
| hacking（6 个） | 1868 | 93 | 5.0% | 1.01 | 0.52 | 无 |
| banking（10 个） | 1854 | 98 | 5.3% | 1.07 | 0.004 | AUC 0.573，属噪声边界 |
| social / news / shopping | 1876–1991 | 95–99 | 5.0–5.1% | ~1.0 | 0.25–0.63 | 无 |

### 3.4 访客内活动强度（同一 host 的「重度使用」）

仅看**访问过该 host 的用户**，比较事件数/活跃天数：

| host | visitors | pos | 事件数中位数（neg / pos） | 访客内 AUC_n | 访客内 AUC_days |
|---|---:|---:|---|---:|---:|
| `gotomeeting.com` | 391 | 24 | 12 / **100** | **0.664** | 0.625 |
| `logmein.com` | 237 | 16 | 3 / **5.5**（mean 16.5 / 59.4） | **0.644** | 0.609 |
| `citrixonline.com` | 480 | 21 | 2 / 2 | 0.469 | 0.478 |
| `dropbox.com` | 683 | 38 | 61 / 115 | 0.536 | 0.536 |
| `wikileaks.org` | 9 | 9 | — / 2 | — | — |

阈值看：

| 规则（train） | users | pos | precision |
|---|---:|---:|---:|
| gotomeeting ≥ 50 | 130 | 14 | 10.8% |
| gotomeeting ≥ 100 | 93 | 12 | **12.9%** |
| gotomeeting ≥ 500 | 23 | 4 | 17.4% |
| logmein ≥ 20 | 27 | 4 | **14.8%** |
| logmein ≥ 50 | 14 | 3 | 21.4% |
| logmein ≥ 100 | 11 | 3 | 27.3% |
| dropbox ≥ 100 | 291 | 20 | 6.9% |
| dropbox ≥ 500 | 41 | 0 | 0% |

> `gotomeeting` + `logmein` 语义上都属于「远程登录/远程会议」，这与 CERT 场景 4「登录到另一台机器」吻合；**citrixonline 反而无信号**，不要无脑把所有远程工具并在一起。阈值是在 train 上看到的（样本小），且 test 只有 1 个月，需要换成 per-active-day 或 share、并在新协议下验证。

### 3.5 host 对（pair）与合成痕迹

- 排除 wikileaks/keylogger 后，30k 个 host pair 的最高 p 只有 5e-7（google+torrentz 19/108、battle.net+paypal 26/206、hp+seobook 33/312 等），在多重检验下**全是噪声**；没有发现诸如 `logmein+inbox`、`dropbox+job_site` 这类干净的语义组合。
- **OOT 新增的 4 个 host 全部是 keylogger 厂商**：`www.actualkeylogger.com`、`www.dailykeylogger.com`、`www.webwatchernow.com`、`www.wellresearchedreviews.com`；train 的 4 个 keylogger host 在 test 全部缺席（test 463 hosts = train 467 − 4 keylogger 厂商）。
- 因此 keylogger 规则应写**类别/正则/token**（`NNXrlybttre`/`AAKeylogger`、目录 `free-keylogger|keylogger|computer-monitoring|SpectorPro_Windows`、host 正则 `keylog|spy|monitor|watcher|softactivity|relytec|refog|spector`），而不是固定 4 个 host 的白名单。

---

## 4. 时间 / 行为维度

### 4.1 小时分布：生成器只造了「工作时段」，但故意植入了 after-hours

总体事件 06–20 时占绝大多数（周末事件仅 ~1%）；但按**用户是否在某小时有事件**看：

| 小时（train） | users | pos | pos_rate | lift | p |
|---|---:|---:|---:|---:|---:|
| 00 | 6 | 6 | **100%** | 20.2× | 1.3e-8 |
| 01 | 6 | 6 | **100%** | 20.2× | 1.3e-8 |
| 02 | 5 | 5 | **100%** | 20.2× | 2.7e-7 |
| 03 | 7 | 7 | **100%** | 20.2× | 5.9e-10 |
| 04 | 8 | 8 | **100%** | 20.2× | 2.7e-11 |
| 05 | 7 | 7 | **100%** | 20.2× | 5.9e-10 |
| 06 | 135 | 18 | **13.3%** | 2.7× | 6.3e-5 |
| 07 | 1176 | 61 | 5.2% | 1.05× | 0.32 |
| 09–14 | 2000 | 99 | 5.0% | 1.0× | 1.0 |
| 21 | 216 | 17 | 7.9% | 1.6× | 0.033 |
| 22 | 229 | 19 | 8.3% | 1.7× | 0.014 |
| 23 | 231 | 18 | 7.8% | 1.6× | 0.031 |

- **任意事件在 00–05**：11 users / 11 pos（p=2.5e-15）。每个 00–05 小时单独看也都是 100%！
- 这 11 人里 8 人同时访问 wikileaks，3 人（MCP0611、TNB1616、VCF1602）是在夜间做 JobHunting；说明「夜间」可能是场景 1/2 的共用/混合行为，而不是单一场景。
- 21–23 时：236 users / 20 pos（8.5%，p=0.009）——弱正，与 06 时类似，可能是 early/late 工作时段溢出，别单独当强规则。
- 周末：195 users / 12 pos（6.2%，p=0.25）→ 无信号。
- 三 split（无标签）：00–05 有事件用户 train 11 / test **5** / oot **18**；06 时 train 135 / test 123 / oot 126。**test 只有 5 个夜间用户**，如果该规则有效，test recall 会很低（train 11/99≈11% 已很小）。

### 4.2 活跃度与 burstiness

每用户特征（train，正/负中位数，AUC）：

| 特征 | pos_med | neg_med | AUC | 方向 |
|---|---:|---:|---:|---|
| n_events | 16,055 | 16,037 | 0.546 | 几乎无 |
| n_active_days | 169 | 169 | 0.450 | 无 |
| events / active day | 95 | 95 | 0.556 | 极弱 |
| n_sessions（30 min 切） | 488 | 572 | **0.430** | 正例 session 更少 |
| sess_n_mean | 34.6 | 29.1 | 0.559 | 正例每次 session 更长 |
| sess_dur_mean (s) | 8,831 | 7,966 | 0.556 | 弱 |
| gap_max (s) | 314,928 | 313,319 | **0.597** | 正例最大间隔略长 |
| day_n_std | 0 | 0 | **0.591** | 正例日事件数波动更大（含离群） |
| day_n_max | 104 | 95 | 0.573 | 弱 |
| days_before_end | 0 | 0 | 0.543 | 越早停越偏正（见 4.3） |

> `gap_max`/`day_n_std` 在剔除 11 个夜间用户后仍有 AUC 0.587 / 0.554，说明不是纯夜间效应；但也都只有 ~0.55–0.60，属于**弱辅助特征**。

### 4.3 末次事件 / 早停

- 84 个用户末次事件早于 8/15（即窗口最后 ~16 天不活跃）；其中 10 正例（11.9%，p=0.0072）。
- 加上「重度用户」条件（n_events > 8000）：35 users → **8 pos（22.9%，p=2.1e-4）**。
- **关键限制**：这 10 个早停正例**全部**带有至少一个场景标记（keylog 3、night 6、wiki 7、jobhunt 3 的组合）；50 个无任何标记的正例没有一个早停。因此 `early_stop_heavy` 更像「场景正例的伴随行为」，不是独立泛化信号；并且绝对日期不能迁移到 test（只有 9 月）。
- 正确编码方式：相对于**窗口末尾**的「最后 k 天无事件」+ 窗口内活动量，而不是固定 `2010-08-15`。

### 4.4 JobHunting 的时间定位（场景 2 线索）

在 655 个 JobHunting 访客里（41 正例）：

| 特征 | AUC（访客内） | 说明 |
|---|---:|---|
| n（JobHunting 事件数） | 0.399 | **正例反而更少**（负例是背景重度用户） |
| days | 0.382 | 正例活跃天数更少 |
| span_days | **0.351** | 越短越偏正（反向 0.649） |
| f_last2m（7–8 月占比） | **0.618** | 正例更集中在最后 2 个月 |
| jh_start_month | **0.624** | 越晚开始越偏正 |

按首次出现月份（train）：

| 首次出现 | users | pos | pos_rate |
|---|---:|---:|---:|
| 2010-01 | 14 | 0 | 0.0% |
| 2010-02 | 74 | 2 | 2.7% |
| 2010-03 | 131 | 6 | 4.6% |
| 2010-04 | 104 | 6 | 5.8% |
| 2010-05 | 86 | 4 | 4.7% |
| 2010-06 | 94 | 6 | 6.4% |
| 2010-07 | 81 | 11 | **13.6%** |
| 2010-08 | 71 | 6 | 8.5% |

规则（train）：

| 规则 | users | pos | precision | recall |
|---|---:|---:|---:|---:|
| JobHunting starts Jul–Aug | 152 | 17 | **11.2%** | 17.2% |
| JobHunting 最后 2 个月占比 ≥ 0.7 | 230 | 21 | 9.1% | 21.2% |
| JobHunting span < 60 天 | 159 | 19 | **11.9%** | 19.2% |

> 这支持「求职集中在离职前最后一段时间」的语义；但 precision 只有 ~11%，且 test 只有 9 月一个月的窗口，不能再用「7–8 月」这种绝对月份。迁移时应改成：**在窗口内，JobHunting 首次出现位置位于最后 20–25% 窗口内，或最后 20–25% 窗口事件占比高**。

### 4.5 Dropbox / 文件分享（场景 5）

- Dropbox：683 users / 38 pos（5.6%，p=0.21）；访客内事件数 AUC 0.536；`f_last1m` AUC **0.380**（最后 1 个月 Dropbox 占比越高反而**更偏负**）；≥500 事件的 41 个用户 0 正例。
- 文件分享组（9 host）：1913/96=5.0%，无信号。
- **没有找到「Dropbox 上传 after layoff」的干净 URL/时间信号**；如果 C3/C4 想覆盖场景 5，只能依赖更细的组合（例如 Dropbox + 与 layoff 相关的页面/时间），但 train 中目前没有可验证的落点，不要硬造。

### 4.6 月内漂移与分窗对照

- train 1–7 月正例事件占比稳定在 5.4%，8 月 5.0%（无月份漂移）。
- 三 split 窗长不同导致 raw count 不可比；`events / active day` 三 split 均为 ~95，是最稳的归一化方式。

---

## 5. 单特征扫描榜单

完整结果 `results/campaign/eda1_scan.json`（所有 p 值均未做多重校正）。

### 5.1 二值谓词（按 p 排序）

| feature | users | pos | precision | recall | lift | AUC | p | 风险 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `night_00_05` | 11 | 11 | **100%** | 11.1% | 20.2× | 0.556 | 2.5e-15 | 支持 11，CI 宽 |
| `wikileaks_special_path` | 9 | 9 | **100%** | 9.1% | 20.2× | 0.545 | 1.2e-12 | 支持 9 |
| `hour_06_any` | 135 | 18 | 13.3% | 18.2% | 2.7× | 0.558 | 6.3e-5 | 与夜间可能重叠 |
| `keylogger_special_path` | 3 | 3 | **100%** | 3.0% | 20.2× | 0.515 | 1.2e-4 | 支持 3；test=0 |
| `early_stop_heavy` | 35 | 8 | 22.9% | 8.1% | 4.6× | 0.530 | 2.1e-4 | 场景标记的伴随现象 |
| `remote_high` | 119 | 15 | 12.6% | 15.2% | 2.5× | 0.550 | 5.2e-4 | 阈值 train 调 |
| `jobhunt_late` | 152 | 17 | 11.2% | 17.2% | 2.3× | 0.555 | 9.0e-4 | 绝对月份不可迁移 |
| `employers_any` | 991 | 62 | 6.3% | 62.6% | 1.3× | 0.549 | 5.0e-3 | 弱 |
| `early_stop`（无条件） | 84 | 10 | 11.9% | 10.1% | 2.4× | 0.532 | 7.2e-3 | 被轻度负例稀释 |
| `jobhunt_any` | 655 | 41 | 6.3% | 41.4% | 1.3× | 0.532 | 3.97e-2 | 背景共享 |
| `blackhatworld` | 3 | 1 | 33.3% | 1.0% | 6.7× | 0.505 | 0.141 | 支撑不足 |
| `dropbox_any` | 683 | 38 | 5.6% | 38.4% | 1.1× | 0.536 | 0.210 | 无信号 |

### 5.2 连续特征（按 |AUC−0.5| 排序；完整 20 项见 JSON）

| feature | AUC | 方向 / 备注 |
|---|---:|---|
| `jh_span_days`（JobHunting 访客内） | 0.351 | 越短越正（反向 0.649） |
| `jh_start_month`（访客内） | 0.624 | 越晚开始越正 |
| `jh_f_last2m`（访客内） | 0.618 | 最后 2 月占比越高越正 |
| `gap_max` | 0.597 | 最大间隔越大越正（弱） |
| `day_n_std` | 0.591 | 日事件数波动越大越正（弱） |
| `day_n_max` | 0.573 | 日峰值越大越正 |
| `n_hosts` | 0.567 | 正例略广 |
| `n_paths` | 0.564 | 同上 |
| `n_sessions` | 0.430 | 正例 session 更少 |
| `sess_n_mean` | 0.559 | session 更大 |
| `sess_dur_mean` | 0.556 | session 更长 |
| `n_events` | 0.546 | 几乎无 |
| `days_before_end` | 0.543 | 越早停越正 |
| `n_gotomeeting` / `n_logmein` | 0.664 / 0.644（访客内） | 仅访客内；全用户口径 AUC 只有 0.53 |
| `n_jobhunt` | 0.399（访客内） | 负数方向：正例反而更少 |

### 5.3 组合规则

| 规则 | users | pos | precision | recall | lift | p |
|---|---:|---:|---:|---:|---:|---:|
| `union_precise_v1` = night ∪ wiki ∪ keylog ∪ early_stop_heavy ∪ remote_high ∪ jobhunt_late | 289 | 35 | **12.1%** | 35.4% | 2.4× | 7.4e-8 |
| `union_precise_v1_plus_hour6` | 401 | 41 | 10.2% | 41.4% | 2.1× | 4.9e-7 |

> 这只说明「存在可被单特征/简单 OR 捕获的信号」，**不是建模建议**；C4 应在 train-only 特征选择 + 用户不相交/nested 协议下决定是否采用，并考虑这些特征的高度稀疏和小样本方差。

---

## 6. 候选特征 / 谓词清单（按「信号强度 × 可执行性」排序）

> 编码原则：① 用 `log1p` 计数 + 二值/比例；② 计数必须按 `active_days` 或窗口内占比归一化；③ 绝对日期/绝对月份一律不迁移到 test（tests 只有 1 个月窗）；④ 先作为**低基数稀疏特征**给 XGBoost/规则，再在 nested 口径看增益。

### P1 — 强、直接可编码（train 支持 3–11 个正例，需新协议验证）

**P1-a `night_00_05`（after-hours 行为）**

- 证据：任意事件 hour∈[0,5] → 11/11 正例（prec 100%，rec 11.1%，p=2.5e-15）；每个夜间小时单独也是 100%。
- 编码：`n_night = count(ts.hour in 0..5)`、`f_night = n_night / n_events`、二值 `has_night`；可选 `n_late = count(hour in [21,23])`、`n_hour6 = count(hour==6)` 作为软特征。
- 注意：train 仅 11 人；test 无标签计数 5、oot 18；受合成生成器影响大，可能不是真实世界可泛化行为；在 C1 新协议下单独报告此规则的 precision/recall。

**P1-b `wikileaks_special`**

- 证据：`wikileaks.org` 或路径 token `Gur_Erny_Fgbel_Nobhg_QGNN`（解码 `The_Real_Story_About_DTAA`）→ 9/9 正例（p=1.2e-12）。
- 编码：`is_wikileaks = host == "wikileaks.org" OR path contains "Gur_Erny_Fgbel_Nobhg_QGNN"`；二值 + count + `log1p(count)`；因为 test/oot 使用完全相同的路径（test 3 users、oot 18 users，无标签）。
- 注意：9 个正例里 8 个同时有夜间事件，二者高度相关；放进模型时需观察共线性。

**P1-c `keylogger_special`（token + 目录 + host 类别，不要固定 host 白名单）**

- 证据：token `NNXrlybttre`（`AAKeylogger`）在 softactivity/relytec/refog/spectorsoft → 3/3 正例（p=1.2e-4）；4 个 host 的 100% 纯度；OOT 另有 4 个新 keylogger 厂商 host（actualkeylogger、dailykeylogger、webwatchernow、wellresearchedreviews）。
- 编码：`is_keylogger = tok_raw == "NNXrlybttre" OR path_decoded contains "keylogger" OR host matches r"keylog|spy|monitor|watcher" OR path matches r"free-keylogger|SpectorPro_Windows|computer-monitoring|keylogger|wetest"`；二值 + count。
- 注意：train 只有 3 人；test 没有任何 keylogger 路径（不能触发）；OOT 7 人。不要硬编码 4 个 host，否则漏 OOT。

### P2 — 中等信号、与场景解释一致（需要更稳的编码和验证）

**P2-a `remote_access_intensity`（gotomeeting / logmein）**

- 证据：访客内事件数 AUC 0.664 / 0.644；`gotomeeting≥100` = 12/93（12.9%），`logmein≥20` = 4/27（14.8%）；合并 `remote_high` = 15/119（12.6%，p=5.2e-4）；`citrixonline` 无信号（AUC 0.469）。
- 编码：分别算 `log1p(n_gotomeeting)`, `log1p(n_logmein)`, `share_in_user`, `active_days`；不要只用一个硬阈值；可加 `n_remote / n_events`。在 test 的 1 个月窗内用 per-active-day 或占比。
- 注意：语义匹配场景 4（远程访问），但 train 阈值是事后观察；需验证是否只是「重度用户」代理（与 n_hosts/gap_max 有相关性）。
- 注意：`gotomeeting` / `logmein` 在 test/oot 都存在（host 集稳定）；`citrixonline` 不要并入。

**P2-b `jobhunt_timing`（JobHunting 路径 + 时间集中度）**

- 证据：`JobHunting` 路径来自 `WboUhagvat`（16 hosts：job sites + 国防雇主），655/41 但访客内 `f_last2m` AUC 0.618、`span_days` AUC 0.351、首次出现 Jul–Aug 的 17/152（11.2%）；2010-01 首次出现 0/14。
- 编码：`has_jobhunting`、`log1p(n_jobhunting)`、`jh_share = n_jh / n_events`、`jh_first_seen_pos = (first_ts - window_start)/(window_end - window_start)`、`jh_span_frac`、`jh_share_last_quarter`（窗口最后 25% 内的 JobHunting 事件占比）、`n_jobhunting_hosts`（按 16 个 host 汇总，或 2 类：job site vs employer）。
- 注意：JobHunting 是背景共享路径（655 users，只有 41 正例），单独 presence 基本无效；**必须用时间集中度**。绝对月份（Jul–Aug）不能迁移到 test（9 月），要改成窗口内相对位置。

**P2-c `early_stop_heavy`（窗口末尾不活跃 + 重度）**

- 证据：末次事件早于 8/15 且 n_events>8000 → 35 users / 8 pos（22.9%，p=2.1e-4）；但 8 个正例全部有场景标记，独立泛化价值可疑。
- 编码：`last_event_gap_frac = (window_end - ts_max)/(window_end - window_start)`（越大越早停）、`n_events`、`events_active_days`；二值 = `last_event_gap_frac > 0.95`（train 里约等于 8/15 之后无事件）且 `n_events > 8000`；或在窗口最后 10% 内无事件 + 高于中位活跃度。
- 注意：不要硬编码绝对日期；test 只有 29 天、窗口末尾定义需按 split 统一；把它当辅助特征而非主规则。

### P3 — 弱线索 / 备用（不要单独重仓）

**P3-a 全局 burstiness**：`gap_max`（AUC 0.597）、`day_n_std`（0.591）、`day_n_max`（0.573）、`n_sessions`（0.430，反向）、`sess_n_mean`（0.559）、`sess_dur_mean`（0.556）。编码：先按窗口长度/active days 归一化，再 `log1p`；可作为「活动模式」特征组，与 `n_events` 去相关。

**P3-b `hour_06_any`**：18/135（13.3%，p=6.3e-5）；建议只作为 `n_hour6/n_events` 软特征，与 night 一起观察（可能是 after-hours 的延长）。

**P3-c `employers_any`**：991 users / 62 pos（6.3%，p=0.005）；仅作为 JobHunting 的上下文（job site vs defense employer 两类计数），不单独做规则。

**P3-d 语义子串（探索性）**：`automotive*`（8.4%，lift 1.7）、`linux`（7.1%）、`internettax`（11.0%）、`security` 组合（15–36% 但样本 10–60 人且不过多重检验）。不建议进入主特征；若 C3 要试，限定为少量固定词/短语并严格做 FDR 校正。

### 明确不建议（P0）

| 方向 | 证据 | 结论 |
|---|---|---|
| 普通 host presence | 465/467 hosts 有 ≥1 正例；AUC 0.448–0.576 | 丢弃；只有 wikileaks/keylogger/rare hosts 例外 |
| 普通 host 事件数 / share | 最高 AUC ~0.57（hp/livestrong/facebook），无具体语义 | 当噪声；最多作为「活动强度」的少量代表 |
| 扩展名 / 路径深度 | 6 种 ext ~5.1–5.5%；standard 5.3% | 丢弃 |
| 普通 token 词袋 / 泛化 job/career/security/email/cloud 词 | 28,757 子串 0 个过 Bonferroni；filler 词 base rate 附近 | 不要做「语义大词袋」；会被背景噪声淹没 |
| Dropbox 单独 | 683/38=5.6%，p=0.21；访客内 AUC 0.536 | 场景 5 在 train 没有可验证信号；不要强造 |
| 周末 / 原始 event 总量 / active days | 6.2%（p=0.25）；AUC 0.546 / 0.450 | 丢弃；用 per-day 而非总量 |
| Host pair | 30k 对最高 p=5e-7；多重检验后全噪声 | 丢弃；除非先有语义先验 |

---

## 7. 警示：哪些不可信 / 只是记忆 / 只是漂移

1. **用户记忆 + 在场结构（最危险）**：test/oot 用户 100% ⊆ train，且所有 test/oot 正例 ⊆ train 正例；76/99 正例在三个窗口都为正。更关键的是**在场模式本身与标签强相关**：`train+test`（oot 缺席）22 人里 10 个正例（45.5%），`train-only` 90 人里 13 个正例（14.4%）。任何「用户级特征」在 test/oot 上的高 AUC 都可能只是记住了用户，不是泛化；而「是否在某个 split 有行」虽然可由行存在性得到，却属于结构性泄漏（缺席用户无法打分），**绝不能当特征**。C1 的新协议必须用 nested/用户不相交口径；不要因为某特征在 test/oot 上高就纳入。
2. **小样本 + 多重检验**：train 只有 99 正例。night=11、wiki=9、keylog=3、early_heavy=8、remote_high=15、jobhunt_late=17，CI 都很宽；5777 token、28,757 子串、467 host、30k host pair 的扫描均未做 FDR 时不能把 p=1e-3 级结果当作确认。只有特殊 token/host 的 p 量级（1e-12–1e-4）结合语义解释可信度较高。
3. **合成痕迹 / 漂移**：
   - path token 是 ROT13 + DMOZ 主题词拼接；`JobHunting`/`AAKeylogger`/`The_Real_Story_About_DTAA` 是明显的植入值，单词出现率可能不代表真实语义。
   - 时间戳只有工作日 06–20 时（周末事件 ~1%），**夜间 00–05 是极少数植入事件**；这个信号在真实数据上未必存在。
   - test 只有 1 个月（29 天），train/oot 8–9 个月：绝对计数、绝对月份、`start_month` 全部不可迁移。
   - OOT 新增 4 个 keylogger 厂商 host；test 没有 keylogger 厂商 host 和 `AAKeylogger` 路径（0 users）→ 固定 host 白名单会漏/错；使用类别正则 + token。
   - `test` 的 class/behavior 分布可能与 train 的 1 个月切片不同；不能拿 train 的阈值原样搬运。
4. **filler 假朋友**：`career` / `recruiting` / `unemployment` / `hacking` / `security` / `email` / `cloud` 等在背景 URL 里大量存在（见 §2.4），泛化语义谓词会把大量负例打进来；C3 的语义谓词必须**锚定到特例 token / 目录 / host 上下文**，并报告 fire 在负例上的比例。
5. **`early_stop` 的因果歧义**：它和特殊场景标记几乎完全重叠；若 C1 的协议只保留「已知用户」或按窗口切分，早停特征可能等价的只是「场景正例」。不要把 `tmax` 的 AUC 误读成独立的离职信号。
6. **`JobHunting` 不是纯正例**：655 users / 41 pos（6.3%），大量负例也访问 job/雇主站；只按 host 或 token presence 会把 precision 拉到 base 附近。必须结合时间集中度 / host 类别 / 其它信号。
7. **`oldmaid` 类假纯 token**：`dirtridingipodtennishistory`、`campingchecklistmovies` 这种 2/2 的 token 是噪声（5777 个 token 中必有偶然 2/2），不要挑出来当规则；这也是为什么只看 `pos_rate=100%` 的表会误导。
8. **Day 00–05 的极少数事件**：11 个 train 用户里有的只有 1 个夜间事件（如 GFM1815 仅 1 个、SLL0193 仅 2 个）；任何以「事件级」而非「用户级」计算的特征都要防止 1 个事件把整条用户判正；但作为用户级二值特征它确实在 train 上 100% 纯。
9. **数据合规**：`test`/`oot` 的 `flag` 除 `eda1_labels.py` 的聚合重叠检查外未被读取；不要把任何 test/oot 标签信息回灌进特征或阈值；OOT 读取预算按项目协议管理。

---

## 8. 复现与文件

```sh
# 全部 EDA（train 标签统计 + test/oot 仅无标签分布/重叠）
uv run python -m experiments.campaign.eda1_run_all

# 单独运行
uv run python -m experiments.campaign.eda1_labels    # 标签结构 + 跨窗 + 漂移
uv run python -m experiments.campaign.eda1_paths     # ROT13 token + 结构 + 子串扫描
uv run python -m experiments.campaign.eda1_hosts     # host / 组 / 访客内强度 / 新 host
uv run python -m experiments.campaign.eda1_temporal  # 小时 / session / 早停 / JobHunting 时间
uv run python -m experiments.campaign.eda1_scan      # 单特征榜单 + 合并规则
```

| 文件 | 内容 |
|---|---|
| `experiments/campaign/eda1_common.py` | 路径解析、ROT13、token 分词、AUC/超几何检验 |
| `experiments/campaign/eda1_labels.py` | split 统计、用户/正例跨窗、无标签漂移 |
| `experiments/campaign/eda1_paths.py` | path 结构、特殊 token、token/子串富集、编码检查 |
| `experiments/campaign/eda1_hosts.py` | host 富集、语义组、访客内活动、host pair、OOT 新 host |
| `experiments/campaign/eda1_temporal.py` | 小时、session、gap/burst、早停、JobHunting/Dropbox 时间 |
| `experiments/campaign/eda1_scan.py` | 二值/连续单特征榜单 + OR 组合 |
| `results/campaign/eda1_*.json` | 所有机器可读结果（供 C4/C1 复用） |

### 给下一轮的开放问题

1. C1 新协议下，`night_00_05`（train 11、test 5、oot 18 用户）和 `wikileaks_special`（9/3/18）在新用户不相交/nested 口径还能剩多少 AUC？这是判断它们是真信号还是「场景记忆」的关键。
2. OOT 新增的 4 个 keylogger 厂商站必须用类别正则覆盖；`AAKeylogger` token 在 test 为 0，test 的 keylogger recall 预计为 0——协议里要接受这一点，不能为此放宽规则。
3. `remote_high` 是否只是「重度用户」代理？请用 `n_hosts`、`gap_max`、`sessions` 做控制/消融（C4）。
4. JobHunting 时间集中度要改成窗口内相对位置（例如「最后 25% 窗口事件占比」），不要用绝对月份；`WboUhagvat`/`JobHunting` 在三个 split 都存在，可安全作为静态模式。
5. Dropbox / 场景 5 目前没有可靠 URL 信号；如果后续轮次仍无发现，建议在报告中诚实标注「不可从当前 URL/timestamp 字段识别」，不要用泛化 `dropbox` 特征凑数。
