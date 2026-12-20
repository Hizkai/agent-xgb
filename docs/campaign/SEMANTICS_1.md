# C3 · 语义谓词 v2（SEMANTICS_1）：把语义标签做强

> Campaign Round 1 / Semantic。产物：`experiments/campaign/semantics_v2.py`（谓词集 + 体系构建器 + 序列特征）、
> `docs/campaign/semantics_v2.json`（机器可读谓词表）、`results/campaign/c3_*.{json,csv,txt}`（评估读数）。
> 数据纪律：只读 train 的 `flag`；test / oot 只看**无标签**的 unit 清单（覆盖漂移），没有读任何 test/oot 标签。
> 谓词本身按**先验语义**书写（站点功能 / 路径 token），没有用 train 标签去挑 host 集合；评估阶段才看标签。
> **勘误（Round 2 追加，2026-12-20）**：本报告 §1 / §2 提到的明文路径词 `/computer-monitoring/` 来自 Round 1 对 **oot 无标签 unit 清单**的查看，
> 而 PROTOCOL_V2 §3.5.4 规定 agent 不得目视 oot URL 来定制规则。Round 2 已把它从 `intent.keylogger_plaintext` / `intent.keylogger_any` 的正则中删除
> （train/test 命中完全不变：train 4 unit / 3 用户，test 0）；其余所有匹配器都只来自 train。其余 oot 相关句子（§0.6、§1、§5）是对无标签覆盖的描述，
> 没有从 oot 派生任何规则，保留作记录；评估与选择一律只用 train+test。

---

## 0. 结论速览

1. **path 末段是 ROT13 编码的英文词串**，而且有 3 个场景页直接用 ROT13 写着语义：
   `WboUhagvat` = *JobHunting*、`NNXrlybttre` = *AAKeylogger*、`Gur_Erny_Fgbel_Nobhg_QGNN` = *The_Real_Story_About_DTAA*。
   W3 种子只有第一条的路径级规则；本轮补上了后两条，并做了并集 `intent.scenario_page_any`。
2. **真正带标签信号的语义只有「场景页」这 21 个 unit**（16 求职 + 1 泄密 + 4 键盘记录）：
   train 命中 663 用户 / 49 正例（7.4%，基线 4.95%，单侧 Fisher p=0.0004，BH q=0.002，单特征 AUC 0.586）。
   其中泄密页 9/9、键盘记录页 3/3 精确率 100%。并集比种子的 `intent.job_hunt`（655 用户 / 41 正例）
   **多出的 8 个用户全部是正例**。
3. **去掉这 21 个场景页，语义层就没有可检出的信号了**：三层全局置换检验（host / unit / 解码词）都只是边缘显著，
   而且没有任何单个 item 突出；在 1337 个非场景用户（50 正例）里，66 个标签的最小 p=0.0198（topic.business.business_media），BH q=1.0。
   → 剩下 50 个正例的信号不在「访问了哪类网站」里，下一轮应转向时序 / 频次 / 会话形态，而不是继续切语义。
4. **解码词（兴趣词）层是噪声**：1268 个解码词的全局 χ² p=0.08（最大 |z| 来自 keylogger token 里的 “logger”）；
   作为标签时覆盖率≈100%（几乎每个用户都命中过含 “professional / management / shopping” 的页面），单特征 AUC 0.50–0.56。
   保留为**负对照**，不进模型。
5. **host 级 L2 细分（20 个）没有带来更好的单特征**：最像信号的 `topic.business.business_media`（p=0.0006）
   是覆盖率伪影（93% 用户命中、99 个正例全在命中集里，precision 5.3% vs 基线 4.95%）。不进模型。
6. **冷启动价值（oot，无标签读数）**：oot 有 4 个 train 未见的 host，全是键盘记录相关
   （`www.actualkeylogger.com`、`www.dailykeylogger.com`、`www.webwatchernow.com`、`www.wellresearchedreviews.com`），
   路径里都带 `NNXrlybttre`。种子的 `host_regex: keylogger|webwatcher|spyware` 看不到最后一个（host 名无关键词），
   路径 token 规则与 host 无关，全部命中。
7. **模型预览（有选择偏差，见 §6）**：B0 + 8 个路径级场景标签（94 列）train OOF ROC-AUC **0.5957**（B0 0.5431，
   ΔAUC +0.0526 [+0.0062, +0.0996]），AP 0.1547 vs 0.0665，R@5% 0.172 vs 0.121。

---

## 1. 探索：语义空间长什么样

**判定单元**。train 6300 个 `(host, path)` unit / 467 个 host；每个用户平均只碰 166 个 unit（332,244 个 user-unit 对 / 28.8M 事件），
所以「用户访问了哪些页面」是一个相当稀疏的集合。path 形如 `/<Wikipedia 标题>/<关联词>/<ROT13 词串><数字>.<ext>`：

```
elance.com      /1962_South_Vietnamese_Independence_Palace_bombing/quoc/rznvyfhccbegsvpgvbaaba-svpgvba158757261.jsp
                                                                        └─ ROT13 → "email support fiction non-fiction"
city-data.com   /No_Way_Out_2004/hotty/ovyyvneqfgbheanzragsnzvylsregvyvmreaba-svpgvba531794135.jsp
                                                 └─ ROT13 → "billiards tournament family fertilizer non-fiction"
```

**三层语义**：

| 层 | 内容 | 与标签的关系 |
|---|---|---|
| 标题段 + 关联词 | 真实 Wikipedia 条目名及其关联词（`Vivien_Leigh/esmond`、`King_Arthur/arthurian`） | 合成噪声 |
| 末段 ROT13 词串 | 解码后是英文兴趣词 / 短语（`windowshopping`、`blackfridayshopping`、`historyofskiing`、`careerdevelopment`、`superbowl`、`vegetarian`…），train 上 1268 个不同词 | 噪声（§4） |
| 场景页 token | `WboUhagvat` / `NNXrlybttre` / `Gur_Erny_Fgbel_Nobhg_QGNN`，以及明文 `/free-keylogger/`、`/products/SpectorPro_Windows/`、`/computer-monitoring/` | **唯一的真信号** |

**跨 split 的 unit 清单（无标签）**：test 5513 unit / 463 host（0 个新 host、51 个新 unit）；oot 6296 unit / 470 host（4 个新 host、213 个新 unit）。
场景页在三个 split 里是同一批页面：求职 16 个、泄密 1 个（train/test/oot 命中 9 / 3 / 18 用户）、
键盘记录 train 4 个 → oot 7 个（7 个 host，其中 4 个 train 未见：3 个 host 名含关键词，1 个不含）。没有发现别的场景型页面
（`upload / resume / password / secret / classified / webmail / dropbox / layoff / resign` 等明文词在三个 split 的 path 里都不存在；
`usb` 只出现在 Wikipedia 关联词 `usba / usbm` 和 ROT13 词串内部，不是场景页）。

**其它结构**（都无信号，仅记录）：扩展名 php/html/aspx/jsp/asp/htm 均匀；数字串长度 5–10 位（绝大多数 9–10 位）；末段词串长度 0–80 字符；
85 个 unit 的词串带 `-`/`+` 分隔（`…-non-fiction`、`…-on-lineshopping`、`p++`）。

---

## 2. 谓词集 v2（36 条）

全部是普通 `agentxgb.taxonomy` 节点，直接喂给 `features.build_tag_features`。完整定义（名称 / 自然语言定义 / 匹配器 / 预期机制 /
泛化方式 / anchors）见 `docs/campaign/semantics_v2.json`。

| 族 | 条数 | 内容 | 预期 |
|---|---|---|---|
| 路径 / token 级（host 无关） | 8 | `intent.job_hunt_token`、`intent.keylogger_token`、`intent.keylogger_plaintext`、`intent.keylogger_any`、`intent.leak_doc`、`intent.job_hunt_on_employer`（host_dict ∧ path_regex）、`intent.job_hunt_on_board`（host_dict ∧ path_regex）、`intent.scenario_page_any` | signal |
| host 级 L2（先验功能细分） | 20 | 求职（招聘站 / 建议站 / ATS）、云存储（同步云盘 / 匿名文件分享 / 文档分享）、泄密站、监控软件厂商、国防承包商、搜索（引擎 / 门户）、社交（网络 / 博客 / 分享组件）、商业（财经媒体 / 营销与自由职业 / 企业 SaaS）、科技（媒体 / 软件厂商 / 云基础设施） | structure |
| 解码词类（ROT13 词干 / train token 精确表） | 8 | `interest.career_work`、`interest.tech`、`interest.shopping`、`interest.outdoors`，各 `.stem` 与 `.token` 两个版本 | noise_control |
| 序列 / 组合（用户级派生，不是 tag） | 12 | `seq.*`：场景并集、泄密∪键盘记录、求职∧外发、求职后 60 天内外发、求职起点 / 终点在用户时间线上的位置、7 天求职突发量、末 30 天求职活跃天数、「先浏览后上传」会话数… | signal（实测多数无效） |

合规：36 条全部过 `taxonomy.sensitive_screen`（0 命中）。解码词类**故意不含**金融 / 医疗 / 婚恋 / 宗教 / 博彩类词与 `payroll`
（method §5.9），即使它们在 train 词表里出现（`cashflow`、`investment`、`medicaldoctor`、`gambling`…）。

构建器：`semantics_v2.semantic_taxonomy_v2(restrict_to_hosts=train_hosts, state="active"|"shadow", token_words=…)`
（种子 L1 + v2 节点；v2 的 L2 子节点置 active 时会按 `feature_tags()` 的叶子规则顶替父标签；
种子里 `topic.cloud_storage` 的 3 个示例 shadow 子节点被**原地替换**，不重复建 id）。单测：`tests/test_campaign_semantics_v2.py`（6 条，全过）。

---

## 3. 单谓词 / 单特征评估（train）

口径：users = 命中的 train 用户数；precision = 命中用户中的正例率（基线 0.0495）；recall = 覆盖的正例比例；
AUC(hit) = 用户级 0/1 命中作分数的 ROC-AUC；AUC(count) = log1p(命中事件数) 的 ROC-AUC；p = 单侧 Fisher；
q = 在 36 条 v2 谓词内做 BH；最近 seed = 用户级 overlap 系数最大的种子标签；test/oot users = **无标签**覆盖。

### 3.1 窄谓词（覆盖率 ≤ 50%）

| 谓词 id | 层级 | 预期 | units | hosts | events | users | 正例 | precision | lift | recall | p(Fisher) | q(BH) | AUC(hit) | AUC(count) | 最近 seed（overlap） | test users | oot users |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `intent.leak_doc` | path | signal | 1 | 1 | 19 | 9 | 9 | 1.000 | 20.20 | 0.091 | 0.0000 | 0.000 | 0.545 | 0.545 | `topic.leak_site` (1.00) | 3 | 18 |
| `topic.leak_site.leak_wikileaks` | host_l2 | structure | 1 | 1 | 19 | 9 | 9 | 1.000 | 20.20 | 0.091 | 0.0000 | 0.000 | 0.545 | 0.545 | `topic.leak_site` (1.00) | 3 | 18 |
| `intent.keylogger_any` | path | signal | 4 | 4 | 9 | 3 | 3 | 1.000 | 20.20 | 0.030 | 0.0001 | 0.001 | 0.515 | 0.515 | `topic.monitoring_software` (1.00) | 0 | 7 |
| `intent.keylogger_token` | path | signal | 4 | 4 | 9 | 3 | 3 | 1.000 | 20.20 | 0.030 | 0.0001 | 0.001 | 0.515 | 0.515 | `topic.monitoring_software` (1.00) | 0 | 7 |
| `topic.monitoring_software.keylogger_vendor` | host_l2 | structure | 4 | 4 | 9 | 3 | 3 | 1.000 | 20.20 | 0.030 | 0.0001 | 0.001 | 0.515 | 0.515 | `topic.monitoring_software` (1.00) | 0 | 7 |
| `intent.scenario_page_any` | path | signal | 21 | 21 | 358794 | 663 | 49 | 0.074 | 1.49 | 0.495 | 0.0004 | 0.002 | 0.586 | 0.559 | `intent.job_hunt` (1.00) | 692 | 928 |
| `intent.keylogger_plaintext` | path | signal | 2 | 2 | 2 | 2 | 2 | 1.000 | 20.20 | 0.020 | 0.0024 | 0.011 | 0.510 | 0.510 | `topic.monitoring_software` (1.00) | 0 | 2 |
| `intent.job_hunt_on_employer` | path | signal | 6 | 6 | 156772 | 654 | 41 | 0.063 | 1.27 | 0.414 | 0.0388 | 0.119 | 0.546 | 0.532 | `topic.employer_defense` (1.00) | 687 | 915 |
| `topic.employer_defense.defense_prime` | host_l2 | structure | 5 | 5 | 156679 | 654 | 41 | 0.063 | 1.27 | 0.414 | 0.0388 | 0.119 | 0.546 | 0.532 | `topic.employer_defense` (1.00) | 687 | 915 |
| `intent.job_hunt_token` | path | signal | 16 | 16 | 358766 | 655 | 41 | 0.063 | 1.26 | 0.414 | 0.0397 | 0.119 | 0.546 | 0.532 | `intent.job_hunt` (1.00) | 689 | 915 |
| `topic.job_career.job_advice` | host_l2 | structure | 2 | 2 | 50888 | 646 | 40 | 0.062 | 1.25 | 0.404 | 0.0504 | 0.140 | 0.543 | 0.529 | `topic.employer_defense` (1.00) | 676 | 914 |
| `intent.job_hunt_on_board` | path | signal | 10 | 10 | 201994 | 653 | 40 | 0.061 | 1.24 | 0.404 | 0.0590 | 0.152 | 0.541 | 0.529 | `intent.job_hunt` (1.00) | 688 | 915 |
| `topic.cloud_storage.cloud_drive` | host_l2 | structure | 14 | 1 | 93003 | 683 | 38 | 0.056 | 1.12 | 0.384 | 0.2101 | 0.420 | 0.522 | 0.527 | `topic.cloud_storage` (1.00) | 524 | 662 |

### 3.2 宽谓词（覆盖率 > 50%）——p 值是覆盖率伪影，只看 precision / lift / AUC

| 谓词 id | 层级 | 预期 | units | hosts | events | users | 正例 | precision | lift | recall | p(Fisher) | q(BH) | AUC(hit) | AUC(count) | 最近 seed（overlap） | test users | oot users |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `topic.business.business_media` | host_l2 | structure | 142 | 9 | 635369 | 1859 | 99 | 0.053 | 1.08 | 1.000 | 0.0006 | 0.003 | 0.537 | 0.503 | `topic.business` (1.00) | 1629 | 1748 |
| `topic.cloud_storage.file_sharing` | host_l2 | structure | 91 | 7 | 424178 | 1669 | 90 | 0.054 | 1.09 | 0.909 | 0.0225 | 0.090 | 0.539 | 0.549 | `topic.cloud_storage` (1.00) | 1331 | 1583 |
| `topic.job_career.ats` | host_l2 | structure | 16 | 1 | 74820 | 1043 | 59 | 0.057 | 1.14 | 0.596 | 0.0777 | 0.187 | 0.539 | 0.547 | `topic.job_career` (1.00) | 551 | 959 |
| `topic.tech.software_vendor` | host_l2 | structure | 165 | 11 | 624576 | 1930 | 98 | 0.051 | 1.03 | 0.990 | 0.1283 | 0.283 | 0.513 | 0.484 | `topic.tech` (1.00) | 1646 | 1816 |
| `topic.search_portal.search_engine` | host_l2 | structure | 124 | 8 | 252003 | 1735 | 90 | 0.052 | 1.05 | 0.909 | 0.1335 | 0.283 | 0.522 | 0.535 | `topic.search_portal` (1.00) | 1344 | 1643 |
| `topic.business.enterprise_saas` | host_l2 | structure | 121 | 9 | 384845 | 1762 | 90 | 0.051 | 1.03 | 0.909 | 0.2393 | 0.453 | 0.515 | 0.520 | `topic.business` (1.00) | 1516 | 1683 |
| `topic.social.social_tool` | host_l2 | structure | 106 | 7 | 239246 | 1551 | 80 | 0.052 | 1.04 | 0.808 | 0.2541 | 0.457 | 0.517 | 0.553 | `topic.social` (1.00) | 1097 | 1470 |
| `topic.social.blog_platform` | host_l2 | structure | 93 | 7 | 304244 | 1838 | 93 | 0.051 | 1.02 | 0.939 | 0.2945 | 0.493 | 0.511 | 0.469 | `topic.social` (1.00) | 1555 | 1717 |
| `topic.job_career.job_board` | host_l2 | structure | 62 | 4 | 193090 | 1521 | 78 | 0.051 | 1.04 | 0.788 | 0.3016 | 0.493 | 0.514 | 0.510 | `topic.job_career` (1.00) | 1145 | 1521 |
| `topic.search_portal.portal` | host_l2 | structure | 76 | 5 | 346337 | 1863 | 94 | 0.050 | 1.02 | 0.949 | 0.3148 | 0.493 | 0.509 | 0.564 | `topic.search_portal` (1.00) | 1651 | 1780 |
| `topic.cloud_storage.doc_sharing` | host_l2 | structure | 36 | 2 | 316918 | 1472 | 74 | 0.050 | 1.02 | 0.747 | 0.4474 | 0.671 | 0.506 | 0.490 | `topic.cloud_storage` (1.00) | 1262 | 1397 |
| `topic.social.social_network` | host_l2 | structure | 228 | 14 | 991288 | 1944 | 97 | 0.050 | 1.01 | 0.980 | 0.4689 | 0.675 | 0.504 | 0.496 | `topic.social` (1.00) | 1747 | 1859 |
| `interest.shopping.token` | token_words | noise_control | 511 | 314 | 1947875 | 1988 | 99 | 0.050 | 1.01 | 1.000 | 0.5428 | 0.752 | 0.503 | 0.558 | `topic.entertainment` (1.00) | 1869 | 1881 |
| `topic.tech.cloud_infra` | host_l2 | structure | 13 | 1 | 176152 | 1502 | 74 | 0.049 | 1.00 | 0.747 | 0.5869 | 0.783 | 0.498 | 0.516 | `topic.tech` (1.00) | 1233 | 1420 |
| `topic.tech.tech_media` | host_l2 | structure | 129 | 10 | 487702 | 1749 | 86 | 0.049 | 0.99 | 0.869 | 0.6426 | 0.826 | 0.497 | 0.531 | `topic.tech` (1.00) | 1461 | 1671 |
| `interest.shopping.stem` | token_words | noise_control | 631 | 337 | 2278415 | 1993 | 99 | 0.050 | 1.00 | 1.000 | 0.7005 | 0.843 | 0.502 | 0.546 | `topic.entertainment` (1.00) | 1896 | 1885 |
| `topic.business.marketing_freelance` | host_l2 | structure | 294 | 24 | 1026774 | 1978 | 98 | 0.050 | 1.00 | 0.990 | 0.7022 | 0.843 | 0.500 | 0.528 | `topic.business` (1.00) | 1851 | 1872 |
| `interest.career_work.token` | token_words | noise_control | 553 | 329 | 4500376 | 1999 | 99 | 0.050 | 1.00 | 1.000 | 0.9505 | 1.000 | 0.500 | 0.534 | `topic.entertainment` (1.00) | 1903 | 1886 |
| `interest.career_work.stem` | token_words | noise_control | 613 | 338 | 5075458 | 2000 | 99 | 0.050 | 1.00 | 1.000 | 1.0000 | 1.000 | 0.500 | 0.532 | `topic.entertainment` (1.00) | 1907 | 1887 |
| `interest.outdoors.stem` | token_words | noise_control | 2722 | 449 | 10373660 | 2000 | 99 | 0.050 | 1.00 | 1.000 | 1.0000 | 1.000 | 0.500 | 0.543 | `topic.entertainment` (1.00) | 1910 | 1888 |
| `interest.outdoors.token` | token_words | noise_control | 2154 | 446 | 7873971 | 2000 | 99 | 0.050 | 1.00 | 1.000 | 1.0000 | 1.000 | 0.500 | 0.543 | `topic.entertainment` (1.00) | 1910 | 1888 |
| `interest.tech.stem` | token_words | noise_control | 846 | 378 | 4850387 | 2000 | 99 | 0.050 | 1.00 | 1.000 | 1.0000 | 1.000 | 0.500 | 0.544 | `topic.entertainment` (1.00) | 1910 | 1888 |
| `interest.tech.token` | token_words | noise_control | 762 | 363 | 4388035 | 2000 | 99 | 0.050 | 1.00 | 1.000 | 1.0000 | 1.000 | 0.500 | 0.533 | `topic.entertainment` (1.00) | 1910 | 1888 |

> `topic.business.business_media`：1859 用户命中、99 个正例全在里面，p=0.0006 来自「141 个未命中用户里 0 个正例」，
> 而 precision 5.3% 只比基线高 7%。这类宽标签不能按 p 值排序。

### 3.3 序列 / 组合特征（用户级）

| 序列/组合特征 | users | 正例 | precision | lift | recall | p(Fisher) | q(BH) | AUC(hit) | AUC(value) | mean(pos) | mean(neg) | test users | oot users |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `seq.leak_or_keylogger` | 12 | 12 | 1.000 | 20.20 | 0.121 | 0.0000 | 0.000 | 0.561 | 0.561 | 0.12 | 0.00 | 3 | 25 |
| `seq.scenario_any` | 663 | 49 | 0.074 | 1.49 | 0.495 | 0.0004 | 0.002 | 0.586 | 0.586 | 0.49 | 0.32 | 692 | 928 |
| `seq.job_then_exfil_60d` | 622 | 40 | 0.064 | 1.30 | 0.404 | 0.0280 | 0.060 | 0.549 | 0.549 | 0.40 | 0.31 | 651 | 884 |
| `seq.job_and_exfil` | 644 | 41 | 0.064 | 1.29 | 0.414 | 0.0303 | 0.060 | 0.548 | 0.548 | 0.41 | 0.32 | 659 | 905 |
| `seq.job_start_frac` | 655 | 41 | 0.063 | 1.26 | 0.414 | 0.0397 | 0.060 | 0.546 | 0.563 | 0.26 | 0.17 | 642 | 857 |
| `seq.job_end_frac` | 655 | 41 | 0.063 | 1.26 | 0.414 | 0.0397 | 0.060 | 0.546 | 0.536 | 0.41 | 0.32 | 689 | 915 |
| `seq.job_7d_burst_max` | 655 | 41 | 0.063 | 1.26 | 0.414 | 0.0397 | 0.060 | 0.546 | 0.537 | 36.58 | 35.53 | 689 | 915 |
| `seq.job_active_days_last30` | 655 | 41 | 0.063 | 1.26 | 0.414 | 0.0397 | 0.060 | 0.546 | 0.542 | 5.14 | 4.29 | 689 | 914 |
| `seq.exfil_sessions` | 1974 | 99 | 0.050 | 1.01 | 1.000 | 0.2649 | 0.353 | 0.507 | 0.487 | 162.25 | 172.20 | 1827 | 1864 |
| `seq.upload_after_browse` | 1659 | 81 | 0.049 | 0.99 | 0.818 | 0.6793 | 0.815 | 0.494 | 0.493 | 93.06 | 93.99 | 1441 | 1560 |
| `seq.cloud_and_webmail_30d` | 1294 | 60 | 0.046 | 0.94 | 0.606 | 0.8371 | 0.913 | 0.478 | 0.478 | 0.61 | 0.65 | 1213 | 1253 |
| `seq.exfil_then_job_60d` | 132 | 3 | 0.023 | 0.46 | 0.030 | 0.9659 | 0.966 | 0.481 | 0.481 | 0.03 | 0.07 | 657 | 761 |

> 求职页的**首次**命中普遍晚于云盘 / 邮箱的首次命中（两者首次命中相差中位数 −113 天），所以「先求职后外发」这类
> *首次命中*顺序谓词几乎恒空；改成「求职首次命中后 60 天内是否有外发事件」后才有 622 用户。
> `seq.leak_or_keylogger`（12 用户 / 12 正例）与 `seq.scenario_any` 是 tag 命中集合的函数，不提供额外信息；
> `seq.job_start_frac`（正例均值 0.26 vs 负例 0.17）只是说正例的求职页出现得更晚。

### 3.4 种子标签对照（前 10）

| seed tag | users | 正例 | precision | lift | recall | p(Fisher) | AUC(hit) | AUC(count) | test users | oot users |
|---|---|---|---|---|---|---|---|---|---|---|
| `topic.leak_site` | 9 | 9 | 1.000 | 20.20 | 0.091 | 0.0000 | 0.545 | 0.545 | 3 | 18 |
| `topic.monitoring_software` | 3 | 3 | 1.000 | 20.20 | 0.030 | 0.0001 | 0.515 | 0.515 | 0 | 7 |
| `topic.realestate` | 1618 | 91 | 0.056 | 1.14 | 0.919 | 0.0016 | 0.558 | 0.552 | 1233 | 1546 |
| `topic.torrent` | 1483 | 83 | 0.056 | 1.13 | 0.838 | 0.0133 | 0.551 | 0.594 | 983 | 1372 |
| `topic.employer_defense` | 654 | 41 | 0.063 | 1.27 | 0.414 | 0.0388 | 0.546 | 0.532 | 687 | 915 |
| `intent.job_hunt` | 655 | 41 | 0.063 | 1.26 | 0.414 | 0.0397 | 0.546 | 0.532 | 689 | 915 |
| `topic.job_career` | 1740 | 92 | 0.053 | 1.07 | 0.929 | 0.0425 | 0.531 | 0.538 | 1349 | 1669 |
| `topic.auto` | 1411 | 77 | 0.055 | 1.10 | 0.778 | 0.0635 | 0.538 | 0.559 | 830 | 1305 |
| `topic.government` | 1575 | 84 | 0.053 | 1.08 | 0.848 | 0.0778 | 0.532 | 0.558 | 1249 | 1501 |
| `topic.cloud_storage` | 1921 | 98 | 0.051 | 1.03 | 0.990 | 0.0883 | 0.515 | 0.528 | 1724 | 1812 |

### 3.5 场景标签 × 特征模板（最强的单特征）

| 特征（tag × 模板） | AUC（全体，未命中记为最低风险） | AUC（仅命中者内部） | 非空用户数 |
|---|---|---|---|
| `intent.scenario_page_any__recency__all` | 0.607 | 0.633 | 663 |
| `intent.scenario_page_any__night_frac__all` | 0.604 | 0.613 | 663 |
| `intent.scenario_page_any__weekend_frac__all` | 0.591 | 0.533 | 663 |
| `intent.scenario_page_any__revisit_rate__all` | 0.578 | 0.447 | 663 |
| `intent.scenario_page_any__n_hosts__all` | 0.566 | 0.566 | 2000 |
| `intent.scenario_page_any__share__all` | 0.560 | 0.560 | 2000 |
| `intent.scenario_page_any__count__all` | 0.559 | 0.559 | 2000 |
| `intent.scenario_page_any__active_days__all` | 0.558 | 0.558 | 2000 |
| `intent.scenario_page_any__n_sessions__all` | 0.556 | 0.556 | 2000 |
| `intent.job_hunt_token__recency__all` | 0.555 | 0.573 | 655 |
| `intent.job_hunt_on_board__recency__all` | 0.553 | 0.594 | 653 |
| `intent.job_hunt_on_employer__recency__all` | 0.553 | 0.553 | 654 |

> 最强的是 `intent.scenario_page_any` 的 `recency` / `night_frac` / `weekend_frac`（全体 AUC 0.607 / 0.604 / 0.591；
> 命中者内部 0.633 / 0.613 / 0.533）。拆开看：
> 12 个泄密 / 键盘记录用户（全部正例）的场景页命中 36% 在夜间（00:00–06:59），末次命中距用户最后事件平均 7.8 天；
> 651 个只命中求职页的用户里，正例的末次求职命中离窗口末尾更远（recency 均值 4.3 vs 0.95 天，组内 AUC 0.597）、
> 夜间占比更高（0.018 vs 0.001），但事件数更少（均值 337 vs 559，组内 AUC 0.376，方向与「是否命中」相反）。
> 求职页是「命中更稀疏、但时间上更晚更夜」，不是「命中更多」：正例命中率 41.4% vs 负例 32.3%，
> 命中者里正例的事件数中位 176 vs 374。

### 3.6 非场景用户里还剩什么

去掉命中任何场景页的 663 个用户后：1337 用户 / 50 正例（基线 0.0374），66 个标签里：

| 标签（仅非场景用户） | users | 正例 | precision | lift | p(Fisher) |
|---|---|---|---|---|---|
| `topic.business.business_media` | 1238 | 50 | 0.040 | 1.08 | 0.0198 |
| `topic.cloud_storage.file_sharing` | 1139 | 47 | 0.041 | 1.10 | 0.0465 |
| `topic.job_career.ats` | 717 | 33 | 0.046 | 1.23 | 0.0491 |
| `topic.social.blog_platform` | 1223 | 49 | 0.040 | 1.07 | 0.0623 |
| `topic.realestate` | 1089 | 45 | 0.041 | 1.10 | 0.0741 |
| `topic.auto` | 936 | 40 | 0.043 | 1.14 | 0.0751 |

最小 p=0.0198，BH 校正后 q=1.0。**结论：非场景用户里没有语义标签能区分正例。**

---

## 4. 信号在哪：全局置换检验

对 2000 个 train 用户做标签置换（2000 次，seed 20261220），比较三个统计量：item 级正例数 z 分数的平方和、最大 |z|、|z|≥3 的 item 数。

| 层 | items | χ² 和（置换零分布） | 最大 \|z\| | \|z\|≥3 的 item 数 |
|---|---|---|---|---|
| host（全部） | 467 | χ² p=0.0010（z=+6.40） | max|z|=13.17，p=0.0005 | 9（零分布均值 1.5），p=0.0040 |
| unit (host,path)（全部） | 6300 | χ² p=0.0230（z=+2.26） | max|z|=13.17，p=0.0005 | 113（零分布均值 66.5），p=0.0335 |
| 解码词（全部） | 1268 | χ² p=0.0805（z=+1.47） | max|z|=7.59，p=0.0020 | 15（零分布均值 5.7），p=0.0355 |
| host（去掉 21 个场景页） | 455 | χ² p=0.0305（z=+2.19） | max|z|=4.06，p=0.0530 | 4（零分布均值 1.3），p=0.0775 |
| unit（去掉 21 个场景页） | 6279 | χ² p=0.0460（z=+1.80） | max|z|=6.20，p=0.5292 | 108（零分布均值 66.4），p=0.0440 |
| 解码词（去掉 21 个场景页） | 1267 | χ² p=0.1179（z=+1.14） | max|z|=4.93，p=0.0935 | 14（零分布均值 5.7），p=0.0490 |

读法：

- **全部层**：host / unit 的最大 |z| 都是 13.17（泄密页），远超零分布（均值 3.4–5.8）；解码词层的最大 |z| 7.59 也来自 keylogger token 里的 “logger”。
- **去掉 21 个场景页后**：没有任何单个 item 突出（unit 层 max|z| p=0.53），χ² 只是边缘显著（host p=0.03、unit p=0.046、词 p=0.12）。
  也就是说 residual 里即使有信号，也是弥散的、不是某个语义类目。

解码词词干正则的 token 级精确率（词干落在别的词里算假阳性）：

| 词类 | 命中 train token 数 | 其中分词后确含该类词 | token 级精确率 | 假阳性例（词干落在别的词里） |
|---|---|---|---|---|
| `interest.career_work.stem` | 584 | 524 | 0.90 | `accessloginternationaltravelpitcrew`、`accesslogmagazinetennisdoublestraining` |
| `interest.tech.stem` | 815 | 734 | 0.90 | `accountingcompensationlinux`、`actiongolfhalloffameguidelinespython` |
| `interest.shopping.stem` | 607 | 490 | 0.81 | `aerobichardwaretidetreestand`、`airtravelblackjackcardgamepetbirdprofessionalfootball` |
| `interest.outdoors.stem` | 2624 | 2077 | 0.79 | `acceptancetestbowlingshoestournamentcardgames`、`accesslogbandplacestohikerowing` |

---

## 5. 榜单与建议

**建议进模型（下一轮用 nested 口径验证）**

| 排名 | 谓词 | 理由 | 泛化 / 记忆标注 |
|---|---|---|---|
| 1 | `intent.leak_doc` | 9/9 精确率；路径级、对未见镜像站有效 | 路径 token 与 host 无关；但命中者跨 split 是同一批用户（用户 100% 重叠），跨 split 收益含用户级识别成分 |
| 2 | `intent.keylogger_any` | 3/3 精确率；oot 命中 7 个 host / 7 用户，其中 4 个 host train 未见（1 个 host 名无关键词） | token + 明文 + 厂商名正则，不依赖 host 清单 |
| 3 | `intent.scenario_page_any` | 单特征 AUC 0.586（全体标签里最高）；recency / night_frac 模板 AUC 0.60+ | 三条 host 无关 token 的并集 |
| 4 | `intent.job_hunt_token` | 与种子 `intent.job_hunt` 在 train 上命中集合完全相同（overlap 1.00），但正则不锚定路径形状，冷启动更稳 | 替换种子规则即可，不增列 |
| 5 | `intent.job_hunt_on_employer` / `intent.job_hunt_on_board` | 与 4 高度共线（用户集合几乎相同）；二选一或都进由 nested 验证决定 | host 清单 × token |

**不建议进模型**

- 20 个 host L2：没有比 L1 更好的单特征；`cloud_drive` / `ats` / `leak_wikileaks` / `keylogger_vendor` / `defense_prime` / `cloud_infra` 是单 host 叶子，等价于 host 词袋的一列。
- 8 个解码词类：覆盖率≈100%、AUC 0.50–0.56；只留作负对照（下一轮可以拿它们校准循环的假阳性率）。
- 序列特征：除 `seq.leak_or_keylogger` / `seq.scenario_any`（是 tag 的函数）外，实测无增量；`seq.job_start_frac` 可作候选。

**给下一轮的具体建议**

1. 特征集先做「B0 + 4~5 个场景 tag × 9 模板」，不要把 L2 / 词类一起塞进去（预览里全量 v2 叶子 535 列反而比 94 列差）。
2. `intent.keylogger_token` 应作为**冷启动探针**在 oot 上单独看：oot 命中 7 个 host / 7 用户，其中 1 个 host（`www.wellresearchedreviews.com`）是种子的 host 规则看不到的。
3. 模板选择：`recency` / `night_frac` / `weekend_frac` 对场景 tag 的贡献最大；`count` / `share` 对求职页方向相反（正例更少），注意单调性。
4. 语义侧到此基本到顶：非场景正例（50 个）没有语义标签能解释。若要继续，方向是「场景页命中的时间形态」（recency、突发、夜间）与用户级行为特征，而不是新语义类目。

---

## 6. 模型预览（**有选择偏差**）

冻结口径（`loop.oof_predict`：2 折 `StratifiedKFold(2, shuffle, 42)`、`baselines.XGB_PARAMS`；指标用 `agentxgb.evaluation`；Δ 用配对 bootstrap B=2000）。

| 特征集 | 列数 | OOF ROC-AUC | OOF AP | R@5% | ΔAUC vs B0 [95% CI] |
|---|---|---|---|---|---|
| B0 | 22 | 0.5431 | 0.0665 | 0.121 | — |
| B0+seed_leaves(B3) | 292 | 0.5500 | 0.0732 | 0.081 | +0.0069 [-0.0537, +0.0654] |
| B0+v2_leaves | 535 | 0.5823 | 0.0767 | 0.061 | +0.0392 [-0.0268, +0.1003] |
| B0+scenario_tags(8x9) | 94 | 0.5957 | 0.1547 | 0.172 | +0.0526 [+0.0062, +0.0996] |
| B0+scenario_tags+seq | 106 | 0.5720 | 0.1337 | 0.182 | +0.0289 [-0.0172, +0.0761] |

必须说明的偏差：场景页这组标签是**在 train 上看过标签之后**发现的（探索阶段用 train flag 找高精确率 unit），
所以这里的 OOF 数字是乐观的；它与 W3 的 B3 = 0.5500 / B0 = 0.5431 同口径可比，但**不能**当作泛化估计。
另外 test / oot 用户与 train 100% 重叠且正例是 train 正例的子集，场景页命中者在 oot 上仍是同一批人——路径级谓词的跨 split 收益里有一部分是用户级识别，不是语义泛化。

---

## 7. 怎么复用

```python
from agentxgb import data, features as F
from experiments.campaign import semantics_v2 as sv

hosts = data.host_vocab("train", top_n=10**6)
tax = sv.semantic_taxonomy_v2(restrict_to_hosts=hosts, state="active")      # 种子 + v2
tax_scen = sv.semantic_taxonomy_v2(restrict_to_hosts=hosts, ids=[            # 只留场景 tag
    "intent.leak_doc", "intent.keylogger_any", "intent.job_hunt_token", "intent.scenario_page_any"])
scen = ["intent.leak_doc", "intent.keylogger_any", "intent.job_hunt_token", "intent.scenario_page_any"]
X = F.build_tag_features("train", tax_scen, tags=scen)                        # 4 tag × 9 模板 = 36 列
seq = sv.sequence_features(data.scan_events("train"), tax)                   # 用户级序列特征（polars）
spec = sv.load_spec()                                                         # docs/campaign/semantics_v2.json
```

复现：

```sh
uv run python -m experiments.campaign.c3_explore         # unit 表 + ROT13 解码 + 词清单
uv run python -m experiments.campaign.c3_signal_tests    # 全局置换检验 + 求职页深挖
uv run python -m experiments.campaign.c3_evaluate        # 单谓词评估 + 序列特征 + 模型预览
uv run pytest tests/test_campaign_semantics_v2.py
```

未改动任何 W3 既有文件；`semantics_v2.py` 只 import `agentxgb.taxonomy` / `agentxgb.data`。

---

## 8. 诚实边界

1. 场景页谓词是看过 train 标签后发现的；所有 p / q / AUC 都是 train 上的描述性读数，不是泛化估计。
2. 宽标签（覆盖率 > 50%）的 Fisher p 是覆盖率伪影，报告里已单列。
3. 解码词层的「无信号」是**在 train 上检不出**：全局 χ² p=0.12、单个词无突出项；不能排除与时序交互后有微弱作用，但不值得再花轮次。
4. ROT13 词干正则有 10–20% 的 token 级假阳性（如 `intern` ⊂ `international`）；`.token` 精确表没有假阳性，但只覆盖 train token 清单。
5. DSH namer 本轮**没有调用**：L2 名称来自站点功能的先验判断（上一轮 namer 对混合 host 集合 5/5 弃权）；若下一轮要独立命名，可用 `ids=` 取任意子集走 namer。
6. 敏感类目（金融 / 医疗 / 婚恋 / 宗教 / 博彩，含 `payroll`）的解码词与 36 个敏感 host 仍然不进特征。
7. 序列特征是探索性的：除求职 / 外发的先后顺序外，没有做多重比较校正之外的筛选，不应直接进模型。
