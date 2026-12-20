# CURLIE_SEMANTIC_V1 — Curlie 语义谓词 v1 与首轮增量实验

> C3（Semantic）· Phase 2 Round 2 · 2026-12-20
> 数据：`tasksource/curlie-domains`（CC BY 4.0；C2 `DATA_CANDIDATES.md` 的 Top 1）。单标签子集：train 556,128 行 / val 158,902 行；**test 从未读取**。
> 协议：train 拟合 → val 评估；指标 accuracy + macro-F1；配对 bootstrap B=2000（按行重采样，同批重采样共享）。
> 代码：`experiments/campaign2/curlie_semantic.py`（谓词体系 v1 / v1.1）、`curlie_semantic_exp.py`（实验）、`curlie_semantic_report.py`（本文件生成器）；结果：`results/campaign2/curlie_semantic_v1*.json`。
> 状态：C1 的 `annex_curlie.md` 与 C2 的 `CURLIE_BASELINES.md` 尚未发布；本轮的「强线性基线」是 C3 自建的 char TF-IDF + LR（**临时**，C2 的最强经典基线发布后需替换重跑）。

---

## 0. 结论速览

1. **语义谓词体系 v1**：126 个 a priori 谓词（38 个 TLD 语义 + 88 个多语种关键词谓词，约 1.25 万词条）+ 25 维结构块。train 上「命中行属于期望类」的精确率均值 0.349 / 中位 0.314（各类先验 0.6%–30%）；覆盖偏斜：只有 3 个谓词覆盖率 > 5%（`tld_com` 50%、`tld_cc_de` 16%、`tld_org` 11%），0.6% 的行没有任何语义命中。
2. **零训练规则投票**（每个谓词给期望类投一票）：val accuracy 0.3553 / macro-F1 0.1956，相对多数类（0.3059 / 0.0335）Δmacro-F1 +0.1621 [+0.1592, +0.1650]：可解释、零训练、显著高于多数类，但离强基线很远。
3. **语义单独**：`sem_lr` 0.3965 / 0.2060，`sem_xgb` 0.4039 / 0.2186；char TF-IDF + LR 基线 0.5150 / 0.3703。语义谓词单独**没有接近**强线性基线。
4. **+语义增量（v1）**：对**强线性基线为负**——`B_tfidf+sem − B_tfidf` Δacc -0.0126 [-0.0141, -0.0110]，Δmacro-F1 -0.0129 [-0.0161, -0.0099]（CI 不含 0；注意两边的 LR 都撞到 100 轮上限，特征更多的组合模型更欠收敛，负 Δ 可能部分是优化假象）；对**弱 XGB 基线（SVD 64）为正**——`B_xgb_svd+sem − B_xgb_svd` Δacc +0.0286 [+0.0270, +0.0301]，Δmacro-F1 +0.0606 [+0.0572, +0.0638]，但绝对水平 0.2633 仍远低于线性基线 0.3703。
5. **生长轮 v1.1**（看过 train 误差后设计，**selection-bias**）：retire 19 个低精确率谓词 + 新增 8 个（地方报纸格式词、棋类、游戏名、食谱、园艺、育儿、童军 / 青少年、社团）+ 允许「格式词」后缀匹配。规则投票 0.3716 / 0.2158（v1 0.3553 / 0.1956）；`sem_lr` 0.3945 / 0.2225；`sem_xgb` 0.4008 / 0.2296。+语义增量：线性 Δmacro-F1 -0.0060 [-0.0092, -0.0028]，XGB Δmacro-F1 +0.0716 [+0.0681, +0.0751]。
6. **判断**：在 Curlie 上，agent 写的语义谓词是一个**弱但真实**的信号源（macro-F1 0.20–0.22，多数类 0.03），能显著抬升弱基线（+0.06~+0.07 macro-F1），但在强线性基线之上是**负增量**（−0.013）——与 Phase 1 的「拼接稀释」一致；且「语义 = 词法冗余」这一替代解释尚未排除。按 `ARCHITECTURE_V2` 的 L-B 判据，**本轮没有跑通**。下一步：残差阶段 + dark-matter 挖掘 + 同预算词法对照（§4）。

---

## 1. 语义谓词体系 v1

### 1.1 设计

- **谓词 = id + 期望类 + 自然语言含义 + matcher（TLD 集合 / 词干集合）+ provenance**；v1 全部 `a_priori`（按 Curlie 类目定义与通用网络词汇书写，**写完才看任何标签统计**）。
- **匹配规则（确定性、可审计）**
  1. 域名单词化：去 `www`，取注册域（SLD）与子域，按非字母切 token（连字符、数字切开；`shop24online` → `shop` + `online`）。
  2. 词干命中 = token 等于词干；或 token 以词干开头（词干 ≥ 4 字母；3 字母仅白名单如 `art/law/job/edu/gov/web`）；或 token 是两个词表词干的复合（`onlineshop` = `online` + `shop`）。
  3. **拒绝纯后缀匹配**：`transport` 不算 `sport`（Phase 1 的 host 词典没有这类问题，域名里很常见）。
  4. 3 字母词干默认只匹配整 token（避免 `tax` → `taxi`、`car` → `career`）。
- **多语种词表**：EN / DE / NL / FR / ES / IT / PL / RU 音译 / JA 罗马字。Curlie 的域名 37.6% 是 ccTLD，`.de` 一国就占 15.6%。
- **TLD 语义（38 个）**：政府 / 教育 / 组织 / 商业 / 新通用 / 语义后缀（shop、travel、health、news、tech、science、games…）/ 12 个国家-语言区域组（每个组带一个期望类，类先验低时这个期望类只是弱先验）。
- **结构块（25 维）**：SLD 长度分桶、标签数、连字符、数字、IDN、ccTLD、token 数等；它属于经典特征，单列以便消融。

### 1.2 谓词统计（train）

按期望类汇总：

| 期望类 | 谓词数 | 命中行合计（去重前） | 覆盖率最高谓词 | 类内精确率中位数 |
|---|---:|---:|---|---:|
| Arts | 5 | 20344 | `kw_art_visual`（0.0142） | 0.427 |
| Business | 33 | 561906 | `tld_com`（0.5033） | 0.362 |
| Computers | 7 | 17869 | `kw_web_internet`（0.0109） | 0.312 |
| Games | 5 | 6960 | `kw_game_platforms`（0.0048） | 0.139 |
| Health | 5 | 14580 | `kw_health_core`（0.0102） | 0.595 |
| Home | 5 | 32203 | `kw_home_realestate`（0.0123） | 0.040 |
| Kids and Teens | 3 | 4408 | `kw_kids_school`（0.0039） | 0.143 |
| News | 5 | 8850 | `kw_news_brands`（0.0072） | 0.126 |
| Recreation | 8 | 19028 | `kw_outdoor`（0.0148） | 0.311 |
| Reference | 8 | 12708 | `tld_edu`（0.0075） | 0.183 |
| Science | 9 | 12805 | `kw_sci_astro`（0.0060） | 0.167 |
| Shopping | 8 | 11963 | `kw_shop_core`（0.0071） | 0.306 |
| Society | 16 | 87278 | `tld_org`（0.1073） | 0.397 |
| Sports | 9 | 11131 | `kw_sport_core`（0.0054） | 0.675 |

覆盖率最高的 30 个谓词（全部 126 个见 `results/campaign2/curlie_semantic_v1.json`）：

| 谓词 | 类型 | 期望类 | 词条数 | train 命中 | 覆盖率 | 精确率（期望类） | 实际最多类 |
|---|---|---|---:|---:|---:|---:|---|
| `tld_com` | tld | Business | 145 | 279922 | 0.5033 | 0.354 | Business |
| `tld_cc_de` | tld | Business | 4 | 86757 | 0.1560 | 0.267 | Business |
| `tld_org` | tld | Society | 58 | 59648 | 0.1073 | 0.424 | Society |
| `tld_cc_east_asia` | tld | Business | 46 | 23399 | 0.0421 | 0.624 | Business |
| `tld_cc_nl_be_lu` | tld | Business | 3 | 19414 | 0.0349 | 0.261 | Business |
| `tld_cc_ru_ua` | tld | Business | 19 | 19023 | 0.0342 | 0.386 | Business |
| `tld_cc_uk_ie` | tld | Business | 12 | 17025 | 0.0306 | 0.244 | Business |
| `tld_cc_nordic` | tld | Business | 8 | 16850 | 0.0303 | 0.285 | Business |
| `tld_cc_it` | tld | Business | 3 | 15313 | 0.0275 | 0.523 | Business |
| `tld_cc_fr` | tld | Business | 21 | 11027 | 0.0198 | 0.228 | Business |
| `kw_outdoor` | keyword | Recreation | 216 | 8234 | 0.0148 | 0.251 | Recreation |
| `tld_cc_pl` | tld | Business | 7 | 8206 | 0.0148 | 0.484 | Business |
| `tld_cc_cz_sk` | tld | Business | 2 | 7918 | 0.0142 | 0.282 | Business |
| `kw_art_visual` | keyword | Arts | 126 | 7887 | 0.0142 | 0.307 | Arts |
| `tld_cc_au_nz` | tld | Business | 16 | 7471 | 0.0134 | 0.260 | Business |
| `kw_home_realestate` | keyword | Home | 326 | 6840 | 0.0123 | 0.050 | Business |
| `kw_home_cooking` | keyword | Home | 368 | 6702 | 0.0121 | 0.061 | Business |
| `kw_home_family` | keyword | Home | 454 | 6520 | 0.0117 | 0.040 | Society |
| `kw_business_core` | keyword | Business | 124 | 6455 | 0.0116 | 0.572 | Business |
| `tld_cc_balkan` | tld | Society | 19 | 6433 | 0.0116 | 0.140 | Business |
| `kw_home_pets` | keyword | Home | 328 | 6384 | 0.0115 | 0.010 | Recreation |
| `kw_web_internet` | keyword | Computers | 168 | 6057 | 0.0109 | 0.312 | Computers |
| `tld_cc_us_ca` | tld | Business | 2 | 5963 | 0.0107 | 0.197 | Society |
| `kw_home_improve` | keyword | Home | 355 | 5757 | 0.0104 | 0.023 | Business |
| `kw_health_core` | keyword | Health | 269 | 5687 | 0.0102 | 0.735 | Health |
| `kw_music` | keyword | Arts | 118 | 5529 | 0.0099 | 0.464 | Arts |
| `kw_soc_religion` | keyword | Society | 216 | 4552 | 0.0082 | 0.690 | Society |
| `kw_health_body` | keyword | Health | 378 | 4498 | 0.0081 | 0.595 | Health |
| `tld_edu` | tld | Reference | 75 | 4197 | 0.0075 | 0.695 | Reference |
| `kw_news_brands` | keyword | News | 211 | 4027 | 0.0072 | 0.046 | Business |

读法：

- 精确率高的谓词：`kw_health_core` 0.74、`tld_edu` 0.70、`kw_soc_religion` 0.69、`tld_cc_east_asia` 0.62、`kw_health_body` 0.60、`kw_business_core` 0.57、`tld_cc_it` 0.52 —— 它们的期望类本身先验较高或语义边界清晰。
- 精确率低的谓词集中在 Home / News / Games / 小类：`kw_home_pets` 0.01、`kw_home_improve` 0.02、`kw_home_family` 0.04、`kw_news_brands` 0.05、`kw_game_guides` 0.04。原因是这些类的先验只有 1–1.5%，而相关词（`tier`、`haus`、`post`、`times`）在 Business / Recreation 里更常见；126 个谓词里 48 个的「实际最多类」不是期望类。
- 这正是 Phase 1 的教训在起作用：**谓词的期望类是先验，不是证据**；期望类错配的谓词会被模型学成别的类的特征，但它们不再是「语义标签」而是噪声列。

---

## 2. 实验

### 2.1 模型

| 模型 | 定义 |
|---|---|
| `B_maj` | 多数类（Business） |
| `sem_rule` | 零训练规则投票：每个命中的谓词给期望类投一票（按类内谓词数归一），平票用类先验 |
| `sem_lr` / `sem_xgb` | 只用语义谓词矩阵（126 列）的 LR / XGB |
| `B_tfidf` | char_wb 2–5 gram TF-IDF（min_df=3，sublinear）+ LR（C=1.0）—— **临时强线性基线** |
| `B_tfidf+sem` | 同一 TF-IDF 矩阵 ⊕ 语义谓词 → LR |
| `B_xgb_svd` | char TF-IDF 的 SVD(64) + 结构块 → XGB |
| `B_xgb_svd+sem` | SVD(64) + 结构块 + 语义谓词 → XGB |

XGB：200 棵树、depth 6、lr 0.1、multi:softprob。LR 在 48.5 万维稀疏矩阵上用 lbfgs（tol 1e-3，≤100 轮），**不是完全收敛的强基线**（见 §5）。

### 2.2 v1 结果（val）

| 模型 | val accuracy | val macro-F1 |
|---|---:|---:|
| `B_maj` | 0.3059 | 0.0335 |
| `sem_rule` | 0.3553 | 0.1956 |
| `sem_lr` | 0.3965 | 0.2060 |
| `sem_xgb` | 0.4039 | 0.2186 |
| `B_tfidf` | 0.5150 | 0.3703 |
| `B_tfidf+sem` | 0.5024 | 0.3574 |
| `B_xgb_svd` | 0.4051 | 0.2027 |
| `B_xgb_svd+sem` | 0.4337 | 0.2633 |

### 2.3 增量（配对 bootstrap，B=2000）

| 比较 | Δaccuracy [95% CI] | MDE80 | Δmacro-F1 [95% CI] | MDE80 |
|---|---|---:|---|---:|
| `sem_rule - B_maj` | +0.0494 [+0.0474, +0.0514] | 0.0028 | +0.1621 [+0.1592, +0.1650] | 0.0042 |
| `sem_xgb - B_tfidf` | -0.1110 [-0.1134, -0.1087] | 0.0033 | -0.1517 [-0.1560, -0.1478] | 0.0058 |
| `B_tfidf+sem - B_tfidf` | -0.0126 [-0.0141, -0.0110] | 0.0022 | -0.0129 [-0.0161, -0.0099] | 0.0045 |
| `B_xgb_svd+sem - B_xgb_svd` | +0.0286 [+0.0270, +0.0301] | 0.0022 | +0.0606 [+0.0572, +0.0638] | 0.0047 |

### 2.4 逐类 F1（val）

| 类别 | train 先验 | `B_maj` | `sem_rule` | `sem_lr` | `sem_xgb` | `B_tfidf` | `B_tfidf+sem` | `B_xgb_svd` | `B_xgb_svd+sem` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arts | 0.087 | 0.000 | 0.212 | 0.195 | 0.211 | 0.401 | 0.381 | 0.133 | 0.227 |
| Business | 0.304 | 0.468 | 0.499 | 0.526 | 0.529 | 0.618 | 0.610 | 0.540 | 0.549 |
| Computers | 0.060 | 0.000 | 0.166 | 0.162 | 0.168 | 0.360 | 0.326 | 0.116 | 0.223 |
| Games | 0.015 | 0.000 | 0.243 | 0.260 | 0.265 | 0.284 | 0.317 | 0.090 | 0.283 |
| Health | 0.062 | 0.000 | 0.282 | 0.273 | 0.290 | 0.502 | 0.480 | 0.246 | 0.334 |
| Home | 0.014 | 0.000 | 0.059 | 0.004 | 0.030 | 0.148 | 0.143 | 0.027 | 0.057 |
| Kids and Teens | 0.006 | 0.000 | 0.092 | 0.060 | 0.063 | 0.056 | 0.126 | 0.054 | 0.099 |
| News | 0.011 | 0.000 | 0.094 | 0.065 | 0.093 | 0.219 | 0.155 | 0.067 | 0.113 |
| Recreation | 0.083 | 0.000 | 0.123 | 0.192 | 0.196 | 0.447 | 0.423 | 0.194 | 0.266 |
| Reference | 0.029 | 0.000 | 0.286 | 0.372 | 0.384 | 0.480 | 0.463 | 0.426 | 0.458 |
| Science | 0.037 | 0.000 | 0.081 | 0.047 | 0.072 | 0.223 | 0.177 | 0.056 | 0.092 |
| Shopping | 0.083 | 0.000 | 0.065 | 0.080 | 0.088 | 0.320 | 0.321 | 0.162 | 0.165 |
| Society | 0.138 | 0.000 | 0.388 | 0.423 | 0.437 | 0.569 | 0.554 | 0.446 | 0.480 |
| Sports | 0.071 | 0.000 | 0.150 | 0.226 | 0.236 | 0.557 | 0.527 | 0.282 | 0.341 |

### 2.5 误差分析（`sem_xgb`）

最弱的 5 类与最大的混淆对：

| 最弱类（`sem_xgb`） | val F1 | train 先验 |
|---|---:|---:|
| Home | 0.030 | 0.0142 |
| Kids and Teens | 0.063 | 0.0062 |
| Science | 0.072 | 0.0367 |
| Shopping | 0.088 | 0.0826 |
| News | 0.093 | 0.0105 |

| 真实类 | 被判为 | 行数 |
|---|---|---:|
| Society | Business | 11808 |
| Shopping | Business | 10821 |
| Arts | Business | 10090 |
| Recreation | Business | 9505 |
| Sports | Business | 8062 |
| Computers | Business | 7648 |
| Health | Business | 5996 |
| Science | Business | 4197 |

Home 0.03、Kids 0.06、Science 0.07、Shopping 0.09、News 0.09（`sem_xgb` 的逐类 F1）；最大的混淆对全是「真类 → Business」（Business 占 30%，没有命中任何谓词的行被默认判成多数类）。macro-F1 对小类等权，所以小类是 macro-F1 的主要缺口；线性基线在这些类上同样弱（Kids 0.06、Home 0.15、News 0.22、Science 0.22），说明小类难是任务本身的特点，不只是谓词缺口。

---

## 3. 生长轮 v1.1（RSI 小循环）

### 3.1 decision log

| 决策 | 对象 | 原因 | 结果 |
|---|---|---|---|
| retire | 19 个谓词（`kw_home_pets`、`kw_home_improve`、`kw_home_family`、`kw_home_realestate`、`kw_home_cooking`、`kw_news_brands`、`kw_news_weather_traffic`、`kw_game_guides`、`kw_ref_history_genealogy`、`kw_ref_maps_time`、`kw_kids_school`、`kw_sci_tech_eng`、`kw_sci_physics_chem`、`kw_shop_brands`、`kw_news_paper`、`kw_sci_bio`、`kw_soc_community_local`、`kw_sci_astro`、`kw_attractions`） | train 上期望类精确率 < 0.06 且命中 ≥ 300（或覆盖极低） | 体系从 126 → 115 个谓词 |
| add | `kw2_news_local_formats`（News） | 地方报纸大量以 `…times / …herald / …news / …tribune / …gazette` 结尾或以 `radio / tv / press / redakcja` 开头 | train 命中 4,122，精确率 0.254（News 先验 0.011） |
| add | `kw2_game_chess`（Games） | `schach / chess / schaak / ajedrez …` 及其俱乐部、联赛词 | 命中 657，精确率 0.823 |
| add | `kw2_game_quests_sims`（Games） | 游戏名、类型词、攻略站（`quest / siedler / fsx / wow / warcraft / travian / guide / cheats …`） | 命中 3,359，精确率 0.267 |
| add | `kw2_home_recipes`（Home） | 旧 `kw_home_cooking` 混入了餐厅 / 食品词；窄化到食谱、烘焙、厨房 | 命中 841，精确率 0.358 |
| add | `kw2_home_garden`（Home） | 园艺、植物、花园设计 | 命中 1,957，精确率 0.210（实际最多类 Business） |
| add | `kw2_home_parenting`（Home） | 育儿、母婴、家政 | 命中 1,669，精确率 0.078（实际最多类 Health） |
| add | `kw2_kids_scouts_youth`（Kids） | 童军、青少年中心、营地、才艺班 | 命中 3,018，精确率 0.117（实际最多类 Recreation） |
| add | `kw2_soc_civic_local`（Society） | 社团、教会、公益组织 | 命中 1,148，精确率 0.275 |
| 规则变更 | 允许「格式词」后缀匹配（news / times / herald / spiele / games / schach …） | `portlincolntimes`、`bambusspiele` 这类「地名 / 前缀 + 格式词」在 v1 被复合规则漏掉 | 只对白名单词干生效 |
| reject | 给 Home / Kids 再加一轮更细的词表 | 本轮时间盒到点；且 Home / Kids 先验 1.4% / 0.6%，继续加词的边际收益低 | 留到下一轮 |

v1.1 谓词（新增的 8 个）：

| 谓词 | 类型 | 期望类 | 词条数 | train 命中 | 覆盖率 | 精确率（期望类） | 实际最多类 |
|---|---|---|---:|---:|---:|---:|---|
| `kw2_news_local_formats` | keyword | News | 96 | 4122 | 0.0074 | 0.254 | News |
| `kw2_game_quests_sims` | keyword | Games | 115 | 3359 | 0.0060 | 0.267 | Games |
| `kw2_kids_scouts_youth` | keyword | Kids and Teens | 156 | 3018 | 0.0054 | 0.117 | Recreation |
| `kw2_home_garden` | keyword | Home | 142 | 1957 | 0.0035 | 0.210 | Business |
| `kw2_home_parenting` | keyword | Home | 218 | 1669 | 0.0030 | 0.078 | Health |
| `kw2_soc_civic_local` | keyword | Society | 139 | 1148 | 0.0021 | 0.275 | Society |
| `kw2_home_recipes` | keyword | Home | 106 | 841 | 0.0015 | 0.358 | Home |
| `kw2_game_chess` | keyword | Games | 68 | 657 | 0.0012 | 0.823 | Games |

### 3.2 v1.1 结果（val）

| 模型 | val accuracy | val macro-F1 |
|---|---:|---:|
| `B_maj` | 0.3059 | 0.0335 |
| `sem_rule` | 0.3716 | 0.2158 |
| `sem_lr` | 0.3945 | 0.2225 |
| `sem_xgb` | 0.4008 | 0.2296 |
| `B_tfidf` | 0.5150 | 0.3703 |
| `B_tfidf+sem` | 0.5019 | 0.3643 |
| `B_xgb_svd` | 0.4051 | 0.2027 |
| `B_xgb_svd+sem` | 0.4314 | 0.2743 |

### 3.3 v1.1 增量

| 比较 | Δaccuracy [95% CI] | MDE80 | Δmacro-F1 [95% CI] | MDE80 |
|---|---|---:|---|---:|
| `sem_rule - B_maj` | +0.0658 [+0.0639, +0.0677] | 0.0027 | +0.1823 [+0.1791, +0.1857] | 0.0046 |
| `sem_xgb - B_tfidf` | -0.1141 [-0.1165, -0.1118] | 0.0033 | -0.1407 [-0.1446, -0.1369] | 0.0054 |
| `B_tfidf+sem - B_tfidf` | -0.0131 [-0.0146, -0.0115] | 0.0022 | -0.0060 [-0.0092, -0.0028] | 0.0046 |
| `B_xgb_svd+sem - B_xgb_svd` | +0.0264 [+0.0248, +0.0278] | 0.0021 | +0.0716 [+0.0681, +0.0751] | 0.0050 |

### 3.4 v1.1 逐类 F1

| 类别 | train 先验 | `B_maj` | `sem_rule` | `sem_lr` | `sem_xgb` | `B_tfidf` | `B_tfidf+sem` | `B_xgb_svd` | `B_xgb_svd+sem` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arts | 0.087 | 0.000 | 0.204 | 0.192 | 0.207 | 0.401 | 0.380 | 0.133 | 0.226 |
| Business | 0.304 | 0.468 | 0.508 | 0.525 | 0.527 | 0.618 | 0.607 | 0.540 | 0.548 |
| Computers | 0.060 | 0.000 | 0.166 | 0.159 | 0.163 | 0.360 | 0.320 | 0.116 | 0.216 |
| Games | 0.015 | 0.000 | 0.306 | 0.334 | 0.334 | 0.284 | 0.346 | 0.090 | 0.336 |
| Health | 0.062 | 0.000 | 0.271 | 0.264 | 0.282 | 0.502 | 0.478 | 0.246 | 0.329 |
| Home | 0.014 | 0.000 | 0.146 | 0.098 | 0.110 | 0.148 | 0.147 | 0.027 | 0.128 |
| Kids and Teens | 0.006 | 0.000 | 0.103 | 0.072 | 0.078 | 0.056 | 0.151 | 0.054 | 0.096 |
| News | 0.011 | 0.000 | 0.201 | 0.204 | 0.197 | 0.219 | 0.222 | 0.067 | 0.219 |
| Recreation | 0.083 | 0.000 | 0.137 | 0.153 | 0.151 | 0.447 | 0.418 | 0.194 | 0.236 |
| Reference | 0.029 | 0.000 | 0.304 | 0.361 | 0.377 | 0.480 | 0.469 | 0.426 | 0.453 |
| Science | 0.037 | 0.000 | 0.053 | 0.038 | 0.048 | 0.223 | 0.172 | 0.056 | 0.080 |
| Shopping | 0.083 | 0.000 | 0.072 | 0.074 | 0.087 | 0.320 | 0.308 | 0.162 | 0.163 |
| Society | 0.138 | 0.000 | 0.396 | 0.417 | 0.429 | 0.569 | 0.557 | 0.446 | 0.475 |
| Sports | 0.071 | 0.000 | 0.153 | 0.224 | 0.224 | 0.557 | 0.525 | 0.282 | 0.338 |

---

## 4. 结论与下一步

**问题 1：语义谓词单独能否接近强线性基线？** 不能。`sem_xgb` 的 macro-F1 0.2186（v1.1 0.2296）对 `B_tfidf` 的 0.3703，Δ -0.1517 [-0.1560, -0.1478]（v1.1 -0.1407 [-0.1446, -0.1369]）。语义谓词把多数类的 0.03 提到 0.20–0.22，但离 0.3+ 的词法基线差一个量级——126（115）个二值谓词能表达的信息远少于 48 万维 char n-gram。

**问题 2：在经典特征上 + 语义特征是否有正增量？** 分两种基线：

- 对**强线性基线**（char TF-IDF + LR）：**没有**，是显著负增量（v1 Δmacro-F1 -0.0129 [-0.0161, -0.0099]；v1.1 -0.0060 [-0.0092, -0.0028]）。拼接一个弱而稀疏的块稀释了 48 万维 n-gram 特征——与 Phase 1 的 A3 同一机制。负 Δ 可能部分来自优化（两边 LR 都撞到 100 轮上限，组合模型特征更多、更欠收敛），需要用收敛的基线复核。
- 对**弱 XGB 基线**（SVD 64 + 结构）：**有**，Δmacro-F1 +0.0606 [+0.0572, +0.0638]（v1）/ +0.0716 [+0.0681, +0.0751]（v1.1），CI 不含 0；但 `B_xgb_svd+sem` 的绝对水平（0.26–0.27）仍低于线性基线（0.37）。

所以准确的说法是：**语义谓词在弱基线上有真实增量，但还不足以在强经典基线之上产生增量**。本轮不足以支撑任何「跑通」宣称：(a) 基线是临时的（LR 未完全收敛、C2 的最强经典基线未发布）；(b) v1.1 是看过 train 误差后设计的，且在同一 val 上评估，乐观；(c) 还没有做「同预算词法对照」，无法排除「语义谓词 = 额外词法特征」。

**下一步（按优先级）**

1. 等 C2 的 `CURLIE_BASELINES.md`（最强经典基线）与 C1 的 `annex_curlie.md`（切分 / 指标 / 种子），用同一 harness 重跑 v1 / v1.1，替换临时基线。
2. 补 **同预算词法对照**：按与残差的互信息取 top-N 词 / n-gram（N = 谓词列数）作特征，与语义块比 Δ；这是判断「语义是否只是词法冗余」的唯一硬门。
3. 按 `ARCHITECTURE_V2` §3.1 / §3.2 改接口：**残差阶段**（`base_margin` = 基线折内 OOF logit，XGB 只拟合语义列）与 **dark-matter 挖掘**（教师 − 语义学生的切片，而不是看单类 F1 拍词表）。
4. 谓词形式升级：L4 embedding 簇命名（域名短、词法稀疏时，簇能覆盖词表没写的语义）、L5 LLM 判定蒸馏（对抽样域名按封闭属性表打标 → 本地小分类器作 matcher）。这比继续手写词表更有希望覆盖 0.6%–1.5% 的小类。
5. 确认集纪律：test 保持未读；v1.1 及之后的谓词都带 `provenance=growth`，在报告里与 `a_priori` 分开统计。

---

## 5. 诚实边界

1. **test 未读**；train 拟合、val 评估。v1.1 的谓词是看过 **train** 误差后设计的（不是 val），但仍在同一个 val 上评估，数字偏乐观；没有独立的确认集。
2. **基线是临时的**：char TF-IDF + LR（lbfgs，tol 1e-3，≤100 轮，未完全收敛），XGB 基线用的是 SVD(64) 而不是稀疏 TF-IDF；C2 的正式基线发布后必须重跑。
3. **没有同预算词法对照**，也没有 shuffled-placebo（标签置换）对照；因此「语义谓词 ≈ 词法冗余」这一替代解释**未被排除**。
4. 谓词的「期望类」是书写时的先验；train 上 48/126（v1）与 32/115（v1.1）的谓词实际最多类 ≠ 期望类。规则投票按期望类投票，所以它是一个有偏的零训练基线。
5. 词表由 LLM / agent 知识书写，覆盖不完整（多语种长尾）；v1 的 0.6% 行零命中，v1.1 为 0.7%。
6. 本轮没有做按实体（注册人 / 站点）分组的检查；Curlie 的 train / val / test 域名不重叠（C2 实测），但同一注册人的多个域名可能跨折。
