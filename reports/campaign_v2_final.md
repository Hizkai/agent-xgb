# Campaign V2 最终报告 — PROTOCOL_V2.2 read3 终值与 L 级裁决

> 生成：2026-12-20 · 协议链：`PROTOCOL_V2`（`9b35e0a`）→ `PROTOCOL_V2.1`（`acbcf83`）→ `PROTOCOL_V2.2`（`31c17b5`）· `metrics_version: v1`
> 冻结候选：`results/campaign_v2_candidate_freeze.json`（`status=frozen`，协调者 A5 签署 `2026-12-20T04:23:44Z`，candidate_hash `44b4dbdb976b05328408b7dda4157166b430593bc752007f8a437d88f710b3f8`）
> read3：`results/campaign/read3_final_confirm.json`（B=5000，seeds {42,43,44}，aggregate only）· 账本：`results/campaign_v2_read_ledger.jsonl`（3 条，3/3）
> 数据指纹：train `9f4263d4573fd54d` / test `831ee5c5eeff974f` / oot `c6e2ce2256b4a6e1`
> **⚠️ 恢复披露（必读，详见 §1.3 与 §7.3）**：read3 evaluator 在账本写入 `read_index=3` 后因 `_u3_track` 的 pandas 列名重叠 bug 中断（T2 已在内存算完但未落盘）；经协调者授权，用**同一冻结候选 / 同一脚本 + 仅 harness bugfix**（commit `d91061c`，diff `results/campaign/read3_bugfix.diff`）以 `--resume-read3` 续跑完成，不新增账本条目。**oot flag 在 read3 中被访问了两次（初始失败 evaluator 一遍 + resume 续跑一遍，均属同一 read3 确认，非新的预算读取）**；无任何基于结果对模型/特征/指标/判据的修改；账本仍为 3 条。
> 另如实披露：冻结签署（04:23:44Z）到 read3 账本读取（04:44:10Z）间隔 **20 分 26 秒 < 预注册 ≥60 分钟**（wall-clock 约束），候选哈希未变；见 §1.3。

---

## 0. 执行摘要与 L 级裁决表

### 0.1 L 级裁决表（对 owner 的一页答案）

| 级别 | 内容 | 裁决 | 依据（read3 终值） |
|---|---|---|---|
| **L1** | T2（train+test 拟合 → oot，已知用户跨时间）显著优于最强基线 | **不可达（结构性天花板）** | 最强基线 B2c-tuned T2 ROC-AUC **0.9939**；headroom **0.0061** < 全部候选实测 MDE80（**0.0173–0.0387**）→ V2.1 §3.2 退化条款成立，S1 数学不可达；候选 Δ 均为负（struct −0.0618 / all_base −0.0041 / all_base+hist −0.0022 / probe −0.0610） |
| **L2** | RSI / 语义生长机制有显著贡献 | **不可宣称** | S5 对冻结候选 vacuous（struct 无语义组）；发现侧 sem_ U Δ −0.0178 [−0.0457,+0.0095]（3 seed 全负、与 placebo 不可区分）；T2 探针 struct+sem_ 相对 struct 点差 +0.0008（无实质提升，且对基线 −0.0610） |
| **L3-confirmatory** | 新用户泛化确认级宣称 | **结构性不可达** | 本数据无 pristine 新用户确认集；U 已被 Round1 用于 15 选 1 等发现 |
| **L3d（发现级）** | 发现级新用户泛化（U1–U6 全过） | **未通过 → 分支 B（no-claim）** | U1 FAIL（struct−B0 Δ +0.0484 [0.0135,0.0886] < MDE80 0.0530）；U2 PASS（struct−B2c-tuned +0.0871 [0.0292,0.1450] ≥ MDE80 0.0831）；U3 PASS（两对照 3/3 seeds 同正）；U4 PASS（AP/R@5% CI 下界均 >0）；U5 PASS（struct 合规）；U6 FAIL/exploratory（程序级 outer Δ vs B0 +0.0177 [−0.0335,+0.0717]，CI 含 0；且 Round-1 管线 exploratory） |

**一句话总结**：按预注册 PROTOCOL_V2.2，**campaign 最终无 L 级宣称**；正向知识是描述性的——48 维结构/行为 `struct` 在合成基准 CERT_R52 的 U 轨（未见用户）把 OOF AUC 从 v1 的 ~0.55 提到 **0.6541**（3-seed 0.6392），但仍未跨过对 U 最强基线 B0 的 MDE 门槛（Δ 0.0484 < 0.0530）；T2 已知用户跨时间已被简单 host 词袋/基线基本解决（B2c-tuned 0.9939，接近 B_persist=1.0），语义/行为稀疏块在未见用户上无增量，且全部结论限定于合成 benchmark、不可外推到真实组织。

### 0.2 L1 最终措辞（V2.2 §2.3 模板，B=5000 read3 数字）

> **L1（T2 主轨）：不可达（结构性天花板）。** 预注册最强基线 B2c-tuned 在 T2（train+test 拟合 → oot，已知用户跨时间）达 ROC-AUC **0.9939**（read3 B=5000 终值，point 0.9939、AP 0.9266），接近本合成基准的结构上限 B_persist = 1.0；headroom 1−AUC_base = **0.0061** 低于全部注册候选的实测 MDE80（**0.0173–0.0387**），依 PROTOCOL_V2.1 §3.2 退化条款，S1 数学不可达。注册候选 T2 点估计均低于最强基线（struct 0.9321 / all_base 0.9898 / all_base+hist 0.9916；Δ −0.0618 / −0.0041 / −0.0022，CI 均不含正侧）。**campaign 不宣称 L1。** T2 的 cohort 识别任务在扩窗拟合下已被 host 词袋基本解决；本数据的科学开放问题在新用户泛化（U 轨），其裁决见 §4。

### 0.3 L3 最终措辞（V2.2 §3.4 **分支 B：no-claim**，read3 U1–U6 实测）

> **campaign 最终无 L 级宣称**：L1 结构性不可达（§2）；L2 机制证据为负（§4/§6）；**L3 双对照判据未满足**（U1 对 U 最强基线 B0：seed42 整簇配对 ΔAUC +0.0484 [95% CI +0.0135, +0.0886]，CI 下界 >0 但 **Δ 0.0484 < 实测 MDE80 0.0530** → U1 不过；U2 对 B2c-tuned：ΔAUC +0.0871 [+0.0292,+0.1450] ≥ MDE80 0.0831 → 过；U3/U4/U5 过；U6 嵌套选择复现程序级 outer AUC 0.6235，对 B0 Δ +0.0177 [−0.0335,+0.0717]，CI 含 0，且 Round-1 管线标 exploratory）。U 轨数字（struct 0.6541 [0.5976, 0.7073]，对 B2c-tuned Δ +0.0871 [+0.0292,+0.1450]，对 B0 Δ +0.0484 [+0.0135,+0.0886]）只能作为 **suggestive / descriptive** 报告：struct 经 U 上多特征集选择产生（winner's curse），U 是发现通道，本数据不存在 pristine 新用户确认集；嵌套选择复现程序级增量 +0.0177 [−0.0335,+0.0717]（CI 含 0 → 按 §3.3 只能再降格为 suggestive）。正向知识（描述性）：48 维结构/行为块把未见用户 OOF 从 v1 的 ~0.55 提到 ~0.65（D3 同协议 0.6493 vs B0 0.5431，绝对差 +0.106，未配对、选择乐观）；语义/行为稀疏块无泛化增量且与 placebo 不可区分。

### 0.4 正向知识清单（descriptive only）

1. **结构/行为块 `struct`（48 维，无拟合统计量）在 U 上 0.6541（3-seed 0.6392±0.0296），D3 0.6493**；单特征弱（train 单变量最高 `st_day_burst_ratio` 0.625 / `st_max_gap_s` 0.597 / `st_night_frac` 0.577），但组合有扩散性行为信号（burst/节律/间隔分布/主机集中度）。
2. **host/path 大词袋在 U 上不泛化**：host_only 0.5758、path_only 0.4982、struct+path 相对 struct −0.0635（CI 下界 <0）；`all_base`/`all_base+hist` 的 U 读数 0.6004/0.5935（exploratory；fold-local 预演 0.6202/0.6141 仍低于 struct）。
3. **T2 上 host 词袋/历史/身份特征极强**：B2c-tuned 0.9939、B2b 0.9928、B2ch 0.9929；all_base 0.9898、all_base+hist 0.9916；struct 0.9321；B0 0.8140。说明 T2 高分主要来自已知用户识别与标签跨窗持续，不是新用户泛化。
4. **语义/行为稀疏块无泛化增量**：C2 beh_/eda_、C3 sem_、Round3 C3 gate/blend 在 U 上 Δ ≤ +0.005 且 CI 含 0 / 低于 MDE；D1 上门控增益是循环的（场景页只覆盖后窗已知正例）。
5. **方法资产**：预注册协议链、用户分组 CV、用户整簇 bootstrap、MDE/功效边界、嵌套选择复现、选择偏差审计、数据合成性审计均内部可复现（外部效度未建立）。

---

## 1. 协议链、时序、账本与恢复披露

### 1.1 预注册协议链（时间戳/commit）

| 文档 | commit | 生效时间（文件/git） | 关键内容 |
|---|---|---|---|
| `docs/metrics.md` v1 | (W1) | — | 指标定义/阈值/种子冻结；`metrics_version: "v1"` 原样继承 |
| `docs/campaign/PROTOCOL_V2.md` | `9b35e0a` | 2026-12-20 10:32 | resplit：T2 主轨、U 副轨、D1–D3 发现、账本预算 3 |
| `docs/campaign/PROTOCOL_V2.1.md` | `acbcf83` | 2026-12-20 11:15 | 基线/候选划分、ceiling 条款（0.97/ρ_err≥0.20）、read2 基线冻结、整簇 bootstrap |
| `docs/campaign/PROTOCOL_V2.2.md` | `31c17b5` | 2026-12-20 12:12 | read2 后裁决：L1 天花板确认、L3 按 U 轨双对照、L3d 发现级、S5 裁决、read3 §5 清单 |
| 冻结文件签署（A5） | `60559a8` | 2026-12-20T04:23:44Z | `results/campaign_v2_candidate_freeze.json` status=frozen；candidate_hash `44b4dbdb…` |
| read3 harness bugfix | `d91061c` | 2026-12-20T04:53Z（本地 12:53） | 仅 `read3_final_confirm.py` 的 U3 join / probe seed refit / paired 摘要 + `--resume-read3`；diff `results/campaign/read3_bugfix.diff`；无特征/模型/指标/阈值改动 |

### 1.2 账本（`results/campaign_v2_read_ledger.jsonl`，3/3）

| read_index | ts（UTC） | track | candidate_hash | purpose |
|---:|---|---|---|---|
| 1 | 2026-12-20T02:48:29Z | T1+T2 | `model1_r1_struct` | Round1 MODEL_1 强基线里程碑（T1/T2，aggregate only） |
| 2 | 2026-12-20T03:47:06Z | T2+T1 | `e5cc076f…` | PROTOCOL_V2.1 read2 基线冻结 + 候选正式读数 |
| 3 | 2026-12-20T04:44:10Z | final | `44b4dbdb…`（冻结候选哈希） | PROTOCOL_V2.2 read3 最终确认（T2/T1/U-final/U6/U3/audit，B=5000） |

账本仍为 **3 条**；read3 续跑没有新增条目（resume 模式校验第 3 条即冻结候选的 final read3 后，复用该条目）。

### 1.3 ⚠️ read3 恢复披露（如实记录，影响可审计性）

- **第一次尝试**：`read3_final_confirm --execute --u6-seeds 42` 在 04:44:10Z 追加 read_index=3 后进入 evaluator：oot 特征构建、T2 全模型拟合与配对计算已完成（内存中），随后在 **U3 敏感性** 的 `_u3_track` 处抛 `ValueError: columns overlap but no suffix specified: Index(['n_events', 'n_unique_hosts', … 'host_revisit_frac'])`（本地时间 2026-12-20 12:50:41 +08:00，约 04:50:41Z）——根因 `b2c = B0_all.join(B1_all)` 重复 B0 列（B1_all 已含 B0 列）；evaluator 未返回、`results/campaign/read3_final_confirm.json` 未写出；pre-ledger 的 U-final/U6/audit/T1 结果同样未落盘。
- **授权与修复**：向协调者报告并获授权后，先以小 commit `d91061c` 提交**仅限 harness** 的修复（① `_u3_track` B2c join 改为 `B1_all.join(bag)`；② `struct+sem_` seed 43/44 refit 使用 `f_tt[PROBE]/f_oo[PROBE]`（此前误用 struct 特征）；③ U3 seed42 配对摘要取 `roc_auc` metric dict），diff 保存于 `results/campaign/read3_bugfix.diff`；**未改任何特征/模型/指标/阈值/冻结候选**。
- **唯一一次续跑**：`read3_final_confirm --resume-read3 --u6-seeds 42`（同一冻结候选 `44b4dbdb…`，校验账本第 3 条后复用，不再追加条目）于本地 12:54:45 启动，pre-ledger discovery 重算 + evaluator 于 05:14:23Z 启动、05:23:10Z 完成，写出 `results/campaign/read3_final_confirm.json`（runtime 1702.0s）。结果 JSON 的 `recovery` 字段记录了全部事实。
- **oot flag 访问事实**：read3 确认中对 oot flag 共访问 **两次**（初始失败 evaluator 一遍 + resume 续跑一遍），均属于同一次 read3 确认（同一账本条目 read_index=3，非新的预算读取，非基于结果重选/重调）。除该恢复访问外，无任何其他结果相关修改；账本保持 3/3。
- **冻结—读取间隔偏差**：冻结 A5 签署时间 `04:23:44Z` → read3 账本时间 `04:44:10Z` 间隔 **20 分 26 秒**，小于 V2.2 §5.1/§7 预注册的「≥60 分钟」；候选哈希与组件未变，属 wall-clock 约束偏差，如实记录于 §7.3/§8。
- **其他 harness 遗漏（如实记录）**：① T2 语义探针 `struct+sem_` 与 `struct` 的**单独配对 Δ** 未在 read3 脚本中计算（脚本只算了各模型对 B2c-tuned 的配对 Δ；点差 +0.0008 可报，但无配对 CI；不再读 oot）；② 审计 Q2 的 eval-only 配对 Δ 因 `_audit` 内部取值 key 错误被 try/except 捕获（`eval_only_paired_error: 'roc_auc'`），仅有点指标；Q2 的「训练评估双剔除」未实现；③ B3 参考实现为 270 列 tag 特征（未拼接 B0 22 列，与 V2 §5.1 的 292 列描述有差；B3 仅历史参照，不入最强基线竞选）。

### 1.4 无事后改判据声明

- `PROTOCOL_V2` / `V2.1` / `V2.2` / `metrics.md` 在 read3 开始后零修改；ceiling 分支 C 在 read2 前写死，read3 沿用；冻结候选/对照身份/宣称人 struct 均未变；所有阈值、种子、切分、指标定义未变。read3 仅修复 harness 实现 bug 并续跑。

---

## 2. 数据真实性与外部效度（DATA_AUTHENTICITY §6 六项披露全文纳入）

1. **数据来源**：公开 CMU/SEI CERT Insider Threat Test Dataset 本身是合成的（SEI 与 ExactData 合作生成；见 SEI 官方页面与 Glasser & Lindauer 2013）。r5.2 的 2000 用户 / 18 个月 / 99 恶意 / 5 场景框架与本数据一致；但本文件的 3 个 parquet 是**任务级 URL benchmark**，不是 r5.2 原始 `http.csv` 或原始多表日志。
2. **URL 是模板合成**：`http://host/Title/word/<ROT13 token><random digits>.<6 ext>`，100% http、无 query；6300 唯一路径、467 host；ROT13 后为 DMOZ 风格拼接词；用户共享同一 path 池；事件量呈离散档位（16055/1690/4901/27378… 与 user-day 95/10/29/162…）；周末事件仅 ~2%；这些都不是自然浏览分布。
3. **场景线索是植入的**：21 条特殊 path + 4 个 keylogger 厂商 host + after-hours 00–05 等；它们在 train 上高纯度高 lift（9/9、3/3、11/11、union 35/289），并被 label-permutation placebo 验证（p ≤ 0.001）；但覆盖有限（broad semantic union 54/99 = 54.5%；严格 union 35/99 = 35.4%），剩余 45 个正例在 URL 中无可见语义痕迹（Dropbox/场景 5 也无）。
4. **标签结构是 benchmark 构造**：用户跨窗 100% 重叠、正例嵌套 76 ⊆ 86 ⊆ 99、标签完全持续、缺席模式与标签强相关（train+test-only 22 人 10 正 = 45.5%）。T2 高分（0.93/0.99）与 B_persist=1.0 是「已知用户 cohort 识别」上限，不是泛化。
5. **语义/行为特征的外部效度**：语义块在 U 上 Δ −0.0178（C3）、行为/EDA 块在 U 上 Δ −0.0172/−0.0037（C2），D1/D3 也为中性或负；未见用户上无稳定语义增量。T2/已知用户上可能受益于用户记忆与场景页，但不能外推。
6. **结论边界**：所有数字的内部可复现性成立；外部效度未建立。若未来要在真实组织使用，必须在真实日志上重新做协议、特征与统计检验。

补充（读3后确认）：`struct` 的 U 0.6541/D3 0.6493 也高度依赖合成结构（事件量档位 + 植入 after-hours + 用户稳定性）；`struct` 在已知用户轨（D1 0.7033 / T2 0.9321）劣于 host 基线（B2c-tuned D1 0.8692 / T2 0.9939），泛化与识别不可互推。**所有结论仅在合成 benchmark 内成立。**

---

## 3. T2 终值（read3，B=5000，seeds {42,43,44}；fit train+test 3910 → oot 1888/76 正例）

### 3.1 全模型 T2 读数

| 模型 | 角色 | nf | seed42 AUC | seed43 AUC | seed44 AUC | seed42 AP | seed42 R@5% |
|---|---|---:|---:|---:|---:|---:|---:|
| B0 | 基线 | 22 | 0.8140 | 0.8331 | 0.8250 | 0.3497 | 0.355 |
| B1 | 基线 | 42 | 0.8658 | 0.8750 | 0.8711 | 0.4284 | 0.434 |
| B2b | 基线 | 222 | 0.9928 | 0.9919 | 0.9909 | 0.9040 | 0.868 |
| B2c | 基线 | 242 | 0.9886 | 0.9915 | 0.9924 | 0.8981 | 0.908 |
| B2ch | 基线 | 719 | 0.9929 | 0.9934 | 0.9934 | 0.8859 | 0.829 |
| **B2c-tuned ★** | **冻结最强基线** | 242 | **0.9939** | 0.9914 | 0.9931 | **0.9266** | 0.895 |
| B3 | 历史参照 | 270 | 0.8522 | 0.8352 | 0.8482 | 0.3176 | 0.421 |
| struct | 描述候选 / U 宣称人 | 48 | 0.9321 | 0.9295 | 0.9171 | 0.6728 | 0.618 |
| all_base ⚠exploratory | 描述候选 | 1464 | 0.9898 | 0.9881 | 0.9894 | 0.9641 | 0.947 |
| all_base+hist ⚠exploratory | 描述候选 | 1486 | 0.9916 | 0.9911 | 0.9869 | 0.9627 | 0.961 |
| struct+sem_ | 描述性机制探针 | 63 | 0.9329 | 0.9289 | 0.9252 | 0.6901 | 0.632 |

### 3.2 T2 配对 Δ（模型 − 冻结最强基线 B2c-tuned，seed42，B=5000，`evaluation` 同抽样共享实现）

| 模型 | ΔAUC [95% CI] | SEΔ | MDE80 | ρ_err = Δ/(1−AUC_base) |
|---|---|---:|---:|---:|
| B0 | −0.1798 [−0.2352, −0.1310] | 0.0267 | 0.0746 | 29.3 负向 |
| B1 | −0.1280 [−0.1714, −0.0883] | 0.0211 | 0.0591 | — |
| B2b | −0.0010 [−0.0031, +0.0009] | 0.0010 | 0.0029 | — |
| B2c | −0.0053 [−0.0150, +0.0003] | 0.0041 | 0.0116 | — |
| B2ch | −0.0009 [−0.0051, +0.0038] | 0.0023 | 0.0063 | — |
| B3 | −0.1417 [−0.1874, −0.1001] | 0.0220 | 0.0615 | — |
| struct | **−0.0618 [−0.0907, −0.0367]** | 0.0136 | 0.0382 | −10.06 |
| all_base | **−0.0041 [−0.0214, +0.0082]** | 0.0077 | 0.0214 | −0.66 |
| all_base+hist | **−0.0022 [−0.0157, +0.0082]** | 0.0062 | 0.0173 | −0.36 |
| struct+sem_ | **−0.0610 [−0.0891, −0.0357]** | 0.0138 | 0.0387 | −9.93 |

**关键 top-k 增量（seed42，候选/probe − B2c-tuned）**：

| 模型 | ΔAP | ΔR@1% | ΔR@2% | ΔR@5% | ΔR@100 |
|---|---:|---:|---:|---:|---:|
| struct | −0.2538 | 0.000 | −0.013 | −0.276 | −0.263 |
| all_base | +0.0376 | 0.000 | 0.000 | +0.053 | +0.053 |
| all_base+hist | +0.0362 | 0.000 | 0.000 | +0.066 | +0.066 |
| struct+sem_ | −0.2364 | 0.000 | 0.000 | −0.263 | −0.263 |

（struct 的 AP/R@5% 显著更差：ΔAP CI 下界 −0.351，ΔR@5% CI 下界 −0.388；all_base/all_base+hist 护栏通过：ΔAP CI 下界 −0.018/−0.021，ΔR@5% CI 下界 −0.027/−0.016。）

### 3.3 S1 结构性天花板复核（分支 C 沿用 read2 冻结）

- **AUC_base（B2c-tuned, seed42 read3）= 0.9939**；headroom = **0.0061**；分支 **C**（AUC_base ≥ 0.97，先于 read2 写死）。
- 候选实测 MDE80：all_base+hist 0.0173、all_base 0.0214、struct 0.0382、probe 0.0387 —— **全部 > headroom 0.0061**（`headroom_lt_mde80=true`）。
- 退化条款（V2.1 §3.2）：`1 − AUC_base < 实测 MDE80` ⇒ **S1 数学不可达**；ρ_err ≥ 0.20 路径同样不成立（候选 Δ 均为负，ρ_err 为负）。即使完美候选 AUC=1.0，Δ=0.0061 < MDE80。
- **S1 记录**：正式冻结候选 = B2c-tuned（与自身比较 Δ=0 平凡）；描述候选全部 preview pass=false；分支 C 冻结记录在 `results/campaign_v2_candidate_freeze.json`。
- **S2/S3/S4（描述性，不作门）**：S3 T2 护栏 struct/probe fail（AP/R@5% 显著劣于基线），all_base/all_base+hist pass；S4 三 model seeds：struct [−0.0618,−0.0619,−0.0760] 0/3 正、all_base [−0.0041,−0.0033,−0.0038] 0/3、all_base+hist [−0.0022,−0.0003,−0.0062] 0/3、probe [−0.0610,−0.0626,−0.0679] 0/3 — 全部 S4 fail。

### 3.4 T2 解读与强制披露

- **T2 = 已知用户跨时间 / cohort 识别**：oot 用户 100% ⊆ test ⊆ train，标签完全持续（1→0=0，0→1=0）；**B_persist = 1.000**（train flag 作分数即平凡上限，被禁止作特征）；**缺席结构**：oot 只评 76 个持续在场正例，另 23 个正例用户结构性缺席（不在 oot 行中，不可打分）。
- **B2b 饱和**：B2b（B0+Top-200 host 袋，固定超参）在 train+test 拟合下 T2 = 0.9928（B2c-tuned 0.9939，B2ch 0.9929）；T2 任务在扩窗拟合 + 标签持续下基本被 host 词袋解决。v1 的 0.922 → v2 的 0.99+ 差距主要来自 train+test 多了 86 个同用户正例行的记忆强化，不是行为信号。
- **探针 struct+sem_**：T2 seed42 0.9329 vs struct 0.9321（点差 +0.0008；seed 43/44：−0.0006 / +0.0081）；vs 基线 Δ −0.0610；**未单独计算 vs struct 的配对 CI（harness 遗漏，见 §1.3）**。场景语义对已知用户跨时间没有可辩护增量；不复活 L2。
- **所有 T2 读数** 只作描述/记录，不做候选选择（read2 后一次性披露纪律；read3 后零 oot 读取）。

---

## 4. U 终值与 L3 裁决（read3，B=5000，seeds {42,20261220,7}，5 折用户分组，整簇 bootstrap）

### 4.1 U-final 读数（除特别说明为 seed42 点估计；3-seed 均值 ± sd 来自同折）

| 模型 | seed42 AUC | seed42 AP | seed42 R@5% | seed42 整簇 CI（read2 同 OOF，B=2000） | 3-seed mean ± sd |
|---|---:|---:|---:|---|---:|
| B0（U 最强基线） | 0.6058 | 0.0841 | 0.124 | [0.5494, 0.6593] | 0.5940 ± 0.0239 |
| B1 | 0.5755 | 0.0817 | 0.108 | [0.5200, 0.6327] | 0.5773 ± 0.0262 |
| B2b | 0.5589 | 0.0587 | 0.081 | [0.5054, 0.6134] | 0.5688 ± 0.0147 |
| B2c | 0.5696 | 0.0606 | 0.054 | [0.5187, 0.6245] | 0.5725 ± 0.0105 |
| B2ch | 0.5656 | 0.0594 | 0.059 | [0.5129, 0.6197] | 0.5700 ± 0.0100 |
| B2c-tuned（冻结最强基线） | 0.5670 | 0.0596 | 0.059 | [0.5137, 0.6243] | 0.5737 ± 0.0127 |
| **struct（U/L3 宣称人）** | **0.6541** | **0.2346** | **0.211** | **[0.5976, 0.7073]** | **0.6392 ± 0.0296** |
| all_base ⚠exploratory | 0.6004 | 0.1433 | 0.216 | [0.5351, 0.6649] | 0.6054 ± 0.0076 |
| all_base+hist ⚠exploratory | 0.5935 | 0.1463 | 0.200 | [0.5284, 0.6608] | 0.6056 ± 0.0119 |

### 4.2 U 双对照 3-seed 整簇配对 Δ（`evaluation` 同抽样，B=5000；主读数 seed 42）

| 对照 | seed 42 ΔAUC [95% CI] | SEΔ | MDE80 | seed 20261220 | seed 7 | 3-seed 均值 / 最差 / 正方向 |
|---|---|---:|---:|---|---|---|
| **struct − B0** | **+0.0484 [+0.0135, +0.0886]** | 0.0189 | **0.0530** | +0.0386 [−0.0010,+0.0812] | +0.0486 [+0.0146,+0.0877] | +0.0452 / +0.0386 / 3/3 |
| **struct − B2c-tuned** | **+0.0871 [+0.0292, +0.1450]** | 0.0297 | **0.0831** | +0.0393 [−0.0186,+0.0979] | +0.0699 [+0.0103,+0.1301] | +0.0654 / +0.0393 / 3/3 |
| all_base − B0 | −0.0054 [−0.0688, +0.0580] | 0.0327 | 0.0915 | — | — | — |
| all_base − B2c-tuned | +0.0333 [−0.0139, +0.0825] | 0.0247 | 0.0691 | — | — | — |
| all_base+hist − B0 | −0.0122 [−0.0755, +0.0500] | 0.0318 | 0.0891 | — | — | — |
| all_base+hist − B2c-tuned | +0.0265 [−0.0202, +0.0751] | 0.0245 | 0.0687 | — | — | — |

**护栏（seed42，同批重采样）**：struct−B0 ΔAP +0.1506 CI [0.0945, …]、ΔR@5% +0.086 CI [0.040, …]；struct−B2c-tuned ΔAP +0.1750 CI [0.1138, …]、ΔR@5% +0.151 CI [0.094, …] → 两对照护栏 CI 下界均 >0（U4 过）。

### 4.3 U1–U6 逐门机械判定（V2.2 §3.3；宣称人固定 = struct）

| 门 | 阈值 | 实测（read3 B=5000） | 判定 |
|---|---|---|---|
| **U1** struct − B0（U 最强） | CI 下界 >0 且 Δ ≥ 实测 MDE80 | Δ **+0.0484** [+0.0135,+0.0886]；MDE80 **0.0530** → CI 下界 >0，但 **Δ < MDE80** | **FAIL** |
| **U2** struct − B2c-tuned（冻结最强） | 同 U1 | Δ **+0.0871** [+0.0292,+0.1450]；MDE80 **0.0831** → CI 下界 >0 且 Δ ≥ MDE80 | **PASS** |
| **U3** 多 seed 稳健（两对照） | ≥2/3 seeds Δ>0 且 3-seed 均值>0 | B0: [+0.0484,+0.0386,+0.0486], 3/3, 均值 +0.0452；B2c-tuned: [+0.0871,+0.0393,+0.0699], 3/3, 均值 +0.0654 | **PASS** |
| **U4** 护栏（两对照） | ΔAP CI 下界 ≥ −0.03；ΔR@5% CI 下界 ≥ −0.05 | 两对照 AP/R@5% CI 下界均 >0（见 §4.2） | **PASS** |
| **U5** 合规 | 宣称人 fold-local 全合规、无 exploratory 块 | struct 无词表/IDF/SVD 拟合，全合规 | **PASS** |
| **U6** 嵌套选择复现 | 程序级 outer Δ vs B0 CI 下界 >0 → 可标「程序级佐证」；CI 含 0 → L3d 需降格 suggestive | outer AUC **0.6235**；vs B0 Δ **+0.0177 [−0.0335,+0.0717]**（CI 含 0）；vs B2c-tuned +0.0564 [−0.0006,+0.1140]；且 Round-1 管线 **exploratory**（不作 U6 升级） | **FAIL / exploratory** |
| **L3d** | U1–U6 全过 | U1 不过、U6 不过 | **分支 B（no-claim）** |

**结论**：**L3d 未通过，分支 B**。按 V2.2 §3.4 只能给出 no-claim 措辞（见 §0.3）；U 数字为 suggestive/descriptive。

### 4.4 U6 嵌套选择复现（V2.2 §3.3；外层 U 5 折，默认仅 seed42；内层 SGKF(3, shuffle, seed42)；15 个冻结特征集）

- **设置**：特征集 = MODEL_1 §3.1 的 8 集 + §3.2 的 7 集（`struct`, `host_only`, `path_only`, `struct+host`, `struct+path`, `struct+host+path`, `all_base`, `all_base+hist`, `struct+ho_compact`, `struct+hist`, `struct+seed`, `struct+hist+seed`, `struct+ho_compact+pa_compact+hist`, `struct+ho_compact+pa_compact`, `struct+pa_compact`）。内层 3 折分组 CV 选 argmax（并列取列少）→ 外层全训练折重拟合 → 外层留出用户打分。使用 Round-1 train-fit 缓存管线（host/path 非折内）→ **`exploratory=true`，按 V2.2 不得用于 U6 升级，只作描述**。最小版执行外层 seed42（225 fits）。
- **结果**：程序级 outer OOF ROC-AUC **0.6235**（AP 0.2129，R@5% 0.200；n=3910/185 正例行/2000 用户/99 正例用户）。
- 每外层折选中集：fold0 `struct+hist`（inner AUC 0.6505）、fold1 `struct+hist`（0.6115）、fold2 `struct+hist`（0.7203）、fold3 `struct+seed`（0.5727）、fold4 `struct+path`（0.6480）→ 选中 `struct+hist` 3/5，`struct+seed` 1/5，`struct+path` 1/5（无一次选 `struct` 本体；selection 过程自身的乐观度使内层 argmax 偏向更大的集合）。
- 配对 Δ（seed42 外层折）：u6_program − B0 = **+0.0177 [−0.0335, +0.0717]**（SE 0.0269，MDE80 0.0754，p=0.496；CI 含 0）；u6_program − B2c-tuned = +0.0564 [−0.0006, +0.1140]（MDE80 0.0824）。
- **披露**：真实 Round-1 选择含 agent 自适应探索（compact 块是看首轮结果后设计），argmax-15 是近似；Round-1 管线对 host/path 非 fold-local，故仅描述，不满足 U6 升级条件。
- **含义**：程序级增量（+0.0177）小于 argmax 表观 struct−B0（+0.0484），符合 selection inflation 预期；CI 含 0 → 按 §3.3 若 L3d 其余门都过也只能降格 suggestive；本 campaign L3d 已因 U1 失败。

### 4.5 U3 敏感性（全池 5798 行 = train+test+oot 行进入 CV；只报不反馈）

| 模型 | seed42 AUC | seed 20261220 AUC | seed 7 AUC | seed42 AP | seed42 R@5% |
|---|---:|---:|---:|---:|---:|
| B0 | 0.6902 | 0.6723 | 0.6644 | 0.2224 | 0.268 |
| B2c-tuned | 0.6605 | 0.6444 | 0.6410 | 0.1989 | 0.253 |
| struct | **0.7210** | **0.7048** | **0.6960** | 0.3746 | 0.345 |

seed42 整簇配对 Δ（B=5000）：struct−B0 **+0.0307 [+0.0045, +0.0585]**（SE 0.0139，MDE80 0.0389）；struct−B2c-tuned **+0.0605 [+0.0168, +0.1061]**（SE 0.0222，MDE80 0.0622）。全池（含 oot 行）绝对 AUC 高于 U（0.7210 vs 0.6541，因每用户 3 窗重复测量 + oot 行特征），但相对对照方向与 U 一致；U3 只作敏感性、不反馈/不参与裁决。

### 4.6 按窗口分层与 user-mean 敏感性（seed42）

| 模型 | train 行 AUC | test 行 AUC | user-mean AUC |
|---|---:|---:|---:|
| struct | **0.6899** | **0.6119** | **0.7029** |
| B0 | 0.6128 | 0.5967 | 0.6343 |
| B2c-tuned | 0.5746 | 0.5593 | 0.5738 |

test 行（1 个月窗，86 正例行）系统性低于 train 行（窗长漂移，见 v1 §7.5）；user-mean（每用户 2 行均分 → 2000 用户/99 正例用户）与 v1 OOF 量纲可比：struct 0.7029 vs B0 0.6343 vs B2c-tuned 0.5738。

### 4.7 选择过程计数与 winner's curse（透明度）

- **冻结文件计数**（`results/campaign_v2_candidate_freeze.json`）：Round1 初始特征集 8 + compact 子集 8（唯一 15 个冻结集：§3.1 八 + §3.2 七）；Round1 XGB 网格 7 配置；线性 TF-IDF 2 变体 × 3 C；Round2 C2 `beh_`/`eda_` 4 配置（新增 3 块）；Round2 C3 `sem_` 10 配置（新增 9 变体）；Round3 C4 17 个新尝试（XGB 8、LR+ensemble 4?、trees 3、pruning 3；`adopted_candidates=[]`）；Round3 C2 高 D1/好 U 候选搜索（`struct+hist_full` 等）与 C3 gate/blend 混合 5 配置均未进最终候选。
- **winner's curse**：struct 是 Round1 在 U 上多特征集选择的 argmax；U 之后又被 Round2/3 反复使用；本数据无 pristine 新用户确认集 → L3-confirmatory 结构性不可达；嵌套选择复现（§4.4）程序级 outer Δ 对 B0 +0.0177 CI 含 0，正是选择膨胀的估计。
- **D1 不是 L3 门**：D1 是 T2 已知用户识别代理（且场景页只在 7–8 月命中 → D1 对场景页结构性失明）；struct 在 D1 0.7033 低于 B2c-tuned 0.8692，但 L3 判据定义在 U，V2.2 §3.1 明确 D1 不否决 L3。

---

## 5. 跨轨画像（D1 / D3 / U / T1 / T2）

| 模型 | D1 main (06-30) | D1 sens (04-30) | D3 (train 2 折 OOF) | U seed42 | U 3-seed mean | T1 seed42 | T2 seed42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.6349 | 0.6947 | 0.5431 | 0.6058 | 0.5940 | 0.6639 | 0.8140 |
| B1 | 0.6759 | 0.7526 | 0.5658 | 0.5755 | 0.5773 | 0.7017 | 0.8658 |
| B2c-tuned ★ | 0.8692 | 0.9742 | 0.5611 | 0.5670 | 0.5737 | 0.7471 | **0.9939** |
| B2ch | 0.9117 | 0.9687 | 0.5430 | 0.5656 | 0.5700 | 0.8257 | 0.9929 |
| B2b | 0.8587 | 0.9782 | 0.5500 | 0.5589 | 0.5688 | 0.7413 | 0.9928 |
| B3（参照） | — | — | 0.5435 | 0.4839 | 0.5016 | 0.6053 | 0.8522 |
| **struct** | 0.7033 | 0.7207 | **0.6493** | **0.6541** | **0.6392** | 0.6876 | 0.9321 |
| all_base ⚠ | 0.9726 | 0.9882 | 0.6338 | 0.6004 | 0.6054 | **0.8930** | 0.9898 |
| all_base+hist ⚠ | 0.9676 | 0.9873 | 0.6105 | 0.5935 | 0.6056 | 0.8846 | 0.9916 |
| struct+sem_ | — | — | — | — | — | 0.7071 | 0.9329 |

- **C4 D1 口径**（`round3_fill.py`）：all_base / all_base+hist 用**拟合半窗统计量**（host/path 词表/IDF/SVD 只用 1–6 月 / 1–4 月事件）+ **train+test path tokenizer 域**（6351 paths）重建；struct 用 `structural_features(events=half)`。维度 1460/1459（all_base）与 1482/1481（all_base+hist）。C2 的 D1 补齐（`CANDIDATE_SEARCH_2.md`，用 Round-1 train-fit 词表）为 all_base 0.9641 / all_base+hist 0.9726（main），与本节 fit-half 数字接近但口径不同，以本节 `round3_fill` 为准并同时披露两版差异。
- **泛化–识别权衡**：struct 在未见用户轨（U 0.6541 / D3 0.6493）优于全部基线（U 最强 B0 0.6058；D3 v1 B0 0.5431，绝对差 +0.106，未配对、选择乐观），但在已知用户轨（D1 0.7033 / T2 0.9321）明显劣于含 host 身份的基线（B2c-tuned D1 0.8692 / T2 0.9939；all_base D1 0.9726 / T2 0.9898）。这与 DATA_AUTHENTICITY 的合成结构一致：身份/host 特征帮助记住已知用户，结构性行为特征对未见用户更有泛化性。
- **D1 场景页盲区**（SEMANTICS_2 §3.5）：train 窗内 9 个泄密页用户全部在 7–8 月才命中（拟合窗 0 个）；D1 拟合窗无法学习场景页规则，D1 上 gate_scen_night 的 +0.0357/+0.0500 是循环的（标签同窗）。
- **T1（train→test）**：all_base 0.8930 / all_base+hist 0.8846 / struct+sem_ 0.7071 / struct 0.6876 / B2c-tuned 0.7471（paired seed42 vs baseline：all_base +0.1459 [+0.1081,+0.1855]、all_base+hist +0.1375 [+0.0980,+0.1774]、struct −0.0594 [−0.1208,+0.0008]、probe −0.0399 [−0.1057,+0.0238]）。T1 同样是已知用户跨时间（test 用户 ⊆ train），与 T2 结论一致：身份特征强、struct 弱。
- **fold-local 整改状态**：struct 天然合规；基线 B2b/B2c/B2ch fold-local（read2）；all_base/all_base+hist 的 U fold-local 预演（`round3_foldlocal.json`）为 all_base 0.6202±0.0154 / all_base+hist 0.6141±0.0092，仍低于 struct 0.6392，freeze 中保持 `exploratory_vocab_bias_per_v2.1_4.4` 标记（T1/T2 缓存管线未重建）；Round3/D1 新构造使用 train+test path 域。

---

## 6. 机制与语义章节

1. **S5 对冻结候选不可执行（vacuous）**：V2.2 §4.1 语义组 = C3 谓词块（`semantics_v2.json` / `sem_` 15 维）；注册候选 struct/all_base/all_base+hist 均不含该组（`pa_` 关键词与 `se_` 种子按协议排除在语义组外）。S5(a)/(b) 无对象 → 记录「不可执行（vacuous），原因：语义块未进任何候选」。
2. **发现侧机制证据为负**：
   - SEMANTICS_2：15 维 `sem_` 叠 struct 的 U seed42 ΔAUC **−0.0178 [−0.0457,+0.0095]**（3 seeds 全负，均值 −0.0148），与用户级置换 placebo −0.0194 不可区分；sem 单独 U 0.5816（3-seed 0.5827）低于 struct；D3 −0.0005；S5a 消融三组 CI 下界均 ≤0（去场景组 +0.0094 [−0.0001,+0.0190] 等）。
   - FEATURES_2（C2）：`struct+beh` U −0.0037 [−0.0281,+0.0200]、`struct+eda` −0.0172 [−0.0396,+0.0059]、`struct+beh+eda` −0.0020 [−0.0328,+0.0271]；D1 方向不一致。
   - SEMANTICS_3（C3 Round3）：`gate_scen_night` U +0.0016 [+0.0000,+0.0052]（3 seed 同号但 ≪ 0.02 门槛）、`blend_sem_w025` +0.0023 [−0.0092,+0.0142]；D1 门控 +0.0357/+0.0500 但循环（场景页只在后窗命中且标签同窗）；`struct` 漏掉的 54 个正例行中 31 带宽语义线索、23 无任何线索；100% 精确场景页 19/20 已在 struct 前 5%。
   - CANDIDATE_SEARCH_2（C2 Round3）：D1 高的 `struct+hist_full` 等两切点不同号、U 低于 struct、对 B0 A2 非劣不过；无干净候选。
   - C4 Round3：17 个新尝试（XGB 网格、LR+ensemble、ET/RF、嵌套剪枝）无一采纳；ensemble U +0.0116 但 D1 sens −0.0731；剪枝/树不一致。
3. **T2 语义探针 `struct+sem_`（V2.2 §4.3，描述性、非宣称人、非门）**：
   - T2 seed42 AUC **0.9329**（AP 0.6901、R@5% 0.632）vs struct 0.9321（AP 0.6728、R@5% 0.618）：**点差 +0.0008**；seed43 −0.0006、seed44 +0.0081；对 B2c-tuned ΔAUC **−0.0610 [−0.0891,−0.0357]**。
   - 场景语义对**已知用户跨时间**没有可辩护增量（与发现侧阴性一致）；不复活 L2；**vs struct 单独配对 CI 未计算（harness 遗漏，见 §1.3）**。
4. **DSH namer / RSI 边界**：W3 namer 5/5 弃权；Round2 C3 namer 2/2 弃权（远程访问 host 对 `ok` 但 U 中性）；Round3 C3 namer 富集前 5 个 host 弃权（与 W3 5/5、Round2 2/2 一致）。**RSI 本体不可建立**（无 L3、单任务、无跨时间/跨任务策略强化；v1 E5 边界继承）。
5. **机制总结**：本数据「有」植入的语义线索（不是纯随机），但线索集中在 21 条特殊 path + after-hours，只覆盖约一半正例；泛化到未见用户时无增量（且与 placebo 不可区分）；语义/行为稀疏块在 U 上无稳定增量。正向行为信号来自 struct 的弥散结构/时间特征（burst/节律/间隔/集中度），而非语义类目。

---

## 7. 审计与合规

### 7.1 审计三问（v1 E6 脚手架，read3 在 U seed42 OOF 上）

- **Q1 特征/用户命中集重叠（top-100 用户 Jaccard）**：struct|B0 **0.282**、struct|B2c-tuned **0.081**、B0|B2c-tuned **0.124**（低重叠 → 模型排序差异大）；top-100 中正例用户数：struct **31**、B0 14、B2c-tuned 7（共 99 正例用户）；top-100 与正例用户集 Jaccard：struct 0.185、B0 0.076、B2c-tuned 0.036。
- **Q2 去 top 1% 大户**（按 U 两窗 `st_n_events` 总和，20 用户；其中正例 0）：
  - 仅评估剔除：struct AUC **0.6545**（全量 0.6541，Δ +0.0004）、B0 0.6054（全量 0.6058）、B2c-tuned 0.5680（全量 0.5670）→ 结果非大户驱动。
  - 配对 eval-only Δ 计算因 `_audit` 内部 key 错误记录为 `eval_only_paired_error: 'roc_auc'`（未得 CI）；**训练+评估双剔除未实现**（harness 遗漏，如实披露）。
- **Q3 短窗/分层**：U train 行 vs test 行 AUC：struct 0.6899 / 0.6119；B0 0.6128 / 0.5967；B2c-tuned 0.5746 / 0.5593（test 行更难，窗长漂移）；D1 两切点见 §5；D1 场景页盲区已披露（§5）。
- **多 seed 噪声 / MDE**：U seed AUCs（struct seed 7/42/20261220 = 0.6583/0.6541/0.6051，sd 0.0296；B0 0.6096/0.6058/0.5665，sd 0.0239；B2c-tuned 0.5883/0.5670/0.5658，sd 0.0127）；read3 U 配对 MDE80：struct−B0 0.0530、struct−B2c-tuned 0.0831；T2 候选 MDE80 0.0173–0.0387；D1 差异量级 ~0.05–0.08；D3 2 折噪声大。**99 正例用户是功效天花板；重复折/重复 bootstrap/重复轮次不缩小用户间方差主导 CI**。
- **MDE 表（实测，B=5000 read3 / B=2000 预览）**：

| 对比 | Δ | 95% CI | SEΔ | MDE80 |
|---|---:|---|---:|---:|
| T2 struct − B2c-tuned | −0.0618 | [−0.0907,−0.0367] | 0.0136 | 0.0382 |
| T2 all_base − B2c-tuned | −0.0041 | [−0.0214,+0.0082] | 0.0077 | 0.0214 |
| T2 all_base+hist − B2c-tuned | −0.0022 | [−0.0157,+0.0082] | 0.0062 | 0.0173 |
| U struct − B0 | +0.0484 | [+0.0135,+0.0886] | 0.0189 | 0.0530 |
| U struct − B2c-tuned | +0.0871 | [+0.0292,+0.1450] | 0.0297 | 0.0831 |
| U all_base − B0 | −0.0054 | [−0.0688,+0.0580] | 0.0327 | 0.0915 |
| U all_base+hist − B0 | −0.0122 | [−0.0755,+0.0500] | 0.0318 | 0.0891 |
| U3 struct − B0 | +0.0307 | [+0.0045,+0.0585] | 0.0139 | 0.0389 |
| U6 program − B0 | +0.0177 | [−0.0335,+0.0717] | 0.0269 | 0.0754 |

### 7.2 合规/泄漏审计表

| 项 | 状态 |
|---|---|
| fold-local 词表/IDF/SVD（U/U3/T1/T2 基线 B2b/B2c/B2ch） | 基线族 fold-local（U/U3 折内；T2 train+test；T1 train；D1 fit half）；`HistoryBuilder` 折内词表 + strict as-of（与 asof_features 63 列合成夹具逐位一致） |
| struct | 无拟合统计量；fold-local 合规 |
| all_base / all_base+hist | Round-1 管线（U 读数标 `exploratory_vocab_bias_per_v2.1_4.4`）；U fold-local 预演 0.6202/0.6141 仍低于 struct；T1/T2 缓存管线未重建；**不进 L3 宣称人/最终候选** |
| tokenizer 域 | 新构造（D1 all_base、U fold-local 预演）用 train+test 唯一路径域（6351）；缓存的 Round-1 T1/T2 all_base 保留 disclosed union deviation |
| flag 零特征接触 | 是（所有特征 label-free；`flag` 只在评估器/训练标签路径；B_persist 仅诊断上限） |
| 行存在性禁令 | 是（未编码任何用户在场/缺席模式；缺席结构只作披露） |
| as-of 校验 | `HistoryBuilder`/`asof_features` 严格更早窗口；`tests/test_campaign_harness.py` 含 no-future 测试 |
| 敏感类目 | 沿用 v1/method §5.9：金融/医疗/婚恋/宗教/博彩解码词与敏感 host 不进特征；C3 谓词语义筛选 0 命中 |
| 逐样本暴露 | 报告只报聚合；read3 JSON 无逐样本分数/标签；`oot` 只由 evaluator 一次读取（恢复披露见 §1.3） |
| 账本 | 3/3（3 条；read3 未新增条目，resume 复用） |
| 冻结哈希校验 | `verify_freeze(..., True)` 通过：candidate_hash `44b4dbdb…`、组件哈希、模块 git blob、必需槽位、coordinator 签名 |
| 恢复/偏差披露 | read3 oot flag 两次访问（同一 read_index=3）、失败原因/时间、bugfix commit `d91061c` + diff、freeze→read 间隔 20m26s <60min、Q2 配对/双剔除遗漏、probe vs struct 配对 CI 遗漏、B3 270 vs 292 列 — 均见 §1.3/§7.3/§8 |
| 逐样本零暴露/无结果驱动修改 | 是；read3 冻结后仅 harness bugfix（无特征/模型/指标/阈值修改） |

### 7.3 恢复与偏差清单（汇总）

1. **read3 初始 evaluator 崩溃**：账本 read_index=3 追加（04:44:10Z）后，在 U3 `_u3_track` 报 pandas columns overlap（12:50:41 +08:00；T2 已算但未落盘）；报协调者后获授权，用 commit `d91061c` 的 harness bugfix（diff `results/campaign/read3_bugfix.diff`）以 `--resume-read3` 重算完成（05:14:23Z 启动 evaluator，05:23:10Z 写出 JSON）。
2. **oot flag 访问两次**：read3 初始失败 evaluator + resume evaluator；同一 read_index=3；无新账本条目；非新读取/非结果驱动重选；如实写入 `results/campaign/read3_final_confirm.json` 的 `recovery`。
3. **冻结—读取间隔**：A5 签署 04:23:44Z → read3 账本 04:44:10Z = 20m26s（预注册要求 ≥60min）；候选哈希未变，属 wall-clock 偏差。
4. **B3 参照实现**：read2/read3 的 B3 为 270 列 tag 特征（B0 未拼接；V2 §5.1 描述 292 列）；B3 不入最强基线竞选。
5. **审计 Q2**：eval-only 配对 Δ 因 key 错误未得；训练评估双剔除未实现。
6. **T2 探针**：`struct+sem_` vs `struct` 的单独配对 CI 未计算（只报点差 +0.0008 与对基线配对 Δ）。
7. **D1 两版口径**：本节 §5 用 C4 `round3_fill`（fit-half 统计量 + train+test path 域：all_base 0.9726/0.9882、all_base+hist 0.9676/0.9873）；C2 `CANDIDATE_SEARCH_2` 用 Round-1 train-fit 词表（all_base 0.9641/0.9818、all_base+hist 0.9726/0.9839）；两者均披露，不用于 U/L3 裁决。

---

## 8. 诚实边界与外部效度

1. **L1 结构性天花板**：最强基线 B2c-tuned T2 0.9939，headroom 0.0061 小于全部候选 MDE80；任何候选（含完美候选）都无法满足 V2.1 分支 C S1；campaign 无 L1。
2. **L2 不可宣称**：S5 对冻结候选 vacuous，发现侧语义/行为证据为负，T2 sem 探针无增量。
3. **L3d 未通过**：U1 未过（Δ 0.0484 < MDE80 0.0530）；U2 过但对 B2c-tuned 是连续性对照，不替代 U 最强 B0；U6 程序级 Δ CI 含 0 且 exploratory；**campaign 最终无 L 级宣称**。
4. **L3-confirmatory 结构性不可达**：全部 2000 用户标签都进过发现通道；U 无 pristine 新用户确认集；重复折/重复 bootstrap 不缩小用户间方差；当前 U 数字只能作建议级/描述性。
5. **功效天花板**：99 正例用户（train/test/oot 正例行 99/86/76，唯一正例用户 99）；各轨 MDE80：T2 候选 0.0173–0.0387（基线间更小因饱和）、U 0.0530–0.0915、U3 0.0389、D1 0.03–0.08；ΔAUC 0.005–0.01 级改进在任何轨都不可检测；低于实测 MDE 的差异只能记 suggestive。
6. **缺席结构**：oot 只覆盖 76 个持续在场正例；23 个正例用户结构性未出现在 oot 行（train-only 90 人中 13 正 14.4%；train+test-only 22 人中 10 正 45.5%）；缺席模式不可作特征、不可补行/不可打分。
7. **B_persist = 1.0 与标签完全持续**：T2 高分 = 已知用户 cohort 识别，不是泛化；B_persist 仅评估器诊断上限，不参与模型比较。
8. **选样/选择乐观**：struct 由 Round1 在 U 上从多特征集/配置中选择；所有 U/发现读数继承 winner's curse；嵌套复现程序级 Δ 对 B0 +0.0177 CI 含 0 佐证选择膨胀；argmax-15 是历史自适应探索的近似。
9. **合成 benchmark 限定（DATA_AUTHENTICITY 6 项见 §2）**：两层合成（SEI 官方合成 + 任务级 URL 再合成）；模板 URL / 植入场景线索（覆盖 54/99 正例，45/99 无可见语义）/ 离散事件量档位 / 标签持续嵌套；内部可复现成立，**外部效度未建立**。
10. **不可外推清单**：不能把 T2 0.93–0.99 当新用户泛化或真实预警 AUC；不能把 9/9、3/3、11/11 场景谓词当真实语义理解；不能把 struct U 0.6541 直接与真实企业比较；不能把「CERT r5.2」描述为真实员工日志；不能在没有真实数据复现下宣称真实 insider threat 检测有效；不能把 `all_base`/`all_base+hist` exploratory U 读数当作合规泛化证据（fold-local 预演 0.6202/0.6141 仍低于 struct）。
11. **协议教训**：主轨选择须先估 headroom（扩窗拟合 + 标签持续会饱和识别任务）；发现/确认分离要求确认数据对宣称估计量 pristine；代理通道 D1 有结构盲区，不能跨轨否决；对照须按宣称轨选最强者，反 strawman 原则对称适用。

---

## 9. 结论与建议

### 9.1 结论（按 V2.2 §6 必含项）

- **L1**：不可达（结构性天花板；B2c-tuned T2 0.9939，headroom 0.0061 < MDE80 0.0173–0.0387，候选 Δ 负；B2b 0.9928 饱和；B_persist=1.0）。
- **L2**：不可宣称（S5 vacuous；sem_ 发现侧 −0.0178 与 placebo 不可区分；T2 sem 探针点差 +0.0008，无增量）。
- **L3-confirmatory**：结构性不可达；**L3d**：未通过，分支 B no-claim（U1 仅差 0.0046：Δ 0.0484 < MDE80 0.0530；U6 程序级 CI 含 0）。
- **正向知识（描述性）**：48 维结构/行为 `struct` 是唯一 fold-local 合规且 U 证据为正的候选（U 0.6541 [0.5976,0.7073]，3-seed 0.6392±0.0296；D3 0.6493 vs v1 B0 0.5431，+0.106 未配对、选择乐观；user-mean 0.7029）；host/path 身份词袋在 U 不泛化但在 T2/D1 识别极强；语义/行为稀疏块无泛化增量。

### 9.2 给 owner / 后续工作的建议

1. **数据层**：本合成 benchmark 已到达「T2 饱和 + U 功效不足 + 语义仅植入且覆盖一半」的结构边界；要在「显著效果」上有可确认宣称，需要真实日志、独立用户/时间确认集、更多正例（尤其 ≥1000 正例以将主指标升级到 AP/Recall@K），以及有 headroom 且 pristine 的任务设计。
2. **基准设计**：主轨选择先估 headroom；T2 这类「已知用户 + 标签持续」任务应配 B_persist 上限与 ceiling 分支；新用户泛化必须留出未参与发现的独立用户/时间确认集；代理通道（D1）不能对 U 宣称行使否决。
3. **方法层保留**：`struct` 类结构/行为特征（burst/节律/间隔/集中度）可作为小样本行为建模的底座；禁止用 host/path 大词袋假装泛化；禁止事后改判据；继续保留预注册、整组/整簇 CV、MDE、选择计数与恢复披露等纪律。
4. **本次 campaign 结论**：**无 L 级宣称**；L1 结构性不可达、L2 证据为负、L3d 未过 U1/U6；所有正向数字仅 descriptive/suggestive，限定于合成 benchmark CERT_R52，不可外推到真实组织。

---

## 附录

### A. 哈希 / 冻结文件 / 账本 / 恢复

- **数据指纹（sha256[:16]）**：train `9f4263d4573fd54d`、test `831ee5c5eeff974f`、oot `c6e2ce2256b4a6e1`。
- **U 折哈希**：seed42 `629cd4b9da0c23687179ff3a8ba3e4f025c258df11c31a1027680f5b720b7c68`；seed20261220 `5788148085034b0ce45cce86a2bee81b9ace6f9cc71ee2e109062b15b21dbcfb`；seed7 `988c77d6aee34bf9a66ea6a886680381947cbd81fd737603dc3a0f0e808d3d9f`。
- **冻结文件**：`results/campaign_v2_candidate_freeze.json`（status=frozen；signed_by=`orca助手（协调者）`，ts=`2026-12-20T04:23:44Z`；candidate_hash=`44b4dbdb976b05328408b7dda4157166b430593bc752007f8a437d88f710b3f8`）；组件维度：B2c-tuned 242、struct 48、all_base 1464、all_base+hist 1486、B0 22、struct+sem_ 63；family reference B0 22/B1 42/B2b 222/B2c 242/B2ch 719/B2c-tuned 242；selection_process_counts 见 §4.7；branch_c_frozen {triggered: true, auc_base_read2 0.9938567, headroom 0.0061433, branch C, read2 ledger index 2}。
- **read2 最强基线哈希**：`dfb6c9a05c282721927d84e514db853e2da2526c9d1a74742e6bf066286aaef0`（B2c-tuned）。
- **read3 bugfix**：commit `d91061c`；diff `results/campaign/read3_bugfix.diff`；仅修 `_u3_track` B2c join、`struct+sem_` seed 43/44 特征源、U3 paired 摘要 + `--resume-read3`；无特征/模型/指标/阈值修改。
- **read3 recovery**：`results/campaign/read3_final_confirm.json` → `recovery`（flag_access_events 2 次、failure error/time、fixes、no_changes_to_features_models_metrics_thresholds=true、oot_flag_access_count_for_read3=2、ledger_entries_after=3）。
- **账本**：`results/campaign_v2_read_ledger.jsonl` 3 条（见 §1.2）。

### B. 复现命令

```sh
# 数据/特征（事件缓存已在 .cache/；勿重读 oot flag 除非在预注册读取窗口）
uv run python -m agentxgb.data --split all --stats
# Round1 MODEL_1
uv run python -m experiments.campaign.model1_features --force
uv run python -m experiments.campaign.model1_run --ablation-only
uv run python -m experiments.campaign.model1_extra
uv run python -m experiments.campaign.model1_finalize
# Round2 PROTOCOL_V2.1 read2 baseline freeze（⚠ oot read_index=2 已用；勿重跑）
uv run python -m experiments.campaign.c4_baseline_freeze --dry-run
uv run python -m experiments.campaign.c4_baseline_freeze --execute --skip-b3-d1
uv run python -m experiments.campaign.c4_recompute_d1
# Round3 fills / candidate attempts / fold-local preview / freeze / read3 prep
uv run python -m experiments.campaign.round3_fill
uv run python -m experiments.campaign.round3_paired_seeds
uv run python -m experiments.campaign.round3_candidates
uv run python -m experiments.campaign.round3_foldlocal
uv run python -m experiments.campaign.c4_write_freeze --force
uv run python -m experiments.campaign.read3_final_confirm --dry-run
# read3（账本 3/3 已用尽；仅记录，勿重复执行）
# uv run python -m experiments.campaign.read3_final_confirm --execute --u6-seeds 42
# uv run python -m experiments.campaign.read3_final_confirm --resume-read3 --u6-seeds 42   # 本次恢复
# 测试
uv run pytest
```

### C. results JSON 索引

- `results/campaign_v2_baseline_freeze.json` — read2 基线冻结 + 候选预览（最强基线 B2c-tuned、branch C、组件定义、fold-local 记录）。
- `results/campaign_v2_candidate_freeze.json` — 冻结候选清单/哈希/计数/签署（A5）。
- `results/campaign/read3_final_confirm.json` — read3 终值（T2/T1/U_final/U6/U3/audit/S1–S5/U1–U6/compliance/recovery）。
- `results/campaign/round3_fill.json` — D1 补齐（all_base/all_base+hist/struct）、U 全配对 21 对、U 多种子、验证 shared 与 `evaluation.paired_delta` 逐位一致。
- `results/campaign/round3_paired_seeds.json` — struct−B0 / struct−B2c-tuned 三折 seed 配对 Δ/CI/SE/MDE/护栏。
- `results/campaign/round3_candidates.json` — 17 个候选改良尝试与采纳拒绝记录。
- `results/campaign/round3_foldlocal.json` — all_base/all_base+hist U fold-local 预演。
- `results/campaign/read3_bugfix.diff` — 恢复前 harness bugfix diff。
- 其它：`model1_*.json`（Round1）、`beh2_*.json`/`c3_round2.json`/`c3_round3.json`/`r3_d1.json`/`r3_u.json`（Round2/3 发现）、`results/campaign_v2_read_ledger.jsonl`。
- 文档：`docs/campaign/{PROTOCOL_V2,PROTOCOL_V2.1,PROTOCOL_V2.2,MODEL_1,READ3_PREP,EDA_1,SEMANTICS_1,SEMANTICS_2,SEMANTICS_3,FEATURES_2,DATA_AUTHENTICITY,CANDIDATE_SEARCH_2}.md`、`reports/campaign/BASELINE_FREEZE.md`、`reports/campaign_v2_baseline_freeze.md`、本文件。

### D. 轮次与候选全记录

- **Round 1**：C4 MODEL_1 特征工程（struct 48 / host 962 / path 434 / seed 20 / as-of hist 22）+ U/D3 消融（8 特征集）、XGB 网格 7、线性 2×3、compact 子集 8；C2 EDA_1（信号榜单：night/wiki/keylog/remote/jobhunt/early-stop）；C3 SEMANTICS_1（谓词语义）。→ 选出 struct；v1 基线 B0/B1/B2b OOF 0.5431/0.5658/0.5500。
- **Round 2**：C2 FEATURES_2（beh_ 34 / eda_ 14；struct+beh −0.0037、+eda −0.0172）；C3 SEMANTICS_2（sem_ 15；U −0.0178、placebo −0.0194）；C4 harness §8 + read2 baseline freeze（B0/B1/B2b/B2c/B2ch/B2c-tuned/B3；B2c-tuned 0.9939 最强、branch C；候选 struct 0.9321 / all_base 0.9898 / all_base+hist 0.9916；U struct 0.6541；D1/D3；ledger read_index=2）。
- **Round 3**：C4 补齐（D1 all_base/all_base+hist、U 全配对、折叠 seed 配对、fold-local 预演、17 候选尝试全拒、read3 prep/dry-run/freeze draft）；C2 CANDIDATE_SEARCH_2（高 D1 候选 struct+hist_full 等：两切点不同号/U 低于 struct/对 B0 A2 不过）；C3 SEMANTICS_3（struct 误差分析、gate_scen_night/blends：U ≤+0.0023、D1 循环增益）；协调者 A5 签署冻结；C4 read3（初始失败 + 授权 resume；结果见 §3–§4）；final 报告（本文件）。
- **未通过/拒绝候选（示例）**：host/path 大词袋（U 负）、beh_/eda_/sem_/gate/blend（U 无增量）、LR/ET/RF/剪枝/ensemble（C4 Round3 全拒）、struct+hist_full 等（C2 Round3 不满足 U/A2）、all_base/all_base+hist（exploratory，U 低于 struct 且 T2 低于最强基线）。**最终 U/L3 宣称人 = struct（唯一，不得换人）。**

### E. 必含项核对单（V2.2 §6）

- [x] **DATA_AUTHENTICITY 6 项披露**：§2 全文纳入（来源/模板/植入线索/标签结构/特征外部效度/结论边界）；§8 复述。
- [x] **L 级裁决表**：§0.1（L1 不可达、L2 不可宣称、L3-confirmatory 不可达、L3d 分支 B no-claim）。
- [x] **§3.4 强制披露 8 项**：① 两层合成 + 外部效度（§2）；② 选择过程计数（§4.7/附录 A）；③ read2 一次性 T2 披露通道（§1.2/§3.4）；④ 99 正例用户天花板 + MDE 表（§7.1）；⑤ 缺席结构 76/99（§3.4/§8.6）；⑥ B_persist=1.0 与标签完全持续（§3.4/§8.7）；⑦ all_base/all_base+hist exploratory 标记（§5/§7.2）；⑧ D1 场景页盲区（§5/§6）。
- [x] **选择计数**：§4.7（15 特征集/7 网格/线性 2×3/Round2 C2 4/C3 10/Round3 17 + C2/C3 Round3 探索）。
- [x] **嵌套复现**：§4.4（U6 程序级 outer AUC 0.6235；vs B0 +0.0177 [−0.0335,+0.0717]；exploratory；argmax 近似披露）。
- [x] **双对照**：§4.2–4.3（struct vs B0 与 B2c-tuned 两对照；U1 fail/U2 pass/U3–U5 pass）。
- [x] **分支 C 记录**：§3.3 + freeze `branch_c_frozen`（AUC_base 0.9939, headroom 0.0061, read2 ledger index 2）。
- [x] **账本引用**：§1.2（3 条，3/3；read3 无新增条目；恢复访问披露 §1.3）。
- [x] **逐样本零暴露**：全部报告仅聚合；read3 JSON 无逐样本分数/标签；恢复披露 §1.3/§7.3。
- [x] **read3 恢复披露**：§1.3 + §7.3 + `read3_final_confirm.json.recovery`（两次 flag 访问、错误信息、时间、bugfix diff、无结果驱动修改）。
- 备注（非「未做」，如实标注遗漏/局限，见 §1.3/§7.3）：T2 探针 vs struct 的单独配对 CI 未算（仅点差）；审计 Q2 eval-only 配对 CI 与训练评估双剔除未完成；B3 270 vs 292 参照差异；freeze→read 间隔 20m26s < 60min；D1 all_base/hist 两版口径披露。
