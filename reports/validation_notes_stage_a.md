# 阶段 A 独立稳固性读数与发现（train-only）

> 生成：2026-12-20 · W4 · 指标协议 `docs/metrics.md` v1（冻结）· 种子 model=42 / bootstrap=20261220 · 运行 346.5s
> 数据纪律：**只用 train**（events + train flag）；**未读 `test.flag` / `oot.flag`**（阶段 A 0 次读取；OOT 预算仍剩 1 次，留给最终 Go/No-Go）。
> 预注册方案：`docs/validation_plan.md`（E6 / R1–R5）；机器可读结果：`results/validation_stage_a.json`。
> 复现：`uv run python -m experiments.exp_robustness`（先 `--build-only` 建特征缓存约 12s；全量约 6 分钟）。

---

## 0. 结论摘要（TL;DR）

1. **OOF vs in-sample 复核与 W1 基线逐位一致**（abs_diff = 0.0）：OOF（未见用户）AUC **B0 0.5431 / B1 0.5658 / B2b 0.5500**（近随机）；in-sample **0.9954 / 0.9997 / 1.0000**（记住用户）。所有 select 读数与接受裁决必须走 train OOF；外部 split（用户 100% 重叠）只能读「已知用户跨时间稳定性」。
2. **Q1 重叠度（重要）**：B1 的 3 个种子类目 `job_search` / `cloud_upload` / `webmail` 命中 **87–88% 的用户**，两两 Jaccard **0.79–0.80**（φ 0.06–0.13），且各自与 B2b 词袋中单个 host 计数高度相关（carrierbuilder.com r=0.70、mediafire.com r=0.83、inbox.com r=0.90）——它们几乎没有区分度且高度冗余。真正有信息量的是稀有类目：`leak_site`（9 人，0.45%，precision 1.0，recall 9.1%）与 `keylogger_monitor`（3 人，0.15%，precision 1.0，recall 3.0%）——但二者覆盖率**低于 method 的 0.5% 最小支撑门槛**；24 个种子 host 中 **13 个不在 B2b Top-200 词袋**（`wikileaks.org`、`indeed.com`、`4shared.com` 与 keylogger 类 host 等，全在尾部）。
3. **Q2 去 top 1% 大户**：top 1%（20 人，事件数 ≥38,000，占总事件 3.23%）中 **0 个正例**（top 5% 100 人中也只有 4 正例，富集 0.81×）。剔除后（仅评估 / 重训+评估）全部 OOF 指标与 Δ 基本不变（Δ 的 CI 全含 0），in-sample 记忆仍保持 0.994–1.000 → **基线的（近零）OOF 增益与记忆都不依赖大户**。注意：OOF 增益本就近零，「归零」问题在此基线上不可判别。
4. **Q3 缩短特征窗**：只用前 50% 窗口（截止 2010-05-03，14.43M 事件）→ OOF AUC B0 0.5433 / B1 0.5519 / B2b 0.5375；前 25%（7.36M 事件）→ 0.5326 / 0.5437 / 0.5497；各 Δ 的 CI 全含 0。in-sample 记忆在 25% 窗口下仍 **0.998–1.000** → **记忆来自 host 画像本身，不依赖后半窗事件**；基线 OOF 增益原本不显著（不会「消失」）。审计脚手架已验证可用（`rsi.overlap_stats` + `exp_robustness` 三个问题），阶段 B 用于真实候选。
5. **head / torso / tail 分层**：head 20 / torso 80 / tail 367 个 host；按用户 tail 事件份额三分位（各 ~667 人、27–37 正例）后所有模型 OOF AUC 0.47–0.61，Δ 的 CI 全含 0（B2b−B0 在三档分别 +0.084 / −0.071 / +0.031，全含 0）→ **无分层结论可下**（OOF 近随机 + 每档功效更低）；阶段 B 需在真实候选上重做。
6. **漂移（train 内模拟 test 的 1 个月窗）**：用最后 30 天事件（3.67M 事件，73 用户零事件）重建 B0/B1 特征：**计数/时长类 PSI 9–16**（`span_days` 16.0、`n_events` 9.3；中位 16,038 → 2,090）、`events_per_active_day` PSI 0.49；**份额/归一化类稳定**（`top1_host_share` 0.013、`events_per_session` 0.024、`host_entropy` 0.098、`work_frac` 0.075）；B1 类目计数 PSI 0.92–2.70（webmail 2.70、cloud 2.19、job_search 0.92），类目 hit 标志也漂移（零值比例 webmail 0.12→0.34）。协变量漂移压力测试（全窗训练 → 末月特征打分）：AUC B0 0.543→0.496、B1 0.566→0.504、B2b 0.550→0.492（Δ 均 CI 含 0，三模型全落到随机附近）→ **test（1 个月）被窗口漂移严重混淆，只能作里程碑方向性确认，绝不可当泛化读数**（与 `docs/metrics.md` §7.5 一致）。
7. **功效表（关键数字）**：train OOF 单模型 SE ≈ 0.030（Hanley–McNeil 0.0304–0.0306；B2b bootstrap CI [0.492, 0.608]）。实测配对 SE_Δ：B1−B0 0.0194（MDE80 0.054）、B2b−B0 0.0271（0.076）、B2b−B1 0.0281（0.079），隐含配对相关 ρ_eff 0.58–0.80。**同特征仅换 model seed（42 vs 43/7）的「近同模型」**：OOF ΔAUC 本身就有 **+0.021 / +0.016**，SE_Δ 0.011–0.012，**MDE80 0.031–0.034**（隐含 ρ≈0.93）→ 当前 n=2000 / 99 正例下，即使近同模型配对也只能可靠检出 **ΔAUC ≳ 0.03**；单是训练随机性就能产生 ~0.02 的 ΔAUC 波动。
   - 解析样本量表（A=0.60、正例率 4.95%）：检出 ΔAUC=0.01 需 n_pos 147（ρ=0.99，n≈2,970）/ 734（ρ=0.95，n≈14,828）/ 1,468（ρ=0.90，n≈29,657）；检出 ΔAUC=0.02 需 n_pos 37（n≈747）/ 184（3,717）/ 367（7,414）。
   - 按实测近同 SE=0.0116 缩放：ΔAUC 0.01 需 **~10.6× 独立样本（≈21k 用户）**；ΔAUC 0.02 需 **~2.6×（≈5.3k 用户）**；ΔAUC 0.03 需 ~1.2×（≈2.35k）；ΔAUC 0.05 当前 n 已足够（0.4×）。
   - **多轮累积**：只有每轮带来**独立评估单元**（新用户 / 新时间窗）才按 `R = (SE₁/target_SE)²` 缩小 SE（近同配对下 Δ0.01 需 ~10.6 个独立 2000 人轮、Δ0.02 需 ~2.6 轮）；**对同一批 2000 用户重复重训 / 重复 bootstrap 不会缩小 CI**。OOT/test 的 MDE80 ≈ 0.025–0.039（Δ0.01 的检验功效仅 0.11–0.20）。
8. **E1 压缩损失闸门**（`reports/gates_compression.md`）：教师 B2b OOF 0.5500；标签桩学生@40 OOF 0.5584，gap = −0.0083（机械落入「成立」档），但教师本身近随机 → **退化满足，不得当路线 A 证据**；in-sample 保真 gap 0.108（学生 0.892 vs 教师 1.000）→ 40 个加法桩复现不了教师的记忆函数；OOF 在第 5 个标签（0.580）已到顶，继续加到 40 不涨。
9. **E2 机械预演（surrogate，非正式闸门）**：B1 为 main，40 个 E2 画像候选（覆盖率 0.5–20%）：Spearman ρ = **0.221**，单侧置换 p = 0.085，CI [−0.170, 0.565] → **未过**；且加入任何单个候选都使 B1 OOF AUC 略降（ΔAUC 均值 −0.0054，40 个中仅 2 个为正）。详见 `reports/gates_calibration_surrogate.md`；正式 E2 待 W3 语义候选（阶段 B）。

---

## 1. 方法与数据（全部 train）

- `import agentxgb.data` 缓存：`.cache/events_train.parquet`（28,797,917 事件，2000 用户，99 正例，2010-01-02 06:46:20 ~ 2010-08-31 20:51:16）。
- **W1 特征 parity 校验**：自建 `experiments/features.py` 按事件流重建 B0/B1/B2b，与 `agentxgb.baselines.build_features("train", vocab)` 逐列比较：B0 22 列 / B1 42 列 / B2b 222 列，NaN 掩码完全一致，max|diff| = 8.88e-16（机器精度）。→ 缩短窗口 / 末月特征与基线同定义。
- 时间窗变体（均只用 train events，无标签）：

| 变体 | 截止 / 范围 | 事件数 | 零事件用户 | 说明 |
|---|---|---:|---:|---|
| `full` | 2010-01-02 ~ 2010-08-31 | 28,797,917 | 0 | 基线窗口（8 个月） |
| `half` | `ts ≤ 2010-05-03 01:48:48`（时间跨度前 50%） | 14,434,262 | 0 | Q3 主审计 |
| `quarter` | `ts ≤ 2010-03-03 16:17:34`（前 25%） | 7,360,035 | 2 | Q3 敏感性 |
| `lastmonth` | `ts ≥ 2010-08-01 20:51:16`（最后 30 天） | 3,665,880 | 73 | R4 漂移模拟（test 式 1 个月窗） |

- 所有训练/评估走冻结协议：`StratifiedKFold(2, shuffle=True, random_state=42)`、XGB 超参固定、`evaluate / paired_delta`（B=2000，seed=20261220）；5 个参考模型（B0/B1/B2b）与基线的 OOF 复核 **abs_diff = 0.0**。
- 复现命令与产物：见 §8。全过程未调用 `test.flag` / `oot.flag` 任何字段。

---

## 2. R1 · 用户级 OOF / in-sample 复核

| 模型 | OOF AUC | OOF fold0 / fold1 | AP | R@5% | in-sample AUC | 基线 §7 in-sample | 复核 abs_diff |
|---|---:|---|---:|---:|---:|---:|---:|
| B0 | 0.5431 | 0.5478 / 0.5371 | 0.0665 | 0.121 | 0.9954 | 0.9954 | 0.0 |
| B1 | 0.5658 | 0.5819 / 0.5493 | 0.0842 | 0.111 | 0.9997 | 0.9997 | 0.0 |
| B2b | 0.5500 | 0.5719 / 0.5294 | 0.0662 | 0.101 | 1.0000 | 1.0000 | 0.0 |

配对比较（Δ = 前者 − 后者，B=2000，seed 20261220）：

| 比较 | ΔAUC [95% CI] | SE_Δ | MDE80 | ΔAP | ΔR@5% [CI] | fold0 / fold1 ΔAUC |
|---|---|---:|---:|---:|---|---|
| B2b−B0 | +0.0069 [−0.0467, +0.0595] | 0.0271 | 0.0759 | −0.0004 | −0.020 [−0.096, +0.063] | +0.0240 / −0.0077 |
| B1−B0 | +0.0227 [−0.0166, +0.0610] | 0.0194 | 0.0543 | +0.0177 | −0.010 [−0.049, +0.045] | +0.0341 / +0.0122 |
| B2b−B1 | −0.0158 [−0.0711, +0.0394] | 0.0281 | 0.0787 | −0.0181 | −0.010 [−0.087, +0.056] | −0.0101 / −0.0200 |

**读数**：与 `reports/baseline.md` §7 一致（复核 abs_diff 0.0）。未见用户 OOF 全部近随机（0.54–0.57），单折波动 ±0.02–0.03；B1−B0 两折同向但 CI 含 0（仅 suggestive）；B2b−B0 两折反号；B2b−B1 两折均负。in-sample 0.995–1.000 确认「记住用户」能力。**没有任何基线在 train OOF 上显著优于另一基线**。

---

## 3. R2 · 审计三问

### Q1 · 命中集 / 特征与现有标签重叠度（`audit_q1_overlap`）

**B1 种子类目命中（train）**：

| 类目 | 命中用户 | 命中率 | 其中正例 | precision | recall（正例） |
|---|---:|---:|---:|---:|---:|
| job_search | 1740 | 0.870 | 92 | 0.0529 | 0.929 |
| cloud_upload | 1752 | 0.876 | 94 | 0.0537 | 0.949 |
| leak_site | 9 | 0.0045 | 9 | **1.000** | 0.091 |
| webmail | 1759 | 0.880 | 90 | 0.0512 | 0.909 |
| keylogger_monitor | 3 | 0.0015 | 3 | **1.000** | 0.030 |

**类目对重叠**（Jaccard / φ）：

- job_search–cloud_upload：Jaccard **0.787**，φ 0.062，containment 0.88/0.88
- job_search–webmail：Jaccard **0.804**，φ 0.131，containment 0.90/0.89
- cloud_upload–webmail：Jaccard **0.795**，φ 0.066，containment 0.89/0.88
- leak_site 与三个高频类目的 containment（leak∈类目）= 0.78–0.89；keylogger∈类目 = 1.00；leak↔keylogger Jaccard 0。

**host / 词表 / 特征重叠**：

- 种子 host 24 个，**11 个在 B2b Top-200 词袋**（careerbuilder、dropbox、filesonic、inbox、jobhuntersbible、live、mediafire、megaupload、monster、simplyhired、taleo），**13 个不在**（4shared、fileserve、filestube、indeed、job-hunt、me.com、scribd、wikileaks、keylogger 类 4 个 host、yousendit）。
- B1 类目计数 vs B2b host 列的最大 |Pearson r|：job_search↔careerbuilder.com **0.696**；cloud_upload↔mediafire.com **0.830**；webmail↔inbox.com **0.898**；leak_site↔macys.com 0.094（噪声级）；keylogger_monitor↔stumbleupon.com 0.166（噪声级）。
- 模型 OOF 分数 top-100 用户集重叠：B0|B1 55 人（Jaccard 0.379，φ 0.526）；B0|B2b 18（0.099，φ 0.137）；B1|B2b 28（0.163，φ 0.242）。top-100 中的正例数：B0 12 / B1 11 / B2b 10。

**判读**：B1 的三个高频类目（≈88% 覆盖、互相 Jaccard≈0.8、与单个词袋 host 相关 0.70–0.90）是**近常量且冗余的代理特征**，几乎不提供排序信息；B1 的全部 OOF 微弱信号来自两个稀有类目（leak_site/keylogger，precision 1.0 但 recall 仅 3–9%，且覆盖率 0.15–0.45% **低于 method 的 0.5% 最小支撑门槛**）。对阶段 B 的含义：W3 的候选标签若覆盖率过高或与现有个体 host 计数高度共线，按审计三问 Q1 应直接标为冗余；语义增量预期只能在尾部（13 个未入词表的种子 host 即示例）。

### Q2 · 去掉 top 1% 大户（`audit_q2_heavy_users`）

**定义**：主 = train 按 `n_events` 降序取前 1%（20 人，tie-break sample_id asc）；敏感性 = 按 `n_active_days` 前 1%（20 人）与按 `n_events` 前 5%（100 人）。

| 定义 | k | 阈值（最小值 / 中位） | 占总事件份额 | 其中正例 | 正例率 / 富集 |
|---|---:|---|---:|---:|---|
| top 1% events | 20 | 38,000 / 48,125.5 | 3.23% | **0** | 0.00 / 0.00 |
| top 1% active_days | 20 | 233 / 236 天 | 1.40% | 1 | 0.05 / 1.01 |
| top 5% events | 100 | 27,702 / 32,110 | 12.05% | 4 | 0.04 / 0.81 |

top1 events 与 top1 active_days 重叠仅 2 人（Jaccard 0.053）。

**结果（OOF；Δ = 候选 − 对照，B=2000）**：

| 处理 | n / n_pos | B0 AUC | B1 AUC | B2b AUC | B2b−B0 ΔAUC [CI] | B1−B0 ΔAUC [CI] | B2b−B1 ΔAUC [CI] |
|---|---|---|---|---|---|---|---|
| 全量（参考） | 2000 / 99 | 0.5431 | 0.5658 | 0.5500 | +0.0069 [−0.047, +0.060] | +0.0227 [−0.017, +0.061] | −0.0158 [−0.071, +0.039] |
| **仅评估剔除 top1 events** | 1980 / 99 | 0.5435 | 0.5662 | 0.5509 | +0.0074 [−0.047, +0.061] | +0.0227 [−0.016, +0.061] | −0.0152 [−0.074, +0.045] |
| **重训+评估剔除 top1 events** | 1980 / 99 | 0.5408 | 0.5629 | 0.5973 | +0.0564 [−0.004, +0.119] | +0.0220 [−0.016, +0.062] | +0.0344 [−0.028, +0.101] |
| 仅评估剔除 top1 active_days | 1980 / 98 | 0.5401 | 0.5635 | 0.5464 | +0.0063 [−0.045, +0.060] | +0.0234 [−0.017, +0.065] | — |
| 仅评估剔除 top5 events | 1900 / 95 | 0.5491 | 0.5696 | 0.5571 | +0.0080 [−0.049, +0.061] | +0.0204 [−0.019, +0.062] | — |

重训+评估剔除 top1 events 后的 in-sample AUC：B0 0.9939 / B1 0.9994 / B2b 1.0000（全量为 0.9954 / 0.9997 / 1.0000）。

**判读**：① top 1% 大户里没有正例（事件多 ≠ 恶意），剔除不损失任何正例；② 仅评估剔除后指标几乎不变；③ 重训剔除后 B2b−B0 点估计从 +0.007 变为 +0.056（仍 CI 含 0，n=1980 重分折的抽样噪声，B2b 0.597 是一个正例移动级波动）；④ in-sample 记忆保持 ~1.0。→ **基线的 OOF 表现与记忆都不由 top 1% 大户驱动**，审计 Q2 对基线「通过」。注意 OOF 增益本来就近零，若未来候选有真实增益，必须在阶段 B 对候选重复此审计。

### Q3 · 缩短特征窗（`audit_q3_short_window`）

同定义特征、同词表、同 2 折；标签仍为全窗 flag：

| 变体 | 事件数（零事件用户） | B0 OOF | B1 OOF | B2b OOF | B2b−B0 ΔAUC [CI] | B1−B0 ΔAUC [CI] | B2b−B1 ΔAUC [CI] | in-sample（B0/B1/B2b） |
|---|---|---|---|---:|---|---|---|---|
| full（8 个月） | 28.80M (0) | 0.5431 | 0.5658 | 0.5500 | +0.0069 [−0.047, +0.060] | +0.0227 [−0.017, +0.061] | −0.0158 [−0.071, +0.039] | 0.9954 / 0.9997 / 1.0000 |
| **half（前 50%）** | 14.43M (0) | 0.5433 | 0.5519 | 0.5375 | −0.0058 [−0.067, +0.061] | +0.0086 [−0.030, +0.048] | −0.0144 [−0.075, +0.044] | 0.9957 / 0.9983 / 1.0000 |
| quarter（前 25%） | 7.36M (2) | 0.5326 | 0.5437 | 0.5497 | +0.0171 [−0.044, +0.082] | +0.0112 [−0.027, +0.052] | +0.0059 [−0.053, +0.067] | 0.9985 / 0.9998 / 1.0000 |

（half 的 fold ΔAUC：B1−B0 +0.0034 / +0.0109；B2b−B0 +0.0043 / −0.0198；quarter 的 fold ΔAUC 见 JSON。）

**判读**：① 缩短到 50%/25% 后各对比 Δ 仍全部 CI 含 0、点估计在 ±0.02 内摆动 → 基线 OOF 增益原本不显著（不是「缩短后消失」）；② **in-sample 记忆在 25% 窗口（7.36M 事件，含 2 个零事件用户）下仍 0.998–1.000** → 用户身份/行为画像可由前半窗 host 集合几乎完美识别，记忆不依赖后半窗；③ 结论：对基线而言 Q3「通过」（没有依赖后半窗的增益），但也提醒阶段 B：即使候选有增益，也要用此脚本查它是否只是近因/末段行为（或记忆）。

---

## 4. R3 · head / torso / tail 分层（`strata_head_torso_tail`）

- host 频次分层：head = rank 1–20（20 个），torso = rank 21–100（80 个），tail = rank > 100（367 个）。
- 用户按「事件落在 tail host 的份额」三分位：q1 = 0.469，q2 = 0.556（tail host 贡献了用户约 47–56% 的事件，并非稀有尾部）→ 三档各 ~667 人。

| 用户档 | n / n_pos | B0 AUC | B1 AUC | B2b AUC | B1−B0 ΔAUC [CI] | B2b−B0 ΔAUC [CI] |
|---|---|---|---|---|---|---|
| low_tail_share (≤0.469) | 667 / 27 | 0.4991 | 0.5392 | 0.5834 | +0.0401 [−0.033, +0.114] | +0.0844 [−0.016, +0.191] |
| mid_tail_share (0.469–0.556) | 666 / 37 | 0.5438 | 0.5561 | 0.4727 | +0.0122 [−0.055, +0.076] | −0.0712 [−0.158, +0.012] |
| high_tail_share (>0.556) | 667 / 35 | 0.5797 | 0.6023 | 0.6105 | +0.0226 [−0.042, +0.092] | +0.0308 [−0.053, +0.117] |

**判读**：所有分层 Δ 的 CI 含 0（每档正例仅 27–37，功效更低）；B2b−B0 在三档符号摆动（+0.084 / −0.071 / +0.031），纯抽样噪声，**既不能证明也不能否定「语义增量在尾部」**。基线阶段只能记录分层脚手架与 B1 种子 host 的 head/torso/tail 分布（`b1_host_details` 已存 JSON：seed host 大量在 tail/not-in-vocab）；阶段 B 在真实候选上按同一分档复测。

---

## 5. R4 · 漂移（`drift`，train 内 1 个月窗模拟）

**① PSI（最后 30 天 vs 全 8 个月；10 分位；稀疏特征退化到「零 vs 正」二分）— 选取特征**：

| 特征（B0） | PSI | 中位 全窗 → 末月 | 类别 |
|---|---:|---|---|
| span_days | 16.00 | 240 → 30 | 窗口依赖 |
| n_active_days | 15.80 | 169 → 22 | 窗口依赖 |
| last7d_frac | 12.65 | 0.030 → 0.228 | 窗口依赖 |
| n_sessions | 12.46 | 569.5 → 74 | 窗口依赖 |
| max_gap_s | 9.92 | 313,388 → 228,229 | 间隔 |
| n_events | 9.33 | 16,038.5 → 2,090 | 窗口依赖 |
| hosts_per_active_day | 8.28 | 0.78 → 3.95 | 比率但受窗长影响 |
| host_revisit_frac | 6.53 | 0.990 → 0.948 | 窗口依赖 |
| mean_gap_s | 4.13 | 1,288.7 → 1,215.2 | 间隔 |
| n_unique_hosts | 1.62 | 131 → 86 | 弱窗口依赖 |
| events_per_active_day | 0.49 | 95 → 95 | 半稳定 |
| host_entropy | 0.098 | 3.815 → 3.725 | **稳定** |
| work_frac | 0.075 | 0.758 → 0.765 | **稳定** |
| hour_entropy | 0.071 | 2.337 → 2.299 | **稳定** |
| events_per_session | 0.024 | 29.26 → 29.44 | **稳定** |
| median_gap_s | 0.018 | 164 → 163 | **稳定** |
| top5_host_share / top1_host_share | 0.017 / 0.013 | 0.32 → 0.33 / 0.107 → 0.106 | **稳定** |
| night_frac / weekend_frac | 0.0003 / 0.0005 | 零值比例 93.1→90.1% / 90.2→87.6% | 稳定（稀疏） |

B1 种子类目特征：`webmail_n_events` PSI 2.70、`cloud_upload_n_events` 2.19、`job_search_n_events` 0.92；`webmail_hit` 0.28（零值比例 0.12→0.34）、`job_search_hit` 0.22、`cloud_upload_hit` 0.13；leak_site / keylogger 类 PSI ≈ 0.001–0.005（极稀疏）；类目 `*_frac` 0.06–0.18、`*_n_hosts` 0.32–0.39。末月有 73 个用户零事件（占 3.6%，比值特征为 NaN、计数/词袋为 0）。

**② 协变量漂移压力测试**（训练：全窗特征、折叠内训练；打分：留出折的**末月特征**；标签仍为全窗 flag——诊断性，非泛化估计）：

| 模型 | 全窗 OOF AUC | 末月特征 AUC | Δ（末月 − 全窗）[CI] |
|---|---:|---:|---|
| B0 | 0.5431 | 0.4955 | −0.0476 [−0.1205, +0.0273] |
| B1 | 0.5658 | 0.5040 | −0.0618 [−0.1333, +0.0088] |
| B2b | 0.5500 | 0.4921 | −0.0579 [−0.1242, +0.0090] |

**判读**：把 8 个月窗换成 1 个月窗，计数/时长类特征发生极端协变量漂移（PSI 9–16，中位事件数 16k→2.1k）；只有份额/熵/会话归一化特征保持稳定（PSI < 0.1）。全窗训练的模型直接用于末月特征打分时三模型 AUC 均落到 ~0.49–0.50（Δ 的 CI 含 0 但方向一致为负）。因此 **test（仅 1 个月）的读数被窗口漂移严重混淆**：`docs/metrics.md` §7.5 的警告在 train 内得到实证支持；阶段 B 中 test 只作里程碑方向性确认、不作逐轮反馈；任何跨窗比较必须注意计数特征的窗长归一化（B0 的 rate 特征设计正确但 `events_per_active_day` 仍有 PSI 0.49）。OOT 与 train 同窗长（8 个月），North Star 不受此 1 个月漂移影响。

---

## 6. R5 · 阈值 / 功效表（`power`）

### 6.1 实测 SE / MDE（train OOF，n=2000，n_pos=99；B=2000，seed 20261220）

| 量 | SE_Δ(AUC) | MDE80 | 备注 |
|---|---:|---:|---|
| B1 − B0 | 0.0194 | 0.0543 | 隐含 ρ_eff ≈ 0.80 |
| B2b − B0 | 0.0271 | 0.0759 | 隐含 ρ_eff ≈ 0.60 |
| B2b − B1 | 0.0281 | 0.0787 | 隐含 ρ_eff ≈ 0.58 |
| **B2b seed42 vs seed43**（同特征，仅换训练随机种子） | 0.0120 | 0.0336 | OOF ΔAUC = **+0.0214**（CI [−0.002, +0.045]） |
| **B2b seed42 vs seed7**（同上） | 0.0112 | 0.0314 | OOF ΔAUC = **+0.0159**（CI [−0.006, +0.038]） |
| 单模型 SE（Hanley–McNeil，A=0.543–0.566，n_pos 99/n_neg 1901） | 0.0304–0.0306 | — | B2b bootstrap 单模型 CI [0.492, 0.608]，SE≈0.0295 |

**关键发现**：① 近同模型（同特征、只换 `random_state`）的配对 SE_Δ ≈ 0.0116（隐含配对相关 ρ≈0.93），**MDE80 ≈ 0.033**——即使候选与 main 几乎相同，2000 用户/99 正例下也只能可靠检出 ≳0.03 的 ΔAUC；② 仅换训练随机种子即可产生 **0.016–0.021** 的 OOF ΔAUC 点估计 → 任何 ~0.02 量级的「提升」都在训练随机性噪声量级内。冻结协议固定 seed=42（候选与 main 共享同一随机性，配对比较减少该方差），但报告时必须用同批 bootstrap 的实测 SE_Δ/MDE80，且阶段 B 建议加报多 seed 敏感性（例如 seed ∈ {42, 43, 7} 的均值/范围，**不改冻结主协议**）。

### 6.2 要检出 ΔAUC 0.01 / 0.02 需要什么（解析：Hanley–McNeil，A=0.60，正例率 4.95%；SE_Δ = SE_single·√(2(1−ρ))；要求 2.8·SE_Δ ≤ Δ）

| 目标 ΔAUC | ρ=0.90：n_pos / n_total | ρ=0.95：n_pos / n_total | ρ=0.99：n_pos / n_total |
|---|---:|---:|---:|
| **0.01** | 1,468 / 29,657 | 734 / 14,828 | 147 / 2,970 |
| **0.02** | 367 / 7,414 | 184 / 3,717 | 37 / 747 |
| 0.03 | 164 / 3,313 | 82 / 1,657 | 17 / 343 |
| 0.05 | 59 / 1,192 | 30 / 606 | 6 / 121 |

**按实测 SE 的经验缩放**（固定正例率，n 线性放大：n_equiv = (SE₁ / (Δ/2.8))² × 2000）：

| 实测 SE 基准 | Δ=0.01 | Δ=0.02 | Δ=0.03 | Δ=0.05 |
|---|---|---|---|---|
| 近同 seed（SE 0.0116） | **10.6× → ~21,157 用户** | **2.6× → ~5,289** | 1.2× → ~2,350 | 0.4×（当前 n 已足够） |
| B1−B0（SE 0.0194） | 29.5× → ~59,068 | 7.4× → ~14,767 | 3.3× → ~6,563 | 1.2× → ~2,362 |
| B2b−B0（SE 0.0271） | 57.6× → ~115,202 | 14.4× → ~28,800 | 6.4× → ~12,800 | 2.3× → ~4,608 |

（当前 n=2000 下，近同配对对不同 Δ 的检验功效：Δ=0.01 → 0.136；Δ=0.02 → 0.406；Δ=0.03 → 0.733；Δ=0.05 → 0.991。OOT/test 参考（`docs/metrics.md` §5.2）：SE_Δ 0.010–0.014 → MDE80 ≈ 0.025–0.039，Δ=0.01 功效 0.11–0.20，Δ=0.02 功效 0.30–0.60。）

### 6.3 「多轮累积」建议（写死给阶段 B）

1. **同一批 2000 用户的重复重训 / 重复 bootstrap 不会缩小 CI**。多轮 shadow 的价值在「多点证据 + 防单次挑好」，不是把 SE 除以 √R。只有每轮带来**独立评估单元**（新用户 / 新时间窗 / 新任务）时才有 `SE_Δ(R) = SE_Δ(1)/√R`，即 `R = (SE₁/target_SE)²`：按近同 SE，Δ=0.01 需 ~10.6 个独立 2000 人轮、Δ=0.02 需 ~2.6 轮；按 B1−B0 的 SE 则需 29.5 / 7.4 轮。
2. **可检测量级**：当前 select（train OOF）只对 **ΔAUC ≳ 0.03** 有 80% 把握（近同配对 MDE80 ≈ 0.033）；Δ=0.02 仅在极高配对相关（ρ≈0.99）或 2.6× 样本下可测；Δ=0.01 需 ~3k（ρ=0.99）到 ~30k（ρ=0.90）用户，或按实测 SE 的 10.6× 样本。**低于实测 MDE80 的单轮 / 单折数字只能记为 suggestive**（`docs/metrics.md` §5.2/§6.2 原样）。
3. **裁决纪律**：G1（CI 下界 > 0）∧ G2（两折同向）∧ G3（Δ ≥ 实测 MDE80 且 ≥ 0.01）∧ G4/G5 护栏 ∧ G6 人工；建议阶段 B 对每个候选同时报告 (a) 同批 bootstrap 的 SE_Δ/MDE80；(b) 多 seed（42/43/7）ΔAUC 的均值与范围作为训练噪声敏感性；(c) 不要在 OOT 上反复读取（预算 1 次）。
4. **若想降低所需样本**：保持候选与 main 高度配对（同折、同 seed、只差一个特征组 → 理论 ρ 可接近 0.99，需实测）；或使用对顶部敏感的辅助读数（AP/Recall@5%，但同样受正例数限制）；或接受「小增益仅 suggestive、靠多轮/更多窗口累积」的诚实表述。

---

## 7. 影响结论的发现与阶段 B 建议

1. **OOF 是唯一泛化尺子，且当前功效极低**：三基线 OOF 0.54–0.57、MDE80 0.054–0.079；外部 split 用户 100% 重叠。阶段 B 一切候选裁决走 train OOF；OOT 只作最终一次 North Star 报告；不得用 OOT/test 的 Δ 宣称「泛化」。
2. **B1 的结构性弱点**（输入给 W3 taxonomy）：高频种子类目是 88% 覆盖的近常量且与 B2b 词袋共线（r 0.70–0.90）；有信息量的 `leak_site`（9 人）/`keylogger_monitor`（3 人）precision 1.0 但 recall 3–9%、覆盖率低于 0.5% 最小支撑。W3 设计 taxonomy 时：**候选必须过 Q1 重叠度门槛（Jaccard/包含度）并考虑覆盖率与最小支撑**；语义增量最可能在尾部 host（13 个种子 host 未进 Top-200 词袋即例证）。同时注意 `keylogger` 类目关键词规则在 train 只有 3 人命中，任何「语义召回」结论在 train OOF 上几乎不可能显著。
3. **大户审计通过、短窗记忆稳健**：基线增益/记忆均不依赖 top 1% 大户；in-sample 记忆即使在 25% 窗口（7.36M 事件）仍 ~1.0 → 记忆是 host 画像级别的，与窗长无关。阶段 B 对真实候选必须跑完整三问（`rsi.overlap_stats` + `exp_robustness` 的 Q2/Q3 脚手架已就绪）。
4. **窗口漂移是 test 读数的头号威胁**：1 个月窗把计数类特征 PSI 推到 9–16、压力测试 AUC 掉到随机；只有比率/份额/熵类稳定（PSI < 0.1，`events_per_active_day` 0.49）。报告与阶段 B：test 仅里程碑方向性确认；若必须比较，使用窗长归一化特征；OOT 与 train 同窗（8 个月）不受此影响。
5. **训练随机性噪声 ~0.02 ΔAUC**：同特征换 model seed 就能产生 +0.016/+0.021 的 OOF ΔAUC 与 MDE80 ≈ 0.033。阶段 B 报告每个接受门候选时建议附多 seed 敏感性（不修改冻结 seed=42 主协议）以免把训练噪声当增益。
6. **E1 退化、E2 预演未过**：B2b 教师 OOF 近随机使压缩闸门退化满足（详见 `reports/gates_compression.md`）；机械 E2 预演 ρ=0.221（p=0.085）未过且加单个二值标签反而略降 B1 OOF（详见 `reports/gates_calibration_surrogate.md`）。正式 E2/E3/E4/E5 均等 W3 落地后按 `docs/validation_plan.md` 执行；阶段 A 不把预演当正式结论。
7. **依赖状态（阶段 A 交付时）**：W3 的 `src/agentxgb/taxonomy.py`（02:49）与 `src/agentxgb/features.py`（02:51）刚开始落地；`scoring / miner / loop` 与 `docs/growth.md` 尚未出现（`run_gates status`: taxonomy/features=True，其余 False）→ 阶段 A 未等待、未运行 E2–E5；骨架与可复用函数已就绪（`rsi.check_gates / spearman_calibration / meta_layer_eval`、`run_growth_validation.gate_report_for_pair`），未以 surrogate 冒充正式闸门。协调者可在 W3 完成后派阶段 B。

---

## 8. 交付物与复现

| 产物 | 说明 |
|---|---|
| `docs/validation_plan.md` | 预注册验证方案（假设 H1–H6、E1–E6、判据、诚实边界、预算） |
| `src/agentxgb/rsi.py` | G1–G5 门、压缩三档、重叠统计、Spearman 校准、元层 LOO 评估（纯函数） |
| `tests/test_rsi.py` | rsi 单测（12 项，全过） |
| `experiments/features.py` | 与 W1 逐位一致的事件流特征构造（W1 parity max|diff| 8.9e-16） |
| `experiments/common.py` | 常量、折、OOF、特征缓存、时间窗过滤 |
| `experiments/exp_robustness.py` | E6：本节全部读数 → `results/validation_stage_a.json` |
| `experiments/exp_compression.py` | E1 → `results/gates_compression.json` + `reports/gates_compression.md` |
| `experiments/exp_calibration_surrogate.py` | E2 机械预演 → `results/gates_calibration_surrogate.json` + `reports/gates_calibration_surrogate.md` |
| `experiments/run_gates.py` / `run_growth_validation.py` / `run_rsi.py` | 阶段 B 骨架（可运行 status/smoke；W3 装载点标 TODO） |
| `experiments/README.md` | 运行方式（`uv run python -m experiments.<module>`） |

```sh
uv run python -m experiments.exp_robustness --build-only   # ~12s（4 个特征变体 + parity 校验）
uv run python -m experiments.exp_robustness                # ~346s -> results/validation_stage_a.json
uv run python -m experiments.exp_compression               # ~52s  -> results/gates_compression.json
uv run python -m experiments.exp_calibration_surrogate     # ~37s  -> results/gates_calibration_surrogate.json
uv run pytest tests/test_rsi.py -q
```

**阶段 A 未读取 `test.flag` / `oot.flag`（0 次）；OOT 读取预算仍为 2 − 1 = 1 次（留给最终 Go/No-Go）。**
