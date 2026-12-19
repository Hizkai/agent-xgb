# E2 · 校准闸门（正式）：Spearman(残差增益, 重训 ΔAUC)

> 生成：2026-12-20 · W4 阶段 B · 指标协议 `docs/metrics.md` v1（冻结）· 种子 model=42 / bootstrap=20261220 · 运行 882.3s
> 预注册：`docs/validation_plan.md` §3.2；判据：**Spearman ρ > 0 且单侧置换 p < 0.05**（置换 10000 次；候选级 bootstrap 2000 次；seed=20261220）。
> 数据纪律：只用 train（events + train flag）；**未读 `test.flag` / `oot.flag`**。
> 机器可读：`results/gates_calibration.json`；复现：`uv run python -m experiments.exp_e2_calibration`

## 1. 结论速览

| 口径 | n | Spearman ρ | 单侧置换 p | 候选 bootstrap 95% CI | 判据通过？ |
|---|---:|---:|---:|---|---|
| **primary = nested（无偏，主判据）** | 42 | **−0.1166** | **0.7716** | [−0.4401, +0.2118] | **否** |
| oof parallel（有选择偏差，并列对照） | 42 | **+0.4392** | 0.0019 | [+0.1246, +0.7110] | 是（**不可采信**） |
| ├ mined-only nested (31) | 31 | −0.0641 | 0.6339 | [−0.4145, +0.3057] | 否 |
| ├ mined-only oof (31) | 31 | +0.6761 | 0.0001 | [+0.4103, +0.8548] | 是（有偏） |
| └ fixed-semantic-only (11) | 11 | +0.5818 | 0.0378 | [−0.0563, +0.9079] | 边界/仅 suggestive（CI 含 0，n 小） |

**正式判定：E2 预注册闸门未通过**（primary nested：ρ 为负、p=0.77）。**残差增益未被证明能排序「未见用户」上的重训 ΔAUC → 路线 B 的便宜粗筛不合法**（method §7 / validation_plan §3.2 的「不成立」分支：退回昂贵重训评估或转路线 A）。

**关键发现（选择偏差的又一实证）**：同一批 42 个候选，把 G 与 ΔAUC 放回「挖掘用的同一批用户」上算（oof）得到 ρ=+0.44（p=0.0019，看似通过）；换成**用户不相交的 nested 口径**（G 在挖掘半集 H 上、ΔAUC 在未触碰的另半集 E 上）后 ρ=−0.12（p=0.77）。同一批 mined 候选从 +0.676 反转到 −0.064。**oof 的正相关来自信息重叠（候选在 H 上搜出、G 与 ΔAUC 又都在含 H 的全集上算），不是可迁移的校准。** 这与 W3 §7.1 的选择偏差审计（loop-style +0.074 vs nested +0.026）方向一致。

## 2. 设置（预注册）

- **main = B1**（B0 + 5 个场景种子规则的 4 类特征，42 列；train OOF AUC **0.5658**；n=2000，正例 99）。
- 残差：`g_i = p_i − y_i, h_i = p_i(1−p_i)`；`G_tag = ½·G²/(H+λ)`（λ=1.0；`G_split` 用移除父特征组后的残差，`scoring`）。
- **候选池（42 个，确定性、不看 flag）**：
  1. **31 个窄矿工候选**（W3 `miner.mine_candidates`，在两个 train 半集上分别挖；每半集 `(max_hit_rate, top_n)` = (0.20, 8) / (0.15, 4) / (0.10, 4)；去重 1 个；覆盖 7.6%–20.0%；host 集合为 2–6 个跨品类 host）；
  2. **10 个固定语义种子标签**（active 种子叶子中排除已并入 main 的 B1 等价 5 类、排除覆盖 >0.95 的近常量：`intent.job_hunt`、`topic.auto`、`topic.employer_defense`、`topic.food_dining`、`topic.gaming`、`topic.government`、`topic.local_directory`、`topic.realestate`、`topic.shipping`、`topic.torrent`；覆盖 32.7%–92.9%——种子 taxonomy 无法提供 0.5–20% 的语义标签，这是数据事实的偏移）；
  3. **1 个固定语义分裂**：`topic.cloud_storage` → `cloud_drive` / `doc_sharing` / `file_sharing`（`G_split`；覆盖率 96.1%；移除 B1 的 `cloud_upload_*` 4 列残差）。
- **nested（primary，无偏）**：两半集 H=fold0/1 的验证半（各 1000 用户，49/50 正例；inner OOF AUC 0.5547 / 0.5519）与 E=另一半。mined 候选：在 H 上用 inner-OOF 残差挖出 + 算 G_tag；主模型与 main+候选特征（W3 固定模板库 9 模板 × `all`）都在 H 上拟合，在未触碰的 E 上打分（paired_delta，B=2000）→ ΔAUC。固定语义候选（不看标签选）：G 取两半 inner-OOF 残差的平均，ΔAUC 取标准 2 折 OOF 配对比较（每个用户由在另一半训练的模型打分，无偏）。
- **oof parallel（有偏对照）**：G 用全 train B1 OOF 残差、ΔAUC 用全 train 2 折 OOF 重训。
- 每候选都调 `agentxgb.evaluation.paired_delta`（B=2000，seed 20261220，candidate − main）。

## 3. 候选与读数

### 3.1 ΔAUC 分布（42 候选）

| 组 | n | ΔAUC 均值 | sd | min | max | 正例数 |
|---|---:|---:|---:|---:|---:|---:|
| mined nested（primary） | 31 | −0.00428 | 0.01095 | −0.0258 | +0.0188 | 8/31 |
| mined oof（对照） | 31 | −0.00374 | 0.00885 | −0.0186 | +0.0168 | 8/31 |
| fixed semantic（primary=oof） | 11 | −0.00043 | 0.01534 | −0.0344 | +0.0162 | 5/11 |

- 往 B1 加任何一个候选特征，OOF ΔAUC 的均值都略为负（加单个标签特征主要引入方差/列采样扰动）；Δ 的 sd 仅 0.009–0.015，而 B1 OOF 的实测 MDE80 ≈ 0.054——**这些 Δ 几乎全部落在噪声内**。
- mined 的高 G 候选并不对应正 ΔAUC：例如 `G_primary=10.78`（eversave/local/php.net，cov 18.9%）的 nested ΔAUC **−0.0247**；`G=10.32`（backpage/eversave/php.net）ΔAUC +0.0149；`G=8.74/8.31`（centurylink… / eversave…）ΔAUC −0.0026 / −0.0086。

### 3.2 固定语义候选（11）

| 候选 | 覆盖 | G_primary(半集均值) | G_oof(全集) | ΔAUC (2-fold OOF) |
|---|---:|---:|---:|---:|
| intent.job_hunt | 0.328 | 1.286 | 2.844 | **+0.0112** |
| topic.auto | 0.706 | 1.029 | 5.066 | −0.0045 |
| topic.employer_defense | 0.327 | 1.292 | 2.848 | −0.0018 |
| topic.food_dining | 0.521 | 0.386 | 2.807 | −0.0112 |
| topic.gaming | 0.929 | 0.674 | 3.591 | **+0.0128** |
| topic.government | 0.787 | 1.034 | 3.452 | −0.0005 |
| topic.local_directory | 0.881 | 0.594 | 3.111 | −0.0141 |
| topic.realestate | 0.809 | 1.713 | 6.914 | +0.0063 |
| topic.shipping | 0.589 | 0.796 | 1.553 | −0.0344 |
| topic.torrent | 0.742 | 1.230 | 4.938 | **+0.0151** |
| split:topic.cloud_storage | 0.961 | 1.658 | 2.855 | **+0.0162** |

- 固定语义子集的 ρ=+0.582、p=0.038，但 n=11、bootstrap CI [−0.056, +0.908] 含 0，且 9/10 标签覆盖 >0.5（近似常量、彼此高度共线）→ 只能记为 **suggestive**，不能救回主判据。
- 唯一有真实语义区分度且路径级的 `intent.job_hunt`（覆盖 32.8%）ΔAUC +0.0112，仍远低于 MDE80 0.054。

### 3.3 DSH namer probe（真实调用，缓存未命中）

对 top-5 唯一 narrow mined 候选（按半集 gain 取前 5：eversave/local/php/results-page/tudou 等）调用真实 DSH namer（`agentxgb-namer` preset，DeepSeek-Flash high）：
**5 次真实调用，5/5 abstain，0 ok，0 error**（每次 ~2.5–4s）。弃权理由均指出 host 集合跨品类（优惠券/本地目录/开发文档/视频娱乐/分类信息/成人广告敏感类目等），无共同可审计语义；按 method §5.5「命名失败即丢弃」，这些候选无一名可进入 shadow。与 W3 smoke（0/5）及 E4 真实循环（0/6）一致。

## 4. 判定与含义

| 判据（validation_plan §3.2） | 结果 |
|---|---|
| **primary nested：ρ > 0 且单侧置换 p < 0.05** | **未通过**（ρ = −0.1166，p = 0.7716，CI [−0.440, +0.212]） |
| oof parallel（参考，不采信） | ρ = +0.4392，p = 0.0019（选择偏差导致的虚高） |
| 分候选组 nested（mined / fixed） | mined ρ −0.064（否）；fixed ρ +0.582 p=0.038 但 CI 含 0（仅 suggestive） |

**含义（method §7 / §8 未决假设 1）**：「残差增益与重训 ΔAUC 的 Spearman 秩相关」——所有生长路线的共同前提——**在本数据、本候选池上未成立**（无偏 nested 口径）。因此：
1. 不能把 `G_tag`/`G_split` 当作「便宜且可信的粗筛」用于预测未见用户上的 ΔAUC；在 no 的情况下，要么退回**昂贵重训评估**（每个候选都 nested 重训），要么转路线 A（可读替身；但 E1 也因教师近随机退化，见 `reports/gates_compression.md`）。
2. oof 口径的显著正相关（ρ=0.68 mined）是**信息泄漏型伪相关**：同一批用户既挖候选又算 G、算 ΔAUC；它不是可迁移的预测器。这与 coordinator 的提醒、W3 §7.1 选择偏差审计一致。
3. 若未来要在更大样本/更多同质语义候选上重测 E2：应只采信 **nested**；候选池需要更多「真实语义区分度」的窄标签（种子 taxonomy 的 30 个 topic 几乎都是 33%–100% 覆盖的宽类目）；并预期需 ~2–3× 样本才有机会检出 0.02 级 ΔAUC（见阶段 A 功效表）。

**诚实边界**：候选池 42 个中 31 个是窄 miner 候选（覆盖 7.6–20%），固定语义标签覆盖 32.7–96.1%（偏离预注册理想的 0.5–20%，因种子 taxonomy 在 CERT 上没有更窄的语义类目）；main B1 OOF 近随机（0.5658）使 ΔAUC 普遍落在噪声内；每候选 ΔAUC 用 paired_delta B=2000；Spearman 置换 10000 次 / 候选 bootstrap 2000 次（seed=20261220）；**未改任何冻结阈值**；**未读 test/oot flag**。
