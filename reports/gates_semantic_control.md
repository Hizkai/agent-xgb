# E3 · 语义分裂 vs 同基数非语义对照（正式）

> 生成：2026-12-20 · W4 · 指标协议 `docs/metrics.md` v1（冻结）· 种子 model=42 / bootstrap=20261220 · 运行 30.0s
> 预注册：`docs/validation_plan.md` §3.3；判据：`ΔG = G_sem − max(G_ctl, G_rand)` 的用户级 bootstrap 95% CI 下界 > 0。
> 数据纪律：只用 train（events + train flag）；**未读 `test.flag` / `oot.flag`**。
> 机器可读结果：`results/gates_semantic_control.json`；复现：`uv run python -m experiments.exp_e3_semantic_control`

## 1. 设置

- **main = B3**：B0 结构特征（22 列）+ W3 种子 taxonomy 标签特征（30 个 active 叶子 × 9 模板 × `all` = 270 列），共 292 列；冻结 XGB + 2 折 OOF（seed 42）→ **main OOF AUC = 0.5500**（与 E4 / W3 smoke 一致）。
- 残差 `g_i = p_i − y_i, h_i = p_i(1−p_i)`（`agentxgb.scoring.residuals`）。
- `G_ctl`：对照池内 host 按用户频次降序切**连续频次分位块**、并集用户数匹配候选各组基数；`G_rand`：随机 host 分组（200 次，均值）；对照按 `partition_gain`（各自与自身并集比）计分（W3 `same_cardinality_controls`，λ=1.0，γ=0）。
- 用户级 bootstrap：同一批重采样共享给 G_sem / G_ctl / G_rand，B=2000，seed=20261220。
- 报告两个 CI 下界：**预注册判据** = 百分位 95% CI 下界 `ci_low > 0`；**W3 严格门** = `ci_low_gate = min(percentile lower, normal-approx lower) > 0`（增益 `½G²/(H+λ)` 对 G 凸，bootstrap 分布整体上偏，故同时看正态近似下界）。
- Placebo（×200，K·T 校正，n_tests=16）作为廉价噪声底预筛。

## 2. 结果 A · 固定语义分裂（**无偏主检验**）

候选：`topic.cloud_storage`（10 hosts）→ `cloud_drive`（dropbox.com）/ `doc_sharing`（scribd.com, slideshare.net）/ `file_sharing`（4shared, fileserve, filesonic, filestube, mediafire, megaupload, yousendit）。
残差取自「移除父标签特征组后重训」的 B3（移除 9 列 `topic.cloud_storage__*`，OOF AUC = 0.5639）。

| 量 | 值 |
|---|---|
| 父命中用户 / 子命中（cloud_drive / doc_sharing / file_sharing） | 1921（96.1%）/ 683（34.2%）/ 1472（73.6%）/ 1669（83.5%） |
| `G_sem = G_split` | **36.561**（parent_score 27.588 → children_score 64.149，m=3） |
| `G_ctl`（父内 host 频次分位块，同基数） | 35.369（ctl hosts: `dropbox.com` / `mediafire,megaupload,filesonic` / `slideshare,yousendit,scribd`） |
| `G_rand`（200 随机 host 组）×均值 / q95 | **39.645** / 46.648 |
| **`ΔG = G_sem − max(G_ctl, G_rand)`** | **−3.084**（语义分裂甚至低于随机 host 分组的均值） |
| bootstrap 95% CI（percentile） | **[−28.642, +0.650]** |
| 正态近似 95% CI | [−17.997, +11.830]（SE 7.609） |
| `ci_low_gate`（严格门） | −28.642 |
| Placebo（×200） | p = 0.005，null_q_corr = 11.191 → gain 36.561 > 噪声底（过 placebo 预筛） |
| **预注册门（CI 下界 > 0）** | **未通过（CI 含 0，点估计为负）** |
| W3 严格门 | 未通过 |

**判读**：这是无选择偏差、唯一可作干净检验的语义分裂。它在 placebo 噪声底之上（p=0.005，说明「切得更细」确有增益），但**没有赢过同基数的 host 频次分位对照，也没有赢过随机 host 分组的均值**；ΔG 的 CI 含 0。**H3 在无偏候选上失败**：不能声称「语义分裂有用」。

## 3. 结果 B · 异质性分裂与窄矿工派生候选（**有选择偏差，仅作对照**）

- **异质性分裂（W3 `heterogeneity_candidates`）**：在 B3 残差上（min_users=10、min_set_size=2、max_per_tag=1）得到 **0 个**候选 → 无可评估项。
- **窄 miner 派生候选**（B3 残差上 `mine_candidates`：mhr=0.20 top-8 + mhr=0.10 top-4，去重后 10 个；选择偏差：候选本身是在同一批残差上搜出来的）：

| 候选（hosts） | n | G_sem | G_ctl | G_rand | ΔG | percentile CI | 正态 CI 下界 | ci_low_gate | placebo p |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| backpage.com, rotoworld.com | 385 | 44.48 | 4.78 | 16.09 | +28.39 | **[+5.94, +62.71]** | −0.86 | −0.86 | 0.005 |
| backpage, hollywoodreporter, metacafe, mgid, php.net | 392 | 42.15 | 5.33 | 16.21 | +25.94 | **[+3.16, +57.61]** | −2.57 | −2.57 | 0.005 |
| bitly, citi, hollywoodreporter, php.net, rotoworld | 382 | 37.59 | 19.03 | 16.05 | +18.55 | [−11.37, +48.16] | −10.06 | −11.37 | 0.005 |
| bitly, fileserve, mgid | 393 | 33.25 | 15.21 | 16.19 | +17.06 | [−10.43, +46.69] | −11.61 | −11.61 | 0.005 |
| backpage, bitly, citi | 389 | 31.99 | 6.11 | 15.81 | +16.18 | [−4.42, +46.24] | −9.25 | −9.25 | 0.005 |
| bing, rotoworld | 374 | 29.02 | 12.50 | 15.56 | +13.46 | [−7.83, +38.88] | −9.42 | −9.42 | 0.005 |
| custhelp, rotoworld | 174 | 17.78 | 2.33 | 18.29 | −0.52 | [−18.80, +21.70] | −20.18 | −20.18 | 0.005 |
| hollywoodreporter, metacafe, mgid, php.net | 181 | 17.54 | 18.10 | 18.17 | −0.64 | [−24.27, +14.77] | −19.86 | −24.27 | 0.015 |
| harris, php.net, tudou | 196 | 15.53 | 3.42 | 16.39 | −0.86 | [−18.53, +21.12] | −20.15 | −20.15 | 0.005 |
| hollywoodreporter, indiatimes, php.net | 198 | 15.38 | 1.31 | 15.81 | −0.43 | [−16.94, +21.48] | −19.42 | −19.42 | 0.010 |

**汇总**：placebo 过 9/10；**percentile CI 下界 > 0 仅 2/10**（`backpage+rotoworld`、`backpage+hollywoodreporter+metacafe+mgid+php.net`）；**严格门 `ci_low_gate > 0` 为 0/10**（这两个候选的正态近似下界分别为 −0.86 / −2.57，即下界仅因凸性上偏而过零）；且它们是在同一残差上束搜索出来的（选择偏差；候选的 host 组合跨品类，没有可审计的语义，DSH namer 同样弃权）。

## 4. 判定与含义

| 判据 | 结果 |
|---|---|
| 预注册：无偏固定语义分裂的 ΔG CI 下界 > 0 | **未通过**（ΔG −3.08，CI [−28.64, +0.65]） |
| 预注册：任意候选 CI 下界 > 0 | 仅 2/10 有选择偏差的 miner 候选（percentile 口径） |
| W3 严格门（min(percentile, normal) > 0） | **0/11 通过** |
| 总体 `supported` | **False** |

**结论**：**H3「语义分裂赢过同基数非语义对照」在无偏检验上不成立**。可安全宣称的只有：
1. 分裂本身显著超过 placebo 噪声底（语义分裂与 host 频次分位块都显著高于随机置换零分布）——但这不是「语义」的证据，任何切分都会过；
2. 种子层唯一的语义分裂（云存储 → 云盘/文档/文件分享）的残差增益**不高于**同基数频次分位桶与随机 host 分组的均值；
3. 有选择偏差的窄 miner 候选在 percentile CI 口径下 2/10 过线，但在正态近似下界/严格门下 0/10，且它们跨品类无共同语义（不能用「语义有用」解释）。

按 method §5.6 / `docs/validation_plan.md` §3.3：语义的剩余价值只能定位为**省人力 / 可解释 / 合规**的工程价值，不是可证明的预测增量。

**诚实边界**：种子 taxonomy 只定义了 `topic.cloud_storage` 这一组语义分裂子节点（单个分裂是 illustrative，预注册判据需多候选一致；这里只有 1 个无偏分裂 + 10 个有偏派生候选）；B3 主模型 train OOF 近随机（0.5500），残差近似标签，矿工偏向跨品类宽集合；异质性候选在 B3 残差上为 0 个。**未读 test/oot flag**；未改任何冻结阈值。
