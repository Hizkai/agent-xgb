# CANDIDATE_SEARCH_2 — Round 3：D1 补齐 + 「高 D1 / 好 U」候选搜索

> 生成：2026-12-20 · 作者：C2（EDA / Data Sleuth）
> 协议：`docs/campaign/PROTOCOL_V2.md` + `PROTOCOL_V2.1.md`（发现通道 U / D3 / D1；**未读 oot flag，未读 oot 事件**）
> 代码：`experiments/campaign/r3_d1.py`、`experiments/campaign/r3_u.py`
> 结果：`results/campaign/r3_d1.json`、`results/campaign/r3_u.json`
> 基线参照：`reports/campaign/BASELINE_FREEZE.md` / `results/campaign_v2_baseline_freeze.json`（read2；最强基线 = **B2c-tuned**，T2 0.9939；U 最强基线 = **B0** 0.6058；D1 最高基线 = **B2ch** 0.9117）
> 未修改 C4 文件（仅 import `c4_baseline_freeze` / `freeze_features` / `model1_*` 函数）。

## 0. 结论速览（TL;DR）

1. **D1 补齐完成**（两切点，全部 2000 train 用户、fit 早窗 → score 晚窗，label = train 全窗 flag）：
   - `all_base`：main **0.9641** / sens **0.9818**（vs B2c-tuned +0.0949 [+0.0661,+0.1249] / +0.0076）
   - `all_base+hist`：main **0.9726** / sens **0.9839**（vs B2c-tuned +0.1034 [+0.0758,+0.1323] / +0.0097）
   - `struct`：0.7033 / 0.7207（与 baseline freeze 逐位一致）
   - 基线 B0 / B1 / B2b / B2c / B2ch / B2c-tuned 全部逐位复现 baseline freeze（见 §1）。
   - **注意**：`all_base` / `all_base+hist` 的 D1 是「用 Round-1 train-fit 的 host/path 词表/IDF/SVD 重建」（非 fold-local，且本身 U 被 baseline freeze 标为 exploratory_vocab_bias）；因此 D1 高分不能直接过 A 门，须先按 v2.1 §4.4 重建 fold-local 版本。
2. **有候选通过 A1（D1 主切点 vs 冻结最强基线 B2c-tuned）**：
   - `struct+hist_full`：D1 main **0.9166**，Δ **+0.0474 [+0.0146, +0.0809]**（MDE80 0.0490）→ **过 A1**；且 D1 已接近/略高于 B2ch 0.9117（Δ +0.0049 [−0.0252,+0.0344]）。
   - `struct+seed+hostbag+hist`：D1 main 0.9094，Δ **+0.0402 [+0.0183, +0.0618]** → 过 A1。
   - `B2ch+struct`：D1 main 0.8985，Δ **+0.0293 [+0.0103, +0.0481]** → 过 A1。
   - 这三个在 U（seed42）相对 B2c-tuned 也过 A2/A3（均 ΔAUC > 0.049、CI 下界 > 0；ΔAP/R@5% CI 下界均 > 0）。
   - **但都不是「稳定」候选**：D1 敏感性切点（2010-04-30）全部转负（`struct+hist_full` 0.8883 vs 0.9742 = **−0.0859**；`struct+seed+hostbag+hist` −0.0113；`B2ch+struct` −0.0078），两切点不同号；且 U 都**低于 `struct`**（0.6294 / 0.6192 / 0.6169 vs 0.6541），相对 U 最强基线 B0 的 A2 非劣（CI 下界 ≥ −0.02）也**不过**（CI 下界 −0.030/−0.041/−0.043）。
   - `struct+seed+hostbag` 只差一点：D1 main 0.8724，Δ +0.0032，但 CI 下界 **−0.0170**（未过 A1 的 −0.01）；U 0.6154 仍低于 struct。
3. **为什么 B2ch D1 0.9117 最高**：分解为 B0 0.6349 → B1（+seed）0.6759 → B2b（+top-200 host bag）**0.8587** → B2c 0.8614 → B2ch（+as-of history）**0.9117**。主要驱动是 **host bag（+0.224）** 和 **完整 history 块（+0.050）**，其中 history 的 host 特定部分与 base 部分有协同（单独 `hist_base` +0.0；单独 `hist_host` +0.022；完整 history +0.050）。对 `struct` 同样：`struct+hist_full` 0.9166 vs `struct+hist_base` 0.7417 → **host 特定历史（fit 半窗的 host 袋/衰减使用）** 是 D1 提升的核心；这是已知用户画像记忆，不是新用户泛化。
4. **U 比较补齐**（B=2000，用户整簇 bootstrap）：
   - `struct − B0`：ΔAUC **+0.0484 [+0.0135, +0.0876]**，SE/MDE80 = 0.0526 → **CI 排除 0，但 Δ < MDE80（0.0484 < 0.0526）**，严格按 L3 判据（CI>0 且 Δ ≥ MDE80）**未达显著**，记 suggestive。
   - `struct − B2c-tuned`：Δ **+0.0871 [+0.0294, +0.1403]**，MDE80 0.0813 → Δ > MDE80，过相对 B2c-tuned 的 L3 门槛；但 B2c-tuned 是 T2 最强基线，不是 U 最强基线。
   - `B0 − B2c-tuned`：Δ +0.0387 [−0.0094, +0.0850]，MDE80 0.0665（不显著）。
5. **推荐**：没有「D1 稳定过门 + U 不劣于 B0/struct」的干净候选。若协调者要在 read3 冻结一个候选，**首选 `struct+hist_full`**（合规、A1 过、D1 接近 B2ch、A2/A3 对 B2c-tuned 过），但必须披露：D1 敏感性切点崩（−0.0859）、U 低于 struct/B0、A2 对 B0 不过、机制是已知用户历史画像而非新用户泛化；次选 `struct+seed+hostbag+hist` / `B2ch+struct`（D1 更低、sens 也负）。**不建议**把 `all_base`/`all_base+hist` 直接送 A 门（vocab-bias，U 低于 struct，all_base+hist A2 对 B2c-tuned 也不过）；**也不建议**把 `struct+hist_base` 当 D1 候选（D1 0.7417 远低，虽 U 最接近 struct 0.6391）。

---

## 1. D1 补齐（两切点；fit 早窗 → score 晚窗）

### 1.1 设置

- 协议：`PROTOCOL_V2 §3.4`；`cut=2010-06-30`（主）和 `2010-04-30`（敏感性），label = train 全窗 flag（2000 行 / 99 正例）。C4 D1 口径：X_fit/X_score 都对齐 2000 个 train 用户（晚窗缺席用户的特征为 NaN，仍参与评估）——与 baseline freeze 完全一致。
- 基线 B0/B1/B2b/B2c/B2ch/B2c-tuned 用 `campaign.temporal_proxy` + `HistoryBuilder`（fold/half-local 词表）构造；`struct` 用 `model1_features.structural_features(events=...)`。
- `all_base` / `all_base+hist`：**重建** = `M1F.structural_features`（st_）+ `M1F.host_features`（ho_）+ `M1F.path_features`（pa_）+ `C._b1_from_events`（se_）；`all_base+hist` 再加 `M1R.build_asof_history_features` 的 hs_（fit 行全 NaN；score 行用 fit 半窗历史）。
  - **合规披露**：host/path 块使用 `HostStats`/`PathStats`（Round-1 train-fit 词表/IDF/SVD），不是 half-local；`PathIndex` 已限制为 train+test（不读 oot 事件）。因此 `all_base`/`all_base+hist` 的 D1 仅作「补齐参考」，不能进 A 门（v2.1 §4.4）。
- 验证：本脚本的 B0/B1/B2b/B2c/B2ch/B2c-tuned/struct 与 `BASELINE_FREEZE §4` **逐位一致**（例如 0.6349/0.6759/0.8587/0.8614/0.9117/0.8692/0.7033）。

### 1.2 D1 两切点结果（AUC / AP / R@5%）

| 模型 | nf | main AUC (06-30) | main AP | main R@5% | sens AUC (04-30) | sens AP | sens R@5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 22 | 0.6349 | 0.1184 | 0.111 | 0.6947 | 0.1667 | 0.242 |
| B1 | 42 | 0.6759 | 0.1382 | 0.192 | 0.7526 | 0.1686 | 0.242 |
| B2b | 222 | 0.8587 | 0.3322 | 0.313 | 0.9782 | 0.7490 | 0.657 |
| B2c | 242 | 0.8614 | 0.3289 | 0.333 | 0.9713 | 0.7234 | 0.687 |
| **B2ch** | 719 | **0.9117** | 0.4687 | 0.475 | 0.9687 | 0.7513 | 0.717 |
| **B2c-tuned ★** | 242 | 0.8692 | 0.3388 | 0.374 | **0.9742** | 0.7157 | 0.657 |
| struct | 48 | 0.7033 | 0.1622 | 0.192 | 0.7207 | 0.1364 | 0.212 |
| all_base ⚠ | 1464 | **0.9641** | 0.6978 | 0.545 | **0.9818** | 0.8381 | 0.717 |
| all_base+hist ⚠ | 1486 | **0.9726** | 0.7701 | 0.747 | **0.9839** | 0.8562 | 0.758 |
| B2c+hist_base（诊断） | 299 | 0.8597 | 0.3646 | 0.333 | 0.9709 | 0.7329 | 0.667 |
| B2c+hist_host（诊断） | 662 | 0.8831 | 0.3961 | 0.434 | 0.9677 | 0.7132 | 0.667 |
| struct+seed | 68 | 0.7358 | 0.1811 | 0.192 | 0.7546 | 0.1377 | 0.192 |
| struct+hostbag | 248 | 0.8641 | 0.2994 | 0.323 | 0.9663 | 0.6880 | 0.606 |
| struct+seed+hostbag | 268 | 0.8724 | 0.3666 | 0.424 | 0.9696 | 0.7268 | 0.636 |
| struct+hist_base | 105 | 0.7417 | 0.1818 | 0.192 | 0.7239 | 0.1597 | 0.222 |
| struct+hist_full | 525 | **0.9166** | 0.4831 | 0.465 | 0.8883 | 0.4338 | 0.434 |
| struct+seed+hist_base | 125 | 0.7583 | 0.2085 | 0.212 | 0.7752 | 0.1817 | 0.253 |
| struct+seed+hostbag+hist | 745 | **0.9094** | 0.4634 | 0.505 | 0.9629 | 0.7214 | 0.646 |
| B2ch+struct | 767 | 0.8985 | 0.4503 | 0.455 | 0.9664 | 0.7230 | 0.667 |

### 1.3 D1 主切点配对 Δ（B=2000，vs B2c-tuned 与 B2ch）

| 比较 | ΔAUC | 95% CI | SE_Δ | MDE80 | ΔAP | ΔR@5% |
|---|---:|---|---:|---:|---:|---:|
| **all_base − B2c-tuned** | +0.0949 | [+0.0661, +0.1249] | 0.0150 | 0.0421 | +0.3590 | +0.172 |
| **all_base+hist − B2c-tuned** | +0.1034 | [+0.0758, +0.1323] | 0.0145 | 0.0407 | +0.4313 | +0.374 |
| all_base − B2ch | +0.0524 | [+0.0271, +0.0792] | 0.0133 | 0.0373 | +0.2291 | +0.071 |
| all_base+hist − B2ch | +0.0609 | [+0.0373, +0.0851] | 0.0124 | 0.0348 | +0.3013 | +0.273 |
| struct − B2c-tuned | −0.1659 | [−0.2253, −0.1089] | 0.0297 | 0.0832 | −0.1766 | −0.182 |
| struct+seed − B2c-tuned | −0.1334 | [−0.1835, −0.0824] | 0.0260 | 0.0728 | −0.1577 | −0.182 |
| struct+hostbag − B2c-tuned | −0.0052 | [−0.0278, +0.0167] | 0.0114 | 0.0319 | −0.0394 | −0.051 |
| struct+seed+hostbag − B2c-tuned | +0.0032 | [−0.0170, +0.0237] | 0.0103 | 0.0289 | +0.0278 | +0.051 |
| struct+hist_base − B2c-tuned | −0.1275 | [−0.1807, −0.0767] | 0.0270 | 0.0757 | −0.1570 | −0.182 |
| **struct+hist_full − B2c-tuned** | **+0.0474** | **[+0.0146, +0.0809]** | 0.0175 | 0.0490 | +0.1443 | +0.091 |
| struct+hist_full − B2ch | +0.0049 | [−0.0252, +0.0344] | 0.0154 | 0.0431 | +0.0144 | −0.010 |
| struct+seed+hist_base − B2c-tuned | −0.1110 | [−0.1583, −0.0652] | 0.0237 | 0.0663 | −0.1303 | −0.162 |
| **struct+seed+hostbag+hist − B2c-tuned** | **+0.0402** | **[+0.0183, +0.0618]** | 0.0112 | 0.0314 | +0.1246 | +0.131 |
| struct+seed+hostbag+hist − B2ch | −0.0023 | [−0.0201, +0.0134] | 0.0086 | 0.0240 | −0.0053 | +0.030 |
| **B2ch+struct − B2c-tuned** | **+0.0293** | **[+0.0103, +0.0481]** | 0.0096 | 0.0269 | +0.1115 | +0.081 |

**A1 门槛**（main 点估计 > 0 且 CI 下界 > −0.01）：`all_base`、`all_base+hist`（⚠vocab-bias）、`struct+hist_full`、`struct+seed+hostbag+hist`、`B2ch+struct` 过；`struct+seed+hostbag` 点 +0.0032 但 CI 下界 −0.0170 不过；其余不过。

**D1 敏感性切点（vs B2c-tuned 点差）**：all_base +0.0076、all_base+hist +0.0097；struct+hist_full **−0.0859**；struct+seed+hostbag+hist −0.0113；B2ch+struct −0.0078；struct+seed+hostbag −0.0046；struct+hostbag −0.0079；struct −0.2535。**除 all_base/all_base+hist 外，所有合规候选两切点不同号**。

---

## 2. 为什么 B2ch D1 0.9117 最高？（分解 + 迁移）

| 增量 | main AUC | Δ vs 上一行 / 参照 |
|---|---:|---:|
| B0 | 0.6349 | — |
| B1 = B0 + seed | 0.6759 | +0.0410（seed 规则弱） |
| B2b = B0 + top-200 host bag | 0.8587 | **+0.2238（host bag 是最大驱动）** |
| B2c = B0 + seed + host bag | 0.8614 | +0.0027（seed 在 host bag 之上几乎无增量） |
| B2ch = B2c + 完整 as-of history | **0.9117** | **+0.0503（history 第二驱动）** |
| B2c + hist_base | 0.8597 | −0.0017（非 host 的 base history 单独几乎无增益） |
| B2c + hist_host | 0.8831 | +0.0217（host 特定 history 单独有增益） |
| 完整 history（base+host） | 0.9117 | +0.0503（**base 与 host history 有协同/组合效应**） |
| struct | 0.7033 | — |
| struct+hist_base | 0.7417 | +0.0384（base history 对 struct 也弱） |
| struct+hist_full | **0.9166** | **+0.2133（对 struct 的 D1 增益主要来自 host 特定 history）** |

**解读**：

- B2ch 的 D1 高分不是「B2c 的语义/seed 特征强」，而是 **host 身份/画像（top-200 host bag）** + **fit 半窗的 host 历史（hist1/hist2_hostbag 与 90 天衰减 host 计数）**。这与 `DATA_AUTHENTICITY.md` 的合成结构一致：用户从固定的 6300-path 池抽路径、host 画像稳定，且 D1 的 fit/score 是**同一批 2000 个已知用户**——模型在记住用户。
- 把同样信号给 `struct`：`struct+hist_full` D1 **0.9166**（过 A1，且略高于 B2ch 的 0.9117，但差 +0.0049 CI [−0.0252,+0.0344]，不显著），`struct+seed+hostbag+hist` 0.9094，`B2ch+struct` 0.8985；但 U 均低于 `struct`（见 §3）。**历史/宿主信号能提高 D1，但代价是 U 下降**，与「历史强化已知用户识别、拉大 T2 与 U 差距」的预期一致。

---

## 3. U 轨：候选与基线（train+test 池 3910 行；C.user_folds 5 折 × 3 seeds；fold-local vocab）

### 3.1 U 结果（seed 42；整簇 95% CI）

| 模型 | seed42 AUC | 整簇 95% CI | AP | R@5% | train 行 AUC | test 行 AUC | 3-seed mean ± sd |
|---|---:|---|---:|---:|---:|---:|---:|
| B0（U 最强基线） | 0.6058 | [0.5494, 0.6593] | 0.0841 | 0.124 | 0.6128 | 0.5967 | 0.5940 ± 0.0239 |
| B2c-tuned（冻结最强基线★） | 0.5670 | [0.5137, 0.6243] | 0.0596 | 0.059 | 0.5746 | 0.5593 | 0.5737 ± 0.0127 |
| B2ch | 0.5656 | [0.5129, 0.6197] | 0.0594 | 0.059 | 0.5861 | 0.5412 | — |
| **struct** | **0.6541** | **[0.5976, 0.7073]** | **0.2346** | 0.211 | 0.6899 | 0.6119 | **0.6392 ± 0.0296** |
| struct+seed | 0.6248 | [0.5640, 0.6808] | 0.2271 | 0.205 | 0.6595 | 0.5841 | — |
| struct+hostbag | 0.6267 | [0.5678, 0.6861] | 0.1944 | 0.211 | 0.6504 | 0.5988 | — |
| struct+seed+hostbag | 0.6154 | [0.5538, 0.6762] | 0.1816 | 0.189 | 0.6546 | 0.5695 | 0.6256 ± 0.0149 |
| struct+hist_base | 0.6391 | [0.5813, 0.6951] | 0.2273 | 0.205 | 0.6854 | 0.5902 | — |
| struct+hist_full | 0.6294 | [0.5668, 0.6939] | 0.2306 | 0.232 | 0.6750 | 0.5841 | 0.6236 ± 0.0162 |
| struct+seed+hist_base | 0.6164 | [0.5563, 0.6747] | 0.2224 | 0.216 | 0.6491 | 0.5810 | — |
| struct+seed+hostbag+hist | 0.6192 | [0.5577, 0.6806] | 0.2075 | 0.211 | 0.6581 | 0.5748 | 0.6227 ± 0.0105 |
| B2ch+struct | 0.6169 | [0.5538, 0.6789] | 0.2032 | 0.211 | 0.6617 | 0.5674 | 0.6234 ± 0.0057 |

**U 结论**：`struct` 仍是 U 最强（0.6541；3-seed 0.6392）；所有新组合都低于 struct（0.615–0.639）；`struct+hist_base` 最接近（0.6391），其次 `struct+hist_full`（0.6294）。

### 3.2 U 配对整簇 Δ（seed42，B=2000，seed 20261220，重采样单位=用户群）

| 比较 | ΔAUC | 95% CI | SE_Δ | MDE80 | ΔAP [CI] | ΔR@5% [CI] |
|---|---:|---|---:|---:|---|---|
| **struct − B0** | **+0.0484** | **[+0.0135, +0.0876]** | 0.0188 | **0.0526** | **+0.1506 [+0.0931, +0.2049]** | **+0.086 [+0.0407, +0.1443]** |
| **struct − B2c-tuned** | **+0.0871** | **[+0.0294, +0.1403]** | 0.0290 | 0.0813 | +0.1750 [+0.1141, +0.2402] | +0.151 [+0.0948, +0.2198] |
| B0 − B2c-tuned | +0.0387 | [−0.0094, +0.0850] | 0.0237 | 0.0665 | +0.0245 [+0.0041, +0.0549] | +0.065 [+0.0059, +0.1206] |
| struct+seed+hostbag − B2c-tuned | +0.0484 | [+0.0113, +0.0891] | 0.0197 | 0.0551 | +0.1220 [+0.0679, +0.1794] | +0.130 [+0.0760, +0.2000] |
| struct+seed+hostbag − B0 | +0.0096 | [−0.0409, +0.0622] | 0.0264 | 0.0739 | +0.0975 [+0.0425, +0.1520] | +0.065 [+0.0057, +0.1366] |
| struct+hist_base − B2c-tuned | +0.0721 | [+0.0153, +0.1291] | 0.0293 | 0.0820 | +0.1677 [+0.1049, +0.2309] | +0.146 [+0.0821, +0.2135] |
| struct+hist_full − B2c-tuned | +0.0624 | [+0.0027, +0.1191] | 0.0292 | 0.0819 | +0.1710 [+0.1101, +0.2363] | +0.173 [+0.1067, +0.2429] |
| struct+hist_full − B0 | +0.0237 | [−0.0303, +0.0777] | 0.0277 | 0.0775 | +0.1466 [+0.0888, +0.2018] | +0.108 [+0.0529, +0.1699] |
| struct+seed+hostbag+hist − B2c-tuned | +0.0522 | [+0.0038, +0.0967] | 0.0235 | 0.0658 | +0.1479 [+0.0889, +0.2116] | +0.151 [+0.0904, +0.2105] |
| struct+seed+hostbag+hist − B0 | +0.0135 | [−0.0414, +0.0700] | 0.0278 | 0.0779 | +0.1235 [+0.0640, +0.1816] | +0.086 [+0.0259, +0.1455] |
| B2ch+struct − B2c-tuned | +0.0499 | [+0.0053, +0.0971] | 0.0232 | 0.0649 | +0.1436 [+0.0837, +0.2081] | +0.151 [+0.0904, +0.2159] |
| B2ch+struct − B0 | +0.0111 | [−0.0430, +0.0671] | 0.0279 | 0.0780 | +0.1192 [+0.0590, +0.1777] | +0.086 [+0.0225, +0.1539] |
| struct+hostbag − struct | −0.0275 | [−0.0722, +0.0186] | 0.0231 | 0.0647 | −0.0402 [−0.0701, −0.0084] | +0.000 [−0.0462, +0.0389] |
| struct+hist_full − struct | −0.0247 | [−0.0727, +0.0225] | 0.0245 | 0.0687 | −0.0040 [−0.0322, +0.0267] | +0.022 [−0.0180, +0.0575] |
| struct+seed+hostbag+hist − struct | −0.0349 | [−0.0830, +0.0148] | 0.0249 | 0.0697 | −0.0271 [−0.0576, +0.0042] | +0.000 [−0.0386, +0.0286] |
| B2ch+struct − struct | −0.0372 | [−0.0844, +0.0112] | 0.0249 | 0.0698 | −0.0314 [−0.0613, −0.0016] | +0.000 [−0.0398, +0.0352] |

**U 显著性判断（核心）**：

- 对 **U 最强基线 B0**：`struct − B0 = +0.0484 [0.0135, 0.0876]`，MDE80 = 0.0526；CI 下界 > 0，但点估计 **0.0484 < 0.0526 = MDE80**。按 PROTOCOL_V2 §6.3 的 L3 条件（CI 下界 > 0 且 Δ ≥ MDE80_U）**不算显著**，只能记 suggestive / 方向性（约 92% MDE80）。
- 对 **冻结最强基线 B2c-tuned**：`struct − B2c-tuned = +0.0871 [0.0294, 0.1403]`，MDE80 = 0.0813 → **过相对 B2c-tuned 的 L3 门槛**（Δ > MDE80 且 CI > 0）；但 B2c-tuned 在 U 上只有 0.5670，不是 U 最强基线。
- 其它候选：只有 `struct+seed+hostbag`、`struct+hist_base`、`struct+hist_full`、`struct+seed+hostbag+hist`、`B2ch+struct` 的 U 点估计 > B2c-tuned 且 CI 下界 > 0（对 B2c-tuned 过 A2/A3）；**但对 B0 的 A2 全部不过**（CI 下界 −0.030/−0.041/−0.043 < −0.02），且对 `struct` 全部为负（CI 含 0）。

---

## 4. A1–A3 判定汇总（对标两个参照）

> A1：D1 main Δ>0 且 CI 下界 > −0.01；A2：U seed42 整簇 ΔAUC CI 下界 ≥ −0.02；A3：U ΔAP CI 下界 ≥ −0.03 且 ΔR@5% CI 下界 ≥ −0.05。  
> 冻结最强基线 = **B2c-tuned**（协议唯一「最强基线」）；U 最强点估计基线 = **B0**（0.6058）；D1 最高基线 = **B2ch**（0.9117）。

| 候选（合规？） | D1 main Δ vs B2c-tuned [CI] | A1 | D1 sens Δ（点） | U vs B2c-tuned ΔAUC [CI] | A2/A3 vs B2c-tuned | U vs B0 ΔAUC [CI] | A2 vs B0 | U vs struct ΔAUC | 结论 |
|---|---:|---|---:|---|---|---|---|---|---|
| **struct+hist_full** | **+0.0474 [+0.0146,+0.0809]** | ✅ | **−0.0859** | +0.0624 [+0.0027,+0.1191] | ✅ (AP/R5 CI 全正) | +0.0237 [−0.0303,+0.0777] | ❌ (下界 < −0.02) | −0.0247 [−0.0727,+0.0225] | A1–A3 对 B2c-tuned 过；**不 stable、U 低于 struct/B0** |
| **struct+seed+hostbag+hist** | **+0.0402 [+0.0183,+0.0618]** | ✅ | −0.0113 | +0.0522 [+0.0038,+0.0967] | ✅ | +0.0135 [−0.0414,+0.0700] | ❌ | −0.0349 [−0.0830,+0.0148] | A1–A3 对 B2c-tuned 过；不 stable、U 低于 struct/B0 |
| **B2ch+struct** | **+0.0293 [+0.0103,+0.0481]** | ✅ | −0.0078 | +0.0499 [+0.0053,+0.0971] | ✅ | +0.0111 [−0.0430,+0.0671] | ❌ | −0.0372 [−0.0844,+0.0112] | A1–A3 对 B2c-tuned 过；不 stable、U 低于 struct/B0 |
| struct+seed+hostbag | +0.0032 [−0.0170,+0.0237] | ❌（CI 下界 < −0.01） | −0.0046 | +0.0484 [+0.0113,+0.0891] | ✅ | +0.0096 [−0.0409,+0.0622] | ❌ | 点差 −0.0387（0.6154 vs 0.6541） | 不过 A1；U 低于 struct |
| struct+hostbag | −0.0052 [−0.0278,+0.0167] | ❌ | −0.0079 | +0.0596 [+0.0211,+0.1003] | ✅ | — | — | −0.0275 [−0.0722,+0.0186] | 不过 A1 |
| struct+hist_base | −0.1275 [−0.1807,−0.0767] | ❌ | −0.2503 | +0.0721 [+0.0153,+0.1291] | ✅ | — | — | 0.6391 vs struct 0.6541（−0.015） | U 最接近 struct，但 D1 远低 |
| struct+seed | −0.1334 [−0.1835,−0.0824] | ❌ | −0.2196 | +0.0578 [+0.0024,+0.1117] | ✅ | — | — | −0.0293（0.6248 vs 0.6541） | 不过 A1 |
| struct（当前 main 初始=B2c-tuned） | −0.1659 [−0.2253,−0.1089] | ❌ | −0.2535 | +0.0871 [+0.0294,+0.1403] | ✅ | **+0.0484 [+0.0135,+0.0876]** | ✅（CI 下界 > −0.02） | — | U 最强；D1 远低 |
| all_base ⚠vocab-bias | +0.0949 [+0.0661,+0.1249] | ✅* | +0.0076 | +0.0333 [−0.0142,+0.0834] | A2 ✅ / A3 ✅ (AP +0.0435, R5 +0.0959 CI 下界) | — | — | U 0.6004 < struct | **不合规**；U 低于 struct；D1 重建非 half-local |
| all_base+hist ⚠vocab-bias | +0.1034 [+0.0758,+0.1323] | ✅* | +0.0097 | +0.0265 [−0.0208,+0.0747] | A2 ❌（下界 −0.0208 < −0.02）；A3 ✅ | — | — | U 0.5935 < struct | **不合规**；A2 对 B2c-tuned 不过（baseline freeze） |

> *`all_base`/`all_base+hist` 的 A1 只是描述性：按 v2.1 §4.4 其 host/path 词表/IDF/SVD 非 fold-local（U 读数已标 exploratory），不得进入 A 门/冻结；除非先做 fold-local 重拟合。

**「有没有同时 D1 过 A1 且 U 不劣/更好」的候选？**

- 若「U 不劣/更好」指对 **冻结最强基线 B2c-tuned**：有——`struct+hist_full`、`struct+seed+hostbag+hist`、`B2ch+struct` 都过 A1–A3（且 `struct+seed+hostbag` 只差 A1 的 CI 下界 0.007）。
- 若指对 **U 最强基线 B0** 或「U 不劣于 `struct`」：**没有**。这三个候选 U 点估计均低于 struct（0.6294/0.6192/0.6169 vs 0.6541），相对 B0 的 A2 CI 下界均 < −0.02；且三者的 D1 敏感性切点全部转负（不满足「D1 两切点同号」的 stability 标签）。
- 因此**没有「稳定且两侧都强」的候选**；是否存在可冻结候选取决于协调者对「对 B2c-tuned 的 A1–A3」与「stability/U 退步」的取舍（协议 §7.2：A1–A3 是接受门，稳定性标签是优先入池依据；最终冻结规则取 D1 main 最高的过门候选，若无 → 保持当前 main）。

---

## 5. 推荐（给 C1 / C4）

1. **read3 冻结建议（若无额外轮次）**：
   - 若必须从本轮候选中选一个进入 read3：**首选 `struct+hist_full`**（525 维）：
     - 合规（struct 无拟合统计量；HistoryBuilder 使用 fold-local vocab，严格 as-of；无 oot 暴露）；
     - D1 main 0.9166，vs B2c-tuned +0.0474 [+0.0146,+0.0809]，过 A1；D1 接近 B2ch（0.9117），Δ vs B2ch +0.0049 [−0.0252,+0.0344]；
     - U seed42 0.6294，vs B2c-tuned 过 A2/A3（Δ +0.0624 CI [+0.0027,+0.1191]，AP/R@5% CI 下界均 > 0）。
     - **必须披露**：D1 敏感性切点 −0.0859（两切点不同号）、U 低于 struct 0.6541 / B0 0.6058 的 A2 不过、机制=已知用户 host 历史画像（非新用户泛化）；read3 若 T2 ceiling 仍在，S1 仍不可达（这是 ceiling 分支问题，不是候选问题）。
   - 次选 `struct+seed+hostbag+hist`（D1 0.9094，Δ +0.0402）、`B2ch+struct`（0.8985，+0.0293），但 D1 与 U 都更低，不推荐优先。
   - **不建议**：`struct+hist_base`（D1 0.7417 远低，虽 U 0.6391 最接近 struct）；`struct+seed`（D1 0.7358）；`struct+hostbag`（D1 0.8641 未过 A1）；`all_base` / `all_base+hist`（vocab-bias + U 低于 struct；须先做 fold-local 重拟合）。
   - 若按「无稳定候选 → 保持当前 main」的保守路线：本轮可不冻结新候选，只报「无稳定候选，main 保持 B2c-tuned/或 struct（取决于协调者）」。注意 `struct` 自身 D1 不过 A1（0.7033 vs 0.8692），若以 struct 为 main 则其也不是最终候选（它是 Round-1 强 U 基线）。
2. **给 C4 的后续（若还有轮次）**：
   - 既然 host 历史是 D1 的真正驱动，而 U 需要结构特征，可探索**低容量历史摘要**：仅用 top-K host 的 fit 半窗计数/衰减（K 小）或 host 历史熵/新 host 比例，而不是完整 477 维 HistoryBuilder；目标是在 U 不跌破 0.62–0.63 的同时把 D1 推到 0.90+。
   - 若坚持使用 `all_base`/`all_base+hist` 的高 D1，必须先按 v2.1 §4.4 做 **fold-local host/path 词表/IDF/SVD**（当前 D1 重建也是 train-fit，不是 half-local；其 0.96–0.97 不可直接引用为合规证据）。
   - 对 `struct+hist_full`，建议检查 `hist_base` 与 `hist_host` 的交互（单独各弱、合成强）是否只是 fit 半窗的「已知用户识别」；若在 U 上无增量，T2 上的任何增益都将被视为 known-user memory。
3. **U 比较的记录口径**：若最终报告引 U 显著性，必须同时写 `struct − B2c-tuned`（+0.0871，过 L3）和 `struct − B0`（+0.0484，CI>0 但 < MDE80 0.0526，未过 L3）——不能只报前者把它说成「U 上相对最强基线显著」。

---

## 6. 复现与边界

```sh
uv run python -m experiments.campaign.r3_d1   # D1 两切点 + all_base/all_base+hist + 候选（~6 min）
uv run python -m experiments.campaign.r3_u    # U 候选 + struct vs B0 配对整簇 Δ（~13 min）
```

| 文件 | 内容 |
|---|---|
| `experiments/campaign/r3_d1.py` | D1 两切点：基线复现、all_base/all_base+hist 重建、历史/宿主分解、候选组合、main 配对 Δ |
| `experiments/campaign/r3_u.py` | U：C.user_folds × 3 seeds、fold-local hostbag + HistoryBuilder、候选 OOF、整簇配对 Δ |
| `results/campaign/r3_d1.json` | D1 全部 AUC/AP/R5 + paired deltas |
| `results/campaign/r3_u.json` | U seed42/多 seed + 全部 paired deltas |

**边界/披露**：

- **未读 oot flag/事件**：`r3_d1` 将 `M1F.PathIndex` 的 split 列表临时限定为 `("train","test")`（不读 oot 路径）；`r3_u` 只用 `train+test`；没有调用 `milestone_read`，没有 T2 数字。
- 未修改 C4/harness/PROTOCOL 文件；只 import `c4_baseline_freeze`、`freeze_features`、`model1_features`/`model1_run` 的函数与常量。
- `all_base` / `all_base+hist` 的 D1 是 Round-1 特征的半窗重建：host/path 词表/IDF/SVD 在 train 全窗拟合（非 half-local），PathIndex 限 train+test；D1 数字仅用于补齐全景，不可作为 A 门合规证据。
- D1 敏感性切点的 paired CI 未单独跑（只报点差）；A1 预注册只看 main cut。
- U 的 paired Δ 仅对列出的组合计算（B2c-tuned/B0/struct 参照），其它基线（B1/B2b/B2c/B2ch）按 baseline freeze 点估计引用；U 多 seed 仅对 key candidates 运行（见 `results/campaign/r3_u.json` 的 `multiseed`）。
- `struct+hist_full` 等候选的 U 下降与 D1 上升方向相反，提示 D1/U 的张力；若最终 read3 冻结 `struct+hist_full`，必须在最终报告披露其 U 退步与 D1 切点不稳定，不能把 D1 读数当作新用户泛化。
