# BASELINE FREEZE — PROTOCOL_V2.1 read_index=2（基线冻结 + 候选正式读数）

> 生成：2026-12-20T03:50:57+00:00 · 协议：PROTOCOL_V2 + PROTOCOL_V2.1 · metrics_version: v1 · read_index=2/3 (ledger `results/campaign_v2_read_ledger.jsonl`)
> 脚本：`experiments/campaign/c4_baseline_freeze.py` · 结果：`results/campaign_v2_baseline_freeze.json` · B_bootstrap=2000 · seeds: folds=[42, 20261220, 7], models=[42, 43, 44]

## 0. 摘要 / 机械判定

- **最强基线（预注册基线家族，T2 AUC seed42 最高，并列取特征更少者）= `B2c-tuned`**；T2 AUC = **0.9939**；冻结哈希 `dfb6c9a05c282721927d84e514db853e2da2526c9d1a74742e6bf066286aaef0`
- 家族 T2 AUC(seed42)：`B0` 0.8140 (nf=22)；`B1` 0.8658 (nf=42)；`B2b` 0.9928 (nf=222)；`B2c` 0.9886 (nf=242)；`B2ch` 0.9929 (nf=719)；`B2c-tuned` 0.9939 (nf=242)
- **Ceiling 条款分支判定**：AUC_base = 0.9939，headroom = 0.0061 → **分支 C**（触发阈值 0.97；先于 read2 写死于 PROTOCOL_V2.1 §3.2）
- 候选正式读数（seed42）：`struct` T2 0.9321, T1 0.6876；`all_base` T2 0.9898, T1 0.8930；`all_base+hist` T2 0.9916, T1 0.8846
- S1 预览（read2 中间 B=2000，非最终裁决；read3 用 B=5000 冻结候选确认）：
  - `struct`：Δ=-0.0618 [-0.0897, -0.0358], SE_Δ=0.0136, MDE80=0.0382, ρ_err=-10.057, branch=C, pass_S1_preview=False (degenerate_unreachable), abs_floor(≥0.90)_ok=True, S2_preview=True, S3_preview=False, S4_preview=False
  - `all_base`：Δ=-0.0041 [-0.0215, 0.0082], SE_Δ=0.0077, MDE80=0.0215, ρ_err=-0.664, branch=C, pass_S1_preview=False (degenerate_unreachable), abs_floor(≥0.90)_ok=True, S2_preview=True, S3_preview=True, S4_preview=False
  - `all_base+hist`：Δ=-0.0022 [-0.0159, 0.0082], SE_Δ=0.0062, MDE80=0.0173, ρ_err=-0.361, branch=C, pass_S1_preview=False (degenerate_unreachable), abs_floor(≥0.90)_ok=True, S2_preview=False, S3_preview=True, S4_preview=False
- **Ceiling / 退化判定说明（PROTOCOL_V2.1 §3.2）**：AUC_base = 0.9939 ≥ 0.97 → **分支 C** 触发；headroom = 1 − AUC_base = 0.0061。三名候选实测 MDE80 = 0.0382 (struct) / 0.0215 (all_base) / 0.0173 (all_base+hist)，均 **大于 headroom**（且候选 Δ 均为负）→ 依据 §3.2 退化条款 「1 − AUC_base < 实测 MDE80 ⇒ S1 数学上不可达」，分支 C 的 ρ_err ≥ 0.20 路径同样不成立；**read2 预览结论：当前候选均未达到 S1（结构性天花板，当前数据无法检测任何增量）**；read3 沿用同一分支 （ceiling 判定已冻结）并以 B=5000 最终确认。最强基线为预注册家族 B2c-tuned（B2b/B2ch 紧随 0.9928/0.9929）；候选 all_base/all_base+hist T2 0.9898/0.9916 未超过最强基线。
- **披露**：read2 的候选 T2/T1 是一次性里程碑披露（PROTOCOL_V2.1 §2.3）；不得进入发现循环/候选排序/冻结；read3 仍是唯一显著性裁决。T2 = 已知用户跨时间 cohort 识别，不是新用户泛化（U 轨见 §3）。

## 1. 设置与 fold-local 整改验收

- 数据指纹：{"train": "9f4263d4573fd54d", "test": "831ee5c5eeff974f", "oot": "c6e2ce2256b4a6e1"}
- U 折哈希（5 折 × seeds [42, 20261220, 7]）：{"42": "629cd4b9da0c23687179ff3a8ba3e4f025c258df11c31a1027680f5b720b7c68", "20261220": "5788148085034b0ce45cce86a2bee81b9ace6f9cc71ee2e109062b15b21dbcfb", "7": "988c77d6aee34bf9a66ea6a886680381947cbd81fd737603dc3a0f0e808d3d9f"}
- B2c-tuned 网格（18 组，仅按 D1 cut 2010-06-30 AUC 选择）：best = depth 4, n_estimators 600, lr 0.03 (D1 AUC 0.8692)
- **V2.1 §4.4 整改验收**：
  - `evaluation_groups_extension`: implemented + §8.4 tests green (tests/test_campaign_harness.py)
  - `baseline_B2b_B2c_B2ch_host_vocab`: fold-local per-fold refit for U; T1 train; T2 train+test; D1 fit half; D3 train (B3 reference fixed taxonomy)
  - `history_block`: HistoryBuilder (fold-local vocab, strict as-of) — validated structurally equal to campaign.asof_features on synthetic fixture
  - `candidate_struct`: fully compliant (no fitted stats)
  - `candidate_all_base_all_base_hist`: NOT remediated in this pass — U numbers must be treated as exploratory (v2.1 §4.4); T1/T2 numbers disclosed with same Round-1 pipeline deviation
  - `path_tokenizer_domain`: Round-1 union includes oot paths; unfixed for candidate all_base (remaining TODO)
- **偏差（硬披露）**：候选 `all_base` / `all_base+hist` 的 host/path 块仍为 Round-1 train-fit 管线，未做 U 折内 fold-local 重拟合；其 U 读数标注「exploratory_vocab_bias_per_v2.1_4.4」，不得进入 A 门判定/冻结报告。`struct` 全合规。B3 为历史参照（不计最强基线竞选），其 host 字典固定自 train 清单。
- **U 轨 cluster CI 实现说明**：read2 报告为中间读数，U 的 AUC 整簇 CI 用 AUC-only 快速 bootstrap（`_fast_cluster_auc_ci`：复用 `evaluation._prepare_groups/_draw_indices`，抽取序列与 `evaluation(groups=)` 完全一致，B=2000，seed 20261220；仅跳过其余 9 个指标的逐次重算以节省时间）。最终 read3 用统一 `evaluation` B=5000。T2/T1/U 候选−最强基线配对 Δ 全部走 `evaluation.paired_delta`（U 传 `groups=`）。
- **折哈希说明**：`campaign.user_folds` 的 sha256 对唯一 (user, fold) 映射做 canonical hash；与 Round1 MODEL_1 的 row-multiset 哈希格式不同，但折分配逐行一致（seed42 已验证 assignment 相同）。

## 2. 预注册基线家族 + 候选：T2 / T1（里程碑读数）

### 2.1 T2（fit train+test → oot；1888 行 / 76 正例；read2 唯一 oot 读）

| 模型 | 维度 | T2 AUC(seed42) | AP | R@5% | seeds 43/44 AUC |
|---|---:|---:|---:|---:|---|
| B0 | 22 | 0.8140 | 0.3497 | 0.355 | — |
| B1 | 42 | 0.8658 | 0.4284 | 0.434 | — |
| B2b | 222 | 0.9928 | 0.9040 | 0.868 | — |
| B2c | 242 | 0.9886 | 0.8981 | 0.908 | — |
| B2ch | 719 | 0.9929 | 0.8859 | 0.829 | — |
| B2c-tuned (基线★) | 242 | 0.9939 | 0.9266 | 0.895 | 0.9914 / 0.9931 |
| B3 | 270 | 0.8522 | 0.3176 | 0.421 | — |
| struct (候选) | 48 | 0.9321 | 0.6728 | 0.618 | 0.9295 / 0.9171 |
| all_base (候选) | 1464 | 0.9898 | 0.9641 | 0.947 | 0.9881 / 0.9894 |
| all_base+hist (候选) | 1486 | 0.9916 | 0.9627 | 0.961 | 0.9911 / 0.9869 |

### 2.2 T1（fit train → test；1910 行 / 86 正例）

| 模型 | 维度 | T1 AUC(seed42) | AP | R@5% | seeds 43/44 AUC |
|---|---:|---:|---:|---:|---|
| B0 | 22 | 0.6639 | 0.0924 | 0.151 | — |
| B1 | 42 | 0.7017 | 0.1243 | 0.128 | — |
| B2b | 222 | 0.7413 | 0.1767 | 0.244 | — |
| B2c | 242 | 0.7214 | 0.1794 | 0.233 | — |
| B2ch | 719 | 0.8257 | 0.2436 | 0.291 | — |
| B2c-tuned | 242 | 0.7471 | 0.1537 | 0.209 | — |
| B3 | 270 | 0.6053 | 0.0594 | 0.058 | — |
| struct | 48 | 0.6876 | 0.1134 | 0.128 | 0.6904 / 0.6941 |
| all_base | 1464 | 0.8930 | 0.2918 | 0.314 | 0.8857 / 0.8905 |
| all_base+hist | 1486 | 0.8846 | 0.3066 | 0.291 | 0.8861 / 0.8906 |

### 2.3 T2 配对 Δ（候选 − 最强基线，seed42，B=2000，`evaluation.paired_delta`）

| 比较 | ΔAUC [95% CI] | SE_Δ | MDE80 | ΔAP [CI] | ΔR@5% [CI] |
|---|---|---:|---:|---|---|
| struct - B2c-tuned | -0.0618 [-0.0897, -0.0358] | 0.0136 | 0.0382 | -0.2538 [-0.3506, -0.1567] | -0.276 [-0.387, -0.158] |
| all_base - B2c-tuned | -0.0041 [-0.0215, +0.0082] | 0.0077 | 0.0215 | +0.0376 [-0.0197, +0.0947] | +0.053 [-0.029, +0.133] |
| all_base+hist - B2c-tuned | -0.0022 [-0.0159, +0.0082] | 0.0062 | 0.0173 | +0.0362 [-0.0221, +0.0912] | +0.066 [-0.026, +0.145] |

## 3. U 轨（train+test 池，5 折×3 种子，用户整簇，fold-local）

| 模型 | seed42 AUC [cluster CI] | AP | R@5% | user-mean AUC | 5 折 AUC | 3-seed mean±sd |
|---|---:|---:|---:|---:|---|---:|
| B0 | 0.6058 [0.5494, 0.6593] | 0.0841 | 0.124 | 0.6343 | 0.571 / 0.671 / 0.514 / 0.719 / 0.569 | 0.5940 ± 0.0239 |
| B1 | 0.5755 [0.5200, 0.6327] | 0.0817 | 0.108 | 0.6005 | 0.508 / 0.656 / 0.502 / 0.661 / 0.553 | 0.5773 ± 0.0262 |
| B2b | 0.5589 [0.5054, 0.6134] | 0.0587 | 0.081 | 0.5672 | 0.533 / 0.596 / 0.521 / 0.660 / 0.487 | 0.5688 ± 0.0147 |
| B2c | 0.5696 [0.5187, 0.6245] | 0.0606 | 0.054 | 0.5822 | 0.536 / 0.604 / 0.524 / 0.668 / 0.520 | 0.5725 ± 0.0105 |
| B2ch | 0.5656 [0.5129, 0.6197] | 0.0594 | 0.059 | 0.5787 | 0.523 / 0.586 / 0.518 / 0.689 / 0.526 | 0.5700 ± 0.0100 |
| B2c-tuned | 0.5670 [0.5137, 0.6243] | 0.0596 | 0.059 | 0.5738 | 0.512 / 0.597 / 0.519 / 0.706 / 0.511 | 0.5737 ± 0.0127 |
| B3 | 0.4839 [0.4335, 0.5327] | 0.0533 | 0.065 | 0.4908 | 0.448 / 0.522 / 0.469 / 0.516 / 0.470 | 0.5016 ± 0.0305 |
| struct | 0.6541 [0.5976, 0.7073] | 0.2346 | 0.211 | 0.7029 | 0.631 / 0.708 / 0.526 / 0.737 / 0.688 | 0.6392 ± 0.0296 |
| all_base ⚠vocab-bias | 0.6004 [0.5351, 0.6649] | 0.1433 | 0.216 | 0.6432 | 0.540 / 0.575 / 0.588 / 0.721 / 0.587 | 0.6054 ± 0.0076 |
| all_base+hist ⚠vocab-bias | 0.5935 [0.5284, 0.6608] | 0.1463 | 0.200 | 0.6396 | 0.540 / 0.563 / 0.564 / 0.718 / 0.590 | 0.6056 ± 0.0119 |

U 候选 − 最强基线（seed42，用户整簇 bootstrap B=2000）：
- struct - B2c-tuned_seed42: ΔAUC +0.0871 [+0.0294, +0.1403] (SE 0.0290, MDE80 0.0813, n_groups=2000)
- all_base - B2c-tuned_seed42: ΔAUC +0.0333 [-0.0142, +0.0834] (SE 0.0250, MDE80 0.0700, n_groups=2000)
- all_base+hist - B2c-tuned_seed42: ΔAUC +0.0265 [-0.0208, +0.0747] (SE 0.0248, MDE80 0.0696, n_groups=2000)

## 4. D1（train 内时间代理，两切点）与 D3（train 2 折 OOF）

### D1 切点 2010-06-30 / 2010-04-30

| 模型 | 2010-06-30 AUC | 2010-04-30 AUC | 2010-06-30 AP | 2010-04-30 AP |
|---|---:|---:|---:|---:|
| B0 | 0.6349 | 0.6947 | 0.1184 | 0.1667 |
| B1 | 0.6759 | 0.7526 | 0.1382 | 0.1686 |
| B2b | 0.8587 | 0.9782 | 0.3322 | 0.7490 |
| B2c | 0.8614 | 0.9713 | 0.3289 | 0.7234 |
| B2ch | 0.9117 | 0.9687 | 0.4687 | 0.7513 |
| B2c-tuned | 0.8692 | 0.9742 | 0.3388 | 0.7157 |
| B3 | — | — | — | — |
| struct | 0.7033 | 0.7207 | 0.1622 | 0.1364 |
| all_base | — | — | — | — |
| all_base+hist | — | — | — | — |

D1 主切点候选 − 最强基线：{"struct - B2c-tuned": {"cand_auc": 0.703290134379035, "baseline_auc": 0.8692208779005203, "delta": -0.1659307435214853}}

### D3 train 2 折 OOF（seed 42）

| 模型 | ROC-AUC | AP | R@5% |
|---|---:|---:|---:|
| B0 | 0.5431 | 0.0665 | 0.121 |
| B1 | 0.5658 | 0.0842 | 0.111 |
| B2b | 0.5500 | 0.0662 | 0.101 |
| B2c | 0.5430 | 0.0618 | 0.081 |
| B2ch | 0.5430 | 0.0618 | 0.081 |
| B2c-tuned | 0.5611 | 0.0705 | 0.101 |
| B3 | 0.5435 | 0.0607 | 0.091 |
| struct | 0.6493 | 0.2002 | 0.263 |
| all_base | 0.6338 | 0.1144 | 0.172 |
| all_base+hist | 0.6105 | 0.1243 | 0.182 |

## 5. 候选成分表（PROTOCOL_V2.1 §1.2）

| 候选 | 维度 | 成分 / 拟合域 | 来源 | 合规 |
|---|---:|---|---|---|
| struct | 48 | struct · none (no vocab/IDF/SVD) — fold-local compliant | Round1 MODEL_1 (commit ef60867) + freeze_features structural patch | fold-local compliant |
| all_base | 1464 | struct+host+path+seed · Round1 train-split fit (host/path vocab/IDF/SVD not fold-local; tokenizer table built from 3-split path union) | Round1 MODEL_1 (commit ef60867) | exploratory_vocab_bias_per_v2.1_4.4 |
| all_base+hist | 1486 | struct+host+path+seed+hist · same as all_base + as-of hs_ (22, strict earlier windows) | Round1 MODEL_1 + freeze_features | exploratory_vocab_bias_per_v2.1_4.4 |

## 6. 未完成 / 后续

- **S5 语义组消融**：not computed in read2 (time/TODO); C3 semantic features live in experiments/campaign/semantics_v2.py + semantics_v2_block.py
- **候选 all_base/all_base+hist fold-local 重拟合**：未完成（见 §1 偏差）；若 Round 2 后续把 all_base 送入 A 门/最终冻结，需先按 v2.1 §4.4 重算 U 读数。
- **B3 D1**：见 JSON（若缺失则因时间未算；B3 仅历史参照，不入最强基线竞选）。
- 最终确认（read3）须使用 B=5000 + 冻结候选哈希 + S1–S5；本报告为 read2 中间读数。

