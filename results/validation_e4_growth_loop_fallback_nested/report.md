# 生长循环 v0 运行报告（W3）

> 生成：2026-12-19T19:54:45+00:00 · 指标协议 `docs/metrics.md` v1（冻结）· 只读 `train`（events + train flag）· 种子 model=42 / bootstrap=20261220 · 运行时长 46.0s

## 1. 设置

- 体系版本 `d888889b5b0e3eb9`（联合版本 `569d02b66d1067e9`）：33 个节点，30 个 active 叶子；种子覆盖 train 事件 92.6%、用户 100.0%。
- main = B0（22 结构特征）+ 270 个标签特征（模板 `count,share,n_hosts,n_sessions,active_days,night_frac,weekend_frac,revisit_rate,recency` × 窗口 `all`，模板库哈希 `f4ef37435508f7a2`）。
- select：train 用户分层 2 折 OOF；main OOF ROC-AUC = **0.5500**，AP = 0.0732，R@5% = 0.081（n=2000，正例 99）。
- 矿工：束宽 30，|S| ≤ 6，最小支撑 10 用户；λ=1.0，γ(维护成本)=0.0，β=1.0；placebo ×200，对照随机分组 ×200，bootstrap B=2000。
- DSH namer：本次真实调用 0 次、缓存命中 0 次、错误 0 次（缓存 `/Users/hizkai/orca/workspaces/agent-xgb/agent-xgb/.cache/agentxgb/namer_cache.json`；缓存命中 = 此前真实 DSH 调用留下并已通过 schema 校验的响应，重跑不重复烧 token）。

## 2.1 第 1 轮

挖掘集 n=1000（正例 49，内部 OOF AUC 0.5493）；评估集 n=1000（正例 50）。
候选 6 个；残差池 50 人（其中正例 49）；富集显著 host 0 个。shadow 0 / proposed 3 / rejected 3。

| case | hosts | 名称 | 裁决 | 原因 | G | placebo p | G_ctl | G_rand | ΔG [CI] |
|---|---|---|---|---|---|---|---|---|---|
| R001-C00 | 6: buycostumes.com, comcast.net, fbcdn.net, indiatimes.com… | 未命名子群（buycostumes.com 等 6 个 host） | proposed | R-NAMER-FALLBACK | 17.863 | 0.0050 | 0.317 | 3.833 | 14.030 [1.208, 27.582] |
| R001-C01 | 5: buycostumes.com, google.com, pbskids.org, rotoworld.com… | 未命名子群（buycostumes.com 等 5 个 host） | proposed | R-NAMER-FALLBACK | 17.127 | 0.0050 | 2.104 | 1.514 | 15.023 [1.800, 27.768] |
| R001-C02 | 4: buycostumes.com, google.com, indiatimes.com, realtor.com | 未命名子群（buycostumes.com 等 4 个 host） | proposed | R-NAMER-FALLBACK | 15.665 | 0.0050 | 1.567 | 1.014 | 14.098 [2.129, 27.514] |
| R001-C03 | 2: meetup.com, posterous.com | 未命名子群（meetup.com 等 2 个 host） | rejected | R-PLACEBO, R-CTL | 2.838 | 0.0697 | 1.270 | 2.035 | 0.803 [-9.187, 4.541] |
| R001-C04 | 3: bedbathandbeyond.com, dell.com, jcpenney.com | 未命名子群（bedbathandbeyond.com 等 3 个 host） | rejected | R-PLACEBO, R-CTL | 4.323 | 0.0249 | 1.863 | 2.374 | 1.948 [-9.029, 12.046] |
| R001-C05 | 2: eversave.com, slickdeals.net | 未命名子群（eversave.com 等 2 个 host） | rejected | R-PLACEBO, R-CTL | 1.601 | 0.1194 | 5.291 | 0.677 | -3.690 [-18.061, 3.424] |

### 配对重训（R001-C00，split）— 单轮，只作 suggestive

> **forced**：该候选未进入 shadow（proposed），本节只是流程机械校验，不是证据。

- 模式 `nested`；反事实模型 301 列 vs main 292 列；B=2000，seed=20261220。
- 候选在一半 train 用户上挖掘并拟合，在另一半（未参与挖掘）上打分：用户不相交，无选择偏差；正例约减半，功效低。
- ΔROC-AUC = **0.0095** [-0.0401, 0.0560]，SE_Δ=0.0242，MDE80=0.0677。
- ΔAP = 0.0201 [-0.0086, 0.0554]；ΔRecall@5% = -0.020 [-0.086, 0.048]。
- 两折 ΔROC-AUC：fold0 -0.0588；fold1 0.0726。
- 接受门（docs/metrics.md §6.2）：G1 ✗；G2 ✗；G3 ✗；G4 ✗；G5 ✓；G6 ✗。
- 决定：**stay_shadow**（G6 人工签署未发生，循环不会自动晋升）。

## 3. 读数与限制

- 本报告的残差增益 / placebo / 同基数对照是 **select 侧的廉价预筛**，不是晋升依据；单轮 ΔAUC 低于实测 MDE80 时只记 shadow（docs/metrics.md §5.2）。
- 表中 ΔG 的区间是 percentile CI；裁决门用 `ci_low_gate = min(percentile 下界, 正态近似下界)`，因为增益 ½G²/(H+λ) 对 G 是凸的，percentile 区间会整体上偏（见 `scoring.same_cardinality_controls`）。
- 评审（盲评精确率）与提案方同为 DeepSeek-Flash，method §5.6 红线要求评审方换模型 + 人工抽检，因此 v0 不做自动晋升；reviewer 角色留给后续阶段。
- `test` / `oot` 的 flag 未被读取；OOT 读取预算不变。
