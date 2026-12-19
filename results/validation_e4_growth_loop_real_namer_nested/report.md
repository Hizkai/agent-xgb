# 生长循环 v0 运行报告（W3）

> 生成：2026-12-19T19:54:03+00:00 · 指标协议 `docs/metrics.md` v1（冻结）· 只读 `train`（events + train flag）· 种子 model=42 / bootstrap=20261220 · 运行时长 46.1s

## 1. 设置

- 体系版本 `d888889b5b0e3eb9`（联合版本 `569d02b66d1067e9`）：33 个节点，30 个 active 叶子；种子覆盖 train 事件 92.6%、用户 100.0%。
- main = B0（22 结构特征）+ 270 个标签特征（模板 `count,share,n_hosts,n_sessions,active_days,night_frac,weekend_frac,revisit_rate,recency` × 窗口 `all`，模板库哈希 `f4ef37435508f7a2`）。
- select：train 用户分层 2 折 OOF；main OOF ROC-AUC = **0.5500**，AP = 0.0732，R@5% = 0.081（n=2000，正例 99）。
- 矿工：束宽 30，|S| ≤ 6，最小支撑 10 用户；λ=1.0，γ(维护成本)=0.0，β=1.0；placebo ×200，对照随机分组 ×200，bootstrap B=2000。
- DSH namer：本次真实调用 6 次、缓存命中 0 次、错误 0 次（缓存 `/Users/hizkai/orca/workspaces/agent-xgb/agent-xgb/.cache/agentxgb/namer_cache.json`；缓存命中 = 此前真实 DSH 调用留下并已通过 schema 校验的响应，重跑不重复烧 token）。

## 2.1 第 1 轮

挖掘集 n=1000（正例 49，内部 OOF AUC 0.5493）；评估集 n=1000（正例 50）。
候选 6 个；残差池 50 人（其中正例 49）；富集显著 host 0 个。shadow 0 / proposed 0 / rejected 6。

| case | hosts | 名称 | 裁决 | 原因 | G | placebo p | G_ctl | G_rand | ΔG [CI] |
|---|---|---|---|---|---|---|---|---|---|
| R001-C00 | 6: buycostumes.com, comcast.net, fbcdn.net, indiatimes.com | — | rejected | R-NAMER-ABSTAIN | — | — | — | — | — |
| R001-C01 | 5: buycostumes.com, google.com, pbskids.org, rotoworld.com | — | rejected | R-NAMER-ABSTAIN | — | — | — | — | — |
| R001-C02 | 4: buycostumes.com, google.com, indiatimes.com, realtor.com | — | rejected | R-NAMER-ABSTAIN | — | — | — | — | — |
| R001-C03 | 2: meetup.com, posterous.com | — | rejected | R-NAMER-ABSTAIN | — | — | — | — | — |
| R001-C04 | 3: bedbathandbeyond.com, dell.com, jcpenney.com | — | rejected | R-NAMER-ABSTAIN | — | — | — | — | — |
| R001-C05 | 2: eversave.com, slickdeals.net | — | rejected | R-NAMER-ABSTAIN | — | — | — | — | — |

## 3. 读数与限制

- 本报告的残差增益 / placebo / 同基数对照是 **select 侧的廉价预筛**，不是晋升依据；单轮 ΔAUC 低于实测 MDE80 时只记 shadow（docs/metrics.md §5.2）。
- 表中 ΔG 的区间是 percentile CI；裁决门用 `ci_low_gate = min(percentile 下界, 正态近似下界)`，因为增益 ½G²/(H+λ) 对 G 是凸的，percentile 区间会整体上偏（见 `scoring.same_cardinality_controls`）。
- 评审（盲评精确率）与提案方同为 DeepSeek-Flash，method §5.6 红线要求评审方换模型 + 人工抽检，因此 v0 不做自动晋升；reviewer 角色留给后续阶段。
- `test` / `oot` 的 flag 未被读取；OOT 读取预算不变。
