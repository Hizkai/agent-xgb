# 生长循环 v0 运行报告（W3）

> 生成：2026-12-19T19:55:29+00:00 · 指标协议 `docs/metrics.md` v1（冻结）· 只读 `train`（events + train flag）· 种子 model=42 / bootstrap=20261220 · 运行时长 43.4s

## 1. 设置

- 体系版本 `d888889b5b0e3eb9`（联合版本 `569d02b66d1067e9`）：33 个节点，30 个 active 叶子；种子覆盖 train 事件 92.6%、用户 100.0%。
- main = B0（22 结构特征）+ 270 个标签特征（模板 `count,share,n_hosts,n_sessions,active_days,night_frac,weekend_frac,revisit_rate,recency` × 窗口 `all`，模板库哈希 `f4ef37435508f7a2`）。
- select：train 用户分层 2 折 OOF；main OOF ROC-AUC = **0.5500**，AP = 0.0732，R@5% = 0.081（n=2000，正例 99）。
- 矿工：束宽 30，|S| ≤ 6，最小支撑 10 用户；λ=1.0，γ(维护成本)=0.0，β=1.0；placebo ×200，对照随机分组 ×200，bootstrap B=2000。
- DSH namer：本次真实调用 0 次、缓存命中 0 次、错误 0 次（缓存 `/Users/hizkai/orca/workspaces/agent-xgb/agent-xgb/.cache/agentxgb/namer_cache.json`；缓存命中 = 此前真实 DSH 调用留下并已通过 schema 校验的响应，重跑不重复烧 token）。

## 2.1 第 1 轮

候选 5 个；残差池 100 人（其中正例 99）；富集显著 host 0 个。shadow 0 / proposed 0 / rejected 5。

| case | hosts | 名称 | 裁决 | 原因 | G | placebo p | G_ctl | G_rand | ΔG [CI] |
|---|---|---|---|---|---|---|---|---|---|
| R001-C00 | 5: backpage.com, bing.com, bitly.com, rotoworld.com… | 未命名子群（backpage.com 等 5 个 host） | rejected | R-CTL | 34.280 | 0.0050 | 17.668 | 23.064 | 11.216 [-14.669, 28.108] |
| R001-C01 | 6: backpage.com, bing.com, bitly.com, fbcdn.net… | 未命名子群（backpage.com 等 6 个 host） | rejected | R-CTL | 28.533 | 0.0050 | 7.698 | 8.171 | 20.362 [-8.381, 33.364] |
| R001-C02 | 4: fbcdn.net, nasa.gov, rotoworld.com, soundcloud.com | 未命名子群（fbcdn.net 等 4 个 host） | rejected | R-CTL | 29.168 | 0.0050 | 13.120 | 12.071 | 16.048 [-8.707, 31.311] |
| R001-C03 | 3: backpage.com, bing.com, pch.com | 未命名子群（backpage.com 等 3 个 host） | rejected | R-CTL | 25.735 | 0.0050 | -0.020 | 7.555 | 18.180 [-14.142, 31.345] |
| R001-C04 | 2: backpage.com, rotoworld.com | 未命名子群（backpage.com 等 2 个 host） | rejected | R-CTL | 18.317 | 0.0050 | 6.217 | 9.830 | 8.488 [-24.529, 24.247] |

### 配对重训（R001-C00，split）— 单轮，只作 suggestive

> **forced**：该候选未进入 shadow（rejected），本节只是流程机械校验，不是证据。

- 模式 `oof`；反事实模型 301 列 vs main 292 列；B=2000，seed=20261220。
- ⚠️ 候选是在**同一批 train 用户**的 OOF 残差上挖出来的，再在同一批用户上配对重训，ΔAUC 受选择偏差抬高（实测约 3 倍，见 `docs/growth.md` §已知限制），只作排序 / 闸门参考；无偏读数请用缺省口径 `--retest-mode nested`（用户不相交）。
- ΔROC-AUC = **0.0655** [0.0319, 0.0981]，SE_Δ=0.0167，MDE80=0.0468。
- ΔAP = 0.0211 [0.0047, 0.0439]；ΔRecall@5% = 0.030 [-0.034, 0.087]。
- 两折 ΔROC-AUC：fold0 0.0644；fold1 0.0690。
- 接受门（docs/metrics.md §6.2）：G1 ✓；G2 ✓；G3 ✓；G4 ✓；G5 ✓；G6 ✗。
- 决定：**promote_pending_human**（G6 人工签署未发生，循环不会自动晋升）。

## 3. 读数与限制

- 本报告的残差增益 / placebo / 同基数对照是 **select 侧的廉价预筛**，不是晋升依据；单轮 ΔAUC 低于实测 MDE80 时只记 shadow（docs/metrics.md §5.2）。
- 表中 ΔG 的区间是 percentile CI；裁决门用 `ci_low_gate = min(percentile 下界, 正态近似下界)`，因为增益 ½G²/(H+λ) 对 G 是凸的，percentile 区间会整体上偏（见 `scoring.same_cardinality_controls`）。
- 评审（盲评精确率）与提案方同为 DeepSeek-Flash，method §5.6 红线要求评审方换模型 + 人工抽检，因此 v0 不做自动晋升；reviewer 角色留给后续阶段。
- `test` / `oot` 的 flag 未被读取；OOT 读取预算不变。
