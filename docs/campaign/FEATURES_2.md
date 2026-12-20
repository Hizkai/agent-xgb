# FEATURES_2 — Round 2 · 行为/时间特征扩展 `beh_` + EDA 稀疏谓词 `eda_`（在 `struct` 之上的增量检验）

> 生成：2026-12-20 · 协议：`docs/campaign/PROTOCOL_V2.md`（发现通道 U / D3 / D1，**不读 oot flag**）
> 代码：`experiments/campaign/beh2_features.py`、`beh2_eval.py`、`beh2_compact.py`、`beh2_compact_d1.py`
> 结果：`results/campaign/beh2_eval.json`、`beh2_compact.json`、`beh2_compact_d1.json`
> 基线：C4 `MODEL_1` 的 48 维 `struct`（`experiments/campaign/model1_features.py`；本轮未修改 C4 文件）
> 种子/参数：model seed 42；U 折种子 {42, 20261220, 7}；bootstrap seed 20261220, B=2000；固定 XGB `XGB_FIXED`（depth4, n400, lr0.05, mcw5, sub0.8, col0.8, λ1）。

## 0. 结论速览（TL;DR）

**结论：在 `struct` 之上，完整 `beh_`（34 维）、完整 `eda_`（14 维）、以及二者合并，均没有带来可检出/跨轨一致的增量；三个赛道都没有候选通过 PROTOCOL_V2 A1。**

| 比较（相对 `struct`） | U seed42 ΔAUC [整簇 95% CI] | U 3-seed 均值 | D3 ΔAUC [CI] | D1 main Δ [CI] | D1 sens Δ [CI] | 判定 |
|---|---:|---:|---:|---:|---:|---|
| `struct+beh`（82 维） | **−0.0037** [−0.0281, +0.0200] | 0.6373（struct 0.6392） | −0.0027 [−0.0311, +0.0253] | −0.0267 [−0.0586, +0.0074] | −0.0215 [−0.0604, +0.0169] | 无增量，D1 方向为负 |
| `struct+eda`（62 维） | **−0.0172** [−0.0396, +0.0059] | 0.6266 | −0.0030 [−0.0224, +0.0161] | +0.0043 [−0.0288, +0.0381] | −0.0042 [−0.0285, +0.0197] | 无增量，D1 两切点反号 |
| `struct+beh+eda`（96 维） | **−0.0020** [−0.0328, +0.0271] | **0.6430**（+0.0038） | −0.0069 [−0.0379, +0.0230] | −0.0156 [−0.0594, +0.0266] | −0.0105 [−0.0517, +0.0319] | 无显著增量；U 多种子略高但 CI 含 0、D1 为负 |
| 紧凑 `struct+beh_core`（60 维） | +0.0054 [−0.0112, +0.0216] | 0.6392（= struct） | +0.0040 [−0.0154, +0.0230] | −0.0166 [−0.0477, +0.0152] | −0.0130 [−0.0386, +0.0132] | 仅方向性；不显著、D1 负 |
| 紧凑 `struct+eda_core`（55 维） | −0.0079 [−0.0212, +0.0070] | 0.6346 | +0.0007 [−0.0113, +0.0130] | +0.0083 [−0.0209, +0.0392] | −0.0032 [−0.0230, +0.0164] | 无 |

**关键判断**：

1. `struct` 仍然是 Round 2 起点最强、最稳的块：U seed42 **0.6541** [0.5976, 0.7073]，3 种子 **0.6392 ± 0.0296**；D3 **0.6493**；D1 main **0.7055** / sens **0.7166**。本轮逐位复现了 C4 的 `struct` 数字（fold hash `7cf0b5d7…` / `cca3c972…` / `033244c4…` 一致）。
2. 新增的 `beh_` 特征与 `struct` 高度重叠（日级 burst、gap、session、host 集中度、night/weekend），完整加入主要是**稀释/小幅噪声**；唯一非平凡的新方向是 `beh_active_day_coverage`、`beh_day_cv`、`beh_day_gini`、`beh_hour_hhi`，但不足以改变整体。
3. `eda_` 稀疏谓词（night/wiki/keylog/early-stop/remote/jobhunt）是 **train 标签上事后发现的**；在 U 上 `struct+eda` 反而 −0.0172，在 U 的 test 行 AUC 只有 0.5907（`struct` 0.6119）。只有 `eda_gotomeeting_rate` / `eda_logmein_rate` / `eda_jobhunt_first_pos` 有较高 XGB gain，但没有带来泛化增量（选择偏差 + 支持度小的典型表现）。
4. **没有候选通过 A1**（D1 主切点 Δ>0 且 CI 下界 > −0.01）：`struct+eda` 点估计 +0.0043 但 CI 下界 −0.0288；其余点估计为负或不稳定。建议本轮**不向最终候选池推进** `beh_` / `eda_`；若必须保留影子探索，只考虑 `struct+beh_core`（12 维）并明确标注为未过门。
5. **一个值得记录但不可过读的弱线索**：`struct+beh` 在 U 的 **test 行**上 AUC 0.6246 vs `struct` 0.6119（`struct+beh+eda` 0.6257），AP/R@5% 也略高（0.2379/0.238 vs 0.2346/0.211）；但整体 U（含 train 行）是 −0.0037，且 D3/D1 方向不一致。由于 U 仍是同一批 2000 用户（train/test 行同用户、同持续标签），这不能作为泛化证据。

---

## 1. 特征块定义

所有特征 **label-free**、只读 `(sample_id, ts, host, path)`、按每个窗口独立计算；所有路径/时间位置都使用**本窗口的固定日历边界**（train 2010-01-01~08-31，test 2010-09-01~09-30；D1 子窗使用子窗边界），因此计数/占比/位置可窗口迁移。`window_days = (we-ws)/86400`。

### 1.1 `beh_` 行为/时间块（34 维）

| 组 | 特征 | 定义（窗口内，按用户） |
|---|---|---|
| after-hours | `beh_n_night0005` | `log1p(#events hour ∈ [0,5])` |
| | `beh_frac_night0005` | `#events hour∈[0,5] / n_events` |
| | `beh_days_night0005_frac` | 含 hour∈[0,5] 事件的活跃天数 / n_active_days |
| | `beh_frac_hour06` | `#events hour==6 / n_events` |
| | `beh_frac_late2123` | `#events hour∈[21,23] / n_events` |
| | `beh_frac_after_hours_ext` | `#events (hour<7 or hour>=21) / n_events` |
| 节律/窗口位置 | `beh_volume_trend_q4_q1` | `log((n_events_last_quarter+1)/(n_events_first_quarter+1))` |
| | `beh_last7d_rate_ratio` | `(n_last7d/n_events) / (7/window_days)`（均匀=1） |
| | `beh_active_day_coverage` | `n_active_days / window_days` |
| | `beh_last_event_pos` | `(ts_max - window_start) / window_len`，clip[0,1] |
| | `beh_weekend_rate_ratio` | `(n_weekend/n_events) / (window 内周末天数占比)` |
| | `beh_hour_top1_share` | 活跃小时分布的最大小时份额 |
| | `beh_hour_hhi` | 活跃小时分布 HHI（Σp²） |
| | `beh_peak_hour_sin` / `beh_peak_hour_cos` | 峰值小时（0–23）的 sin/cos 编码 |
| | `beh_weekday_entropy_norm` | 7 个星期几事件分布的熵 / log 7 |
| 日级 burst/量 | `beh_day_q10` / `beh_day_q50` / `beh_day_q90` | 活跃日事件数的 10/50/90 分位（log1p） |
| | `beh_day_cv` | 活跃日事件数 std(ddof=1)/mean |
| | `beh_days_above_mean_frac` | 活跃日事件数 > 1.5×均值的活跃日占比 |
| | `beh_day_gini` | 活跃日事件数的 Gini |
| | `beh_day_first_hour_mean` / `beh_day_last_hour_mean` | 每个活跃日首/末事件小时的均值（日活跃窗） |
| | `beh_daily_hosts_q90` | 每活跃日不同 host 数的 90 分位 |
| session/间隔 | `beh_sess_dur_mean` / `beh_sess_dur_q90` | session（30 min 无活动切分）时长的均值/90 分位（log1p 秒） |
| | `beh_sess_events_q90` | 每 session 事件数的 90 分位（log1p） |
| | `beh_inner_gap_median` / `beh_inner_gap_p90` | session 内 gap（≤1800s）的中位数/90 分位（log1p 秒） |
| host 动态 | `beh_host_entropy_diff` | host 熵（后 50% 窗口）− host 熵（前 50% 窗口） |
| | `beh_host_new_frac_h2` | 首次出现在后 50% 窗口的 host 数 / 总 host 数 |
| 交互 | `beh_night_x_burst` | `beh_frac_night0005 × log1p(n_events)`（夜×体量 burst 代理） |
| | `beh_weekend_x_burst` | `(n_weekend/n_events) × log1p(n_events)` |

### 1.2 `eda_` 稀疏谓词块（14 维；来自 `EDA_1`，阈值改写为窗口稳健版）

| 特征 | 定义（label-free，窗口内） | 来源/原 EDA 发现 |
|---|---|---|
| `eda_night_hit` | 有 hour∈[0,5] 事件 → 1 | 任意 00–05：11/11 正例 |
| `eda_hour06_hit` | 有 hour==6 事件 → 1 | 06 时：18/135 |
| `eda_wikileaks_hit` | host=`wikileaks.org` 或 path 含 `Gur_Erny_Fgbel_Nobhg_QGNN`（ROT13=`The_Real_Story_About_DTAA`）→ 1 | wiki 9/9 |
| `eda_keylogger_hit` | path 含 `NNXrlybttre` / `free-keylogger` / `SpectorPro_Windows` / `computer-monitoring` / `/keylogger/` / `/wetest/`，或 host 含 `softactivity|relytec|refog|spectorsoft|keylogger|webwatcher|wellresearchedreviews` → 1 | 3/3；OOT 新厂商用类别正则覆盖 |
| `eda_n_keylogger` | `log1p(#上述 keylogger 事件)` | 同上 |
| `eda_jobhunt_any` | path 含 `WboUhagvat`（ROT13=`JobHunting`）→ 1 | 655 users / 41 pos（背景共享） |
| `eda_jobhunt_first_pos` | 首次 JobHunting 事件相对窗口位置；无 JobHunting → NaN | 首次越晚越正（train AUC 0.624） |
| `eda_jobhunt_late` | 有 JobHunting 且 `first_pos ≥ 0.75` | 原 train「Jul–Aug」→ 改为窗口最后 25% |
| `eda_jobhunt_lastq_frac` | 最后 25% 窗口中 JobHunting 事件占比；无 → 0 | 原 `f_last2m`/`lastq` 思想 |
| `eda_early_stop_heavy` | `last_event_pos ≤ 0.94` 且 `events_per_active_day ≥ 80` | 原「末次<8/15 且 n>8000」→ 窗口相对版 |
| `eda_remote_high` | `gotomeeting/active_days ≥ 0.5` 或 `logmein/active_days ≥ 0.1` | 原 gotomeeting≥100 / logmein≥20；窗口化 |
| `eda_gotomeeting_rate` | `log1p(n_gotomeeting / active_days)` | 访客内 AUC 0.664 |
| `eda_logmein_rate` | `log1p(n_logmein / active_days)` | 访客内 AUC 0.644 |
| `eda_employer_any` | 任一 defense-contractor 雇主 host（6 个）→ 1 | 弱正（6.3%） |

> **注意**：`eda_` 的阈值来自 Round 1 在 **train 标签**上的观察；虽然特征计算本身 label-free，但特征/阈值选择有 train 选择偏差，因此不能拿 train 行的高 AUC 当泛化证据。U 的 test 行（同为老用户）也仍受「同一批用户/标签持续」影响。

---

## 2. 评估协议与复现性检查

| 轨 | 数据 | 折/拟合 | 不确定性 |
|---|---|---|---|
| **U**（主发现） | train+test 池 3910 行 / 185 正例行 / 2000 用户 / 99 正例用户 | `StratifiedGroupKFold(5, shuffle, random_state=seed)`，seeds **{42, 20261220, 7}**；group=sample_id | 用户整簇 bootstrap B=2000，seed=20261220 |
| **D3**（v1 可比） | train 2000 行 / 99 正例 | `StratifiedKFold(2, shuffle, random_state=42)` | `evaluation.paired_delta`，B=2000 |
| **D1 main**（T2 代理） | fit：train 1–6 月事件；score：train 7–8 月事件（1940 用户 / 98 正例）；label=train 全窗 flag | 单次全量拟合 | `paired_delta`，B=2000 |
| **D1 sens** | fit：1–4 月 → score：5–8 月（1964 用户 / 99 正例） | 同 main | 同 main |

**复现性检查**：

- 我们的参数化 `struct_features` 副本在完整 train 上与 C4 缓存 `model1_feats_train.parquet` 的 48 个 `st_` 列 **max_abs_diff = 0.0，NaN mismatch = 0**（见 `beh2_eval.json` 的 `D1.struct_copy_check`）。
- U fold hashes 与 C4 完全一致：seed 42 = `7cf0b5d71dde5b38`，20261220 = `cca3c972a49bd532`，7 = `033244c46535cebd`。
- U seed42 `struct` AUC = **0.6541**、D3 `struct` AUC = **0.6493**，与 `MODEL_1` 逐位一致。
- 没有读取 oot；本文件无 T1/T2 读数。

---

## 3. 结果

### 3.1 U 轨（seed 42；3910 行 / 185 正例行）

| 特征集 | 维度 | ROC-AUC | 整簇 95% CI | AP | R@5% | user-mean AUC | train 行 AUC | test 行 AUC | 5 折 AUC |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| **struct** | 48 | **0.6541** | [0.5976, 0.7073] | 0.2346 | 0.211 | **0.7029** | 0.6899 | 0.6119 | 0.631 / 0.708 / 0.526 / 0.737 / 0.688 |
| struct+beh | 82 | 0.6504 | [0.5921, 0.7084] | 0.2345 | 0.227 | 0.6811 | 0.6743 | **0.6246** | 0.642 / 0.657 / 0.526 / 0.743 / 0.707 |
| struct+eda | 62 | 0.6369 | [0.5778, 0.6947] | 0.2301 | 0.232 | 0.6827 | 0.6780 | 0.5907 | 0.631 / 0.708 / 0.510 / 0.737 / 0.616 |
| struct+beh+eda | 96 | 0.6521 | [0.5932, 0.7106] | **0.2379** | **0.238** | 0.6840 | 0.6758 | **0.6257** | 0.621 / 0.695 / 0.544 / 0.778 / 0.650 |

**U 3 种子稳定性**

| 特征集 | seed 42 | seed 20261220 | seed 7 | mean ± sd |
|---|---:|---:|---:|---:|
| struct | 0.6541 | 0.6051 | 0.6583 | 0.6392 ± 0.0296 |
| struct+beh | 0.6504 | 0.5992 | 0.6621 | 0.6373 ± 0.0334 |
| struct+eda | 0.6369 | 0.6031 | 0.6396 | 0.6266 ± 0.0204 |
| struct+beh+eda | 0.6521 | 0.6099 | 0.6669 | **0.6430 ± 0.0296** |

**U 整簇配对 Δ（seed 42，B=2000）**

| 比较 | ΔAUC | 95% CI | SE_Δ | MDE80 | 双侧 p |
|---|---:|---|---:|---:|---:|
| struct+beh − struct | −0.0037 | [−0.0281, +0.0200] | 0.0124 | 0.0347 | 0.751 |
| struct+eda − struct | −0.0172 | [−0.0396, +0.0059] | 0.0116 | 0.0325 | 0.154 |
| struct+beh+eda − struct | −0.0020 | [−0.0328, +0.0271] | 0.0155 | 0.0434 | 0.919 |
| struct+beh+eda − struct+beh | +0.0017 | [−0.0198, +0.0223] | 0.0107 | 0.0299 | 0.834 |
| struct+beh+eda − struct+eda | +0.0151 | [−0.0071, +0.0385] | 0.0116 | 0.0325 | 0.192 |

### 3.2 D3（train 2 折 OOF，2000 行 / 99 正例）

| 特征集 | 维度 | ROC-AUC | AP | R@5% | 两折 AUC |
|---|---:|---:|---:|---:|---|
| **struct** | 48 | **0.6493** | 0.2002 | 0.263 | 0.639 / 0.652 |
| struct+beh | 82 | 0.6466 | 0.1825 | 0.232 | 0.642 / 0.651 |
| struct+eda | 62 | 0.6463 | **0.2042** | 0.263 | 0.638 / 0.653 |
| struct+beh+eda | 96 | 0.6424 | **0.2061** | 0.232 | 0.638 / 0.647 |

| 比较（D3 paired Δ） | ΔAUC | 95% CI | MDE80 |
|---|---:|---|---:|
| struct+beh − struct | −0.0027 | [−0.0311, +0.0253] | 0.0406 |
| struct+eda − struct | −0.0030 | [−0.0224, +0.0161] | 0.0276 |
| struct+beh+eda − struct | −0.0069 | [−0.0379, +0.0230] | 0.0423 |
| struct+beh+eda − struct+beh | −0.0042 | [−0.0211, +0.0123] | 0.0243 |
| struct+beh+eda − struct+eda | −0.0039 | [−0.0281, +0.0198] | 0.0334 |

### 3.3 D1（train 时间代理：fit 早窗 → score 晚窗，label = train 全窗 flag）

**Main cut（1–6 月 → 7–8 月；1940 行 / 98 正例）**

| 特征集 | 维度 | ROC-AUC | AP | R@5% |
|---|---:|---:|---:|---:|
| **struct** | 48 | 0.7055 | 0.1640 | 0.184 |
| struct+beh | 82 | 0.6787 | 0.1270 | 0.163 |
| struct+eda | 62 | **0.7097** | **0.1796** | **0.245** |
| struct+beh+eda | 96 | 0.6899 | 0.1529 | 0.204 |

| 比较（D1 main） | ΔAUC | 95% CI | MDE80 |
|---|---:|---|---:|
| struct+beh − struct | −0.0267 | [−0.0586, +0.0074] | 0.0468 |
| struct+eda − struct | +0.0043 | [−0.0288, +0.0381] | 0.0488 |
| struct+beh+eda − struct | −0.0156 | [−0.0594, +0.0266] | 0.0616 |
| struct+beh+eda − struct+beh | +0.0111 | [−0.0197, +0.0425] | 0.0446 |
| struct+beh+eda − struct+eda | −0.0198 | [−0.0534, +0.0154] | 0.0502 |

**Sensitivity cut（1–4 月 → 5–8 月；1964 行 / 99 正例）**

| 特征集 | 维度 | ROC-AUC | AP | R@5% |
|---|---:|---:|---:|---:|
| **struct** | 48 | 0.7166 | 0.1365 | 0.212 |
| struct+beh | 82 | 0.6951 | 0.1164 | 0.162 |
| struct+eda | 62 | 0.7124 | 0.1506 | 0.242 |
| struct+beh+eda | 96 | 0.7061 | 0.1302 | 0.192 |

| 比较（D1 sens） | ΔAUC | 95% CI | MDE80 |
|---|---:|---|---:|
| struct+beh − struct | −0.0215 | [−0.0604, +0.0169] | 0.0555 |
| struct+eda − struct | −0.0042 | [−0.0285, +0.0197] | 0.0345 |
| struct+beh+eda − struct | −0.0105 | [−0.0517, +0.0319] | 0.0605 |
| struct+beh+eda − struct+beh | +0.0110 | [−0.0137, +0.0348] | 0.0351 |
| struct+beh+eda − struct+eda | −0.0063 | [−0.0419, +0.0279] | 0.0503 |

### 3.4 紧凑子块（预先假设驱动，非 brute-force 搜索）

完整块没有增益后，额外检查两个 **12/7 维** 的假设驱动紧凑块（不是从 48 维里海选；定义见 `beh2_compact.py`）：

- `beh_core`（12）：`beh_frac_night0005, beh_days_night0005_frac, beh_frac_hour06, beh_hour_hhi, beh_day_last_hour_mean, beh_day_cv, beh_day_gini, beh_last_event_pos, beh_active_day_coverage, beh_inner_gap_p90, beh_sess_dur_mean, beh_host_entropy_diff`。
- `eda_core`（7）：`eda_night_hit, eda_hour06_hit, eda_wikileaks_hit, eda_keylogger_hit, eda_jobhunt_late, eda_early_stop_heavy, eda_remote_high`。

| 特征集 | U seed42 AUC（Δ vs struct） | U 3-seed 均值 | U test 行 AUC | D3 AUC（Δ） | D1 main（Δ） | D1 sens（Δ） |
|---|---:|---:|---:|---:|---:|---:|
| struct（48） | 0.6541 | 0.6392 | 0.6119 | 0.6493 | 0.7055 | 0.7166 |
| struct+beh_core（60） | 0.6595（+0.0054, CI [−0.0112,+0.0216]） | 0.6392 | **0.6273** | 0.6532（+0.0040, CI [−0.0154,+0.0230]） | 0.6889（−0.0166, CI [−0.0477,+0.0152]） | 0.7037（−0.0130, CI [−0.0386,+0.0132]） |
| struct+eda_core（55） | 0.6462（−0.0079, CI [−0.0212,+0.0070]） | 0.6346 | 0.5976 | 0.6500（+0.0007, CI [−0.0113,+0.0130]） | 0.7138（+0.0083, CI [−0.0209,+0.0392]） | 0.7135（−0.0032, CI [−0.0230,+0.0164]） |
| struct+beh_core+eda_core（67） | 0.6461（−0.0080, CI [−0.0280,+0.0113]） | 0.6353 | 0.6059 | 0.6554（+0.0062, CI [−0.0128,+0.0239]） | 0.6969（−0.0086, CI [−0.0466,+0.0253]） | 0.7147（−0.0019, CI [−0.0301,+0.0269]） |

**紧凑块观察**：

- `beh_core` 在 U test 行上 **0.6273 vs 0.6119**（+0.0154）、AP/R@5% 0.2434/0.238 vs 0.2346/0.211，看起来方向性为正；但 U 整体（train+test）仅 +0.0054（CI [−0.0112,+0.0216]），3-seed 均值与 struct 持平，D3 仅 +0.0040（CI 含 0），**D1 两个切点均为负**（−0.0166/−0.0130）。
- 把 `eda_core` 叠加到 `beh_core` 上，在 U 上反而 **显著更差**：Δ = −0.0134 [−0.0261, −0.0006]。
- 因此 `beh_core` 只能作为 **shadow/探索性候选**，不能宣布有效；`eda_core` 无证据。

### 3.5 XGB gain（`struct+beh+eda`，U seed42 五折平均）

- 前 5：`st_day_burst_ratio` 15.6、`st_night_active_day_frac` 11.2、`beh_active_day_coverage` 6.2、`st_night_frac` 5.5、`eda_gotomeeting_rate` 5.1。
- 新增块中 gain 最高：`beh_active_day_coverage`、`beh_day_cv`（4.8）、`beh_day_gini`（4.4）、`beh_last7d_rate_ratio`（3.9）、`beh_inner_gap_p90`（3.7）、`beh_hour_hhi`（3.6）、`beh_sess_dur_mean`（3.5）、`beh_day_last_hour_mean`（3.4）、`beh_last_event_pos`（3.4）。
- EDA 中 `eda_gotomeeting_rate`（5.1）、`eda_logmein_rate`（4.1）、`eda_remote_high`（3.9）、`eda_jobhunt_first_pos`（3.6）有 gain；但 `eda_night_hit` / `eda_hour06_hit` / `eda_wikileaks_hit` / `eda_keylogger_hit` / `eda_n_keylogger` 在该模型 gain 为 **0**（极稀疏：train 支持 3–11 例，XGB 几乎无法分裂）。

---

## 4. 结论：哪个子块有效？

**本轮没有子块在 `struct` 之上给出稳健增量。**

| 子块 | 证据 | 结论 |
|---|---|---|
| `beh_`（34 维） | U −0.0037（CI 含 0）；D3 −0.0027；D1 main −0.0267 / sens −0.0215；3-seed 均值 0.6373 vs 0.6392 | **无效/略负**；`struct` 已覆盖其主要成分 |
| `eda_`（14 维） | U −0.0172 [−0.0396,+0.0059]；D3 −0.0030；D1 main +0.0043、sens −0.0042（两切点反号）；U test 行 AUC 0.5907 < 0.6119 | **无效**；train 选择偏差 + 小支持 |
| `beh_+eda_` | U −0.0020 [−0.0328,+0.0271]，3-seed 均值 0.6430（+0.0038）；D3 −0.0069；D1 −0.0156/−0.0105 | **不构成有效候选**；AP/R@5% 略高但 AUC 不显著 |
| `beh_core`（12 维） | U +0.0054 [−0.0112,+0.0216]，test 行 +0.0154；D3 +0.0040；D1 −0.0166/−0.0130 | 仅方向性弱线索；**未过 A1/U**，不建议进主候选 |
| `eda_core`（7 维） | U −0.0079 [−0.0212,+0.0070]；D3 +0.0007；D1 +0.0083/−0.0032 | **无效**；叠加到 beh_core 反而显著伤 U |

**为什么**：

1. **信息重叠**：`struct` 已包含 `day_burst_ratio`、`max/std_day_events`、`night_frac`、`night_active_day_frac`、gap 分布、session 数/事件、host 集中度/熵、trend、last7d 等；新增的 `beh_` 多数是其更细分或高度相关的变体。
2. **信噪比/功效**：本轮 U 的 Δ 点估计都在 ±0.02 内，而 MDE80 ≈ 0.03–0.04（D1 0.03–0.06）；绝大多数比较连 1 个 MDE 都不到。回归树无法在小样本下把弱噪特征转化为稳定增量。
3. **`eda_` 的支持度与选择偏差**：night/wiki/keylog 在 train 上精度 100% 但支持仅 3–11 人（U 中大量 fold 看不到），`remote`/`jobhunt` 则是 train 上选出的阈值，换窗/换折后方向不稳定（D1 两切点反号）。
4. **窗口漂移**：test 仅 1 个月、D1 子窗 2–4 个月；我们已经做了 per-active-day / share / 相对位置归一化，但长窗（train 8 月）与短窗（test 1 月）的活动结构仍不同。U 的 test 行 AUC 小幅提高（0.6246/0.6257 vs 0.6119）说明归一化行为特征对短窗可能有一点点帮助，但整体不显著，需在独立划分（而非同用户两窗）上复核。

**是否过 A1（PROTOCOL_V2）**：否。A1 要求 D1 主切点 Δ>0 且 CI 下界 > −0.01：

- `struct+beh`：点 −0.0267，CI 下界 −0.0586 → 不过；
- `struct+eda`：点 +0.0043，CI 下界 −0.0288 → 不过；
- `struct+beh+eda`：点 −0.0156，CI 下界 −0.0594 → 不过；
- `beh_core`：点 −0.0166 → 不过；`eda_core`：点 +0.0083，CI 下界 −0.0209 → 不过。

---

## 5. 给 C4 / C1 的推荐

1. **主基线保持 `struct`（48 维）不动**。不要把完整 `beh_`/`eda_` 拼进基线；U/D3/D1 三轨均未显示增量，拼接只增加维度和方差。
2. **若需要一个 Round-2 shadow 候选**：只用 `struct + beh_core`（60 维；12 个新特征见 §3.4）。它的唯一亮点是 U test 行 AUC 0.6273 vs 0.6119 和 AP/R@5% 略高，但整体 U/D1 未过门；建议作为 **shadow** 记录，不进入最终候选池。
3. **不建议把 `eda_` 稀疏谓词作为新用户泛化特征**：`eda_night/ wiki / keylogger` 支持太小，`eda_remote / jobhunt` 只在 D1 main 或训练行上好看、两切点/W 轨不一致；可以把它们留作**可解释性/已知用户 T2 轨迹**的诊断特征（本轮未读 oot，未验证），但不要进入 U 轨主模型。
4. **特征精简方向（可选，给 C4）**：如果后续想改进 `struct`，优先考虑**替换冗余项**而不是追加：例如 `beh_active_day_coverage`（窗口覆盖率）与 `st_active_day_frac`（以用户自身首末事件为 span）是不同口径；`beh_day_cv`/`beh_day_gini` 与 `st_day_burst_ratio` 相关；`beh_hour_hhi` 与 `st_hour_entropy` 反向同源。任何替换同样需在 U 3 种子 + D1 两切点复核（本轮未验证替换）。
5. **C1**：无需修改协议；本轮结果支持「Round 2 行为/EDA 扩展在现数据上不产生超过 MDE 的增量」，可作为平台期证据的一部分。若要继续，建议把搜索空间从「加更多手工行为特征」转向「验证型新划分/残差条件交互/更有效的结构表征」，而不是继续扩大 `beh_` 维度。

---

## 6. 警示与边界

1. **没有读 oot flag**；本文件所有数字均来自 U（train+test 池）、D3（train）与 D1（train 子窗）。T1/T2 未评估；不得把本文件的 U 数字与 `MODEL_1` 的 T1/T2 数字混比。
2. **U 的用户重叠**：train 与 test 行来自同一批 2000 用户（test 用户 ⊆ train），标签完全持续；U 是「已知用户 + 两窗重复测量」，不是新用户独立泛化。所有 U 读数仍可能包含用户记忆。
3. **`eda_` 选择偏差**：EDA 谓词来自 EDA_1 在 train 标签上的扫描；U 的 test 行和 train 行共享同一批用户与连续标签，无法消除选择偏差。`struct+eda` 在 U 上为 −0.0172 是直接反证。
4. **事后紧凑子块**：`beh_core`/`eda_core` 是看到完整块 null 后按假设压缩的探索；没有做多轮多重比较校正，只能当作 shadow 线索，不能作为验证结论。
5. **MDE**：U 配对 Δ 的 MDE80 ≈ 0.030–0.043，D1 ≈ 0.030–0.062，D3 ≈ 0.024–0.042；所有观测 Δ 都远小于 MDE80，因此结果应解读为「未检出增量」，不是「证明零效应」。
6. **XGB 超参固定**：所有集合都用 C4 固定 `XGB_FIXED`；没有为 `beh`/`eda` 调参。若改变深度/列采样/正则，结果可能不同，但按协议不做事后调参。
7. **特征命名 note**：`beh_night_x_burst` / `beh_weekend_x_burst` 实际是 night/weekend 份额 × `log1p(n_events)`（体量交互，不是 `st_day_burst_ratio` 的乘积）；名称沿用代码，解读时以定义为准。

---

## 7. 文件与复现

```sh
uv run python -m experiments.campaign.beh2_eval        # U + D3 + D1（4 sets）
uv run python -m experiments.campaign.beh2_compact     # U + D3 compact 子块
uv run python -m experiments.campaign.beh2_compact_d1  # D1 compact 子块
```

| 文件 | 内容 |
|---|---|
| `experiments/campaign/beh2_features.py` | `beh_`/`eda_` 特征构造（任意 LazyFrame + 窗口边界）；D1 用的 `struct_features` 参数化副本（与 C4 逐位一致） |
| `experiments/campaign/beh2_eval.py` | U/D3/D1 全量对比 + cluster CI + paired Δ + 多 seed + 重要性 |
| `experiments/campaign/beh2_compact.py` | `beh_core` / `eda_core` 紧凑子块 U+D3 |
| `experiments/campaign/beh2_compact_d1.py` | 紧凑子块 D1 两切点 |
| `results/campaign/beh2_eval.json` | 所有主结果（metrics、CI、Δ、fold AUC、gain） |
| `results/campaign/beh2_compact.json` | 紧凑块 U/D3 |
| `results/campaign/beh2_compact_d1.json` | 紧凑块 D1 |
