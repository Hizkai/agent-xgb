# SEMANTICS_2 — Round 2：语义块能否在 `struct` 之上带来可辩护的增量

> Campaign Round 2 / Semantic（C3）。协议：`docs/campaign/PROTOCOL_V2.md`（v2）+ `metrics_version: v1`；model seed 42、bootstrap 20261220、U 折种子 {42, 20261220, 7}（折哈希与 C4 MODEL_1 完全一致：`7cf0b5d7…` / `cca3c972…` / `033244c4…`，`struct` 读数逐位复现 0.6541 [0.5976, 0.7073]）。
> 代码：`experiments/campaign/semantics_v2_block.py`（语义块）、`c3_round2.py`（U/D3/D1 主评估）、`c3_round2_mcw.py` + `c3_round2_d1_mcw.py`（机制诊断）、`c3_round2_dsh.py`（DSH namer）、`c3_round2_report.py`（本文件生成器）；结果：`results/campaign/c3_round2*.json`。
> 纪律：只用 train+test（U / D3 / D1 发现通道）；**没有读 oot flag，也没有读 oot 事件**。`sem_` 不含任何拟合统计量（正则 + 固定 host 表），fold-local 与 as-of 自动成立。

---

## 0. 结论速览

1. **不能。** 15 维语义块 `sem_` 叠在 C4 的 `struct`（48 维）上，在三条发现通道上都没有可辩护的正增量：
   - **U**（train+test 池 3910 行，5 折用户分组 × 3 seed，整簇配对 bootstrap B=2000）：seed 42 ΔAUC = **−0.0178 [−0.0457, +0.0095]**（MDE80 0.0386），3 个 seed 全为负（均值 −0.0148）。
   - **D3**（train 2 折 OOF）：ΔAUC = −0.0005 [−0.0245, +0.0246]，中性。
   - **D1**（train 内时间代理）：主切点 2010-06-30 ΔAUC = +0.0043 [−0.0280, +0.0384]（中性）；敏感性切点 2010-04-30 +0.0284 [+0.0009, +0.0565]（CI 下界刚过 0、低于 MDE80，suggestive；且没有任何单一组能复现这个量级，见 §3.5）。
   - 发现门：**A1、A2 都不过**（见 §3.6）。
2. **与 placebo 不可区分。** 用户级置换 placebo（把 `sem_` 在用户间随机置换）U seed 42 ΔAUC = −0.0194 [−0.0386, −0.0000]，3 seed 均值 −0.0146——和真块（−0.0178 / −0.0148）几乎一样。语义块对未见用户的贡献 ≈ 15 列噪声。
3. **不是正则化掩盖。** 固定 XGB 的 `min_child_weight=5` 确实让树无法在稀有场景命中（leak 12 行 / keylogger 3 行）上分裂；但放宽到 mcw=1 后 baseline 自身略降（3 seed 均值 0.6392 → 0.6362），`struct+scen` 相对 `struct(mcw1)` 仍无增量（Δ 均值 −0.0017，1/3 seed 为正），placebo 仍是 −0.0093。
4. **消融（S5a，完整 − 移除）没有一组的 CI 下界 > 0**：去场景组 +0.0094 [−0.0001, +0.0190]、去求职组 +0.0056 [−0.0064, +0.0181]、去远程组 +0.0017 [−0.0192, +0.0240]。三组单独加到 `struct` 上：场景组 −0.0172 [−0.0300, −0.0051]、求职组 −0.0195 [−0.0379, −0.0008]（两者显著为负），远程组 −0.0013 [−0.0214, +0.0184]（中性）。
5. **语义块单独用**（15 维）：U AUC 3 seed 均值 0.5827（seed 42 0.5816 [0.5268, 0.6370]），高于随机、明显低于 `struct` 0.6392；D3 0.6124。
6. **D1 的结构性发现**：train 窗内 9 个泄密页用户**全部在 7–8 月才命中**（拟合窗 0 个、评分窗 9 个），所以任何「先拟合、后打分」的时间切分都无法从拟合窗学到泄密页规则——D1 在结构上无法验证场景页对 T2 的价值（§3.5）。
7. **DSH namer 真实调用 3 次（已缓存）**：在 `struct` 残差上挖出的 2 个 host 子群 **2/2 弃权**（与 W3 的 5/5 一致）；对 C2 EDA 的远程访问 host 对给出 `ok`（`host_dict`，confidence 0.61），但该组在 U 上中性（−0.0013）。
8. **建议**：`sem_` 整块不进最终候选；场景页（leak / keylogger）只可能在 T2（已知用户跨时间）上有用，且需要能在稀有事件上分裂的模型——这只能由 C4 的里程碑 harness 读，本轮无法在发现通道确认（§5）。

---

## 1. 语义块 `sem_`（15 维）

只取 SEMANTICS_1 里有信号的部分（三类场景页），加上 C2 EDA_1 §4.4 / P2-a 的两个时间集中度与远程访问强度编码。
原则：**紧凑**（15 列）、**窗口长度稳健**（占比 / per-active-day / 窗口内位置；不用绝对日期与原始计数）、**无拟合统计量**（fold-local / as-of 自动成立）、**无命中 = 0（命中指示）或 NaN（比例 / 位置，交给 XGB 原生缺失处理）**。

| 列 | 组 | 定义 | 无命中 |
|---|---|---|---|
| `sem_leak_hit` | scen | 泄密文档页命中（路径含 `Gur_Erny_Fgbel` / `The_Real_Story_About_DTAA` / `Julian_Assange`） | 0 |
| `sem_keylogger_hit` | scen | 键盘记录页命中（`NNXrlybttre` token ∪ 明文 `keylog/spectorpro/webwatcher/spyware` ∪ 厂商 host 正则） | 0 |
| `sem_scenario_hit` | scen | 三类场景页任一命中 | 0 |
| `sem_scenario_night_frac` | scen | 场景页事件中 00:00–06:59 的占比 | NaN |
| `sem_scenario_last_pos` | scen | 末次场景页命中在用户窗口内的位置（0=首事件，1=末事件） | NaN |
| `sem_job_hit` | job | JobHunting 页命中（路径含 `WboUhagvat`） | 0 |
| `sem_job_employer_share` | job | 雇主 / 国防承包商站求职页事件 ÷ 窗口事件 | NaN |
| `sem_job_board_share` | job | 招聘站 / 门户求职页事件 ÷ 窗口事件 | NaN |
| `sem_job_per_active_day` | job | 求职页事件 ÷ 活跃天 | NaN |
| `sem_job_first_pos` | job | 首次求职页命中的窗口内位置 | NaN |
| `sem_job_last_pos` | job | 末次求职页命中的窗口内位置 | NaN |
| `sem_job_span_frac` | job | 求职页首末命中跨度 ÷ 窗口跨度 | NaN |
| `sem_job_lastq_share` | job | 落在窗口最后 25% 的求职页事件占比 | NaN |
| `sem_remote_share` | remote | `gotomeeting.com` + `logmein.com` 事件 ÷ 窗口事件 | NaN |
| `sem_remote_per_active_day` | remote | 同上 ÷ 活跃天 | NaN |

train 支撑（与 SEMANTICS_1 一致）：leak 9 用户 / 9 正例，keylogger 3 / 3，scenario 663 / 49，job 655 / 41，remote 550 用户。
单特征 train AUC（全体，未命中记最低风险）：`sem_scenario_night_frac` 0.604、`sem_job_lastq_share` 0.564、`sem_job_first_pos` 0.563、`sem_remote_per_active_day` 0.560、`sem_scenario_hit` 0.586。

---

## 2. 评估协议

| 轨 | 数据 | 切分 / 拟合 | 统计 |
|---|---|---|---|
| **U**（主选择） | train+test 池 3910 行 / 185 正例行 / 2000 用户 / 99 正例用户 | `StratifiedGroupKFold(5, shuffle, seed)`，group=用户，seeds {42, 20261220, 7}；固定 XGB（C4 `XGB_FIXED`） | 用户整簇 bootstrap（B=2000，seed 20261220）：AUC CI、配对 ΔAUC / ΔAP / ΔR@5%（同一批重采样）；按窗口分层 + user-mean |
| **D3** | train 2000 行 / 99 正例 | `StratifiedKFold(2, shuffle, 42)`，固定 XGB | `evaluation.paired_delta`（B=2000） |
| **D1** | train 事件按 2010-06-30（主）/ 2010-04-30（敏感性）切两半 | 拟合窗特征 → 拟合；评分窗特征 → 打分；标签 = train 全窗 flag | `evaluation.paired_delta`（B=2000） |

配置：`struct`、`struct+sem`、去一组（`-scen` / `-job` / `-remote`）、单组（`+scen` / `+job` / `+remote`）、`sem` 单独、`struct+sem_placebo`（`sem_` 在用户间置换；U 轨按用户整块置换并保持窗口顺序，D1/D3 按行置换）。
D1 的 `struct` 子窗特征用 C4 自己的 `model1_features.structural_features` 构造（临时把 `data.scan_events` 指向过滤后的事件流），保证与基线逐列一致。

---

## 3. 结果

### 3.1 U（seed 42，整簇 CI）

{{T_U}}

### 3.2 U 多种子

{{T_USEED}}

### 3.3 消融：完整 − 移除一组（S5a）

{{T_S5A}}

### 3.4 D3（train 2 折 OOF）

{{T_D3}}

### 3.5 D1（train 内时间代理）

主切点与敏感性切点都按预注册跑；主切点为准，敏感性切点只看方向。

主切点 2010-06-30 的场景页命中分布：

{{T_D1HITS}}

**结构性发现**：两个切点下泄密页在拟合窗里**一个都没有命中**（9 个用户全部在评分窗才出现），键盘记录页拟合窗 0–1 人。
也就是说，任何「先拟合、后打分」的时间切分都无法从拟合窗学到泄密页规则（训练时该列恒为 0），D1 在结构上不能验证场景页对 T2 的价值。
T2 的拟合窗是 train+test（泄密页 9 + 3 用户），不存在这个问题——但那只能由里程碑读取回答。

{{T_D1}}

S5a（D1）：

{{T_D1S5}}

敏感性切点上 `struct+sem` 的 +0.028 来自求职时间特征与远程访问强度的组合：单组都复现不了（`struct+job` −0.0032、`struct+scen` +0.0123、`struct+remote` +0.0136；去掉任一组后 +0.016~+0.032），而 D1 单次拟合、99 个正例下 SE≈0.014——**只能记 suggestive，不构成可辩护增量**。

### 3.6 发现门 A1–A3（`struct+sem` vs `struct`）

{{T_GATES}}

### 3.7 机制诊断：`min_child_weight`

固定 XGB 的 `min_child_weight=5`（子节点 hessian 和下限）使树无法在稀有场景命中上分裂（leak 12 行、keylogger 3 行，Σh < 5）。
把 `min_child_weight` 放宽到 1 后（其余超参不变），3 个 seed：

{{T_MCW}}

`struct(mcw1) − struct(fixed)` 的整簇配对 Δ：{{T_MCWB}}

结论：放宽后 baseline 自身略降，`struct+scen` 相对 `struct(mcw1)` 仍无增量（均值 −0.0017），placebo 仍为负（−0.0093）。**语义块在未见用户上没有超出 `struct` 的信息。**

### 3.8 D1 × 两种模型设置

{{T_D1M}}

D1 主切点上 `struct(mcw1)` 明显高于 `struct(fixed)`（0.7604 vs 0.7055，Δ +0.0550 [+0.0191, +0.0933]），但敏感性切点上两者无差别（0.7133 vs 0.7166，Δ −0.0034 [−0.0282, +0.0209]）——**mcw 的效果跨切点不稳定**。D1 的拟合窗与评分窗是**同一批用户**（已知用户跨时间），更松的叶节点可能让模型记住用户级行为指纹（与 T2 的 cohort 识别机制一致，不是新用户泛化），但这条线索本身不稳健。语义块在两种设置下都没有稳定超过各自的 `struct`。

---

## 4. DSH 语义 agent（真实调用）

在 U 池上用 `struct` 的 seed-42 OOF 残差（用户级 `g = p − y`、`h = p(1−p)`）跑 W3 矿工（`agentxgb.miner.mine_candidates`，`min_users=30`、`max_hit_rate=0.2`、`min_set_size=2`），把前 2 个匿名 host 子群交给 `agentxgb.loop.NamerClient`（`agentxgb-namer` preset，缓存 `.cache/agentxgb/namer_cache.json`）；另加 1 个来自 C2 EDA 的语义候选（远程访问 host 对）。3 次真实 DSH 调用，0 次缓存命中，0 次错误。

{{T_DSH}}

`ok` 响应详情：

{{T_DSHOK}}

读法：残差里没有可命名的语义 host 子群（矿工 0 个显著富集 host；namer 对混合 host 集合 2/2 弃权，与 W3 5/5 一致）；namer 对「先验语义明确」的 host 对能给出可审计的定义与反例，但不会提出更宽的正则（只给了 `host_dict`），而该组在 U 上本来就中性。

---

## 5. 结论与建议

**进最终候选的语义特征：无。** 证据：U 轨 3 seed 全为负且与 placebo 同读数；D3 中性；D1 主切点中性（敏感性切点 suggestive）；S5a 无一组 CI 下界 > 0；mcw 放宽后仍无增量；A1 / A2 不过。

| 语义特征 | 结论 | 依据 |
|---|---|---|
| `sem_` 整块（15 维） | **不进** | U −0.0178（3 seed 全负）、D3 −0.0005、D1 +0.0043；与 placebo 不可区分 |
| 场景组 `G_scen`（leak / keylogger / scenario + 夜间占比 / 末次位置） | **不进 U 主线**；T2 上是待验证假设 | U 显著为负（−0.0172）；D1 拟合窗无泄密命中，无法验证；T2 需能在 12 行上分裂的模型（mcw=1 或规则层） |
| 求职组 `G_job`（JobHunting 时间集中度） | **不进** | U 显著为负（−0.0195）；D1 中性偏负 |
| 远程组 `G_remote`（gotomeeting / logmein 强度） | **不进**（唯一中性组） | U −0.0013 [−0.0214, +0.0184]；D3 +0.0043 [−0.0114, +0.0195]；D1 +0.0123 [−0.0163, +0.0389] |
| host L2 / 解码词类 / 序列特征（Round 1） | 继续不进 | SEMANTICS_1 已判噪声，本轮未再测 |

**给协调者 / C4 的三条具体建议**

1. 语义侧在发现通道上已到顶：场景页在 train 上 100% 精确，但只有 12 个用户行；在未见用户轨（U）上不改变 AUC，在时间代理（D1）上无法被学到。**不要再花轮次在语义候选上**；把发现期预算转向 `struct` 的行为 / 节律生长（C4 MODEL_1 §5.2）。
2. T2 上有一个**未验证的假设**：泄密页 / 键盘记录页是跨时间识别 9 + 3 个用户的近乎完美标记（这批用户跨窗持续为正）。若要在 T2 利用，需要 (a) `min_child_weight=1`（固定 XGB 无法在 12 行上分裂），或 (b) 规则层 / base margin。是否值得花一次里程碑读取去验证，应由协调者在基线冻结前决定——本轮没有读 oot，不作任何 T2 宣称。
3. D1 附带线索（**不稳定，仅供参考**）：主切点上 `struct` 在 mcw=1 下 D1 AUC 0.7604 vs 固定 0.7055（Δ +0.0550 [+0.0191, +0.0933]），敏感性切点上无差别（−0.0034 [−0.0282, +0.0209]）。不足以建议改超参；这是 C4 的调参域。

---

## 6. 合规修正与诚实边界

1. **Round 1 的一处合规修正**（已在 `docs/campaign/SEMANTICS_1.md` 顶部加勘误）：`intent.keylogger_plaintext` / `intent.keylogger_any` 原正则含 `computer-monitoring`，该词来自 Round 1 对 oot 无标签 unit 清单的查看（PROTOCOL_V2 §3.5.4 不允许）。Round 2 已删除；train/test 命中完全不变（train 4 unit / 3 用户，test 0）。其余匹配器只来自 train。本轮评估与选择只用 train+test。
2. 所有数字都是发现通道读数：B=2000（最终确认按协议用 B=5000）；U 3 seed 中 seed 42 为主读数；D1 绝对值不可外推（PROTOCOL_V2 §3.4 的 caveat，见 §2）。
3. `sem_` 的谓词在 Round 1 是看过 train 标签后发现的，因此 U / D3 的点估计偏乐观——这只会让「无增量」的结论更稳。
4. D1 的 placebo 是按行置换（拟合窗与评分窗各自独立置换），因此它比真块差是预期内的；它只说明「15 列随机特征在该轨上有害」，不能当作同基数非语义对照的严格版本（S5b 需要频次分位桶 + 200 次随机分组，本轮未做）。
5. mcw=1 诊断改变了超参，只用于机制说明；它不是候选模型的建议读数。
6. DSH namer 只用于命名 / 评审，没有把它的输出并入任何特征。

---

## 7. 复现

```sh
uv run python -m experiments.campaign.c3_round2          # U (3 seed) + D3 + D1，主结果 -> results/campaign/c3_round2.json
uv run python -m experiments.campaign.c3_round2_mcw      # U × {fixed, mcw1} 机制诊断
uv run python -m experiments.campaign.c3_round2_d1_mcw   # D1 × {fixed, mcw1}
uv run python -m experiments.campaign.c3_round2_dsh      # 矿工 + DSH namer（已缓存，重跑命中缓存）
uv run python experiments/campaign/c3_round2_report.py   # 由 JSON + 本模板生成 SEMANTICS_2.md
```

未改动 C4 的 `model1_*` 文件（只 import `model1_features` / `model1_run`）；`semantics_v2.py` 只删了 oot 来源的两个正则词。
