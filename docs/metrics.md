# 评价指标与统计协议（预注册 v1）

> 状态：**预注册（pre-registered）· 冻结**。本文件是 RSI 裁决的唯一指标依据（owner 要求：先确认评价指标，这是 RSI 的关键）。
> 版本：v1 · 2026-12-20 · 作者：W1（Lead）
> **变更控制**：指标定义、阈值、种子、切分协议一经冻结不得事后修改。任何修改必须升版本号（v2…）、经协调者/owner 批准、并声明此前所有跨版本比较作废。实验结果不理想时改指标 = 选择过拟合，按泄漏处理。

---

## 1. 任务定义

- **任务**：CERT r5.2 用户级 insider threat 二分类。样本 = 用户 × 时间窗（本数据集中每个 split 内每个用户恰一行），标签 `flag ∈ {0,1}` 表示该用户在**该时间窗内**是否表现出恶意内部人行为（5 类场景：wikileaks 上传、求职+USB 窃取、keylogger+冒充邮件、他人机器搜文件+个人邮箱外发、离职后 Dropbox 上传）。
- **特征来源**：仅 URL 序列（`urls` + `timestamps`，host / path / 时间）。**任何特征、词表、规则、超参的选择不得接触 test / oot 的 `flag`**。
- **下游模型**：XGBoost（固定种子与超参，见 §6.4）。输出连续风险分 `y_score`，评估的是**排序质量**（安全团队按分数从高到低调查有限人数），不是某个固定阈值下的分类。

## 2. 数据角色与防泄漏

| Split | 时间窗 | 行数 | 正例 | 正例率 | 事件数 | 角色 |
|---|---|---|---|---|---|---|
| `train` | 2010-01-02 ~ 2010-08-31（8 个月） | 2000 | 99 | 4.95% | 28,797,917 | 拟合 + 内部切分做 select（agent 唯一可见决策依据） |
| `test` | 2010-09-01 ~ 2010-09-30（1 个月） | 1910 | 86 | 4.50% | 3,472,973 | holdout 确认集：**只给评估器**，只暴露聚合指标；里程碑式使用，不做逐轮反馈 |
| `oot` | 2010-10-01 ~ 2011-06-01（8 个月） | 1888 | 76 | 4.03% | 26,496,443 | **North Star 报告集**：最终只读一次、只报聚合；对生长 agent 物理不可见（连聚合分数也不给） |

（行数/正例率来自 `DATA_SCHEMA.md`；事件数与时间窗为 W1 实测勘察，见 §7。）

**纪律（对应 method.md §5.1「一切看了 y 的步骤都在切分内部做」）**：

1. `train.flag` 可用于拟合与 train 内部 select。`test.flag` / `oot.flag` 只能由评估器（`agentxgb.evaluation`）在打分完成后读取，产出聚合指标；禁止进入特征工程、词表选择、规则设计、超参搜索。
2. host 词表、规则字典、任何统计量**只在 train 上拟合**。test 的 host 全部 ⊆ train（实测）；oot 有 4 个 train 未见 host（keylogger 类站点，见 §7）——词袋对它们天然为零，这是冷启动考点，不是补词表的理由。
3. **用户跨 split 重叠**（同一批员工出现在三个窗口）不构成泄漏，前提是：特征只用**本 split 窗口内**的事件；任何 split 的 flag 不作为另一 split 的特征。本 harness 逐 split 独立解析事件，天然满足。
4. **时间边界**：三个 split 的时间窗互不相交，且标签定义在各自窗口内（无跨窗标签窗），故不需要 method.md 中滚动样本式的 30 天 embargo；若未来改造为滚动 T0 样本，必须恢复每个边界 30 天 embargo。
5. **OOT 读取预算（预注册）**：全项目共 **2 次**。第 1 次 = 本次基线里程碑（B0/B1/B2b，记录于 `reports/baseline.md`）；第 2 次 = 最终 Go/No-Go。两次之间任何代码不得读取 `oot.flag`。test 同样只在里程碑评估（基线、最终），不做逐轮调参反馈。
6. 事件缓存（`.cache/`）不含 flag；flag 与事件在代码路径上分离（`data.load_split` 默认不带 flag，`data.load_labels` 显式取标签，仅评估/训练脚本调用）。

## 3. North Star 主指标：**OOT ROC-AUC**

**定义**：`roc_auc_score(y_true, y_score)`（sklearn，Mann–Whitney U 统计量，含并列校正），在 OOT 上计算，一次性读数。

**选择理由**（类别不平衡 ≈4–5%，为什么不是 PR-AUC）：

1. **统计功效是硬约束**：OOT 只有 76 个正例。ROC-AUC 的 Hanley–McNeil 标准误 ≈ 0.031（A≈0.8 时）；AP 只由排序顶部的少数正例决定，同样本量下 bootstrap SE 通常 0.04–0.06，配对 ΔAP 的 CI 宽到几乎任何真实改进都「不显著」——以 AP 为主指标会让 RSI 接受门永远过不了，循环停摆。ROC-AUC 用到全部 76×1812 ≈ 13.8 万个正负对，是这个小正例样本量下**最稳定的排序质量估计**。
2. **与方法文档预注册机制一致**：method.md 的 shadow 累积 ΔAUC、配对 CI、MDE 讨论（ΔAUC 0.005 量级）全部以 ROC-AUC 为量纲。换主指标需要重推全部阈值，违背「验证器先于生成器」。
3. **任务用途是全局排序**：下游按分数排序调查用户，ROC-AUC 度量整体排序质量，且对阈值不敏感、对类别先验不敏感（4–5% 的不平衡属中度，ROC-AUC 的「不平衡下偏乐观」问题在此程度有限）。
4. **对「ROC-AUC 高但顶部没用」的风险用护栏指标兜底**（而非换主指标）：AP 与 Recall@Top-K 作为**预注册护栏**同步报告，接受判据要求它们不显著变差（§6.2）。任何「AUC 涨但护栏显著跌」的候选拒绝。

**诚实边界**：4–5% 正例率下 ROC-AUC 对「顶部精度的改善」不如 AP 敏感；因此最终报告必须同时给出 AP 与 Recall@K，单看 North Star 一个数不构成完整结论。若未来数据正例数大幅增加（≥1000），可在 v2 中把 AP 升为共同主指标——现在不行。

**解读约束（v1 增补，不改任何阈值/定义/种子/切分；依据 §7 第 6 条勘察发现）**：本数据 test/oot 用户 **100% 与 train 重叠**（无未见用户）。因此：

- **OOT North Star 的含义 = 「已知用户的跨时间（out-of-time）排序质量」**，混入了用户识别与标签跨窗持续，**不是对新用户的泛化**。
- **对新用户泛化的诚实估计 = train OOF（未见用户）AUC**。基线实测 OOF ≈ 0.54–0.57（近随机），而 in-sample ≈ 0.995–1.000、OOT 高达 0.92（B2b）——差距主要由「记住已见用户」驱动。
- **宣称规则**：凡称「泛化提升 / 语义增量可迁移到新用户」必须引用 **train OOF** 的配对 CI；凡称「已知用户跨时间稳定性」引用 OOT。不得用 OOT 的巨大 Δ 宣称泛化（OOT B2b−B0 Δ0.245，但 OOF 同对比 Δ0.007 且 CI 含 0）。
- RSI 候选接受/晋升一律以 train OOF 裁决（§6 不变）；OOT 仅作里程碑稳定性读数。建议 W4 增补「用户不相交」稳健性评估与审计三问（不改本协议，作为附加读数）。

## 4. 指标定义与实现口径

所有指标由 `agentxgb.evaluation` 统一实现，输入 `y_true`（0/1）与 `y_score`（连续分，越大越可疑）。

| 指标 | 定义 / 口径 | 角色 |
|---|---|---|
| `roc_auc` | Mann–Whitney U：`P(score_pos > score_neg) + ½·P(并列)`；sklearn `roc_auc_score`（梯形积分 ROC，等价） | **North Star（OOT）** |
| `average_precision` | AP = `Σ_n (R_n − R_{n−1})·P_n`，按分数降序逐阈值累加，**阶梯式、不做 11 点插值、不做梯形插值**；sklearn `average_precision_score` 口径。本文「PR-AUC」一律指此 AP | 护栏 + 报告 |
| `recall_at_k` | 取分数最高的 K 个样本（K = ceil(k%·n)），`Recall@K = TP@K / n_pos`。k ∈ {1%, 2%, 5%}；另报固定 `recall_at_100`（K=100，跨 split 可比） | 护栏（5%）+ 报告 |
| `precision_at_k` | `Precision@K = TP@K / K`，同上 K | 报告 |
| `ks` | `max_t |TPR(t) − FPR(t)|`，sklearn `roc_curve` 上取最大差 | 报告 |

**并列与确定性口径**：
- AUC / KS / AP 的并列处理沿用 sklearn（rank 平均）。
- Top-K 选取：按 `(−score, sample_id)` 字典序排序取前 K（sample_id 升序打破平局），保证跨运行、跨模型可比且确定性。评估器必须接收 `sample_ids`。
- 退化情形：单一类别的（子）样本上 AUC/AP/KS 无定义 → 返回 `NaN` 并在 bootstrap 中跳过该重采样（计数上报）；`n_pos=0` 时 Recall 无定义同上。

**每次评估必须随指标上报**：`n, n_pos, n_neg, pos_rate`（聚合，不含任何逐样本信息）。

## 5. 统计协议（RSI 用）

### 5.1 配对 bootstrap（Δ 的 CI）

- **重采样单位**：`sample_id`（用户）。本数据每 split 每用户一行，样本级 = 用户级；若未来一个用户多窗，必须按用户整簇重采样（cluster bootstrap），不得拆散同一用户。
- **过程**：对同一批样本的两个模型分数 `score_a, score_b`（配对），有放回重采样 n 个用户，B 次；每次计算 `Δ* = M(a*) − M(b*)`；取 **percentile 95% CI** `[quantile(Δ*, 0.025), quantile(Δ*, 0.975)]`。点估计 = 全样本 Δ。
- **B ≥ 2000**（默认 2000；最终里程碑报告用 5000）。**种子固定 20261220**（`BOOTSTRAP_SEED`），模型种子 42（`SEED`）。同一次比较的所有指标共用同一批重采样索引（保证跨指标一致）。
- 退化重采样（单一类别）跳过并计数；跳过率 > 1% 时报警（本数据正例率 4%、n≈1900，理论上 ≈ e^−76 ≈ 0，不会触发）。
- 附报：`SE_Δ = std(Δ*)`、`MDE80 ≈ 2.8·SE_Δ`（双侧 α=0.05、80% 功效的正态近似）、描述性双侧 bootstrap p 值 `2·min(P(Δ*≤0), P(Δ*≥0))`（不作唯一裁决依据）。

### 5.2 MDE / 功效的现实提醒（预注册）

OOT 76 正例 / test 86 正例下的理论量级（Hanley–McNeil，A≈0.8）：

| 量 | OOT | test |
|---|---|---|
| 单模型 AUC SE | ≈ 0.031 | ≈ 0.029 |
| 配对 ΔAUC SE（相关 ρ=0.90） | ≈ 0.014 | ≈ 0.013 |
| 配对 ΔAUC SE（ρ=0.95） | ≈ 0.010 | ≈ 0.009 |
| 配对 ΔAUC SE（ρ=0.99） | ≈ 0.004 | ≈ 0.004 |
| MDE80 ≈ 2.8·SE_Δ（ρ=0.95） | ≈ 0.027 | ≈ 0.026 |

结论（写死，防止事后乐观解读）：

1. **ΔAUC ≈ 0.005 在本数据上基本不可检测**（需要 ρ>0.999 的配对相关，现实中罕见）。method.md 引用的「0.005 需 14.5 万配对样本」是临床 ROC 估算，本数据 n≈1900、正例 76，远小于该量级——**不得以「文献说 0.005 可测」为由宣称小增益**。
2. 现实可检测的 ΔAUC 约 **0.01–0.04**（取决于配对相关，须用每次比较实测的 `SE_Δ` 重算 MDE80，不得沿用本表）。
3. **可以宣称的**：select 上配对 CI 下界 > 0、跨折方向一致、且 Δ ≥ 实测 MDE80 的提升；最终结论以 OOT 一次性读数为准（OOT 上同样报 CI，但 OOT 不做接受决策，只做里程碑报告）。
4. **不可以宣称的**：CI 含 0 的「数值上涨」；低于 MDE80 的单轮/单折数字（只能记为 suggestive，继续累积证据）；AP 或 Recall@K 单独显著而 AUC 不显著时的「全面超越」（只能宣称对应维度的改进）。
5. Recall@K 的粒度提醒：OOT top-1% 只有 19 人，移动 1 个正例 = recall 跳变 1/76 ≈ 0.013；小 K 指标噪声大，护栏判断以 5%（94 人）为主。

### 5.3 两折 / 方向一致检查

- **select 协议**：train 内 **按用户分层 2 折**（`StratifiedKFold(n_splits=2, shuffle=True, random_state=42)`，按 flag 分层保证两折正例数均衡），OOF 预测：每个用户由「另一折用户训练的模型」打分。模型选择、候选接受只看 OOF 聚合。
- **方向一致**：候选 vs main 的 Δ 在**两折上同号且均 > 0** 才算方向一致。任一折反号 → 不接受，进案例库。
- 为什么不是时间折：本数据每用户每 split 一行、标签定义在整个窗口上，train 内部无法按行做时间切分；按事件时间构造子窗特征会改变样本定义（标签窗与特征窗错位），留作 W4 的稳健性读数，不作为主 select。test（9 月）与 OOT（10 月起）提供真正的时间外推检验，但只归评估器。
- **过拟合读数**：`select Δ − test Δ`（两者都是聚合）；差额 > 50%·select Δ 触发 method.md 的停止条件③（复查选择过程）。

## 6. RSI 接受判据（预注册，不得事后改）

### 6.1 比较对象

候选 = 「当前 main 特征集 + 一个编辑 op 产生的新特征组」；对照 = 当前 main（进入 shadow 时的 main 为累积基线，method.md §5.6）。每轮全量重训、固定超参/种子（§6.4），配对比较。

### 6.2 接受门（全部满足才接受；单轮不做最终晋升决策）

| # | 门 | 阈值 |
|---|---|---|
| G1 | select（train OOF）配对 bootstrap ΔROC-AUC 95% CI 下界 | **> 0** |
| G2 | 两折方向一致 | 两折 Δ 均 > 0 |
| G3 | 效应量 | Δ ≥ 实测 MDE80（=2.8·SE_Δ，同批 bootstrap 算出）；且作为「有意义改进」的目标线 **Δ ≥ 0.01**（薄特征集 Go 线，method.md §5.6） |
| G4 | 护栏：ΔRecall@5% 非劣 | 95% CI 下界 ≥ **−0.05**（预注册非劣界） |
| G5 | 护栏：ΔAP | CI 下界 ≥ **−0.03**（预注册非劣界；AP 噪声大，只防显著恶化） |
| G6 | 人工签署 | 新标签/定义变更进 active 前人工签署（HITL，method.md §5.7） |

- G1–G3 任一不过：候选留 shadow 继续累积（多轮配对重训，累积 Δ 的 CI 用同一机器），或拒绝进案例库。**低于 MDE 的单轮数字不得进入裁决**（method.md §5.6）。
- 语义候选还须过 method.md 的廉价预筛（placebo、同基数非语义对照 G_ctl/G_rand）——那是 W3 的实现范围，本文件只固定其下游裁决量纲（ΔROC-AUC + 配对 CI）。
- **最终结论**：OOT 一次性读数（第 2 次读取）报 North Star + 全部辅指标 + ΔCI；OOT 不做接受决策。test 作里程碑确认。

### 6.3 停止条件（沿用 method.md §5.6，量纲固定为本文件指标）

连续 3 轮累积 ΔCI 含 MDE 且上界 < 0.01 → 平台期停；select−test 增益差 > 50% → 停并复查；发现泄漏 → 全部历史评估作废重跑。

### 6.4 模型与训练口径（基线起冻结）

- XGBoost `XGBClassifier`：`n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, scale_pos_weight=1, tree_method=hist, random_state=42, n_jobs=8`。**不做早停、不在 test/oot 上调参**；基线阶段超参先验固定，任何调参只允许在 train OOF 上进行且须记录。
- 特征只在 train 拟合（词表、规则、统计量）；缺失值交 XGB 原生 NaN 处理。
- 评估器输入输出契约见 §8；W3/W4 必须复用 `agentxgb.evaluation`，不得自写指标。

## 7. 确认记录（为什么确认这套指标）

**数据勘察结果（2026-12-20，W1 实测，未读 test/oot flag）**：

1. 三 split 各 2000/1910/1888 行，每用户一行；urls/timestamps 逐行对齐检查 **0 违例**；URL 全部带 `http(s)://`、无端口、host 全小写（path 含大小写混合的维基式标题）。
2. 事件量：train 28,797,917（均值 14,399/用户，最大 50,000）；test 3,472,973（均值 1,818）；oot 26,496,443（均值 14,034）。
3. **host 全集很小：train 467 个**（test 463 ⊆ train；oot 470，其中 4 个 train 未见：`www.actualkeylogger.com`、`www.dailykeylogger.com`、`www.webwatchernow.com`、`www.wellresearchedreviews.com`——恰是场景 3 的 keylogger 类站点，构成天然的语义泛化/冷启动考点）。
4. 场景 host 在 train 的位次：wikileaks.org 仅 9 用户（rank 461/467，极尾）；indeed.com rank 341；4shared.com rank 448；dropbox.com rank 136；monster.com rank 91；careerbuilder.com rank 35。**Top-200 词袋覆盖头部场景 host，但漏掉 wikileaks/indeed/4shared 等尾部**——这正是 B1 种子规则与后续语义生长的增量空间，也是「语义 vs 词袋」对照的可检验预测。
5. **窗口长度漂移**：test 只有 1 个月（事件量约为 train/oot 的 1/8），train/oot 均 8 个月。原始计数类特征在 test 上系统性偏小（协变量漂移）；B0 同时提供窗口稳健的比率/强度特征，报告必须披露此漂移。OOT 与 train 窗长一致，North Star 读数不受此影响。
6. **用户全重叠（基线运行后勘察发现，仅 sample_id 元数据 + train flag）**：train∩test = 1910（test 全部）、train∩oot = 1888（oot 全部），**test/oot 中未见用户均为 0**。train 内 in-sample AUC ≈ 0.995（B0）/1.000（B2b），而 OOF（未见用户）AUC ≈ 0.543/0.550。结论：外部 split 读数被「用户识别 + 标签跨窗持续」混淆，不能当泛化；据此在 §3 增加解读约束（不改阈值）。详见 `reports/baseline.md` §7 有效性审计。

**确认逻辑**：任务 = 稀有正例（4–5%）下的用户排序；正例绝对数（76/86/99）小到统计功效成为第一约束 → 主指标必须是小样本下最稳定的排序统计量（ROC-AUC），顶部质量用 AP/Recall@K 护栏兜底；裁决机器（配对 bootstrap + 两折一致 + MDE）与 method.md 的 ΔAUC 量纲一致，避免重推阈值；host 全集仅 467 个使「Top-200 词袋 vs 语义规则」的对照干净可解释。**据此确认 §3–§6 为本项目冻结指标协议。**

## 8. 评估器 API 契约（W3/W4 复用）

```python
from agentxgb.evaluation import evaluate, paired_delta, METRICS

m = evaluate(y_true, y_score, sample_ids)          # -> {metric: float} + n/n_pos/n_neg/pos_rate
d = paired_delta(y_true, score_a, score_b, sample_ids,
                 B=2000, seed=20261220)            # -> delta/ci_low/ci_high/se/mde80/p_two_sided (逐指标)
```

- `METRICS`：`roc_auc, average_precision, recall_at_1pct, recall_at_2pct, recall_at_5pct, recall_at_100, precision_at_1pct, precision_at_2pct, precision_at_5pct, ks`。
- 所有随机性只来自显式 seed；同输入同输出。结果 JSON 必须带 `metrics_version: "v1"`、seed、B、数据指纹（源文件 sha256 前 16 位）。
- 逐样本分数/标签不得写入 agent 可见的报告；报告只含聚合。

## 9. 基线定义（本阶段交付，细节见 reports/baseline.md）

- **B0**：纯结构特征（事件数、独立 host 数、session 数（30 分钟无操作切分）、活跃天数、小时/周末分布、间隔统计、host 集中度/熵等；不含 host 身份与语义）。
- **B1（简版种子）**：场景 host 规则计数（求职 / 云存储上传 / 泄密站 / webmail / keylogger 关键词），规则来自 DATA_SCHEMA 场景描述 + train host 清单，不看任何 flag；正式 taxonomy 归 W3。
- **B2b**：B0 + train 内按用户频次选的 **Top-200 host** 计数词袋（词表只在 train 拟合；oot 新 host 计 0）。
- 对照读数：B2b−B0、B1−B0 的配对 ΔCI（train OOF / test / OOT 各一次，OOT 属第 1 次读取）。