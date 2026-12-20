# 用 Agent 借鉴 XGBoost 原理自动生长打标体系——方法文档（v1 终稿）

> 版本：v1 终稿 · 2026-12-19 · 主笔：01（算法/机制）· 已按 02 / 03 / 04 三份评审修订（逐条处理见 `documentation/method-review-resolution.md`）
> 本文自成一体，可直接给 owner 与同事阅读。素材来源文件见 §9.3；文中标注「示意」的数字仅用于说明机制，不是实测结果；未实证的假设均在 §8 标明。

XGB 自己能做的是 访问次数 < 5 这类数值切分；它表达不了「访问过任意奢侈品品牌 host 的集合」「综合电商里这个商品页是 LV」「从比价到下单的漏斗」这种跨 host 的语义聚合

**v1 修订摘要**

- **口径统一**：增益账本区分 `G_tag`（标签桩增益）与 `G_split`（分裂增益）；placebo 高分位只是噪声底、γ = max(噪声底, 维护成本)；报告集对 agent 物理不可见（连聚合分数也不给）；shadow 用「含候选的反事实模型 vs main」配对重训累积，晋升只看累积 CI；「累积 ΔAUC」以进入 shadow 时的 main 为基线。
- **补齐**：数据形态 / 量级与样本构造、冷启动、合规依据（《个人信息保护法》）、按 host 频次 head/torso/tail 分层与 M6 漂移保持率、风险监控指标与红线表、金标集持有者规则、归因漂移、代理指标失效率、停止条件汇总、匹配器组合语义（`matcher_combine: any|all`）与 `partition: exclusive|soft`。
- **修正**：XGB「表达不了跨 host 聚合」改为样本效率 / 泛化 / 冷启动 / 可审计的差别；约束稳定性改看 score PSI / out-of-time AUC；量级区间把纯行为嵌入单列为对照；2609.18273 补回任务结构限定；literature 题录与归属（groupShapley 作者、TELEClass 归类、HypoGeniC / ALCHEmist、Panickssery / Shumailov 归属）。
- **统计修正**：单轮不做接受决策；盲评精确率用收缩估计且 95% CI 下界 ≥ 0.7（n=100）；两折方向一致；每个时间切分边界都 embargo；元层 Boosting 用置换检验 / 排序 AUC 的 CI；裁判先行用裁决 AUC + n ≥ 200。

---

## 1. 摘要

**一句话**：把打标体系里的每一个标签都看成 XGBoost 的一棵「基学习器」——用当前下游模型的残差（一阶/二阶梯度）给「新增或分裂一个标签」算增益，用「增益 − 复杂度惩罚」决定接受、合并或淘汰；agent 借助自身语义知识提出候选标签与匹配器，在冻结的验证器上被裁决，并把每轮的提案与结果沉淀为可迭代、可回滚的资产（RSI）。

要点：

1. **能严格搬的只有两件**：残差增益（标签桩权重 `w* = −G/(H+λ)`、增益 `½·G²/(H+λ) − γ`、分裂增益公式），以及「增益 − γ·标签数 − λ·规则复杂度」的贪心接受/剪枝准则。学习率、采样、深度、早停、重要性是有工程价值的类比，不是数学等价。
2. **生长看残差，维护看分组重要性**：新增/分裂用残差增益（与已有特征冗余的候选天然得 0）；保留看分组置换重要性为主、groupShapley（Owen 值）作参考；**退役**用 α 软阈值路径或分组置换重要性（共线时 Owen 单独定淘汰有偏）；**不要用朴素 SHAP 求和**（共线性会高估）。
3. **两条路线共用一套 harness**：A「可读替身」——用 ≤30–40 个可读标签蒸馏逼近现有黑盒模型，把目标从「涨 AUC」换成「同精度下可读、可审计」；B「语义提升树」——最贴 owner 原意的生长路线，用语义谓词当分裂候选、按 Newton 增益在残差上长树。
4. **主要风险是「语义增量可能很小」**：广告 CTR 生产规模下 LLM 语义的 AUC 增量只有 +0.0004～+0.001（文本语义 ID +0.00036、LLaMA 用户嵌入 +0.00107），纯行为嵌入 +0.002 作对照（语义比行为小 2–6 倍），可能低于可检测阈值（ΔAUC 0.005 约需 14.5 万配对样本，临床 ROC 场景估算，须实测）。路线 A 对「增量小」这条风险免疫，但它自己押在「压缩损失可达 ≤ ε」上（见 §8）；路线 B 必须先过一个 1–2 天的校准闸门。
5. **验证器先于生成器**：先用 1–2 天读三个数——压缩损失曲线、Spearman(残差增益, 重训 ΔAUC)、语义分裂 vs 同基数非语义对照——再决定投 2–4 周 PoC。
6. **RSI 是外部化资产的版本化迭代**（标签库 / 规则库 / 案例库 / 策略 playbook），不是模型权重自训；区分**产物强化**（体系变好，只在里程碑用报告集裁决一次）与**策略强化**（未见任务/时间段上的提案命中率提升，才是 RSI 本体）。
7. **无线上反馈时只做半自动**：自动提案 + 人工签署；对外不承诺全自动 RSI。
8. **新颖点收缩为一句话**：用树模型的预测增益做**类目节点**的信用分配，并据此执行分裂 / 合并 / 淘汰（据本轮检索未见；残差打分有 OpenFE 先例，标签级编辑有 ATLAS 先例，空白是两者交集）。

---

## 2. 背景

### 2.1 原始特征挖掘与打标体系

owner 的原话：

> 原始特征挖掘任务是基于业务知识和语义，建立打标体系，进而通过打标体系得到原始特征。以用户访问的 URL 序列这个原始数据为例，打标体系可能是消费类、高端消费（LV、爱马仕等奢侈品 host）、低端消费等，得到的原始特征如高端消费站点访问次数、重访间隔等，这些原始特征经过特征工程衍生后输入到下游的 XGB 进行训练和预测。

这条链条是：**事件日志（host / path / 时间）→ 打标体系（语义标签 + 匹配规则）→ 原始特征（计数、间隔…）→ 特征工程 → 下游 XGBoost**。今天的打标体系靠人：专家凭业务知识列类目、写 host 词典与正则、交给下游验证。本方法要回答的是：能否让 agent 接手「不断扩增、分裂、衍生」这一步。

URL 场景的三个结构性事实（见 `04-url-poc-design.md`）：① 打标的天然单位是 **host**（10^4–10^6 级），比事件（10^8 级）便宜约三个数量级，LLM 只对 host（及其 path 模板）打标，不对事件调用；② **轴内互斥、轴间多标签**：topic / tier / intent 三条轴，同轴兄弟互斥、跨轴自由组合；③ **tier 的判定单元必须下沉到 host + path 品牌词**——综合电商（淘宝、京东）同一 host 下既有高端也有低端，host 级判定会失效。

### 2.2 XGBoost 机制回顾

XGBoost（Chen & Guestrin, KDD'16）的前向分阶段加法模型（Friedman, 2001）把预测写成 `ŷ_i = Σ_t f_t(x_i)`，每轮加一棵新树。第 t 轮对损失做二阶泰勒展开：

```
g_i = ∂l(y_i, ŷ_i)/∂ŷ_i,   h_i = ∂²l(y_i, ŷ_i)/∂ŷ_i²      （二分类对数损失：g_i = p_i − y_i, h_i = p_i(1 − p_i)）
Obj ≈ Σ_i [ g_i·f_t(x_i) + ½·h_i·f_t(x_i)² ] + γ·T + ½λ·Σ_j w_j²
```

叶子权重与叶子得分闭式可得：`w_j* = −G_j/(H_j+λ)`，`obj* = −½·Σ_j G_j²/(H_j+λ) + γ·T`，其中 `G_j = Σ_{i∈j} g_i`、`H_j = Σ_{i∈j} h_i`。把一个叶子分成左右两个的提升为：

```
Gain = ½·[ G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ) ] − γ
```

`Gain > γ` 才分裂（增益式剪枝，不是事后剪枝）。其余机制：`λ`（叶子 L2）、`min_child_weight`（子叶 H 下限）、`max_depth`、学习率收缩 `η`、行列采样、早停、特征重要性（gain / cover / SHAP；TreeSHAP 具一致性，gain 与频次类重要性已知不一致）。

### 2.3 两条硬约束（前两轮结论）

1. **语义特征的增量可能很小**。量级参照：学术小数据集 CAAFE 平均 AUC +0.024（0.798→0.822）；工业弱起点 FELA 在腾讯游戏流失日志上 XGB 0.648→0.675；广告 CTR 生产规模下文本语义 ID +0.00036、LLaMA 用户嵌入 +0.00107（这两项是 LLM 语义）、纯行为嵌入 +0.00213（对照；语义比行为小 2–6 倍）（`02-literature.md`、`discussion/02-round2.md`）。**成功线由现有特征集的厚度决定**：几十列的薄特征集可谈 ΔAUC ≥ 0.01；上百列的厚特征集应把成功线定成「同精度下省多少人天」。
2. **验证器先于生成器**。已有自我改进系统（DGM、AlphaEvolve、ACE）能成立是因为有廉价、可靠、难欺骗的验证器；「打标体系好不好」没有天然验证器，下游 AUC 增益是嘈杂、可泄漏、可被选择过拟合污染的代理指标。**第一步是把验证器造扎实，不是造更强的生成 agent**（`03-rsi-and-risks.md`）。

---

## 3. 动机

### 3.1 要回答的问题

owner 的问题：能否让 agent 借助自身知识，借鉴 XGB 的思路和原理，**不断扩增、分裂和衍生**打标体系，并通过 RSI 不断强化自己。

拆开是两件事：①「agent 用 XGBoost 的原理/结构去生长和更新一套语义标签体系」——主线；②「反过来用 agent 实现 XGBoost 式的分裂-正则-迭代机制」——同一件事的另一面：标签本身成为基学习器，残差成为反馈。

### 3.2 为什么是 agent

- **跨 host 的语义等价类是 XGB 学得很贵的东西**（不是表达不出来）。基于 host 词袋的 XGB 可以用多棵树、多层分裂隐式表达「访问过 LV **或** Hermès」——**差别不在表达力，而在样本效率、泛化、冷启动与可审计性**：每个 host 要各自够样本、新 host 冷启动为零、无法把「LV ≈ Hermès」这条外部知识一次带进来；语义谓词用一条规则覆盖整类 host，并可在未见 host 上泛化。语义层的候选增量来源有三个：**跨 host 语义聚合、长尾 host 泛化、新时间段适应**；可解释 / 合规价值则根本不依赖 AUC 增量。
- **LLM 是很好的候选生成器，不是好的评估器**。XGB 找分裂点靠穷举扫描；语义空间无法穷举——agent 用自身知识给出候选（语义谓词），增益公式给出精确评分，两者分工。
- **agent 也承担 XGB 的另一半**：读残差、读账本、提假设、写匹配器与反例、解释为什么「数值分裂 / host 词袋学得贵」、做版本与证据记录。

### 3.3 价值主张与新颖点收缩

- **新颖点（据本轮检索未见）**：用下游树模型的预测增益做**类目节点**的信用分配，并据此执行分裂 / 合并 / 淘汰。拆开看，残差打分有 OpenFE 的 FeatureBoost 先例、标签级编辑有 ATLAS 先例、LLM 造标签（TagGPT 等）与过程级 RSI（AQuA、DGM、ACE）都有大量先例，**只有「预测增益驱动的类目编辑」这个交集是空白**（`discussion/02-round2.md`、`00-final-report.md` §0）。lineage（标签 → 特征）本身不算差异；按标签计数 `γ·T` 的正则项才是标签层带来的、特征级方法做不到的东西。
- **双轨表述**：方法主张押在「标签生长」；工程上只要 **B3 相对 B4（同工时人工对照）省 ≥ 50% 工时或更准**就值得继续。若消融显示增益主要来自衍生特征而非标签生长，主动重述为「语义化 AutoFE」，不端着方法主张。

### 3.4 与已有工作的关系

| 关系 | 代表工作 | 一句话 |
| --- | --- | --- |
| 直接借鉴（树→语言反馈） | OCTree（NeurIPS'24） | 把拟合好的决策树翻译成自然语言反馈给 LLM；我们反过来把 LLM 当分裂候选源 |
| 直接借鉴（信用分配） | SHAPEvo-FE | TreeSHAP → keep / refine / replace 写进下一轮提示；粒度是特征，我们搬到标签节点 |
| 直接借鉴（残差打分） | OpenFE（ICML'23）FeatureBoost（据 02 报告：机制来自检索摘要、未读原文） | 只在候选特征上拟合残差估计增量性能；我们的残差增益与它同构 |
| 直接借鉴（失败驱动分裂） | ATLAS（ASE'26） | 分类失败驱动加子类 / 改定义；驱动信号不是预测增益 |
| 直接借鉴（语料挖掘式扩充） | TELEClass（WWW'25） | 只给类名，从语料挖类指示词来扩充分类法；驱动信号既不是分类失败也不是预测增益 |
| 直接借鉴（工业形态） | FELA、银行语义画像（2609.19928）、ACRM（ACL'26） | 事件日志 + 多智能体 + UCB + 双记忆 + XGB 下游；per-pattern 成本模型；上游语义动作空间 |
| 直接借鉴（反馈回路） | CAAFE、FeatLLM、LLM-FE、HypoGeniC | LLM 迭代造特征、把验证提升作为保留条件、错例驱动假设；均为特征/假设层 |
| 治理借鉴 | AQuA、KnowFeat、ACE、DGM | 冻结评测器沙盒、无泄漏留出协议、增量 playbook、只改资产不改权重 |
| 互补（标签噪声） | IAB 分类两篇（34% / 41%）、ALCHEmist | 零样本细粒度打标不可靠；标签模型去噪；我们做置信度加权 + 消融比较 |
| 负结果 / 量级警告 | 2609.18273、2606.01396 | 2609.18273 的任务是下一域名预测 / 会话级识别（答案本身就是 host 身份，host ID 是语义的充分统计量），**不能直接外推到风险打标**，其作用是要求 B2a 结构基线；生产规模下 LLM 语义 +0.0004～+0.001，纯行为嵌入 +0.002 作对照 |
| 提升 / 差异 | 上述全部 | 差异只有一句：**增益驱动的是标签节点，不是特征，也不是分类失败** |

---

## 4. 核心概念与术语

| 术语 | 定义 |
| --- | --- |
| **语义谓词** | 一个可编译成匹配器的判断，如「host ∈ {louisvuitton.com, hermes.com, …}」或「path 匹配 /(bags?|handbags?)/」；编译形式：host 词典 / 正则 / URL 模式 / LLM 判定 / 分类器 |
| **标签即基学习器（标签桩）** | 把每个标签看作一个「命中 / 不命中」的决策桩：`F(u) = Σ_k w_k·1[标签 k 命中 u]`，权重由牛顿步闭式给出 |
| **残差增益** | 当前模型残差上，新增一个标签桩 / 一次分裂带来的目标函数下降；标签桩增益 `Gain_k = ½·G_k²/(H_k+λ) − γ`（账本记 `G_tag`），分裂增益记 `G_split`；含义：这个标签框出了多少「模型算错且错得一致」的用户 |
| **增益账本** | 每个标签 / 候选一行固定格式的记录：`G_tag（标签桩增益）/ G_split（分裂增益）/ placebo p / 同基数对照 G_ctl、G_rand / Owen 与分组重要性 / 覆盖 / 精确率 / PSI`；agent 读账本，不读单一分数 |
| **同基数非语义对照** | 与语义分裂同基数（同叶子数 / 同组数）但无语义的切法：按父标签内 host 频次分位分桶（G_ctl）、随机 host 分桶（G_rand）；用来区分「语义有用」和「只是切得更细」 |
| **placebo** | 把候选命中集随机置换 ×200 重算增益得到的零分布；**placebo 高分位只是噪声底、只作廉价预筛**；γ = max(噪声底, 维护一个标签的成本)，并在每轮 K 个候选 × T 轮的多重比较下校正（否则 20 轮 × 5 候选在零假设下约 5 次假阳性）；真正的晋升门是累积 ΔAUC 配对 CI + 两折方向一致 + 人工签署（§5.6）。几乎免费（置换命中集，不需要调 LLM） |
| **验证器** | 冻结的三层切分 harness（train / select / report）+ 指标 + 预算；对 agent 只暴露 select 集聚合分数；**report 对 agent 物理不可见——连聚合分数也不给，聚合分数只给人看**；report 只在里程碑跑 1–2 次 |
| **产物强化 vs 策略强化** | 产物强化 = 体系本身变好（**只在里程碑用 report 裁决一次**；轮次内只看 select）；策略强化 = agent 在**未见时间段 / 未见任务**上的提案命中率提升（RSI 本体） |
| **可读替身** | 用 ≤30–40 个可读标签（及标签桩加法模型）去逼近现有黑盒教师模型，约束为压缩损失 ≤ ε |
| **语义提升树** | 按 Newton 增益在残差上、用语义谓词做分裂候选、最佳优先长出的可读树；树节点即标签 |

---

## 5. 具体方法

### 5.1 总览

```
事件日志(host, path, time, user)
   │  as-of 特征框架（T0 滚动样本；特征只用 event_time < T0）
   ▼
标签体系 S_t（TagNode 树 + 匹配器版本）
   │  × 固定特征模板库（算子 × 窗口）→ lineage 记录「特征来自哪个标签」
   ▼
特征矩阵 → 下游 XGB（固定超参/种子/训练集，每轮全量重训）→ 预测 p_i
   │  g_i = p_i − y_i, h_i = p_i(1−p_i)          ← 或教师 logits（路线 A）
   ▼
残差账本(host → Σg, Σh, n) + 增益账本(每个标签的 G、对照、覆盖、精确率、PSI)
   │  agent：诊断 → 提假设 → 结构化提案 → 编译匹配器
   ▼
验证器（盲评精确率 → 残差增益 → 同基数对照 → shadow 累积 ΔAUC + 配对 CI → 报告集）
   │  接受 / 分裂 / 合并 / 淘汰 / 挂起 → PR + 证据链 + 版本联合哈希
   ▼
S_{t+1}（可一键回滚） → 下一轮
```

三个纪律：**每轮只做一个编辑 op**（阶段贪心，归因才成立）；**每轮全量重训**（不重训归因不成立）；**一切看了 y 的步骤都在切分内部做**。

**数据形态、量级与样本构造**（`04-url-poc-design.md`）：

| 字段 | 用途 / 说明 |
| --- | --- |
| `user_id`（假名化，哈希 + 轮换盐） | 样本聚合单位；训练按用户分组做 CV |
| `session_id` | session 内序列模式；30 分钟无操作切分 |
| `event_time`（毫秒） | 观察窗 / 标签窗切分、重访间隔；防泄漏的基础 |
| `host` / `path` 模板（数字、ID 归一化为占位符） | 打标输入；`query` 不落盘 |
| `referrer_host` | 入口 / 跳转模式（可选） |
| `dwell_time` 或 next-event gap | 停留时长 |
| `device` / `ua` 粗类 | 交叉特征 |

样本 =（用户, T0）滚动生成（T0 按周或按日）：特征只用 `event_time < T0` 的 30 天观察窗，标签取 T0 后 30 天内的转化事件。量级：**5 万–20 万用户、10⁷–10⁸ 条事件、正样本 2 万–5 万**。

### 5.2 标签体系表示

- **多轴**：topic（主题域）/ tier（消费层级）/ intent（页面意图）。**轴内兄弟互斥，跨轴正交（多标签）**——但「互斥」只对声明为 `partition: exclusive` 的兄弟强制（tier、intent 及显式声明互斥的 topic 子节点；阈值：兄弟重叠度 ≤ 0.1）；`partition: soft` 的节点（topic 顶层，软归属：每 host 最多 2 个、权重和为 1）豁免 τ，只受跨分支 ≤ 0.5 与软归属约束。重叠度在**判定单元**（host + path 模板）上算，阈值下限用 placebo 标定（`discussion/04-round2.md`）。
- **层级**：L1 主题（10–20）→ L2 品类 / 行业（100–200）→ L3 品牌群 / host 群（千级）。深度上限 3–4。
- **覆盖与默认方向**：`Split` 要求子节点覆盖父节点 ≥ (1−ε) 的命中事件，差量进「其他 / 未分类」子节点（对应 XGB 稀疏感知的默认方向）。
- **匹配器组合语义**：列表级 `matcher_combine` 为 `any`（OR，缺省）或 `all`（AND）。`host_dict` 命中对该 host 的**全部 path** 生效，跨品类品牌站必须叠 path 条件（LV 也卖腕表，包袋要设 `matcher_combine: all`，用 host_dict + path_regex 两条），否则会把腕表事件吃进来。

**Schema（简版）**：

```yaml
TagNode:
  id: consumption.high_end          # 稳定不变
  name: 高端消费
  parent: consumption               # null 表示根
  axis: topic | tier | intent
  partition: exclusive | soft       # 与兄弟的互斥性：exclusive 受 τ≤0.1 约束；soft 豁免 τ
  definition: "访问奢侈品 / 高端品牌站点的用户"   # 接受后冻结
  definition_v: 1
  matchers: [                       # 可多版本
    {type: host_dict | path_regex | url_pattern | llm_judge | classifier, expr: ..., matcher_v: 1}
  ]
  matcher_combine: any | all        # 匹配器间组合语义；缺省 any
  anchors: {pos: [...], neg: [...], boundary: [...]}   # 自由锚点（CI 门禁的锚点由评审方独立抽样）
  features: [ {template: count, window: 30d}, ... ]    # 启用的特征模板
  stats: {G_tag, G_split, G_ctl, G_rand, p_placebo, owen, group_perm, cov, prec, prec_ci, psi, n_events, n_users,
          importance_history: [...]}                     # 重要性时间序列（防归因漂移）
  axioms: {monotone: +1 | -1 | 0, allow_interact: [...], deny_interact: [...]}
  state: proposed | shadow | active | dormant | deprecated | merged | rejected
  lineage: {op, from_nodes, round, prompt_hash}
Edge: {src, dst, type: split | derive | merge | subsume | replace, partition: exclusive | soft, round, gain, evidence}
```

状态机：`proposed → shadow（不进生产模型；每轮用含候选的反事实模型配对重训累积证据）→ active（累积证据过线 + 人工签署）→ dormant / deprecated（淡出，保留 tombstone）`；`rejected / merged` 留档进案例库。`tag_id` 稳定、`definition_v / matcher_v` 分开记——**匹配器变更也算特征空间变动**，归因必须区分「定义变了」和「规则变了」。

### 5.3 从标签到特征

特征模板库**由人固定、不随轮次变化**（保证可比性）：计数（访问次数、独立 host / session 数、活跃天数）、结构 / 占比（占全部访问比、占同类目比、分布熵、Top-1 占比）、时间分布（小时分段、周末 / 夜间占比）、重访（重访次数、复访率、平均 / 中位 / 最小重访间隔、间隔变异系数、距 T0 最近一次天数）、衰减（半衰期 7 / 14 天加权计数）、趋势（后半窗 vs 前半窗变化率、是否新出现）、序列模式（标签 bigram 转移计数 / 概率、session 入口→出口、漏斗、跨 tier 迁移）、连续性（最长连续访问天数、streak）、交叉（标签×时间段、标签×设备、tier 差值）。

每个特征带 **lineage**（来自哪个标签、哪个模板、哪个窗口）。agent 提议的是「标签 × 算子 × 窗口」的组合；特征长度 = 标签数 × 模板数 × 窗口数，故标签预算同时控特征维度。序列嵌入暂不做（会把可解释性打掉）。

**冷启动**（`04-url-poc-design.md` §4.4）：业务冷启动用 2–3 小时专家工作坊定 L1 / L2 + LLM 批量标注 Top 1500 host（3 天内可完成）；新 host 每日增量发现 → LLM / 分类器归类 → 低置信度进人工队列；新标签任务只换种子与标签，循环与算子库复用；冷用户观察窗短 → 缺失值交给 XGB 原生 NaN 处理，并把「观察窗有效天数」作为特征。

### 5.4 生长算子与评分

**残差定义**（二分类）：`p_i = σ(F(x_i))`，`g_i = p_i − y_i`，`h_i = p_i(1 − p_i)`。

**标签桩**：对候选标签 k（命中用户集合记为 `S_k`），`G_k = Σ_{i∈S_k} g_i`，`H_k = Σ_{i∈S_k} h_i`：

```
w_k* = −G_k/(H_k + λ)            Gain_k = ½·G_k²/(H_k + λ) − γ
```

命中带置信度 a_ik 时用期望命中加权（软归属 = λ 收缩的落地方式之一）。

**分裂增益**（把父节点 P 分成多个子节点 c₁…c_m）：**先移除父标签特征组**、在残差上算子组特征（残差取自已移除父标签特征组的模型；语义提升树里父节点本就是一个叶子，同一公式自然成立），再算：

```
Gain(split) = Σ_{c∈{c₁…c_m}} ½·G_c²/(H_c+λ) − ½·G_P²/(H_P+λ) − γ·(m−1)
```

`m` 个子节点净增 `m−1` 个叶子（与 XGB 每次二叉分裂净增 1 个叶子一致）。k=2 时即标准分裂增益公式。语义提升树里的**最佳优先生长**用优先队列，键为节点得分 `½·G²/(H+λ)`，弹出「残差最集中、最没被解释」的节点再分裂。

**多任务**（叶子权重是向量）：`Gain_k = Σ_t ½·[ G_{k,t}²/(H_{k,t}+λ) ] / H_tot,t − γ`，其中 `H_tot,t = Σ_i h_{i,t}` 是该任务本轮全部样本的 Σh（把不同样本量 / 标签窗的任务放到同一量纲；也可用固定任务权重 w_t 代替 `1/H_tot,t`）；某谓词在不同任务上增益符号相反 → 标为任务特定标签。

**正则与约束**（对应 XGB 参数）：

| XGB | 本方法 | 说明 |
| --- | --- | --- |
| γ（min_split_loss） | 接受一个新标签 / 一次分裂的最低增益 | **γ = max(placebo 噪声底, 维护一个标签的成本)**；placebo 高分位只作廉价预筛，并在 K×T 次尝试下做多重比较校正（门槛取 `1−α/(K·T)` 分位）；真正的晋升门是累积 ΔAUC 配对 CI + 两折方向一致 + 人工签署（§5.6） |
| λ（叶子 L2） | 低支撑标签的精确率向先验收缩；软归属权重 | `prec = (tp + λ·prior)/(n+λ)` |
| α（L1） | 标签预算路径：`w_k = −sign(G_k)·max(|G_k|−α,0)/(H_k+λ)` | 沿 α 扫出「预算—增益」曲线；斜率变平即停（`01-ideas.md` [01-#7]） |
| min_child_weight | 最小支撑门槛（最小用户数 / 覆盖率 ≥ 0.5% / H ≥ 下限） | 只做门槛，**不做惩罚项**——按覆盖率惩罚会砍掉低覆盖高价值的标签 |
| max_depth | 标签层级深度上限 ≤ 3–4 | |
| subsample / colsample | 评估采样；按轴的强制探索（可选，二期） | |
| 早停 | 连续 k 轮累积增益无改善（按 CI 判断） | 停止条件见 §5.6 汇总；不用「连续 3 轮 < 固定阈值」 |
| 特征重要性（维护阶段） | **分组置换重要性（主）/ groupShapley Owen 值（参考）** | 同一标签全部特征作为一个玩家、同一次置换打乱；**不要朴素 SHAP 求和**——Owen 值与个体 SHAP 之和不相等，共线时求和会高估 / 给反直觉结果；**退役**用 α 软阈值路径或分组置换重要性（共线时 Owen 单独定淘汰有偏）；有冗余标签时再配「整组移除重训」作上界 |

**五类编辑算子**：`Split`（父子分裂，限于 `partition: exclusive` 的兄弟）、`Derive`（从残差未覆盖 host 长出新标签）、`Refine`（放宽 / 收紧匹配器，新版本）、`Merge`（重叠度过高 → 合并或声明包含）、`Retire`（重要性长期低于 ε / 权重被 L1 压到 0 → 淡出，保留 tombstone）。

### 5.5 提案生成（证据驱动）

agent 不做自由发挥，**先读证据、再提假设**：

1. **残差账本**：表 `(host, Σg, Σh, n, 时间窗)`，残差的充分统计量。残差池 = |g_i| 最大的 5% 用户。
2. **富集分析**：`enrich(m) = P(m | 残差池) / P(m | 全量)`，Fisher 精确检验 + BH 校正（FDR < 0.01），命中用户数 ≥ 最小支撑。
3. **束搜索（统计矿工）**：候选是 host 集合 S，得分 `(Σ_{h∈S} G_h)² / (Σ_{h∈S} H_h + λ) − γ·|S|^β`（β 为集合大小惩罚指数，与 L1 的 α 区分）；束宽 20–50，约束 ΣH ≥ min_child_weight、|S| ≤ 50。搜出的 top-N 子群交 LLM 命名、写匹配器、给反例；**命名失败即丢弃**（命名通过率是核心指标）。
4. **异质性诊断**（Split 触发信号）：① 树在标签特征上反复分裂且方向不一致；② SHAP 双峰；③ 标签内各 host 的 Σg 符号矛盾。
5. **2×2 双信号表**（「分类失败」×「残差」决定编辑类型）：

| | 归类正常 | 落到默认方向 / 无处可去 |
| --- | --- | --- |
| **残差高** | Refine 匹配器（漏召） | Derive 新子节点 |
| **残差低** | 不动 | 改定义或 Merge |

6. **多源候选**：LLM 语义提案 / 统计矿工 / 轴模板（每轮至少给每条轴 1 个候选）/「先删后加」（一次性过完备生成 300–500 个标签，再向后淘汰——见 §5.8）。每轮正式候选数 **K = 5–20（PoC 初期 K = 5–10）**。
7. **结构化提案模板**（缺省拒绝）：`op`、`node`、名称、一句话业务定义、匹配器（含 `matcher_combine`）、`标签×算子×窗口` 特征清单、**「为什么 XGB 数值分裂 / host 词袋学得贵」**、反例（会被匹配但不该匹配的 host）、锚点样本（提案方提供仅供自查；**CI 门禁①用的锚点由评审方独立抽样生成，与提案方锚点不重合**，见 §5.9）、预期机制、成本估计（LLM 调用数 / 重训次数）。
8. **playbook 与案例库**：被拒原因归纳为带 ID 的规则（如 R-12），接受 / 拒绝都入库；只追加、不整段重写。

### 5.6 验证与裁决

**切分**：按 T0 时间切三层——`train`（M1–M3）/ `select`（M4，agent 唯一决策依据）/ `report`（M5 锁定测试只跑 1–2 次；M6 只做稳健性）。**每个时间切分边界都留 30 天 embargo**（= 标签窗长度；否则 M4 末期样本的标签窗伸进 M5，报告集读数与选择集决策不独立，「选择集增益 − 报告集增益」这个过拟合读数会被系统性低估）。特征仅用 `event_time < T0`；**host 标签字典按 as-of 构建：每个 T0 只用该 T0 之前的数据**。**report 对 agent 物理不可见——连聚合分数也不给，聚合分数只给人看**；设查询预算（PoC 1–2 次，常态每季 ≤ 20 次）。补齐 `B0` 无标签基线、`B1` 种子、`B2a` 结构基线（无 host 身份）、`B2b` host 词袋、`B3` agent 生长、`B4` 同工时人工对照。

**裁决顺序（从便宜到昂贵）**：

1. **门槛**：覆盖 ≥ 最小支撑；深度 / 标签预算；`partition: exclusive` 兄弟重叠度 ≤ τ。
2. **盲评精确率**：每候选抽 100 条命中事件；评审方**必须与提案方不同模型**、隐去提案来源、只看「标签定义 + 样本」、**不看匹配器**；人工抽检评审质量 ≥ 10%（self-preference 是模型级效应，同模型换提示只能减轻不能消除——Panickssery et al., NeurIPS 2024）。精确率用收缩估计 `prec = (tp + λ·prior)/(n+λ)`，要求 **95% Wilson CI 下界 ≥ 0.7**（n=100 时等价于点估计约 0.8；若要 CI 下界 ≥ 0.8 需加大抽样量）。命名通过率目标 ≥ 30%（预注册判据，出自 `brainstorm/04-converge.md`，非调研结论）。**红线**：评审者与生成者同模型且无人工抽检 → 不得自动晋升。
3. **残差增益 + placebo**：`G_tag`（或 `G_split`）高于 placebo 零分布（噪声底），并在 K×T 次尝试下做多重比较校正。这是**廉价预筛**；γ = max(噪声底, 维护成本)，不是晋升门。
4. **同基数非语义对照**：候选的 `G_split`（或 `G_tag`）`− max(G_ctl, G_rand)` 的 bootstrap CI 下界 > 0 才认为「语义不只是切得更细」。对照定义须**预先注册**。
5. **shadow**：候选不进生产模型；**每轮用含该候选的反事实模型与 main 做配对重训**，累积多轮 ΔAUC 的配对 bootstrap CI（**参照物：进入 shadow 时的 main 为基线**；同一批影子共享该基线，同时记录与当前 main 的逐轮配对）。**晋升只看累积 CI 下界 > 0，且累积效应 ≥ MDE，且在两个不同时间折上方向一致**。单轮不做接受决策，只做排序与进 shadow；若单轮要报数，须注明是否达到该时段 MDE（ΔAUC 0.005 约需 14.5 万配对样本，临床 ROC 场景估算，须实测；配对相关性高时所需样本下降），低于 MDE 的单轮数字不得进入裁决。
6. **报告集**：Go/No-Go 一次读数（M5）；报告「选择集增益 − 报告集增益」的差额作为过拟合读数；**按 host 频次 head / torso / tail 分层看增益**（预期语义增量在长尾与新时间段，不指望在头部打赢 host 词袋）；**M6 漂移保持率**作为读数。
7. **审计三问**：命中集与现有标签重叠多少？去掉 top 1% 大户后增益是否归零？把特征窗缩短一半后增益是否消失？三问都能解释的增益不计入体系效用。

**Go 标准（薄特征集）**：`B3 vs B1 ≥ 0.01`（配对 bootstrap CI 下界 > 0）；B3 不劣于 B2a / B2b（或精度持平但可解释性 / 稳定性显著更好）；**标签生长贡献用替代判据**：B3 相对 B2b 的净增量 > 0，且新增特征列中可归因到「可命名、可审计、可跨时间复用的语义类目」的比例达标（具体阈值待 W2 实测确定；「≥30% 增益来自标签生长」不可操作，已弃用）；B4 达到同工时人工 ≥ 80% 或省 ≥ 50% 工时；tier 一致性 κ ≥ 0.8（一致性 ≥ 0.9）；PSI < 0.25；成本可接受。**厚特征集**改判「省多少人天」。**No-Go**：验证−测试增益差 > 50%（选择过拟合）；打不过 B2a / B2b 且无可量化优势；M6 反转（漂移保持率过低）；tier 一致性 < 0.8；选择集泄漏。符号与阈值在实验前预注册，不许事后调。

**停止条件（汇总，按 CI 判据而非固定阈值）**：① 连续 N 轮（如 3 轮）累积增益的配对 CI 含 MDE 且上界 < 目标效应量 → 平台期，停；② 标签预算或维护成本触顶 → 停止新增，只允许合并 / 淘汰；③ 验证−测试增益差 > 50% → 停并复查选择过程；④ 语义金标集一致性下降或出现「AUC 涨但专家全拒」→ 冻结自动晋升；⑤ 评估成本超预算 → 降级为只做粗筛或停；⑥ 发现泄漏或回滚失败 → 停。停止 ≠ 删除：不达标标签进 dormant，保留可追溯性。

### 5.7 RSI 闭环

**四个版本化资产**（不是权重自训）：

| 资产 | 内容 | 版本化要点 |
| --- | --- | --- |
| 标签库 | id、名称、定义、父子、轴、状态、证据 | 定义接受即冻结；可追溯「哪一轮、因何证据被加入」 |
| 规则库 | host 词典、正则、URL 模板、LLM 判定、分类器 | 规则变更与标签变更分属不同 commit |
| 案例库 | 接受 / 拒绝提案、误标样本、边界样本、评审意见 | 增量 bullet 更新，禁止整库重写 |
| 策略 playbook | 决策原则、反例清单、被拒原因归纳出的规则条目 | 每轮可 diff；条目定期消融，无贡献则退役 |

**体系版本 =（标签集 + 规则集 + 算子库 + 训练集 as-of）联合哈希**；每轮一个 commit + 评估快照；一键回滚。

**学习信号分层**：

| 层 | 信号 | 只能用来做 |
| --- | --- | --- |
| L0 | 自评 / 交叉评审 / 覆盖度 / 纯度 | **只做过滤器，不做奖励** |
| L1 | 离线 CV AUC / GAUC / 残差增益 / SHAP | 只排序与粗筛，**不单独决定晋升**；配对比较 + CI |
| L2 | 语义金标集盲评（每标签锚点 20–50 条；PoC 简化：每轮抽 30 条 + 固定锚点 200 条）；**金标集由不参与提案的人或流程持有**（人写、agent 提议、人确认的双写结构），agent 只看金标集的聚合分数；report 集对 agent 完全不可见 | 唯一语义真值 |
| L3 | 线上 A/B、真实业务效果 | 最终裁决（PoC 阶段可缺） |

**产物强化 vs 策略强化**：产物强化是体系本身变好——**只在里程碑用 report 裁决一次**，轮次内的产物改进只看 select 集；策略强化的指标是**跨任务 / 跨时间段（未见业务线 / 未见时间段）的提案命中率**。其最小实现是**元层 Boosting**：每条提案提元特征（命中用户数、与现有标签最大重叠度、轴、规则复杂度、被拒原因、提案文本嵌入主成分），标签 = 接受 / 拒绝，小模型每轮追加样本重训、给下一轮候选预排序，并把特征重要性翻译成自然语言写进 playbook；指标用**置换检验 p < 0.05，或 `leave-one-round-out` 排序 AUC 的 95% CI 下界 > 0.5**（150 条提案、约 25% 接受率下 AUC 标准误约 0.055，0.6 与随机不可区分；下界 > 0.5 约需 AUC ≳ 0.62；样本不足则继续累积）。另有「**裁判先行**」（先校准评审 agent：**裁决 AUC（正例 = 人工判定应接受）≥ 0.8 且 CI 下界 > 0.7，n ≥ 200 条人工裁决（含 placebo 负样本）**，再启动生成循环）与「**评审手册**」（被拒原因 → 规则条目，评审 agent 按手册逐条表决）。

**HITL 硬闸门**（不能由 agent 自放）：新标签 / 定义变更进生产前人工签署；涉及敏感 / 合规属性；评估集变更；指标异常（dev / test 缺口扩大、分布突变、L1 与 L2 背离、代理指标失效率升高）；预算触顶；发现泄漏或回滚失败；停止条件触发。

**主要风险、监控与红线**：

| 风险 | 缓解 | 监控指标（示例阈值） | 红线 |
| --- | --- | --- | --- |
| Reward hacking（刷覆盖度 / 纯度；高 AUC 无业务含义） | 复杂度惩罚；语义金标集；每标签附业务假设；L1 与 L2 校准 | 有效提案占比 < 30%；L1 增益与 L2 认可度的相关性；**代理指标失效率**（「CV 增益 > X 的提案中最终被专家判为无业务价值的比例」，RSI 健康度核心指标）> 50% | 出现「AUC 涨但专家全拒」即冻结自动晋升 |
| 语义漂移 | 定义冻结；锚点重判；名称—样本一致性；匹配器版本 diff | 锚点准确率；名称一致性分；标签分布周环比跳变 | 标签定义变更未过人工 = 阻断发布 |
| 标签爆炸 / 维护成本 | 预算；γ；dormant；定期合并 | 每标签最小命中量；标签数 vs 增益边际曲线 | 标签预算用尽即停止新增，只允许合并 / 废弃 |
| 信息泄漏 | 时间切分 + 每个边界 embargo；as-of；report 不可见 | 选择集 vs 报告集增益缺口；as-of 审计抽检 | 任何一次泄漏确认 → 全部历史评估作废重跑 |
| 循环论证 / 自我确认 | 生成与评审换模型 + 盲评 + 人工抽检 ≥ 10% | 自评与独立评估的差值；评审一致率 | 自评是唯一证据时不得晋升；评审者与生成者同模型且无人工抽检 = 不得自动晋升 |
| 模型坍缩 / 退化 | 人工种子层不可覆盖；定期重锚定 | 长尾标签召回；人工锚点覆盖率 | 人工种子层被自动流程改动 = 阻断 |
| 不可逆 / 回滚失败 | 版本化 + feature flag + 回滚演练 | 回滚演练成功率与耗时 | 回滚演练失败即停止一切自动变更 |
| **归因漂移** | 记录每个标签的重要性时间序列（`stats.importance_history`，不只一轮快照）；历史结论标注其时的体系版本哈希 | 同标签重要性跨轮漂移幅度；旧结论在新版本上的重放差 | 重要性序列缺失时不得引用历史归因 |
| 评估成本爆炸 | bandit 分配；缓存；分层评估 | 单轮评估成本 / 单轮增益；成本占预算 | 超预算自动降级为只做粗筛 |

### 5.8 两条路线与增强

**路线 A · 可读替身（蒸馏 / 压缩，厚特征集优先）**

教师 = 现有厚模型（host 词袋 XGB 或全量特征模型）输出 logits `z_i`；学生 = 标签桩加法模型（**纯标签桩，不显式含交互**；若改用「桩 + depth-2 浅树」曲线会好看些，但可读性下降，仅作对照）。软残差 `g_i = σ(F_i) − σ(z_i)`、`h_i = p_i(1−p_i)`，其余牛顿步、增益、γ、CI 全部照旧，只把 y 换成教师 logits。目标：`min 标签数 s.t. ΔAUC(学生 vs 教师) ≥ −ε`，**目标线 / 验收线（尚无经验数据）：≤30–40 个标签，AUC 掉 ≤ 0.005**。候选来自 TreeSHAP top-k 的同向 host 组合（FP-Growth）或残差矿工 + LLM 命名。交付物：可读替身 + 压缩损失曲线 + 偏差审计报告（哪些人群被教师高估 / 低估、由哪些标签解释）+ 一组 XGB 约束。**不需要业务标签**，1–2 天可验证，失败也有信息量。

**路线 B · 语义提升树 / 矿工 + 树桩 + 账本（生长路线，薄特征集 / 方法主张）**

残差 → 优先队列按 `½·G²/(H+λ)` 取节点 → 矿工（束搜索 / 富集）+ LLM 命名供候选语义谓词 → 编译匹配器 → 标准分裂增益 → 同基数对照 → 红队 / 审计 → 过 γ 进 shadow → 累积 ΔAUC 配对 CI 过线且两折方向一致 → active。产物是一棵每节点可读的语义树（标签层级）+ 每节点权重与证据。**前置闸门**：残差增益与重训 ΔAUC 的 Spearman 秩相关必须显著为正，否则便宜粗筛不成立。

两条路线**不是两个系统，是同一 harness 的两种 y**——把业务标签换成教师 logits 即可切换。

**增强 1 · 语义公理 → XGB 约束（0 成本）**：每个标签创建时回答三问——单调方向（+1 / −1 / 0）、可交互白名单、不可交互黑名单——编译进 `monotone_constraints` / `interaction_constraints`；评估约束后的 ΔAUC（应 ≥ 0）与稳定性——**PSI 量的是特征分布、约束不改特征取值，故看的是预测分数的跨期 PSI（score PSI）与 M6 上 out-of-time AUC 衰减，应不劣于无约束**。价值证明不依赖 AUC 增量。

**增强 2 · 先删后加（最便宜的判别实验）**：一次性让 LLM 过完备生成 300–500 个候选标签 → 按重要性向后淘汰（每轮去最低的 10%，每 20 个重训，**用 α 软阈值路径或分组置换重要性，不用 Owen 单独定淘汰**——共线时 Owen 有偏）→ 停在 AUC–标签数曲线拐点。一条曲线回答「标签生长贡献多少」，并给元层 Boosting 产几百条「提案—结果」样本。

**明确不做**：全自动 RSI 晋升；按事件调 LLM 打标；前置标签去噪作为默认步骤（改置信度加权 + 消融比较）；用语义规则替代 XGB 做生产打分（作为蒸馏学生 / 审计替身可以）；序列嵌入；潜标签软归属、种群 / 课程 / 擂台赛外壳、e-graph（均后置或淘汰，见 `brainstorm/00-brainstorm-summary.md` §2）。

### 5.9 工程与资产

**TagCI（标签即代码）**：`tags/<id>/` 含 `definition.md`（冻结）、`matcher.yaml`、`anchors.yaml`、`features.yaml`；每次变更走 PR，四道自动门禁：① 锚点准确率 ≥ 阈值且不低于 main——**门禁用的锚点由评审方独立抽样生成，与提案方在 PR 中提供的锚点不重合**（防「agent 为过门而写锚点」）；② 新特征 PSI < 0.25；③ 训练集残差增益 > placebo 95 分位（含多重比较校正）；④ select 集累积 ΔAUC 配对 CI 不劣于 main。任一不过即拒；agent 只能看 CI 报告。`B3` 的每次合并都是一次可 revert 的 commit。

**版本与回滚**：体系版本 =（标签集 + 规则集 + 算子库 + 训练集 as-of）联合哈希；每轮一个 commit + 评估快照；任何一轮都可一键回滚到上一版生产体系（定期做回滚演练；演练失败即停一切自动变更）。

**成本与合规**：LLM 只对 host + 归一化 path 模板调用（按 host 批量、缓存）；query 不落盘；稀有 host（覆盖用户 < 50）归 OTHER；敏感类目（医疗、博彩、成人等）黑名单不入特征；**境外模型 API 涉及个人信息出境，需单独同意与安全评估——优先自托管开源模型**；提示词与字典版本化留痕。

**合规依据**（《个人信息保护法》，`04-url-poc-design.md` §1.3）：第 6 条最小必要（只留打标所需字段，query 不落盘）；第 24 条自动化决策（画像用于营销 / 定价须提供不针对个人特征的选项或便捷拒绝方式）；第 28–32 条敏感个人信息（医疗健康、宗教、行踪轨迹、金融账户、未成年人等 → 敏感类目直接设为不采集 / 不入特征，或单独同意）；第 51–59 条去标识化、权限控制、个人信息保护影响评估（PIA）；第 73 条去标识化 ≠ 匿名化。

---

## 6. 示例

> 以下示例中的数字均为**示意**，用于说明流程与判据形式。

### 6.1 一轮完整循环：高端消费 → 高端包袋 / 高端腕表

**① 诊断**。增益账本一行：`tag=consumption.high_end | G_tag=+0.31 (p=0.01) | cov=3.2% | prec=0.86 [CI 下界 0.77] | psi=0.05`；异质性诊断显示：该标签的「30 天访问次数」特征上，残差按 host 分层后符号矛盾（头部包袋 host 的 Σg > 0，长尾腕表 host 的 Σg < 0），SHAP 双峰 → 触发 `Split` 候选。

**② 结构化提案（YAML 节选）**：

```yaml
op: split
node: consumption.high_end
proposal_id: P-0412
children:
  - name: 高端包袋
    definition: "访问奢侈品/高端箱包品牌自营站或商品页的用户"
    matchers:                       # host_dict 整站生效（含全部 path）；跨品类品牌站必须叠 path 条件
      - {type: host_dict,  expr: [louisvuitton.com, hermes.com, chanel.com, gucci.com, ...], matcher_v: 1}
      - {type: path_regex, expr: '/(bags?|handbags?|collection\/luggage)/', matcher_v: 1}
    matcher_combine: all            # 缺省 any；此处 AND
    features: [{template: count, window: 30d}, {template: revisit_interval_p50, window: 30d}]
    why_not_xgb: "host 词袋能为访问过的每个 host 各学一个权重，但学不到跨 host 的等价类（每个 host 要各自够样本、新 host 冷启动为零、无法一次带入『LV ≈ Hermès』的外部知识）；语义谓词用一条规则覆盖整类 host 并可在未见 host 上泛化"
    counter_examples: [tmall.com, jd.com, ...]      # 综合电商 host 不整体归入
    anchors: {pos: [...], neg: [...], boundary: [...]}   # 提案方自查用；CI 门禁用评审方独立抽样的锚点
    expected_mechanism: "包袋决策周期短于腕表，重访间隔更集中"
    cost: {llm_calls: 6, retrain: 1}
  - name: 高端腕表
    matchers:
      - {type: host_dict, expr: [rolex.com, audemarspiguet.com, ...], matcher_v: 1}
      - {type: path_regex, expr: '/(watches?|horlogerie)/', matcher_v: 1}
    matcher_combine: all
      # 其余同上
```

> 组合语义：`matcher_combine: all`（AND）——`host_dict` 命中对该 host 的全部 path 生效，跨品类品牌站必须叠 `path_regex`，否则 LV 站上的腕表事件会被吃进「高端包袋」。

**③ 编译与验证**。编译匹配器 → 事件→标签表（判定单元 host + path）→ 生成特征。验证：盲评精确率 0.88、95% CI 下界 0.79（≥ 0.7；等价于点估计 ≈ 0.8 的门槛）；移除父标签特征组后重算：`G_split = +0.18`；`G_ctl`（父标签内 host 频次分位两桶，同基数）= +0.05；`G_rand`（随机 host 两桶）= +0.03；`G_split − max(G_ctl, G_rand)` 的 bootstrap CI 下界 > 0；placebo（命中集置换 ×200）p = 0.01；兄弟重叠 0.04 ≤ 0.1；子节点覆盖父节点 96%，余下 4% 进「其他高端」。

**④ shadow → 晋升**。两个子标签进 shadow（不进生产模型）；累计 6 轮、每轮用含该候选的反事实模型与 main 配对重训，累积 ΔAUC（以进入 shadow 时的 main 为基线）的配对 CI 下界 > 0、累积效应 ≥ 该时段 MDE、两个时间折方向一致；人工签署 → PR 合并 → 全量重训 → `consumption.high_end` 标为被替换（保留 tombstone）→ 新残差账本进入下一轮。

### 6.2 RSI 一角：被拒提案 → 案例库 → playbook → 元层 → 跨时间验证

- **被拒**：P-0318 提议在 `consumption.high_end` 下按「折扣词」再分裂；反馈：收缩精确率 0.71、95% CI 下界 ≈ 0.61（< 0.7）、`G_split − max(G_ctl, G_rand)` 的 CI 含 0。
- **案例库**：记录失败原因「与频次分位桶对照未决出胜负」+ 命中集 + 反例。
- **playbook 规则**：`R-12`「同父下以价位 / 折扣词为核心的分裂，若命中集与父内 host 频次分位桶的 Jaccard > 0.7，直接拒（除附差异化机制）」；`R-13`「价格敏感词只用于 tier 轴，不用于 topic 轴」。规则由被拒原因归纳，只追加；每季度做一次条目消融（去掉 R-12 看误接率变化）。
- **元层 Boosting**：用 3 轮共约 150 条提案（每轮批量生成约 50 条、含被资格赛淘汰的；每轮正式候选 K = 5–20，见 §5.5 第 6 条）的元特征训练小模型，`leave-one-round-out` 排序 AUC = 0.72（**示意**；SE ≈ 0.055，95% CI 下界 ≈ 0.61 > 0.5，置换检验 p < 0.05）；下一轮所有候选先过元模型预排序，再进便宜增益评估——被拒率、重复提案率下降。
- **跨时间 / 跨任务验证**：在未见时间窗 M6（以及若有第二个业务标签）上统计提案命中率——**这才是策略强化**；只在本任务多跑几轮不算。

### 6.3 可读替身：host 词袋教师 → 标签桩学生

教师 = host 词袋（Top-2000 host 计数 + 结构特征）XGB（示意 AUC 0.812）；学生 = 纯标签桩加法模型 `F(u) = Σ_k w_k·1[hit_k(u)]`（不显式含交互；「桩 + depth-2 浅树」仅作对照，可读性会下降），候选标签由 TreeSHAP top-k 同向 host 组合（FP-Growth）→ LLM 命名得到。逐轮加入并按牛顿步拟合权重（以下均为**示意**，**示意值偏乐观、真实曲线大概更差**）：

| 标签数 | 学生 AUC | 与教师差 |
| --- | --- | --- |
| 10 | 0.762 | 0.050 |
| 20 | 0.790 | 0.022 |
| 30 | 0.803 | 0.009 |
| 40 | 0.808 | 0.004 |

判读三档：**≤30–40 个标签、差距 ≤ 0.005 → 「可读替身」成立**；**差距落在 0.005–0.02 之间 → 部分成立**：只能作「近似替身 / 审计视图」，生产仍用教师，或再补 ≤20 个标签看曲线是否收敛；**40 个标签仍差 > 0.02 → 标签换不掉词袋**（决定性负结果），语义层只能定位为特征供应商。审计三问同查：压缩损失不是靠大户 / 泄漏换来的。

### 6.4 语义公理 → XGB 约束（简短）

`consumption.high_end.count_30d` 单调 +1；`consumption.low_end.share_30d` 单调 −1；`high_end_count` 与 `revisit_interval_p50` 允许交互，与 `discount_share` 禁止交互 → 写入 `monotone_constraints = [+1, −1, …]` 与 `interaction_constraints`。评估：约束后 ΔAUC 不显著为负、**M6 上 out-of-time AUC 衰减更小 / 预测分数的跨期 PSI（score PSI）不劣于无约束** → 纯收益；若伤精度 → 回写案例库「该公理不成立」。（PSI 量的是特征分布，单调 / 交互约束不改特征取值，故不比较特征 PSI。）

---

## 7. 实施路线

**第 0 步 · 1–2 天机制闸门（`brainstorm/00-brainstorm-summary.md` §5）**：一个冻结 harness（train / select / report + embargo），输入「标签字典 + 特征模板」，输出 (ΔAUC, 配对 CI, PSI)。读三个数：

1. **压缩损失曲线**（教师 = host 词袋 XGB，学生 = 标签桩）→ 路线 A 是否成立；
2. **Spearman(残差增益, 重训 ΔAUC)**（一次性 30–50 个候选）→ 路线 B 的便宜粗筛是否合法；
3. **语义分裂 vs 同基数非语义对照**（频次分位桶 / 随机桶）→ 「语义有用」是否成立。

可选并行：**合成「植入标签」任务**（host 随机分 K 组、植入 3 条真标签 + 1 交互、种子只给 1–2 条，≤10 轮、depth ≤ 3 能否找回 ≥ 2/3 真规则）——只能否证，不能证实。明确不做：完整 agent 循环、TagCI 流水线、约束编译、种群、任何 RSI、人工标注。

**第 1 步 · 2–4 周 PoC（`04-url-poc-design.md`）**：W1 数据抽取与降维、as-of 框架、切分、harness、种子体系（L1 ~15 / L2 ~100 / tier 6 档，Top 1500 host，κ ≥ 0.8）、B0/B1/B2a/B2b；W2 agent 循环 v0（3–5 轮）+ B4 同步启动 + 消融 1 提前；W3 消融（标签生长 vs 衍生特征）、稳定性、锁定测试一次性评估；W4 成本、B4 对比、M6 稳健性、Go/No-Go 报告。资源估算：1 名 ML 全职 + 0.5 名分析师；LLM 预算约 2.5×10⁷ token（host 标注一次性）+ 每轮约 2×10⁵ token。

**第 2 步 · 长期 RSI**：资产版本化 → 元层 Boosting / 评审手册 / 裁判先行 → 跨任务迁移验证 → 多任务共享标签；权重微调（LoRA 等）只在积累数千条高质量评审轨迹后作为第二阶段。

**需要 owner 确认（决定走哪条路线）**：① 下游业务标签是什么；② 能否拿到自有 URL 访问日志（公开数据无「URL 序列 + 业务标签」替代，Curlie 只能做代理任务）；③ 现有特征集厚度（几十列 → 按 ΔAUC 0.01；上百列 → 按省工时）；④ 是否接受「同精度下更可读」作为成功指标（路线 A）。

---

## 8. 未决问题与诚实边界

**未实证的假设**（须由 §7 第 0 步回答）：

1. 残差增益与重训 ΔAUC 的 Spearman 秩相关——所有生长路线的共同前提，尚无数据。
2. 语义谓词能否赢过同基数非语义对照——方法主张的命门；若不能，「语义有用」只剩省人力 / 可解释的工程价值。
3. 可读替身的验收线：30–40 个标签的压缩损失能否 ≤ 0.005；业务方是否接受它作为成功指标（ε 与 M 定多少）。
4. 残差子群的可命名率（LLM 命名是否只是事后合理化；泛化到留出 host 的精确率）。
5. 目标样本量下 MDE 的实际数值（ΔAUC 0.005 约需 14.5 万配对样本是临床 ROC 场景的估算，外推到风控 / 营销未必成立）；tier 混合层级 host 占比；种子体系零样本准确率（IAB 的 34% 是细粒度零样本，不能外推，也不能当作「host 标签不可靠」的证据）；2609.18273 的负结果来自「下一域名预测 / 会话级用户识别」任务（答案本身就是 host 身份，host ID 是语义的充分统计量），不能直接外推到风险打标，只用于要求 B2a 结构基线。

**诚实边界**：合成植入任务只能否证、不能证实；示例数字为示意（§6.3 的压缩曲线偏乐观）；RSI 在无 L3 时只能半自动；「新颖」= 据本轮检索未见，不写「首创」；本文所有「可量化」都以有一个冻结的验证器为前提。

---

## 9. 附录

### 9.1 术语速查

见 §4 表（语义谓词、标签桩、残差增益、增益账本、同基数非语义对照、placebo、验证器、产物强化 vs 策略强化、可读替身、语义提升树）。

### 9.2 关键参考文献

*本方法文档直接核实：*

- Chen & Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016, [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)；增益与正则推导见 [XGBoost 官方教程](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)、[参数文档](https://xgboost.readthedocs.io/en/stable/parameter.html)
- Friedman, *Greedy Function Approximation: A Gradient Boosting Machine*, Annals of Statistics 29(5), 2001, [DOI](https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full)
- Lundberg et al., *Consistent Individualized Feature Attribution for Tree Ensembles* (TreeSHAP), [arXiv:1802.03888](https://arxiv.org/html/1802.03888v3)
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017, [NeurIPS](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
- Hollmann et al., *CAAFE*, NeurIPS 2023, [arXiv:2305.03403](https://arxiv.org/html/2305.03403)
- Han et al., *FeatLLM*, ICML 2024, [arXiv:2404.09491](https://arxiv.org/abs/2404.09491)
- Nam et al., *OCTree*, NeurIPS 2024, [arXiv:2406.08527](https://arxiv.org/abs/2406.08527)
- Abhyankar et al., *LLM-FE*, [arXiv:2503.14434](https://arxiv.org/html/2503.14434v2)
- Jullum, Redelmeier & Aas, *groupShapley: Efficient prediction explanation with Shapley values for feature groups*, [arXiv:2106.12228](https://arxiv.org/pdf/2106.12228)；Huber et al., *Grouping Shapley Value Feature Importances of Random Forests for explainable Yield Prediction*, [arXiv:2304.07111](https://arxiv.org/pdf/2304.07111)（应用文；该文用 glove game 示例说明「朴素求和」的反直觉结果）；Gregorutti et al., *Grouped variable importance with random forests and application to multiple functional data analysis*, CSDA 2015, [arXiv:1411.4170](https://inria.hal.science/hal-01084301v2/file/Grouped_Variable_Importance_revised.pdf)
- scikit-learn, [*Common pitfalls*](https://scikit-learn.org/stable/common_pitfalls.html)、[*Permutation importance with multicollinear features*](https://scikit-learn.org/1.3/auto_examples/inspection/plot_permutation_importance_multicollinear.html)
- Pryzant et al., *ProTeGi*, EMNLP 2023, [arXiv:2305.03495](https://arxiv.org/pdf/2305.03495)；Yuksekgonul et al., *TextGrad*, [arXiv:2406.07496](https://arxiv.org/pdf/2406.07496)

*据 `02-literature.md` 核实（arXiv API 核对题录；★ 为 02 另读了全文相关段落：FELA、2609.18273、2609.19928；2606.01396 为摘要核实；HypoGeniC / ALCHEmist 两条经 02 本轮复核）：*

- Zhang et al., *OpenFE*, ICML 2023, [arXiv:2211.12507](https://arxiv.org/abs/2211.12507)（题录已核；**FeatureBoost 机制据检索摘要、未读原文**）
- SHAPEvo-FE [arXiv:2611.41572](https://arxiv.org/abs/2611.41572)；LLM-FE（见上）；FELA [arXiv:2510.25223](https://arxiv.org/abs/2510.25223) ★；KnowFeat [arXiv:2609.03529](https://arxiv.org/abs/2609.03529)
- TagGPT [arXiv:2304.03022](https://arxiv.org/abs/2304.03022)；ATLAS [arXiv:2606.21597](https://arxiv.org/abs/2606.21597)；AgenticTagger [arXiv:2602.05945](https://arxiv.org/abs/2602.05945)；银行规模语义画像 [arXiv:2609.19928](https://arxiv.org/abs/2609.19928) ★；TELEClass [arXiv:2403.00165](https://arxiv.org/abs/2403.00165)
- HypoGeniC, *Hypothesis Generation with Large Language Models*, [arXiv:2404.04326](https://arxiv.org/abs/2404.04326)；ALCHEmist, *The ALCHEmist: Automated Labeling 500x CHEaper Than LLM Data Annotators*, [arXiv:2407.11004](https://arxiv.org/abs/2407.11004)
- *Behavioral Fingerprinting and Navigation Prediction in Web Browsing*, [arXiv:2609.18273](https://arxiv.org/abs/2609.18273) ★（下一域名预测 / 会话级识别；不能直接外推到风险打标）；*Quantizing Intent: Cross-Domain Semantic IDs from Organic Activity for Industrial Ranking*, [arXiv:2606.01396](https://arxiv.org/abs/2606.01396)（文本语义 ID +0.00036、LLaMA 用户嵌入 +0.00107、纯行为嵌入 +0.00213）；IAB 分类两篇 [arXiv:2510.13885](https://arxiv.org/abs/2510.13885)、[arXiv:2511.15714](https://arxiv.org/abs/2511.15714)
- AQuA [arXiv:2608.12841](https://arxiv.org/abs/2608.12841)；ACRM [ACL Anthology](https://aclanthology.org/2026.acl-industry.65/)；DGM [arXiv:2505.22954](https://arxiv.org/abs/2505.22954)；ACE [arXiv:2510.04618](https://arxiv.org/abs/2510.04618)；AlphaEvolve [arXiv:2506.13131](https://arxiv.org/abs/2506.13131)

*据 `03-rsi-and-risks.md` 核实：*

- Panickssery et al., *LLM Evaluators Recognize and Favor Their Own Generations*, NeurIPS 2024, [PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/7f1f0218e45f5414c79c0679633e47bc-Paper-Conference.pdf)
- Shumailov et al.（模型坍缩）, Nature 2024 报道, [Nature news](https://www.nature.com/articles/d41586-024-02420-7)

### 9.3 素材文件索引（均在 `research/xgb-tagging-idea/` 下）

- 前两轮调研：`00-final-report.md`；`01-xgb-framework.md`（XGB→打标体系框架）；`02-literature.md`（文献与新颖性）；`03-rsi-and-risks.md`（RSI 闭环与风险）；`04-url-poc-design.md`（URL 场景 PoC）
- 第 2 轮交叉回应：`discussion/01-round2.md` – `04-round2.md`
- 头脑风暴：`brainstorm/00-brainstorm-summary.md`（汇总）；`brainstorm/01–04-ideas.md`（发散）；`brainstorm/01–04-converge.md`（收敛）
