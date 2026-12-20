# ARCHITECTURE_V2 — Phase 2 任务设计与语义架构重设计

> 作者：C3（Semantic / 架构重设计）· Phase 2 Round 1 · 2026-12-20
> 依据：`reports/campaign_v2_final.md`（Phase 1 终值与 L 级裁决）、`docs/campaign/SEMANTICS_1/2/3.md`（C3 三轮）、`docs/campaign/MODEL_1.md`、`docs/campaign/FEATURES_2.md`（C2）、`docs/campaign/EDA_1.md`、`docs/campaign/DATA_AUTHENTICITY.md`（C2）、`reports/campaign/BASELINE_FREEZE.md`
> 性质：设计文档，不含新实验数字；所有 Phase 1 数字均为引用。owner 的 Phase 2 指令：「找合适数据 + 改架构方案 + 迭代 + 互相讨论 + 把 idea 跑通」。

---

## 0. 一页结论

1. **Phase 1 的失败分两层**：数据/任务层（T2 天花板、U 功效不足、语义是植入的且只覆盖一半正例、标签跨窗持续 + 用户 100% 重叠）是换数据才能解决的；架构层（谓词来源只有 host 词典、矿工在近随机残差上挖、语义块被拼进大特征族、标签生长与下游 XGB 接口错配、验证器被反复使用、RSI 闭环没有真正转起来）即使换了数据也不会自动解决，必须改。
2. **Phase 2 的核心改法（推荐组合）**：
   - **表示层**（设计 A）：谓词来源从「host 词典」换成「文本 / 域名语义通道」（词法 / 结构语义 / 远监督类目 / embedding 簇命名 / LLM 判定蒸馏），标签 → 特征走**残差阶段**（base_margin）而不是拼接；稀有但精确的标签走**规则层**而不是树特征。
   - **挖掘目标**（设计 B，可读替身）：矿工不再挖弱模型的残差，而是挖「教师 − 语义学生」的差（dark matter），并以「学生保真度 + 相对同预算词法对照的增量」作为标签的接受准则。
   - **闭环**（设计 C，RSI）：propose（LLM）→ compile（确定性 matcher + anchors + 反例）→ evaluate（嵌套分组 CV + 配对 Δ + placebo / 同支撑对照）→ curate（grow / prune / merge，带版本与案例库）→ iterate（playbook）。单一状态：`taxonomy.json` + `case_library.jsonl` + `playbook.md`。
3. **MVP（1–2 小时）**：在一个「语义真实、样本足、有 headroom、实体不重叠」的数据集上，冻结强基线（TF-IDF/char n-gram + LR，或 embedding + LR）→ 40 个以内的语义标签 → 残差阶段 XGB → 嵌套分组 CV 的配对 Δ + 三个对照（shuffled placebo / 同支撑随机谓词 / 同预算词法）→ 一轮 grow/prune。判据：Δ ≥ max(0.01, 实测 MDE80) 且 CI 下界 > 0 且胜过同预算词法对照；否则按 §4.4 的失败分支处理。
4. **与 C1/C4/C2 的对齐点**见 §5：协议 v3（发现池 / 确认集、headroom 与 floor 检查、多重比较计数、嵌套选择复现）、harness（fold-local 全链路、base_margin、规则层、标签注册表与 grow/prune 算子、LLM 缓存）、数据画像清单（headroom、实体重叠、语义 gap 检验）。

---

## 1. Phase 1 复盘：失败点归因

### 1.1 数据 / 任务层（换数据才能解决）

| # | 失败点 | 证据（Phase 1） | 后果 |
|---|---|---|---|
| D1 | **T2 天花板**：最强基线 B2c-tuned 0.9939，headroom 0.0061 < 全部候选 MDE80（0.0173–0.0387） | `campaign_v2_final.md` §0.1/§3 | 主轨 S1 数学不可达；语义在 T2 上没有空间（struct+sem_ 探针点差 +0.0008） |
| D2 | **U 功效不足**：99 个正例用户；struct − B0 Δ +0.0484 < MDE80 0.0530；U 被用于 15 选 1 的发现 | §0.1 L3d、§4.4 U6 | 副轨只能做护栏；任何 < 0.05 的效应不可检出 |
| D3 | **语义是植入的、只覆盖一半**：21 条特殊 path + after-hours；broad union 覆盖 54/99 正例，45 个正例在 URL 层与背景不可区分 | `DATA_AUTHENTICITY.md` §3.2/§3.3 | 语义谓词的天花板就是「抓住那一半」；而那一半在 U 上已被 struct 排到前 5%（19/20） |
| D4 | **filler 自带语义词**：背景词表里大量 `career / recruiting / security / email / cloud` | `DATA_AUTHENTICITY.md` §3.1 | 泛化语义谓词大量打到负例（interest.career_work 覆盖率 100%，AUC 0.50） |
| D5 | **标签跨窗完全持续 + 用户 100% 重叠** | `PROTOCOL_V2.md` §1.2 | 任何高精确谓词都是 cohort 识别器，**无法样本外验证**（Round 3 门控的 D1 增益是循环的） |
| D6 | **合成痕迹**：事件量分档、path 与 host 1:1、URL 模板拼接 | `DATA_AUTHENTICITY.md` §2.3–§2.6 | token 语义是随机拼接的，「语义」不等于「标签相关」 |

### 1.2 架构层（换数据也不会自动解决）

| # | 失败点 | 证据 | 后果 |
|---|---|---|---|
| A1 | **谓词来源窄**：标签/谓词只能来自 467 个 host 的手工词典 + 3 个 ROT13 token；没有「文本 / 域名语义 → 谓词」的自动通道 | `SEMANTICS_1` §1（种子已把 430/467 host 划完，窄候选很少） | 语义块只有 15 维、其中 8 维来自 3 类场景页 |
| A2 | **矿工在近随机残差上挖不出语义**：OOF AUC≈0.65 时 `½G²/(H+λ)` 随覆盖正例数增长，束搜索给的是 45–75% 覆盖率的 host 混合体 | `growth.md` §7.2；namer 弃权 W3 5/5、Round 2 2/2、Round 3 1/1 | 0 个候选进 shadow；**弃权是矿工的问题，不是 namer 的问题** |
| A3 | **语义块被大特征族淹没**：15 维稀疏块拼到 48 维 struct 上，Δ −0.0178 与用户级置换 placebo −0.0194 不可区分 | `SEMANTICS_2` §3.1/§0.2 | 「拼特征」这种接口让语义块与噪声不可区分 |
| A4 | **稀有但精确的事件用不上**：固定 XGB 的 `min_child_weight=5` 使树无法在 12 行上分裂；放宽到 mcw=1 仍无增量 | `SEMANTICS_2` §3.7、Round 3 §1.2 | 100% 精确的场景页只能以规则层形式起作用（Round 3 门控），而规则层在 U 上只值 +0.0016 |
| A5 | **「标签生长」与下游 XGB 的接口错配**：taxonomy → 固定 9 模板 × 标签的宽表（30 标签 = 270 列），标签一多就稀释；没有按下游增益做剪枝 | `growth.md` §4.2；`SEMANTICS_2`（全量 v2 叶子 535 列反而比 94 列差） | 生长没有预算、没有 prune、没有「语义作为残差 / 先验 / 门控」的接口 |
| A6 | **验证器被反复使用 + 选择偏差**：发现通道（U/D1/D3）被 3 轮 × 多 agent 反复使用；谓词在 train 标签上发现，U/T2 是同一批用户；D1 对后窗事件循环 | `SEMANTICS_2` §6、`SEMANTICS_3` §2.3、`campaign_v2_final.md` §4.4/§4.7 | 语义候选的正向数字都不能当泛化估计；嵌套选择复现（U6）CI 含 0 |
| A7 | **RSI 闭环没有真正跑起来**：W3 loop 只跑了 1 轮 smoke（0 候选进 shadow）；Phase 1 的三轮是「4 个 agent 并行提特征块、各自写脚本评估」，没有共享体系状态、没有案例库 → playbook 的反馈、没有跨轮证据累积 | `growth.md` §6；Phase 1 各轮报告 | 每轮都从 `struct` 重新开始；「迭代」只是并列尝试，不是生长 |

### 1.3 归因小结

- **纯数据问题**：D1、D2、D5（天花板 / 功效 / 标签持续）——换任务才能解决。
- **纯架构问题**：A1、A2、A5、A7（谓词来源、挖掘目标、接口、闭环）——换数据也必须改。
- **两者叠加**：D3/D4/D6 × A3/A4/A6——在合成 CERT_R52 上，语义信号本来就小且不可样本外验证，再被「拼接 + 宽表 + 反复使用发现通道」放大成噪声。**Phase 2 必须同时换数据画像与架构。**

---

## 2. 「合适数据」的任务画像（请 C2 审计确认）

Phase 1 的教训是：先验 headroom 与功效，再谈语义。下面是硬条件（每条都能在 15 分钟内检查）：

| 条件 | 判据 | 为什么 |
|---|---|---|
| **H1 有 headroom** | 强基线（TF-IDF word+char n-gram + LR；或冻结 embedding + LR）在外层 CV 上主指标 ≤ 0.90（AP 或 AUC） | Phase 1：T2 0.9939 → S1 不可达；U 上 base 太强 → 语义无处可加 |
| **H2 有 floor** | 强基线主指标 ≥ 0.60 | 否则任务没有可学的信号，语义标签也无从验证 |
| **H3 语义 gap 存在** | 冻结语义 embedding + LR 相对 TF-IDF + LR 的 Δ ≥ 0.02，或在「改写 / 混淆 / 跨域」子集上 TF-IDF 明显掉点 | 若词法已饱和，语义标签只会是词法的冗余编码 |
| **H4 样本足** | 正例（或每类）≥ 1000；总样本 ≥ 2 万 | 把 MDE80 压到 ≤ 0.02，主指标可用 AP / Recall@K 而不只是 AUC |
| **H5 实体不重叠** | 训练 / 确认集按实体（用户 / 域名注册人 / 文档来源 / 作者）分组，实体 0 重叠 | Phase 1：用户 100% 重叠使一切高精确谓词变成 cohort 识别 |
| **H6 确认集 pristine** | 独立来源或独立时间段的确认集，agent 在发现期物理不可读，一次性读取 | 发现通道被反复使用后只剩「护栏」价值 |
| **H7 标签不是「同一批实体跨窗持续」** | 确认集里出现训练期没见过的实体 | 否则 T2 类任务必然天花板 |

**候选数据集方向（待 C2 审计，不在此断言其具体规模 / 可得性）**

| 方向 | 语义在哪里 | headroom 风险 | 备注 |
|---|---|---|---|
| 文本主题分类（如 20 Newsgroups / AG News 类） | 词义、领域词、句式 | 中：词法基线通常在 0.85–0.92 一带（**待实测**），困难类之间靠语义区分 | 天然多类；有「困难类对」可做压力测试 |
| 钓鱼 / 恶意 URL、邮件（公开订阅 + 良性域/正常邮件） | 品牌仿冒、诱导意图、URL 结构语义、混淆 | 不确定：公开基准上词法+树可能接近饱和 | 需按 H1 先验 headroom；可改用「未见品牌 / 时间切分」制造 headroom |
| Curlie（原 DMOZ）域名主题分类 | 域名词 + 目录类目（人工编辑，天然标签体系） | floor 风险：只用域名字符串信号弱；抓首页正文成本高 | 优点：可把「目录类目」当远监督语义标签 |
| HTTP 请求异常检测（如 CSIC 类） | 攻击类别（SQLi / XSS / 路径穿越） | floor→ceiling 都可能：关键词（`SELECT`、`../`）过强 | 语义标签容易与词法冗余，是检验「同预算词法对照」的好例子 |
| 内部威胁真实日志 | — | — | **目前没有公开、含 URL 语义的真实 insider-threat 数据**；CERT 是合成。Phase 2 若要保留「内部威胁」叙事，只能换模态（logon / email / device）或换任务 |

**选择建议**：优先选「H1–H7 全过、且 H3 语义 gap 明显」的一个数据集做 MVP；其余作为复现集。数据集审计由 C2 负责，输出 `docs/campaign2/DATA_AUDIT.md`（含 headroom / floor / 实体重叠 / 语义 gap 四项实测）。

---

## 3. Phase 2 架构候选（3 个设计，可组合）

### 3.0 共同原则（每一条都对应一个 Phase 1 失败点）

1. **先冻结强基线，再谈语义增量**（A3）：语义标签的默认位置是「基线之后的残差阶段」或「规则层」，不是与基线特征拼接竞争。
2. **标签有预算，grow 必配 prune**（A5）：列数上限 + 冗余合并 + 支撑下限。
3. **一切选择在内层折内做**（A6）：外层折只出估计；确认集只读一次。
4. **每个标签必须可审计**：自然语言定义、确定性 matcher、provenance（先验 / 远监督 / LLM 提案 / 挖掘）、anchors（正 / 反 / 边界例）、预期机制、方向（单调性）。
5. **语义 ≠ 词法冗余**：任何语义增量都要过「同预算词法对照」。
6. **LLM 不在推理路径**：只用于提案、命名、抽样审计；特征必须由确定性代码在本地计算（可复现、fold-local）。

### 3.1 设计 A：语义打标体系 → 紧凑特征 → XGB（表示层）

**谓词形式**（按成本 / 可审计性排序，可混用）

| 层级 | 形式 | 例子 | 成本 | 可审计性 |
|---|---|---|---|---|
| L1 | 词法（归一化后关键词 / 正则） | 去混淆（leet、homoglyph、ROT13/base64、IDN punycode）后的词表命中 | 低 | 高 |
| L2 | 结构语义 | URL 部件（注册域、TLD、子域层级、path token、query key、fragment）；邮件部件（发件域 vs reply-to、主题模式、链接锚文本） | 低 | 高 |
| L3 | 远监督类目 | 外部类目体系（目录类目 / IAB / ATT&CK / 品牌名单 / 威胁家族）经匹配投影成标签 | 中 | 高（有出处） |
| L4 | embedding 簇命名 | 冻结编码器 → 聚类 → LLM 给每簇命名与定义 → 谓词 = 簇隶属度（软命中） | 中 | 中（定义可读，matcher 是向量） |
| L5 | LLM 判定蒸馏 | 对抽样样本按封闭属性表让 LLM 打标 → 训练本地小分类器作为 matcher | 高 | 中（需抽检 precision） |

**特征接口（修正 Phase 1 的 A3 / A4 / A5）**

- 每标签 ≤ 2 列（`hit`、`weight/count`），整块 ≤ 60 列（预算 B）；方向已知的标签加 monotone constraint。
- **稀有但精确的标签（支撑 < n_min，例如 30）只进规则层**（单调 logit 偏置或置顶），不进树特征——Phase 1 证明固定 XGB 无法在 12 行上分裂，而规则层可以（Round 3 门控）。
- **残差阶段**：`base_margin = logit(base_oof)`，XGB 只在「语义列 + 少量交互」上拟合残差；base OOF 必须在同一折内计算（fold-local），避免语义块与 48 维基线争夺分裂。
- **prune**：内层折的 group-permutation 重要性 + 命中集 Jaccard 冗余（> 0.8 合并）+ 支撑下限；连续两轮零增益的标签 retire。

**评价器**：嵌套分组 CV（外层出估计、内层做选择）、配对 Δ + 整簇 bootstrap、预注册 MDE、headroom / floor 检查。

### 3.2 设计 B：可读替身（教师 → 语义学生）

- **教师 T**：强黑盒（TF-IDF word+char n-gram + LR；或冻结 embedding + LR / XGB）。
- **学生 S**：语义标签上的加性模型（标签桩 / 浅树 / 标签命中上的 LR）。
- 两个读数：
  1. **保真度** = S 相对 T 的 AP / AUC 保留率；
  2. **dark matter** = 逐样本 `margin_T − margin_S`，按切片汇总（簇、top n-gram、实体类型、长度分位、混淆标记）。
- **矿工的目标改成 dark matter 切片**（A2）：教师知道而标签体系不知道的东西，而不是弱模型的残差；矿工输出「文本切片 + 证据」，不是 host 集合——namer 在 Phase 1 的 8 次弃权是对混合 host 集合的正确反应。
- **接受准则**：新标签须在内层折上把保真度提高 ≥ δ，且与现有标签命中集 Jaccard ≤ τ。
- **价值**：即使没有准确率增量，也能给出独立的「可读替身」结论（可解释性），与准确率宣称分开。

### 3.3 设计 C：RSI 闭环（propose → compile → evaluate → curate → iterate）

| 角色 | 职责 | 约束 |
|---|---|---|
| Proposer（LLM） | 读 dark-matter 切片 + 现有体系 + playbook，提案 ≤ K 个谓词（定义 / matcher 规格 / 机制 / 反例） | 缓存；只给切片与证据，不给标签 |
| Compiler | 把 matcher 规格编译成确定性代码 + 单测 + anchors；抽样跑 sanity | 任何不可编译的提案直接拒（R-MATCHER） |
| Critic（盲评，换模型） | 只看「定义 + 样本」判断语义是否成立 | 不看提案来源、不看分数 |
| Evaluator | 嵌套分组 CV；placebo + 同支撑随机谓词 + 同预算词法对照 | 预注册判据；只出聚合 |
| Curator | grow / prune / merge / retire；版本哈希；案例库 | 每轮只写一个可回滚版本 |
| Orchestrator | 预算（LLM 调用 / 拟合次数）、停止规则、轮报 | 不参与打分 |

每轮循环（伪代码）：

```
state = (taxonomy.json, case_library.jsonl, playbook.md)
for round in 1..R:
    slices = mine_dark_matter(state)                     # 文本切片 + 证据
    cands  = proposer(slices, taxonomy, playbook, K<=6)   # LLM，按 payload 哈希缓存
    for c in cands:
        m = compile(c)                                   # 确定性 matcher + 单测 + anchors
        if not critic(m): case_library.append(R-CRITIC); continue
        r = evaluate(m, inner_folds)                     # 嵌套 CV + 三种对照
        case_library.append(gate(r))                     # accept / shadow / reject + 原因码
    taxonomy = curate(taxonomy, accepted)                # grow / prune / merge，版本哈希
    playbook = update(playbook, case_library)            # 从拒绝原因归纳规则
    if plateau(3 rounds, best_delta < delta_min): break
```

**防选择偏差 / 过拟合**

- 候选总数 K×R 记账并写进报告；placebo 门用 `1−α/(K·R)` 分位。
- **嵌套选择复现**（Phase 1 的 U6）：在发现池内再切「选择折 / 评估折」，验证「选择程序」本身的外层 Δ——Phase 1 的程序级 outer Δ CI 含 0，说明选择程序本身没有被验证过。
- 确认集只读一次；读取前冻结候选哈希（沿用 v2 的账本 / 冻结 / A5 签署 / 恢复披露）。
- 标签 provenance 四类（先验 / 远监督 / LLM 提案 / 挖掘）分开报，不混成一个「语义块」。

### 3.4 推荐组合与明确不做的事

**推荐**：A（表示层）+ B（挖掘目标与接受准则）+ C（闭环）。A 回答「谓词长什么样、怎么变成特征」，B 回答「挖什么、留什么」，C 回答「怎么转」。

**明确不做**（都是 Phase 1 的坑）：

- 把语义标签直接拼到强基线特征上（A3）。
- 用 host / 词大袋与语义标签一起堆（稀释；U 上 path_only 0.4982）。
- LLM 在推理时逐样本判定（成本、不可复现、无法 fold-local）。
- 在没有 headroom 的任务上做（D1）。
- 让发现通道兼任确认（A6）。

---

## 4. 最小可跑实验（MVP，1–2 小时）

### 4.1 目标

在一个通过 §2 画像的数据集上回答一个问题：**agent 维护的语义标签体系 + XGB，相对强基线是否有增量？** 只做一轮 grow，不做多轮 RSI。

### 4.2 步骤（时间盒）

| 步骤 | 时间 | 内容 | 产物 |
|---|---|---|---|
| 0 数据体检 | 15′ | H1–H7；TF-IDF + LR 5 折基线 | headroom / floor / 实体重叠 / 语义 gap 四项实测 |
| 1 冻结强基线 | 15′ | TF-IDF(word+char) + LR；结构特征 + XGB；全链路 fold-local | base OOF（logit）、基线指标 |
| 2 标签体系 v0 | 20′ | ≤ 40 个标签：先验（数据集文档 / 领域类目）+ LLM 对抽样提案（缓存）；编译 matcher + anchors | `taxonomy_v0.json`、命中矩阵 |
| 3 残差阶段评估 | 15′ | `XGB(base_margin = logit(base_oof) + 标签列 + 少量交互)` vs base；嵌套 5 折分组 CV；配对 Δ + bootstrap | ΔAP / ΔAUC [CI]、护栏 |
| 4 三个对照 | 15′ | (a) shuffled 标签 placebo；(b) 同支撑随机谓词；(c) 同预算词法（按与残差的互信息取 top-N 词 / 二元组） | 三条对照 Δ |
| 5 一轮 grow / prune | 10′ | dark-matter 切片 → LLM 提案 6 个 → 评估 → 接受 / 拒绝 | 案例库 6 条、`taxonomy_v1` |
| 6 结论 | 10′ | 按 §4.3 判据写结论 | MVP 报告 |

算力预算：≤ 50 次 LLM 调用（全部缓存）、≤ 200 次 XGB 拟合（≤ 5 万行 × ≤ 100 列，秒级）、embedding 只用冻结编码器一次前向。

### 4.3 判据（预注册，数字）

- 主指标：AP（不平衡 / 二分类）或 macro-AUC（多类）；护栏：Recall@5%、macro-F1。
- **Go（增量）**：外层 Δ ≥ max(0.01, 实测 MDE80) 且 CI 下界 > 0；**且** (c) 同预算词法对照不显著（标签赢的是语义而不是「更多词」）；**且** (a) placebo Δ ≤ 0。
- **Go（可读替身，不宣称增量）**：≤ 40 个标签的学生保留教师 ≥ 90% 的 AP，且在改写 / 混淆 / 跨域子集上比词法学生掉点更少。
- **No-go**：CI 含 0 或 Δ < MDE → 报阴性，进入 §4.4。
- 多重比较：一轮 6 个候选全部报，不挑。

### 4.4 失败怎么办

| 症状 | 诊断 | 动作 |
|---|---|---|
| base ≥ 0.97 | 天花板 | 换更难的切分（未见品牌 / 时间 / 稀有类）或换数据集；不在 ceiling 上做语义 |
| base ≤ 0.60 | floor | 任务无可学信号；换数据集 |
| 标签 Δ ≈ placebo | 标签是噪声列 | 查定义 / matcher；转向 B（dark matter 是否可命名） |
| 标签 ≈ 同预算词法 | 语义冗余 | 换谓词形式（L3 / L4 / L5）或换任务（需要语义 gap） |
| 只有规则层有效 | 稀有精确事件 | 报「规则层」结论；树特征接口不适合稀有事件（Phase 1 A4） |
| LLM 提案全被拒 | 体系 / 输入瓶颈 | 改给切片而非词表；或改用 embedding 簇命名 |
| 折间方差大 | 标签过多 / 支撑小 | prune 到 ≤ 20 标签；提高支撑下限 |

---

## 5. 需要与 C1 / C4 / C2 对齐的接口与协议要点

### 5.1 与 C1（协议 / 统计）

1. **协议 v3 预注册**（先于任何实验 commit）：发现池 D（嵌套分组 CV：内层选择 / 外层估计）、确认集 C（一次性）、headroom / floor 门、MDE 与最小有意义效应、候选计数 K×R、嵌套选择复现、停止规则（连续 3 轮无接受且最优 Δ < δ）。
2. 重采样单位与分组键（实体）、分层变量、并列打破；指标定义沿用 `metrics_version: v1`（不改 `metrics.py`）。
3. **语义组的定义**（哪些列算语义）与 provenance 四分类的宣称规则；S5 式机制判据（消融 + 同基数非语义对照）如何映射到新架构。
4. 确认集账本、候选冻结、A5 签署、恢复披露模板（沿用 v2）。
5. 宣称分级：增量（L-B）与可读替身（L-A）分开；失败即诚实空结果。

### 5.2 与 C4（基线 / 建模 / harness）

1. **残差阶段接口**：`fit_base(fold) → oof_logit`、`fit_residual(fold, tag_matrix, base_margin)`；全链路 fold-local（词表、IDF、SVD、embedding、簇中心、阈值）。
2. **规则层接口**：稀有精确标签 → 单调 logit 偏置 / 置顶，带优先级与精度审计；与树特征分开评估。
3. **标签注册表与算子**：`taxonomy.json`（id、定义、matcher、provenance、anchors、方向、支撑、版本哈希）、`grow / prune / merge / retire` 可回滚、`case_library.jsonl`。
4. **LLM 客户端**：按 payload 哈希缓存（沿用 `loop.NamerClient`）、预算上限、失败不缓存、prompt / response 落盘。
5. **评估 harness**：嵌套分组 CV、整簇配对 bootstrap、三种对照（placebo / 同支撑 / 同预算词法）的统一实现 + 单测（折间实体不相交、无未来信息、`groups=None` 与 v1 逐字节一致）。

### 5.3 与 C2（数据）

1. 数据画像审计（H1–H7）与候选数据集排序，输出 `docs/campaign2/DATA_AUDIT.md`。
2. 语义 gap 检验（冻结 embedding + LR vs TF-IDF + LR；改写 / 混淆子集）。
3. 数据集文档：标签定义、实体键、时间字段、许可、下载脚本与指纹。

---

## 6. 风险与诚实边界

1. **语义标签可能只是词法的重编码** → 同预算词法对照是硬门（Phase 1 没有这个对照，所以「无增量」也无法区分「无语义信号」与「语义被词法覆盖」）。
2. **LLM 提案会幻觉** → 编译器 + anchors + 盲评 critic + 抽样 precision 审计；LLM 不进推理路径。
3. **可读 ≠ 更准** → 两种宣称分开报。
4. **多轮选择** → 嵌套选择复现 + 确认集；候选计数透明。
5. **成本** → 每轮 LLM / 拟合预算上限与缓存。
6. **外部效度** → Phase 1 的结论限定在合成 benchmark；Phase 2 换数据后也不自动外推到真实组织。
7. **本文档是设计，不是结果** → MVP 数字出来前不对「语义有增量」做任何判断。

---

## 7. 建议的 Phase 2 轮次结构

| 轮 | 负责人 | 内容 | 产物 |
|---|---|---|---|
| R0 | C2 / C1 / C4 | 数据审计与选型；协议 v3 预注册；强基线冻结（fold-local） | `DATA_AUDIT.md`、`PROTOCOL_V3.md`、base OOF |
| R1 | C3 | 标签体系 v0 + MVP（§4） | `taxonomy_v0.json`、MVP 报告 |
| R2–R3 | C3 + C4 | RSI grow / prune 两轮，每轮 ≤ 6 候选 | 案例库、playbook、`taxonomy_v2` |
| R4 | C4 | 冻结 + 确认集一次性读取 + 宣称分级 | 终值报告 |

**Phase 1 可直接复用的资产（不要重写）**：`agentxgb.taxonomy`（节点 / matcher / 版本哈希 / 编辑算子）、`features.build_tag_features`、`miner`（ledger / enrichment / beam）、`scoring`（placebo / 同基数对照）、`loop.NamerClient`（缓存）、`campaign.py`（分组折 / as-of）、`evaluation(groups=)`（整簇 bootstrap），以及预注册 / 账本 / 冻结 / 恢复披露的纪律。
