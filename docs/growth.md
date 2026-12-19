# 生长算法核心（W3）：taxonomy / features / scoring / miner / loop

> 对应 `method.md` §5.2–§5.6。全部代码在 `src/agentxgb/{taxonomy,features,scoring,miner,loop}.py`，单测在 `tests/test_{taxonomy,features,scoring,miner,loop}.py`。
> **数据纪律**：只读 `train`（events + train `flag`）；`test` / `oot` 的 flag 一次都没读（`LoopConfig` 拒绝非 train split）。指标与统计口径全部复用 `agentxgb.evaluation`（`docs/metrics.md` v1 冻结），不自写指标。
> 本文件不改动 W1（`data/evaluation/baselines/docs/metrics.md`）与 W2（`dsh/`、`dsh_agents.py`、`docs/dsh.md`）的任何文件，只 import 调用。

---

## 1. 数据流

```
train events (sample_id, ts, host, path)              agentxgb.data（W1 事件缓存）
   │  sessionize（30 分钟无操作）→ base；判定单元表 unit_table(host, path)
   ▼
Taxonomy S_t（种子 / 上一轮）                          taxonomy.py
   │  active 叶子 × 固定特征模板库 → 用户级特征 + lineage      features.py
   ▼
B3 = B0(22) + 标签特征  ──► 冻结 XGB + 分层 2 折 OOF ──► p_i → g_i = p_i − y_i, h_i = p_i(1−p_i)
   │                                                       scoring.residuals
   ├─► 残差账本 / 残差池 / 富集 / 束搜索 / 异质性分裂        miner.py
   │        └─ 匿名 host 子群
   ├─► DSH namer（agentxgb-namer preset，DeepSeek-Flash·high，带缓存）  dsh_agents（W2）
   │        └─ 名称 / 定义 / matcher / 反例   （abstain → 丢弃）
   ├─► 编译 matcher → 用户命中 → 残差增益 + placebo + 同基数对照   scoring.py
   │        └─ 裁决：shadow / proposed / rejected（廉价预筛，不是晋升）
   ├─► 最佳 shadow 候选：配对重训（缺省 nested；oof 为有偏选项）+ 接受门 G1–G5   evaluation（W1）
   ▼
案例库（JSONL，只追加） + 体系版本 S_{t+1}（每轮一个可回滚的 JSON） + run.json / report.md
```

---

## 2. 模块 API

### 2.1 `taxonomy.py` —— 标签体系表示（method §5.2）

| 对象 | 说明 |
|---|---|
| `Matcher(type, expr, matcher_v)` | `host_dict`（整站生效，大小写归一）/ `host_regex` / `path_regex` / `url_pattern`（host+path 的 fnmatch glob）/ `llm_judge`（占位，不可编译） |
| `TagNode` | `id, name, parent, axis(topic\|tier\|intent), partition(exclusive\|soft), definition, definition_v, matchers, matcher_combine(any\|all), anchors{pos,neg,boundary}, features[{template,window}], stats{…14 键}, axioms{monotone,allow_interact,deny_interact}, state, lineage` |
| `Edge(src, dst, type, partition, round, gain, evidence)` | `type ∈ split\|derive\|merge\|subsume\|replace` |
| `Taxonomy` | 节点 + 边 + `round`；`version`（tags+rules+edges 哈希）、`tags_hash()`、`rules_hash()`、`joint_version(templates, as_of)`；JSON / YAML `to_*` / `from_*` / `save` / `load` |

匹配语义：

- **判定单元 = `(host, path)`**。`match_units(units)` 在单元表上用 Python `re` 语义求值，`match_events` / `hit_users` 再 join 回事件 / 用户，所以单元级、事件级、用户级命中天然一致。`CompiledTag.event_expr()` 是纯 polars 表达式版本（Rust regex 语义），与 `match_arrays` 在常规正则上一致（单测对拍）。
- `matcher_combine: any` = OR（缺省）；`all` = AND（跨品类站点必须 `host_dict` + `path_regex` 且 `all`）。
- `feature_tags()` = **active 叶子**（有 active 子节点的内部节点不是叶子；`shadow` / 不可编译 / 只有空 `host_dict` 的节点不进模型）。
- `overlap(a, b)` 给出单元级 `overlap_coeff = |A∩B|/min(|A|,|B|)`（`exclusive` 兄弟 τ≤0.1 的口径）与 Jaccard；`coverage()` 给事件 / 用户覆盖率。
- 编辑算子（`Taxonomy.apply(op)` 返回**新**体系，原对象不动）：`Derive`（新节点进 `shadow`，边 `derive`）、`Split`（子节点强制 `exclusive`，边 `split` 带 coverage）、`Refine`（`matcher_v+1`，边 `replace`）、`Merge`（源 → `merged`，边 `merge`）、`Retire`（→ `deprecated` tombstone，可选 `subsume` 边）。`set_state` 用于人工签署后的 `shadow → active`。`update_stats` / `record_importance` 维护账本与 `importance_history`。

**种子体系** `seed_taxonomy(restrict_to_hosts=None, include_sensitive=False)`：

- 29 个 L1 topic（`partition: soft`）+ 1 个 intent 标签，状态 `active`；`topic.cloud_storage` 下附 3 个 `shadow` 子节点作为「三层结构 / exclusive 兄弟」示例（不进模型）。共 33 节点、30 个 active 叶子。
- 规则来源：`DATA_SCHEMA.md` 场景文本 + **train** host / path 清单，**不看任何 flag**。`restrict_to_hosts=train 主机清单` 时丢弃清单外的 host（词表只在 train 上拟合；regex 匹配器不受影响）。
- 5 个场景类目与 W1 `B1_CATEGORIES` 一一对应（`B1_EQUIVALENT_TAGS`）：`topic.job_career` / `topic.cloud_storage` / `topic.leak_site`（host_dict + `host_regex: wikileaks`）/ `topic.webmail` / `topic.monitoring_software`（host_dict + `host_regex: keylogger|webwatcher|spyware`，对 oot 的 train 未见 keylogger 站点是冷启动探针）。
- 通用 topic：news / sports / entertainment / social / shopping / deals_coupons / search_portal / tech / business / adtech / hosting_webdev / photo_media / gaming / travel / realestate / auto / food_dining / local_directory / shipping / telecom / reference_education / government / employer_defense / torrent。
- 覆盖：train 467 个 host 中 **430** 个进了 L1 词表（每个 host 恰好 1 个 L1）；未覆盖的 37 个 = **36 个敏感类目 host**（finance 20 / health 10 / dating 4 / religion 2，默认不入特征，`include_sensitive=True` 才加）+ `sparkstudios.com`（语义不明，故意不标）。种子对 train 事件覆盖 92.6%、用户覆盖 100%。
- **intent 轴**只有 `intent.job_hunt`：`path_regex` 匹配 `/WboUhagvat<digits>.<ext>`（ROT13 的 "JobHunter"）与 `/hotjobs|jobs/WboUhagvat…`。这是 CERT r5.2 里唯一能从 path 读出的意图信号，而且出现在雇主 / 国防承包商站点（lockheedmartin.com、northropgrumman.com、raytheon.com、boeing.com…）上——host 级标签表达不了。search / download / login / upload 这类通用意图规则**做不了**：本数据 path 是合成的 wiki 式标题（`/<Title>/<word>/<token><digits>.<ext>`），没有语义。tier 轴在本数据不适用。
- 合规：`sensitive_screen(id, name, definition, mechanism)` 是关键词闸门（method §5.9 / PIPL §28–32），循环用它拒绝触及敏感类目的提案（`R-SENSITIVE`）。

### 2.2 `features.py` —— 从标签到特征（method §5.3）

```python
build_tag_features(events, taxonomy, templates=None, windows=None, tags=None,
                   sample_ids=None, states="feature", units=None, as_of=None) -> pd.DataFrame
```

- `events`：split 名（走 W1 事件缓存）/ split 名列表 / 任意事件帧（没有 `session_id` 就现场 sessionize；已带 `session_id` 的帧保持原样，便于「缩短特征窗」这类过滤事件流复用全局 session）。
- 15 个模板，缺省 9 个：`count, share, n_hosts, n_sessions, active_days, night_frac, weekend_frac, revisit_rate, recency`；其余：`revisit_interval_p50, top1_share, entropy, trend, decay_count, repeat_frac`。
- **无命中 = XGB 稀疏感知默认方向**：计数类填 0，占比类填 NaN（交 XGB 原生缺失处理），不填 0 假装「命中但夜间占比为 0」。
- 窗口锚点 `as_of` = 帧内最后事件时间：`all`（整个 split 窗）/ `30d` / `7d`。`all` 继承 `docs/metrics.md` §7 的窗长漂移（test 只有 1 个月）；跨 split 可比计数请用尾窗。`recency` 以**用户自己最后一次事件**为锚（离职前求职的时间关系）。
- 列名 `<tag_id>__<template>__<window>`；`df.attrs["lineage"]`（列 → tag / template / window / definition_v / matcher_v / state / taxonomy_version）、`df.attrs["tag_columns"]`（tag → 列，归因用）、`df.attrs["skipped"]`、`df.attrs["templates_hash"]`。`tag_feature_lineage()` 不碰数据就能拿到同一映射。
- 节点自带 `features: [{template, window}]` 时覆盖模板库缺省。`templates_hash()` 是算子库版本，进 `joint_version`。

### 2.3 `scoring.py` —— 残差 / 增益 / 对照（method §5.4）

| 函数 | 语义 |
|---|---|
| `residuals(y, p)` | `g = p − y`，`h = p(1−p)` |
| `residual_gain_for_hits(hits, g, h, lam=1.0, gamma=0.0)` | 标签桩：`G, H, n, w* = −G/(H+λ), score = ½G²/(H+λ), gain = score − γ`；`hits` 可为布尔或软权重 `a_ik ∈ [0,1]` |
| `split_gain(parent_hits, children_hits, g, h, lam, gamma)` | `Σ_c ½G_c²/(H_c+λ) − ½G_P²/(H_P+λ) − γ(m−1)`，附 `coverage`。**调用方必须传入「移除父标签特征组后重训」的残差** |
| `partition_gain(groups, …)` | 以各组自身并集为「父」的增益（m=1 即标签桩）；对照用 |
| `placebo_gain(hits, …, n_perm=200, seed, alpha, n_tests)` | 命中向量随机置换 ×N 的零分布；`null_q_corr` = `1−α/(K·T)` 分位；`p_value = (1+#{null≥obs})/(N+1)` |
| `placebo_split_gain(parent, children, …)` | 在父命中集内置换子标签（组大小不变） |
| `same_cardinality_controls(hits, g, h, incidence, host_names, pool_hosts=None, children_hits=None, …)` | `G_ctl` / `G_rand` / `ΔG` + bootstrap CI，见 §4.3 |
| `group_permutation_importance(predict_fn, X, y, groups, …)` | 同一标签全部列**共用一次置换**的重要性（维护主信号） |
| `group_shapley_values(…)` | 抽样 group-Shapley（Owen 的近似，**仅供参考**，共线时单独定淘汰有偏） |
| `wilson_ci` / `shrunk_precision` / `psi` | 盲评精确率 CI、收缩精确率、PSI（账本字段用） |

### 2.4 `miner.py` —— 残差矿工（method §5.5）

| 函数 | 语义 |
|---|---|
| `user_host_incidence(events, min_users=1)` | 用户 × host 布尔矩阵 + 事件数（行 / 列排序确定） |
| `residual_ledger(inc, g, h)` | `host → (Σg, Σh, n_users, n_events, mean_g, score)` |
| `residual_pool(g, frac=0.05)` | `|g|` 最大的 x% 用户 |
| `enrichment(inc, pool_mask, min_support, fdr=0.01)` | `P(host\|pool)/P(host\|all)` + 单侧 Fisher + BH q 值 + `significant` |
| `beam_search(inc, g, h, …)` | 束搜索，见 §4.4 |
| `heterogeneity_candidates(inc, g, h, tag_hosts, …)` | Split 触发信号③：标签内各 host 的 `Σg` 符号矛盾 → 按符号分出的子群（两侧都要 ≥ `min_set_size` 个 host） |
| `mine_candidates(…)` | 账本 + 池 + 富集 + 束搜索（+ 可选异质性子群）→ 带证据的匿名候选 |
| `namer_payload(cand, task_id, …)` | 严格按 `docs/dsh.md` 的 `agentxgb.namer.input.v1` 顶层键构造；残差方向（`risk_up` / `risk_down`）与父标签提示放在 `evidence` 行里 |

### 2.5 `loop.py` —— 生长循环 v0

```python
cfg = LoopConfig(rounds=1, max_candidates=6, ...)
res = run_growth_loop(cfg)          # 写 run.json / report.md / taxonomy_round_<t>.json / namer_responses.json
```

- 冻结口径：`make_folds`（`StratifiedKFold(2, shuffle, random_state=42)`）、`oof_predict`（`baselines.XGB_PARAMS`）、`evaluation.evaluate / paired_delta`。
- `OofCache`（`.cache/agentxgb/oof_<内容哈希>.npy`）：同一特征帧 + 标签 + 超参的 OOF 预测只算一次；`structural_features()` 缓存 B0（按事件缓存指纹失效）。
- `NamerClient`：见 §5。
- `evaluate_candidate(ctx, cand, naming, …)` → 一个 case：命名结果、提案节点、审计（支撑、与现有标签重叠、去 top 1% 大户）、证据（`G_tag` 或 `G_split` + placebo + 对照）、裁决与原因码。
- 裁决码：`R-NAMER-ABSTAIN` / `R-NAMER-ERROR` / `R-NAMER-FALLBACK` / `R-SENSITIVE` / `R-MATCHER` / `R-MATCHER-EMPTY` / `R-SUPPORT` / `R-DUP` / `R-PLACEBO` / `R-CTL` / `R-NOT-SELECTED`。
- **每轮只把一个编辑 op 写进体系**（最佳 shadow 候选）；其余进案例库。
- `retest_candidate`：`retest_mode="nested"`（**缺省**）在一半 train 用户上挖掘 + 拟合、另一半打分（用户不相交，无偏）；`retest_mode="oof"` 在全体 train 用户上配对重训（`docs/metrics.md` §6.2 口径，**有选择偏差**，只作排序 / 闸门参考，不当泛化估计）。`check_gates` 给出 G1–G5，G6 恒为「待人工签署」，循环**永不自动晋升**。
- `force_retest`：本轮没有候选进 shadow 时，仍对得分最高的候选跑一次配对重训，结果标 `forced=true`，**只是流程机械校验**，不改变裁决与体系。

---

## 3. 怎么跑

```sh
uv run pytest                                   # 全套单测（合成夹具 + 假 namer，不调 LLM）

# 真实 DSH namer（DeepSeek-Flash · high · agentxgb-namer preset）；配对重训缺省 nested（用户不相交）
uv run python -m agentxgb.loop --rounds 1 --max-candidates 6 --force-retest

# 流程机械校验：不调 LLM（规则回退命名，候选封顶 proposed）
uv run python -m agentxgb.loop --no-llm --force-retest                    # 缺省 nested（无偏）
uv run python -m agentxgb.loop --no-llm --force-retest --retest-mode oof  # 有偏口径，仅作排序 / 闸门参考

# 选择偏差审计（train only）
uv run python scripts/w3_selection_bias_audit.py
```

常用参数：`--max-hosts`（|S| 上限）、`--min-users`（最小支撑）、`--namer-fallback {rule,skip}`、`--no-split`、`--retest-mode {nested,oof}`（缺省 `nested`）、`--taxonomy <json>`（从已存体系续跑）、`--case-library`、`--out-dir`。train 上一轮约 25–45 秒。

产物（均在 `results/growth_smoke_*/`）：`run.json`（机器可读全量）、`report.md`（人读）、`taxonomy_round_<t>.json`（可回滚版本）、`namer_responses.json`；案例库默认 `results/growth_smoke_case_library.jsonl`（只追加）。`.cache/agentxgb/`（OOF、B0、namer 缓存）已被 `.gitignore` 忽略。

---

## 4. 设计取舍

### 4.1 种子层「宽而浅」

CERT 的 host 全集只有 467 个，语义类目天然是 host 集合。种子把 430 个 host 划进 29 个 L1 topic，是为了让 B3（种子）与 B2b（Top-200 host 词袋）、B1（5 条场景规则）在**同一批 host** 上可比：种子层把 5 个场景类目、24 个通用类目作为 active 叶子，异质性分裂留给循环。软归属在种子里实际是硬划分（每 host 1 个 L1），留了 ≤2 的余量。

### 4.2 特征模板与缺失

模板库固定、跨轮次不变；无命中用 NaN 而不是 0，让 XGB 自己学默认方向。`count / share / n_hosts / n_sessions / active_days / night_frac / weekend_frac / revisit_rate / recency` 9 个模板 × 30 个 active 叶子 = 270 列，加 B0 共 292 列（与 B2b 的 222 列同量级）。

### 4.3 同基数非语义对照（预注册定义）

对候选命中集（m=1）或候选分裂的 m 个子组（`children_hits`）：

- `G_ctl`：把**对照池**的 host 按用户频次降序（并列按 host 名）排好，取**连续**的频次分位块，使并集用户数最接近目标基数（并列取更靠前的块）。对照池 = 父标签的 host（分裂）或全部 host（derive）。
- `G_rand`：host 随机序，在并集不超过目标基数时逐个加入；到不了目标时补一个超调最小的 host。×200 次，报均值 / q95 / max。
- 对照按 `partition_gain` 计分（各自与自己的并集比）。
- `ΔG = G_cand − max(G_ctl, G_rand)`；用户级 bootstrap（同一批重采样共享给三个增益，B=2000，seed 20261220）。
- **门**：`ci_low_gate = min(percentile 下界, 正态近似下界) > 0`。增益 `½G²/(H+λ)` 对 G 是凸的，bootstrap 分布整体上偏，percentile 区间可能不包含点估计（实测出现过），所以两个下界都要过。
- 推论：单 host 候选、或「本身就是某个频次分位块」的候选，`G_ctl` 会等于候选自身，`ΔG = 0`，**过不了门**——这是设计意图（语义不比频次切分强），也是 `min_set_size=2` 的理由之一。

### 4.4 矿工

- 束搜索得分用**用户级并集**的 `½G_S²/(H_S+λ) − γ|S|^β`，而不是 method 写的 host 级求和（后者对访问过多个 host 的用户重复计数；CERT 规模上精确并集很便宜）。
- 约束：`ΣH ≥ min_child_weight`、命中用户 ≥ `min_users`、`|S| ≤ max_hosts`、`|S| ≥ min_set_size`（缺省 2：单 host 标签就是 host 词袋的一列，不是语义类目）、可选 `max_hit_rate`（缺省 0.5：多数人段不是标签）。
- 多样性：每个集合大小最多 `per_size` 个（缺省 1），命中集 Jaccard ≤ 0.6。
- γ（维护成本）v0 取 0（没有实测），裁决用 placebo 的 `1−α/(K·T)` 分位作噪声底。
- 富集候选（`q < 0.01` 且过最小支撑）单独作为一个 host 集合候选。

### 4.5 循环

- 廉价预筛（placebo + 对照）全在 train OOF 上；`K×T` 多重比较校正（`n_tests = max_candidates × round`）。
- 候选被某个 active 标签包含（命中集包含度 ≥ 0.8，或来自异质性诊断）且双方都是纯 host 匹配器时，走 `Split`：移除父标签特征组重训取残差 → `G_split` + 分裂 placebo + 父内频次分位对照；「其余」子节点 = 父 host 减去候选 host。
- 多轮：已评估候选的 host 不再进矿工（探索性排除）；真正的证据累积需要晋升，而晋升需要人工签署。
- **配对重训口径**：缺省 `nested`（无偏，用户不相交；代价是正例减半、功效低）；`oof` 保留为有偏选项，**只作排序 / 闸门参考，不当泛化估计**（依据见 §7.1 与 `results/growth_smoke_D_selection_bias_audit/`）。
- 审计三问实现了两问：与现有标签的重叠、去 top 1% 大户后的增益（`heavy_users.drop_ratio`）。「特征窗减半」需要过滤事件流，留给 W4 的稳健性实验。

---

## 5. DSH 调用与缓存

- 只用 **namer** 角色（`agentxgb-namer` preset → Qoder / `qoder-cn/dfmodel` / DeepSeek-Flash / reasoning high），走 W2 的 `dsh_agents.run_agent("namer", payload, timeout_s=…)`；payload 严格是 `agentxgb.namer.input.v1` 的顶层键。proposer / reviewer 角色 v0 未接入（见 §7）。
- **缓存**：`NamerClient` 以 `sha256(role + 规范化 payload)` 为键，把已通过 W2 schema 校验的响应（含 `abstain`）存到 `.cache/agentxgb/namer_cache.json`（gitignore）；重跑同一 payload 命中缓存，不再起 DSH 进程。失败（超时 / 非零退出 / 非法 JSON / schema 违规）**不缓存**，下次重试。每次 run 把用到的响应另存到 `run.json` 目录的 `namer_responses.json` 供审计。
- **失败回退**：`--namer-fallback rule`（缺省）给一个规则生成的占位名称 + `host_dict`，但该候选裁决封顶 `proposed`、原因 `R-NAMER-FALLBACK`、体系不变；`skip` 则按 `R-NAMER-ERROR` 丢弃。语义上的 `abstain` 一律丢弃（method §5.5「命名失败即丢弃」）。
- 本次真实调用：循环内 **5 次**（首轮 5 个候选，全部 `abstain`）+ 开发期手工验证 1 次（`abstain`）。之后的重跑全部命中缓存。成本可忽略（单次约 2–9 秒）。
- namer 的弃权理由都指向同一件事：矿工给出的 host 集合跨品类（搜索引擎、短链、体育资讯、分类广告、文件分享……），没有可审计的共同语义，且部分触及敏感类目或与现有标签重叠。**命名通过率 0/5**。

---

## 6. smoke 结果（train，2026-12-20）

main = B0(22) + 270 标签特征，train OOF ROC-AUC **0.5500**（AP 0.0732，R@5% 0.081；对照：W1 的 B0 0.5431 / B1 0.5658 / B2b 0.5500）。

| run | 设置 | 结果 |
|---|---|---|
| `growth_smoke_A_real_namer` | 真实 DSH namer，oof 模式（当时缺省） | 5 个候选 → **5 个 abstain**（`R-NAMER-ABSTAIN`），无候选进入评分；体系版本不变 |
| `growth_smoke_B_no_llm_oof_retest` | 规则回退命名 + forced 重训（oof） | 5 个候选都过 placebo（p=0.005）、都不过对照（`R-CTL`，ΔG 的 CI 含 0）；forced 配对重训 ΔAUC **+0.0655** [0.0319, 0.0981]，MDE80 0.0468（**有偏**，见 §7.1） |
| `growth_smoke_C_no_llm_nested_retest` | 规则回退命名 + forced 重训（nested） | 一半用户（49 正例）上挖掘：3 个候选过预筛但因回退命名封顶 `proposed`，3 个被 `R-PLACEBO`+`R-CTL` 拒；forced nested 重训 ΔAUC **+0.0095** [−0.0401, 0.0560]，MDE80 0.0677 → `stay_shadow` |
| `growth_smoke_D_selection_bias_audit` | `scripts/w3_selection_bias_audit.py` | 见下表 |

选择偏差审计（同一协议、同一候选构造）：

| 读数 | ΔROC-AUC [95% CI] |
|---|---|
| 循环式：全体用户挖掘 + 全体用户 OOF 重训 | +0.0743 [+0.0418, +0.1059] |
| 嵌套：fold0 挖掘 + 拟合，fold1 打分 | +0.0261 [−0.0149, +0.0671] |
| 嵌套：fold1 挖掘 + 拟合，fold0 打分 | +0.0247 [−0.0249, +0.0734] |
| 对照：全体用户挖掘（含评估半），在 fold0 / fold1 的另一半打分 | +0.0674 / +0.0828 |

> 注：A / B / C 三次 run 产出时 `retest_mode` 的缺省还是 `oof`（B 显式 oof，C 显式 nested）；缺省改为 `nested` 之后没有重跑，`results/` 里的产物保持原样，各自的 `run.json` 里记有实际口径。

---

## 7. 已知限制与诚实边界

1. **oof 配对重训有选择偏差（最重要）。** 候选是在同一批 train 用户的 OOF 残差上挖出来的，再在同一批用户上重训评估，`ΔAUC` 主要反映「候选见过评估用户的标签」：循环式 +0.074，嵌套（用户不相交）+0.025 且 CI 含 0，约 3 倍差。因此 `retest_mode` 的**缺省已改为 `nested`**（无偏；代价：正例减半、功效低）；`retest_mode="oof"`（`--retest-mode oof`）保留为 `docs/metrics.md` §6.2 口径的**有偏选项**，**只作排序 / 闸门参考，不当泛化估计**。**W4 的 E2（Spearman(G_tag, ΔAUC)）若在同一批用户上挖掘并重训，同样会偏高**，建议按嵌套口径重做或至少并列报告。
2. **main 近随机 → 残差 ≈ 标签 → 矿工偏好宽集合。** OOF AUC≈0.55 时，`½G²/(H+λ)` 随「覆盖的正例数」增长，束搜索给出的是覆盖 45–75% 用户的 host 混合体，而不是语义一致的类目；namer 全部弃权，同基数对照也把它们拒了。这是本数据上「廉价粗筛 + 命名」链路的真实读数，不是实现缺陷——但也意味着**这一轮没有产出可进 shadow 的语义候选**。
3. **语义候选的增量空间被种子层占掉了。** 5 个场景类目、24 个通用类目、1 个路径级求职意图都已在种子里，新提案大概率与现有标签重叠（`R-DUP`）或只是其分裂；后续生长应主要走 `Split` / `Refine`。
4. **intent / tier 轴受限。** 只有 `intent.job_hunt` 一条路径级规则（见 §2.1）；tier 轴不适用。
5. **敏感类目默认不入特征**（36 个 host），金融 / 医疗 / 婚恋 / 宗教类目对模型不可见；这是合规取舍，不是遗漏。
6. **γ 的维护成本项取 0**，只用了 placebo 噪声底；真正部署需要标定。
7. **盲评精确率（reviewer）未接入**：评审方与提案方同为 DeepSeek-Flash，method §5.6 红线要求换模型 + 人工抽检，所以 v0 不做自动晋升；G6 永远待人工。
8. **维护算子未接进循环**：`group_permutation_importance` / `group_shapley_values` / `psi` 已实现并有单测，但没有自动 `Retire`。
9. **软归属**：`scoring` 支持期望命中权重，循环目前只用硬命中。
10. **多轮**只是「排除已见 host 的探索」，不是证据累积；晋升需要人工。
11. `url_pattern` 匹配器可用，但 DSH 三个角色的输出契约只允许 `host_dict / host_regex / path_regex`。

---

## 8. 给 W4 的交接

- 直接 import：`from agentxgb import taxonomy, features, scoring, miner, loop`。
- E2 / E3 用 `scoring.residual_gain_for_hits` / `split_gain` / `placebo_*` / `same_cardinality_controls`（`children_hits=` 即分裂对照）；「移除父标签特征组后重训」用 `loop.oof_predict(X.drop(columns=parent_cols), y)`，父标签列从 `features.build_tag_features(...).attrs["tag_columns"]` 取。
- 现成的语义分裂示例：种子里的 `topic.cloud_storage` → `cloud_drive / file_sharing / doc_sharing`（`shadow`，host 互不相交且覆盖父）。
- B3（种子）特征帧：`features.build_tag_features("train", taxonomy.seed_taxonomy(restrict_to_hosts=data.host_vocab("train", top_n=10**6)))`，与 `baselines.structural_features("train")` join 即 292 列；OOF 用 `loop.oof_predict`。
- `miner.mine_candidates` 的候选在 CERT 上命中率偏高（45–75%），与 E2 预注册的「0.5%–20%」不同源；需要窄候选时调 `max_hit_rate` / `max_hosts`。
- 选择偏差与嵌套口径见 §7.1 与 `results/growth_smoke_D_selection_bias_audit/`；循环的 `LoopConfig.retest_mode` 缺省是 `"nested"`（显式传参不受影响）。
