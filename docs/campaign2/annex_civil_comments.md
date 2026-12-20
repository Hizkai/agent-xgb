# Annex B — Civil Comments（`google/civil_comments`）预注册附件（轻量版）

> 状态：**预注册 · commit 即生效，先于 Civil Comments 一切实验**；母协议 V3（`5354291`）；共享机器（候选架构/发现纪律/确认程序/宣称档位）继承 `annex_curlie.md` §5/§8/§9/§7，本文只写差异与明确判据。
> 版本：annex-civil-v1 · 2026-12-20 · 作者：C1。test 读取预算 = 1；账本同 V3。

## 1. 数据卡与划分

- **来源**：HF `google/civil_comments`（Jigsaw/Civil Comments）；**CC0-1.0**；人工标注（众包标注者比例 → float 0–1）。
- **规模**：train 1,804,874 / val 97,320 / test 97,320（原生三分）。
- **字段**：`text` + float 标签列。**schema 核定（预注册）**：C2 下载时冻结实际标签清单——公开 schema 通常为 **7 个目标**（toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit；任务简报写 8，以实际 schema 为准并记录差异）；标注辅助列（*_annotated 等）**不作标签**。
- **二值化（预注册）**：label ≥ 0.5 → 正（Jigsaw 惯例）；float 原值只用于标签构造，不作特征。
- **主任务集（预注册）**：toxicity / insult / obscene / identity_attack 四个较常见标签（抽样正例率 ~8.2% / 6.1% / 0.6% / 0.7%，全量率以审计为准）；severe_toxicity / threat / sexual_explicit 稀有标签**单独报 PR-AUC/Recall@K，不入主复合指标**。
- **哈希**：下载时 sha256 入注册表；test 哈希锁定 + 门禁；split 不相交审计（行级近重复/引用转发跨 split 检测，C2 发现前执行；跨 split 精确重复 > 0.1% → 预注册去重规则：保留 train 优先、val/test 移除并披露）。
- **角色**：train 拟合（发现迭代可用预注册 **200k 分层子样本 seed 42** 提速，全模型对称；终拟合 = 全 train）；val 发现/选择/阈值；test pristine 1 读。**不做 train+val 重拟合**。

## 2. 指标与阈值

- **主指标 = toxicity PR-AUC（AP，阈值无关）**；复合辅 = 4 主任务 macro-PR-AUC；每任务 AUC/PR-AUC；macro-F1@val 选阈值（4 任务，逐类网格 0.05–0.95，冻结）；Recall@1%。
- 重采样单位 = 行（评论；无用户 ID，实体重叠不可观测 → 披露）；B/seed/CI/MDE 机器同 annex A §2.2。

## 3. 基线族与候选

- 基线：B_maj；B_word（word TF-IDF 1–2 gram + LR，C ∈ {0.1,1,10}）；B_char（char 3–5 + LR）；B_tfidf_xgb（top-20k + XGB）；**B_emb 参考线**（冻结句编码器 + LR；新闻/评论文本上预期强，强制披露）。最强经典 = val 主指标最高者，冻结。
- 快速探针（C2，12k 样本）：toxicity TF-IDF+SGD **AUC 0.830** / acc 0.929 / macro-F1 0.614（majority acc 0.919）→ headroom ≈ 0.17 AUC，floor 充足；正式冻结复核。
- 候选 = 冻结最强经典 base + agent 语义残差层（annex A §5 同构）；语义谓词方向：身份词/威胁句式/脏话词典/否定与引号上下文/攻击意图（provenance 四分类；LLM 不在推理路径）。

## 4. 功效 / MDE（估计，待实测）

- test 97,320，toxicity 正例 ~8,000：AP SE ≈ **0.002–0.005**；配对（共享 base，ρ 高）SE_Δ ≈ 0.001–0.003 → **MDE80 ≈ 0.003–0.008**。
- **最小意义效应 = Δtoxicity-AP ≥ 0.01**（≥~1.5–3× MDE）；val 发现可分辨 Δ ≥ ~0.005。
- 稀有标签（threat/severe_toxicity 正例 ~200/极少）：per-task 只作 descriptive/suggestive，不作裁决。

## 5. 成功判据（明确）

- **P1**：test 一次读取，冻结候选 − 冻结最强经典基线，**Δtoxicity-AP CI 下界 > 0 且 Δ ≥ max(0.01, 实测 MDE80)**；护栏：4 任务 macro-PR-AUC Δ CI 下界 ≥ −0.01、macro-F1 Δ CI 下界 ≥ −0.01。
- **P2**：与 Curlie（或 IAB）构成 ≥2 任务族复现，**同一方法哈希**（域名主题分类 vs 评论风险语义 = 不同族）。
- **P3**：消融 + **同预算词法对照（硬门）** + placebo/同支撑随机（annex A §7 P3 同构，量纲换 AP）。
- **P4**：seeds {42,43,44} ≥2/3 正 + 均值 > 0；审计零未决；计数/账本 1/1。
- 档位/失败分支同 annex A §7 / V3 §4.5。

## 6. 退化审计与特定披露

1. 近重复/引用转发跨 split（C2 审计，规则见 §1）；无时间字段 → 原生随机 split 合法。
2. **身份词偏差**（Jigsaw 已知）：identity_attack 与身份词强相关 → 语义谓词若只是身份词表，可能复现标注偏差；报告须附身份子群敏感性（可选描述性）与偏差讨论。
3. 无用户/作者 ID → 实体级重叠不可观测（披露）；行级去重审计兜底。
4. **内容安全**：文本含冒犯/攻击内容；CC0 但报告只出聚合，不转载原文样本；LLM 提案 prompt 不含 test 数据。
5. 标签 = 众包比例二值化，非客观真值；阈值 0.5 惯例披露。
6. 外部效度：英文评论平台 benchmark，不外推真实组织。

## 7. 生效

- [x] commit 预注册；[ ] C2 下载/schema 核定/哈希/审计；[ ] 基线冻结（val）；[ ] 发现 → 冻结 → test 1 读 → 裁决。