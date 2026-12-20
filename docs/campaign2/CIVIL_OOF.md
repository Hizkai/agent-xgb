# Civil Comments 训练集折外概率与基线冻结核验

本轮为残差阶段生成了固定发现训练集的 7 列折外概率，并自动复算了冻结基线的身份、阈值、指标、选择计数与无 test 声明。训练集为 train shard 0 的 200,000 行分层样本，验证集为去重后的 96,538 行。验证文本只用于全量重拟合后的预测，已有验证标签和概率用于核验历史冻结值。全程未下载或读取 test。

## 结果摘要

- 三折 `StratifiedKFold`（按 toxicity，seed 42）完整覆盖 200,000 行；每折只在 133,333/133,334 行上拟合，再对留出折打分。折外耗时 214.92 s（70.80 / 73.01 / 71.09 s），全 train200k 重放 109.23 s，总耗时 326.56 s，未触发降级方案。
- 折外主任务 AP：toxicity **0.671039**、insult **0.686095**、obscene **0.450364**、identity_attack **0.290770**；4 主任务 macro AP **0.524567**。逐折 toxicity AP 为 0.6678 / 0.6687 / 0.6767，折间稳定。折外 AP 低于验证集全量拟合读数（0.691110）符合预期：每折只见到 2/3 训练行。
- `B_charword_sgd` 在完整 train200k 重拟合后对 val 的预测与冻结缓存 `val_prob_charword_sgd.npy` **逐元素一致**：`unequal_elements = 0`、`max_abs_diff = 0.0`，重放 `.npy` 的 SHA-256 与参考相同（`0b5945bb3c57d1cc83e7a2ebeca9ea58c6c29329473313ec7813e5876376bc70`）。
- `civil_baseline_freeze.json` 通过 **106/106** 项自动核对（身份与配置、7 个阈值重算与哈希、per-task 与汇总指标重算、家族 as-run、6 个网格选型与并列规则、7 模型/25 配置选择计数、去重记录、文件指纹、无 test 声明与账本缺失、headroom 判定）。本轮不新增任何选型。

## 残差阶段输入

缓存目录为 `.cache/campaign2/civil_comments/`。三个训练数组共用 `train200k.parquet` 的物理行序；`train200k_rowkey.npy` 记录每行的零基 `iloc`（当前为 0–199,999 的恒等序列），下游可据此校验或恢复对齐。完整文件 SHA-256、形状、类型和标签顺序见 [civil_oof.json](../../results/campaign2/civil_oof.json)。

| 缓存文件 | 形状 | 类型 | 内容 |
|---|---|---|---|
| `train200k_oof_prob_charword_sgd.npy` | 200,000 × 7 | float32 | 按 `LABELS` 排列的折外正类概率 |
| `train200k_y_primary.npy` | 200,000 × 4 | int8 | 按 `PRIMARY` 排列的二值标签：toxicity、insult、obscene、identity_attack |
| `train200k_rowkey.npy` | 200,000 | int64 | `train200k.parquet` 的零基 `iloc` 索引 |
| `val_prob_charword_sgd.npy` | 96,538 × 7 | float32 | 基于完整 train200k 拟合的验证集正类概率（本轮重放逐元素一致） |

7 列依次为 `toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit`。4 个主目标在概率矩阵中对应零基列 `[0, 4, 2, 5]`（顺序即 `PRIMARY`）。以下代码加载残差训练所需的概率和标签，并按仓库现有残差层的规则转换为 logit。

```python
from pathlib import Path
import numpy as np
from experiments.campaign2.curlie_harness import prob_to_logit

cache = Path(".cache/campaign2/civil_comments")
primary = [0, 4, 2, 5]  # LABELS -> PRIMARY: toxicity, insult, obscene, identity_attack
train_margin = prob_to_logit(np.load(cache / "train200k_oof_prob_charword_sgd.npy")[:, primary])
train_y = np.load(cache / "train200k_y_primary.npy")
rowkey = np.load(cache / "train200k_rowkey.npy")
val_margin = prob_to_logit(np.load(cache / "val_prob_charword_sgd.npy")[:, primary])
```

`train200k_y_primary.npy` 的 4 列与 `train_margin` 的 4 列一一对应（同按 `PRIMARY` 排序）。折外概率由未见过该行的模型产生，残差阶段在 `train_margin` 上训练可避免目标泄漏；`val_margin` 来自完整 train200k 拟合，只用于发现评估。

## 三折拟合与行覆盖

`StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` 按二值毒性标签分层。每折只在训练行上拟合词表、IDF 和 7 个分类器，再写回留出行的原位置。特征块按 `char_wb(3,5)`、`word(1,2)` 的顺序拼接，每块最多 50,000 维，`min_df=3`、`sublinear_tf=True`、Unicode 去重音、L2 归一化。分类器沿用 `B_charword_sgd` 的 log-loss、L2、`alpha=3e-6`、`max_iter=50`、`tol=1e-4`、`random_state=42`；特征构造直接复用 `civil_baselines.word_vectorizer()` 与 `char_vectorizer()`（本轮仅把两个向量器提取为模块级函数，参数未变）。

| 折 | 拟合行 | 留出行 | 留出 toxicity 正例 | 拟合 severe_toxicity 正例 | 留出行中与拟合折文本重复 | 耗时 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 133,333 | 66,667 | 5,182 | 1 | 549 | 70.80 |
| 2 | 133,333 | 66,667 | 5,183 | 2 | 562 | 73.01 |
| 3 | 133,334 | 66,666 | 5,182 | 1 | 535 | 71.09 |

每个训练行恰好预测一次（`rows_scored_exactly_once = 200,000`），所有概率有限且落在 [0, 1]。沿用发现样本保留的自然重复，按行分折后，1,646 个留出行（0.823%）在各自拟合折内有归一化文本相同的行；匹配规则沿用审计中的 NFKC、小写和空白折叠。`severe_toxicity` 全训练集仅有两个正例（折 2 的留出折没有正例），各折都能拟合二分类器，该列只作描述性使用。

按 `LABELS` 的 7 列折外 AP：toxicity 0.671039、severe_toxicity 0.000044（仅 2 正例，描述性）、obscene 0.450364、threat 0.246701、insult 0.686095、identity_attack 0.290770、sexual_explicit 0.268083。概率列均值与训练正例率接近（如 toxicity 0.0733 vs 0.0777），无系统性漂移。

## 验证集重放与冻结记录

`B_charword_sgd` 在完整 train200k 上重拟合后对去重 val（96,538 行）打分，与冻结缓存 `val_prob_charword_sgd.npy` 对照：`unequal_elements = 0`，`max_abs_diff = 0.0`，逐标签最大差均为 0，重放 `.npy` 的 SHA-256 与参考文件相同。重放耗时 109.23 s；这一步只验证确定性复现，不参与训练或阈值选择。

`verify_freeze` 对 `results/campaign2/civil_baseline_freeze.json` 执行 106 项核对并全部通过（冻结文件 SHA-256 `aaa116ab870975da4ded348f7bd834bab9b5764273a0ea909648b3551992f312`；`civil_baselines.json` `a7824e96c2eeda1edac2270f0c01c88ad9f3835174f6413df3567356073d3c75`；`civil_audit.json` `3a733942d055bf0d17641608e5802be596413b3a6db7fd3fdcef783c6427449d`）：

- **身份与配置**：`B_charword_sgd` 为家族最高 toxicity AP（0.691110，次高 `B_charword_lr` 0.690865）；标签、主任务、稀有任务与未定义任务（`severe_toxicity` 在 val 上 0 正例）一致；特征、`alpha=3e-6` 与归一化描述一致。
- **阈值**：7 个 F1 阈值由 `val_y` 与缓存概率重算一致，按概率列序为 `[0.25, 0.05, 0.05, 0.05, 0.25, 0.10, 0.05]`，规范化阈值向量 SHA-256 为 `bc62980a130869eb6fcffa4e44309aa5d19f66b88c4a723098d626cdcf1a1788`。
- **指标**：7 个任务的 per-task 指标与 5 个汇总指标，均由验证标签和缓存概率重算后与冻结值、`civil_baselines.json` 逐字段相等。
- **选择计数**：7 个基线、25 个配置（24 个网格配置 = 三种文本表示 × (5 个 SGD alpha + 3 个 LR C)，另加 1 个固定训练先验 `B_maj`）；6 个网格的选中值与并列规则重算一致（0.002 AP 容差内选正则更强配置）；跨模型按最高 val toxicity AP 选择。本轮三折与全量重放均使用已选配置，新增选型数为 0。
- **无 test 声明**：冻结文件、基线 JSON、审计 JSON 的 test 标志均为 false；测试账本 `results/campaign2_test_ledger.jsonl` 不存在（0 条）；缓存内无 test 文件。
- **其他**：去重记录与审计一致（97,320 → 96,538，移除 782）；冻结记录中的 5 个数据指纹（train200k、validation_dedup、val_prob、两个原始下载分片）逐字节一致，输入文件 SHA-256 全部记入 `civil_oof.json`；headroom 主门（toxicity PR-AUC 0.6911 ≤ 0.95，余量 0.309）通过，4 任务 macro ROC-AUC 0.9547 > 0.95 作为边界披露。

[冻结记录](../../results/campaign2/civil_baseline_freeze.json) · [折外记录](../../results/campaign2/civil_oof.json)

## 复现

在仓库根目录、具备上述发现缓存的环境中运行。脚本先校验输入指纹与冻结身份，再执行三折交叉拟合、全量重放与 106 项冻结核对；任一核对失败则不写出产物。输出原子替换三个训练数组与 `results/campaign2/civil_oof.json`（`schema = campaign2.civil.oof.v1`，含运行时间、环境、超参、折划分哈希、输入/输出 SHA-256 与完整核对清单）。每折留出行号的 SHA-256 取有序、little-endian int64 原始字节，其余哈希均取完整文件字节。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.campaign2.civil_oof
```

本轮实测总耗时 326.56 s（折外 214.92 s + 重放 109.23 s + 其余约 2.4 s 为加载、哈希与核对），无需 2 折或缩小样本的降级方案。`.cache/` 下的数组缓存不入库；`results/campaign2/civil_oof.json` 与本文档随 commit 入库。
