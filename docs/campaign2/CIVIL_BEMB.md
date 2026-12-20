# Civil Comments B_emb 参考线（冻结句编码器 + LR）

按 annex B §3 / PROTOCOL_V3 的强制披露要求，本轮补齐 **B_emb 参考线**。使用**真实预训练冻结句编码器**（非 TF-IDF/SVD 近似线）：Model2Vec 静态句嵌入 `minishlab/potion-base-32M`（主参考线）与 `minishlab/potion-base-8M`（较小敏感性线），从 hf-mirror 下载并按文件 SHA-256 锁定。在 train200k 上拟合逐目标 LogisticRegression，在 dedup val（96,538 行）上报告指标，并保存 val 概率与冻结 LR 参数供 test 同批评估使用。test 未下载、未读取；val 不参与拟合，仅用于 C 网格、阈值与报告。

## 结果摘要

| 模型 | 维度 | 选中 C | toxicity PR-AUC | 4-task macro PR-AUC | macro ROC-AUC | macro-F1（tuned） | macro-F1@0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B_emb · potion-base-32M（primary）** | 512 | 10 | **0.562799** | **0.426238** | 0.924576 | 0.443889 | 0.344447 |
| B_emb · potion-base-8M（sensitivity） | 256 | 1 | 0.491069 | 0.353769 | 0.904793 | 0.377773 | 0.243439 |
| 最强经典 B_charword_sgd（冻结） | — | — | 0.691110 | 0.541975 | 0.954704 | 0.533464 | 0.403717 |
| Δ（32M − B_charword_sgd） | — | — | −0.128311 | −0.115737 | −0.030128 | −0.089575 | −0.059270 |

- **结论**：两条 B_emb 参考线均明显低于冻结最强经典基线 `B_charword_sgd`（32M：Δtoxicity-AP −0.1283、Δmacro-AP −0.1157、Δmacro-F1 −0.0896；8M 更低）。在 Civil Comments 毒性任务上，本轮的静态句嵌入 + LR 未超过 char_wb+word TF-IDF + SGD 基线。按协议，候选相对 `B_charword_sgd` 的增量评估必须**同批披露 B_emb 读数**；若候选低于 B_emb，须按规定写明「未达 embedding 水平」。
- **关键限定（诚实披露）**：本轮编码器是 Model2Vec **静态**句嵌入（蒸馏自 sentence-transformers；推理为 token 查表均值池化，非 transformer、非上下文）。它**不是** TF-IDF/SVD 代理，但也**不是** MiniLM/BGE 等 transformer 编码器。未在时间盒内运行 transformer 编码器的原因：环境无 torch / sentence-transformers，安装与 296k 条评论的 CPU 推理预计超过 25 分钟。因此本文件给出的是「真实预训练静态句编码器」参考线，**不得当作 transformer 编码器上限**；如需更强参考线，应在独立时段冻结并补测 `all-MiniLM-L6-v2` / `bge-small-en-v1.5` 等模型。

## 编码器身份与冻结哈希

| 项 | potion-base-32M（primary） | potion-base-8M（sensitivity） |
|---|---|---|
| 模型 id | `minishlab/potion-base-32M` | `minishlab/potion-base-8M` |
| revision | `1e5a03f8eeb2c98b928fbbd846f22f816360919f` | `bf8b056651a2c21b8d2565580b8569da283cab23` |
| 维度 / 词表 | 512 / 63,091 | 256 / 29,528 |
| tokenizer | `baai/bge-base-en-v1.5`（`tokenizer.json` 随模型） | 同左 |
| 输出 | L2 归一化，`max_length=512` | 同左 |
| `model.safetensors` sha256 | `99f6c33204c9231a7391871b7a3c91409b532c8f587a9ea44fc282303d8dec28` | `f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2` |
| `tokenizer.json` sha256 | `7d75cbc54318138807c401b0f0c9721117c628b39de8e8e0edb6cb17e0ee7d18` | `e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50` |
| `config.json` sha256 | `63c00d90824c832c04ec1d02b6a983fb90489bf049f29fbff15ba481b8a432ee` | `2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553` |
| 本地目录 | `.cache/campaign2/civil_comments/bemb_models/potion-base-32M/` | `.../potion-base-8M/` |

下载来源：`https://hf-mirror.com/minishlab/<model>/resolve/main/`（HF 直连超时；与 C2 数据下载一致）。脚本运行时逐个校验文件 SHA-256 与字节数；模型 config 含 `apply_pca`=512/256、`apply_zipf`=true、`normalize`=true。

## 拟合与选择

- **训练域 / 评估域**：`train200k.parquet`（200,000 行，指纹与冻结一致）拟合；`validation_dedup.parquet`（96,538 行）评估。test 未读。
- **头**：逐目标 `LogisticRegression(C, solver='lbfgs', max_iter=500, tol=1e-5, random_state=42)`，无特征缩放（嵌入已 L2 归一化）。收敛校验：在 8M 上 `lbfgs(tol=1e-5)` 与 `liblinear` 的 toxicity / obscene / identity_attack PR-AUC 差 ≤ 0.0004（如 toxicity 0.4911 vs 0.4912）；`tol=1e-3` 会过早停止（rare 类 ROC 退化到 ~0.55），已弃用。
- **C 网格**：`C ∈ {0.1, 1, 10}`，沿用经典基线族同一选择策略——按 dedup val toxicity PR-AUC 选，0.002 AP 容差内取正则更强（最小 C）者。**32M 选中 C=10**（grid AP 0.537161 / 0.560315 / 0.562799；C=1 距最佳 0.002484 > 0.002，不入选）；**8M 选中 C=1**（grid AP 0.478744 / 0.491069 / 0.492208；C=0.1 距最佳 0.013464）。随后以选中 C 重拟合全部 7 个目标。
- **选择计数**：B_emb 参考线两个编码器各比较 3 个配置（共 **6** 个参考线配置）；**独立于**冻结经典基线的 7 模型/25 配置选择计数，不修改 `civil_baseline_freeze.json`。
- **阈值**：沿用 annex 政策——逐目标在 val 上 0.05–0.95（步长 0.05）最大化 F1，并列取小。阈值向量（按 `LABELS` 顺序）与 `thresholds_hash` 记入 `results/campaign2/civil_bemb.json`。

## 逐任务指标（dedup val 96,538）

potion-base-32M（primary，C=10）：

| target | val 正例 | PR-AUC | ROC-AUC | F1（tuned） | 阈值 |
|---|---:|---:|---:|---:|---:|
| toxicity | 7,635 | 0.562799 | 0.897595 | 0.525866 | 0.25 |
| severe_toxicity | 0 | — | — | 0.000000 | 0.05 |
| obscene | 524 | 0.318463 | 0.932798 | 0.389058 | 0.15 |
| threat | 224 | 0.159638 | 0.951229 | 0.263499 | 0.15 |
| insult | 5,734 | 0.577071 | 0.916476 | 0.540673 | 0.25 |
| identity_attack | 664 | 0.246620 | 0.951435 | 0.319957 | 0.10 |
| sexual_explicit | 201 | 0.179631 | 0.945135 | 0.290993 | 0.15 |

potion-base-8M（sensitivity，C=1）：

| target | val 正例 | PR-AUC | ROC-AUC | F1（tuned） | 阈值 |
|---|---:|---:|---:|---:|---:|
| toxicity | 7,635 | 0.491069 | 0.874501 | 0.471934 | 0.25 |
| severe_toxicity | 0 | — | — | 0.000000 | 0.05 |
| obscene | 524 | 0.205406 | 0.902841 | 0.275598 | 0.10 |
| threat | 224 | 0.125726 | 0.949693 | 0.220807 | 0.10 |
| insult | 5,734 | 0.498206 | 0.894455 | 0.481434 | 0.20 |
| identity_attack | 664 | 0.220395 | 0.947375 | 0.282127 | 0.15 |
| sexual_explicit | 201 | 0.130529 | 0.935365 | 0.212264 | 0.10 |

`severe_toxicity` 在 val 上 0 正例，PR-AUC / ROC-AUC 不可定义；`threat` / `sexual_explicit` 仅作 descriptive，不入主复合指标。

## 产物与 test 同批评分

缓存目录 `.cache/campaign2/civil_comments/`：

| 文件 | 形状 / 类型 | SHA-256（前 16 位） | 用途 |
|---|---|---|---|
| `val_prob_bemb_potion32m.npy` | 96,538 × 7 float32（`LABELS` 顺序） | `41e5e9dd090b67cc` | primary 参考线 val 概率 |
| `bemb_lr_potion32m.npz` | `coef` 7×512、`intercept` 7、`C`、`thresholds`、`labels`、模型 id/revision | `2836671ca13902c2` | 冻结 LR 参数（含阈值；固定 zip 时间戳，复跑哈希稳定） |
| `val_prob_bemb_potion8m.npy` | 96,538 × 7 float32 | `7407736eec452909` | sensitivity 参考线 val 概率 |
| `bemb_lr_potion8m.npz` | `coef` 7×256、`intercept` 7、`C`、`thresholds`、`labels` | `22d6105044ff13af` | 冻结 LR 参数（含阈值；固定 zip 时间戳，复跑哈希稳定） |

完整哈希、逐任务指标与选择记录见 [civil_bemb.json](../../results/campaign2/civil_bemb.json)。该 JSON 以 `models` 为主结构（`potion-base-32M`、`potion-base-8M`，`primary_model = potion-base-32M`），并在顶层保留 `potion-base-8M` 的 `encoder/config/grid/thresholds/thresholds_hash/metrics/artifacts` 扁平视图（`flat_view_note` 注明）以兼容 20:31 版冻结读取逻辑。

test 同批评分（**必须**通过 C4 的账本/门禁后执行；本轮未读 test）：

```sh
.venv/bin/python -m experiments.campaign2.civil_bemb --model potion-base-32M \
  --score-parquet <test.parquet> --out <test_prob_bemb_potion32m.npy>
```

该命令只加载冻结编码器与已保存的 `bemb_lr_*.npz`（不重拟合、不读标签、不选阈值），输出 7 列 float32 概率；阈值使用 npz 中的 val 冻结值。自检：以同一命令对 `validation_dedup.parquet` 重打分，与保存的 val 概率最大绝对差 4.17e-7（float32 舍入），矩阵形状/顺序一致。

## 环境、耗时与复现

- **环境**：Python 3.12.15、numpy 2.5.5、scipy 1.18.1、scikit-learn 1.10.0、pandas 3.1.2；参考线临时安装 `model2vec==0.13.0`（`tokenizers==0.23.3`、`safetensors==0.8.0`、`huggingface-hub==2.8.0`），**未改 `pyproject.toml` / `uv.lock`**。
- **耗时**：首次全量 79.05 s（共享机器高负载）；定稿复跑 28.17 s（32M：编码 0.64 s、C 网格 8.97 s、7 目标拟合 12.59 s；8M：编码 0.39 s、C 网格 1.76 s、7 目标拟合 2.64 s）。远低于 25 分钟时间盒，未使用 proxy 降级。
- **复现**：

```sh
uv pip install model2vec==0.13.0
# 已缓存 .cache/campaign2/civil_comments/bemb_models/{potion-base-32M,potion-base-8M}/
# （下载：https://hf-mirror.com/minishlab/<model>/resolve/main/{config.json,model.safetensors,tokenizer.json}）
.venv/bin/python -m experiments.campaign2.civil_bemb
```

脚本先校验 train200k / validation_dedup / 编码器文件指纹，再编码、选 C、拟合、评估并原子写出 JSON 与 4 个缓存文件。

## 与 20:31 已签 method freeze 的关系（需 C4/C1 处理）

C4 于 20:31:05 签署的 `results/campaign2/civil_method_freeze.json`（`freeze_hash = 1312a807c615adbf...`，signed）写入的是本文件定稿前的 **potion-base-8M 中间快照**（当时 32M 尚未下载完成、8M 使用 liblinear）：`chosen_C = 1.0`、主任务阈值 `[0.2, 0.2, 0.1, 0.15]`（hash `9bad262a...`）、val toxicity AP 0.491174、`bemb_params_sha256 = 813586d4...`、`bemb_val_prob_sha256 = 3259afb2...`、`bemb_json_sha256 = 8f0b58c4...`、`bemb_script_sha256 = 0100b5a5...`。

定稿（本文件）新增 32M 并把两条编码器统一为收敛的 lbfgs 头（8M 概率与中间快照几乎相同：val toxicity AP 0.491069 vs 0.491174，Δ≈1e-4；差异主要是 F1 阈值 toxicity 0.25 vs 0.20）。因此 20:31 freeze 中下列 B_emb 字段与磁盘/本 JSON 不再一致：

| 项 | 20:31 freeze 记录（8M 中间快照） | 定稿（本文件） |
|---|---|---|
| 参考线模型 | potion-base-8M（liblinear） | primary potion-base-32M（C=10）+ potion-base-8M sensitivity（C=1） |
| 8M val_prob sha | `3259afb2...` | `7407736e...` |
| 8M params sha | `813586d4...` | `22d61050...` |
| civil_bemb.json sha | `8f0b58c4...` | `11dd4e56...` |
| civil_bemb.py sha | `0100b5a5...` | `792aee99...` |
| 8M 主任务阈值 | `[0.2, 0.2, 0.1, 0.15]`，hash `9bad262a...` | `[0.25, 0.2, 0.1, 0.15]`，hash `219adc1e...` |

`civil_test_confirm.py` 的 dry-run `B_emb_val_replay_exact` 将「当前 `score_parquet` 重打分」与「当前 `val_prob_bemb_potion8m.npy`」对比（自洽，max diff 2.98e-7），仍会通过；实际 test 评估使用 freeze 中已签阈值 `[0.2, 0.2, 0.1, 0.15]` 与当前 8M 参数（概率与中间快照差异约 1e-4 量级）。**建议**：在 test 读取（20:31 签署 + 60 min 缓冲 → ≥21:31）前由 C4/C1 二选一并记录：(a) 用定稿 `civil_bemb.json` 更新/重建 freeze 的 B_emb 字段并重签（推荐；可把 32M 作为 primary、8M 作 sensitivity，同时更新 4 个文件哈希与阈值）；或 (b) 保留 20:31 已签 freeze 不动，在 FINAL.md 披露「B_emb 二进制定稿于 freeze 之后、数值基本相同、阈值以 freeze 为准」，不得静默混用两套哈希。

## 披露与限制

1. **静态编码器限定**：Model2Vec 是真实预训练句嵌入（非 TF-IDF/SVD proxy），但为静态词平均、非上下文；transformer 句编码器未跑（环境+时间盒），不等同于 embedding 上限；强跑通档所需的「候选 ≥ B_emb」判定若仅基于本轮静态线，须同时注明 transformer B_emb 未测。
2. **选择披露**：C 在 val 上选（发现期允许，与经典基线族同策），阈值为 val 冻结值；共 3+3=6 个参考线配置，独立于冻结经典基线选择计数；不修改 `civil_baseline_freeze.json`。
3. **稀有标签**：`severe_toxicity` val 0 正例（PR-AUC/ROC 不可定义）；`threat`/`sexual_explicit` 正例约 200，仅 descriptive，不作裁决。
4. **方向性结论**：B_emb 32M（toxicity AP 0.5628）< B_charword_sgd（0.6911）；本轮不据此宣称「未达 embedding 水平」的下限，仅如实报告该静态参考线。
5. **无 test 访问**：test 未下载、未读取；账本 0 条；val 未参与拟合。
