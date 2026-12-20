# CURLIE_HARNESS — Phase 2 Round 2：多标签评估 + 残差/规则接口 + pristine-test 门禁/账本/冻结

> 作者：C4（Modeling/Harness）· 2026-12-20 · 分支 `Hizkai/agent-xgb` · 未 push
> 对齐：`docs/campaign2/annex_curlie.md`（annex-curlie-v1：§2 指标 / §3 划分 / §4 基线族 / §5 候选 / §7 P1–P4 / §8 纪律 / §9 确认程序）、`docs/campaign2/PROTOCOL_V3_draft.md` §6、`docs/campaign2/ARCHITECTURE_V2.md` §5.2、`docs/campaign2/HARNESS_R1.md`
> 交错：C2 `experiments/campaign2/curlie_baselines.py`（未提交，运行中）/ `docs/campaign2/DATA_CANDIDATES.md`；C3 `experiments/campaign2/curlie_semantic.py`（未提交，运行中）。**本文件不重复实现 C2 基线特征/谓词**：可导入 C2 辅助函数/结果 JSON 时直接委派/接入。
> 交付文件：`src/agentxgb/evaluation.py`（追加 multi-label v2 API；v1 未改）、`experiments/campaign2/curlie_harness.py`、`tests/test_evaluation_multilabel.py`、`tests/test_curlie_harness.py`、`results/campaign2/curlie_harness_dryrun.json`、本文件。

---

## 0. 一页结论

1. **多标签评估已落地**（`agentxgb.evaluation` 追加，`metrics_version: "v2"`）：`macro_f1@逐类阈值`（val 上 max F1，网格 {0.05..0.95}，并列取最小，`thresholds_hash` 记录）、`micro_f1`、`mAP`（sklearn 阶梯 AP 14 类平均）、`macro_auc`（OvR ROC-AUC 平均）、`exact_match`、`hamming_accuracy`、per-class P/R/F1/AP/AUC/support。配对 bootstrap CI / SE_Δ / MDE80=2.8·SE_Δ 支持 **行级（domain）或 group 整簇重采样**、**共享重采样索引**（同批多模型/多指标/per-class F1）、B≥2000（确认 B=5000）、seed 20261220、percentile 95%。**v1 函数零改动**；全量 `pytest` **197 passed**（新增 22 条：multi-label 9 + curlie harness 13）。
2. **Curlie harness 已就绪**（`experiments/campaign2/curlie_harness.py`）：
   - **test 物理隔离**：`load_curlie_split("test")` 永远 `raise TestAccessError`；唯一读取 test 标签的入口是 `read_test_with_gate`（冻结校验 → test sha256 锁校验 → 账本预算检查 → **先追加账本** → 再解析 parquet）。
   - **指纹**：按 annex §1.1 校验 train/val `sha256[:16]` 与 test 全哈希（本机缓存实测一致：`9973792d9b592814` / `0096b4fb4ec36f7a` / `554062ff0661841d…f747a7`）。
   - **账本**：`results/campaign2_test_ledger.jsonl`，dataset=curlie，budget=1，超预算/重复读取 raise；`ledger-status` CLI 可查。**本轮干跑/测试前后真实账本不存在（0 条），test 文件未被打开过**。
   - **freeze 结构/校验**：`results/campaign2/curlie_method_freeze.json`（schema `campaign2.curlie.method_freeze.v1`）含 method hash、candidate component hash、thresholds/hash、最强经典基线 thresholds/hash、thresholds_registry、data_fingerprints、selection_count、branches、signoff 校验；`DRY_RUN*` 签署默认被拒绝用于真实确认读取；`write_method_freeze` 拒绝覆盖已有 freeze。
   - **checkpointed 确认执行器**：`confirmation_execute` 首次走 gate 并把 test 数组/各模型分数/manifest 落盘；崩溃后 resume **不再调用 gate、不再读 test、不追加账本**（合成夹具模拟崩溃单测验证：账本保持 1 条）。
   - **基线族 runner**（annex §4，14 类 OvR，同一阈值政策）：`B_maj / B_char / B_word / B_charword / B_tfidf_xgb / B_struct / B_emb`；`B_emb` 明确标注为近似参考线（char TF-IDF → SVD → LR；**非** sentence-transformers，待冻结预训练编码器替换）。C2 模块可导入时委派 `c2.curlie_baselines.fit_ovr_lr` 与 `structured_frame`（干跑日志实测 backend=`c2.curlie_baselines.fit_ovr_lr`）；C2 的 `curlie_baselines.json` 产出后可用 `load_c2_baseline_report()` 免重拟合接入（干跑时 C2 仍在运行，JSON 尚未出现）。
   - **候选结构接口**：`fit_base_oof_logits`（折内 base OOF）+ `ResidualStage`（`base_margin = logit(base_oof)`，XGB 仅在语义列 ≤60 + ≤12 交互上拟合残差，XGB `base_margin` 语义已实测：base 平移 5 → 最终 logit 平移 5）+ `RuleLayer`（支撑 <30 稀有 tag 只进规则层：单调 logit 偏置/概率 floor 置顶，带 support/precision/lift/接受理由审计）+ `partition_tag_columns`（≥30 进树特征，<30 进规则层）。
   - **门判定**：`judge_p1`（annex §7：CI 下界>0、Δ≥max(0.01, MDE80)、护栏 micro-F1/mAP CI 下界 ≥−0.01、per-class 灾难旗标描述性）、`judge_acceptance`（annex §8.3：Δ>0、CI 下界>−0.005、护栏非劣）。
3. **干跑证据**（仅用真实 train/val 的每类分层小样本，不读 test）：`python -m experiments.campaign2.curlie_harness dry-run` 2.1 s 跑通
   `load(train/val, 指纹校验) → 7 基线 fit → val 阈值 → 评估 → 残差层(12 mock 语义列) → 规则层(mock rare tag) → 配对 ΔCI/MDE80 → gate 判定 → freeze build/validate → JSON → test 门禁自检`；
   结果 `results/campaign2/curlie_harness_dryrun.json`（`test_labels_read: false`, `test_gate.discovery_test_load_raised: true`, real ledger 0→0, real freeze 未创建）。**干跑数字只是管线夹具，不是科学结论**（§6）。

---

## 1. 多标签评估扩展（`agentxgb/evaluation.py`）

### 1.1 API

| 函数 | 作用 |
|---|---|
| `select_thresholds_multilabel(y_true, prob, grid=None) -> np.ndarray` | 逐类在给定（val）数据上最大化 F1；默认网格 `THRESHOLD_GRID = {0.05,0.10,…,0.95}`；**并列取最小阈值**；返回长度 14 向量 |
| `threshold_vector_hash(thresholds) -> str` | 阈值向量规范化（2 位小数逗号串）的 sha256（64 hex）；写入所有结果与 freeze |
| `evaluate_multilabel(y_true, prob, thresholds=None, sample_ids=None, groups=None, y_single=None, labels=None)` | 点估计：`metrics`（6 项）+ per-class `f1/precision/recall/ap/auc/support` + thresholds/hash + n/n_pos_total/n_multi_label_rows；传 `y_single` 额外给 `single_label_argmax_accuracy` / `single_label_exact_match` |
| `single_ci_multilabel(..., metrics=None, B=2000, seed=BOOTSTRAP_SEED, batch_size=64)` | 单模型所有指标 percentile 95% CI + per-class F1 CI |
| `paired_delta_multilabel(y_true, prob_a, prob_b, thresholds_a, thresholds_b, metric="macro_f1", metrics=None, ..., B=2000, seed=BOOTSTRAP_SEED)` | 配对 Δ = M(a)−M(b)：`delta/ci_low/ci_high/se/mde80/p_two_sided`（逐指标 dict）+ `per_class_f1_delta/ci_low/ci_high` + `value_a/value_b` + `thresholds_a_hash/ thresholds_b_hash`；每模型保留自己的阈值向量（val 选定/冻结），bootstrap 中固定阈值 |
| `MULTILABEL_METRICS` / `THRESHOLD_GRID` / `METRICS_VERSION_GENERIC="v2"` | 常量 |

`y_true`/`prob` 形状 `(n, 14)`（0/1 标签矩阵、概率矩阵，有限值）；标签列顺序 = Curlie annex 类目 `0..13`。

### 1.2 指标定义（与 annex §2.2 一致）

| 指标 | 定义 |
|---|---|
| `macro_f1` | 14 类 F1 算术平均；每类按 `prob >= threshold_j` 得二分类混淆，`F1 = 2TP/(2TP+FP+FN)`（分母 0 → 0） |
| `micro_f1` | 全局汇总 `2ΣTP/(2ΣTP+ΣFP+ΣFN)` |
| `mAP` | 14 类 `sklearn.metrics.average_precision_score`（阶梯式）平均；类内无正例/无负例时该类 AP/AUC 为 NaN，均值只对有限类求（`n_valid` 记录） |
| `macro_auc` | 14 类 OvR `roc_auc_score` 平均（同上 NaN 处理） |
| `exact_match` | 行级预测集合 = 标签集合的比例 |
| `hamming_accuracy` | `n×14` 位逐位匹配率 |
| per-class | `P/R/F1/AP/AUC/support`（逐类风险与稀有类讨论，annex §6/§7） |
| 可选 `y_single` | `single_label_argmax_accuracy`（单标签行 argmax 命中率）、`single_label_exact_match` |

- 阈值选择实现在 `select_thresholds_multilabel`：按升序网格枚举，`f1 > best + 1e-12` 才更新 → 并列保持最小阈值；与 C2 的 `select_thresholds` 政策一致（随机 200×14 夹具对拍：阈值向量完全相同，6 个指标的 `evaluate_multilabel` 结果与 C2 `eval_scores` 逐位一致，误差 <1e-9；干跑中同一 val 样本阈值向量为 `[0.05,0.05,0.05,0.1,...]` 级别，见 §6）。
- **不破坏 v1**：`evaluate` / `paired_delta` / `single_ci` / `METRICS_VERSION="v1"` 未改动；v1 单测继续通过（197 passed 含原有 175）。

### 1.3 Bootstrap 实现（精确且支持共享重采样）

- 每次重采样先生成行权重向量 `W`（`n` 维整数重数）：行级 = 对 `n` 行有放回抽 `n` 次后 `bincount`；`groups=` 给定 = 对有放回抽 `G` 组展开到行（与 v1/v2 已有 `_draw_indices` 分布一致）。
- 阈值类指标（macro/micro-F1、exact-match、hamming、per-class P/R/F1）是 `W` 的线性充分统计量：`TP/FP/FN = W @ tp_mat/fp_mat/fn_mat` → 一个 batch 的 `W @ [n,14]` 一次算完；**跨模型、跨指标共享同一 `W`**。
- 排序类指标（`mAP` / `macro_auc`）用**按类预排序 + 权重分组累计**的精确加权算法（并列分数同组；加权 Mann-Whitney AUC 与加权阶梯 AP 与 sklearn 在重复行样本上**逐位等价**，由单测验证）；不做重采样近似、不重新排序。
- 指标聚合：percentile 95% CI（`np.quantile(d, [0.025,0.975])`）、`SE = std(d, ddof=1)`、`MDE80 = 2.8·SE_Δ`、`p_two_sided = 2·min(P(Δ*≤0), P(Δ*≥0))`；`B ≥ 2000` 强制；`seed=20261220`；`n_skipped=0`（多标签 macro-F1 始终有定义）；每指标 `n_valid` 记录有效重采样数。
- **性能**（本机，14 类，batch=16 实测外推）：n=2,000 时 `mAP+macro_auc` 全量 B=5000 ≈ **3.1 s**，仅阈值类指标 ≈ 0.05 s；n=10,000 时排序类 ≈ **15 s**、阈值类 ≈ 0.1 s。全 test n≈81k、B=5000 时排序类约分钟级/模型——确认脚本可用 `metrics=` 收窄非关键比较（如仅 `macro_f1/micro_f1`），候选 vs 基线保留全部 6 指标 + 护栏（`confirmation_execute(comparison_metrics=...)` 已支持）。
- 单测（`tests/test_evaluation_multilabel.py`，9 条）：点估计与 sklearn 逐指标等价（含 ties）；加权 context 与“重复行 + sklearn”逐位等价；阈值网格并列取小；阈值 hash 稳定性；`single_ci` 点/CI/确定性/B 下限；配对 Δ 检测更优模型 + MDE80=2.8·SE；共享重采样与 `metrics` 子集；group 整簇 + `y_single`；输入校验。

---

## 2. Curlie data gate / ledger / freeze（`curlie_harness.py`）

### 2.1 数据加载与指纹

- `load_curlie_split(split, data_dir=None, verify=True)`：仅允许 `train` / `validation`；`split == "test"` **无条件** `raise TestAccessError`（在查文件之前）。读取 parquet 的 `domain, labels`，按 annex §1.1 归一化（`strip().lower()`；去前导 `www.`），构建 `(n,14) int8` 矩阵 + `y_single=labels[0]`。
- `load_curlie_discovery(...)` 返回 train/validation；`verify=True` 校验 `EXPECTED_SHA256_PREFIX16`（annex §1.1 常量）。本机缓存 `.cache/campaign2/curlie/{train,validation,test}.parquet` 实测 SHA 与 annex 一致。
- `sample_curlie_split(split, n_per_class, seed)`：确定性按类取正例分层小样本（只供干跑/测试；干跑用 40/25 per class → 560/350 行）。

### 2.2 账本（`results/campaign2_test_ledger.jsonl`）

- `read_ledger` / `ledger_count(dataset="curlie")` / `append_ledger_entry`（append + flush + fsync）/ CLI `ledger-status`。
- `read_test_with_gate(freeze_path, ..., ledger_path=LEDGER_PATH, budget=1, ...)` 的**固定顺序**（annex §9）：
  1. `validate_method_freeze`（结构 + 内部 hash + 签署校验）；
  2. 计算 test 文件 sha256 并与 freeze 中 `data_fingerprints.test.sha256`（以及默认 annex 锁定全哈希）比对；
  3. 检查已有 curlie 账本条数 `< budget`（否则 `TestAccessError`）；
  4. **先**追加一条 `test_read` 账本（schema / timestamp / dataset / read_index / budget / method_hash / candidate_hash / candidate_thresholds_hash / baseline_id / freeze_hash / test_sha256 / evaluator / harness_version）；
  5. 才 `pd.read_parquet(test)` 并解析标签。
- 单测验证：篡改 test 文件 → `FingerprintError` 且账本仍 0 条（哈希先于账本）；首次合法读取账本 1 条；第二次读取 `TestAccessError` 且仍 1 条。

### 2.3 Method freeze schema / 校验（`results/campaign2/curlie_method_freeze.json`）

- 顶层字段：`schema`（`campaign2.curlie.method_freeze.v1`）、`dataset="curlie"`、`created_utc`、`method`、`method_hash`、`candidate`、`strongest_classic_baseline`、`controls`、`reference_line_B_emb`、`thresholds_registry`、`selection_count`、`branches`、`data_fingerprints`、`signoff`。
- `method`（annex §5：方法版本哈希不含数据集-specific 标签清单）：`default_method_spec()` 含 architecture/growth_engine/feature_interface（base_margin、semantic_max_cols=60、rare_tag_support_lt=30、residual_xgb 默认）/budget/threshold_policy/model_head/seeds；`method_hash = sha256(canonical_json(method))`。
- `candidate`：`name`、`thresholds`（14）、`thresholds_hash`、`component_hash = sha256_canonical(candidate 去掉 component_hash)`；可选 `semantic_tags_hash` / `residual_stage_hash` / `rule_layer_hash` / `seed_set` 均进入 component hash。
- `strongest_classic_baseline`：`id`（或 name）、`thresholds`、`thresholds_hash`、`selection_metric` 等。
- `data_fingerprints`：train/validation `sha256_prefix16` + `sha256`；test 全 `sha256`（annex 锁定 `554062ff0661841d8a5170d1fb4cf512d289e2b634a9eace76e760899ff747a7`）；默认校验 train/val prefix 常量与 test 全哈希。
- `signoff`：`signed_by` + `signed_at_utc` 必填；`signed_by` 以 `DRY_RUN` 开头时只有 `allow_dry_run_signoff=True`（干跑/测试）才接受，真实确认默认拒绝。
- `write_method_freeze(path, freeze, allow_overwrite=False)`：默认拒绝覆盖；原子写 tmp+replace。`validate_method_freeze` 返回摘要（method/candidate/base hashes、freeze_hash、signoff）。CLI：`validate-freeze --freeze <path>`。
- 单测验证：合法 freeze ok；dry-run 签署在真实模式下拒绝；expected test sha 不符拒绝；篡改 method/candidate thresholds/candidate payload/signoff 均拒绝；拒绝覆盖文件。

### 2.4 Checkpointed confirmation executor

`confirmation_execute(freeze_path, model_scorers, *, out_path, checkpoint_dir, ledger_path, test_path/data_dir, ...)`：
- **首次运行**：校验 freeze → `read_test_with_gate`（读 test 1 次并追加账本）→ 将 `test_y.npy` / `test_y_single.npy` / `test_domains.npy` / `manifest.json`（含 freeze_hash、method_hash、test_sha256、ledger_entry）原子落盘 → 逐模型计算分数并保存 `prob_<model>.npy` + `model_<model>.json`（含冻结阈值 + point + 可选 CI）→ 计算配对比较（`reference` 指定）→ 写 `out_path` JSON。
- **resume**：若 manifest 存在，校验 freeze_hash/method_hash/test_sha 一致后直接从 checkpoint 加载 test 数组与各模型分数；不再调用 `read_test_with_gate`、不再追加账本；已完成模型不再调用 scorer；冻结阈值必须来自 freeze（`thresholds_registry` / candidate / base / B_emb），缺失 → `FreezeError`（**绝不在 test 上重选阈值**）。
- 单测（`test_confirmation_checkpoint_resume_does_not_reread_test`）：模拟第一个模型完成后崩溃 → 账本 1 条；resume 时给已完成模型传“被调用即 AssertionError”的 scorer → 不调用、补齐第二模型、完成配对比较、账本仍 1 条；换 freeze 后 resume → `FreezeError`。

---

## 3. 基线族 runner（annex §4）

`fit_baseline_predict(model_id, train_domains, y_train, eval_domains, config, options, cache, seed, c2)` + `run_baseline_family(train, val, model_ids, config, ...)`。所有模型输出 `(n_val, 14)` 概率，同类阈值政策（val 上 `select_thresholds_multilabel`）与同一评估器；模型超参小网格在 val 上按 macro-F1@val-tuned 阈值选择；每模型记录 `thresholds`/`thresholds_hash`/`point`/`grid_results`/`selected_options`/`meta`；返回 `strongest_classic_baseline`（经典族中 val macro-F1 最高；并列按 `SIMPLICITY_ORDER = B_maj < B_struct < B_char < B_word < B_charword < B_tfidf_xgb` 取更简）。

| ID | 实现（harness） | 默认（full config） | 备注 / 委派 |
|---|---|---|---|
| `B_maj` | 训练集每类先验概率 tile | 无 | 与阈值政策一起评估 |
| `B_char` | char_wb TF-IDF (2–5, ≤50k, min_df=3, sublinear) + OvR LR | C ∈ {0.1,1,10}；LR liblinear max_iter=300（sklearn 1.10 用 `alpha=1/C`） | LR 委派 `c2.curlie_baselines.fit_ovr_lr`（若可导入且各折类齐全），否则 fallback 逐类 OvR（退化类用先验） |
| `B_word` | word TF-IDF (1–2, token `[a-z0-9]+`, ≤50k, min_df=3) + OvR LR | 同上 | 同上 |
| `B_charword` | char+word hstack + OvR LR | 同上 | 同上 |
| `B_tfidf_xgb` | char_wb TF-IDF top-20k（train 内词频选）+ XGB OvR（14 独立二分类，hist，稀疏输入） | depth ∈ {4,6} × lr ∈ {0.05,0.1} × n_est=200 | XGB 包装为 harness 实现（需要 lr/depth 网格；C2 的 `fit_xgb_multilabel` 固定 lr=0.1） |
| `B_struct` | 结构域名特征（长度/点数/TLD top-60 one-hot/数字/连字符/数字比/元音比/段长/token 统计/xn--/TLD 频次 + 26 base）+ XGB OvR | 同 XGB 网格 | 特征完全委派 `c2.curlie_baselines.structured_frame`（若可导入）；无 C2 模块时用紧凑 fallback（单测覆盖 fallback） |
| `B_emb` | **近似参考线**：char_wb TF-IDF (2–5, ≤20k) → `TruncatedSVD(128, seed=42)` → `StandardScaler` → OvR LR | C ∈ {0.1,1,10}；SVD k=128 | `meta.emb.approx=True`，明确声明**不是**预训练编码器；sentence-transformers 未安装，待冻结预训练 encoder 替换（annex §4 要求模型名/版本哈希冻结） |

- **C2 协作**：`_try_c2_module()` 惰性导入 `experiments.campaign2.curlie_baselines`，检查 `structured_frame / fit_ovr_lr / fit_xgb_multilabel` 存在才使用；否则 fallback。`load_c2_baseline_report(path=results/campaign2/curlie_baselines.json)` 把 C2 已产报告映射到 annex ID（`B_char_lr→B_char`、`B_word_lr→B_word`、`B_charword_lr→B_charword`、`B_tfidf_svd128_xgb→B_tfidf_xgb`（记录 `source_name` 差异）、`B_struct_xgb→B_struct`、`B_maj`，另保留 `B_char_sgd`），附 thresholds hash；**不重拟合**。（干跑时该 JSON 尚未出现：`c2_baseline_report_present=false`；C2 仍在运行。若 C2 的 `B_tfidf_svd128_xgb` 与 annex 的 TF-IDF top-20k+XGB 定义不同，报告须披露映射差异，由 C1/C2 裁决最强基线身份。）
- **C2 代码未被修改/重复**：结构化特征与 OvR LR 直接调用 C2 函数；`curlie_baselines.py` 仍为 C2 未提交文件，不在本 commit。
- **full config vs dry-run config**：`BASELINE_CONFIG_FULL` 见 §3 表；`BASELINE_CONFIG_DRYRUN` 缩小到 `char/word max_features=4000, min_df=2, C_grid=[1], xgb 15 树×14 类, SVD=16, n_jobs=4`，仅用于小样本干跑。

---

## 4. 候选结构接口（残差层 + 规则层）

### 4.1 残差阶段（`ResidualStage` + `fit_base_oof_logits`）

```python
base_oof_logits, folds = fit_base_oof_logits(
    train_domains, train_y, base_fit_predict, n_splits=2, seed=42)
# base_fit_predict(train_domains, y_train, eval_domains) -> (n_eval, 14) prob
# 返回 logit(base_oof) (n,14)（clip eps=1e-6），折内拟合，禁止用全量 base 预测 train 当 base_margin

stage = ResidualStage({"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05,
                       "interaction_pairs": [["tag_a", "tag_b"]],
                       "monotone_constraints": {"tag_a": 1}})
stage.fit(semantic_train_df, y_train, base_oof_logits)        # 语义列 ≤60；+交互 ≤12
val_prob = stage.predict_proba(semantic_val_df, base_val_logits)  # base_val = logit(base 全 train → val)
logits, prob = stage.predict_components(semantic_val_df, base_val_logits)
```

- **硬预算**：`max_semantic_cols ≤ 60`（构造 `>60` 或语义 DataFrame 列数超限 → `BudgetError`）；交互列 ≤12；总列 ≤72；不含任何 base 特征拼接（只 `base_margin`）。
- **实现**：对每个类 j 拟合 `XGBClassifier(..., eval_metric="logloss")`，`fit(X, y_j, base_margin=base_oof_logits[:,j])`；预测 `predict(output_margin=True, base_margin=base_logits[:,j])` → 最终 logit = base + 残差树输出（XGB 3.4.1 实测 `predict_proba(..., base_margin=b) == expit(base + tree_margin)`；单测断言 base 平移 5 → 最终 logit 精确平移 5，证明 base_margin 真被使用）。
- `monotone_constraints` 可按语义列名传 `{-1,0,+1}`（方向已知标签）；`audit()` 记录 config/hash、semantic_cols、feature_names、budgets、base_margin 说明、semantic_only=True。
- `fit_base_oof_logits`：优先按 `y.argmax`（primary label）分层，类计数不足则退化为 `KFold(shuffle, seed)`；返回 OOF logits + fold meta；每折预测形状/有限性校验。

### 4.2 规则层（`RuleLayer` / `RuleSpec` / `partition_tag_columns`）

```python
tree_cols, rare_cols, supports = partition_tag_columns(tags_train, max_support_exclusive=30)
# ≥30 进语义树特征（≤60 预算）；<30 只进规则层，不进 ResidualStage

rl = RuleLayer([
    RuleSpec("kids_domains", class_index=6, hit_col="tag_kids", direction=1,
             mode="bias", min_support=1, max_support_exclusive=30,
             min_precision=0.8, min_lift=2.0),
    RuleSpec("rare_floor", class_index=7, hit_col="tag_news", mode="floor",
             floor_prob=0.9, max_support_exclusive=30, min_precision=0.9),
])
audit = rl.fit(y_train, tags_train)      # 审计每条：support/positives/precision/base_rate/lift/rare/accepted/reason_codes/effective_delta
final_logits = rl.apply(base_plus_residual_logits, tags_eval)  # bias：logit += Δ；floor：logit = max(logit, logit(floor_prob))
final_prob = logit_to_prob(final_logits)
```

- 只有 `support < max_support_exclusive(default 30)` 且 `precision ≥ min_precision` 且 `lift ≥ min_lift` 且 `support ≥ min_support` 才 `accepted`；`reason_codes` 明确拒绝原因（`not_rare_support_ge_30` / `low_precision` / `low_lift` / `below_min_support`）。
- `mode="bias"`：默认自动 Δ = `direction · [logit(precision) − logit(base_rate)]`（可显式覆盖）；`mode="floor"`：概率 floor（置顶）。
- `audit` 含 `rule_layer_hash`（rule_id/class/hit_col/mode/effective_delta/floor_prob/accepted 的 canonical sha256）；规则层与树特征分开评估/审计。
- 单测：accepted 稀有精确规则；common（support≥30）拒绝；低精度拒绝；floor 生效；缺失列报错；`partition_tag_columns` 路由。

---

## 5. 门判定与 freeze 辅助

- `judge_p1(delta, ci_low, mde80, primary="macro_f1", min_effect=0.01, guardrail_metrics=("micro_f1","mAP"), guardrail_floor=-0.01, per_class_delta=None, per_class_disaster=-0.05)`：`passed = ci_low>0 AND delta≥max(0.01, mde80) AND 各护栏 ci_low≥−0.01`；输出 `checks` 逐项布尔 + `per_class_disaster_flags`（<−0.05，描述性不计入门）；NaN/缺值一律 False。`judge_p1_from_paired(paired)` 直接吃 `paired_delta_multilabel` 结果。
- `judge_acceptance(delta, ci_low, primary="macro_f1", ci_floor=-0.005, guardrail_metrics=("micro_f1","mAP"), guardrail_floor=-0.01, per_class_delta=None)`：发现期接受门（annex §8.3）：`delta>0 AND ci_low>−0.005 AND 护栏 ci_low≥−0.01`。
- `SelectionCounter`：counts（feature_sets_compared / configs_compared / architecture_versions / candidate_rounds / baseline_models_fit / baseline_configs_fit / residual_configs_fit / rule_specs_evaluated）+ events，写入 freeze 的 `selection_count` 与干跑 JSON（winner's curse 透明）。
- `compute_method_hash` / `compute_component_hash` / `build_method_freeze` 见 §2.3。

---

## 6. 干跑证据（train/val 小样本；**不是科学结果**）

命令：

```bash
uv run python -m experiments.campaign2.curlie_harness dry-run \
    --n-train-per-class 40 --n-val-per-class 25 --bootstrap 2000
# -> results/campaign2/curlie_harness_dryrun.json（82 KB）
```

- **样本**：真实 Curlie `train`/`validation`（指纹已校验）按每类正例分层抽样：train **560** 行（从 566,826）、val **350** 行（从 161,950）；**未打开 `test.parquet`**；`test_labels_read=false`。
- **基线族（val sample，quick config，阈值在 val sample 上选）**：

| 模型 | macro-F1 | micro-F1 | mAP | macro-AUC | 备注 |
|---|---:|---:|---:|---:|---|
| B_maj | 0.1432 | 0.1432 | 0.0771 | 0.5000 | 先验 |
| B_char | 0.1882 | 0.1588 | 0.1852 | 0.5975 | LR backend=`c2.curlie_baselines.fit_ovr_lr` |
| B_word | 0.1809 | 0.1596 | 0.1217 | 0.5609 | 同上 |
| B_charword | **0.2022** | 0.1730 | 0.1595 | 0.5906 | 同上；干跑最强经典 |
| B_tfidf_xgb | 0.1739 | 0.1631 | 0.1147 | 0.5801 | char TF-IDF top-3k + XGB 15 树 |
| B_struct | 0.1649 | 0.1563 | 0.1089 | 0.5583 | C2 `structured_frame` + XGB 15 树 |
| B_emb (approx) | 0.1779 | 0.1659 | 0.1369 | 0.5703 | SVD16 → LR（近似参考线） |

- **候选接口演示**：base=`B_word`（上述 quick 配置），其 train 内层 2 折 OOF → `logit(base_oof)`；`ResidualStage` 在 12 个 mock 关键词语义列（`mock_kw_*`，label-free）+ 15 树残差上拟合 → val `macro_f1=0.1862`；配对 vs base：**Δmacro-F1=+0.00529 [0.00219, 0.00829]，SE=0.00154，MDE80=0.00431**（B=2000）。`judge_p1` → **False**（Δ<0.01）；`judge_acceptance` → **True**（Δ>0 且 CI 下界>−0.005）——演示两个门不同判据。
- **规则层演示**：fixture mock rare tag（train 侧 support=**7**、precision=**1.0**、lift=13.66 → accepted，自动 Δ=+16.35；val 侧为 domain-hash bucket，随机稀有）；`RuleLayer.apply` 后 `macro_f1` 下降 Δ=−0.01077（mock tag 与 val 标签无关，预期负向；说明审计 + floor/bias 生效且门会拒绝）；`partition_tag_columns` 路由正确。
- **gate 演示**：最强经典 `B_charword` vs `B_maj`：Δmacro-F1=+0.05902 [0.02722, 0.08831]，MDE80=0.0437；`judge_p1` checks 全过（**仅演示管线**）。
- **freeze 演示**：在 `.cache/campaign2/curlie_dryrun/curlie_method_freeze.json` 生成并校验（**不是** `results/campaign2/curlie_method_freeze.json`）：
  `method_hash f80e21b65df86168…`，`candidate_component_hash a313c3b685cd7f58…`，`candidate_thresholds_hash d420c9af70bfa8d7…`，baseline=B_charword，`freeze_hash 6793b43f38c71e96…`，test sha256 锁定 annex 全哈希；`signed_by=DRY_RUN_FIXTURE`（仅 `allow_dry_run_signoff=True` 接受）。真实 freeze 文件不存在。
- **红线自检**：`load_curlie_split("test")` 抛 `TestAccessError` → `discovery_test_load_raised=true`；真实账本 `results/campaign2_test_ledger.jsonl` 干跑前后均不存在（entries 0→0）；`results/campaign2/curlie_method_freeze.json` 未创建。运行 2.1 s。
- **测试**：`uv run pytest tests/test_evaluation_multilabel.py tests/test_curlie_harness.py -q` → **22 passed**；全量 `uv run pytest -p no:warnings` → **197 passed**（含原 v1/generic/harness 测试，无回归）。
- **C2/C3 状态**：干跑时 `results/campaign2/curlie_baselines.json` 尚未产出（`c2_baseline_report_present=false`），C2 模块已可导入（LR 委派生效）；C3 的 `curlie_semantic.py` 尚未产出 `CURLIE_SEMANTIC_V1.md`，因此残差演示使用 mock 语义列（非 C3 谓词）。

---

## 7. 与 C2/C3 的接缝与限制 / 下一步

### 7.1 C2（Data / Baseline）
- **接入 C2 输出**：`load_c2_baseline_report()` 已支持映射；若 C2 产出 `results/campaign2/curlie_baselines.json`，可直接带入 freeze 的 `strongest_classic_baseline` 与各模型结果（记录 `source_name`；不重拟合）。
- **全量基线拟合**：本轮只在 560/350 样本上用 quick 配置跑通 runner；全量（train 566,826 → val 161,950）由 C2 脚本负责/正在运行；若需 harness 复跑，用 `BASELINE_CONFIG_FULL`（C 网格 × 3、XGB depth{4,6}×lr{0.05,0.1}、n_est=200），时间/内存需预留。**C2 的 `B_tfidf_svd128_xgb` 与 annex `B_tfidf_xgb`（TF-IDF top-20k + XGB）定义不同**，若采用 C2 结果必须披露映射；最强经典基线身份以 annex §4 与 C1 裁决为准。
- **B_emb**：当前是 `char TF-IDF → SVD128 → LR` 的近似参考线，必须明确标注“非预训练 encoder”；若要用真正的 frozen sentence embedding，按 annex 固定模型名/版本哈希并安装可选依赖（未 `uv add`）。

### 7.2 C3（Semantic）
- 约定接缝：C3 产出（或 harness 适配）`semantic_train` / `semantic_val` 为 `n × k` 数值 DataFrame（k ≤ 60 树特征预算）；列名带 tag id + provenance；命中/权重 0/1 或计数；**稀有 tag 先经 `partition_tag_columns(tags_train, 30)` 分流**：`tree_cols` 进 `ResidualStage`，`rare_cols` 进 `RuleLayer` specs（含方向/精度阈值/floor 或 bias）。
- 候选评估流程（待 C3 标签与 C2 最强基线就绪后）：
  1. 选定 base（最强经典，冻结其阈值）；`fit_base_oof_logits(train)`（内层 2 折）与 base→val 概率；
  2. `ResidualStage.fit(semantic_train[tree_cols], y_train, base_oof_logits)` → val prob；
  3. val 上选候选阈值 → `evaluate_multilabel` + `paired_delta_multilabel` vs base（共享重采样）→ `judge_p1`/`judge_acceptance`；
  4. 三对照（placebo / 同支撑随机 / 同预算词法）由 C3 评估器提供；规则层单独 ablation（with/without rule layer）。
- C3 的 `curlie_semantic.py`（未提交）与本 harness 尚无硬依赖；若其输出 `taxonomy.json`/tag matrix 结构不同，需写一个 ~30 行 adapter（不在本轮范围）。

### 7.3 确认里程碑（尚未执行）
- **真实 freeze 未创建、真实账本未追加、test 未读取**。确认时：C1/C2/C3 完成候选 + 选择计数 + A5 签署 → `build_method_freeze(..., signoff=真实签署)` 写 `results/campaign2/curlie_method_freeze.json` → 间隔 ≥60 分钟 → 调用 `confirmation_execute`（模型 scorers 封装冻结 base/candidate/B_emb/对照，`reference=最强经典`，B=5000，`thresholds_registry` 覆盖全部同批模型）→ P1–P4 机械裁决。
- 性能：B=5000 × n≈81k 排序类指标较重（§1.3）；确认脚本对候选 vs base 保留全 6 指标+护栏，其余模型可先以 `metrics=["macro_f1","micro_f1"]` 或 point + 主指标 CI；所有 checkpoint 分数落盘（`.cache/...`），resume 不重读 test。
- 尚未实现/待做：C2 baseline 全量 JSON 的正式接入与 freeze 生成；C3 真语义块的 adapter 与候选 scorer 工厂；三种机制对照的统一封装（C3 侧）；多标签 nested CV 机器（U6）仍为 C3/C1 侧/下一轮；`B_emb` 真 encoder；确认脚本 dry-run 的完整清单打勾（本 harness 仅提供基础组件与合成夹具测试）。

### 7.4 红线
- 本 commit 未修改 `docs/campaign2/annex_curlie.md`、`PROTOCOL_V3_draft.md` 或 C2/C3 文件；未读取 test 标签；未写真实账本/真实 freeze；未 push。

---

## 8. 复现命令与产出

```bash
# 多标签评估 + harness 测试（22 passed）
uv run pytest tests/test_evaluation_multilabel.py tests/test_curlie_harness.py -q

# 全量测试（197 passed）
uv run pytest -p no:warnings -q

# Curlie 干跑（train/val 小样本；不读 test；~3 s）
uv run python -m experiments.campaign2.curlie_harness dry-run \
    --n-train-per-class 40 --n-val-per-class 25 --bootstrap 2000

# 查看账本 / 校验 freeze（真实确认前使用）
uv run python -m experiments.campaign2.curlie_harness ledger-status
uv run python -m experiments.campaign2.curlie_harness validate-freeze \
    --freeze results/campaign2/curlie_method_freeze.json
```

| 文件 | 内容 |
|---|---|
| `src/agentxgb/evaluation.py` | v1 冻结 + generic v2 single-label（R1）+ **新增 multi-label v2 API** |
| `experiments/campaign2/curlie_harness.py` | Curlie data gate/ledger/freeze/checkpoint、基线族、残差层、规则层、门、干跑、CLI |
| `tests/test_evaluation_multilabel.py` | 多标签指标/阈值/加权 bootstrap 等价/分组/错误（9 条） |
| `tests/test_curlie_harness.py` | 指纹/test gate/账本/freeze 篡改/残差/规则/门/基线/C2 适配/checkpoint resume/干跑（13 条） |
| `results/campaign2/curlie_harness_dryrun.json` | 干跑全量结果（fixture；`test_labels_read=false`） |
| `docs/campaign2/CURLIE_HARNESS.md` | 本文件 |
