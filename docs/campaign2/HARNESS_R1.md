# HARNESS_R1 — Phase 2 Round 1：通用 baseline harness + 候选数据可得性

> 作者：C4（Modeling/Harness）· 2026-12-20 · 分支 `Hizkai/agent-xgb` · 未 push
> 对齐：`PROTOCOL_V3_draft.md` §3.2（基线族）/ §3.4（指标与统计）/ §6（harness 要求）；`ARCHITECTURE_V2.md` §5.2（与 C4 的接口）
> 交错：C2 `docs/campaign2/DATA_CANDIDATES.md`、C1 `annex_*.md`（本文件不重复其数据审计，只做互补的可得性核实）
> 交付：`experiments/campaign2/harness.py`、`src/agentxgb/evaluation.py`（仅追加 generic v2 API；v1 函数未改）、`tests/test_evaluation_generic.py`、`tests/test_campaign2_harness.py`、`results/campaign2/harness_r1_*.json`

---

## 0. 一页结论

1. **通用 harness 已可用**：`uv run python -m experiments.campaign2.harness --dataset <name> --model <baseline>` 可在任意「text/url/host/tokens + 数值特征 + label」DataFrame 上跑 **fold-local** 基线族（`majority` / `num_lr` / `num_xgb` / `tfidf_lr` / `tfidf_xgb` / `strong` / 可选 `emb_lr`），支持 **stratified / group / time** split、**可配置主指标（AUC / AP / accuracy / F1 / macro-F1）**、**配对 bootstrap CI + MDE80**、**group-cluster bootstrap**。玩具/公开小数据实测 3 组全绿（§4）：`toy_digits`（10 类表格）、`toy_synthetic`（text+url+host+数值+embedding+group+time 夹具）、UCI SMS Spam（真实文本，5,574 行）。
2. **统计层扩展已完成**：在 `agentxgb/evaluation.py` **追加** `evaluate_generic` / `single_ci_generic` / `paired_delta_generic`（`metrics_version: "v2"`，多分类/F1/可配置主指标）；**v1 函数（`evaluate` / `paired_delta` / `single_ci`）零改动**，二进制 AUC 的 generic 配对 Δ 与 v1 逐位一致由单测锁定（`tests/test_evaluation_generic.py`）。全量 `pytest` 通过（新测试 22 条）。
3. **未新增重依赖**：`scikit-learn 1.10.0` / `xgboost 3.4.1` 环境已有；`datasets` / `sentence-transformers` 未安装（`emb_lr` 默认用预计算 `embedding` / `emb_*` 列；`--emb-model` 只是可选钩子）。
4. **数据可得性（insider threat 侧）一句话建议**：**CERT r5.2 / r6.2 原始多模态不值得作为 Phase 2 主候选**——总量 40 GB / 22 GB 级、官方 KiltHub 直连在本环境 403/202 且许可声明冲突（DataCite 标 CC BY 4.0，但数据文件带 ExactData EULA 限制再分发）、合成数据 + 用户级场景标签（Phase 1 已实证跨窗持续/实体重叠风险）、语义字段（http URL、email content）与标签语义（行为场景）并不同构。若必须保留 insider-threat 叙事，只建议作为低优先级外部对照（LANL / SPEDIA / r5.2 派生特征），不占用主赛道（§5）。
5. **非 insider-threat 文本/URL 候选（与 C2 互通）**：C2 已选定的 Top-3（Curlie / IAB News / Civil Comments）不在本文重复；本文补充核实了 3 个可直取候选（§6）：**UCI SMS Spam**（实测 AUC 0.9923 → 饱和，只作 harness smoke test/负对照）、**UCI PhiUSIIL Phishing URL**（C2 URL-only 探针 AUC 0.9989 → 饱和，只作 URL 强基线/负对照）、**20 Newsgroups**（18,846 篇 / 20 类，公共可直取，值得做 D4 探针的文本候选；尚未探测）。

---

## 1. Harness 用法

### 1.1 CLI（快速入口）

```bash
# 玩具表格（10 类，macro-F1）
uv run python -m experiments.campaign2.harness --dataset toy_digits \
    --model majority,num_lr --metric macro_f1 --n-splits 5 \
    --out results/campaign2/harness_r1_toy_digits.json

# 真实公开文本（UCI SMS Spam：自动下载 203 KB zip 到 .cache/campaign2，gitignored）
uv run python -m experiments.campaign2.harness --dataset sms_spam \
    --model majority,tfidf_lr,strong --metric roc_auc --n-splits 5 \
    --out results/campaign2/harness_r1_toy_sms_spam.json

# 任意本地表（csv / tsv / parquet / jsonl）：列名用参数指定，其余自动推断
uv run python -m experiments.campaign2.harness --dataset data/my_task.parquet \
    --label-col label --text-cols text,url,host --num-cols n_events,amount \
    --group-col user_id --time-col ts --split group --resample group \
    --model all --metric roc_auc

# 模型名支持协议 ID 别名：B_maj / B_num / B_tfidf / B_bow_xgb / B_strong / B_emb
uv run python -m experiments.campaign2.harness --dataset toy_synthetic \
    --model B_maj,B_tfidf --split time --time-col time --metric accuracy
```

关键选项：`--split {stratified,group,time}`、`--n-splits`、`--seed`（默认 42）、`--metric {auto,roc_auc,average_precision,accuracy,f1,macro_f1}`、`--bootstrap`（≥2000，默认 2000）、`--bootstrap-seed`（默认 20261220）、`--resample {auto,row,group}`（有 `group_col` 时 `auto`=group）、`--reference <model>`（默认 `strong` > `majority` > 首个；`none` 跳过比较）、`--char`（给 `tfidf_lr`/`tfidf_xgb` 打开 char n-gram，`strong` 恒开）、`--C`、`--min-df`、`--limit`（前 N 行快速探针）、`--per-fold`、`--out <json>`、`--json`。

### 1.2 Python API

```python
from experiments.campaign2 import harness as H

ds = H.make_dataset(
    "my_task", df,                  # pandas.DataFrame：text/url/features + label
    label_col="label",
    text_cols=["text", "url", "host"],   # None -> 自动推断
    num_cols=["amount", "hour"],         # None -> 自动推断
    group_col="user_id", time_col="ts", id_col="id",
)
# 或：ds = H.load_dataset("sms_spam") / H.load_dataset("path/to/file.parquet")
#     ds = H.load_dataset("<registry-name>")  # 读 results/campaign2/datasets.json

res = H.run_cv(
    ds, ["majority", "num_lr", "tfidf_lr", "strong"],
    split="stratified", n_splits=5, seed=42,
    metric="auto",                    # binary -> roc_auc；multiclass -> macro_f1
    bootstrap_B=2000, bootstrap_seed=20261220,
    reference="strong", per_fold=False,
)
print(H.format_summary(res))
```

### 1.3 数据约定 / 注册表

- `Dataset` = pandas DataFrame + 列名规范：label 列（默认 `label`，需 ≥2 类、无 NaN）；文本类列（`text/url/host/tokens/token/title/description/subject/body/content/domain/path` 或对象/字符串列）自动进 `text_cols`；数值列（排除 label/group/time/id/embedding）自动进 `num_cols`；embedding 支持单列 `embedding`（每行 1-D 数组）或数值列 `emb_*`；`group_col` / `time_col` / `id_col` 可选。
- **注册表** `results/campaign2/datasets.json`（若存在）：`{name: {path, label_col, text_cols, num_cols, group_col, time_col, id_col, emb_cols, limit, builtin}}`，`path` 相对仓库根；`builtin` 可指向 `toy_digits` / `toy_synthetic` / `toy_sms_spam`。本轮未创建注册表文件（留给 C2/R0 数据冻结时写）。
- 内置 toy：`toy_digits`（sklearn digits，1,797×64，10 类）；`toy_synthetic`（480 行，text/url/host + 3 数值 + 4 维 embedding + group + time，确定性生成，用于测试全部基线与 split）；`toy_sms_spam`（UCI 228，5,574 行 / 747 spam，首次运行下载 203 KB 到 `.cache/campaign2/sms_spam/`）。
- **多标签/多任务**（C2 的 Curlie 2% 多标签、Civil Comments 8 标签）当前 harness 只接受单标签列；需按主任务展开成 binary / 或按 `label` 选单标签子集（如 Curlie 98.2% 单标签）后用本 harness；多标签评估器列为下一轮扩展（§8）。

---

## 2. 基线定义与默认超参（预注册起点）

| 协议 ID | harness 名 | 特征 | 模型与默认超参 | 角色 |
|---|---|---|---|---|
| B_maj | `majority` | 无 | 训练折类先验（`bincount/n`）；所有样本同一向量 | 下限（AUC≈0.5；因折内先验略有差异，实测 0.4991） |
| B_num | `num_lr` | `num_cols` | `SimpleImputer(median)` → `StandardScaler` → `LogisticRegression`（C=1.0，max_iter=2000，seed=42） | 经典 |
| B_num_xgb | `num_xgb` | `num_cols` | `XGBClassifier`（冻结默认，见下） | 经典 |
| B_tfidf | `tfidf_lr` | `text_cols` 拼接 | word TF-IDF (1,2), sublinear_tf, min_df=1, max_features=50k, token_pattern `(?u)\b\w\w+\b` → LR（C=1.0）；`--char` 可叠 char_wb (3,5) 50k | 经典 |
| B_bow_xgb | `tfidf_xgb` | `text_cols` 拼接 | word TF-IDF (1,2), max_features=30k → XGB（冻结默认）；`--char` 可叠 char_wb | 经典 |
| B_strong | `strong` | `text_cols` 拼接 | word TF-IDF (1,2) 50k **+** char_wb (3,5) 50k → XGB（冻结默认） | 强基线（主对照候选） |
| B_emb | `emb_lr` | 冻结 embedding | 预计算 `embedding` / `emb_*` 列（或 `--emb-model` + 可选 `sentence-transformers`）→ median-impute + scale → LR（C=1.0） | 参考线（强制披露；需单独安装可选依赖） |

- **XGB 冻结默认**（与 `agentxgb.baselines.XGB_PARAMS` 一致，来自 docs/metrics.md v1）：`n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, tree_method="hist", n_jobs=8`；`random_state=seed`；`eval_metric` binary=`logloss` / multiclass=`mlogloss`。可在 `model_params` 中覆盖 `_XGB_OVERRIDABLE` 的键（测试用 `n_estimators=10` 加速）。**正式轮次必须先按 annex 冻结网格/超参，不得在 test 上选。**
- **sklearn 1.10 兼容**：`LogisticRegression` 在 1.10 把 `C` 改为 `alpha`（`alpha=1/C` 等价）；`_make_logreg` 自动检测参数名，两边行为一致，且不再触发 FutureWarning。
- **fold-local 纪律**：TF-IDF 词表/IDF、imputer、scaler、LR/XGB、`majority` 先验全部只在训练折 `fit`；验证折只做 `transform/predict`。预计算 embedding 是固定编码器输出（非标签拟合），若用 `--emb-model` 亦然（一次性编码全量文本，不涉及标签）。
- 超参是**默认起点**：协议 §3.2 要求各数据集 annex 固定网格与种子；harness 的参数可覆盖，但冻结后的方法版本哈希不包含随机搜索。

---

## 3. Split、种子与统计约定

### 3.1 Split

| `--split` | 实现 | 要求 | 说明 |
|---|---|---|---|
| `stratified`（默认） | `StratifiedKFold(n_splits, shuffle=True, random_state=seed)` | 每类 ≥ n_splits | 随机分层；覆盖全部行 |
| `group` | `StratifiedGroupKFold(..., shuffle=True, random_state=seed)`，失败回退 `GroupKFold` | 必须有 `group_col`；唯一组数 ≥ n_splits | 折间实体**严格不相交**（单测验证） |
| `time` | `TimeSeriesSplit(n_splits)`，按时间升序（`mergesort` 稳定排序） | 必须有 `time_col`；无 NaN | 训练只用更早时间；**初始 warm-up 块无 OOF**，被排除出评估；`n_eval = n - floor(n/(k+1))` |

- 种子约定：**fold seed = model seed = 42**（`agentxgb.SEED`）；**bootstrap seed = 20261220**（`agentxgb.BOOTSTRAP_SEED`）；bootstrap `B ≥ 2000`（默认 2000；确认阶段 5000 由协议规定，harness 支持传入）。
- **pristine test 不在本 harness 内**：这里只做发现池 CV。锁定确认集/账本/门禁按 PROTOCOL_V3 §6 在后续 R0 机器实现；不要把 harness 指向已锁 test。

### 3.2 评估（`agentxgb.evaluation` generic v2）

- **v1 冻结**：`evaluate` / `paired_delta` / `single_ci` 未改一行；`METRICS_VERSION="v1"` 保留。
- **新增 generic API**（返回 `metrics_version: "v2"`，与 v1 数字**跨版不可比**，声明遵循协议 §6.2）：
  - `evaluate_generic(y_true, y_score, metric, sample_ids=None, groups=None, classes=None)`；
  - `single_ci_generic(...)`；`paired_delta_generic(...)`（`Δ = M(a) − M(b)`）。
- **指标**（`metric=`）：
  - 二分类（2 类）：`roc_auc`（sklearn `roc_auc_score`）、`average_precision`、`accuracy`、`f1`（正类=类 index 1）；
  - 多分类：`accuracy`、`f1` / `macro_f1`（sklearn macro-F1，固定类集合 `labels=classes`，`zero_division=0`）；`roc_auc` / `average_precision` 对多分类报错（不静默算 OvR）。
  - 1-D 分数仅允许二分类（`≥0.5` 为预测类 1）；多分类必须 `(n, C)` 概率矩阵（argmax）。
  - 输出含 `value`（主指标）、`metrics`（全部适用指标）、`per_class_f1`、`support`、`n`、`n_classes`；二分类另有 `n_pos/n_neg/pos_rate`；传 `groups` 时加 `n_groups`（二分类另 `n_pos_groups`）。
- **Bootstrap 约定**（与 v1 相同机器）：行级重采样；传 `groups=` 时按唯一组整簇重采样（`_draw_indices` 复用）；配对比较共享重采样；percentile 95% CI；`SE = std(Δ*, ddof=1)`；**MDE80 = 2.8·SE_Δ**；`p_two_sided = 2·min(P(Δ*≤0), P(Δ*≥0))`；二分类单类重采样跳过并计数（>1% 发 warning），多分类固定类集合不跳过。
- **兼容性单测**：`tests/test_evaluation_generic.py::test_binary_paired_delta_matches_v1_for_auc` 断言同一输入下 generic `roc_auc` 的 Δ / CI / SE / n_skipped 与 v1 `paired_delta` 数值一致；v1 自身测试全部保留通过。

---

## 4. 已验证环境与实测结果

环境（`uv run`，2026-12-20）：Python 3.12.15、numpy 2.5.5、pandas 3.1.2、scikit-learn 1.10.0、xgboost 3.4.1；未安装 `datasets` / `sentence-transformers`（未 `uv add` 任何包）。

| 运行 | 数据 / 设置 | 结果（B=2000，seed=20261220） | 耗时 |
|---|---|---|---|
| `results/campaign2/harness_r1_toy_digits.json` | sklearn digits，1,797 行，10 类；5-fold stratified；macro-F1；`majority,num_lr` | majority **0.0313** [0.0267, 0.0360]（acc 0.1013）；num_lr **0.9711** [0.9632, 0.9782]（acc 0.9711）；Δ(num_lr−majority) **+0.9397** [0.9308, 0.9484]，MDE80=0.0128 | 6.0 s |
| `results/campaign2/harness_r1_toy_sms_spam.json` | UCI SMS Spam，5,574 行（747 spam，13.4%）；5-fold stratified；ROC-AUC；`majority,tfidf_lr,strong` | majority **0.4991** [0.4794, 0.5203]；tfidf_lr **0.9923** [0.9882, 0.9957]（acc 0.9623, F1 0.8370, AP 0.9774）；strong **0.9876** [0.9821, 0.9922]（acc 0.9817, F1 0.9274, AP 0.9703）；Δ(tfidf_lr−strong) **+0.0046** [0.0012, 0.0082]，MDE80=0.0050 | 99.0 s |
| 临时验证（未落盘） | `toy_synthetic`（480 行，group split 4 折，accuracy，resample=group，`majority,num_lr`） | majority 0.5271 [0.4813, 0.5729]；num_lr 0.6896 [0.6583, 0.7188]；Δ **+0.1625** [0.1083, 0.2167]，MDE80=0.0776；`n_groups` 正确继承到 point/CI/Δ | 14.0 s |

观察：
- SMS Spam 上 `tfidf_lr` 的 **AUC 略高于 `strong`**（0.9923 vs 0.9876，Δ CI 下界 0.0012 > 0），但 `strong` 的 accuracy/F1 更高（0.9817/0.9274 vs 0.9623/0.8370）——AUC 与阈值指标方向不同，正好验证「主/次指标分工」。两者都 > 0.95 → **SMS Spam 大概率过不了 D4 headroom 门**（§6）。
- 99 s 主要花在 `B=2000` 的 bootstrap AUC 计算（3 个单模型 CI + 2 个配对 Δ，共 10k 次重采样 × 5,574 行）与 XGB 拟合；大数据集（>5 万行）上 `--bootstrap 2000` 的 CV 会到分钟级，正式确认阶段 5000 次需预留时间（Phase 1 的 wall-clock 缓冲教训）。
- 测试：`uv run pytest tests/test_evaluation_generic.py tests/test_campaign2_harness.py` → 22 passed；全量 `uv run pytest` 通过（含 v1 evaluation 兼容测试）。测试覆盖：generic 指标手算、v1 数值等价、多分类 macro-F1、group 重采样、B 下限、split 不相交/无未来泄漏/覆盖、fold-local 运行、CLI JSON 落盘。

---

## 5. 候选数据可得性 — insider threat 侧

> 核实方式（2026-12-20，本机 `curl` + DataCite API + Kaggle 公共 API + GitHub raw；`WebFetch` 在本环境被域名策略拦截）。凡未能直接访问的条目明确标注「未核实」。所有大小均为公开元数据/镜像数字，**使用前以官方 release readme 为准**。

### 5.1 汇总表

| 数据 / 版本 | 官方来源与链接 | 许可 | 规模（实测/元数据） | 可得性 / 所需申请 | 相位判断 |
|---|---|---|---|---|---|
| **CERT Insider Threat Test Dataset（总库）** | SEI 页面 https://www.sei.cmu.edu/library/insider-threat-test-dataset/（HTTP 200，2026-12-20）；DOI https://doi.org/10.1184/R1/12841247.v1 → KiltHub https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247/1 | DataCite 标 **CC BY 4.0**（cc-by-4.0）；但数据文件附带 **ExactData EULA**（见 §5.3，限制再分发/衍生）→ 以 EULA 为准，研究用且勿再分发 | 整库 **93,667,406,290 B ≈ 93.7 GB**（DataCite `sizes`，含多版本+答案） | 官方页仅指向 DOI，不再展示申请表单；KiltHub 在本环境返回 202/403（awselb），**无法确认匿名直下**；实际需 KiltHub 网页流程/大文件传输；旧流程为许可申请表 | 体量与许可风险高；非主候选 |
| **CERT r5.2（原始多模态）** | 同上 KiltHub 记录内 r5.2 发布包；`answers.tar.bz2` 直链在公开提取脚本中为 `https://kilthub.cmu.edu/ndownloader/files/24857828`（本环境 403，未亲自下载） | 同 EULA / 研究用；Kaggle 镜像 license=Unknown | 5 类日志 + LDAP + 精神测量 + 答案；**~1,000 用户、~17 个月（2010-01→2011-05）**；Kaggle 镜像 `hillarygabriel/cert-r5-2`：API list 16.47 GB（zip）/ view 40.18 GB（解压）；Dalhousie 派生特征 0.1–0.44 GB/文件 | **不能匿名直下**（KiltHub 403；Kaggle 需登录/API token）；磁盘需 ~40 GB；需接受 EULA | **不推荐作为主候选**（详见 §5.4） |
| **CERT r6.2（原始多模态）** | 同上 KiltHub 记录；Kaggle 镜像 `limbodhiwijaya/cert-r6-2`（license Unknown） | 同 EULA / 研究用 | 第三方 extractor README：**135M 事件、~22 GB（解压）、1,000 用户、~18 个月**；5 类日志（email/file/http 多 `activity` 列）+ LDAP；（psychometric 是否存在以 release readme 为准，提取脚本按文件存在可选读取）；答案含逐场景文件 | 同 r5.2：Kaggle 需登录；KiltHub 未直连；第三方跨数据集基准记录 **r6.2 仅 44 个正例 user-day**（低于其 50 阈值）→ 正例稀疏 | 不推荐（正例稀疏 + 体量/许可同上） |
| **CERT r4.2（原始多模态）** | 同上 KiltHub 记录；Kaggle 镜像 `andrihjonior/cert-insider-threat-dataset-r4-2`（列 CC BY 4.0，镜像元数据） | 同 EULA / 镜像标 CC BY 4.0 | **33M 事件、1,000 用户、73 周**；含 `psychometric.csv`（OCEAN+role 等）；Kaggle 镜像 7.14 GB（zip）/ 16.18 GB（解压） | Kaggle 需登录；KiltHub 未直连；镜像非官方 | 不推荐（同上；Phase 1 的 CERT 教训即来自此族） |
| **CERT r5.2 派生特征（Dalhousie）** | https://web.cs.dal.ca/~lcd/data/CERTr5.2/（HTTP 200，目录可列；`license.txt` 同 EULA） | ExactData EULA（禁止再分发；衍生仅限报告最小引用） | day 273 MB、session 200 MB、week 110 MB、subsession-time120 等（gzip CSV）；用户-周/日特征表 + `insider` 标签 | **可直接下载**（但受 EULA 约束）；非原始日志、无 URL/email 原文 → 只有聚合特征 | 可作为 CERT 快速外部对照；**不是**语义文本/URL 任务（D2 弱） |
| **LANL Comprehensive Multi-Source Cyber-Security Events** | https://csr.lanl.gov/data/cyber1/（HTTP 200） | 页面声明 LANL **放弃版权**（public-domain 式）；但下载页要求填邮箱+用途表单 | **~12 GB 压缩、58 天、1.65B 事件、12,425 用户、5 源**（auth/process/DNS/netflow/red-team labels） | 公开表单（不审批）；许可证宽松；但数据为真实网络日志，无 URL/文本语义字段（进程名/域名/用户名） | 可作真实日志外部基准（异常/红队）；**不适合语义增量主张**（D2 弱） |
| **SPEDIA** | Zenodo DOI 10.5281/zenodo.15495572（第三方论文引用：真实安全事件，剔除 CERT 派生后 20,619 行、82 正例 user-day） | **未核实**（Zenodo 在本环境连接失败） | **未核实**（论文记录 20,619 真实行；原集规模需查） | 需 C2 另行核实 | 低优先级；先核实 |
| **TWOS（Harilal et al. 2017）** | 真实 gamified masquerader/traitor 数据；第三方论文记载 | 数据共享协议（data-sharing agreement） | 未核实 | **需申请/协议，非公开直下** | 不可按 D5 使用 |
| **Enron Email Corpus** | 公共 Enron 邮件语料（CMU/Caltech 镜像等） | 公开（历史语料；使用需遵守镜像条款） | 约 50 万封邮件（GB 级） | 公开可下 | **无 insider 真值标签**（D3 不满足）；只能做无监督/行为语料 |
| **Kaggle 小型「insider threat」合成表** | 例 `ahmeduzaki/insider-threat-dataset-for-corporate-environments`（0.6 MB, CC BY 4.0）、`efchbd1013/insider-threat-dataset-for-classified-environments`（4.3 MB, Apache 2.0） | 见各条目 | 小表，非权威 CERT | Kaggle 登录 | 非权威、非原始日志；只作 toy，不做候选 |

（Kaggle 数据来自 `https://www.kaggle.com/api/v1/datasets/...` 公共查询，2026-12-20；Kaggle 文件下载本身需要账号/API token，不满足 D5「无需登录」。）

### 5.2 CERT r5.2 原始多模态到底有什么

依据公开预处理代码（`lcd-dal/feature-extraction-for-CERT-insider-threat-test-datasets/feature_extraction.py`，逐版本列定义）与公开项目文件清单（`Alejandro440/tfm-ueba-insider-threats` README）：

- **5 类活动日志**：`logon.csv`（Logon/Logoff）、`email.csv`（to/cc/bcc/from/activity/size/attachments/**content**）、`file.csv`（filename/activity/to/from/content）、`device.csv`（USB connect/disconnect，content 列）、`http.csv`（url/fname + **content** 类别）。
- **辅助模态**：`LDAP/` 月度目录快照（role/department/supervisor 等）；`psychometric.csv`（OCEAN 五因素 + role/project 等；r4.2 明确有，r5.2 由公开项目确认存在，r6.2 视发布包而定）；**答案** `answers.tar.bz2` → `answers/insiders.csv`（dataset/user/scenario/start/end/details）+ 逐场景明细文件。
- **标签形态**：用户级 scenario 标签（哪些用户在什么时间窗干了什么场景），不是**每个事件/每条 URL** 的语义标签；把用户窗口聚合成行时正例极少（Phase 1：99 正例用户），且标签跨窗持续 + 实体重叠。
- 因此即使下载到 r5.2，直接做「agent 语义打标 → XGB」也面临：D1 功效（正例少）、D3 标签语义（场景而非文本类别）、D4/D7 退化（Phase 1 实证）、D5（许可/获取）、体量（40 GB）五重风险。**Phase 1 已经在这一族数据上得出结构性负结论。**

### 5.3 许可冲突与核实边界（如实披露）

- SEI 页面（2026-12-20 取到）只给 DOI 链接与「answer key 在 answers.tar.bz2」说明，**没有**明示必须填表申请；DataCite 元数据把整记录标为 CC BY 4.0。
- 但 Dalhousie 镜像随附的 `license.txt` 是 **ExactData End User Agreement**：版权 2011 ExactData；下载即视为同意；禁止通过互联网/公开系统发布、分发、创建衍生作品（报告/论文仅可最小程度引用）；适用 FARS/DFARS 政府用途限制。→ 不能把「DataCite 的 CC BY 4.0」当作可自由再分发的依据；本研究若使用只做本地分析，不提交原始数据、不再分发。
- 本环境无法直接拉取 KiltHub/Figshare 文件（403/202；`api.figshare.com` 403）；未验证 r5.2 各文件精确字节数（只用了 Kaggle 镜像的 API 数字与第三方 README 的 135M/22GB、33M 等）。**结论方向不依赖这些精确值**（量级已足以判断不划算），但若 C2 要正式采用必须自行完成下载与哈希。
- 另：r6.2 是否有 `psychometric.csv`、r5.2 精确用户/月数未从官方 readme 逐字核对（第三方代码/README 一致指向 5 日志 + LDAP + psychometric）。按「以 release readme 为准」处理。

### 5.4 一句话建议

**不建议把 CERT r5.2/r6.2 原始多模态作为 Phase 2 候选**：它是合成数据、体量 40/22 GB 且当前获取路径不可靠、许可声明冲突、标签是用户级行为场景（与 Phase 1 失败原因同源），不适合作为「语义增量」主赛道。若团队一定要保留 insider-threat 叙事，优先用 **LANL（真实、12 GB、CC0 式、但有表单）** 或 **SPEDIA（需 C2 核实）** 做外部对照，或把 **r5.2/Dalhousie 派生特征**当聚合行为基线（D2 弱，不能承担语义主张）；不要为此投入 40 GB 下载与多日预处理。

---

## 6. 非 insider-threat 的文本/URL 候选（与 C2 互通）

> C2 已交付 `DATA_CANDIDATES.md` 并选定 Top-3：**Curlie domains**（HF `tasksource/curlie-domains`，CC BY 4.0，566k/162k/81k，domain→14 类，简单基线 acc 0.481/macro-F1 0.312）、**IAB News**（HF `mdonigian/iab-news-classification`，MIT，106,280×35 类，LLM 标签）、**Civil Comments**（HF `google/civil_comments`，CC0，1.8M，8 标签，toxicity AUC 0.830）。C1 已为三者预注册 annex。**本节不重复它们**，只列我这边实测/核实过的 3 个互补候选（2 个已可判定饱和，1 个值得继续）：

| 候选 | 规模 / 字段 | 许可与来源 | 可得性（2026-12-20 实测） | 难度/位置判断 |
|---|---|---|---|---|
| **UCI SMS Spam Collection**（id 228） | 5,574 行（747 spam=13.4%）；`text`+二分类 | **CC BY 4.0**（UCI 页面核实）；https://archive.ics.uci.edu/dataset/228/sms+spam+collection，DOI 10.24432/C5CC84 | 直接下载 `https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip`（**203,415 B**，已下载并解析；无需登录）；本 harness 已内置 `sms_spam` | **饱和**：本 harness 5-fold tfidf_lr AUC **0.9923** / strong 0.9876；正例 747 达标但 D4 大概率不过 → **只作 smoke test / 负对照，不建议主候选** |
| **UCI PhiUSIIL Phishing URL**（id 967） | 235,795 行（134,850 legitimate / 100,945 phishing）；54 列：URL/Domain/TLD/title + URL/HTML/相似度等工程特征；label | **CC BY 4.0**（UCI 页面核实）；https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset；DOI 10.1016/j.cose.2023.103545 | UCI zip 直链 HTTP 200（C2 实测 54.2 MB，但下载 ~10 KB/s；HF 镜像 `it4lia/PhiUSIIL_cleaned` 经 `hf-mirror.com` 可 Range 读） | **饱和**：C2 URL-only char-TFIDF+SGD **AUC 0.9989**（仅 URL 串，不含 54 特征）→ D4 不过；可作 URL 强基线/负向对照，不作主候选 |
| **20 Newsgroups** | 18,846 篇 / 20 类；`text`（subject/body）；官方有 6 个粗类与「hard class pairs」 | 公开 Usenet 语料，研究/教育常用；**无明确开放许可证**（按来源引用；需在 annex 披露）；https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html / http://qwone.com/~jason/20Newsgroups/ | sklearn `fetch_20newsgroups` 自动下载（~18 MB，免登录）；也可手动下载 tar.gz。**未做 D4 探针** | 主题分类语义天然相关、已知困难类对（如 `comp.*` vs `sci.*`、`talk.religion` vs `alt.atheism`）有 headroom；风险：引用/近重复泄漏、headers/footers 捷径（需 `remove=('headers','footers','quotes')` 对比）、许可证不明 → **值得作为 C2 的补充候选先做 D4 探针与近重复审计** |

备选（**均需 Kaggle 登录 → D5 不通过，除非找到等价公开镜像**）：**EMSCAD 招聘欺诈**（Kaggle `shivamb/real-or-fake-fake-jobposting-prediction`，16.9 MB，Kaggle 标 CC0，~18k 职位的 text+tabular，~866 欺诈；原论文 EMSCAD）；**Jigsaw 有毒评论**（Kaggle `julian3833/jigsaw-toxic-comment-classification-challenge`，56 MB，Kaggle 标 CC0；与 C2 的 Civil Comments 同源，冗余）。另：**URL 语义**侧若需要更多对照，可看 C2 已列出的 `FredZhang7/malicious-website-features-2.4M`（Apache-2.0，README 自曝 10–15% 误标，需实测 headroom）与 `bedead/website-industry-13m`（CC BY 4.0，长尾噪声）。

**互通方式**：以上数据均可写成 CSV/parquet（约定 `label` + `text`/`url`/数值列 + 可选 group/time）后直接 `--dataset <path>` 或写入 `results/campaign2/datasets.json` 由 harness 读取；C2 的 Curlie 单标签子集（98.2%）可先转成「domain → 0–13 单标签」跑 `tfidf_lr/strong`（注意 Curlie 只有 domain 文本）；Civil Comments 的 toxicity≥0.5 可先做二分类，其余 7 标签需多标签扩展（§8）。

---

## 7. 产出文件

| 文件 | 内容 |
|---|---|
| `experiments/campaign2/harness.py` | 通用 harness：Dataset/schema、3 个内置 loader、基线族、split、CV 运行器、generic 评估接线、CLI |
| `src/agentxgb/evaluation.py` | 追加 generic v2 API（`evaluate_generic` / `single_ci_generic` / `paired_delta_generic` / `normalize_metric`）；v1 未改 |
| `tests/test_evaluation_generic.py` | generic 指标/手算/边界/v1 等价/group bootstrap/B 下限（10 条） |
| `tests/test_campaign2_harness.py` | schema 推断、loader、split 不相交/无未来、CV/对比、text-XGB、多分类、错误路径、CLI（12 条） |
| `results/campaign2/harness_r1_toy_digits.json` | 玩具表格运行全量 JSON |
| `results/campaign2/harness_r1_toy_sms_spam.json` | UCI SMS Spam 运行全量 JSON |
| `docs/campaign2/HARNESS_R1.md` | 本文件 |

复现：

```bash
uv run pytest tests/test_evaluation_generic.py tests/test_campaign2_harness.py -q
uv run python -m experiments.campaign2.harness --dataset toy_digits --model majority,num_lr \
    --metric macro_f1 --out results/campaign2/harness_r1_toy_digits.json
uv run python -m experiments.campaign2.harness --dataset sms_spam \
    --model majority,tfidf_lr,strong --metric roc_auc \
    --out results/campaign2/harness_r1_toy_sms_spam.json
```

---

## 8. 未完成 / 下一轮（R0/R2 前后）

1. **多标签 / 多任务**：`Civil Comments`（8 标签）、`Curlie`（多标签）需要 per-label binary 评估或多标签指标（macro/micro-F1、mAP）；当前 harness 仅单标签。
2. **残差阶段接口**（ARCHITECTURE_V2 §5.2）：`fit_base(fold) → oof_logit`、`fit_residual(fold, tag_matrix, base_margin)`、规则层（稀有精确标签单调偏置）尚未实现；当前 harness 只到「强基线 + 对照」。
3. **PROTOCOL_V3 §6 机器**：数据注册表 `results/campaign2/datasets.json`、pristine test 门禁/账本 `results/campaign2_test_ledger.jsonl`、checkpoint 化确认 evaluator、干跑夹具、`method_freeze.json`——未在本轮实现；**本轮 harness 明确不得接触任何已锁 test**。
4. **嵌套 CV / 选择折**（U6 机器）与 placebo/同支撑对照的通用封装尚未接入 harness（C3 评估器侧有专用实现）。
5. **embedding 参考线**：`emb_lr` 接口已支持预计算 `embedding` 列（toy 已测）；真实 sentence-transformers 需按需 `uv add`（重依赖，本轮按任务要求未装），并在 annex 冻结模型名/版本哈希。
6. **数据进一步核实**：CERT r5.2/r6.2 精确文件大小与许可条款（本环境 KiltHub 403）、SPEDIA 的 Zenodo 元数据、20 Newsgroups 的 D4 探针与近重复/遗漏审计。若 C2 需要，我可在下一轮做这些探针（用本 harness 的 `--dataset`/注册表即可）。
