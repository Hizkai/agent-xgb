# E2 · 校准闸门【阶段 A 机械预演 / surrogate】— 非正式闸门

> 生成：2026-12-20 · W4 · 指标协议 `docs/metrics.md` v1（冻结）· 种子 model=42 / bootstrap=20261220 · 运行 36.6s
> **⚠️ 这不是正式的 E2 闸门**。正式 E2（`docs/validation_plan.md` §3.2）要求 30–50 个 **W3 语义候选**（taxonomy/miner/scoring）；阶段 A 结束时 W3 模块尚未落地。本预演用**机械、确定性候选**跑同一协议，只为：(1) 验证 E2 协议 + `agentxgb.rsi.spearman_calibration` 端到端可用；(2) 给一个初步的（非语义）读数。
> 数据纪律：只用 train；**未读 `test.flag` / `oot.flag`**。机器可读结果：`results/gates_calibration_surrogate.json`。

## 1. 设置（与正式 E2 同协议）

- **main** = B1（预注册生长起点），train OOF AUC **0.5658**。
- 残差：`g_i = p_i − y_i`、`h_i = p_i(1−p_i)`（B1 train OOF 预测与 train flag）。
- 候选残差增益：`G_tag,k = ½·G_k²/(H_k + λ)`，`G_k=Σ_{i∈S_k} g_i`、`H_k=Σ_{i∈S_k} h_i`，λ=1.0。
- 重训：`B1 特征 + 该候选的 1 个二值标签列` → 冻结 2 折 OOF（同折、同 XGB 超参/种子）→ `ΔAUC_k = AUC(retrain_k) − AUC(B1)`（`agentxgb.evaluation` 点估计，未对每候选做 bootstrap）。
- **候选画像（对齐 E2 规范：覆盖率 0.5%–20%）**：40 个机械候选 = 15 个种子类目计数阈值（`job_search`: n_events≥{300,400,500,800,1200}；`cloud_upload`: ≥{600,800,1000,1200,1500}；`webmail`: ≥{500,600,800,1000,1500}）+ 25 个 host 存在性标签（从 train 中覆盖率 0.5–20% 的 ~150 个 host 里按用户数等距抽 25 个）。实际覆盖率 0.5%–20.0%。
- **判据（同正式 E2）**：Spearman ρ > 0 且单侧置换 p < 0.05（Criterion 在本文件与 `docs/validation_plan.md` §3.2 预注册，不事后调）。

## 2. 结果

| 量 | 值 |
|---|---|
| n 候选 | 40（15 seed-threshold + 25 host-presence） |
| 覆盖率范围 | 0.005 – 0.200 |
| Spearman ρ(G_tag, ΔAUC) | **+0.2207** |
| 单侧置换 p（H1: ρ>0，n_perm=10000） | **0.0846** |
| 双侧置换 p | 0.1712 |
| 候选级 bootstrap 95% CI（n_boot=2000） | **[−0.1700, +0.5650]** |
| 强度分档（描述性） | weak |
| 判据通过？ | **否（p = 0.085 ≥ 0.05）** |
| ΔAUC 分布 | 均值 **−0.0054**，范围 [−0.0111, +0.0025]，**仅 2/40 为正** |

Top-5 `G_tag`：host:sitesell.com（G=3.66, ΔAUC −0.0084）、host:logmein.com（3.21, −0.0056）、host:wunderground.com（2.76, +0.0025）、host:bbc.co.uk（2.70, −0.0021）、`seed:cloud_upload:n_events>=1500`（2.45, −0.0056）。
Top-5 ΔAUC：host:wunderground.com（+0.0025）、host:rottentomatoes.com（+0.0012）、host:aweber.com（−0.0010）…

## 3. 判读与诚实边界

1. **未过预注册判据**：ρ 为弱正（0.22）但单侧 p=0.085、CI 宽跨 0 → 机械候选下**无法确认**「残差增益能排序重训 ΔAUC」；不能宣布 E2 成立。
2. **观察到的现象（非正式）**：① 给 B1 加任何单个二值候选标签，OOF AUC 平均**略降** 0.0054（40 个里仅 2 个为正）——在当前 n=2000/99 正例、42 维特征下，加一个高覆盖率二值稀疏列主要引入方差（并改变 `colsample_bytree=0.8` 的列采样路径）；② 残差增益与 ΔAUC 有弱正秩相关（0.22），方向与假设一致但证据不足；③ ΔAUC 的候选间差异本身很小（sd ≈ 0.002–0.005），远低于 MDE80（~0.055），点估计几乎全在噪声内——**正式 E2 需要真正更强的语义候选（较大效应）或更大样本**，否则即使语义候选也可能因功效不足而「不显著」。
3. **不能把本预演当正式 E2 结论**：候选是机械阈值 / host 存在性（非语义），只加二值列（无特征模板 count/frac），且未对每候选做 bootstrap CI。正式 E2 必须等 W3 `taxonomy/features/scoring/miner` 落地后，用 30–50 个语义候选按 `docs/validation_plan.md` §3.2 重跑（`experiments/run_gates.py calibration`，装载点标 `TODO(stage B)`）。
4. **对阶段 B 的提醒**：正式 E2 预注册判据（ρ>0 且单侧 p<0.05）在 n=30–50 时对中等相关（ρ≈0.3–0.4）功效有限（SE≈0.14–0.18）；若出现 ρ>0 但 p 在 0.05–0.15 的边界，只能记为 suggestive，不得改判据或挑候选重跑。

## 4. 复现

```sh
uv run python -m experiments.exp_calibration_surrogate   # 依赖 .cache/w4/feat_full_*.parquet 与 host_user_counts_train.parquet
```
