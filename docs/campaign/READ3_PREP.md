# READ3_PREP — Round 3 补齐读数 · fold-local 整改 · 候选改良 · read3 准备

> 生成：2026-12-20 · 协议：`PROTOCOL_V2` + `PROTOCOL_V2.1` + `PROTOCOL_V2.2`（C1 commit `31c17b5`；v2.2 commit 先于 struct−B0 配对计算）· `metrics_version: v1`
> 数据：train+test 发现通道（U / D1 / D3）；**本轮零 oot 读取**——账本仍为 read1+read2（2/3），read3 待协调者触发。
> 产物：`results/campaign/round3_fill.json`、`round3_paired_seeds.json`、`round3_candidates.json`、`round3_foldlocal.json`、`results/campaign_v2_candidate_freeze.json`（draft pending A5）、`experiments/campaign/{round3_fill,round3_paired_seeds,round3_candidates,round3_foldlocal,c4_write_freeze,read3_final_confirm}.py`、`experiments/campaign/model1_features.py`（events/fit_events 参数化）.

## 0. 摘要（先看这里）

1. **D1 补齐（fit-half 拟合统计量 + train+test path tokenizer 域）**：`all_base` **0.9726 / 0.9882**、`all_base+hist` **0.9676 / 0.9873**（main cut 2010-06-30 / sens 2010-04-30），远高于 `struct` 0.7033 / 0.7207 与基线 B2c-tuned 0.8692 / 0.9742。D1 仍是已知用户时间代理（host/path 身份→用户识别），**不是新用户泛化**；all_base 系维持 exploratory 标记（不进 L3 宣称人）。
2. **U 双对照补算（B=2000 预览；`evaluation.paired_delta(groups=)` 与共享同抽样的 shared 实现逐位一致）**：
   - `struct − B0`（seed42）：**ΔAUC +0.0484, 95% CI [+0.0135, +0.0876], SEΔ 0.0188, MDE80 0.0526**；ΔAP +0.1506 [CI 下界 +0.0931]，ΔR@5% +0.086 [CI 下界 +0.041]。
   - **回答核心问题**：struct 相对 U 最强基线 B0 的优势**未过 V2.2 U1 门**——CI 下界 >0（可区分）但 **Δ +0.0484 < 实测 MDE80 0.0526**；3 个 fold seed 逐 seed Δ = +0.0484 / +0.0386 / +0.0486（均值 +0.0452，3/3 >0，最差 +0.0386）→ **U3 过、U1 不过**。
   - `struct − B2c-tuned`（seed42）：**ΔAUC +0.0871 [CI +0.0294, +0.1403], MDE80 0.0813** → seed42 同时满足 CI 下界>0 且 Δ≥MDE80（**U2 过**）；3 seed Δ = +0.0871 / +0.0393 / +0.0699（均值 +0.0654，3/3 >0，最差 +0.0393）→ U3 过；U4 护栏对两对照均过（AP/R@5% CI 下界为正）。
   - V2.2 要求两对照都过 U1/U2；**B0 对照 U1 未过 → L3d 预期分支 B（最终无 L 级宣称 / no-claim）**；最终以 read3 B=5000 冻结确认为准。
3. **all_base / all_base+hist（exploratory，vocab-bias）U 读数**：相对 B0 为 **−0.0054 [−0.0686,+0.0571]** / **−0.0122 [−0.0754,+0.0499]**（不优于 B0）；相对 B2c-tuned 为 +0.0333 [−0.0142,+0.0834] / +0.0265 [−0.0208,+0.0747]（CI 含 0）。L3 宣称人固定 = struct，两者不进最终候选/宣称。
4. **fold-local 整改**：已完成 1）基线 B2b/B2c/B2ch（read2 已 fold-local，本轮复现）；2）`model1_features.py` 支持任意 events / fit_events 及 train+test path tokenizer 域；3）D1 all_base 用 fit-half 拟合统计量 + train+test 路径域；4）候选 all_base / all_base+hist 的 **U fold-local 预演**（3 seeds × 5 folds，host/path 词表/IDF/SVD 折内重拟合，tokenizer 域 train+test）见 §2.2；5）缓存的 T1/T2 all_base 仍为 Round-1 管线，freeze 中保持 `exploratory_vocab_bias_per_v2.1_4.4` 标记（V2.2 §5.1：未整改者保持标记，不影响 L3 裁决）。
5. **候选改良（17 个新尝试，全部记录）**：XGB 8 配置网格（best=fixed，Δ=0）、LR+rank ensemble、ExtraTrees/RandomForest 3 配置、嵌套 top-k 剪枝 3 配置。**无一被采纳**：ensemble 是唯一 U 3-seed 一致正增量（+0.0050/+0.0229/+0.0071，3-seed 均值 0.6508 vs 0.6392）+0.0116，但 D1 sens −0.0731（伤 D1，违反采纳门）；树模型 U 方向不一致；剪枝为负。**最终候选仍为 `struct`**。
6. **read3 准备**：已写 `experiments/campaign/read3_final_confirm.py` 并 **dry-run 通过（未读 oot、未追加账本、未覆盖结果）**；`results/campaign_v2_candidate_freeze.json` 已生成 **draft**（`status=DRAFT_PENDING_A5_SIGNATURE`，candidate_hash `44b4dbdb976b0532...`，含全部组件哈希/选择计数/对照/分支 C 记录），待协调者在 18:30 前签署 `coordinator_signature` 并将 `status` 置为 `frozen`，随后由 read3 触发执行 `--execute`（B=5000, seeds {42,43,44}, ledger read_index=3）。

## 1. 补齐读数（不读新 oot；`results/campaign/round3_fill.json`, `round3_paired_seeds.json`）

### 1.1 D1 两切点补齐（train 内时间代理；标签 = train 全窗 flag）

`all_base` / `all_base+hist` 由 `round3_fill.py` 构造：拟合半窗（1~6 月 / 1~4 月）拟合 `HostStats`/`PathStats`（host 词表/IDF/词 token/bigram、path token 词表/IDF/SVD 全部只用拟合半窗事件），path tokenizer 域 = train+test 唯一路径（v2.1 §4.4）；评分半窗特征用同一拟合统计量；`all_base+hist` 的 `hs_` 由 train/test 两半窗帧经 `model1_run.build_asof_history_features` 计算（拟合半窗行无历史 → NaN；评分行历史 = 拟合半窗）。

| 模型 | 维度 | 2010-06-30 AUC | 2010-04-30 AUC | 06-30 AP | 04-30 AP |
|---|---:|---:|---:|---:|---:|
| B0（read2） | 22 | 0.6349 | 0.6947 | 0.1184 | 0.1667 |
| B1（read2） | 42 | 0.6759 | 0.7526 | 0.1382 | 0.1686 |
| B2b（read2） | 222 | 0.8587 | 0.9782 | 0.3322 | 0.7490 |
| B2c（read2） | 242 | 0.8614 | 0.9713 | 0.3289 | 0.7234 |
| B2ch（read2） | 719 | 0.9117 | 0.9687 | 0.4687 | 0.7513 |
| B2c-tuned（read2） | 242 | 0.8692 | 0.9742 | 0.3388 | 0.7157 |
| struct（候选宣称人） | 48 | **0.7033** | **0.7207** | 0.1622 | 0.1364 |
| all_base（fit-half 统计量；exploratory） | 1460 / 1459 | **0.9726** | **0.9882** | 0.7594 | 0.8952 |
| all_base+hist（同上） | 1482 / 1481 | **0.9676** | **0.9873** | 0.7527 | 0.8675 |

（all_base 维度随拟合半窗 host 词表 462–463 个 host 略变（main 1460 / sens 1459）；`all_base` 相对 struct 的 D1 配对 Δ（B=2000）：main +0.2693 [0.2162,0.3247]，sens +0.2676 [0.2190,0.3197]；`all_base+hist`：+0.2643 [0.2114,0.3203] / +0.2666 [0.2180,0.3189]。）
**解读**：D1 是已知用户时间代理；all_base 的 host/path 身份特征在 D1 上把已知用户识别推到近上限（0.97–0.99），不代表新用户泛化（U 上 all_base 0.6004 < struct 0.6541）；与 V2.2 §3.1「D1 不是 L3 的门」一致。

### 1.2 U 配对整簇 Δ（seed42，B=2000，用户整簇 bootstrap，`evaluation` 同抽样；shared 实现与 `evaluation.paired_delta(groups=)` 逐位一致见 `round3_fill.json` 的 `paired_validation`）

| 比较（候选 − 基线） | ΔAUC | 95% CI | SEΔ | MDE80 | ΔAP | ΔR@5% |
|---|---:|---|---:|---:|---:|---:|
| **struct − B0** | **+0.0484** | **[+0.0135, +0.0876]** | 0.0188 | **0.0526** | +0.1506 | +0.086 |
| struct − B1 | +0.0787 | [+0.0329, +0.1271] | 0.0242 | 0.0677 | +0.1530 | +0.103 |
| struct − B2b | +0.0953 | [+0.0413, +0.1500] | 0.0280 | 0.0783 | +0.1759 | +0.130 |
| struct − B2c | +0.0845 | [+0.0298, +0.1381] | 0.0277 | 0.0775 | +0.1740 | +0.157 |
| struct − B2ch | +0.0885 | [+0.0331, +0.1435] | 0.0289 | 0.0809 | +0.1752 | +0.151 |
| struct − B2c-tuned | +0.0871 | [+0.0294, +0.1403] | 0.0290 | 0.0813 | +0.1750 | +0.151 |
| all_base − B0 | −0.0054 | [−0.0686, +0.0571] | 0.0324 | 0.0906 | +0.0593 | +0.092 |
| all_base − B1 | +0.0249 | [−0.0430, +0.0911] | 0.0346 | 0.0970 | +0.0617 | +0.108 |
| all_base − B2b | +0.0415 | [−0.0072, +0.0913] | 0.0254 | 0.0711 | +0.0846 | +0.135 |
| all_base − B2c | +0.0308 | [−0.0188, +0.0830] | 0.0258 | 0.0721 | +0.0827 | +0.162 |
| all_base − B2ch | +0.0347 | [−0.0173, +0.0907] | 0.0276 | 0.0772 | +0.0839 | +0.157 |
| all_base − B2c-tuned | +0.0333 | [−0.0142, +0.0834] | 0.0250 | 0.0700 | +0.0837 | +0.157 |
| all_base+hist − B0 | −0.0122 | [−0.0754, +0.0499] | 0.0316 | 0.0885 | +0.0622 | +0.076 |
| all_base+hist − B1 | +0.0181 | [−0.0483, +0.0824] | 0.0333 | 0.0933 | +0.0646 | +0.092 |
| all_base+hist − B2b | +0.0347 | [−0.0145, +0.0846] | 0.0259 | 0.0725 | +0.0876 | +0.119 |
| all_base+hist − B2c | +0.0239 | [−0.0257, +0.0738] | 0.0260 | 0.0727 | +0.0856 | +0.146 |
| all_base+hist − B2ch | +0.0279 | [−0.0231, +0.0841] | 0.0276 | 0.0772 | +0.0868 | +0.141 |
| all_base+hist − B2c-tuned | +0.0265 | [−0.0208, +0.0747] | 0.0248 | 0.0696 | +0.0867 | +0.141 |

（注：all_base/all_base+hist 的 U 读数为 **exploratory_vocab_bias**；fold-local 预演见 §2.2。）

### 1.3 三套 fold seed 的配对整簇 Δ（V2.2 §3.2 指令；`evaluation.paired_delta(groups=)`, B=2000）

| 对照 | seed 42 | seed 20261220 | seed 7 | 3-seed 均值 / 最差 / 正方向 |
|---|---|---|---|---|
| **struct − B0** | +0.0484 [+0.0135,+0.0876] (MDE 0.0526) | +0.0386 [+0.0001,+0.0804] (MDE 0.0591) | +0.0486 [+0.0153,+0.0873] (MDE 0.0508) | **+0.0452** / +0.0386 / 3/3 |
| **struct − B2c-tuned** | +0.0871 [+0.0294,+0.1403] (MDE 0.0813) | +0.0393 [−0.0186,+0.0975] (MDE 0.0829) | +0.0699 [+0.0095,+0.1279] (MDE 0.0839) | **+0.0654** / +0.0393 / 3/3 |

护栏（seed42，同批重采样）：struct−B0 ΔAP +0.1506 CI [0.0931,0.2049]、ΔR@5% +0.086 CI [0.041,0.144]；struct−B2c-tuned ΔAP +0.1750 CI [0.1141,0.2402]、ΔR@5% +0.151 CI [0.095,0.220]（两对照 U4 护栏均过）。

**V2.2 U 门预览（B=2000，最终以 read3 B=5000 为准）**：
- **U1（struct−B0）**：CI 下界 >0 ✅（+0.0135），但 Δ 0.0484 < MDE80 0.0526 ❌ → **不过**。
- **U2（struct−B2c-tuned）**：CI 下界 >0 ✅，Δ 0.0871 ≥ MDE80 0.0813 ✅ → **过**。
- **U3（多 seed 稳健）**：两对照 3/3 正方向、均值>0 → **过**。
- **U4（护栏）**：两对照 AP/R@5% CI 下界均 >0 → **过**。
- **U5（合规）**：struct 无拟合统计量，fold-local 合规 → **过**。
- **U6（嵌套选择复现）**：read3 计算（见 §4）；Round-1 管线（host/path 块非 fold-local）→ 标 exploratory，按 V2.2 不得用于 U6 升级（只作描述）。
- **结论（预览）**：U1 未过 → **L3d 分支 B（no-claim）**；正向数字只能作为 descriptive/suggestive 报告。

### 1.4 U 多 seed 均值 ± sd（5 折用户分组，3 seeds；`round3_fill.json`）

| 模型 | seed 42 | seed 20261220 | seed 7 | 均值 ± sd |
|---|---:|---:|---:|---:|
| struct | 0.6541 | 0.6051 | 0.6583 | **0.6392 ± 0.0296** |
| B0（U 最强基线） | 0.6058 | 0.5665 | 0.6096 | 0.5940 ± 0.0239 |
| B1 | 0.5755 | 0.5521 | 0.6043 | 0.5773 ± 0.0262 |
| B2b | 0.5589 | 0.5619 | 0.5857 | 0.5688 ± 0.0147 |
| B2c | 0.5696 | 0.5639 | 0.5842 | 0.5725 ± 0.0105 |
| B2ch | 0.5656 | 0.5629 | 0.5815 | 0.5700 ± 0.0100 |
| B2c-tuned | 0.5670 | 0.5658 | 0.5883 | 0.5737 ± 0.0127 |
| B3（参照） | 0.4839 | 0.5368 | 0.4842 | 0.5016 ± 0.0305 |
| all_base ⚠ | 0.6004 | 0.6016 | 0.6141 | 0.6054 ± 0.0076 |
| all_base+hist ⚠ | 0.5935 | 0.6057 | 0.6174 | 0.6056 ± 0.0119 |

（`struct` 的 3-seed 均值 0.6392；B0 0.5940；结构块的 U 优势对 B0 的均值差 +0.0452，量级略小于 MDE80_U 0.05–0.08。）

## 2. fold-local 整改状态（V2.1 §4.4 / V2.2 §3.3、§5.1）

### 2.1 已完成的代码/管线整改
- `evaluation.py` `groups=` 整簇 bootstrap 扩展 + §8.4 测试（read2 已完成，全量 pytest 通过）。
- `model1_features.py` 参数化：`PathIndex(paths=...)`、`HostStats(fit_events=...)`、`PathStats(pidx, fit_events=...)`、`host_features/path_features/structural_features(..., events=...)`；默认（split 名）与 Round-1 缓存逐块 parity 验证（st/pa/se 完全一致；ho 仅 bg 聚合 3 列因同 ts 排序并列有 ≤0.025 浮点差，列/词表一致）。
- 基线族 B2b/B2c/B2ch 的 host 词表在 read2 已按 fold-local/T1 train/T2 train+test/D1 fit half 拟合；`HistoryBuilder` 为 fold-local 词表 + strict as-of，且与 `campaign.asof_features` 在合成夹具上 63 列逐位一致。
- Round-3 新构造（D1 all_base/ all_base+hist、U fold-local 预演）一律使用 **train+test 唯一路径域**（6351 条路径；不含 oot 路径），拟合统计量只用拟合/折内训练用户事件。
- **注**：缓存的 T1/T2 all_base/all_base+hist 特征仍为 Round-1 管线（全 train 拟合 + 3-split path union）；V2.2 §5.1 允许未整改者保持 exploratory 标记，且 L3 宣称人 = struct（不受影响）。若日后需将 all_base 升为正式候选，需要按同一机器重建 T1/T2 特征并重算冻结哈希。

### 2.2 候选 all_base / all_base+hist 的 U fold-local 预演（`round3_foldlocal.py` → `round3_foldlocal.json`）

**fold-local 预演读数（`round3_foldlocal.py`；3 seeds × 5 folds；每折在折内训练用户事件上重拟合 HostStats/PathStats，tokenizer 域 train+test；无 oot）**：

| 候选 | seed 42 | seed 20261220 | seed 7 | 3-seed mean ± sd | vs struct seed42 Δ [CI] | vs B0 seed42 Δ [CI] | vs B2c-tuned seed42 Δ [CI] |
|---|---:|---:|---:|---:|---|---|---|
| all_base（fold-local） | 0.6098 | 0.6129 | 0.6380 | **0.6202 ± 0.0154** | −0.0443 [−0.1007,+0.0126] (MDE 0.0822) | +0.0040 [−0.0586,+0.0671] | +0.0428 [−0.0045,+0.0889] |
| all_base+hist（fold-local） | 0.6049 | 0.6140 | 0.6233 | **0.6141 ± 0.0092** | −0.0492 [−0.1064,+0.0110] (MDE 0.0834) | −0.0009 [−0.0641,+0.0625] | +0.0379 [−0.0074,+0.0855] |

（对照 exploratory 读数：all_base 0.6004 / mean 0.6054，all_base+hist 0.5935 / mean 0.6056；折内特征维度 1463–1464 / 1485–1486，host 词表 466–467 个、path token 300 个/折。）
**结论**：fold-local 整改把 all_base/all_base+hist 的 U 读数小幅上修（seed42 +0.005/+0.009），但仍**低于 struct**（seed42 −0.044 / −0.049，CI 含 0；3-seed 均值 −0.019 / −0.025），且对 B0 无优势（+0.004 / −0.001）。因此：(a) all_base/all_base+hist 不进 L3 宣称人（struct 固定）也不进最终候选；(b) freeze 中保持 exploratory 标记（T1/T2 缓存管线仍为 Round-1 拟合域，未重建）；(c) 即使只看 fold-local U，结论与 read2 一致。

**建议**：freeze 中 all_base/all_base+hist 仍保持 `exploratory_vocab_bias_per_v2.1_4.4`（T1/T2 缓存管线未重算，且 U 预演显示不改善其相对 struct 的位置）；L3 宣称人固定 struct（fold-local 全合规）。D1 补齐读数中的 all_base 使用 fit-half 统计量但不改变 U/冻结归属。

## 3. 候选改良尝试（`round3_candidates.py` → `round3_candidates.json`；仅 U/D1/D3 发现通道）

**结构性参照**：struct U seed42 **0.6541**，3-seed mean **0.6392 ± 0.0296**；D1 main 0.7033 / sens 0.7207；D3 0.6493。
采纳门（任务）：**U 3-seed 全部改善（3/3 正、均值>0）且 D1 不伤（主/敏 Δ > −0.01）**。

| 尝试组 | 配置数 | 最佳配置 / 结果 | U seed42 | U 3-seed 均值 | D1 main Δ | D1 sens Δ | 是否采纳 |
|---|---:|---|---:|---:|---:|---:|---|
| A XGB 微网格 | 8 | fixed d4/n400/lr0.05（其余 7 配置 0.6424–0.6487） | 0.6541 | 0.6392（Δ 0） | 0 | 0 | 否（无增益） |
| B LR(仅 struct, L2) + rank ensemble | 3 C 值 + 1 ensemble | LR 最佳 C=0.01（U42 0.6326；3seed 0.6340）；**ensemble U42 0.6591**（Δ +0.0050 [−0.0233,+0.0317], MDE80 0.0395；seeds +0.0050/+0.0229/+0.0071） | 0.6591 | **0.6508**（+0.0116） | +0.0133 | **−0.0731** | **否**（伤 D1 sens；Δ<MDE/CI 含 0） |
| C ExtraTrees / RandomForest | 3 | ET 300 / leaf3 / sqrt：U42 0.6441 | 0.6441 | 0.6323 | +0.1354 | +0.1413 | 否（U 方向不一致：−0.0100/+0.0081/−0.0186） |
| D 嵌套 top-k gain 剪枝 | 3 | k=32：U42 0.6388 | 0.6388 | 0.6219 | −0.0387 | −0.0057 | 否（U 全 seed 负） |

- **新尝试总数 = 17**（8 + 3 + 3 + 3；另有 Round-2 已记录的 C2 `beh_`/`eda_` 4 配置与 C3 `sem_` 10 配置，均无候选过 A1，本轮未重复运行）。
- **ensemble 备注（仅记录，不进候选）**：U 3 seed 一致正（+0.0050/+0.0229/+0.0071，均值 +0.0116）且 U 对 struct 未做配对 CI（seed42 point +0.0050 远低于 MDE_U ~0.05）；D1 主切点 +0.0133、敏感性切点 **−0.0731**（伤 D1）→ 按门拒绝；记 suggestive。
- **最终**：**adopted_candidates = []；候选仍为 `struct`（48 维，固定 XGB d4/n400/lr0.05）。**

## 4. read3 准备（`experiments/campaign/read3_final_confirm.py`，**尚未执行 oot 读取**）

### 4.1 冻结文件（`results/campaign_v2_candidate_freeze.json`，draft）
- `c4_write_freeze.py` 已生成 draft：`candidate_hash = 44b4dbdb976b0532...`（完整 64 hex 在 JSON），`status = DRAFT_PENDING_A5_SIGNATURE`，`coordinator_signature = {signed_by: null, ts: null}`。
- 冻结清单（V2.2 §5.1）：S1 形式冻结 = `B2c-tuned`；T2 描述性 = `struct` / `all_base` / `all_base+hist`；U/L3 宣称人 = `struct`；对照 = `B0`（U 最强）/ `B2c-tuned`（T2 最强）；探针 = `struct+sem_`（sem_ 块 commit `901c6a9`）。
- 组件哈希：`component_hash = sha256(canonical {name, feature_columns, feature_columns_sha256, module_blob_hashes(git blob), params, model_seed=42, fit_domain})`；`candidate_hash = sha256(canonical candidate)`；含选择过程计数（Round1 15 固定集/7 网格/线性 2×3；Round2 C2 4 配置、C3 10 配置；Round3 17 尝试；`adopted_candidates=[]`）、对照身份、分支 C 记录（read2 AUC_base 0.9939, headroom 0.0061, read2 ledger index 2）。
- **A5 签署**：协调者将 `status` 改为 `"frozen"`、填写 `coordinator_signature.{signed_by, ts}`；签名不改变 `candidate` payload 哈希；须在 read3 前 ≥60 分钟完成（V2.2 §7 时间线 18:30 前）。
- 校验内容（`verify_freeze`）：candidate_hash、component_hash、module git blob hash（相对路径）、必需槽位/对照；execute 还要求 signed。

### 4.2 脚本覆盖（`--execute` 一次读取，ledger read_index=3，B=5000，seeds {42,43,44}）
- **T2**：family（B0/B1/B2b/B2c/B2ch/B2c-tuned/B3 参照）+ 描述性候选（struct/all_base/all_base+hist）+ 探针 `struct+sem_`（`semantics_v2_block.sem_features` 现场计算）；点指标 + 与 B2c-tuned 的全部 10 指标配对 Δ/CI/SE/MDE80/ρ_err/top-k；seeds 42/43/44 + S4 同 seed 比较。
- **T1**：train→test 同模型点指标（诊断）。
- **U-final**：struct/all_base/all_base+hist vs B0/B2c-tuned 双对照（3 fold seeds 整簇配对 Δ B=5000）；U 按窗口分层（train 行/test 行）+ user-mean 敏感性；**U1–U6 机械判定**（struct 固定宣称人；U6 见下）；同时给 family 点指标。
- **U6 嵌套选择复现**：15 个冻结特征集；外层 5 折用户分组（默认仅 seed42，可用 `--u6-seeds` 扩展；225 拟合 ≈ 8–15 min）；内层 SGKF(3, shuffle, seed42) 选 argmax（并列取列少）→ 外层重拟合；输出程序级 outer AUC 与对 B0/B2c-tuned 配对 Δ；Round-1 管线 → **标 exploratory，不作 U6 升级**（V2.2 §3.3）。
- **U3 敏感性**：全池 5798 行（oot 行进入 CV）struct/B0/B2c-tuned，5 折×3 seed 整簇；只报不反馈。
- **审计三问**：Q1 top-100 用户 overlap Jaccard（struct vs B0/B2c-tuned，及与正例用户）；Q2 去 top1% 大户（按 U 两窗 st_n_events 总和；仅评估剔除 + 配对 Δ）；Q3 U train/test 行分层 + D1 两切点参照；multi-seed noise/MDE。
- **S1–S5 记录**：S1 = 分支 C 结构性天花板复核（headroom 0.0061 < 候选 MDE80；candidate/probe Δ 为负）；S2 = 描述性清单 U；S3 = T2 护栏（AP/R@5% CI）；S4 = 三 model seeds；S5 = 对冻结候选 vacuous（无语义组）+ T2 `struct+sem_` 探针（描述性，非门）。
- **合规/泄漏审计表**：fold-local 逐块、tokenizer 域、flag 零接触、行存在性禁令、as-of 校验、ledger 3/3。

### 4.3 运行步骤
```sh
# 0) 冻结草案已生成（本轮已完成）：
uv run python -m experiments.campaign.c4_write_freeze --force
# 1) 协调者 A5 签署：编辑 results/campaign_v2_candidate_freeze.json
#    status -> "frozen"; coordinator_signature -> {"signed_by": "...", "ts": "..."}
# 2) dry-run（不读 oot/不写账本/不覆盖结果；验证冻结哈希、列哈希、code path）：
uv run python -m experiments.campaign.read3_final_confirm --dry-run
# 3) read3 触发后（唯一一次 oot 读取；账本先写 read_index=3）：
uv run python -m experiments.campaign.read3_final_confirm --execute --u6-seeds 42
#    可选：--B 5000（默认）、--skip-u3、--skip-audit、--skip-u6
```
- **dry-run 结果（本轮实际运行）**：**通过**（2026-12-20 实际运行，`--dry-run`，B=2000，262.2s）：`freeze hash/module-blob verification OK (candidate_hash=44b4dbdb976b0532...)`；`candidate feature columns match freeze`；U-final seed42 复现 `struct−B0 Δ +0.0484 CI-lower +0.0135 → U1 False` / `struct−B2c-tuned Δ +0.0871 → U2 True`；U6 partial（outer fold 0）`selected=struct+hist`（inner AUC 0.6505 vs struct 0.6436）；audit 三问完成；T1 完成；pseudo-T2 pipeline（test 行）完成（struct AUC 0.9960）；临时账本 copy 上 `milestone_read` read_index=3 成功、第 4 次读取被 `BudgetExceededError` 拒绝；`ALL OK; no oot read, no ledger append, no results overwritten`。（脚本内 `--execute` 的 evaluator 路径与本 dry-run 共用同一组建模/评估/门函数；dry-run 不接触 oot events/labels。）
- 账本现状：`results/campaign_v2_read_ledger.jsonl` = **2 行**（read1 MODEL_1 里程碑 + read2 基线冻结）；**本轮未新增读取**。
- read3 输出：`results/campaign/read3_final_confirm.json`（protocol v2.2 + metrics_version v1 + 数据指纹 + fold hashes + 候选哈希 + ledger 记录 + T2/T1/U/U6/U3/audit/S1–S5/compliance）。read3 预计运行 20–35 分钟（B=5000 配对 + U6 最小版 225 拟合 + U3）。

## 5. 复现与产物
```sh
uv run python -m experiments.campaign.round3_fill          # D1 all_base/hist + U OOF/paired
uv run python -m experiments.campaign.round3_paired_seeds  # struct vs B0/B2c-tuned 3-seed paired
uv run python -m experiments.campaign.round3_candidates    # 17 candidate-improvement attempts
uv run python -m experiments.campaign.round3_foldlocal     # U fold-local preview for all_base/all_base+hist
uv run python -m experiments.campaign.c4_write_freeze --force
uv run python -m experiments.campaign.read3_final_confirm --dry-run
```
产物：`results/campaign/{round3_fill,round3_paired_seeds,round3_candidates,round3_foldlocal}.json`、`results/campaign_v2_candidate_freeze.json`（draft）、`results/campaign_v2_read_ledger.jsonl`（保持 2 行）、本文件、上述 scripts。
**纪律**：本轮没有读取 oot flag；所有指标经 `agentxgb.evaluation`（U 配对用 `evaluation.paired_delta(groups=)` / 同抽样共享实现并验证逐位一致）；仅报聚合。
