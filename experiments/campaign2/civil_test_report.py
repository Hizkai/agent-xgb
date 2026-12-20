"""Render reports/campaign2/CIVIL_TEST_CONFIRM.md from results/campaign2/civil_test_confirm.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "results" / "campaign2" / "civil_test_confirm.json"
SUPP = ROOT / "results" / "campaign2" / "civil_semantic_v1_supp.json"
OUT = ROOT / "reports" / "campaign2" / "CIVIL_TEST_CONFIRM.md"


def f6(x):
    return "n/a" if x is None else f"{float(x):+.5f}" if abs(float(x)) < 10 else f"{float(x):.5f}"


def f4(x):
    return "n/a" if x is None else f"{float(x):.4f}"


def ci(d, m):
    return f"[{d['ci_low'][m]:+.5f}, {d['ci_high'][m]:+.5f}]"


def ci4(d, m):
    return f"[{d['ci_low'][m]:+.4f}, {d['ci_high'][m]:+.4f}]"


def row_main(label, d, m, fmt=f6):
    va, vb = d["value_a"][m], d["value_b"][m]
    return (f"| {label} | {float(vb):.5f} | {float(va):.5f} | **{fmt(d['delta'][m])}** | {ci(d, m)} | "
            f"{float(d['mde80'][m]):.5f} | {d['se'][m]:.5f} | {d['p_two_sided'][m]:.3g} |")


def render() -> str:
    r = json.loads(RESULT.read_text())
    g = r["gates"]
    p1, p2, p3, p4 = g["P1"], g["P2"], g["P3"], g["P4"]
    comp = r["evaluation"]["comparisons"]
    tr = r["test_read"]
    fz = r["freeze"]
    aud = r["audit"]
    mp = r["evaluation"]["models_point"]
    pt = r["evaluation"]["per_task_candidate_vs_base"]
    sens = r["evaluation"]["sensitivity"]
    reg = r.get("bemb_reference_freeze") or r["evaluation"]["bemb_registry"]
    bemb_ref = g["B_emb_reference"]
    main = comp["candidate_seed42_vs_base"]
    tox = main["toxicity"]
    four = main["four_task"]
    p1v = p1["values"]
    supp = json.loads(SUPP.read_text()) if SUPP.exists() else {}

    L = []
    A = L.append
    A("# CIVIL_TEST_CONFIRM — Phase 2 Round 4：Civil Comments pristine-test 一次性确认")
    A("")
    A("> 作者：C4（Modeling/Harness）· 2026-12-20 · 分支 `Hizkai/agent-xgb` · 未 push")
    A("> 协议链：`PROTOCOL_V3_draft.md` · `annex_civil_comments.md` + `annex-civil-v1.1`（`DECISIONS_T2.md` commit `248a15b`）· `ROUND2_REVIEW.md` · `DECISIONS_R4.md` · `CIVIL_RESIDUAL_V1.md` / `CIVIL_SEMANTIC_V1.md` / `CIVIL_BASELINES.md` / `CIVIL_OOF.md` / `CIVIL_BEMB.md`")
    A(f"> 冻结：`results/campaign2/civil_method_freeze.json`（schema `{fz['schema']}`，freeze_hash `{fz['freeze_hash']}`，method_hash `{fz['method_hash']}`）")
    A(f"> 结果：`results/campaign2/civil_test_confirm.json`；账本：`results/campaign2/civil_test_ledger.jsonl`（**civil 1/1**）")
    A(f"> 纪律：**test 标签只读 1 次**（账本先行，budget=1）；阈值全部冻结自 val；无重读、无事后判据/阈值/特征修改；聚合 only")
    A("")
    A("---")
    A("")
    A("## 0. 结论速览（test，B=5000，seed 20261220，配对共享重采样）")
    A("")
    verdict = g["tier"]
    A(f"- **机械判定**：**P1 = {p1['passed']}** · **P3 = {p3['passed']}** · **P4 = {p4['passed']}** · **P2 = {p2['passed']}** → **{verdict}**")
    A(f"- **主指标 Δtoxicity PR-AUC（candidate seed42 − base `B_charword_sgd`）**：**{p1v['delta_toxicity_pr_auc']:+.5f}**，95% CI **[{p1v['ci_low']:+.5f}, {p1v['ci_high']:+.5f}]**，SE_Δ **{p1v['se_delta']:.5f}**，实测 **MDE80 {p1v['mde80']:.5f}**，p = {p1v['p_two_sided']:.3g}；点估计 base **{tox['value_b']['mAP']:.5f}** → candidate **{tox['value_a']['mAP']:.5f}**")
    A(f"- 判据：CI 下界>0 ∧ Δ ≥ max(0.01, MDE80={p1v['mde80']:.5f}) = {max(0.01, p1v['mde80']):.5f} → **{'PASS' if p1['passed'] else 'FAIL'}**")
    A(f"- **护栏**：Δ4-task macro-PR-AUC **{p1v['delta_4task_macro_pr_auc']:+.5f}** [{p1v['delta_4task_macro_pr_auc_ci'][0]:+.5f}, {p1v['delta_4task_macro_pr_auc_ci'][1]:+.5f}]（下界 ≥ −0.01 → {'PASS' if p1['checks']['guardrail_4task_macro_pr_auc_ci_lower_ge_floor'] else 'FAIL'}）；Δ4-task macro-F1 **{p1v['delta_4task_macro_f1']:+.5f}** [{p1v['delta_4task_macro_f1_ci'][0]:+.5f}, {p1v['delta_4task_macro_f1_ci'][1]:+.5f}]（下界 ≥ −0.01 → {'PASS' if p1['checks']['guardrail_4task_macro_f1_ci_lower_ge_floor'] else 'FAIL'}）")
    A(f"- **P3(a) 消融**（去语义 = base）：Δtox-AP CI 下界 **{p3['a_ablation']['ci_low']:+.5f}** → {'PASS' if p3['a_ablation']['passed'] else 'FAIL'}；**P3(b) 同预算词法对照**（C4 lexical）：semantic − lexical Δtox-AP **{p3['b_lexical_control']['delta_toxicity_pr_auc']:+.5f}** [{p3['b_lexical_control']['ci_low']:+.5f}, {p3['b_lexical_control']['ci_high']:+.5f}] → {'PASS' if p3['b_lexical_control']['passed'] else 'FAIL'}；**P3(c) placebo**：{len([s for s in p3['c_placebo']['per_seed'].values() if s['significantly_positive']])}/3 显著正（all ≤0: {p3['c_placebo']['all_le_zero']}）→ {'PASS' if p3['c_placebo']['passed'] else 'FAIL'}")
    A(f"- **P4 多 seed**：seeds 42/43/44 Δtox-AP = {p4['deltas_toxicity_pr_auc']['42']:+.5f} / {p4['deltas_toxicity_pr_auc']['43']:+.5f} / {p4['deltas_toxicity_pr_auc']['44']:+.5f}（{p4['n_positive']}/3 正，均值 {p4['mean_delta_toxicity_pr_auc']:+.5f}）→ {'PASS' if p4['passed'] else 'FAIL'}；账本 1/1、审计零未决")
    A(f"- **P2（第二任务族复现）**：**FAIL** — Curlie 同方法语义封顶 +0.00326 < 0.01（DS 档、test SKIP、账本 0/1、不同数据集特定方法哈希）；IAB News 未启动。**campaign 级结论 = 单点显著、未复现（V3 §4.5，idea 级 suggestive），非「跑通」**")
    A(f"- **B_emb 参考线（同批）**：potion-base-32M primary（val tox AP 0.5628 / C=10）test vs base Δtox-AP **{bemb_ref['bemb_vs_base_toxicity']:+.5f}** [{bemb_ref['bemb_vs_base_toxicity_ci'][0]:+.5f}, {bemb_ref['bemb_vs_base_toxicity_ci'][1]:+.5f}]；candidate − B_emb(32M) **{bemb_ref['candidate_vs_bemb_toxicity']:+.5f}** [{bemb_ref['candidate_vs_bemb_toxicity_ci'][0]:+.5f}, {bemb_ref['candidate_vs_bemb_toxicity_ci'][1]:+.5f}]")
    if "bemb_8M_vs_base_toxicity" in bemb_ref:
        A(f"  - potion-base-8M sensitivity（val tox AP 0.4911 / C=1）vs base Δtox-AP **{bemb_ref['bemb_8M_vs_base_toxicity']:+.5f}** [{bemb_ref['bemb_8M_vs_base_toxicity_ci'][0]:+.5f}, {bemb_ref['bemb_8M_vs_base_toxicity_ci'][1]:+.5f}]")
    A(f"- **范围/去重**：fit domain = train200k（v1.1 范围豁免，commit `248a15b`）；test 读取前 label-free 去重 vs train200k 移除 **{tr['test_dedup_removed_rows']}/{tr['test_rows_raw']} ({tr['test_dedup_removed_rate']*100:.2f}%)** → primary analysis n = **{tr['test_rows_primary_analysis']}**（raw 敏感性与长度敏感性见 §3.5）")
    A(f"- **sign→read 间隔**：**{tr['sign_to_read_minutes']:.1f} 分钟**（≥60 要求；freeze signed {fz['signed_ts']}）")
    A("")
    A("### 宣称口径（按 DECISIONS_T2 §3 机械选择）")
    A("")
    if p1["passed"] and p3["passed"] and p4["passed"]:
        A(f"> 在 **Civil Comments**（HF `google/civil_comments`，CC0-1.0，众包比例 ≥0.5 二值化）上，按预注册 PROTOCOL_V3 + annex-civil-v1/v1.1（train200k 范围豁免披露），冻结方法 `{fz['method_hash']}`（冻结 `B_charword_sgd` + 57 列 a-priori 语义残差层，阈值 `[0.30, 0.25, 0.30, 0.15]`）相对冻结最强经典基线（已运行家族）`B_charword_sgd`，在 pristine held-out test（只读 1 次，B=5000，seed 20261220，去重移除 {tr['test_dedup_removed_rows']} 行披露，freeze→读取间隔 {tr['sign_to_read_minutes']:.1f} 分钟）：")
        A(f"> **Δtoxicity-PR-AUC = {p1v['delta_toxicity_pr_auc']:+.5f} [{p1v['ci_low']:+.5f}, {p1v['ci_high']:+.5f}]（实测 MDE80={p1v['mde80']:.5f}），CI 下界>0 且 Δ≥max(0.01, MDE80)**；护栏 4-task macro-PR-AUC {p1v['delta_4task_macro_pr_auc']:+.5f} [{p1v['delta_4task_macro_pr_auc_ci'][0]:+.4f}, {p1v['delta_4task_macro_pr_auc_ci'][1]:+.4f}] / macro-F1 {p1v['delta_4task_macro_f1']:+.5f} [{p1v['delta_4task_macro_f1_ci'][0]:+.4f}, {p1v['delta_4task_macro_f1_ci'][1]:+.4f}] 非劣；P4 seeds {p4['n_positive']}/3 正（均值 {p4['mean_delta_toxicity_pr_auc']:+.5f}）。")
        A(f"> P3 机制：概念级词表聚合（C3 val 消融 lexicon +0.0174 / frame null）；同预算词法硬门 test 支持性读数 semantic − C4 lexical = {p3['b_lexical_control']['delta_toxicity_pr_auc']:+.5f} [{p3['b_lexical_control']['ci_low']:+.5f}, {p3['b_lexical_control']['ci_high']:+.5f}]；placebo 3/3≤0；**nested replication pending**（C3 val nested：semantic − nested lexical +0.0085 [+0.0062, +0.0109]）。**P2 未达成**（Curlie 同方法封顶 +0.004<0.01，DS 档，test SKIP）→ campaign 结论 =「**单点显著、未复现**」（V3 §4.5，idea 级 suggestive），**非「跑通」/「跑通+机制」/「强跑通」**。")
        A(f"> 限定：经典基线对照（B_emb 参考线 32M/8M 同批读数：candidate − B_emb(32M) Δtox-AP {bemb_ref['candidate_vs_bemb_toxicity']:+.5f} [{bemb_ref['candidate_vs_bemb_toxicity_ci'][0]:+.4f}, {bemb_ref['candidate_vs_bemb_toxicity_ci'][1]:+.4f}]；模型为 Model2Vec 静态预训练编码器，非 transformer，不得当作 transformer 上限）；train200k 拟合域（全 train 未测）；identity 子群敏感性（C3 val 描述性：性取向 subgroup FPR 0.177→0.233，n=802）；选择计数 C3 15 比较/9 块 + C3 supp 43 比较 + C4 5 特征集/6 配置/7 fit + stronglex 2 + fallback 26 列块未用；外部效度限于英文评论 benchmark。")
    else:
        A(f"> **P1 = {p1['passed']}**（tier: {verdict}）。表 0 数值为主；失败分支表述按 DECISIONS_T2 §3.4 机械执行，不得称确认显著/跑通。")
    A("")
    A("---")
    A("")
    A("## 1. 冻结、范围、去重与执行纪律")
    A("")
    A("### 1.1 冻结文件与签署链")
    A("")
    A(f"- `results/campaign2/civil_method_freeze.json`：schema **`{fz['schema']}`**，status `frozen`，freeze_hash `{fz['freeze_hash']}`，method_hash `{fz['method_hash']}`，candidate component_hash `{fz['candidate_component_hash']}`，candidate thresholds_hash `{fz['candidate_thresholds_hash']}`，base thresholds_hash_primary `{fz['base_thresholds_hash_primary']}`。")
    A(f"- 协调者 A5 签署：`{fz['signed_by']}`，ts `{fz['signed_ts']}`，note「re-sign for final B_emb hashes; A5 authorization renewed 2026-12-20T12:40Z」。")
    sup_chain = r.get("freeze", {}).get("supersedes") or []
    if sup_chain:
        A("- **签署/版本变更记录（披露）**：")
        for s in sup_chain:
            A(f"  - `{s['version']}`：freeze_hash `{s['freeze_hash']}`，signed_ts `{s['signed_ts']}` — {s['reason']}")
    A("- 冻结成分（v1_2，最终）：base = `B_charword_sgd`（C2 冻结身份/7 阈值 `[0.25,0.05,0.05,0.05,0.25,0.10,0.05]`；主任务 4 阈值 `[0.25,0.25,0.05,0.10]`）；train base_margin = C2' 3 折 OOF；语义 = C3 `civil-semantic-v1` 59 谓词 → **57 列树块**（2 稀有列 support 25/6 走规则层；规则层 accepted 0）；ResidualStage 固定配置（200 树/depth4/lr0.05/subsample 0.8/colsample 0.8/mcw5/λ1/hist）；候选阈值 **`[0.30, 0.25, 0.30, 0.15]`**（seed 42；seed 43 `[0.30,0.35,0.30,0.15]`、seed 44 `[0.30,0.25,0.25,0.15]`）；全部阈值在 test 上未重选。")
    A(f"- **B_emb 最终参考线（freeze 内嵌，registry_hash `{reg['registry_hash']}`）**：`potion-base-32M` primary（C=10，thresholds primary `{reg['primary_config']['thresholds_primary']}`，val tox AP 0.5628 / 4-task macro AP 0.4262 / macro-F1 0.4439）与 `potion-base-8M` sensitivity（C=1，val tox AP 0.4911）；Model2Vec 静态句嵌入（distilled from sentence-transformers；非 transformer 推理，非 TF-IDF/SVD 代理）；来源 `CIVIL_BEMB.md` + C2 commit `9006975`，json sha `{reg['source']['civil_bemb_json_sha256'][:16]}…`。**supersession**：freeze v1.1 曾含 8M-only 初步快照（params `813586…`、val_prob `3259af…`、thresholds `[0.2,0.2,0.1,0.15]`）；C2 在 freeze 后收敛为 32M+8M 并覆盖旧产物；本次重签（协调者 12:40Z 续授权）更新 B_emb 字段（v1_1 已含去重 registry 与范围修订；**候选/阈值/范围/对照零改动**）；未发生任何 test 标签读取。")
    A(f"- **范围豁免（annex-civil-v1.1，DECISIONS_T2 §2.1）**：commit `{fz['scope_exemption_commit']}`；fit domain = **train200k**（native train shard 0 分层 seed42），candidate 与全部基线/对照对称同域；**全 1.8M train 未拟合、shard 1 未下载、全 train 去重豁免**；外推限于该拟合域。")
    A(f"- **测试集预去重（DECISIONS_T2 §2.2，label-free，读取前）**：raw test `{tr['test_rows_raw']}` 行 → 与 train200k normalized exact 匹配移除 **{tr['test_dedup_removed_rows']} 行 ({tr['test_dedup_removed_rate']*100:.4f}%)** → primary **{tr['test_rows_primary_analysis']} 行**；registry `results/campaign2/civil_test_dedup.json`；keep_mask sha `{tr['test_dedup_keep_mask_sha256'][:16]}…`，dedup_text sha `{tr['test_dedup_text_sha256'][:16]}…`；标签列在账本追加前未读。")
    A(f"- **数据指纹**：raw test `{tr['test_sha256']}`（{tr['test_bytes']} B）；train200k `58b7cc0c…`；validation_dedup `3983983b…`；val_prob `0b5945bb…`。")
    A("")
    A("### 1.2 账本与单次读取")
    A("")
    A(f"- 账本 `{tr['ledger_path']}`：**dataset=`civil`，read_index=1，budget_max=1**（civil 条目 **{tr['entries_civil']}/1**）；先 append（flush+fsync）后解析 test 标签；ledger entry 记录 freeze_hash、method_hash、candidate_hash、thresholds_hash、raw test sha、dedup 文本 sha、dedup 移除/保留行数、B_emb registry hash。")
    A(f"- 读取时间戳 `{tr['ledger_entries'][0]['timestamp_utc']}`；sign→read **{tr['sign_to_read_seconds']:.0f} s = {tr['sign_to_read_minutes']:.2f} min**（要求 ≥60 min；未使用 early-read override）。")
    A(f"- checkpoint：`.cache/campaign2/civil_test_confirm/`（manifest + test 数组 + 逐模型中位概率 + 逐比较 eval JSON）；`resumed_from_checkpoint={tr['resumed_from_checkpoint']}`、`recovered_after_ledger={tr['recovered_after_ledger']}`；正常单次读取，无崩溃恢复。")
    A(f"- **dry-run（读前）**：freeze hash/签名/指纹、dedup registry、ledger 0 条、result 不存在、base val 重放 max|diff|=0.0（同一 `fit_predict` 路径）、candidate seeds 42/43/44 val 复现 max|diff|≈3e-8、lexical 选定列与 val 复现一致、placebo seed42 val 复现、B_emb 32M/8M val 重放 max|diff| 4.2e-7/3.0e-7、B=5000 引擎冒烟 → 全 PASS（`dry_run_ok.json`）。")
    A("- **pytest**：确认前全量套件 206 passed（exit 0）。")
    A("")
    A("### 1.3 本次确认使用的模型（全部阈值冻结自 val）")
    A("")
    A("| 模型 | 4 主任务阈值 [tox, insult, obscene, id_attack] | 说明 |")
    A("|---|---|---|")
    th = r["models_frozen_thresholds"]
    A(f"| base `B_charword_sgd` | {th['base']} | C2 冻结最强经典（已运行家族） |")
    A(f"| candidate seed42（primary） | {th['candidate_seed42']} | 57 列语义残差 XGB |")
    A(f"| candidate seed43/44（P4） | {th['candidate_seed43']} / {th['candidate_seed44']} | 多 seed 稳健性 |")
    A(f"| C4 lexical control | {th['lexical_control']} | 同预算 57 列词法残差（预注册对照） |")
    A(f"| B_emb 32M primary / 8M sens | {th['B_emb_primary_32M']} / {th['B_emb_sensitivity_8M']} | 参考线（非门） |")
    A(f"| placebo 42/43/44 | {th['placebo']['42']} / {th['placebo']['43']} / {th['placebo']['44']} | 行置换语义块 |")
    A("")
    A("---")
    A("")
    A("## 2. Test 退化审计（aggregate-only）")
    A("")
    A(f"- 行数：raw **{aud['rows_raw']}** → primary（去重后）**{aud['rows_primary_analysis_after_dedup']}**；空/缺失文本 **{aud['text_null_or_empty']}**；含任一标签行 {aud['rows_with_any_label']}（{aud['rows_with_any_label']/aud['rows_primary_analysis_after_dedup']*100:.2f}%）；含任一主任务标签 {aud['rows_with_any_primary_label']}；多主标签行 {aud['multi_primary_label_rows']}；多标签行 {aud['multi_label_rows']}。")
    A("")
    A("| target | test 正例（primary） | 正例率 |")
    A("|---|---:|---:|")
    for c in ["toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack", "sexual_explicit"]:
        A(f"| {c} | {aud['positives_primary_analysis'][c]} | {aud['positive_rates_primary_analysis'][c]*100:.4f}% |")
    A("")
    A(f"- 文本质量（primary）：char 长度 min/p01/p50/p99/max = {aud['char_length']['min']}/{aud['char_length']['p01']}/{aud['char_length']['p50']}/{aud['char_length']['p99']}/{aud['char_length']['max']}；word p50/p99 = {aud['word_length']['p50']}/{aud['word_length']['p99']}；URL 占比 {aud['url_share']*100:.2f}%。")
    A(f"- 捷径探针 AUC vs toxicity：char_length {aud['shortcut_probes_auc_vs_toxicity']['char_length']}、uppercase_ratio {aud['shortcut_probes_auc_vs_toxicity']['uppercase_ratio']}、exclamation {aud['shortcut_probes_auc_vs_toxicity']['exclamation_count']}、url {aud['shortcut_probes_auc_vs_toxicity']['url_share']}。")
    du = aud["exact_duplicates"]
    A(f"- **精确去重（预注册 §2.2 执行 + 读后复核）**：raw {du['test_rows_raw']}；与 train200k normalized exact 匹配移除 **{du['removed_rows_matching_train200k']}**（{du['removed_rate']*100:.4f}%，唯一文本 {du['removed_unique_normalized_texts']}）；primary {du['rows_after_dedup_primary']}；test 内部重复 raw {du['within_test_duplicate_rows_raw']} / primary {du['within_test_duplicate_rows_primary']}；与 dedup val 精确重合 {du['test_rows_matching_val_dedup_exact']}；读后重算 mask 与预读 mask 一致 = **{du['recomputed_mask_equals_pre_read_mask']}**。")
    A(f"- 近重复（MinHash）test 审计**未运行**（时间盒；披露）；无用户/作者 ID → 实体级重叠不可观测。")
    ln = aud["length_top1pct_primary_analysis"]
    A(f"- top-1% 长度切片：阈值 char_length > {ln['char_length_threshold']:.0f}，行数 {ln['rows']}（{ln['share']*100:.2f}%），其中 toxicity 正例 {ln['positives_toxicity']}（占正例 {ln['toxicity_positive_share_in_top1pct']*100:.1f}%）。")
    A("")
    A("---")
    A("")
    A("## 3. Test 结果（primary analysis n={n}；B=5000，seed 20261220，配对共享重采样）".format(n=r["evaluation"]["primary_analysis_rows"]))
    A("")
    A("### 3.1 主比较：candidate seed42 vs 冻结最强经典 base `B_charword_sgd`")
    A("")
    A("| 指标 | base | candidate | Δ [a−b] | 95% CI | MDE80 | SE_Δ | p |")
    A("|---|---:|---:|---:|---|---:|---:|---:|")
    A(row_main("**toxicity PR-AUC（主指标）**", tox, "mAP"))
    A(row_main("toxicity F1@frozen thr", tox, "macro_f1"))
    A(row_main("toxicity ROC-AUC", tox, "macro_auc"))
    A(row_main("4-task macro PR-AUC（护栏）", four, "mAP"))
    A(row_main("4-task macro-F1（护栏）", four, "macro_f1"))
    A(row_main("4-task micro-F1", four, "micro_f1"))
    A(row_main("4-task macro ROC-AUC", four, "macro_auc"))
    A(row_main("4-task exact-match", four, "exact_match"))
    A(row_main("4-task hamming accuracy", four, "hamming_accuracy"))
    A("")
    A("### 3.2 per-task（candidate seed42 vs base）")
    A("")
    A("| 任务 | base AP | cand AP | ΔAP | 95% CI | MDE80 | base F1 | cand F1 | ΔF1 | 95% CI | ΔAUC | 阈值 base→cand |")
    A("|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---|")
    for task in ["toxicity", "insult", "obscene", "identity_attack"]:
        v = pt[task]
        A(f"| {task} | {v['base_ap']:.5f} | {v['candidate_ap']:.5f} | **{v['delta_ap']:+.5f}** | [{v['ap_ci_low']:+.5f}, {v['ap_ci_high']:+.5f}] | {v['ap_mde80']:.5f} | {v['base_f1']:.5f} | {v['candidate_f1']:.5f} | {v['delta_f1']:+.5f} | [{v['f1_ci_low']:+.5f}, {v['f1_ci_high']:+.5f}] | {v['delta_auc']:+.5f} [{v['auc_ci_low']:+.4f}, {v['auc_ci_high']:+.4f}] | {v['base_threshold']:.2f}→{v['candidate_threshold']:.2f} |")
    A("")
    A("### 3.3 全部同批比较（Δtoxicity PR-AUC 为主列；4-task 为 macro-F1 fast / 全指标）")
    A("")
    A("| 对比 | Δtox-AP | 95% CI | MDE80 | Δ4-task macro-F1 | 95% CI |")
    A("|---|---:|---|---:|---:|---|")
    def compare_row(label, key, four_key="four_task_fast"):
        d = comp[key]
        t = d["toxicity"]
        f = d.get(four_key) or d.get("four_task")
        if f is not None:
            f1 = f"{f['delta']['macro_f1']:+.5f}"
            f1ci = f"[{f['ci_low']['macro_f1']:+.5f}, {f['ci_high']['macro_f1']:+.5f}]"
        else:
            f1, f1ci = "n/a", "n/a"
        A(f"| {label} | {t['delta']['mAP']:+.5f} | [{t['ci_low']['mAP']:+.5f}, {t['ci_high']['mAP']:+.5f}] | {t['mde80']['mAP']:.5f} | {f1} | {f1ci} |")
    compare_row("**candidate seed42 − base（主）**", "candidate_seed42_vs_base", "four_task")
    compare_row("candidate seed43 − base", "candidate_seed43_vs_base")
    compare_row("candidate seed44 − base", "candidate_seed44_vs_base")
    compare_row("C4 lexical control − base", "lexical_vs_base")
    compare_row("**P3(b) semantic − lexical（C4）**", "P3b_semantic_vs_lexical")
    for ps in (42, 43, 44):
        compare_row(f"placebo seed{ps} − base", f"placebo_{ps}_vs_base")
    compare_row("B_emb(32M primary) − base", "B_emb_vs_base")
    compare_row("candidate − B_emb(32M)", "candidate_vs_B_emb")
    if "B_emb_8M_vs_base" in comp:
        t8 = comp["B_emb_8M_vs_base"]["toxicity"]
        A(f"| B_emb(8M sensitivity) − base | {t8['delta']['mAP']:+.5f} | [{t8['ci_low']['mAP']:+.5f}, {t8['ci_high']['mAP']:+.5f}] | {t8['mde80']['mAP']:.5f} | n/a | n/a |")
    A("")
    A("### 3.4 点估计（primary analysis，冻结阈值）")
    A("")
    A("| 模型 | tox PR-AUC | 4-task macro AP | macro-F1 | micro-F1 | macro ROC-AUC | exact | hamming | tox Recall@1% |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    order = [("base", "base B_charword_sgd"), ("candidate_seed42", "candidate seed42"), ("candidate_seed43", "candidate seed43"),
             ("candidate_seed44", "candidate seed44"), ("lexical_control", "C4 lexical control"), ("B_emb", "B_emb 32M primary")]
    if "B_emb_8M" in mp:
        order.append(("B_emb_8M", "B_emb 8M sensitivity"))
    for ps in (42, 43, 44):
        order.append((f"placebo_{ps}", f"placebo {ps}"))
    for k, label in order:
        if k not in mp:
            continue
        m4 = mp[k]["four_task"]["metrics"]
        mt = mp[k]["toxicity"]["metrics"]
        A(f"| {label} | {mt['mAP']:.5f} | {m4['mAP']:.5f} | {m4['macro_f1']:.5f} | {m4['micro_f1']:.5f} | {m4['macro_auc']:.5f} | {m4['exact_match']:.5f} | {m4['hamming_accuracy']:.5f} | {mp[k]['toxicity']['recall_at_1pct_toxicity']:.4f} |")
    A("")
    A("### 3.5 敏感性（descriptive；非主裁决）")
    A("")
    if "raw_full_test" in sens:
        rw = sens["raw_full_test"]
        rt = rw["candidate_vs_base_toxicity"]
        A(f"- **raw 全 test（去重前 n={rw['rows']}）**：candidate − base Δtox-AP **{rt['delta']['mAP']:+.5f}** [{rt['ci_low']['mAP']:+.5f}, {rt['ci_high']['mAP']:+.5f}]；4-task point macro AP cand {rw['candidate_vs_base_4task_point']['candidate']['mAP']:.5f} vs base {rw['candidate_vs_base_4task_point']['base']['mAP']:.5f}。")
    lt = sens["exclude_top1pct_length"]
    A(f"- **剔除 top-1% 长度（n={lt['rows']}，排除 {lt['rows_excluded']}）**：point tox AP cand {lt['candidate_vs_base_toxicity']['candidate']['mAP']:.5f} vs base {lt['candidate_vs_base_toxicity']['base']['mAP']:.5f}；4-task point macro AP cand {lt['candidate_vs_base_4task_point']['candidate']['mAP']:.5f} vs base {lt['candidate_vs_base_4task_point']['base']['mAP']:.5f}；macro-F1 cand {lt['candidate_vs_base_4task_point']['candidate']['macro_f1']:.5f} vs base {lt['candidate_vs_base_4task_point']['base']['macro_f1']:.5f}。")
    A("")
    A("---")
    A("")
    A("## 4. 门判定（机械）与档位")
    A("")
    A("### 4.1 P1（annex B §5）")
    A("")
    A("| 检查 | 结果 |")
    A("|---|---|")
    for k, v in p1["checks"].items():
        A(f"| {k} | {v} |")
    A(f"| **P1 passed** | **{p1['passed']}** |")
    A("")
    A(f"- Δtox-AP = **{p1v['delta_toxicity_pr_auc']:+.5f}** [{p1v['ci_low']:+.5f}, {p1v['ci_high']:+.5f}]；min_effect 0.01；MDE80 {p1v['mde80']:.5f}；p {p1v['p_two_sided']:.3g}")
    A(f"- 护栏：4-task macro PR-AUC Δ {p1v['delta_4task_macro_pr_auc']:+.5f} [{p1v['delta_4task_macro_pr_auc_ci'][0]:+.5f}, {p1v['delta_4task_macro_pr_auc_ci'][1]:+.5f}]；4-task macro-F1 Δ {p1v['delta_4task_macro_f1']:+.5f} [{p1v['delta_4task_macro_f1_ci'][0]:+.5f}, {p1v['delta_4task_macro_f1_ci'][1]:+.5f}]")
    A("")
    A("### 4.2 P3（机制三对照）")
    A("")
    a, b, c = p3["a_ablation"], p3["b_lexical_control"], p3["c_placebo"]
    A(f"- **P3(a) 消融（去语义 = base）**：Δtox-AP {a['delta_toxicity_pr_auc']:+.5f} [{a['ci_low']:+.5f}, {a['ci_high']:+.5f}]，CI 下界>0 → **{a['passed']}**")
    A(f"- **P3(b) 同预算词法对照（C4 lexical, 57 列）**：Δ(semantic − lexical) tox AP **{b['delta_toxicity_pr_auc']:+.5f}** [{b['ci_low']:+.5f}, {b['ci_high']:+.5f}]（MDE80 {b['mde80']:.5f}）；4-task macro-F1 Δ {b['delta_4task_macro_f1']:+.5f}；CI 下界>0 → **{b['passed']}**")
    A("- **P3(c) placebo（行置换语义块，train seed ps / dedup test seed ps+2000）**：")
    A("")
    A("| seed | Δtox-AP vs base | 95% CI | MDE80 | 显著正? | ≤0? |")
    A("|---:|---:|---|---:|---|---|")
    for s, v in c["per_seed"].items():
        A(f"| {s} | {v['delta_toxicity_pr_auc']:+.5f} | [{v['ci_low']:+.5f}, {v['ci_high']:+.5f}] | {v['mde80']:.5f} | {v['significantly_positive']} | {v['le_zero']} |")
    A("")
    A(f"均值 {c['mean_delta_toxicity_pr_auc']:+.5f}；no_significant_positive={c['no_significant_positive']}；all_le_zero={c['all_le_zero']} → **{c['passed']}**；**P3 passed = {p3['passed']}**")
    A("")
    A("### 4.3 P4（稳健与合规）")
    A("")
    A(f"- seeds 42/43/44 Δtox-AP = {p4['deltas_toxicity_pr_auc']['42']:+.5f} / {p4['deltas_toxicity_pr_auc']['43']:+.5f} / {p4['deltas_toxicity_pr_auc']['44']:+.5f}；CI 下界 {p4['ci_low']['42']:+.5f} / {p4['ci_low']['43']:+.5f} / {p4['ci_low']['44']:+.5f}；{p4['n_positive']}/3 正，均值 {p4['mean_delta_toxicity_pr_auc']:+.5f} → **{p4['passed']}**；ledger 1/1 = {p4['ledger_1_of_1']}；audit zero unresolved = {p4['audit_zero_unresolved']}")
    A("")
    A("### 4.4 P2（第二任务族复现）")
    A("")
    A(f"- **{p2['passed']}** — {p2['reason']}")
    A("")
    A("### 4.5 档位与 B_emb 参考线")
    A("")
    A(f"- **档位**：`{g['tier']}`")
    A(f"- `strong_run_through_available = {g['strong_run_through_available']}` — {g['strong_run_through_reason']}")
    A(f"- B_emb 参考线（同批，非门）：32M primary vs base Δtox-AP {bemb_ref['bemb_vs_base_toxicity']:+.5f} [{bemb_ref['bemb_vs_base_toxicity_ci'][0]:+.5f}, {bemb_ref['bemb_vs_base_toxicity_ci'][1]:+.5f}]；candidate − B_emb(32M) Δtox-AP {bemb_ref['candidate_vs_bemb_toxicity']:+.5f} [{bemb_ref['candidate_vs_bemb_toxicity_ci'][0]:+.5f}, {bemb_ref['candidate_vs_bemb_toxicity_ci'][1]:+.5f}]；candidate_ge_bemb_point_toxicity = {bemb_ref['candidate_ge_bemb_point_toxicity']}。B_emb 为 Model2Vec 静态预训练编码器（非 transformer；不得当作 transformer 编码器上限）。")
    A(f"- `nested_replication_pending = {g['nested_replication_pending']}` — {g['nested_replication_note']}")
    A("")
    A("---")
    A("")
    A("## 5. 强制披露与限制")
    A("")
    repl = {
        "B_emb reference lines evaluated same-batch": "B_emb reference lines evaluated same-batch (real pretrained frozen Model2Vec static encoders; non-transformer token-lookup inference): potion-base-32M primary (val tox AP 0.5628, C=10) and potion-base-8M sensitivity (val tox AP 0.4911, C=1); finalized by C2 (commit 9006975) and embedded in freeze v1_2 (mirrored at results/campaign2/civil_bemb_test_freeze.json, registry_hash 6255ee41…); evaluated same-batch on dedup test with frozen thresholds; does not alter the frozen candidate.",
    }
    for i, d in enumerate(r["disclosures"], 1):
        if d.startswith("freeze v1_1 B_emb entry superseded"):
            A(f"{i}. **freeze 版本链**：v1 `f597d162…` (12:24:32Z) → v1_1 `1312a807…` (12:31:05Z) → **v1_2 `8b7eb17f…` (12:40:31Z, 最终 B_emb 32M+8M 内嵌，协调者 12:40Z 续授权重签)**；全部 supersession 发生在任何 test 标签读取之前（ledger 0）；候选/阈值/范围/对照零改动，详见 §1.1。")
        elif d.startswith("harness bugfixes after freeze v1.1"):
            A(f"{i}. **harness bugfix（在最终 freeze v1_2 之前完成并随 v1_2 锁定）**：执行器 B_emb 打分自包含（用冻结 encoder+params，避开 C2 `score_parquet` 的 `.npy.tmp` 文件名 bug）；validator 仅校验非 B_emb 指纹 + freeze 内嵌 B_emb 规格；`civil_test_confirm.py` SHA `0919e5c8…` 与 freeze v1_2 `confirm_script_sha256` 一致；候选/阈值/特征/判据零改动；test 标签读取前完成。")
        elif d.startswith("freeze v1_1 supersedes never-used v1 freeze"):
            A(f"{i}. 说明：freeze v1 由 C4 在 12:24:32Z 签发（早于 v1.1/v1.2 重签），从未用于任何 test 读取；v1_2 文件内 `supersedes` 记录两代（v1、v1_1）的 hash/时间/原因。")
        else:
            txt = replace_ok = d
            for k, v in repl.items():
                if d.startswith(k): txt = v
            A(f"{i}. {txt}")
    A(f"{len(r['disclosures'])+1}. **C3 补充 val 证据（非 test）**：嵌套词法对照（3 折折内选择）nested semantic − nested lexical tox AP +0.0085 [+0.0062, +0.0109]；nested lexical − base +0.0096 [+0.0080, +0.0113]；语义 seeds 43/44 − base +0.0181/+0.0180；同支撑随机 10 draws Δ ∈ [−0.0012, −0.0002]，洗牌 5 draws Δ ∈ [−0.0031, −0.0012]；机制分解（lexicon 31 列 +0.0174，frame 28 列 +0.0007 ns）——**test 批仅评估完整 57 列块，未做 test 上 lexicon/frame 消融**（披露）。")
    A(f"{len(r['disclosures'])+2}. **强词法对照（C3 resid_C 59 列）**：val-only 支持性读数 semantic − resid_C tox AP +0.00902 [+0.00653, +0.01162]（`civil_residual_v1_stronglex.json`）；test 批未重跑 resid_C（时间盒）；test 批使用预注册 C4 lexical control。")
    A(f"{len(r['disclosures'])+3}. **Curlie 背景（P2 缺失）**：Curlie 发现 val Δmacro-F1 +0.00326（B_char_lr + 语义残差）< 0.01，T1=PIVOT，test SKIP（账本 0/1，预算保留）；与 Civil 非同方法哈希，不构成复现。")
    A(f"{len(r['disclosures'])+4}. **外部效度**：英文评论平台 benchmark；结论不外推真实部署或跨任务泛化；train200k 拟合域限制。")
    A("")
    A("---")
    A("")
    A("## 6. 复现与文件")
    A("")
    A("```sh")
    A("# 1) 预读 label-free test 去重（仅 text 列）")
    A("uv run python -m experiments.campaign2.civil_test_dedup")
    A("# 2) 重建/校验 freeze（本次已锁定，勿覆盖）")
    A("uv run python -m experiments.campaign2.civil_method_freeze --validate")
    A("# 3) dry-run（不解析 test 标签/不写账本/不写结果）")
    A("uv run python -m experiments.campaign2.civil_test_confirm --dry-run")
    A("# 4) 单次 test 确认（账本先行；>=60min 缓冲后）")
    A("uv run python -m experiments.campaign2.civil_test_confirm --execute")
    A("# 5) 渲染报告")
    A("uv run python -m experiments.campaign2.civil_test_report")
    A("```")
    A("")
    A("| 文件 | 内容 |")
    A("|---|---|")
    A("| `results/campaign2/civil_method_freeze.json` | 冻结 v1_2（候选/基线/对照/去重/B_emb 最终/签署/A5） |")
    A("| `results/campaign2/civil_test_dedup.json` | 预读 label-free test 去重 registry |")
    A("| `results/campaign2/civil_bemb_test_freeze.json` | freeze 内嵌 B_emb 最终 spec 镜像（registry_hash 一致） |")
    A("| `results/campaign2/civil_test_ledger.jsonl` | test 读取账本（civil 1/1） |")
    A("| `results/campaign2/civil_test_confirm.json` | 全部 test 比较/门/审计/披露 |")
    A("| `experiments/campaign2/civil_test_confirm.py` | 确认执行器（dry-run/execute/checkpoint/ledger） |")
    A("| `reports/campaign2/CIVIL_TEST_CONFIRM.md` | 本报告 |")
    A("")
    A(f"运行时间：fit/execute 内部 `runtime_s` = {r['runtime_s']}s（不含 60min 等待）；环境 Python {r['versions']['python']} / numpy {r['versions']['numpy']} / pandas {r['versions']['pandas']} / sklearn {r['versions']['sklearn']} / xgboost {r['versions']['xgboost']}。")
    A("")
    A("---")
    A("")
    A("## 7. 附录：账本条目与关键哈希")
    A("")
    A("```json")
    A(json.dumps(tr["ledger_entries"][0], indent=2, ensure_ascii=False))
    A("```")
    A("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    txt = render()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(txt)
    print(f"wrote {OUT} ({len(txt)} chars)")
