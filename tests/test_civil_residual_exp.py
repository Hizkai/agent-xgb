"""Small unit tests for helpers in experiments.campaign2.civil_residual_exp."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.campaign2 import civil_residual_exp as cx  # noqa: E402


def _sem_frame(n, support=50, seed=0):
    rng = np.random.default_rng(seed)
    cols = {}
    for c in range(6):
        v = np.zeros(n, dtype=np.float32)
        v[:support] = 1.0
        if support < n // 10:
            pass
        else:
            v[support:] = (rng.random(n - support) < 0.05).astype(np.float32)
        cols[f"p{c}"] = v
    F = pd.DataFrame(cols)
    targets = ["toxicity", "insult", "obscene", "identity_attack", "toxicity", "insult"]
    meta = {c: {"target_label": t} for c, t in zip(F.columns, targets)}
    info = {"raw_meta": meta}
    return F, info


def test_build_semantic_block_identity_rare_and_ineligible():
    n = 400
    F_tr, info = _sem_frame(n, support=50)
    # make p2 rare (support 5) and add a non-primary column
    F_tr["p2"] = 0.0
    F_tr.loc[:4, "p2"] = 1.0
    F_tr["p_other"] = np.ones(n, dtype=np.float32)
    info["raw_meta"]["p_other"] = {"target_label": "threat"}
    F_va = F_tr.copy()
    y_tr = np.zeros((n, 4), dtype=np.int8)
    oof = np.full((n, 4), 0.1)
    blk_tr, blk_va, meta = cx.build_semantic_block(F_tr, F_va, info, y_tr, oof)
    assert meta["mode"] == "identity_all_tree_predicates"
    assert meta["n_ineligible_non_primary"] == 1
    assert "p_other" not in blk_tr.columns
    rare_cols = {r["column"] for r in meta["rare_predicates"]}
    assert "p2" in rare_cols
    assert "p2" not in blk_tr.columns
    assert blk_tr.shape[1] == meta["n_tree_predicates"] <= 60
    assert meta["n_tree_predicates"] == 5
    assert list(blk_tr.columns) == list(blk_va.columns)


def test_build_semantic_block_overflow_aggregates_plus_mi():
    n = 600
    rng = np.random.default_rng(1)
    cols = {}
    for c in range(70):
        v = (rng.random(n) < 0.15).astype(np.float32)
        cols[f"q{c}"] = v
    F_tr = pd.DataFrame(cols)
    F_va = F_tr.iloc[:300].reset_index(drop=True).copy()
    targets = [cx.PRIMARY[c % 4] for c in range(70)]
    info = {"raw_meta": {c: {"target_label": t} for c, t in zip(F_tr.columns, targets)}}
    y_tr = (rng.random((n, 4)) < 0.1).astype(np.int8)
    oof = rng.random((n, 4)) * 0.3
    blk_tr, blk_va, meta = cx.build_semantic_block(F_tr, F_va, info, y_tr, oof)
    assert blk_tr.shape[1] == 60
    assert list(blk_tr.columns[:8]) == [
        "agg_toxicity_hit", "agg_toxicity_weight",
        "agg_insult_hit", "agg_insult_weight",
        "agg_obscene_hit", "agg_obscene_weight",
        "agg_identity_attack_hit", "agg_identity_attack_weight",
    ]
    assert len(set(blk_tr.columns)) == 60
    assert list(blk_tr.columns) == list(blk_va.columns)
    assert meta["n_tree_predicates"] == 70
    # determinism
    blk_tr2, _, _ = cx.build_semantic_block(F_tr, F_va, info, y_tr, oof)
    assert list(blk_tr.columns) == list(blk_tr2.columns)
    assert np.array_equal(blk_tr.to_numpy(), blk_tr2.to_numpy())


def test_lexical_control_budget_determinism_and_no_val_leak():
    rng = np.random.default_rng(2)
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    tr = [" ".join(rng.choice(words, size=6)) for _ in range(400)]
    va = [" ".join(rng.choice(words, size=6)) for _ in range(120)]
    text_tr = np.array(tr)
    text_va = np.array(va)
    y_tr = (rng.random((400, 4)) < 0.1).astype(np.int8)
    oof = rng.random((400, 4)) * 0.3
    a_tr, a_va, meta = cx.build_lexical_control(
        text_tr, text_va, y_tr, oof, n_features=8, min_df=2)
    assert a_tr.shape == (400, 8) and a_va.shape == (120, 8)
    assert len(set(a_tr.columns)) == 8
    assert set(np.unique(a_tr.to_numpy())).issubset({0.0, 1.0})
    b_tr, b_va, _ = cx.build_lexical_control(
        text_tr, text_va, y_tr, oof, n_features=8, min_df=2)
    assert list(a_tr.columns) == list(b_tr.columns)
    assert np.array_equal(a_tr.to_numpy(), b_tr.to_numpy())
    # different val texts must not alter selected columns (selection train-only)
    other_va = np.array(["zzz qqq " * 4 for _ in range(120)])
    c_tr, c_va, _ = cx.build_lexical_control(
        text_tr, other_va, y_tr, oof, n_features=8, min_df=2)
    assert list(a_tr.columns) == list(c_tr.columns)
    assert np.array_equal(a_tr.to_numpy(), c_tr.to_numpy())
    assert meta["n_features"] == 8


def _paired(delta, lo, hi, mde=0.001):
    return {
        "delta": {"mAP": delta, "macro_f1": delta},
        "ci_low": {"mAP": lo, "macro_f1": lo},
        "ci_high": {"mAP": hi, "macro_f1": hi},
        "mde80": {"mAP": mde},
    }


def test_judge_civil_p1_and_acceptance():
    tox = _paired(0.012, 0.004, 0.020, mde=0.006)
    four = _paired(0.003, -0.002, 0.008)
    j = cx.judge_civil_p1(tox, four)
    assert j["passed"] is True
    assert all(v for k, v in j["checks"].items() if isinstance(v, bool))
    # below min effect -> fail
    j2 = cx.judge_civil_p1(_paired(0.005, 0.002, 0.009, mde=0.003), four)
    assert j2["passed"] is False
    assert j2["checks"]["tox_ap_delta_ge_min_effect"] is False
    # guardrail breach -> fail
    j3 = cx.judge_civil_p1(tox, _paired(0.0, -0.02, 0.01))
    assert j3["passed"] is False
    assert j3["checks"]["guardrail_4task_macro_pr_auc_ci_lower"] is False
    # acceptance passes for small positive
    a = cx.judge_civil_acceptance(_paired(0.004, 0.0005, 0.008, mde=0.002), four)
    assert a["passed"] is True
    a2 = cx.judge_civil_acceptance(_paired(0.004, -0.008, 0.008), four)
    assert a2["passed"] is False


def test_fit_residual_plumbing_small():
    rng = np.random.default_rng(3)
    n = 300
    df_tr = pd.DataFrame({"f0": (rng.random(n) < 0.2).astype(np.float32),
                          "f1": rng.random(n).astype(np.float32)})
    df_va = df_tr.iloc[:120].reset_index(drop=True)
    y_tr = (rng.random((n, 4)) < 0.15).astype(np.int8)
    y_va = (rng.random((120, 4)) < 0.15).astype(np.int8)
    oof = rng.random((n, 4)) * 0.3
    base_val = rng.random((120, 4)) * 0.3
    rec = cx.fit_residual("tiny", df_tr, df_va, y_tr=y_tr,
                          oof_logits=cx.ch.prob_to_logit(oof + 1e-6),
                          y_va=y_va,
                          base_val_logits=cx.ch.prob_to_logit(base_val + 1e-6),
                          seed=42, n_estimators=3)
    assert rec["val_prob"].shape == (120, 4)
    assert rec["thresholds"].shape == (4,)
    assert rec["audit"]["semantic_only"] is True
    assert rec["audit"]["feature_budget"]["fits"] is True
    assert np.isfinite(rec["val_prob"]).all()
    assert "toxicity" in rec["point4"]["per_class_ap"]
    assert abs(rec["point_tox"]["metrics"]["mAP"]
               - rec["point4"]["per_class_ap"]["toxicity"]) < 1e-12
