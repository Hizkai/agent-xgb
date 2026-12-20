"""Tests for the Phase-2 Curlie harness: gate/ledger/freeze, baselines,
residual stage, rule layer, gates, checkpointed confirmation, dry run."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from agentxgb import evaluation as ev  # noqa: E402
from experiments.campaign2 import curlie_harness as ch  # noqa: E402


# --------------------------------------------------------------------------
# synthetic Curlie-like fixtures
# --------------------------------------------------------------------------
def _make_frames(n_train=300, n_val=160, n_test=80, seed=0):
    rng = np.random.default_rng(seed)

    def make(n, prefix):
        doms, labs = [], []
        for i in range(n):
            main = i % 14 if i < 14 else int(rng.integers(0, 14))
            labels = [main]
            if rng.random() < 0.05:
                other = int(rng.integers(0, 14))
                if other != main:
                    labels.append(other)
            words = [f"cat{l}" for l in labels] + [
                f"w{int(rng.integers(0, 12))}" for _ in range(3)]
            dom = f"{prefix}{i}-" + "-".join(words) + (".com" if i % 3 else ".org")
            doms.append(dom)
            labs.append(labels)
        return pd.DataFrame({"domain": doms, "labels": labs})

    return {
        "train": make(n_train, "tr"),
        "validation": make(n_val, "va"),
        "test": make(n_test, "te"),
    }


def _write_fixture(tmp_path: Path, **kwargs):
    frames = _make_frames(**kwargs)
    paths, shas = {}, {}
    for name, df in frames.items():
        p = tmp_path / f"{name}.parquet"
        df.to_parquet(p, index=False)
        paths[name] = p
        shas[name] = ch.sha256_file(p)
    return paths, shas


def _fixture_fingerprints(paths, shas):
    return {
        split: {"sha256_prefix16": shas[split][:16], "sha256": shas[split],
                "path": str(paths[split])}
        for split in ("train", "validation", "test")
    }


def _fixture_freeze(tmp_path, paths, shas, *, thresholds=None, model_names=("m1", "m2")):
    th = list(thresholds if thresholds is not None else [0.5] * 14)
    h = ev.threshold_vector_hash(th)
    reg = {m: {"thresholds": th, "thresholds_hash": h} for m in model_names}
    freeze = ch.build_method_freeze(
        candidate={"name": "cand", "thresholds": th},
        strongest_classic_baseline={"id": "base", "thresholds": th, "thresholds_hash": h},
        data_fingerprints=_fixture_fingerprints(paths, shas),
        selection_count={"baseline_models_fit": 1},
        thresholds_registry=reg,
        signoff={"signed_by": "DRY_RUN_TEST", "signed_at_utc": ch.now_utc()},
    )
    p = tmp_path / "freeze.json"
    ch.write_method_freeze(p, freeze)
    return p, freeze


# --------------------------------------------------------------------------
# normalization / labels / discovery loader
# --------------------------------------------------------------------------
def test_normalize_and_labels_to_matrix():
    assert ch.normalize_domain("WWW.Example.COM") == "example.com"
    assert ch.normalize_domain(" example.org ") == "example.org"
    y, ys = ch.labels_to_matrix([[0], [1, 3], [13]])
    assert y.shape == (3, 14)
    assert y[0, 0] == 1 and y[1, 1] == 1 and y[1, 3] == 1 and y[2, 13] == 1
    assert y.sum() == 4
    assert ys.tolist() == [0, 1, 13]
    with pytest.raises(ValueError):
        ch.labels_to_matrix([[14]])
    with pytest.raises(ValueError):
        ch.labels_to_matrix(["abc"])


def test_discovery_loader_blocks_test_and_verifies_fingerprints(tmp_path):
    paths, shas = _write_fixture(tmp_path, n_train=60, n_val=40, n_test=30)
    with pytest.raises(ch.TestAccessError):
        ch.load_curlie_split("test", data_dir=tmp_path)
    # synthetic file does not match the real annex fingerprint
    with pytest.raises(ch.FingerprintError):
        ch.load_curlie_split("train", data_dir=tmp_path, verify=True)
    tr = ch.load_curlie_split("train", data_dir=tmp_path, verify=False)
    va = ch.load_curlie_split("validation", data_dir=tmp_path, verify=False)
    assert tr.n_rows == 60 and va.n_rows == 40
    assert tr.y.shape == (60, 14) and tr.y_single is not None
    assert tr.class_counts()["Arts"] > 0


# --------------------------------------------------------------------------
# ledger / gate / freeze validation
# --------------------------------------------------------------------------
def test_ledger_append_and_count(tmp_path):
    lp = tmp_path / "ledger.jsonl"
    assert ch.read_ledger(lp) == []
    assert ch.ledger_count(lp) == 0
    ch.append_ledger_entry(lp, {"dataset": "curlie", "read_index": 1})
    ch.append_ledger_entry(lp, {"dataset": "other", "read_index": 1})
    assert ch.ledger_count(lp, "curlie") == 1
    assert len(ch.read_ledger(lp)) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    with pytest.raises(ch.LedgerError):
        ch.read_ledger(bad)


def test_freeze_validation_hashes_signoff_and_tamper_checks(tmp_path):
    paths, shas = _write_fixture(tmp_path, n_train=40, n_val=30, n_test=20)
    fp, freeze = _fixture_freeze(tmp_path, paths, shas)
    summary = ch.validate_method_freeze(
        fp, expected_test_sha256=None, require_signoff=True,
        allow_dry_run_signoff=True, enforce_known_fingerprints=False)
    assert summary["ok"] and summary["baseline_id"] == "base"
    assert summary["method_hash"] == ch.compute_method_hash(ch.default_method_spec())
    # dry-run signoff rejected for a real read
    with pytest.raises(ch.FreezeError):
        ch.validate_method_freeze(
            fp, expected_test_sha256=None, require_signoff=True,
            allow_dry_run_signoff=False, enforce_known_fingerprints=False)
    # wrong expected test sha
    with pytest.raises(ch.FreezeError):
        ch.validate_method_freeze(
            fp, expected_test_sha256="0" * 64, require_signoff=True,
            allow_dry_run_signoff=True, enforce_known_fingerprints=False)
    # tampered method
    f2 = json.loads(json.dumps(freeze))
    f2["method"]["budget"]["semantic_columns_max"] = 999
    with pytest.raises(ch.FreezeError):
        ch.validate_method_freeze(f2, expected_test_sha256=None,
                                  allow_dry_run_signoff=True,
                                  enforce_known_fingerprints=False)
    # tampered thresholds without updating hash
    f3 = json.loads(json.dumps(freeze))
    f3["candidate"]["thresholds"][0] = 0.75
    with pytest.raises(ch.FreezeError):
        ch.validate_method_freeze(f3, expected_test_sha256=None,
                                  allow_dry_run_signoff=True,
                                  enforce_known_fingerprints=False)
    # tampered candidate component payload without updating hash
    f4 = json.loads(json.dumps(freeze))
    f4["candidate"]["name"] = "other"
    with pytest.raises(ch.FreezeError):
        ch.validate_method_freeze(f4, expected_test_sha256=None,
                                  allow_dry_run_signoff=True,
                                  enforce_known_fingerprints=False)
    # missing signoff
    f5 = json.loads(json.dumps(freeze))
    f5["signoff"] = None
    with pytest.raises(ch.FreezeError):
        ch.validate_method_freeze(f5, expected_test_sha256=None,
                                  allow_dry_run_signoff=True,
                                  enforce_known_fingerprints=False)
    # refuse overwrite
    with pytest.raises(ch.FreezeError):
        ch.write_method_freeze(fp, freeze)


def test_read_test_with_gate_budget_and_fingerprint_order(tmp_path):
    paths, shas = _write_fixture(tmp_path, n_train=40, n_val=30, n_test=20)
    fp, _ = _fixture_freeze(tmp_path, paths, shas)
    lp = tmp_path / "ledger.jsonl"
    kw = dict(ledger_path=lp, test_path=paths["test"], expected_test_sha256=None,
              allow_dry_run_signoff=True, enforce_known_fingerprints=False)
    # tampered test file -> FingerprintError BEFORE ledger append
    bad = tmp_path / "bad_test.parquet"
    df = pd.read_parquet(paths["test"])
    df.iloc[0, df.columns.get_loc("labels")] = [13]
    df.to_parquet(bad, index=False)
    with pytest.raises(ch.FingerprintError):
        ch.read_test_with_gate(fp, test_path=bad, **{k: v for k, v in kw.items()
                                                     if k != "test_path"})
    assert ch.ledger_count(lp) == 0
    # valid read consumes the single budget and appends ledger BEFORE returning
    split = ch.read_test_with_gate(fp, **kw)
    assert split.name == "test" and split.y.shape == (20, 14)
    assert split.ledger_entry["dataset"] == "curlie"
    assert split.ledger_entry["read_index"] == 1
    assert ch.ledger_count(lp) == 1
    assert ch.read_ledger(lp)[0]["test_sha256"] == shas["test"]
    with pytest.raises(ch.TestAccessError):
        ch.read_test_with_gate(fp, **kw)
    assert ch.ledger_count(lp) == 1


# --------------------------------------------------------------------------
# residual stage / rule layer
# --------------------------------------------------------------------------
def test_residual_stage_budget_and_base_margin_passthrough():
    rng = np.random.default_rng(0)
    n, C = 160, 3
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = (rng.random((n, C)) < 0.35).astype(np.int8)
    base = rng.normal(scale=0.5, size=(n, C))
    with pytest.raises(ch.BudgetError):
        ch.ResidualStage({"max_semantic_cols": 61})
    too_wide = pd.DataFrame(rng.normal(size=(n, 61)),
                            columns=[f"c{i}" for i in range(61)])
    rs = ch.ResidualStage({"n_estimators": 6, "max_depth": 2, "learning_rate": 0.1,
                           "min_child_weight": 1, "n_jobs": 1,
                           "interaction_pairs": [["a", "b"]]})
    with pytest.raises(ch.BudgetError):
        rs.fit(too_wide, y, base)
    rs.fit(X, y, base)
    audit = rs.audit()
    assert audit["n_semantic_cols"] == 4 and audit["n_interactions"] == 1
    assert audit["feature_budget"]["fits"] is True
    assert "inter::a*b" in audit["feature_names"]
    logit, prob = rs.predict_components(X, base)
    logit2, prob2 = rs.predict_components(X, base + 5.0)
    assert logit.shape == (n, C) and prob.shape == (n, C)
    assert np.isfinite(prob).all()
    # final raw margin = base_margin + residual tree output -> shifting base by 5 shifts logits by 5
    assert np.allclose(logit2 - logit, 5.0, atol=1e-4)
    # predictions differ when base changes
    assert np.mean(np.abs(prob2 - prob)) > 0.1
    # wrong columns after fit
    with pytest.raises(ValueError):
        rs.predict_proba(X.rename(columns={"a": "z"}), base)


def test_fit_base_oof_logits_fold_local():
    n, C = 90, 14
    rng = np.random.default_rng(1)
    y = np.zeros((n, C), dtype=np.int8)
    for j in range(C):
        y[(np.arange(n) + j) % 5 == 0, j] = 1
    doms = np.array([f"d{i}" for i in range(n)])
    calls = []

    def base_fp(dom_tr, y_tr, dom_te):
        calls.append((dom_tr.size, dom_te.size))
        return np.tile(y_tr.mean(axis=0), (dom_te.size, 1))

    oof, meta = ch.fit_base_oof_logits(doms, y, base_fp, n_splits=2, seed=42)
    assert oof.shape == (n, C)
    assert len(calls) == 2 and len(meta) == 2
    assert meta[0]["n_train"] + meta[0]["n_val"] == n
    assert np.isfinite(oof).all()
    # logit(prior) for the full-data prior is close to OOF value
    expected = ch.prob_to_logit(y.mean(axis=0))
    assert np.allclose(oof.mean(axis=0), expected, atol=0.5)


def test_rule_layer_audit_rare_precise_and_fallback_modes():
    n = 200
    y = np.zeros((n, 14), dtype=np.int8)
    y[:5, 6] = 1
    y[5:10, 2] = 1
    tags = pd.DataFrame({
        "rare_precise": np.r_[np.ones(5), np.zeros(n - 5)],
        "common": np.r_[np.ones(50), np.zeros(n - 50)],
        "rare_imprecise": np.zeros(n),
    })
    # rare_imprecise hits rows that are negative for class 6 except row 0
    tags.loc[[0, 100, 101, 102, 103], "rare_imprecise"] = 1.0
    tree_cols, rare_cols, supports = ch.partition_tag_columns(tags, 30)
    assert tree_cols == ["common"]
    assert set(rare_cols) == {"rare_precise", "rare_imprecise"}
    assert supports["rare_precise"] == 5 and supports["common"] == 50
    specs = [
        ch.RuleSpec("ok", 6, "rare_precise", min_precision=0.8, min_lift=2.0),
        ch.RuleSpec("common", 6, "common", min_precision=0.1, min_lift=1.0),
        ch.RuleSpec("imprecise", 6, "rare_imprecise", min_precision=0.8, min_lift=2.0),
        ch.RuleSpec("floor_rule", 6, "rare_precise", mode="floor", floor_prob=0.9,
                    min_precision=0.8, min_lift=2.0),
    ]
    rl = ch.RuleLayer(specs)
    audit = rl.fit(y, tags)
    by_id = {r["rule_id"]: r for r in audit["rules"]}
    assert by_id["ok"]["accepted"] is True and by_id["ok"]["precision"] == 1.0
    assert by_id["ok"]["rare"] is True and by_id["ok"]["support"] == 5
    assert by_id["ok"]["effective_delta"] > 0
    assert by_id["common"]["accepted"] is False
    assert "not_rare_support_ge_30" in by_id["common"]["reason_codes"]
    assert by_id["imprecise"]["accepted"] is False
    assert "low_precision" in by_id["imprecise"]["reason_codes"]
    assert by_id["floor_rule"]["accepted"] is True
    assert audit["rule_layer_hash"] and len(audit["rule_layer_hash"]) == 64

    base_logits = np.zeros((n, 14), dtype=np.float64)
    out = rl.apply(base_logits, tags)
    assert out[0, 6] > 0  # rare_precise row boosted
    assert out[50, 6] == 0  # non-hit row untouched
    # floor mode: row 0 should be at least logit(0.9)
    assert out[0, 6] >= math.log(0.9 / 0.1) - 1e-9
    prob = rl.predict_proba(base_logits, tags)
    assert prob[0, 6] >= 0.9 - 1e-9
    with pytest.raises(ValueError):
        ch.RuleLayer([ch.RuleSpec("bad", 6, "missing_col")]).fit(y, tags)


# --------------------------------------------------------------------------
# gates
# --------------------------------------------------------------------------
def test_judge_p1_and_acceptance_mechanics():
    delta = {"macro_f1": 0.02, "micro_f1": 0.01, "mAP": 0.005}
    ci_low = {"macro_f1": 0.01, "micro_f1": -0.002, "mAP": 0.0}
    mde = {"macro_f1": 0.005}
    per_class = {"Arts": 0.02, "News": -0.06}
    p1 = ch.judge_p1(delta, ci_low, mde, per_class_delta=per_class)
    assert p1["passed"] is True
    assert p1["checks"]["ci_lower_gt_zero"] is True
    assert p1["checks"]["delta_ge_max_min_effect_mde80"] is True
    assert p1["per_class_disaster_flags"] == {"News": -0.06}
    # fails if CI lower <= 0
    assert ch.judge_p1(delta, {**ci_low, "macro_f1": 0.0}, mde)["passed"] is False
    # fails if delta < max(0.01, mde)
    assert ch.judge_p1({**delta, "macro_f1": 0.009}, ci_low, {"macro_f1": 0.005})["passed"] is False
    assert ch.judge_p1({**delta, "macro_f1": 0.02}, ci_low, {"macro_f1": 0.03})["passed"] is False
    # fails guardrail floor
    assert ch.judge_p1(delta, {**ci_low, "mAP": -0.02}, mde)["passed"] is False
    # mde NaN -> fail
    assert ch.judge_p1(delta, ci_low, {"macro_f1": float("nan")})["passed"] is False

    acc = ch.judge_acceptance(delta, ci_low)
    assert acc["passed"] is True
    assert ch.judge_acceptance({"macro_f1": 0.0}, {"macro_f1": 0.0})["passed"] is False
    assert ch.judge_acceptance(delta, {**ci_low, "macro_f1": -0.006})["passed"] is False
    assert ch.judge_acceptance(delta, {**ci_low, "micro_f1": -0.02})["passed"] is False


# --------------------------------------------------------------------------
# baseline family
# --------------------------------------------------------------------------
TINY_CFG = {
    "min_df": 1, "char_max_features": 300, "word_max_features": 300,
    "C_grid": [1.0], "lr_max_iter": 100, "tfidf_xgb_max_features": 150,
    "xgb_grid": [{"n_estimators": 3, "max_depth": 2, "learning_rate": 0.1}],
    "svd_components": 4, "emb_char_max_features": 150, "n_jobs": 1,
}


def test_baseline_family_on_synthetic_fixture():
    frames = _make_frames(n_train=280, n_val=140, n_test=40, seed=1)
    tr = ch.CurlieSplit("train", frames["train"]["domain"].map(ch.normalize_domain).to_numpy(),
                        *ch.labels_to_matrix(frames["train"]["labels"]))
    va = ch.CurlieSplit("validation", frames["validation"]["domain"].map(ch.normalize_domain).to_numpy(),
                        *ch.labels_to_matrix(frames["validation"]["labels"]))
    sel = ch.SelectionCounter()
    out = ch.run_baseline_family(
        tr, va, model_ids=list(ch.BASELINE_IDS), config=TINY_CFG, seed=42,
        bootstrap_B=None, return_probs=True, selection_counter=sel)
    assert set(out["models"]) == set(ch.BASELINE_IDS)
    probs = out.pop("prob_arrays")
    for mid in ch.BASELINE_IDS:
        rec = out["models"][mid]
        assert len(rec["thresholds"]) == 14
        assert rec["thresholds_hash"] == ev.threshold_vector_hash(rec["thresholds"])
        assert "macro_f1" in rec["point"]["metrics"]
        assert probs[mid].shape == (140, 14)
        assert np.isfinite(probs[mid]).all()
    assert out["strongest_classic_baseline"]["id"] in ch.CLASSIC_BASELINE_IDS
    assert out["strongest_classic_baseline"]["id"] != "B_emb"
    assert sel.counts["baseline_models_fit"] == len(ch.BASELINE_IDS)
    # fallback path (C2 module absent) still works for B_struct
    orig = ch._try_c2_module
    ch._try_c2_module = lambda: None
    try:
        prob, meta = ch.fit_baseline_predict(
            "B_struct", tr.domains, tr.y, va.domains, config=TINY_CFG,
            options=TINY_CFG["xgb_grid"][0], cache=None, seed=42, c2=None)
        assert meta["struct_features"]["backend"] == "fallback.struct_features"
        assert prob.shape == (140, 14)
    finally:
        ch._try_c2_module = orig


def test_load_c2_baseline_report_adapter(tmp_path):
    p = tmp_path / "curlie_baselines.json"
    raw = {
        "generated_utc": "2026-01-01T00:00:00Z",
        "data": {"test_labels_read": False},
        "models": {
            "B_maj": {"macro_f1": 0.03, "n": 10, "thresholds": [0.5] * 14},
            "B_char_lr": {"macro_f1": 0.31, "n": 10, "thresholds": [0.5] * 14, "C": 1.0},
        },
        "strongest_classic_baseline": {"name": "B_char_lr", "macro_f1": 0.31},
    }
    p.write_text(json.dumps(raw))
    got = ch.load_c2_baseline_report(p)
    assert got is not None and got["models"]["B_char"]["macro_f1"] == 0.31
    assert got["models"]["B_char"]["thresholds_hash"] == ev.threshold_vector_hash([0.5] * 14)
    assert got["strongest_classic_baseline"]["name"] == "B_char_lr"
    assert ch.load_c2_baseline_report(tmp_path / "missing.json") is None


# --------------------------------------------------------------------------
# checkpointed confirmation (synthetic fixture, no real test access)
# --------------------------------------------------------------------------
def _scorer_from_domains(offset: float = 0.0):
    def scorer(domains):
        n = len(domains)
        base = np.full((n, 14), 0.35 + offset)
        for i, d in enumerate(domains):
            base[i, 0] = 0.6 + 0.1 * (len(str(d)) % 3) / 2 + offset
            base[i, 1] = 0.2 + offset
        return np.clip(base, 0.01, 0.99)
    return scorer


def test_confirmation_checkpoint_resume_does_not_reread_test(tmp_path):
    paths, shas = _write_fixture(tmp_path, n_train=40, n_val=30, n_test=36)
    fp, freeze = _fixture_freeze(tmp_path, paths, shas, model_names=("m1", "m2"))
    lp = tmp_path / "ledger.jsonl"
    ck = tmp_path / "ckpt"
    out = tmp_path / "confirm.json"
    called = []

    def m1_scorer(domains):
        called.append("m1")
        return _scorer_from_domains(0.0)(domains)

    def crashing_m2(domains):
        called.append("m2")
        raise RuntimeError("simulated crash after first model checkpoint")

    kw = dict(
        out_path=out, checkpoint_dir=ck, ledger_path=lp, test_path=paths["test"],
        expected_test_sha256=None, enforce_known_fingerprints=False,
        allow_dry_run_signoff=True, require_signoff=True,
        bootstrap_B=2000, bootstrap_seed=20261220, reference="m1",
        compute_model_ci=False,
    )
    with pytest.raises(RuntimeError):
        ch.confirmation_execute(fp, {"m1": m1_scorer, "m2": crashing_m2}, **kw)
    assert ch.ledger_count(lp) == 1
    assert (ck / "manifest.json").exists()
    assert (ck / "prob_m1.npy").exists()
    assert (ck / "model_m1.json").exists()

    def should_not_be_called(domains):
        raise AssertionError("resumed model scorer must not be called")

    res = ch.confirmation_execute(
        fp, {"m1": should_not_be_called, "m2": _scorer_from_domains(0.02)}, **kw)
    # no second test read: ledger still 1 and no gate invoked
    assert ch.ledger_count(lp) == 1
    assert res["test_read"]["resumed_from_checkpoint"] is True
    assert res["checkpoint"]["resumed_models"] == ["m1"]
    assert set(res["models"]) == {"m1", "m2"}
    assert "m2-m1" in res["comparisons"]
    assert out.exists()
    loaded = json.loads(out.read_text())
    assert loaded["n"] == 36
    assert loaded["comparisons"]["m2-m1"]["primary_metric"] == "macro_f1"
    # changing the freeze invalidates resume
    f2 = json.loads(json.dumps(freeze))
    f2["selection_count"]["baseline_models_fit"] = 2
    fp2 = tmp_path / "freeze2.json"
    ch.write_method_freeze(fp2, f2)
    with pytest.raises(ch.FreezeError):
        ch.confirmation_execute(fp2, {"m1": m1_scorer, "m2": _scorer_from_domains()}, **kw)


# --------------------------------------------------------------------------
# dry run (synthetic fixture; test never read; ledger untouched)
# --------------------------------------------------------------------------
def test_run_dry_run_on_synthetic_fixture(tmp_path):
    paths, shas = _write_fixture(tmp_path, n_train=160, n_val=100, n_test=40)
    ledger_real_before = ch.ledger_count(ch.LEDGER_PATH)
    result = ch.run_dry_run(
        n_train_per_class=6, n_val_per_class=4, bootstrap_B=2000, seed=42,
        data_dir=tmp_path, out_path=tmp_path / "dryrun.json",
        freeze_dir=tmp_path / "freeze", verbose=False, verify_data=False,
    )
    assert result["dry_run"] is True
    assert result["test_labels_read"] is False
    assert result["test_gate"]["discovery_test_load_raised"] is True
    assert result["test_gate"]["real_ledger_entries_before"] == ledger_real_before
    assert result["test_gate"]["real_ledger_entries_after"] == ledger_real_before
    assert ch.ledger_count(ch.LEDGER_PATH) == ledger_real_before
    assert set(result["baselines"]["models"]) == set(ch.BASELINE_IDS)
    assert result["residual_stage"]["audit"]["feature_budget"]["fits"] is True
    assert result["rule_layer"]["audit"]["n_rules"] == 1
    assert "p1" in result["gates"]["residual_vs_base_p1_dryrun"]["gate"].lower()
    assert result["freeze"]["summary"]["ok"] is True
    assert result["freeze"]["real_freeze_path_untouched"] is True
    assert (tmp_path / "dryrun.json").exists()
    # dry-run freeze lives only in the dry-run cache dir, not the real freeze path
    assert result["freeze"]["path"] != str(ch.FREEZE_PATH)
