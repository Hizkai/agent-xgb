"""Tests for PROTOCOL_V2 §8 harness: campaign.py + evaluation groups extension."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import roc_auc_score

from agentxgb import campaign as C
from agentxgb import evaluation as ev


def _synthetic_pool(n_users=40, n_pos=8, n_splits_seed=0):
    rows = []
    for i in range(n_users):
        u = f"U{i:03d}"
        flag = 1 if i < n_pos else 0
        for w, base_dt, hosts in (
            ("train", datetime(2010, 3, 1), ["monster.com", "example.com"]),
            ("test", datetime(2010, 9, 1), ["dropbox.com", "example.com"]),
        ):
            urls, tss = [], []
            for k in range(3 + i % 3):
                h = hosts[k % len(hosts)]
                urls.append(f"http://{h}/p{k}")
                tss.append((base_dt + timedelta(days=k)).strftime("%Y-%m-%dT%H:%M:%S"))
            rows.append({"sample_id": u, "window": w, "urls": "~".join(urls),
                         "timestamps": "~".join(tss), "flag": flag})
    return pl.DataFrame(rows)


# --------------------------------------------------------------------------
# §8.4 (1) folds: user-disjoint / balanced / reproducible hash
# --------------------------------------------------------------------------
def test_user_folds_disjoint_balanced_reproducible():
    pool = _synthetic_pool(40, 8)
    f1 = C.user_folds(pool, n_splits=4, seed=42)
    f2 = C.user_folds(pool, n_splits=4, seed=42)
    assert f1["hash"] == f2["hash"] and len(f1["hash"]) == 64
    assert f1["fold_of_user"] == f2["fold_of_user"]
    # every user in exactly one fold; all rows of a user share the fold
    users_by_fold = {k: set() for k in range(4)}
    for u, k in f1["fold_of_user"].items():
        users_by_fold[k].add(u)
    for a in range(4):
        for b in range(a + 1, 4):
            assert not (users_by_fold[a] & users_by_fold[b])
    df = pool.with_columns(pl.Series("row_fold", f1["row_fold"]))
    for u, g in df.group_by("sample_id"):
        assert g["row_fold"].n_unique() == 1
    # balanced positive users across folds (8 pos / 4 folds -> 2 each)
    assert all(v == 2 for v in f1["fold_pos_users"].values())
    assert f1["fold_sizes"] == {str(k): 20 for k in range(4)}
    assert C.user_folds(pool, n_splits=4, seed=7)["hash"] != f1["hash"]


# --------------------------------------------------------------------------
# §8.4 (2) as-of features: no future leakage
# --------------------------------------------------------------------------
def test_asof_no_future_events():
    rows = [
        {"sample_id": "U1", "window": "train", "urls": "http://monster.com/a",
         "timestamps": "2010-03-01T00:00:00", "flag": 1},
        {"sample_id": "U1", "window": "test", "urls": "http://dropbox.com/b",
         "timestamps": "2010-09-01T00:00:00", "flag": 1},
        {"sample_id": "U2", "window": "train", "urls": "http://example.com/c",
         "timestamps": "2010-02-01T00:00:00", "flag": 0},
    ]
    pool = pl.DataFrame(rows)
    X1 = C.asof_features(pool, fit_windows=("train",), top_n_hosts=5)
    # 1) test row sees train history; train row has no history
    assert X1.loc["U1::test", "hist_n_windows"] == 1.0
    assert X1.loc["U1::train", "hist_n_windows"] == 0.0
    assert X1.loc["U1::test", "hist1_n_events"] == 1.0
    # 2) adding a future-window event to the test row (Sep 5) and a past-the-edge
    #    event to train (Dec 1) must NOT change the *train* row features
    rows2 = [dict(r) for r in rows]
    rows2[1]["urls"] = "http://dropbox.com/b~http://future.com/x"
    rows2[1]["timestamps"] = "2010-09-01T00:00:00~2010-09-05T00:00:00"
    rows2[0]["urls"] = "http://monster.com/a~http://future.com/y"
    rows2[0]["timestamps"] = "2010-03-01T00:00:00~2010-12-01T00:00:00"
    X2 = C.asof_features(pl.DataFrame(rows2), fit_windows=("train",), top_n_hosts=5)
    a = X1.loc["U1::train"].to_numpy()
    b = X2.loc["U1::train"].to_numpy()
    assert np.allclose(a, b, equal_nan=True)
    # 3) changing a future test-window event must not change train row either
    assert X2.loc["U1::train", "cur_n_events"] == 1.0  # Dec event dropped (past window end)
    # 4) test row DOES see the Sep 5 test event (own window)
    assert X2.loc["U1::test", "cur_n_events"] == 2.0
    # 5) appending an event in the train window changes the test row history,
    #    confirming history is genuinely earlier-window data (still as-of)
    rows3 = [dict(r) for r in rows]
    rows3[0]["urls"] += "~http://monster.com/a2"
    rows3[0]["timestamps"] += "~2010-04-01T00:00:00"
    X3 = C.asof_features(pl.DataFrame(rows3), fit_windows=("train",), top_n_hosts=5)
    assert X3.loc["U1::test", "hist1_n_events"] == 2.0


# --------------------------------------------------------------------------
# §8.4 (3) cluster bootstrap correctness + groups=None v1 byte-identical
# --------------------------------------------------------------------------
def test_groups_none_matches_v1_fixture():
    rng = np.random.default_rng(123)
    y = rng.integers(0, 2, 120)
    y[:10] = 1
    a, b = rng.random(120), rng.random(120)
    d = ev.paired_delta(y, a, b, B=2000, seed=42)
    assert d["delta"]["roc_auc"] == pytest.approx(-0.05779383161989443)
    assert d["ci_low"]["roc_auc"] == pytest.approx(-0.20167725491506333)
    assert d["ci_high"]["roc_auc"] == pytest.approx(0.09929435387071049)
    assert d["se"]["roc_auc"] == pytest.approx(0.07708667321882297)
    s = ev.single_ci(y, a, B=2000, seed=42)
    assert s["ci_low"]["roc_auc"] == pytest.approx(0.39312421943280235)
    assert s["ci_high"]["roc_auc"] == pytest.approx(0.5969602870083544)
    e = ev.evaluate(y, a)
    assert "n_groups" not in e and "n_pos_groups" not in e
    assert "n_groups" not in d and "n_groups" not in s


def test_cluster_bootstrap_matches_manual():
    rng = np.random.default_rng(5)
    users = [f"u{i}" for i in range(30)]
    rows = [(u, w) for u in users for w in ("train", "test")]
    groups = np.array([u for u, _ in rows])
    y = np.array([1 if int(u[1:]) < 6 else 0 for u, _ in rows])
    sa = rng.random(len(rows)) + 0.3 * y
    sb = rng.random(len(rows))
    ids = np.array([f"{u}::{w}" for u, w in rows])
    d = ev.paired_delta(y, sa, sb, sample_ids=ids, groups=groups, B=2000, seed=42)
    assert d["n_groups"] == 30 and d["n_pos_groups"] == 6
    # manual cluster bootstrap (same RNG algorithm as implementation)
    uniq = sorted(set(groups))
    idx_map = {u: np.where(groups == u)[0] for u in uniq}
    rng2 = np.random.default_rng(42)
    ds = []
    for _ in range(2000):
        draw = rng2.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([idx_map[uniq[j]] for j in draw])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        ds.append(roc_auc_score(yb, sa[idx]) - roc_auc_score(yb, sb[idx]))
    ds = np.asarray(ds)
    lo, hi = np.quantile(ds, [0.025, 0.975])
    assert d["delta"]["roc_auc"] == pytest.approx(roc_auc_score(y, sa) - roc_auc_score(y, sb))
    assert d["ci_low"]["roc_auc"] == pytest.approx(lo)
    assert d["ci_high"]["roc_auc"] == pytest.approx(hi)
    assert d["se"]["roc_auc"] == pytest.approx(ds.std(ddof=1))
    # evaluate cluster fields
    e = ev.evaluate(y, sa, ids, groups=groups)
    assert e["n_groups"] == 30 and e["n_pos_groups"] == 6
    # single_ci cluster has same fields
    sc = ev.single_ci(y, sa, ids, B=2000, seed=42, groups=groups)
    assert sc["n_groups"] == 30 and sc["n_pos_groups"] == 6


# --------------------------------------------------------------------------
# §8.4 (4) row-key tie-break determinism
# --------------------------------------------------------------------------
def test_row_key_tiebreak_deterministic():
    scores = np.array([0.5, 0.5, 0.9])
    ids = np.array(["U1::train", "U1::test", "U2::test"])
    idx = ev.top_k_indices(scores, ids, 2)
    # 0.9 first, tie 0.5 broken by row-key lexicographic ("U1::test" < "U1::train")
    assert list(idx) == [2, 1]
    groups = np.array(["U1", "U1", "U2"])
    y = np.array([0, 0, 1])
    a = ev.evaluate(y, scores, ids, groups=groups)
    b = ev.evaluate(y, scores, ids, groups=groups)
    assert a == b


# --------------------------------------------------------------------------
# §8.4 (5) ledger budget gate + oot gating
# --------------------------------------------------------------------------
def test_ledger_budget_and_oot_gating(tmp_path):
    lp = tmp_path / "ledger.jsonl"
    seen = {}

    def fake_eval():
        # ledger must already be written before evaluator_fn runs (flag read)
        seen["lines"] = len(lp.read_text().strip().splitlines())
        return {"roc_auc": 0.5}

    for i in range(3):
        out = C.milestone_read(f"T2-{i}", "hash-x", f"test read {i}", B=2000,
                               ledger_path=lp, evaluator_fn=fake_eval)
        assert out["read_index"] == i + 1
        assert seen["lines"] == i + 1
    with pytest.raises(C.BudgetExceededError):
        C.milestone_read("T2-4", "hash-x", "over budget", B=2000, ledger_path=lp)
    assert len(lp.read_text().strip().splitlines()) == 3
    # oot window/label gating
    with pytest.raises(PermissionError):
        C.load_pool(windows=("train", "oot"), with_labels=False, evaluator=False)
    with pytest.raises(PermissionError):
        C.load_pool(windows=("train", "oot"), with_labels=True, evaluator=False)
    with pytest.raises(PermissionError):
        C.load_window_labels("oot", evaluator=False)


# --------------------------------------------------------------------------
# §8.4 (6) frozen candidate mismatch rejected
# --------------------------------------------------------------------------
def test_freeze_and_final_reject(tmp_path):
    fp = tmp_path / "freeze.json"
    lp = tmp_path / "ledger.jsonl"
    cand = {"features": ["B0", "B1"], "params": {"max_depth": 4}, "seed": 42}
    rec = C.freeze_candidate(cand, freeze_path=fp)
    assert C.verify_frozen(rec["candidate_hash"], freeze_path=fp)["candidate_hash"] == rec["candidate_hash"]
    # mutated candidate hash rejected
    bad = C._canonical_hash({"features": ["B0", "B1", "tamper"], "params": {"max_depth": 4}, "seed": 42})
    with pytest.raises(PermissionError):
        C.verify_frozen(bad, freeze_path=fp)
    with pytest.raises(PermissionError):
        C.milestone_read("final", bad, "final read", B=2000, ledger_path=lp,
                         require_freeze=True, freeze_path=fp)
    assert not lp.exists() or len(lp.read_text().strip()) == 0  # rejected before ledger
    out = C.milestone_read("final", rec["candidate_hash"], "final read", B=2000,
                           ledger_path=lp, require_freeze=True, freeze_path=fp,
                           evaluator_fn=lambda: {"ok": True})
    assert out["read_index"] == 1 and out["result"] == {"ok": True}
