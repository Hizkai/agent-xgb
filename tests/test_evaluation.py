"""Tests for agentxgb.evaluation (docs/metrics.md v1 conventions)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from agentxgb import evaluation as ev


def test_perfect_separation():
    y = [0, 0, 0, 1, 1]
    s = [0.1, 0.2, 0.3, 0.8, 0.9]
    m = ev.evaluate(y, s, sample_ids=list("abcde"))
    assert m["roc_auc"] == 1.0
    assert m["average_precision"] == 1.0
    assert m["ks"] == 1.0
    assert m["recall_at_5pct"] == 0.5  # K=ceil(0.25)=1, top-1 positive → 1/2
    assert m["precision_at_5pct"] == 1.0
    assert m["n_pos"] == 2 and m["n"] == 5


def test_auc_and_ap_with_ties():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.5, 0.5, 0.8, 0.2])
    m = ev.evaluate(y, s)
    # hand: pos@0.5 vs neg@0.5 → 0.5, vs neg@0.2 → 1 ; pos@0.8 → 2 ; (1.5+2)/4
    assert m["roc_auc"] == pytest.approx(0.875)
    # AP (sklearn step-wise): threshold 0.8 → P=1,R=0.5 ; 0.5 → P=2/3,R=1
    assert m["average_precision"] == pytest.approx(0.5 + 0.5 * (2 / 3))


def test_topk_tie_break_by_sample_id():
    s = np.array([0.5, 0.9, 0.5])
    ids = np.array(["b", "c", "a"])
    idx = ev.top_k_indices(s, ids, 2)
    assert list(idx) == [1, 2]  # 0.9 first, then tie 0.5 → 'a' before 'b'


def test_recall_precision_hand():
    y = [1, 0, 1, 0, 0]
    s = [0.9, 0.8, 0.7, 0.6, 0.5]
    m = ev.evaluate(y, s, sample_ids=list("abcde"))
    # K=2 (ceil(0.05*5)=1? no: 0.05*5=0.25 → 1). Use explicit checks:
    k1 = math.ceil(0.01 * 5)
    assert k1 == 1
    assert m["recall_at_1pct"] == 0.5  # top-1 = positive, 1/2
    assert m["precision_at_1pct"] == 1.0
    assert m["recall_at_100"] == 1.0  # K=min(100,5)=5 → all positives


def test_ks_hand():
    y = [0, 0, 1, 1]
    s = [0.1, 0.4, 0.35, 0.8]
    m = ev.evaluate(y, s)
    # roc: at thr 0.35 → TPR=1, FPR=0.5 → KS=0.5
    assert m["ks"] == pytest.approx(0.5)


def test_degenerate_single_class():
    m = ev.evaluate([0, 0, 0], [0.2, 0.5, 0.9])
    assert math.isnan(m["roc_auc"])
    assert math.isnan(m["average_precision"])
    assert math.isnan(m["recall_at_5pct"])
    assert m["precision_at_5pct"] == 0.0


def test_paired_delta_identical_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    y[:20] = 1  # ensure both classes; 10% pos → degenerate resamples ~impossible
    s = rng.random(200)
    d = ev.paired_delta(y, s, s, B=2000, seed=123)
    assert d["delta"]["roc_auc"] == 0.0
    assert d["se"]["roc_auc"] == 0.0
    assert d["ci_low"]["roc_auc"] == 0.0 and d["ci_high"]["roc_auc"] == 0.0
    assert d["n_skipped"] == 0


def test_paired_delta_detects_better_model():
    rng = np.random.default_rng(7)
    n = 600
    y = rng.integers(0, 2, n)
    y[:30] = 1
    good = y * 0.7 + rng.random(n) * 0.3
    bad = rng.random(n)
    d = ev.paired_delta(y, good, bad, B=2000, seed=20261220)
    assert d["delta"]["roc_auc"] > 0.3
    assert d["ci_low"]["roc_auc"] > 0
    assert d["mde80"]["roc_auc"] == pytest.approx(2.8 * d["se"]["roc_auc"])


def test_paired_delta_deterministic():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 150)
    y[:8] = 1
    a, b = rng.random(150), rng.random(150)
    d1 = ev.paired_delta(y, a, b, B=2000, seed=42)
    d2 = ev.paired_delta(y, a, b, B=2000, seed=42)
    assert d1["ci_low"] == d2["ci_low"]
    assert d1["delta"] == d2["delta"]


def test_paired_delta_all_degenerate_skipped():
    d = ev.paired_delta([0, 0, 0], [0.1, 0.2, 0.3], [0.3, 0.2, 0.1], B=2000)
    assert d["n_skipped"] == 2000
    assert math.isnan(d["ci_low"]["roc_auc"])


def test_B_floor_enforced():
    with pytest.raises(ValueError):
        ev.paired_delta([0, 1], [0.2, 0.8], [0.8, 0.2], B=100)


def test_input_validation():
    with pytest.raises(ValueError):
        ev.evaluate([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        ev.evaluate([0, 1], [0.1, float("nan")])
    with pytest.raises(ValueError):
        ev.evaluate([0, 1], [0.1])