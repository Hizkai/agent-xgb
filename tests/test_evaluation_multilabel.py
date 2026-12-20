"""Tests for the multi-label evaluator (Curlie annex A, metrics_version v2)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from agentxgb import evaluation as ev


def _fixture(n=120, C=4, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    y = np.zeros((n, C), dtype=np.int8)
    for j in range(C):
        p_pos = 0.35 + 0.1 * (j % 4)  # 0.35 .. 0.65 -> both classes present
        y[:, j] = (rng.random(n) < p_pos).astype(np.int8)
    prob = 0.35 * y + rng.random((n, C))
    if ties:
        prob = np.round(prob, 1)
    return y, prob


def _naive_metrics(y, prob, thresholds):
    pred = prob >= thresholds[None, :]
    f1c = f1_score(y, pred, average=None, zero_division=0)
    ap = np.mean([average_precision_score(y[:, j], prob[:, j]) for j in range(y.shape[1])])
    auc = np.mean([roc_auc_score(y[:, j], prob[:, j]) for j in range(y.shape[1])])
    return {
        "macro_f1": float(np.mean(f1c)),
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "mAP": float(ap),
        "macro_auc": float(auc),
        "exact_match": float(np.mean(np.all(pred == y, axis=1))),
        "hamming_accuracy": float(np.mean(pred == y)),
    }


def test_point_metrics_match_sklearn_with_and_without_ties():
    for ties in (False, True):
        y, prob = _fixture(n=150, C=4, seed=1 + int(ties), ties=ties)
        th = ev.select_thresholds_multilabel(y, prob)
        out = ev.evaluate_multilabel(y, prob, thresholds=th, labels=["a", "b", "c", "d"])
        naive = _naive_metrics(y, prob, th)
        assert out["metrics_version"] == "v2"
        assert out["task"] == "multilabel"
        for m, v in naive.items():
            assert out["metrics"][m] == pytest.approx(v, rel=1e-10, abs=1e-12), m
        assert out["thresholds_hash"] == ev.threshold_vector_hash(th)
        assert out["per_class_support"] == {
            "a": int(y[:, 0].sum()), "b": int(y[:, 1].sum()),
            "c": int(y[:, 2].sum()), "d": int(y[:, 3].sum()),
        }
        assert set(out["per_class_precision"]) == {"a", "b", "c", "d"}


def test_weighted_context_matches_repeated_row_sklearn():
    rng = np.random.default_rng(3)
    y, prob = _fixture(n=80, C=3, seed=2, ties=True)
    th = ev.select_thresholds_multilabel(y, prob)
    ctx = ev._MultiLabelContext(y, prob, th, include_rank=True)
    for _ in range(12):
        idx = rng.integers(0, y.shape[0], size=y.shape[0])
        w = np.bincount(idx, minlength=y.shape[0]).astype(np.float64)
        got = ctx.weight_metrics(w[None, :], include_rank=True)
        rep = np.repeat(np.arange(y.shape[0]), w.astype(int))
        naive = _naive_metrics(y[rep], prob[rep], th)
        for m, v in naive.items():
            assert got[m][0] == pytest.approx(v, rel=1e-9, abs=1e-12), m


def test_threshold_selection_grid_and_tie_break():
    # single class, custom grid: thresholds 0.3 and 0.6 give identical preds/F1
    y = np.array([[1], [0]])
    prob = np.array([[0.7], [0.1]])
    th = ev.select_thresholds_multilabel(y, prob, grid=[0.6, 0.3])
    assert th.tolist() == [0.3]  # tie -> smallest threshold
    # default grid values are 0.05..0.95 in 0.05 steps
    assert ev.THRESHOLD_GRID[0] == pytest.approx(0.05)
    assert ev.THRESHOLD_GRID[-1] == pytest.approx(0.95)
    assert len(ev.THRESHOLD_GRID) == 19
    y2, p2 = _fixture(seed=4)
    th2 = ev.select_thresholds_multilabel(y2, p2)
    assert th2.shape == (4,)
    assert all(any(np.isclose(t, g) for g in ev.THRESHOLD_GRID) for t in th2)


def test_threshold_vector_hash_stability():
    a = [0.05, 0.5, 0.95]
    b = [0.1, 0.5, 0.95]
    assert ev.threshold_vector_hash(a) == ev.threshold_vector_hash(np.asarray(a))
    assert ev.threshold_vector_hash(a) != ev.threshold_vector_hash(b)
    assert len(ev.threshold_vector_hash(a)) == 64


def test_single_ci_multilabel_point_ci_determinism_and_floor():
    y, prob = _fixture(n=100, seed=5)
    th = ev.select_thresholds_multilabel(y, prob)
    out = ev.single_ci_multilabel(y, prob, thresholds=th, B=2000, seed=20261220)
    for m in ev.MULTILABEL_METRICS:
        assert out["ci_low"][m] <= out["point"]["metrics"][m] + 1e-9
        assert out["ci_high"][m] >= out["point"]["metrics"][m] - 1e-9
        assert out["ci_low"][m] <= out["ci_high"][m]
        assert out["n_valid"][m] == 2000
    out2 = ev.single_ci_multilabel(y, prob, thresholds=th, B=2000, seed=20261220)
    assert out2["ci_low"] == out["ci_low"]
    assert out2["per_class_f1_ci_low"] == out["per_class_f1_ci_low"]
    with pytest.raises(ValueError):
        ev.single_ci_multilabel(y, prob, thresholds=th, B=100)


def test_paired_delta_multilabel_detects_better_model_and_mde():
    y, good = _fixture(n=160, C=4, seed=6)
    rng = np.random.default_rng(9)
    bad = rng.random(good.shape)
    out = ev.paired_delta_multilabel(
        y, good, bad, metric="macro_f1",
        labels=["a", "b", "c", "d"], B=2000, seed=20261220,
    )
    assert out["primary_metric"] == "macro_f1"
    assert out["delta"]["macro_f1"] > 0.05
    assert out["ci_low"]["macro_f1"] > 0
    assert out["mde80"]["macro_f1"] == pytest.approx(2.8 * out["se"]["macro_f1"])
    assert out["ci_low"]["macro_f1"] <= out["delta"]["macro_f1"] <= out["ci_high"]["macro_f1"]
    assert set(out["per_class_f1_delta"]) == {"a", "b", "c", "d"}
    # thresholds of each model recorded with hashes
    assert out["thresholds_a_hash"] == ev.threshold_vector_hash(out["thresholds_a"])
    assert out["thresholds_b_hash"] == ev.threshold_vector_hash(out["thresholds_b"])
    # identical models -> zero delta and zero-width CI
    same = ev.paired_delta_multilabel(y, good, good, B=2000, seed=20261220)
    assert abs(same["delta"]["macro_f1"]) < 1e-12
    assert abs(same["ci_low"]["macro_f1"]) < 1e-12
    assert abs(same["se"]["macro_f1"]) < 1e-12


def test_paired_delta_multilabel_shared_resamples_and_metric_subset():
    y, a = _fixture(n=120, seed=7)
    b = np.random.default_rng(10).random(a.shape)
    full = ev.paired_delta_multilabel(y, a, b, B=2000, seed=123)
    subset = ev.paired_delta_multilabel(
        y, a, b, metrics=["macro_f1", "micro_f1"], B=2000, seed=123,
    )
    assert subset["metrics"] == ["macro_f1", "micro_f1"]
    assert subset["delta"]["macro_f1"] == full["delta"]["macro_f1"]
    assert subset["ci_low"]["macro_f1"] == full["ci_low"]["macro_f1"]
    assert "mAP" in full["delta"] and "macro_auc" in full["delta"]
    with pytest.raises(ValueError):
        ev.paired_delta_multilabel(y, a, b, metrics=["bogus"], B=2000)
    with pytest.raises(ValueError):
        ev.paired_delta_multilabel(y, a, b, B=100)


def test_multilabel_groups_bootstrap_and_single_label_metrics():
    rng = np.random.default_rng(13)
    n_groups, per = 30, 4
    groups = np.repeat(np.arange(n_groups), per)
    n = groups.size
    y = np.zeros((n, 3), dtype=np.int8)
    for g in range(n_groups):
        k = g % 3
        y[g * per:(g + 1) * per, k] = 1
    prob = rng.random((n, 3))
    prob[:, 0] += 0.3 * y[:, 0]
    th = ev.select_thresholds_multilabel(y, prob)
    out = ev.evaluate_multilabel(y, prob, thresholds=th, groups=groups)
    assert out["n_groups"] == n_groups
    ci = ev.single_ci_multilabel(y, prob, thresholds=th, groups=groups, B=2000, seed=42)
    assert ci["n_groups"] == n_groups
    d = ev.paired_delta_multilabel(y, prob, 0.5 * np.ones_like(prob),
                                   thresholds_a=th, thresholds_b=th,
                                   groups=groups, B=2000, seed=42)
    assert d["n_groups"] == n_groups
    # y_single optional extras
    y_single = np.argmax(y, axis=1)
    out_s = ev.evaluate_multilabel(y, prob, thresholds=th, y_single=y_single)
    assert 0.0 <= out_s["single_label_argmax_accuracy"] <= 1.0
    assert 0.0 <= out_s["single_label_exact_match"] <= 1.0


def test_multilabel_validation_errors():
    y, prob = _fixture(n=10, seed=8)
    with pytest.raises(ValueError):
        ev.evaluate_multilabel(y, prob[:, :2])
    with pytest.raises(ValueError):
        ev.evaluate_multilabel(y, np.where(prob > 0.5, np.nan, prob))
    with pytest.raises(ValueError):
        ev.evaluate_multilabel(y * 2, prob)
    with pytest.raises(ValueError):
        ev.evaluate_multilabel(y, prob, thresholds=[0.5])
    with pytest.raises(ValueError):
        ev.evaluate_multilabel(y, prob, thresholds=[1.5] * y.shape[1])
    with pytest.raises(ValueError):
        ev.evaluate_multilabel(y, prob, groups=np.arange(3))
    assert math.isfinite(ev.evaluate_multilabel(y, prob)["metrics"]["macro_f1"])
