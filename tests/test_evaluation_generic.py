"""Tests for the Phase 2 generic evaluator (metrics_version v2) in agentxgb.evaluation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from agentxgb import evaluation as ev


def _rng_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    y[: max(12, n // 10)] = 1
    s = np.clip(0.6 * y + 0.3 * rng.random(n), 0, 1)
    ids = np.array([f"u{i}" for i in range(n)])
    return y, s, ids


def test_binary_generic_matches_v1_metrics_and_version():
    y, s, ids = _rng_data()
    g = ev.evaluate_generic(y, s, metric="roc_auc", sample_ids=ids)
    v1 = ev.evaluate(y, s, ids)
    assert g["metrics_version"] == "v2"
    assert g["metric"] == "roc_auc"
    assert g["value"] == pytest.approx(v1["roc_auc"])
    assert g["metrics"]["roc_auc"] == pytest.approx(v1["roc_auc"])
    assert g["metrics"]["average_precision"] == pytest.approx(v1["average_precision"])
    assert g["n_pos"] == v1["n_pos"]
    assert g["n"] == v1["n"]


def test_binary_accuracy_and_f1_hand():
    y = np.array([1, 0, 1, 0])
    # 0.5 threshold -> preds [1, 1, 0, 0]: TP=1, FP=1, FN=1, TN=1
    s = np.array([0.9, 0.8, 0.4, 0.1])
    acc = ev.evaluate_generic(y, s, metric="accuracy")
    assert acc["value"] == pytest.approx(0.5)
    f1 = ev.evaluate_generic(y, s, metric="f1")
    assert f1["value"] == pytest.approx(0.5)
    assert f1["metrics"]["accuracy"] == pytest.approx(0.5)
    # 2-D probability matrix uses argmax
    P = np.column_stack([1 - s, s])
    assert ev.evaluate_generic(y, P, metric="accuracy")["value"] == pytest.approx(0.5)


def test_multiclass_macro_f1_and_accuracy_hand():
    y = np.array([0, 0, 1, 1, 2, 2])
    preds = np.array([0, 1, 1, 1, 2, 0])
    P = np.full((6, 3), 0.05)
    P[np.arange(6), preds] = 0.9
    out = ev.evaluate_generic(y, P, metric="macro_f1", classes=[0, 1, 2])
    # class F1: c0=0.5 (tp1 fp1 fn1), c1=0.8 (tp2 fp1 fn0), c2=2/3 (tp1 fp0 fn1)
    expected = (0.5 + 0.8 + (2.0 / 3.0)) / 3.0
    assert out["value"] == pytest.approx(expected, rel=1e-6)
    assert out["metrics"]["f1"] == pytest.approx(expected, rel=1e-6)
    assert out["metrics"]["accuracy"] == pytest.approx(4 / 6)
    assert out["per_class_f1"]["0"] == pytest.approx(0.5)
    assert out["per_class_f1"]["1"] == pytest.approx(0.8)
    assert out["per_class_f1"]["2"] == pytest.approx(2 / 3)
    assert out["support"] == {"0": 2, "1": 2, "2": 2}
    # "f1" alias on multiclass is macro-F1
    assert ev.evaluate_generic(y, P, metric="f1", classes=[0, 1, 2])["value"] == pytest.approx(expected, rel=1e-6)


def test_multiclass_rejects_auc_and_1d_scores():
    y = np.array([0, 1, 2, 0])
    P = np.eye(3)[[0, 1, 2, 0]]
    with pytest.raises(ValueError):
        ev.evaluate_generic(y, P, metric="roc_auc")
    with pytest.raises(ValueError):
        ev.evaluate_generic(y, np.array([0.1, 0.2, 0.3, 0.4]), metric="accuracy")
    with pytest.raises(ValueError):
        ev.evaluate_generic(y, P[:, :2], metric="accuracy", classes=[0, 1, 2])


def test_generic_validation_and_B_floor():
    y = np.array([0, 1, 0, 1])
    s = np.array([0.1, 0.9, 0.2, 0.8])
    with pytest.raises(ValueError):
        ev.evaluate_generic(y, s, metric="bogus")
    with pytest.raises(ValueError):
        ev.evaluate_generic(y, s, sample_ids=["a", "b"])
    with pytest.raises(ValueError):
        ev.paired_delta_generic(y, s, s, metric="roc_auc", B=1999)
    with pytest.raises(ValueError):
        ev.single_ci_generic(y, s, metric="roc_auc", B=100)
    with pytest.raises(ValueError):
        ev.evaluate_generic([0, 3], [0.1, 0.9], classes=[0, 1])


def test_binary_paired_delta_matches_v1_for_auc():
    y, a, ids = _rng_data(seed=3)
    b = np.random.default_rng(7).random(y.size)
    d1 = ev.paired_delta(y, a, b, ids, B=2000, seed=20261220)
    d2 = ev.paired_delta_generic(y, a, b, metric="roc_auc", sample_ids=ids,
                                 B=2000, seed=20261220)
    assert d2["metrics_version"] == "v2"
    assert d2["delta"] == pytest.approx(d1["delta"]["roc_auc"])
    assert d2["ci_low"] == pytest.approx(d1["ci_low"]["roc_auc"])
    assert d2["ci_high"] == pytest.approx(d1["ci_high"]["roc_auc"])
    assert d2["se"] == pytest.approx(d1["se"]["roc_auc"])
    assert d2["mde80"] == pytest.approx(2.8 * d2["se"])
    assert d1["n_skipped"] == d2["n_skipped"]


def test_multiclass_paired_delta_detects_better_model_and_is_deterministic():
    rng = np.random.default_rng(11)
    n, C = 240, 3
    y = rng.integers(0, C, size=n)
    good_logits = np.eye(C)[y] * 2.0 + rng.normal(0, 0.7, size=(n, C))
    bad_logits = rng.normal(0, 1.0, size=(n, C))

    def softmax(z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    good, bad = softmax(good_logits), softmax(bad_logits)
    d1 = ev.paired_delta_generic(y, good, bad, metric="macro_f1", classes=[0, 1, 2],
                                 B=2000, seed=20261220)
    d2 = ev.paired_delta_generic(y, good, bad, metric="macro_f1", classes=[0, 1, 2],
                                 B=2000, seed=20261220)
    assert d1["delta"] > 0.2
    assert d1["ci_low"] > 0
    assert d1["mde80"] == pytest.approx(2.8 * d1["se"])
    assert d1["ci_low"] == d2["ci_low"] and d1["delta"] == d2["delta"]


def test_generic_groups_cluster_bootstrap():
    rng = np.random.default_rng(5)
    n_groups, per = 40, 5
    groups = np.repeat(np.arange(n_groups), per)
    y = (rng.random(n_groups) > 0.5).astype(int)[groups]
    s = y * 0.5 + rng.random(groups.size)
    ids = np.arange(groups.size)
    out = ev.evaluate_generic(y, s, metric="roc_auc", sample_ids=ids, groups=groups)
    assert out["n_groups"] == n_groups
    assert out["n_pos_groups"] >= 1
    ci = ev.single_ci_generic(y, s, metric="roc_auc", sample_ids=ids, groups=groups,
                              B=2000, seed=20261220)
    assert ci["n_groups"] == n_groups
    assert ci["ci_low"] <= ci["ci_high"]
    d = ev.paired_delta_generic(y, s, np.zeros_like(s), metric="roc_auc", sample_ids=ids,
                                groups=groups, B=2000, seed=20261220)
    assert d["n_groups"] == n_groups
    assert d["delta"] > 0
    # cluster bootstrap is deterministic
    ci2 = ev.single_ci_generic(y, s, metric="roc_auc", sample_ids=ids, groups=groups,
                               B=2000, seed=20261220)
    assert ci2["ci_low"] == ci["ci_low"] and ci2["ci_high"] == ci["ci_high"]


def test_generic_degenerate_binary_all_skipped():
    out = ev.paired_delta_generic([0, 0, 0], [0.1, 0.2, 0.3], [0.3, 0.2, 0.1],
                                  metric="roc_auc", B=2000)
    assert out["n_skipped"] == 2000
    assert math.isnan(out["ci_low"])


def test_generic_custom_class_labels_map_scores():
    y = np.array([10, 20, 10, 20])
    s = np.array([0.1, 0.9, 0.2, 0.8])
    out = ev.evaluate_generic(y, s, metric="roc_auc", classes=[10, 20])
    assert out["value"] == 1.0
    assert out["support"] == {"10": 2, "20": 2}
