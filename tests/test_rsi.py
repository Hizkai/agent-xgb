"""Tests for agentxgb.rsi (W4 gate / calibration / meta-layer helpers)."""

from __future__ import annotations

import numpy as np
import pytest

from agentxgb import rsi


def _delta(auc=0.02, ci_low=0.005, mde80=0.01, r5_ci=-0.01, ap_ci=-0.01):
    return {
        "delta": {"roc_auc": auc, "recall_at_5pct": 0.0, "average_precision": 0.0},
        "ci_low": {"roc_auc": ci_low, "recall_at_5pct": r5_ci, "average_precision": ap_ci},
        "ci_high": {"roc_auc": ci_low + 0.03, "recall_at_5pct": 0.1, "average_precision": 0.1},
        "mde80": {"roc_auc": mde80},
        "metrics_version": "v1",
    }


def test_check_gates_all_pass():
    fd = {"fold0": {"roc_auc": 0.03}, "fold1": {"roc_auc": 0.01}}
    res = rsi.check_gates(_delta(), fd)
    assert res["all_auto_passed"] is True
    assert all(res["gates"][g]["pass"] for g in ("G1", "G2", "G3", "G4", "G5"))
    assert res["G6"]["pass"] is None and res["G6"]["status"] == "pending_human"


@pytest.mark.parametrize(
    "kw,fold,expected_gate",
    [
        ({"ci_low": 0.0}, {"fold0": {"roc_auc": 0.03}, "fold1": {"roc_auc": 0.01}}, "G1"),
        ({}, {"fold0": {"roc_auc": 0.03}, "fold1": {"roc_auc": -0.001}}, "G2"),
        ({"auc": 0.009, "mde80": 0.005}, {"fold0": {"roc_auc": 0.03}, "fold1": {"roc_auc": 0.01}}, "G3"),
        ({"auc": 0.009, "mde80": 0.02}, {"fold0": {"roc_auc": 0.03}, "fold1": {"roc_auc": 0.01}}, "G3"),
        ({"r5_ci": -0.051}, {"fold0": {"roc_auc": 0.03}, "fold1": {"roc_auc": 0.01}}, "G4"),
        ({"ap_ci": -0.031}, {"fold0": {"roc_auc": 0.03}, "fold1": {"roc_auc": 0.01}}, "G5"),
    ],
)
def test_check_gates_single_failure(kw, fold, expected_gate):
    res = rsi.check_gates(_delta(**kw), fold)
    assert res["all_auto_passed"] is False
    assert res["gates"][expected_gate]["pass"] is False


def test_compression_tiers():
    assert rsi.compression_tier(0.0)["tier"] == "成立"
    assert rsi.compression_tier(0.005)["tier"] == "成立"
    assert rsi.compression_tier(0.0051)["tier"] == "部分成立"
    assert rsi.compression_tier(0.02)["tier"] == "部分成立"
    assert rsi.compression_tier(0.021)["tier"] == "不成立"
    assert rsi.compression_tier(float("nan"))["tier"] == "undefined"


def test_overlap_stats():
    a = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    b = np.array([1, 1, 0, 0, 0, 1], dtype=bool)
    s = rsi.overlap_stats(a, b)
    assert s["n_both"] == 2
    assert s["n_a"] == 3 and s["n_b"] == 3
    assert s["jaccard"] == pytest.approx(2 / 4)
    assert s["containment_a_in_b"] == pytest.approx(2 / 3)
    assert -1.0 <= s["phi"] <= 1.0
    # identical masks -> jaccard 1, phi 1; disjoint balanced -> phi -1
    s2 = rsi.overlap_stats(a, a)
    assert s2["jaccard"] == 1.0 and s2["phi"] == pytest.approx(1.0)
    s3 = rsi.overlap_stats(np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1]))
    assert s3["jaccard"] == 0.0 and s3["phi"] == pytest.approx(-1.0)


def test_spearman_calibration_positive_and_negative():
    x = np.arange(20, dtype=float)
    y = x + 0.1 * np.sin(x)
    res = rsi.spearman_calibration(x, y, n_perm=2000, n_boot=200, seed=42)
    assert res["rho"] == pytest.approx(1.0, abs=1e-9)
    assert res["p_perm_one_sided"] < 0.01
    assert res["passed"] is True
    assert res["strength"] == "strong"
    assert 0.8 < res["ci_low"] <= res["ci_high"] <= 1.0 + 1e-9

    neg = rsi.spearman_calibration(x, -y, n_perm=500, n_boot=200, seed=42)
    assert neg["rho"] == pytest.approx(-1.0, abs=1e-9)
    assert neg["passed"] is False

    # deterministic
    again = rsi.spearman_calibration(x, y, n_perm=2000, n_boot=200, seed=42)
    assert again == res


def test_spearman_calibration_small_n():
    res = rsi.spearman_calibration([1.0, 2.0], [0.1, 0.2])
    assert res["passed"] is False
    assert res["n"] == 2


def test_meta_layer_eval_feasibility_and_signal():
    rng = np.random.default_rng(0)
    n = 120
    X = rng.normal(size=(n, 3))
    groups = np.repeat(["r1", "r2", "r3"], 40)
    signal = X[:, 0] + 0.5 * X[:, 1]
    y = (signal > np.median(signal)).astype(int)
    res = rsi.meta_layer_eval(X, y, groups, n_boot=2000, n_perm=100, seed=42)
    assert res["n"] == n and res["n_rounds"] == 3
    assert res["feasibility_only"] is False
    assert res["loo_auc"] > 0.75
    assert res["passed"] is True
    assert res["ci_low"] > 0.5
    assert res["p_perm"] < 0.05

    small = rsi.meta_layer_eval(X[:60], y[:60], groups[:60], n_boot=2000, n_perm=50, seed=42)
    assert small["feasibility_only"] is True
