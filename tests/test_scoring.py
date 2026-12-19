"""Tests for agentxgb.scoring: residual gain, split gain, placebo, controls.

Every formula is checked against a hand-computed example.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agentxgb import evaluation
from agentxgb import scoring as S

# hand example ---------------------------------------------------------------
Y = np.array([1, 1, 0, 0, 0, 0])
P = np.array([0.2, 0.4, 0.1, 0.3, 0.5, 0.2])
G = P - Y
H = P * (1 - P)
HITS = np.array([1, 1, 0, 0, 0, 0], dtype=bool)


# --------------------------------------------------------------------------
# residuals / stump
# --------------------------------------------------------------------------
def test_residuals_hand_example():
    g, h = S.residuals(Y, P)
    np.testing.assert_allclose(g, [-0.8, -0.6, 0.1, 0.3, 0.5, 0.2])
    np.testing.assert_allclose(h, [0.16, 0.24, 0.09, 0.21, 0.25, 0.16])
    with pytest.raises(ValueError):
        S.residuals(np.array([0, 2]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        S.residuals(np.array([0, 1]), np.array([0.1, np.nan]))
    # probabilities are clipped away from 0/1 so h stays positive
    g2, h2 = S.residuals(np.array([1, 0]), np.array([0.0, 1.0]))
    assert (h2 > 0).all()


def test_residual_gain_for_hits_hand_example():
    r = S.residual_gain_for_hits(HITS, G, H, lam=1.0, gamma=0.0)
    assert r["G"] == pytest.approx(-1.4)
    assert r["H"] == pytest.approx(0.4)
    assert r["n"] == 2.0
    assert r["w"] == pytest.approx(1.0)  # −G/(H+λ) = 1.4/1.4
    assert r["score"] == pytest.approx(0.5 * 1.4 ** 2 / 1.4)  # ½G²/(H+λ) = 0.7
    assert r["gain"] == pytest.approx(0.7)
    assert S.residual_gain_for_hits(HITS, G, H, lam=1.0, gamma=0.1)["gain"] == pytest.approx(0.6)
    # λ shrinks the weight of a low-support tag
    assert S.residual_gain_for_hits(HITS, G, H, lam=9.0)["w"] == pytest.approx(1.4 / 9.4)


def test_soft_hits_are_expected_hit_weights():
    soft = S.residual_gain_for_hits(np.array([0.5, 0.5, 0, 0, 0, 0]), G, H)
    hard = S.residual_gain_for_hits(HITS, G, H)
    assert soft["G"] == pytest.approx(hard["G"] / 2)
    assert soft["H"] == pytest.approx(hard["H"] / 2)
    assert soft["n"] == pytest.approx(1.0)


def test_scoring_validation():
    with pytest.raises(ValueError):
        S.residual_gain_for_hits(HITS, G, H, lam=0.0)
    with pytest.raises(ValueError):
        S.residual_gain_for_hits(np.array([2, 0, 0, 0, 0, 0]), G, H)
    with pytest.raises(ValueError):
        S.residual_gain_for_hits(HITS, G, -H)
    with pytest.raises(ValueError):
        S.residual_gain_for_hits(HITS, G[:5], H[:5])


# --------------------------------------------------------------------------
# split gain
# --------------------------------------------------------------------------
def test_split_gain_hand_example():
    r = S.split_gain(np.ones(6, dtype=bool), [HITS, ~HITS], G, H, lam=1.0, gamma=0.0)
    # parent: G=-0.3, H=1.11 -> ½·0.09/2.11 ; children: 0.7 and ½·1.21/1.71
    assert r["parent_score"] == pytest.approx(0.5 * 0.09 / 2.11)
    assert r["children_score"] == pytest.approx(0.7 + 0.5 * 1.21 / 1.71)
    assert r["gain"] == pytest.approx(0.7 + 0.5 * 1.21 / 1.71 - 0.5 * 0.09 / 2.11)
    assert r["m"] == 2 and r["n_leaves_added"] == 1 and r["coverage"] == 1.0
    # m − 1 leaves are charged γ
    r2 = S.split_gain(np.ones(6, dtype=bool), [HITS, ~HITS], G, H, lam=1.0, gamma=0.25)
    assert r2["gain"] == pytest.approx(r["gain"] - 0.25)
    with pytest.raises(ValueError):
        S.split_gain(np.ones(6, dtype=bool), [HITS], G, H)


def test_partition_gain_matches_stump_and_split():
    assert S.partition_gain([HITS], G, H, lam=1.0, gamma=0.1)["gain"] == pytest.approx(
        S.residual_gain_for_hits(HITS, G, H, lam=1.0, gamma=0.1)["gain"])
    children = [HITS, ~HITS]
    assert S.partition_gain(children, G, H, lam=1.0, gamma=0.1)["gain"] == pytest.approx(
        S.split_gain(HITS | ~HITS, children, G, H, lam=1.0, gamma=0.1)["gain"])
    three = [HITS, np.array([0, 0, 1, 1, 0, 0], bool), np.array([0, 0, 0, 0, 1, 1], bool)]
    r = S.partition_gain(three, G, H, lam=1.0, gamma=0.2)
    assert r["m"] == 3 and r["gain"] == pytest.approx(r["children_score"] - r["parent_score"] - 0.4)


# --------------------------------------------------------------------------
# placebo
# --------------------------------------------------------------------------
def test_placebo_gain_is_deterministic_and_brackets_p():
    a = S.placebo_gain(HITS, G, H, n_perm=50, seed=7)
    b = S.placebo_gain(HITS, G, H, n_perm=50, seed=7)
    assert a == b
    assert a["gain"] == pytest.approx(0.7)
    assert 1 / 51 <= a["p_value"] <= 1.0
    assert a["null_q_corr"] >= a["null_q95"] - 1e-12  # α/(K·T) correction is stricter than the 95th pct
    assert "null" not in a and len(S.placebo_gain(HITS, G, H, n_perm=10, return_null=True)["null"]) == 10


def test_placebo_gain_separates_signal_from_noise():
    rng = np.random.default_rng(0)
    n, n_pos = 2000, 100
    y = np.zeros(n, int)
    y[:n_pos] = 1
    g, h = S.residuals(y, np.full(n, 0.05))
    signal = S.placebo_gain(y.astype(bool), g, h, n_perm=200, seed=1)
    assert signal["p_value"] == pytest.approx(1 / 201)  # nothing in the null reaches the observed gain
    assert signal["gain"] > signal["null_q_corr"] > signal["null_mean"]
    noise_hits = rng.random(n) < 0.1
    noise = S.placebo_gain(noise_hits, g, h, n_perm=200, seed=1)
    assert noise["p_value"] > 0.05
    assert noise["gain"] <= noise["null_q_corr"]


def test_placebo_split_gain():
    rng = np.random.default_rng(1)
    n = 1000
    y = np.zeros(n, int)
    y[:100] = 1
    g, h = S.residuals(y, np.full(n, 0.05))
    parent = np.zeros(n, bool)
    parent[:400] = True
    child_a = np.zeros(n, bool)
    child_a[:100] = True  # all positives
    child_b = parent & ~child_a
    r = S.placebo_split_gain(parent, [child_a, child_b], g, h, n_perm=200, seed=3)
    assert r["gain"] == pytest.approx(S.split_gain(parent, [child_a, child_b], g, h)["gain"])
    assert r["p_value"] == pytest.approx(1 / 201)
    # a random split of the same parent is not distinguishable from its null
    perm = rng.permutation(400)
    rand_a = np.zeros(n, bool)
    rand_a[perm[:100]] = True
    r2 = S.placebo_split_gain(parent, [rand_a, parent & ~rand_a], g, h, n_perm=200, seed=3)
    assert r2["p_value"] > 0.05


# --------------------------------------------------------------------------
# same-cardinality controls
# --------------------------------------------------------------------------
def _blocks(n_blocks=20, block=50, positives_in=("z1", "z2")):
    """Users split into disjoint blocks; each host covers exactly one block."""
    n = n_blocks * block
    hosts = [f"a{i:02d}" for i in range(n_blocks - 2)] + list(positives_in)
    X = np.zeros((n, len(hosts)), bool)
    for j in range(len(hosts)):
        X[j * block:(j + 1) * block, j] = True
    return X, hosts, n


def test_controls_cardinality_and_point_inside_ci():
    X, hosts, n = _blocks()
    y = np.zeros(n, int)
    y[n - 100:] = 1  # the last two blocks (z1, z2) are all positives
    g, h = S.residuals(y, np.full(n, 0.05))
    cand = X[:, hosts.index("z1")] | X[:, hosts.index("z2")]  # 100 users, all positive
    r = S.same_cardinality_controls(cand, g, h, X, hosts, n_reps=100, n_boot=1000, seed=11)
    assert r["m"] == 1
    assert r["cardinality"]["candidate"] == [100]
    assert r["cardinality"]["ctl"] == [100]  # two 50-user hosts, exactly matched
    assert r["cardinality"]["rand_mean"][0] == pytest.approx(100)
    assert r["gain"] == pytest.approx(S.residual_gain_for_hits(cand, g, h)["gain"])
    assert r["ctl_hosts"] == [["a00", "a01"]]  # frequency tie -> host name order; not the candidate itself
    assert r["G_ctl"] == pytest.approx(S.residual_gain_for_hits(X[:, 0] | X[:, 1], g, h)["gain"])
    assert r["delta"] > 0 and r["ci_low"] > 0 and r["ci_low_gate"] > 0  # semantic set beats the frequency block
    assert r["ci_low"] <= r["delta"] <= r["ci_high"]  # sanity: here the percentile interval brackets the point
    assert r["normal_ci_low"] == pytest.approx(r["delta"] - 1.959963984540054 * r["se"])


def test_controls_single_host_is_its_own_frequency_block():
    X, hosts, n = _blocks()
    y = np.zeros(n, int)
    y[:50] = 1
    g, h = S.residuals(y, np.full(n, 0.05))
    cand = X[:, 0]  # a single host: the closest frequency block is the host itself
    r = S.same_cardinality_controls(cand, g, h, X, hosts, n_reps=50, n_boot=500, seed=5)
    assert r["ctl_hosts"] == [["a00"]]
    assert r["delta"] == pytest.approx(0.0)
    assert r["ci_low"] <= 0.0 <= r["ci_high"]  # never "better than the control": it is the control


def test_controls_for_a_split():
    rng = np.random.default_rng(2)
    n = 1200
    y = np.zeros(n, int)
    y[:120] = 1
    g, h = S.residuals(y, np.full(n, 0.06))
    # parent pool: the positives visit s1 / s2 (70 users each, 20 in common -> 120 together);
    # the negatives visit s3 / s4 (1080 each); d1..d3 are frequency decoys of exactly 120 users.
    pool = ["s1", "s2", "s3", "s4", "d1", "d2", "d3"]
    X = np.zeros((n, len(pool)), bool)
    X[:70, 0] = True
    X[50:120, 1] = True
    X[120:, 2] = True
    X[120:, 3] = True
    for j in (4, 5, 6):
        X[rng.choice(n, 120, replace=False), j] = True
    children = [X[:, 0] | X[:, 1], X[:, 2] | X[:, 3]]
    r = S.same_cardinality_controls(None, g, h, X, pool, pool_hosts=pool, children_hits=children,
                                    n_reps=100, n_boot=1000, seed=9, return_controls=True)
    assert r["m"] == 2 and r["pool_size"] == 7
    assert r["cardinality"]["candidate"] == [120, 1080]
    assert r["cardinality"]["ctl"] == [120, 1080]  # decoy d1 (120) and s3 (1080): matched, not the candidate
    assert r["ctl_hosts"] == [["d1"], ["s3"]]
    assert r["gain"] == pytest.approx(S.partition_gain(children, g, h)["gain"])
    assert r["G_ctl"] == pytest.approx(S.partition_gain(r["ctl_groups"], g, h)["gain"])
    assert r["delta"] > 0 and r["ci_low"] > 0  # the semantic split beats the frequency-quantile split
    # the gain is convex, so the percentile interval is shifted up and may miss the point estimate;
    # the normal interval is centred on it and the gate takes the lower of the two
    assert r["normal_ci_low"] < r["delta"] < r["normal_ci_high"]
    assert r["ci_low_gate"] == pytest.approx(min(r["ci_low"], r["normal_ci_low"]))
    assert r["ci_low_gate"] < r["delta"]
    assert len(r["rand_hosts"]) == 100 and all(len(rep) == 2 for rep in r["rand_hosts"])
    assert abs(r["cardinality"]["rand_mean"][0] - 120) <= 40


def test_controls_validation():
    X, hosts, n = _blocks(n_blocks=4, block=10)
    y = np.zeros(n, int)
    y[:10] = 1
    g, h = S.residuals(y, np.full(n, 0.05))
    with pytest.raises(ValueError):
        S.same_cardinality_controls(X[:, 0], g, h, X, hosts, pool_hosts=["nope.com"])
    with pytest.raises(ValueError):
        S.same_cardinality_controls(X[:, 0], g, h, X, hosts[:3])
    with pytest.raises(ValueError):
        S.same_cardinality_controls(X[:, 0], g, h, X, hosts, pool_hosts=[])


# --------------------------------------------------------------------------
# maintenance signals + helpers
# --------------------------------------------------------------------------
def _maintenance_frame(seed=0, n=400):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    signal = y * 1.5 + rng.normal(0, 1, n)
    noise = rng.normal(0, 1, n)
    X = pd.DataFrame({"a1": signal, "a2": signal * 0.5 + rng.normal(0, 0.5, n), "b1": noise, "b2": noise})
    return X, y


def test_group_permutation_importance():
    X, y = _maintenance_frame()
    imp = S.group_permutation_importance(lambda df: df["a1"].to_numpy(), X, y,
                                         {"a": ["a1", "a2"], "b": ["b1", "b2"]}, n_repeats=5, seed=1)
    base = evaluation.evaluate(y, X["a1"].to_numpy())["roc_auc"]
    assert imp["_base"]["metric"] == pytest.approx(base)
    assert imp["a"]["mean"] > 0.1  # the informative group carries the model
    assert abs(imp["b"]["mean"]) < 1e-9  # permuting unused columns changes nothing


def test_group_shapley_values():
    X, y = _maintenance_frame()
    out = S.group_shapley_values(lambda df: df["a1"].fillna(0).to_numpy(), X, y,
                                 {"a": ["a1", "a2"], "b": ["b1", "b2"]}, n_permutations=8, seed=2)
    full = evaluation.evaluate(y, X["a1"].to_numpy())["roc_auc"]
    empty = evaluation.evaluate(y, np.zeros(len(y)))["roc_auc"]
    assert out["values"]["a"] == pytest.approx(full - empty, abs=1e-9)  # only group a matters
    assert out["values"]["b"] == pytest.approx(0.0, abs=1e-9)
    assert out["n_evaluations"] == 8 * 3


def test_wilson_shrunk_precision_and_psi():
    lo, hi = S.wilson_ci(86, 100)
    assert lo == pytest.approx(0.7786, abs=1e-4) and hi == pytest.approx(0.9147, abs=1e-4)
    assert S.wilson_ci(0, 0) == (pytest.approx(float("nan"), nan_ok=True), pytest.approx(float("nan"), nan_ok=True))
    assert S.shrunk_precision(86, 100, 0.05, lam=1.0) == pytest.approx(86.05 / 101)
    rng = np.random.default_rng(3)
    base = rng.normal(size=5000)
    assert S.psi(base, base) == pytest.approx(0.0, abs=1e-9)
    assert S.psi(base, rng.normal(size=5000)) < 0.05
    assert S.psi(base, base + 1.0) > 0.25
    assert np.isnan(S.psi(np.array([np.nan]), base))
