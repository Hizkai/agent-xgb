"""Tests for agentxgb.miner: incidence, ledger, residual pool, enrichment, beam search."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from agentxgb import miner as M
from agentxgb import scoring as S


def _frame() -> pl.DataFrame:
    """Six users × four hosts with a known visit pattern (some hosts visited twice)."""
    t0 = datetime(2010, 1, 1, 9, 0, 0)
    visits = {
        "U1": [("a.com", 2), ("b.com", 1)],
        "U2": [("a.com", 1)],
        "U3": [("b.com", 1), ("c.com", 3)],
        "U4": [("c.com", 1)],
        "U5": [("d.com", 1)],
    }
    rows = []
    for sid, hs in visits.items():
        for host, n in hs:
            for k in range(n):
                rows.append((sid, t0 + timedelta(minutes=k), host, "/"))
    return pl.DataFrame(rows, schema={"sample_id": pl.String, "ts": pl.Datetime("us"),
                                      "host": pl.String, "path": pl.String}, orient="row")


def _planted(seed: int = 0, n: int = 300, n_pos: int = 30):
    """Positives all visit h0/h1; 20 noise hosts are visited at random."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n, int)
    y[:n_pos] = 1
    hosts = ["h0", "h1"] + [f"n{i:02d}" for i in range(20)]
    X = rng.random((n, len(hosts))) < 0.10
    X[:, 0] = False
    X[:, 1] = False
    X[:n_pos, 0] = True
    X[:n_pos - 5, 1] = True
    g, h = S.residuals(y, np.full(n, 0.05))
    return M.Incidence(users=[f"U{i:03d}" for i in range(n)], hosts=hosts, matrix=X, n_events=X.astype(np.int64)), g, h, y


# --------------------------------------------------------------------------
# incidence
# --------------------------------------------------------------------------
def test_user_host_incidence_shape_and_counts():
    inc = M.user_host_incidence(_frame())
    assert inc.users == ["U1", "U2", "U3", "U4", "U5"]  # sorted; U6 has no events at all
    assert inc.hosts == ["a.com", "b.com", "c.com", "d.com"]
    assert inc.matrix.shape == (5, 4) and inc.matrix.dtype == bool
    assert inc.matrix[:, 0].tolist() == [True, True, False, False, False]
    assert inc.n_events[:, 2].tolist() == [0, 0, 3, 1, 0]
    assert inc.hits_for(["b.com", "c.com"]).tolist() == [True, False, True, True, False]
    assert inc.hits_for(["nope.com"]).tolist() == [False] * 5
    assert inc.host_index()["d.com"] == 3


def test_user_host_incidence_min_users_filter():
    inc = M.user_host_incidence(_frame(), min_users=2)
    assert inc.hosts == ["a.com", "b.com", "c.com"]  # d.com has a single user
    assert M.user_host_incidence(pl.DataFrame({"sample_id": [], "ts": [], "host": [], "path": []},
                                              schema={"sample_id": pl.String, "ts": pl.Datetime("us"),
                                                      "host": pl.String, "path": pl.String})).n_users == 0


# --------------------------------------------------------------------------
# ledger / pool / enrichment
# --------------------------------------------------------------------------
def test_residual_ledger_hand_example():
    inc = M.user_host_incidence(_frame())
    g = np.array([-0.9, -0.8, 0.1, 0.2, 0.05])  # U1..U5
    h = np.full(5, 0.05)
    led = M.residual_ledger(inc, g, h).set_index("host")
    assert led.loc["a.com", "G"] == pytest.approx(-1.7)  # U1 + U2
    assert led.loc["a.com", "H"] == pytest.approx(0.10)
    assert led.loc["a.com", "n_users"] == 2 and led.loc["a.com", "n_events"] == 3
    assert led.loc["a.com", "score"] == pytest.approx(0.5 * 1.7 ** 2 / 1.1)
    assert led.loc["c.com", "mean_g"] == pytest.approx(0.15)
    assert led["score"].is_monotonic_decreasing  # sorted by score
    with pytest.raises(ValueError):
        M.residual_ledger(inc, g[:3], h[:3])


def test_residual_pool_picks_largest_absolute_residuals():
    g = np.array([-0.9, -0.8, 0.1, 0.2, 0.05, 0.05])
    pool = M.residual_pool(g, frac=0.5)
    assert pool.sum() == 3 and pool.tolist() == [True, True, False, True, False, False]
    assert M.residual_pool(g, frac=0.05, min_size=1).sum() == 1  # ceil(0.3) -> 1
    assert M.residual_pool(g, frac=2.0).all()


def test_enrichment_hand_example():
    inc = M.user_host_incidence(_frame())
    pool = np.array([True, True, False, True, False])  # U1, U2, U4
    enr = M.enrichment(inc, pool, min_support=2, fdr=0.9).set_index("host")
    # a.com: 2 of 3 pool users vs 2 of 5 overall -> 5/3; Fisher P(X>=2) = C(2,2)C(3,1)/C(5,3) = 0.3
    assert enr.loc["a.com", "enrichment"] == pytest.approx(5 / 3)
    assert enr.loc["a.com", "p_value"] == pytest.approx(0.3)
    assert enr.loc["a.com", "a"] == 2 and enr.loc["a.com", "b"] == 1 and enr.loc["a.com", "c"] == 0
    assert enr.loc["d.com", "enrichment"] == 0.0 and enr.loc["d.com", "p_value"] == 1.0
    assert enr["q_value"].is_monotonic_increasing  # sorted by q
    # BH over 4 tests: 0.3 * 4 / 1 = 1.2 -> capped at 1, so nothing passes even a lenient FDR
    assert enr.loc["a.com", "q_value"] == pytest.approx(1.0)
    assert not enr["significant"].any()
    # a stronger pool (both a.com users are in it): P(X>=2) = C(2,2)C(3,0)/C(5,2) = 0.1, q = 0.4
    strong = M.enrichment(inc, np.array([True, True, False, False, False]), min_support=2, fdr=0.5).set_index("host")
    assert strong.loc["a.com", "p_value"] == pytest.approx(0.1)
    assert strong.loc["a.com", "q_value"] == pytest.approx(0.4)
    assert strong.loc["a.com", "enrichment"] == pytest.approx(2.5)
    assert bool(strong.loc["a.com", "significant"]) and not bool(strong.loc["b.com", "significant"])
    # support gate: min_support=3 removes a.com (2 users)
    assert not M.enrichment(inc, np.array([True, True, False, False, False]), min_support=3, fdr=0.5)["significant"].any()
    assert len(M.enrichment(inc, np.zeros(5, bool))) == 0  # empty pool


# --------------------------------------------------------------------------
# beam search
# --------------------------------------------------------------------------
def test_beam_search_finds_the_planted_set():
    inc, g, h, _ = _planted()
    cands = M.beam_search(inc, g, h, beam_width=20, max_hosts=4, min_users=5, top_n=5)
    assert cands, "the planted hosts must be found"
    top = cands[0]
    assert set(top.hosts) <= {"h0", "h1"} and "h0" in top.hosts
    assert top.sign == -1 and top.direction == "risk_up"
    hits = inc.hits_for(top.hosts)
    assert top.G == pytest.approx(g[hits].sum()) and top.H == pytest.approx(h[hits].sum())
    assert top.n_users == int(hits.sum())
    assert top.score == pytest.approx(0.5 * top.G ** 2 / (top.H + 1.0) - 0.0 * len(top.hosts))
    # deterministic
    again = M.beam_search(inc, g, h, beam_width=20, max_hosts=4, min_users=5, top_n=5)
    assert [c.to_dict() for c in again] == [c.to_dict() for c in cands]


def test_beam_search_constraints_and_diversity():
    inc, g, h, _ = _planted()
    two = M.beam_search(inc, g, h, max_hosts=4, min_users=5, top_n=5, min_set_size=2, per_size=1)
    assert all(len(c.hosts) >= 2 for c in two)
    sizes = [len(c.hosts) for c in two]
    assert len(sizes) == len(set(sizes))  # one candidate per size
    assert max(sizes) <= 4
    single = M.beam_search(inc, g, h, max_hosts=1, min_users=5, top_n=5)
    assert all(len(c.hosts) == 1 for c in single)
    hits = [inc.hits_for(c.hosts) for c in single]
    assert all(M._jaccard(a, b) <= 0.6 for i, a in enumerate(hits) for b in hits[i + 1:])
    # coverage ceiling: 5% of 300 = 15 users; the planted set has 30 -> no candidate
    assert M.beam_search(inc, g, h, max_hosts=4, min_users=5, max_hit_rate=0.05) == []
    # exclusion / pool restriction
    excl = M.beam_search(inc, g, h, max_hosts=1, min_users=5, exclude_hosts=["h0"])
    assert all(c.hosts != ("h0",) for c in excl) and excl and excl[0].hosts == ("h1",)
    pooled = M.beam_search(inc, g, h, max_hosts=2, min_users=5, pool_hosts=["n00", "n01"])
    assert all(set(c.hosts) <= {"n00", "n01"} for c in pooled)
    # hosts below the minimum support are never eligible
    assert M.beam_search(inc, g, h, min_users=1000) == []


def test_candidate_from_hosts_is_the_exact_union_score():
    inc, g, h, _ = _planted()
    c = M.candidate_from_hosts(inc, ["h0", "h1"], g, h)
    hits = inc.hits_for(["h0", "h1"])
    assert c.n_users == int(hits.sum()) == 30
    assert c.G == pytest.approx(g[hits].sum())
    assert c.gain == pytest.approx(0.5 * c.G ** 2 / (c.H + 1.0))
    c2 = M.candidate_from_hosts(inc, ["h0", "h1"], g, h, gamma=0.5, beta=2.0)
    assert c2.score == pytest.approx(c2.gain - 0.5 * 4)


# --------------------------------------------------------------------------
# heterogeneity + whole miner + namer payload
# --------------------------------------------------------------------------
def _sign_conflict():
    """A tag whose hosts split cleanly by residual sign (p = 0.2, base rate 1/6)."""
    n = 240
    y = np.zeros(n, int)
    y[:40] = 1
    hosts = ["h0", "h1", "n0", "n1", "x0", "x1", "x2"]
    X = np.zeros((n, len(hosts)), bool)
    X[:40, 0] = True  # h0: every positive            -> Σg = -32
    X[:20, 1] = True  # h1: half of the positives     -> Σg = -16
    X[40:90, 2] = True  # n0: 50 negatives            -> Σg = +10
    X[90:140, 3] = True  # n1: 50 negatives           -> Σg = +10
    for j in (4, 5, 6):
        X[140 + 20 * (j - 4):160 + 20 * (j - 4), j] = True  # x0..x2: 20 negatives each
    g, h = S.residuals(y, np.full(n, 0.2))
    return M.Incidence(users=[f"U{i:03d}" for i in range(n)], hosts=hosts, matrix=X,
                       n_events=X.astype(np.int64)), g, h, y


def test_heterogeneity_candidates():
    inc, g, h, y = _sign_conflict()
    tag_hosts = {"tag_mixed": ["h0", "h1", "n0", "n1"]}
    cands = M.heterogeneity_candidates(inc, g, h, tag_hosts, min_users=5, min_set_size=2, max_per_tag=2)
    assert {tuple(c.hosts) for c in cands} == {("h0", "h1"), ("n0", "n1")}
    assert all(c.parent == "tag_mixed" and c.source == "heterogeneity" for c in cands)
    assert cands[0].hosts == ("h0", "h1") and cands[0].n_users == 40  # highest score first
    assert cands[0].direction == "risk_up" and cands[1].direction == "risk_down"
    # one candidate per tag by default
    assert len(M.heterogeneity_candidates(inc, g, h, tag_hosts, min_users=5, min_set_size=2)) == 1
    # "tag minus one host" is not a split; a tag without sign conflict has nothing to split
    assert M.heterogeneity_candidates(inc, g, h, {"t": ["h0", "h1", "n0"]}, min_users=5, min_set_size=2) == []
    assert M.heterogeneity_candidates(inc, g, h, {"t": ["h0", "h1"]}, min_users=5, min_set_size=2) == []


def test_mine_candidates_end_to_end():
    inc, g, h, _ = _sign_conflict()
    out = M.mine_candidates(inc, g, h, top_n=3, max_hosts=3, min_users=5, pool_frac=0.2,
                            tag_hosts={"tag_mixed": ["h0", "h1", "n0", "n1"]}, max_heterogeneity=1)
    assert set(out) == {"ledger", "pool_mask", "enrichment", "candidates"}
    assert out["pool_mask"].sum() == 48  # ceil(0.2 * 240)
    assert len(out["ledger"]) == inc.n_hosts
    assert out["ledger"].iloc[0]["host"] == "h0"  # strongest single host first
    assert 1 <= len(out["candidates"]) <= 4
    for c in out["candidates"]:
        assert c.evidence and all({"host", "g", "h", "n"} <= set(e) for e in c.evidence)
    assert out["candidates"][0].hosts == ("h0", "h1")  # beam search finds the planted pair
    assert any(c.source == "heterogeneity" and c.parent == "tag_mixed" for c in out["candidates"])


def test_namer_payload_matches_the_dsh_contract():
    inc, g, h, _ = _planted()
    cand = M.candidate_from_hosts(inc, ["h0", "h1"], g, h, source="beam", evidence=M.host_evidence(inc, g, h, ["h0", "h1"]))
    payload = M.namer_payload(cand, "round-001-subgroup-0", existing_labels=[{"id": "x", "name": "X", "definition": "d"}],
                              playbook_rules=[{"id": "R-1", "text": "t"}])
    assert set(payload) == {"schema_version", "task_id", "hosts", "evidence", "existing_labels",
                            "playbook_rules", "constraints"}
    assert payload["schema_version"] == "agentxgb.namer.input.v1"
    assert payload["hosts"] == ["h0", "h1"] and payload["constraints"] == {"max_hosts": 50}
    assert all(e["direction"] == "risk_up" for e in payload["evidence"])
    assert all("parent_label" not in e for e in payload["evidence"])
    cand.parent = "topic.x"
    p2 = M.namer_payload(cand, "t", max_hosts=1)
    assert p2["hosts"] == ["h0"] and p2["evidence"][0]["parent_label"] == "topic.x"
