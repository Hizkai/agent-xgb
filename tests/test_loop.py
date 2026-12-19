"""Tests for agentxgb.loop: namer client, candidate node, gates, and an
end-to-end growth round on a tiny synthetic train split with a fake namer
(no LLM call is made from the test suite)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentxgb import data, dsh_agents, evaluation
from agentxgb import loop as L
from agentxgb import taxonomy as tx


# --------------------------------------------------------------------------
# tiny synthetic train split
# --------------------------------------------------------------------------
def _write_tiny_train(path: Path, n_users: int = 300, n_pos: int = 60, n_events: int = 8,
                      n_noise_hosts: int = 480, seed: int = 0) -> None:
    """A planted semantic pair plus frequency decoys; everything else is noise.

    * positives 0-29 visit ``a00.com``, positives 30-59 visit ``z00.com``
      (plus 20 negatives each) -> the pair hits 60 positives + 40 negatives;
    * ``m00.com`` / ``m01.com`` are random 100-user hosts and ``q00.com`` a
      random 50-user host: in the frequency ranking the decoys sit next to the
      planted hosts, so the same-cardinality frequency control of the pair is a
      pure decoy (positives at the base rate) and not the pair itself;
    * every user has exactly ``n_events`` events, so the structural features
      carry no signal.
    """
    rng = np.random.default_rng(seed)
    noise = [f"n{i:03d}.com" for i in range(n_noise_hosts)]
    pos = list(range(n_pos))
    neg = list(range(n_pos, n_users))
    fixed: dict[int, list[str]] = {}

    def add(users, host):
        for u in users:
            fixed.setdefault(int(u), []).append(host)

    add(pos[:n_pos // 2], "a00.com")
    add(pos[n_pos // 2:], "z00.com")
    add(rng.choice(neg, 20, replace=False).tolist(), "a00.com")
    add(rng.choice(neg, 20, replace=False).tolist(), "z00.com")
    for host, k in (("m00.com", 100), ("m01.com", 100), ("q00.com", 50)):
        add(rng.choice(n_users, k, replace=False).tolist(), host)

    t0 = datetime(2010, 1, 1, 8, 0, 0)
    rows = []
    for u in range(n_users):
        hosts = list(fixed.get(u, []))
        while len(hosts) < n_events:
            hosts.append(noise[int(rng.integers(0, n_noise_hosts))])
        times = sorted(t0 + timedelta(hours=int(rng.integers(0, 24 * 30)), minutes=int(rng.integers(0, 60)))
                      for _ in range(n_events))
        rows.append((f"U{u:03d}", "~".join(f"http://{h}/p/{k}" for k, h in enumerate(hosts)),
                     "~".join(t.isoformat() for t in times), int(u < n_pos)))
    pq.write_table(pa.table({
        "sample_id": [r[0] for r in rows],
        "urls": [r[1] for r in rows],
        "timestamps": [r[2] for r in rows],
        "flag": [r[3] for r in rows],
    }), path / "train_df.parquet")


@pytest.fixture()
def tiny(tmp_path: Path, monkeypatch):
    _write_tiny_train(tmp_path)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path / "cache")
    return tmp_path


def _cfg(tmp_path: Path, **kw) -> L.LoopConfig:
    """Tiny-split config.  ``retest_mode="oof"`` is pinned so the end-to-end
    tests keep exercising the validated (biased) path; the unbiased nested
    default has its own test below."""
    base = dict(rounds=1, max_candidates=2, min_users=3, n_placebo=50, n_control_reps=50, n_boot=500,
                retest=True, retest_B=2000, retest_mode="oof", out_dir=tmp_path / "out",
                case_library=tmp_path / "cases.jsonl", namer_cache=tmp_path / "namer_cache.json",
                oof_cache=False)
    base.update(kw)
    return L.LoopConfig(**base)


def _ok_response(hosts, name="合成类目", axis="topic", matchers=None):
    return {
        "schema_version": "agentxgb.namer.v1", "status": "ok", "name": name,
        "definition": "测试用合成类目", "axis": axis,
        "matcher": {"matchers": matchers or [{"type": "host_dict", "expr": list(hosts), "matcher_v": 1}],
                    "matcher_combine": "any"},
        "positive_examples": list(hosts),
        "counter_examples": [{"host": "other.example", "reason": "not part of the mined subgroup"}],
        "boundary_examples": [], "mechanism": "synthetic", "confidence": 0.8, "reason": None,
    }


@pytest.fixture()
def ok_namer(monkeypatch):
    calls: list[dict] = []

    def fake(role, payload, timeout_s=300, **kw):
        calls.append(payload)
        resp = _ok_response(payload["hosts"])
        dsh_agents.validate_role_result(role, resp, payload)  # the fake must satisfy the real contract
        return resp

    monkeypatch.setattr(dsh_agents, "run_agent", fake)
    return calls


# --------------------------------------------------------------------------
# namer client
# --------------------------------------------------------------------------
def test_namer_client_caches_validated_responses(tmp_path):
    payload = {"schema_version": "agentxgb.namer.input.v1", "task_id": "t1", "hosts": ["a.com"]}
    calls = []

    def runner(role, p, timeout_s=300):
        calls.append(p)
        return _ok_response(p["hosts"])

    client = L.NamerClient(cache_path=tmp_path / "c.json", runner=runner)
    r1 = client.name(payload)
    r2 = client.name(payload)
    assert r1.status == "ok" and r1.source == "dsh" and not r1.error
    assert r2.source == "cache" and len(calls) == 1
    assert client.n_calls == 1 and client.n_cache_hits == 1
    # a new client reuses the persisted cache
    again = L.NamerClient(cache_path=tmp_path / "c.json", runner=runner)
    assert again.name(payload).source == "cache" and len(calls) == 1
    assert json.loads((tmp_path / "c.json").read_text())[L.NamerClient.key(payload)]["response"]["status"] == "ok"
    # a different payload is a different cache entry
    assert client.name({**payload, "hosts": ["b.com"]}).source == "dsh" and len(calls) == 2


def test_namer_client_abstain_error_and_disabled(tmp_path):
    payload = {"schema_version": "agentxgb.namer.input.v1", "task_id": "t1", "hosts": ["a.com"]}
    abstain = {**_ok_response(["a.com"]), "status": "abstain", "name": None, "definition": None, "axis": None,
               "matcher": None, "positive_examples": [], "counter_examples": [], "boundary_examples": [],
               "mechanism": None, "confidence": 0.0, "reason": "no shared meaning"}
    c1 = L.NamerClient(cache_path=tmp_path / "c1.json", runner=lambda *a, **k: abstain)
    assert c1.name(payload).status == "abstain"  # abstentions are cached like any other verdict

    def boom(*a, **k):
        raise dsh_agents.DshTimeoutError("timed out")

    c2 = L.NamerClient(cache_path=tmp_path / "c2.json", runner=boom)
    r = c2.name(payload)
    assert r.status == "error" and "DshTimeoutError" in r.error and c2.n_errors == 1

    c3 = L.NamerClient(cache_path=tmp_path / "c3.json", runner=lambda *a, **k: {"schema_version": "wrong"})
    assert c3.name(payload).status == "error"
    c4 = L.NamerClient(cache_path=tmp_path / "c4.json", enabled=False, runner=lambda *a, **k: 1 / 0)
    assert c4.name(payload).status == "error" and c4.n_calls == 0


def test_fallback_naming_satisfies_the_namer_contract():
    resp = L.fallback_naming(["a.com", "b.com"], "timeout")
    dsh_agents.validate_role_result("namer", resp)
    assert resp["confidence"] == 0.0 and "namer_error_fallback" in resp["reason"]


# --------------------------------------------------------------------------
# candidate node / gates / protocol helpers
# --------------------------------------------------------------------------
def _cand(hosts=("a.com",), sign=-1):
    from agentxgb import miner as M

    return M.MinedCandidate(hosts=tuple(hosts), score=1.0, gain=1.0, G=-1.0, H=0.5, n_users=10, sign=sign)


def test_candidate_node_from_namer_response():
    node = L.candidate_node(_cand(), _ok_response(["a.com"], name="Cloud Storage"), round_no=2, prompt_hash="ph")
    assert node.id == "mined.r2.cloud_storage" and node.state == "proposed" and node.axis == "topic"
    assert node.matchers[0].type == "host_dict" and node.anchors["neg"] == ["other.example"]
    assert node.axioms["monotone"] == 1  # risk_up -> more hits should raise the score
    assert node.lineage["prompt_hash"] == "ph" and node.lineage["direction"] == "risk_up"
    assert L.candidate_node(_cand(sign=1), _ok_response(["a.com"]), 2, "ph").axioms["monotone"] == -1
    # non-ASCII names fall back to the top host; collisions get a suffix
    taken = {"mined.r2.a_com"}
    n2 = L.candidate_node(_cand(), _ok_response(["a.com"], name="云存储"), 2, "ph", taken=taken)
    assert n2.id == "mined.r2.a_com_2"
    # an unknown axis is coerced; an unknown matcher type is refused
    assert L.candidate_node(_cand(), _ok_response(["a.com"], axis="colour"), 1, "ph").axis == "topic"
    with pytest.raises(tx.MatcherError):
        L.candidate_node(_cand(), _ok_response(["a.com"], matchers=[{"type": "url_pattern", "expr": "a.com/*",
                                                                     "matcher_v": 1}]), 1, "ph")


def test_check_gates_thresholds():
    def delta(auc, lo, mde, r5_lo=-0.01, ap_lo=-0.005):
        return {"delta": {"roc_auc": auc, "average_precision": 0.01, "recall_at_5pct": 0.02},
                "ci_low": {"roc_auc": lo, "average_precision": ap_lo, "recall_at_5pct": r5_lo},
                "ci_high": {"roc_auc": 0.2, "average_precision": 0.1, "recall_at_5pct": 0.1},
                "se": {"roc_auc": mde / 2.8}, "mde80": {"roc_auc": mde}}

    folds_ok = {"fold0": {"roc_auc": 0.02}, "fold1": {"roc_auc": 0.01}}
    folds_bad = {"fold0": {"roc_auc": 0.02}, "fold1": {"roc_auc": -0.01}}
    g = L.check_gates(delta(0.05, 0.01, 0.03), folds_ok)["gates"] if False else L.check_gates(delta(0.05, 0.01, 0.03), folds_ok)
    assert all(g[k]["pass"] for k in ("G1", "G2", "G3", "G4", "G5")) and g["all_pass_G1_G5"]
    assert g["G6"]["pass"] is False  # human sign-off is never self-granted
    assert not L.check_gates(delta(0.05, -0.001, 0.03), folds_ok)["G1"]["pass"]  # CI includes 0
    assert not L.check_gates(delta(0.05, 0.01, 0.03), folds_bad)["G2"]["pass"]  # folds disagree
    assert not L.check_gates(delta(0.02, 0.01, 0.05), folds_ok)["G3"]["pass"]  # below MDE80
    assert not L.check_gates(delta(0.008, 0.001, 0.005), folds_ok)["G3"]["pass"]  # below the 0.01 target line
    assert not L.check_gates(delta(0.05, 0.01, 0.03, r5_lo=-0.06), folds_ok)["G4"]["pass"]
    assert not L.check_gates(delta(0.05, 0.01, 0.03, ap_lo=-0.04), folds_ok)["G5"]["pass"]


def test_oof_predict_and_digest(tiny):
    y = np.array([1, 1, 0, 0, 0, 0, 1, 0])
    X = pd.DataFrame({"a": np.arange(8, dtype=float), "b": [0.0] * 8})
    oof = L.oof_predict(X, y)
    assert oof.shape == (8,) and ((oof >= 0) & (oof <= 1)).all()
    d = L.frame_digest(X, y)
    assert d == L.frame_digest(X.copy(), y.copy())
    assert d != L.frame_digest(X.assign(a=X["a"] + 1), y)
    assert d != L.frame_digest(X, 1 - y)
    cache = L.OofCache(cache_dir=tiny / "cache2")
    p1, hit1 = cache.get_or_fit(X, y)
    p2, hit2 = cache.get_or_fit(X, y)
    assert not hit1 and hit2 and np.allclose(p1, p2)


def test_loop_config_refuses_other_splits(tmp_path):
    with pytest.raises(ValueError):
        L.LoopConfig(split="test")
    with pytest.raises(ValueError):
        L.LoopConfig(retest_mode="boot")
    with pytest.raises(ValueError):
        L.LoopConfig(namer_fallback="guess")


# --------------------------------------------------------------------------
# end-to-end rounds (fake namer, tiny train split)
# --------------------------------------------------------------------------
def test_round_with_named_candidate_reaches_shadow_and_retest(tiny, ok_namer):
    res = L.run_growth_loop(_cfg(tiny))
    assert res["splits_read"] == ["train"]
    # B0 + the three seed leaves that still have a rule on this host inventory:
    # intent.job_hunt (path regex) and the two host-regex tags (leak / monitoring)
    assert res["main"]["n_columns"] == 22 + 3 * len(L.F.DEFAULT_TEMPLATES)
    round1 = res["rounds"][0]
    cases = round1["cases"]
    assert len(cases) == 2 and len(ok_namer) == 2  # one DSH-style call per candidate
    assert all(c["naming"]["source"] == "dsh" for c in cases)
    shadows = [c for c in cases if c["verdict"] == "shadow"]
    assert shadows, [(c["verdict"], c["reasons"]) for c in cases]
    best = next(c for c in cases if c.get("selected"))
    assert best["verdict"] == "shadow" and best["proposal"]["op"] in ("derive", "split")
    assert {"a00.com", "z00.com"} <= set(best["mined"]["hosts"])  # the planted pair (the miner may add a host)
    assert len(best["mined"]["hosts"]) <= 3
    assert best["evidence"][best["proposal"]["op"]]["controls"]["ci_low_gate"] > 0
    # the taxonomy gained exactly one edit op, as a shadow node
    tax = tx.Taxonomy.load(tiny / "out" / "taxonomy_round_1.json")
    assert tax.round == 1 and len(tax) in (34, 35) and len(tax.by_state("shadow")) in (4, 5)
    new_ids = set(tax.nodes) - set(tx.seed_taxonomy().nodes)
    assert len(new_ids) <= 2 and all(tax.get(t).state == "shadow" for t in new_ids)
    # paired retest ran and never self-promotes
    rt = best["retest"]
    assert rt["mode"] == "oof" and rt["paired_delta"]["B"] == 2000
    assert rt["gates"]["G6"]["pass"] is False
    assert rt["decision"] in ("stay_shadow", "promote_pending_human")
    assert rt["paired_delta"]["delta"]["roc_auc"] > 0  # planted signal, strong enough to show up
    # artefacts
    assert (tiny / "out" / "run.json").exists() and (tiny / "out" / "report.md").exists()
    lines = [json.loads(x) for x in (tiny / "cases.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and {x["case_id"] for x in lines} == {c["case_id"] for c in cases}
    # a second run reuses the namer cache: no further calls, same verdicts
    ok_namer.clear()
    res2 = L.run_growth_loop(_cfg(tiny, out_dir=tiny / "out2", case_library=tiny / "cases2.jsonl"))
    assert ok_namer == [] and res2["namer"]["cache_hits"] == 2
    assert [c["verdict"] for c in res2["rounds"][0]["cases"]] == [c["verdict"] for c in cases]


def test_round_with_abstaining_namer_changes_nothing(tiny, monkeypatch):
    monkeypatch.setattr(dsh_agents, "run_agent", lambda role, payload, timeout_s=300, **kw: {
        "schema_version": "agentxgb.namer.v1", "status": "abstain", "name": None, "definition": None, "axis": None,
        "matcher": None, "positive_examples": [], "counter_examples": [], "boundary_examples": [],
        "mechanism": None, "confidence": 0.0, "reason": "no shared meaning"})
    res = L.run_growth_loop(_cfg(tiny, retest=False))
    cases = res["rounds"][0]["cases"]
    assert cases and all(c["verdict"] == "rejected" for c in cases)
    assert all(c["reasons"][0]["code"] == "R-NAMER-ABSTAIN" for c in cases)
    assert res["rounds"][0]["taxonomy_version_before"] == res["rounds"][0]["taxonomy_version_after"]
    assert all(c["retest"] is None for c in cases)


def test_namer_failure_falls_back_to_a_rule_name_and_never_shadows(tiny, monkeypatch):
    def boom(*a, **k):
        raise dsh_agents.DshProcessError("exit 1", returncode=1)

    monkeypatch.setattr(dsh_agents, "run_agent", boom)
    res = L.run_growth_loop(_cfg(tiny, retest=False))
    cases = res["rounds"][0]["cases"]
    assert cases and all(c["verdict"] == "proposed" for c in cases)  # capped: needs a human name
    assert all(c["naming"]["source"] == "fallback_rule" for c in cases)
    assert all(any(r["code"] == "R-NAMER-FALLBACK" for r in c["reasons"]) for c in cases)
    assert res["rounds"][0]["n_shadow"] == 0
    assert res["rounds"][0]["taxonomy_version_before"] == res["rounds"][0]["taxonomy_version_after"]


def test_skip_fallback_drops_candidates(tiny, monkeypatch):
    monkeypatch.setattr(dsh_agents, "run_agent", lambda *a, **k: 1 / 0)
    res = L.run_growth_loop(_cfg(tiny, retest=False, namer_fallback="skip"))
    cases = res["rounds"][0]["cases"]
    assert all(c["verdict"] == "rejected" and c["reasons"][0]["code"] == "R-NAMER-ERROR" for c in cases)


def test_sensitive_proposal_is_rejected(tiny, monkeypatch):
    monkeypatch.setattr(dsh_agents, "run_agent", lambda role, payload, timeout_s=300, **kw: _ok_response(
        payload["hosts"], name="在线博彩站点", axis="topic"))
    res = L.run_growth_loop(_cfg(tiny, retest=False))
    cases = res["rounds"][0]["cases"]
    assert all(c["verdict"] == "rejected" for c in cases)
    assert all(any(r["code"] == "R-SENSITIVE" for r in c["reasons"]) for c in cases)
    assert all(c["evidence"] == {} for c in cases)  # never scored


def test_matcher_that_hits_nothing_is_rejected(tiny, monkeypatch):
    monkeypatch.setattr(dsh_agents, "run_agent", lambda role, payload, timeout_s=300, **kw: _ok_response(
        ["does-not-exist.example"]))
    res = L.run_growth_loop(_cfg(tiny, retest=False))
    assert all(any(r["code"] == "R-MATCHER-EMPTY" for r in c["reasons"]) for c in res["rounds"][0]["cases"])


def test_nested_is_the_default_retest_mode(tiny, ok_namer):
    # the unbiased (user-disjoint) retest is the default everywhere; oof stays available
    assert L.LoopConfig().retest_mode == "nested"
    assert L.build_parser().parse_args([]).retest_mode == "nested"
    assert L.build_parser().parse_args(["--retest-mode", "oof"]).retest_mode == "oof"
    # a run that never mentions retest_mode mines + fits on one half and scores the other
    cfg = L.LoopConfig(rounds=1, max_candidates=1, min_users=3, n_placebo=50, n_control_reps=50, n_boot=500,
                       retest=True, retest_B=2000, out_dir=tiny / "out",
                       case_library=tiny / "cases.jsonl", namer_cache=tiny / "namer_cache.json",
                       oof_cache=False)
    res = L.run_growth_loop(cfg)
    rd = res["rounds"][0]
    assert res["config"]["retest_mode"] == "nested" and rd["retest_mode"] == "nested"
    assert rd["mine_set"]["n"] == 150 and rd["mine_set"]["eval_n"] == 150
    assert rd["mine_set"]["n_pos"] + rd["mine_set"]["eval_n_pos"] == 60
    rt = rd["cases"][0]["retest"]
    assert rt is None or (rt["mode"] == "nested" and rt["paired_delta"]["n"] == 150
                          and set(rt["fold_deltas"]) == {"fold0", "fold1"})


def test_no_llm_run_makes_no_calls(tiny, monkeypatch):
    monkeypatch.setattr(dsh_agents, "run_agent", lambda *a, **k: 1 / 0)
    res = L.run_growth_loop(_cfg(tiny, use_llm=False, retest=False))
    assert res["namer"]["calls"] == 0
    assert all(c["verdict"] == "proposed" for c in res["rounds"][0]["cases"])
