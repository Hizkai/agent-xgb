"""Tests for agentxgb.taxonomy: schema, matchers, hit computation, ops, seed."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from agentxgb import taxonomy as T


def _events() -> pl.DataFrame:
    """Three users with a small, fully enumerable event stream."""
    t0 = datetime(2010, 1, 1, 9, 0, 0)
    rows = []

    def add(sid, host, path, minutes):
        rows.append((sid, t0 + timedelta(minutes=minutes), host, path))

    # U1: 3x a.com root, 1x a.com/jobs/x, 2x b.com (night), 1x c.com on a Sunday
    add("U1", "a.com", "/", 0)
    add("U1", "a.com", "/", 1)
    add("U1", "a.com", "/", 2)
    add("U1", "a.com", "/jobs/x", 3)
    add("U1", "b.com", "/p", 60 * 15)  # 00:00 next day -> night
    add("U1", "b.com", "/p", 60 * 15 + 1)
    add("U1", "c.com", "/", 60 * 24 * 5)  # 2010-01-06 is a Wednesday; +2 days -> Saturday below
    add("U1", "c.com", "/", 60 * 24 * 7)  # Sunday
    # U2: only d.com
    add("U2", "d.com", "/", 0)
    add("U2", "d.com", "/q", 10)
    # U3: a.com/jobs/x twice on two days, www.keylogger.example once
    add("U3", "a.com", "/jobs/x", 0)
    add("U3", "a.com", "/jobs/x", 60 * 24)
    add("U3", "www.keylogger.example", "/", 60 * 24 + 5)
    return pl.DataFrame(rows, schema={"sample_id": pl.String, "ts": pl.Datetime("us"),
                                      "host": pl.String, "path": pl.String}, orient="row")


def _node(tag_id="t.x", **kw) -> T.TagNode:
    base = dict(id=tag_id, name="X", state="active",
                matchers=[T.Matcher("host_dict", ["a.com"], 1)])
    base.update(kw)
    return T.TagNode(**base)


# --------------------------------------------------------------------------
# schema validation
# --------------------------------------------------------------------------
def test_tag_node_validation():
    with pytest.raises(T.TaxonomyError):
        _node("Bad Id")
    with pytest.raises(T.TaxonomyError):
        _node(axis="colour")
    with pytest.raises(T.TaxonomyError):
        _node(partition="hard")
    with pytest.raises(T.TaxonomyError):
        _node(state="unknown")
    with pytest.raises(T.TaxonomyError):
        _node(matcher_combine="xor")
    with pytest.raises(T.TaxonomyError):
        _node(name="  ")
    with pytest.raises(T.MatcherError):
        T.Matcher("host_regex", "([unclosed")


def test_matcher_normalises_hosts_and_defaults():
    m = T.Matcher("host_dict", "A.COM.", 1)
    assert m.expr == ["a.com"]
    node = _node()
    assert node.stats["importance_history"] == []
    assert set(node.stats) == set(T.STATS_KEYS)
    assert node.anchors == {"pos": [], "neg": [], "boundary": []}
    assert node.axioms["monotone"] == 0
    assert node.matcher_v == 1


def test_taxonomy_add_checks():
    tax = T.Taxonomy()
    tax.add(_node("t.a"))
    with pytest.raises(T.TaxonomyError):
        tax.add(_node("t.a"))
    with pytest.raises(T.TaxonomyError):
        tax.add(_node("t.b", parent="missing"))
    assert tax.children("t.a") == []
    assert tax.roots() == ["t.a"]


# --------------------------------------------------------------------------
# matchers
# --------------------------------------------------------------------------
def test_host_dict_and_regex_matchers():
    hosts = ["a.com", "www.keylogger.example", "b.com"]
    paths = ["/", "/", "/p"]
    assert T.Matcher("host_dict", ["a.com"]).type == "host_dict"
    ct = T.CompiledTag("t", "any", (T.Matcher("host_dict", ["a.com", "b.com"]),))
    assert ct.match_arrays(hosts, paths).tolist() == [True, False, True]
    ct = T.CompiledTag("t", "any", (T.Matcher("host_regex", r"keylogger|spyware"),))
    assert ct.match_arrays(hosts, paths).tolist() == [False, True, False]
    ct = T.CompiledTag("t", "any", (T.Matcher("path_regex", r"^/p$"),))
    assert ct.match_arrays(hosts, paths).tolist() == [False, False, True]
    ct = T.CompiledTag("t", "any", (T.Matcher("url_pattern", "*.com/p*"),))
    assert ct.match_arrays(hosts, paths).tolist() == [False, False, True]


def test_matcher_combine_any_and_all():
    hosts = ["a.com", "a.com", "b.com"]
    paths = ["/", "/jobs/x", "/jobs/x"]
    m_host = T.Matcher("host_dict", ["a.com"])
    m_path = T.Matcher("path_regex", r"^/jobs/")
    assert T.CompiledTag("t", "any", (m_host, m_path)).match_arrays(hosts, paths).tolist() == [True, True, True]
    # AND: host_dict alone would take every path of a.com; the path condition narrows it
    assert T.CompiledTag("t", "all", (m_host, m_path)).match_arrays(hosts, paths).tolist() == [False, True, False]


def test_llm_judge_is_a_placeholder():
    tax = T.Taxonomy()
    tax.add(_node("t.j", matchers=[T.Matcher("llm_judge", "is a job page")]))
    ct = tax.compile("t.j")
    assert not ct.compilable and "llm_judge" in ct.reason
    with pytest.raises(T.MatcherError):
        ct.match_arrays(["a.com"], ["/"])
    with pytest.raises(T.MatcherError):
        ct.event_expr()
    assert tax.feature_tags() == []


def test_empty_host_dict_is_not_a_rule():
    tax = T.Taxonomy()
    tax.add(_node("t.empty", matchers=[T.Matcher("host_dict", [])]))
    assert not tax.compile("t.empty").compilable and "empty" in tax.compile("t.empty").reason
    assert tax.feature_tags() == []
    # an empty dictionary combined with a regex is still a rule (the regex does the work)
    tax.add(_node("t.regex", matchers=[T.Matcher("host_dict", []), T.Matcher("host_regex", "a\\.com")]))
    assert tax.compile("t.regex").compilable


def test_event_expr_matches_arrays():
    ev = _events()
    units = T.unit_table(ev)
    ct = T.CompiledTag("t", "all", (T.Matcher("host_dict", ["a.com"]), T.Matcher("path_regex", r"^/jobs/")))
    via_expr = ev.lazy().select(ct.event_expr().alias("h")).collect()["h"].to_list()
    uh = units.with_columns(pl.Series("h", ct.match_arrays(units["host"].to_list(), units["path"].to_list())))
    via_units = ev.join(uh.select("host", "path", "h"), on=["host", "path"], how="left")["h"].to_list()
    assert via_expr == via_units
    assert sum(via_expr) == 3


# --------------------------------------------------------------------------
# hits / overlap / coverage
# --------------------------------------------------------------------------
def test_hit_users_and_consistency():
    ev = _events()
    tax = T.Taxonomy()
    tax.add(_node("t.a", matchers=[T.Matcher("host_dict", ["a.com"])]))
    tax.add(_node("t.jobs", matchers=[T.Matcher("host_dict", ["a.com"]), T.Matcher("path_regex", r"^/jobs/")],
                  matcher_combine="all"))
    hits = tax.hit_users(ev, sample_ids=["U1", "U2", "U3"])
    assert hits.index.tolist() == ["U1", "U2", "U3"]
    assert hits["t.a"].tolist() == [True, False, True]
    assert hits["t.jobs"].tolist() == [True, False, True]
    ev_hits = tax.match_events(ev, sample_ids=None) if False else tax.match_events(ev)
    assert ev_hits.select(T.hit_column("t.jobs")).collect()["hit::t.jobs"].sum() == 3


def test_overlap_and_coverage():
    ev = _events()
    tax = T.Taxonomy()
    tax.add(_node("t.a", matchers=[T.Matcher("host_dict", ["a.com"])]))
    tax.add(_node("t.ab", matchers=[T.Matcher("host_dict", ["a.com", "b.com"])]))
    tax.add(_node("t.d", matchers=[T.Matcher("host_dict", ["d.com"])]))
    ov = tax.overlap(ev, "t.a", "t.ab")
    assert ov["units_a"] == 2 and ov["units_b"] == 3 and ov["units_inter"] == 2
    assert ov["overlap_coeff"] == 1.0
    assert ov["jaccard"] == pytest.approx(2 / 3)
    assert tax.overlap(ev, "t.a", "t.d")["overlap_coeff"] == 0.0
    cov = tax.coverage(ev, states=("active",))
    assert cov["n_users"] == 3 and cov["user_coverage"] == 1.0  # a.com/b.com/d.com touch all three users
    assert cov["event_coverage"] == pytest.approx(10 / 13)  # 4 + 2 (a.com) + 2 (b.com) + 2 (d.com) of 13 events


def test_feature_tags_are_active_leaves():
    tax = T.Taxonomy()
    tax.add(_node("p", matchers=[T.Matcher("host_dict", ["a.com"])]))
    tax.add(_node("p.c1", parent="p", partition="exclusive", matchers=[T.Matcher("host_dict", ["a.com"])]))
    tax.add(_node("p.c2", parent="p", partition="exclusive", state="shadow",
                  matchers=[T.Matcher("host_dict", ["b.com"])]))
    tax.add(_node("q", state="dormant", matchers=[T.Matcher("host_dict", ["c.com"])]))
    assert tax.feature_tags() == ["p.c1"]  # p has an active child -> not a leaf
    tax2 = tax.set_state("p.c1", "deprecated")
    assert tax2.feature_tags() == ["p"]
    assert tax.feature_tags() == ["p.c1"]  # set_state is pure


# --------------------------------------------------------------------------
# versioning / serialisation
# --------------------------------------------------------------------------
def test_hashes_and_serialisation_roundtrip():
    tax = T.Taxonomy(round=3, meta={"note": "x"})
    tax.add(_node("t.a", definition="first"))
    tax.edges.append(T.Edge(src=None, dst="t.a", type="derive", round=3))
    v, tags_h, rules_h = tax.version, tax.tags_hash(), tax.rules_hash()
    back = T.Taxonomy.from_json(tax.to_json())
    assert back.to_dict() == tax.to_dict()
    assert back.version == v
    y = T.Taxonomy.from_yaml(tax.to_yaml())
    assert y.to_dict() == tax.to_dict()
    assert json.loads(tax.to_json())["schema"] == "agentxgb.taxonomy.v1"
    # definition change moves the tag hash only; matcher change moves the rules hash only
    d = tax.copy()
    d.get("t.a").definition = "second"
    assert d.tags_hash() != tags_h and d.rules_hash() == rules_h
    r = tax.copy()
    r.get("t.a").matchers = [T.Matcher("host_dict", ["a.com", "b.com"], 2)]
    assert r.rules_hash() != rules_h and r.tags_hash() == tags_h
    assert tax.joint_version(templates="tpl", as_of="fp") != tax.joint_version(templates="tpl2", as_of="fp")


def test_save_and_load(tmp_path):
    tax = T.Taxonomy()
    tax.add(_node("t.a"))
    p = tax.save(tmp_path / "tax.json")
    assert T.Taxonomy.load(p).to_dict() == tax.to_dict()
    p = tax.save(tmp_path / "tax.yaml")
    assert T.Taxonomy.load(p).to_dict() == tax.to_dict()


# --------------------------------------------------------------------------
# edit operators
# --------------------------------------------------------------------------
def test_derive_is_pure_and_records_lineage():
    tax = T.Taxonomy()
    tax.add(_node("t.a"))
    new = _node("t.new", state="proposed", matchers=[T.Matcher("host_dict", ["z.com"])])
    out = tax.apply(T.Derive(node=new, round=2, evidence={"prompt_hash": "abc"}, gain=1.5))
    assert "t.new" not in tax  # original untouched
    assert out.get("t.new").state == "shadow"
    assert out.get("t.new").lineage["op"] == "derive" and out.get("t.new").lineage["round"] == 2
    assert out.edges[-1].type == "derive" and out.edges[-1].gain == 1.5
    assert out.round == 2 and out.version != tax.version
    with pytest.raises(T.TaxonomyError):
        tax.apply(T.Derive(node=_node("t.a")))


def test_split_sets_exclusive_children_under_the_parent():
    tax = T.Taxonomy()
    tax.add(_node("p", matchers=[T.Matcher("host_dict", ["a.com", "b.com"])]))
    out = tax.apply(T.Split(parent="p", children=[_node("p.a", matchers=[T.Matcher("host_dict", ["a.com"])]),
                                                 _node("p.b", matchers=[T.Matcher("host_dict", ["b.com"])])],
                            round=1, coverage=0.96))
    assert out.children("p") == ["p.a", "p.b"]
    for c in ("p.a", "p.b"):
        assert out.get(c).partition == "exclusive" and out.get(c).state == "shadow"
        assert out.get(c).axis == out.get("p").axis
    assert [e.type for e in out.edges] == ["split", "split"]
    assert out.edges[0].evidence["coverage"] == 0.96
    assert out.get("p").state == "active"  # parent stays until promotion
    with pytest.raises(T.TaxonomyError):
        tax.apply(T.Split(parent="p", children=[_node("p.only")]))


def test_refine_bumps_matcher_version():
    tax = T.Taxonomy()
    tax.add(_node("t.a"))
    out = tax.apply(T.Refine(node="t.a", matchers=[T.Matcher("host_dict", ["a.com", "b.com"])], round=4,
                             definition="widened"))
    n = out.get("t.a")
    assert n.matcher_v == 2 and n.definition_v == 2
    assert out.edges[-1].type == "replace"
    assert out.edges[-1].evidence["matcher_v_from"] == 1
    assert tax.get("t.a").matcher_v == 1


def test_merge_and_retire():
    tax = T.Taxonomy()
    tax.add(_node("t.a", matchers=[T.Matcher("host_dict", ["a.com"])]))
    tax.add(_node("t.b", matchers=[T.Matcher("host_dict", ["b.com"])]))
    merged = tax.apply(T.Merge(sources=["t.a", "t.b"], target="t.a", round=1))
    assert merged.get("t.b").state == "merged" and merged.get("t.a").state == "active"
    assert merged.edges[-1].type == "merge" and merged.edges[-1].dst == "t.a"
    retired = tax.apply(T.Retire(node="t.b", reason="importance < eps", round=2, into="t.a"))
    assert retired.get("t.b").state == "deprecated"
    assert retired.get("t.b").lineage["retire_reason"] == "importance < eps"
    assert retired.edges[-1].type == "subsume"


def test_stats_and_importance_history():
    tax = T.Taxonomy()
    tax.add(_node("t.a"))
    out = tax.update_stats("t.a", G_tag=1.2, n_users=10)
    assert out.get("t.a").stats["G_tag"] == 1.2
    out = out.record_importance("t.a", round=1, value=0.03)
    out = out.record_importance("t.a", round=2, value=0.02)
    hist = out.get("t.a").stats["importance_history"]
    assert [h["round"] for h in hist] == [1, 2] and hist[0]["kind"] == "group_perm"
    with pytest.raises(T.TaxonomyError):
        tax.update_stats("t.a", not_a_key=1)


# --------------------------------------------------------------------------
# seed taxonomy + compliance screen
# --------------------------------------------------------------------------
def test_seed_taxonomy_structure():
    tax = T.seed_taxonomy()
    tax.validate()
    assert len(tax.feature_tags()) == 30
    assert all(tax.get(t).state == "active" for t in tax.feature_tags())
    assert set(tax.by_state("shadow")) == {
        "topic.cloud_storage.cloud_drive", "topic.cloud_storage.file_sharing", "topic.cloud_storage.doc_sharing"}
    for b1_tag in T.B1_EQUIVALENT_TAGS.values():
        assert b1_tag in tax
    intent = tax.get("intent.job_hunt")
    assert intent.axis == "intent" and intent.partition == "exclusive"
    assert all(m.type == "path_regex" for m in intent.matchers)


def test_seed_hosts_are_unique_per_l1_and_siblings_are_disjoint():
    tax = T.seed_taxonomy()
    l1 = {h: [t for t in v if tax.nodes[t].parent is None] for h, v in T.seed_host_assignment(tax).items()}
    assert all(len(v) <= 2 for v in l1.values())  # soft partition: at most two L1 topics per host
    assert max(len(v) for v in l1.values()) == 1  # the seed is in fact a clean partition
    kids = [tax.get(c).host_dict for c in tax.children("topic.cloud_storage")]
    assert sum(len(k) for k in kids) == len(set(sum(kids, [])))  # exclusive siblings do not overlap
    assert set(sum(kids, [])) == set(tax.get("topic.cloud_storage").host_dict)  # and cover the parent


def test_seed_excludes_sensitive_topics_by_default():
    default = T.seed_taxonomy()
    assert not [t for t in default.nodes if T.sensitive_screen(t, default.get(t).name)]
    assert not any(t in default for t in ("topic.finance", "topic.health", "topic.dating", "topic.religion"))
    full = T.seed_taxonomy(include_sensitive=True)
    assert "topic.finance" in full and "topic.health" in full
    assert T.sensitive_screen("topic.finance", full.get("topic.finance").name) is not None


def test_seed_restrict_to_hosts_drops_unknown_hosts():
    tax = T.seed_taxonomy(restrict_to_hosts=["dropbox.com", "cnn.com", "wikileaks.org"])
    assert tax.get("topic.cloud_storage").host_dict == ["dropbox.com"]
    assert tax.get("topic.news").host_dict == ["cnn.com"]
    # regex matchers survive restriction (they are the cold-start path)
    assert any(m.type == "host_regex" for m in tax.get("topic.leak_site").matchers)


def test_sensitive_screen():
    assert T.sensitive_screen("mined.r1.bank", "银行与支付") in ("bank", "银行")
    assert T.sensitive_screen("mined.r1.health", "Health portals") == "health"
    assert T.sensitive_screen("mined.r1.betting", "Betting sites") is not None
    assert T.sensitive_screen("mined.r1.better_news", "Better news between worlds") is None
    assert T.sensitive_screen("mined.r1.fantasy", "Fantasy sports") is None
    assert T.sensitive_screen(None, "") is None


def test_slugify():
    assert T.slugify("Cloud Storage!") == "cloud_storage"
    assert T.slugify("云存储", fallback="dropbox_com") == "dropbox_com"
    assert T.slugify("x" * 80) == "x" * 40
