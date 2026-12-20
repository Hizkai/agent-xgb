"""Smoke tests for the campaign C3 semantic predicate set v2 (no data, no LLM)."""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root (experiments/ is not a package on the test path)

from agentxgb import features as F
from agentxgb import taxonomy as tx
from experiments.campaign import semantics_v2 as sv

HOSTS = ["wikileaks.org", "www.refog.com", "lockheedmartin.com", "monster.com", "dropbox.com",
         "www.wellresearchedreviews.com", "example.com"]


def _tax() -> tx.Taxonomy:
    return sv.semantic_taxonomy_v2(restrict_to_hosts=HOSTS, state="active")


def _hits(units: pl.DataFrame, tag: str) -> list[bool]:
    uh = _tax().match_units(units, [tag])
    return uh[tx.hit_column(tag)].to_list()


def test_rot13_tokens():
    assert sv.rot13("WboUhagvat") == "JobHunting"
    assert sv.rot13("NNXrlybttre") == "AAKeylogger"
    assert sv.rot13("Gur_Erny_Fgbel_Nobhg_QGNN") == "The_Real_Story_About_DTAA"


def test_builder_structure_and_compliance():
    tax = _tax()
    tax.validate()
    assert tax.meta["v2_blocked_sensitive"] == {}
    ids = [p.id for p in sv.all_predicates()]
    assert len(ids) == len(set(ids))
    for pid in ids:
        assert pid in tax.nodes
        assert tx.sensitive_screen(tax.get(pid).name, tax.get(pid).definition) is None
    # L2 children are exclusive leaves under their seed parent
    for pid in ids:
        node = tax.get(pid)
        if node.parent:
            assert node.partition == "exclusive"
            assert tax.get(node.parent).state == "active"
    # the seed's illustrative shadow children are replaced in place, not duplicated
    assert tax.get("topic.cloud_storage.cloud_drive").state == "active"


def test_host_agnostic_path_predicates():
    units = pl.DataFrame({
        "host": ["www.wellresearchedreviews.com", "example.com", "monster.com", "wikileaks.org",
                 "www.refog.com", "example.com"],
        "path": ["/computer-monitoring/Climate_of_Alabama/windiest/NNXrlybttre316167347.html",
                 "/Some_Title/word/fpvraprsvpgvbagrknfubyqrzpneqtnzr1213765539.htm",
                 "/hotjobs/WboUhagvat752138490.php",
                 "/Julian_Assange/assange/The_Real_Story_About_DTAA/Gur_Erny_Fgbel_Nobhg_QGNN1528513805.php",
                 "/free-keylogger/Climate_of_Utah/dryest/NNXrlybttre757488686.php",
                 "/King_Arthur/arthurian/jvaqbjfubccvat1213765539.htm"],
    })
    # the seed host rule cannot see the review site; the path token can
    assert _hits(units, "topic.monitoring_software") == [False, False, False, False, True, False]
    assert _hits(units, "intent.keylogger_token") == [True, False, False, False, True, False]
    assert _hits(units, "intent.keylogger_any") == [True, False, False, False, True, False]
    assert _hits(units, "intent.leak_doc") == [False, False, False, True, False, False]
    assert _hits(units, "intent.job_hunt_token") == [False, False, True, False, False, False]
    assert _hits(units, "intent.job_hunt_on_employer") == [False] * 6   # monster.com is not an employer host
    assert _hits(units, "intent.job_hunt_on_board") == [False, False, True, False, False, False]
    assert _hits(units, "intent.scenario_page_any") == [True, False, True, True, True, False]
    # decoded-word stems only match inside the last segment
    assert _hits(units, "interest.shopping.stem") == [False, False, False, False, False, True]


def test_restrict_to_hosts_drops_unknown_hosts():
    tax = sv.semantic_taxonomy_v2(restrict_to_hosts=["example.com"], state="shadow")
    assert tax.get("topic.cloud_storage.cloud_drive").host_dict == []
    # an empty host_dict-only node is not compilable; a regex matcher still is
    assert not tax.compile("topic.cloud_storage.cloud_drive").compilable
    assert tax.compile("intent.leak_doc").compilable


def test_feature_builder_consumes_v2_tags():
    import datetime as dt

    rows = []
    for i, (host, path) in enumerate([("monster.com", "/WboUhagvat1180707852.html"),
                                      ("example.com", "/A_B/c/jvaqbjfubccvat1.htm")]):
        for k in range(3):
            rows.append({"sample_id": f"U{i}", "ts": dt.datetime(2010, 1, 1) + dt.timedelta(hours=k),
                         "host": host, "path": path})
    ev = pl.DataFrame(rows)
    tax = _tax()
    df = F.build_tag_features(ev, tax, tags=["intent.job_hunt_token", "intent.leak_doc"])
    assert df.loc["U0", "intent.job_hunt_token__count__all"] == 3
    assert df.loc["U1", "intent.job_hunt_token__count__all"] == 0
    assert df.loc["U0", "intent.leak_doc__night_frac__all"] != df.loc["U0", "intent.leak_doc__night_frac__all"]  # NaN


def test_spec_roundtrip(tmp_path):
    p = sv.save_spec(tmp_path / "spec.json")
    preds = sv.load_spec(p)
    assert {x.id for x in preds} == {x.id for x in sv.all_predicates()}
