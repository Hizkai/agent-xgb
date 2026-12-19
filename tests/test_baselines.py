"""Tests for agentxgb.baselines feature builders (tiny synthetic fixture)."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentxgb import baselines as B
from agentxgb import data


def _write(path: Path, rows: list[tuple[str, list[str], list[str], int]]):
    pq.write_table(
        pa.table(
            {
                "sample_id": [r[0] for r in rows],
                "urls": ["~".join(r[1]) for r in rows],
                "timestamps": ["~".join(r[2]) for r in rows],
                "flag": [r[3] for r in rows],
            }
        ),
        path,
    )


@pytest.fixture()
def tiny(tmp_path, monkeypatch):
    train = [
        (
            "U1",
            ["http://a.com/1", "http://a.com/2", "http://a.com/3",
             "http://wikileaks.org/x", "http://monster.com/j"],
            ["2010-01-01T09:00:00", "2010-01-01T09:10:00", "2010-01-01T11:00:00",
             "2010-01-02T10:00:00", "2010-01-02T10:05:00"],
            1,
        ),
        (
            "U2",
            ["http://b.com/1", "http://b.com/2"],
            ["2010-01-03T08:00:00", "2010-01-03T08:05:00"],
            0,
        ),
    ]
    test = [
        (
            "U3",
            ["http://a.com/1", "http://newhost.com/x", "http://www.actualkeylogger.com/k"],
            ["2010-09-01T09:00:00", "2010-09-01T09:05:00", "2010-09-01T09:10:00"],
            0,
        ),
    ]
    _write(tmp_path / "train_df.parquet", train)
    _write(tmp_path / "test_df.parquet", test)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path / "cache")
    return tmp_path


def test_structural_features(tiny):
    f = B.structural_features("train")
    u1 = f.loc["U1"]
    assert u1["n_events"] == 5
    assert u1["n_active_days"] == 2
    assert u1["n_sessions"] == 3  # 09:00/09:10 | 11:00 | next-day pair
    assert u1["n_unique_hosts"] == 3
    assert u1["night_frac"] == 0.0
    assert u1["top1_host_share"] == pytest.approx(3 / 5)
    assert f.loc["U2", "n_sessions"] == 1


def test_seed_rules_and_keyword_generalization(tiny):
    tr = B.seed_rule_features("train")
    assert tr.loc["U1", "leak_site_n_events"] == 1
    assert tr.loc["U1", "job_search_hit"] == 1
    assert tr.loc["U2", "job_search_hit"] == 0
    # unseen keylogger host in test: dictionary misses, keyword matcher hits
    te = B.seed_rule_features("test")
    assert te.loc["U3", "keylogger_monitor_hit"] == 1
    assert te.loc["U3", "keylogger_monitor_n_events"] == 1


def test_vocab_train_only_and_bag(tiny):
    vocab = data.host_vocab("train", top_n=2)
    assert vocab == ["a.com", "b.com"]  # user-freq tie → events desc
    bag = B.host_bag_features("test", vocab)
    assert bag.loc["U3", "a.com"] == 1
    assert bag.loc["U3", "b.com"] == 0  # unseen-in-test host → 0, column kept
    assert "newhost.com" not in bag.columns  # test-only host never enters vocab


def test_build_features_alignment(tiny):
    vocab = data.host_vocab("train", top_n=2)
    feats = B.build_features("train", vocab)
    assert feats["B0"].shape == (2, 22)
    assert feats["B1"].shape == (2, 22 + 4 * len(B.B1_CATEGORIES))
    assert feats["B2b"].shape == (2, 22 + 2)
    for b in feats:
        assert feats[b].index.to_list() == ["U1", "U2"]
        assert list(feats["B0"].columns) == list(feats[b].columns[:22])