"""Tests for agentxgb.features: template library, alignment, fills, lineage."""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentxgb import data
from agentxgb import features as F
from agentxgb import taxonomy as T

ALL_TEMPLATES = tuple(F.TEMPLATES)
IDS = ["U1", "U2", "U3", "U4", "U5"]


def _events() -> pl.DataFrame:
    rows = [
        ("U1", "2010-01-05T09:00:00", "a.com", "/"),
        ("U1", "2010-01-05T09:10:00", "a.com", "/"),
        ("U1", "2010-01-05T09:20:00", "a.com", "/jobs/x"),
        ("U1", "2010-01-06T03:30:00", "b.com", "/p"),  # night (hour < 7), next calendar day
        ("U1", "2010-01-06T03:40:00", "b.com", "/p"),
        ("U1", "2010-01-09T12:00:00", "c.com", "/"),  # Saturday
        ("U2", "2010-01-04T10:00:00", "a.com", "/"),
        ("U2", "2010-01-04T10:30:00", "a.com", "/"),
        ("U2", "2010-01-04T11:00:00", "a.com", "/jobs/y"),
        ("U2", "2010-01-05T12:00:00", "d.com", "/"),
        ("U3", "2010-01-06T08:00:00", "a.com", "/jobs/z"),
        ("U3", "2010-01-06T08:05:00", "a.com", "/jobs/z"),
        ("U3", "2010-01-07T09:00:00", "a.com", "/jobs/z"),
        ("U3", "2010-01-08T03:00:00", "e.com", "/"),
        ("U4", "2010-01-05T09:00:00", "d.com", "/"),
        ("U4", "2010-01-05T09:05:00", "e.com", "/"),
    ]
    return pl.DataFrame(
        {"sample_id": [r[0] for r in rows], "ts": [datetime.fromisoformat(r[1]) for r in rows],
         "host": [r[2] for r in rows], "path": [r[3] for r in rows]},
        schema={"sample_id": pl.String, "ts": pl.Datetime("us"), "host": pl.String, "path": pl.String},
    )


def _taxonomy() -> T.Taxonomy:
    tax = T.Taxonomy()
    tax.add(T.TagNode(id="t.a", name="A", state="active", matchers=[T.Matcher("host_dict", ["a.com"])]))
    tax.add(T.TagNode(id="t.jobs", name="Jobs", state="active", matcher_combine="all",
                      matchers=[T.Matcher("host_dict", ["a.com"]), T.Matcher("path_regex", r"^/jobs/")]))
    tax.add(T.TagNode(id="t.multi", name="Multi", state="active",
                      matchers=[T.Matcher("host_dict", ["a.com", "b.com"])]))
    tax.add(T.TagNode(id="t.none", name="None", state="active", matchers=[T.Matcher("host_dict", ["zzz.com"])]))
    tax.add(T.TagNode(id="t.spec", name="Spec", state="active", matchers=[T.Matcher("host_dict", ["a.com"])],
                      features=[{"template": "count", "window": "3d"}]))
    tax.add(T.TagNode(id="t.judge", name="Judge", state="active", matchers=[T.Matcher("llm_judge", "a job page?")]))
    tax.add(T.TagNode(id="t.shadow", name="Shadow", state="shadow", matchers=[T.Matcher("host_dict", ["c.com"])]))
    return tax


@pytest.fixture()
def feats() -> pl.DataFrame:
    return F.build_tag_features(_events(), _taxonomy(), templates=ALL_TEMPLATES, sample_ids=IDS)


def _c(feats, tag, template, window="all"):
    return feats[F.feature_name(tag, template, window)]


def _assert_values(actual, expected) -> None:
    """Element-wise comparison that treats NaN as equal to NaN."""
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), equal_nan=True)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def test_window_parsing_and_names():
    assert F.parse_window("all") is None
    assert F.parse_window("30d") == 30
    with pytest.raises(ValueError):
        F.parse_window("month")
    assert F.feature_name("t.a", "count", "all") == "t.a__count__all"
    assert F.templates_hash() != F.templates_hash(windows=("all", "30d"))
    assert F.templates_hash() == F.templates_hash(F.DEFAULT_TEMPLATES, F.DEFAULT_WINDOWS)


def test_tag_feature_lineage_without_data():
    lin, by_tag = F.tag_feature_lineage(_taxonomy())
    assert set(by_tag) == {"t.a", "t.jobs", "t.multi", "t.none", "t.spec"}  # featured leaves only
    assert by_tag["t.spec"] == ["t.spec__count__3d"]
    assert len(by_tag["t.a"]) == len(F.DEFAULT_TEMPLATES)
    entry = lin["t.a__count__all"]
    assert entry["tag_id"] == "t.a" and entry["template"] == "count" and entry["window"] == "all"
    assert entry["definition_v"] == 1 and entry["matcher_v"] == 1 and entry["state"] == "active"


def test_unknown_template_rejected():
    with pytest.raises(ValueError):
        F.build_tag_features(_events(), _taxonomy(), templates=("nope",), sample_ids=IDS)
    tax = T.Taxonomy()
    tax.add(T.TagNode(id="t.x", name="X", state="active", matchers=[T.Matcher("host_dict", ["a.com"])],
                      features=[{"template": "nope", "window": "all"}]))
    with pytest.raises(ValueError):
        F.build_tag_features(_events(), tax, sample_ids=IDS)


# --------------------------------------------------------------------------
# shape / alignment / lineage
# --------------------------------------------------------------------------
def test_shape_alignment_and_lineage(feats):
    tax = _taxonomy()
    # 4 featured default tags x 15 templates + t.spec (own spec); judge skipped, shadow not featured
    assert feats.shape == (5, 4 * len(ALL_TEMPLATES) + 1)
    assert feats.index.tolist() == IDS and feats.index.name == "sample_id"
    assert feats.attrs["skipped"] == {}  # uncompilable nodes are not featured in the first place
    explicit = F.build_tag_features(_events(), tax, tags=["t.judge"], sample_ids=IDS)
    assert explicit.shape == (5, 0)
    assert explicit.attrs["skipped"] == {"t.judge": "llm_judge matcher is a placeholder (needs an external judge)"}
    assert set(feats.attrs["tag_columns"]) == {"t.a", "t.jobs", "t.multi", "t.none", "t.spec"}
    assert all(c in feats.columns for cols in feats.attrs["tag_columns"].values() for c in cols)
    assert set(feats.attrs["lineage"]) == set(feats.columns)
    assert feats.attrs["as_of"] == "2010-01-09 12:00:00"
    assert all(feats.dtypes == np.float64)
    assert not any("t.shadow" in c for c in feats.columns)
    assert tax.version == feats.attrs["lineage"]["t.a__count__all"]["taxonomy_version"]


def test_all_combine_tag_only_sees_job_paths(feats):
    assert _c(feats, "t.jobs", "count").tolist() == [1, 1, 3, 0, 0]  # host_dict alone would give 3/3/3
    assert _c(feats, "t.a", "count").tolist() == [3, 3, 3, 0, 0]


def test_node_feature_spec_overrides_library(feats):
    assert feats["t.spec__count__3d"].tolist() == [0, 0, 1, 0, 0]  # only U3's Thursday hit is within 3d of as-of
    assert [c for c in feats.columns if c.startswith("t.spec")] == ["t.spec__count__3d"]


def test_selection_by_tags_and_states():
    ev, tax = _events(), _taxonomy()
    only = F.build_tag_features(ev, tax, tags=["t.a"], sample_ids=IDS)
    assert only.shape == (5, len(F.DEFAULT_TEMPLATES))
    every = F.build_tag_features(ev, tax, states=None, sample_ids=IDS)
    assert any(c.startswith("t.shadow") for c in every.columns)


def test_deterministic(feats):
    again = F.build_tag_features(_events(), _taxonomy(), templates=ALL_TEMPLATES, sample_ids=IDS)
    assert again.equals(feats)


# --------------------------------------------------------------------------
# template values (hand-computed)
# --------------------------------------------------------------------------
def test_count_templates(feats):
    assert _c(feats, "t.a", "count").tolist() == [3, 3, 3, 0, 0]
    assert _c(feats, "t.a", "n_hosts").tolist() == [1, 1, 1, 0, 0]
    assert _c(feats, "t.a", "n_sessions").tolist() == [1, 1, 2, 0, 0]  # 30-min inactivity sessions
    assert _c(feats, "t.a", "active_days").tolist() == [1, 1, 2, 0, 0]
    _assert_values(_c(feats, "t.a", "share"), [0.5, 0.75, 0.75, 0.0, np.nan])  # U5 has no events at all
    assert _c(feats, "t.multi", "count").tolist() == [5, 3, 3, 0, 0]
    assert _c(feats, "t.multi", "n_hosts").tolist() == [2, 1, 1, 0, 0]
    assert _c(feats, "t.multi", "n_sessions").tolist() == [2, 1, 2, 0, 0]


def test_time_and_revisit_templates(feats):
    _assert_values(_c(feats, "t.a", "night_frac")[:4], [0.0, 0.0, 0.0, np.nan])
    assert _c(feats, "t.multi", "night_frac").iloc[0] == pytest.approx(2 / 5)  # two b.com hits at 03:30/03:40
    _assert_values(_c(feats, "t.a", "weekend_frac")[:4], [0.0, 0.0, 0.0, np.nan])
    _assert_values(_c(feats, "t.a", "revisit_rate")[:4], [0.0, 0.0, 1.0, np.nan])  # U3: a.com on two days
    assert _c(feats, "t.a", "revisit_interval_p50").iloc[0] == pytest.approx(600 / 3600)
    assert _c(feats, "t.a", "revisit_interval_p50").iloc[1] == pytest.approx(1800 / 3600)
    assert np.isnan(_c(feats, "t.a", "revisit_interval_p50").iloc[3])  # needs >= 2 hits
    assert _c(feats, "t.a", "recency").iloc[0] == pytest.approx(4 + 160 / 1440)  # Tue 09:20 -> Sat 12:00 (4d 2h40m)
    assert _c(feats, "t.a", "recency").iloc[1] == pytest.approx(1 + 1 / 24)  # Mon 11:00 -> Tue 12:00
    assert _c(feats, "t.a", "recency").iloc[2] == pytest.approx(0.75)  # Thu 09:00 -> Fri 03:00


def test_structure_templates(feats):
    assert _c(feats, "t.multi", "top1_share").iloc[0] == pytest.approx(3 / 5)
    assert _c(feats, "t.multi", "entropy").iloc[0] == pytest.approx(-(0.6 * math.log(0.6) + 0.4 * math.log(0.4)))
    assert _c(feats, "t.a", "entropy").iloc[0] == 0.0
    assert _c(feats, "t.a", "trend").tolist()[:3] == [-1.0, -1.0, pytest.approx(-1 / 3)]
    assert _c(feats, "t.a", "repeat_frac").iloc[0] == pytest.approx(1 - 1 / 3)
    last = datetime.fromisoformat("2010-01-09T12:00:00")
    ages = [(last - datetime.fromisoformat(t)).total_seconds() / 86400 for t in
            ("2010-01-05T09:00:00", "2010-01-05T09:10:00", "2010-01-05T09:20:00")]
    assert _c(feats, "t.a", "decay_count").iloc[0] == pytest.approx(sum(2 ** (-a / 7) for a in ages))


def test_no_hit_fills_are_zero_or_nan(feats):
    for tag in ("t.a", "t.multi"):
        row = feats.loc["U4"]
        for t in ALL_TEMPLATES:
            v = row[F.feature_name(tag, t, "all")]
            if F.TEMPLATES[t].kind == "count" or t == "share":
                assert v == 0.0, t
            else:
                assert np.isnan(v), t


def test_tag_without_any_hit_unit(feats):
    for t in ALL_TEMPLATES:
        col = _c(feats, "t.none", t)
        assert col.isna().all() if (F.TEMPLATES[t].kind == "ratio" and t != "share") else (col == 0).all()


def test_trailing_window():
    ev = _events()
    f = F.build_tag_features(ev, _taxonomy(), templates=("count", "share"), windows=("all", "3d"),
                             tags=["t.a"], sample_ids=IDS)
    assert f["t.a__count__all"].tolist() == [3, 3, 3, 0, 0]
    # as-of 2010-01-09 12:00 minus 3 days: only U3's Thursday hit and Friday event remain
    assert f["t.a__count__3d"].tolist() == [0, 0, 1, 0, 0]
    assert f["t.a__share__3d"].iloc[2] == pytest.approx(0.5)


# --------------------------------------------------------------------------
# split-name input goes through the W1 event cache
# --------------------------------------------------------------------------
def test_split_name_input(tmp_path: Path, monkeypatch):
    rows = [("U1", ["http://a.com/1", "http://a.com/2", "http://b.com/x"],
             ["2010-01-01T09:00:00", "2010-01-01T09:10:00", "2010-01-02T10:00:00"], 1),
            ("U2", ["http://b.com/y"], ["2010-01-03T08:00:00"], 0)]
    pq.write_table(pa.table({
        "sample_id": [r[0] for r in rows],
        "urls": ["~".join(r[1]) for r in rows],
        "timestamps": ["~".join(r[2]) for r in rows],
        "flag": [r[3] for r in rows]}), tmp_path / "train_df.parquet")
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path / "cache")
    tax = T.Taxonomy()
    tax.add(T.TagNode(id="t.a", name="A", state="active", matchers=[T.Matcher("host_dict", ["a.com"])]))
    f = F.build_tag_features("train", tax, templates=("count", "share", "n_sessions"), sample_ids=["U1", "U2"])
    assert f["t.a__count__all"].tolist() == [2, 0]
    assert f["t.a__share__all"].tolist() == [2 / 3, 0.0]
    assert f["t.a__n_sessions__all"].tolist() == [1, 0]
    # a frame that already carries session_id keeps it (filtered event streams reuse global sessions)
    base = F.as_sessionized("train")
    assert "session_id" in base.columns
    again = F.build_tag_features(base, tax, templates=("n_sessions",), sample_ids=["U1", "U2"])
    assert again["t.a__n_sessions__all"].tolist() == [1, 0]


def test_missing_columns_rejected():
    with pytest.raises(ValueError):
        F.as_sessionized(pl.DataFrame({"sample_id": ["U1"], "ts": [datetime(2010, 1, 1)]}))
