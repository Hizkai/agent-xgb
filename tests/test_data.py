"""Tests for agentxgb.data (synthetic fixtures + tiny real-data smoke)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentxgb import data

DATA_DIR = data.DATA_DIR


def _write_raw(path: Path, rows: list[dict]) -> None:
    t = pa.table(
        {
            "sample_id": [r["sample_id"] for r in rows],
            "urls": [r["urls"] for r in rows],
            "timestamps": [r["timestamps"] for r in rows],
            "flag": [r.get("flag", 0) for r in rows],
        }
    )
    pq.write_table(t, path)


@pytest.fixture()
def mini(tmp_path: Path):
    """Two users with URL edge cases; one deliberately misaligned row."""
    rows = [
        {
            "sample_id": "U1",
            "urls": "~".join(
                [
                    "http://Example.COM:8080/a/b?secret=1#frag",
                    "https://user:pass@Sub.Domain.org/",
                    "www.no-scheme.com/path/x",
                    "http://192.168.0.1:9000/",
                    "http://trailing.dot.com.",
                    "http://empty-path.com",
                ]
            ),
            "timestamps": "~".join(
                [
                    "2010-01-01T09:00:00",
                    "2010-01-01T09:10:00",
                    "2010-01-01T10:00:00",
                    "2010-01-02T23:30:00",
                    "2010-01-02T23:40:00",
                    "2010-01-03T00:05:00",
                ]
            ),
            "flag": 1,
        },
        {
            "sample_id": "U2",
            "urls": "http://a.com/~http://b.com/x",
            "timestamps": "2010-02-01T08:00:00~2010-02-01T09:00:00",
            "flag": 0,
        },
    ]
    src = tmp_path / "train_df.parquet"
    _write_raw(src, rows)
    return tmp_path, rows


def test_parse_batch_hosts_and_paths(mini):
    tmp, rows = mini
    df = pl.read_parquet(tmp / "train_df.parquet").drop("flag")
    ev = data.parse_batch(df)
    assert ev.height == 8
    u1 = ev.filter(pl.col("sample_id") == "U1")
    assert u1["host"].to_list() == [
        "example.com",
        "sub.domain.org",
        "www.no-scheme.com",
        "192.168.0.1",
        "trailing.dot.com",
        "empty-path.com",
    ]
    # query / fragment never persisted
    assert u1["path"][0] == "/a/b"
    assert u1["path"][5] == "/"
    assert ev["ts"].dtype == pl.Datetime("us")
    assert ev["ts"].min() == datetime(2010, 1, 1, 9, 0, 0)


def test_misalignment_raises(tmp_path):
    src = tmp_path / "train_df.parquet"
    _write_raw(
        src,
        [{"sample_id": "BAD", "urls": "http://a.com/~http://b.com/", "timestamps": "2010-01-01T00:00:00"}],
    )
    df = pl.read_parquet(src).drop("flag")
    with pytest.raises(ValueError, match="misaligned"):
        data.parse_batch(df)


def test_cache_roundtrip_and_labels(mini, tmp_path):
    src_dir, rows = mini
    cache = tmp_path / "cache"
    ev1 = data.load_events("train", data_dir=src_dir, cache_dir=cache)
    assert ev1.height == 8
    assert (cache / "events_train.parquet").exists()
    # second load uses cache (no rebuild): identical content
    ev2 = data.load_events("train", data_dir=src_dir, cache_dir=cache)
    assert ev1.equals(ev2)
    meta = data.cache_meta("train", cache_dir=cache)
    assert meta["n_events"] == 8 and meta["n_rows"] == 2

    rows_view = data.load_split("train", data_dir=src_dir, cache_dir=cache)
    assert "flag" not in rows_view.columns  # labels never in default view
    assert rows_view.filter(pl.col("sample_id") == "U1")["n_events"].item() == 6
    lab = data.load_labels("train", data_dir=src_dir)
    assert lab["flag"].sum() == 1
    with_lab = data.load_split("train", with_labels=True, data_dir=src_dir, cache_dir=cache)
    assert with_lab["flag"].sum() == 1

    # rebuild forces reparse
    ev3 = data.load_events("train", rebuild=True, data_dir=src_dir, cache_dir=cache)
    assert ev3.height == 8


def test_host_vocab_and_counts(mini, tmp_path):
    src_dir, _ = mini
    cache = tmp_path / "cache"
    hc = data.host_user_counts("train", data_dir=src_dir, cache_dir=cache)
    assert hc.height == 8  # 8 distinct (user, host) pairs
    vocab = data.host_vocab("train", top_n=3, data_dir=src_dir, cache_dir=cache)
    # all hosts tie on user-freq/events → deterministic host-asc tie-break
    assert vocab == ["192.168.0.1", "a.com", "b.com"]


def test_sessionize(mini, tmp_path):
    src_dir, _ = mini
    cache = tmp_path / "cache"
    ev = data.load_events("train", data_dir=src_dir, cache_dir=cache)
    ses = data.sessionize(ev).collect()
    u1 = ses.filter(pl.col("sample_id") == "U1")
    # gaps: 10m, 50m(>30 → new), next day(→ new), 10m, 25m  => 3 sessions
    assert u1["session_id"].n_unique() == 3
    u2 = ses.filter(pl.col("sample_id") == "U2")
    assert u2["session_id"].n_unique() == 2  # 60m gap


def test_normalize_host_edge_cases():
    f = data.normalize_host
    assert f("EXAMPLE.com:443") == "example.com"
    assert f("u:p@Host.COM") == "host.com"
    assert f("[2001:db8::1]:8080") == "2001:db8::1"
    assert f("host.com.") == "host.com"
    assert f("") is None
    assert f(None) is None


@pytest.mark.skipif(not (DATA_DIR / "train_df.parquet").exists(), reason="CERT data not present")
def test_real_data_first_rows():
    """Smoke: parse the first 2 real rows; alignment + event counts hold."""
    df = pl.read_parquet(DATA_DIR / "train_df.parquet", n_rows=2).drop("flag")
    ev = data.parse_batch(df)
    expected = sum(len(u.split("~")) for u in df["urls"].to_list())
    assert ev.height == expected
    assert ev["host"].null_count() == 0
    for sid in ev["sample_id"].unique().to_list():
        assert ev.filter(pl.col("sample_id") == sid)["ts"].is_sorted()