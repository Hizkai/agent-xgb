"""Data layer for CERT r5.2 URL sequences (W1).

Reads the three read-only parquet splits, parses ``urls`` / ``timestamps``
(``~``-separated, positionally aligned) into event rows
``(sample_id, ts, host, path)``, and caches the result under ``.cache/``.

Design notes
------------
- ~58M events across splits: parsing is chunked (pyarrow ``iter_batches`` ->
  polars split/explode) and written incrementally with ``ParquetWriter`` so
  peak memory stays bounded (~1M events per chunk).
- Host extraction is vectorized (regex) then *validated* with
  ``urllib.parse.urlsplit`` on the unique authorities only (a few hundred),
  which defends against ports / userinfo / missing scheme / case / IPv6.
- Query strings and fragments are dropped (never persisted), per the
  compliance rule in method.md §5.9.
- ``flag`` is NEVER stored in the event cache. Labels are accessed separately
  via :func:`load_labels`; test/oot labels are evaluator-only (docs/metrics.md §2).

CLI
---
    uv run python -m agentxgb.data --split train --stats [--rebuild]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

DATA_DIR = Path(os.environ.get("AGENTXGB_DATA_DIR", "/Users/hizkai/orca/agent-xgb/CERT_R52"))
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("AGENTXGB_CACHE_DIR", PROJECT_ROOT / ".cache"))

SPLITS = ("train", "test", "oot")
SCHEMA_VERSION = 2  # bump to invalidate caches when parsing logic changes
SESSION_GAP_SECONDS = 30 * 60  # 30-minute inactivity session split (method.md §5.1)

# authority = optional scheme, optional userinfo, then host[:port] up to / ? #
_AUTH_RE = r"^(?:[a-zA-Z][a-zA-Z0-9+.\-]*://)?(?:[^/@]*@)?([^/?#]*)"
_PATH_RE = r"^(?:[a-zA-Z][a-zA-Z0-9+.\-]*://)?(?:[^/@]*@)?[^/?#]*([^?#]*)"

EVENT_SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("ts", pa.timestamp("us")),
        ("host", pa.string()),
        ("path", pa.string()),
    ]
)


# --------------------------------------------------------------------------
# host normalization (defensive; applied to unique authorities only)
# --------------------------------------------------------------------------
def normalize_host(authority: str) -> str | None:
    """Normalize a URL authority to a lowercase hostname.

    Handles: uppercase, explicit port, userinfo (``user:pass@``), missing
    scheme, trailing dot, IPv6 literals, empty authority. Returns ``None``
    for empty/invalid authorities.
    """
    if not authority:
        return None
    authority = authority.strip()
    if not authority:
        return None
    # urlsplit needs '//' to treat the input as a netloc when scheme is absent
    try:
        host = urlsplit("//" + authority).hostname
    except ValueError:
        # malformed IPv6 bracket etc. — fall back to manual cleanup
        host = authority.rsplit("@", 1)[-1]
        if host.startswith("["):  # IPv6 literal
            host = host.split("]")[0].lstrip("[")
        else:
            host = host.split(":", 1)[0]
    if not host:
        return None
    host = host.lower().rstrip(".")
    return host or None


def _host_map(authorities: list[str]) -> dict[str, str | None]:
    return {a: normalize_host(a) for a in authorities}


# --------------------------------------------------------------------------
# chunk parsing
# --------------------------------------------------------------------------
def parse_batch(df: pl.DataFrame) -> pl.DataFrame:
    """Parse one batch of raw rows into event rows. Raises on misalignment."""
    urls = df["urls"].str.split("~")
    tss = df["timestamps"].str.split("~")
    nu, nt = urls.list.len(), tss.list.len()
    bad = df.filter(nu != nt)
    if bad.height:
        ids = bad["sample_id"].to_list()[:5]
        raise ValueError(f"urls/timestamps misaligned for sample_ids {ids} (schema violation)")

    ex = df.select(
        pl.col("sample_id"),
        urls.alias("url"),
        tss.alias("ts_str"),
    ).explode(["url", "ts_str"])

    # timestamps: strict ISO8601 first, defensive fallback for variants
    ts = ex["ts_str"].str.to_datetime("%Y-%m-%dT%H:%M:%S", strict=False)
    if ts.null_count() > 0:
        fallback = ex["ts_str"].str.to_datetime(strict=False, exact=False)
        ts = ts.zip_with(ts.is_null(), fallback)
        if ts.null_count() > 0:
            bad_ts = ex.filter(ts.is_null())["ts_str"].to_list()[:5]
            raise ValueError(f"unparseable timestamps, e.g. {bad_ts}")

    auth = ex["url"].str.extract(_AUTH_RE, 1)
    path = ex["url"].str.extract(_PATH_RE, 1).fill_null("/")
    path = path.str.replace(r"^$", "/")

    hmap = _host_map([a for a in auth.unique().to_list() if a is not None])
    host = auth.replace_strict(hmap, default=None)

    return pl.DataFrame(
        {
            "sample_id": ex["sample_id"],
            "ts": ts,
            "host": host,
            "path": path,
        }
    ).with_columns(pl.col("ts").cast(pl.Datetime("us")))


# --------------------------------------------------------------------------
# cache build / load
# --------------------------------------------------------------------------
def _dirs(data_dir: Path | None, cache_dir: Path | None) -> tuple[Path, Path]:
    return (DATA_DIR if data_dir is None else data_dir,
            CACHE_DIR if cache_dir is None else cache_dir)


def _source_fingerprint(path: Path) -> dict:
    st = path.stat()
    return {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _cache_paths(split: str, cache_dir: Path) -> tuple[Path, Path]:
    return cache_dir / f"events_{split}.parquet", cache_dir / f"meta_{split}.json"


def build_cache(split: str, data_dir: Path | None = None, cache_dir: Path | None = None) -> dict:
    """Parse a split into the event cache. Returns metadata dict."""
    data_dir, cache_dir = _dirs(data_dir, cache_dir)
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    src = data_dir / f"{split}_df.parquet"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out, meta_path = _cache_paths(split, cache_dir)
    tmp = out.with_suffix(".parquet.tmp")

    n_rows = n_events = n_null_host = 0
    ts_min = ts_max = None
    pf = pq.ParquetFile(src)
    writer = pq.ParquetWriter(tmp, EVENT_SCHEMA, compression="zstd")
    try:
        for batch in pf.iter_batches(batch_size=64, columns=["sample_id", "urls", "timestamps"]):
            ev = parse_batch(pl.from_arrow(batch))
            n_rows += batch.num_rows
            n_events += ev.height
            n_null_host += ev["host"].null_count()
            bmin, bmax = ev["ts"].min(), ev["ts"].max()
            ts_min = bmin if ts_min is None else min(ts_min, bmin)
            ts_max = bmax if ts_max is None else max(ts_max, bmax)
            writer.write_table(ev.to_arrow().cast(EVENT_SCHEMA))
    finally:
        writer.close()
    os.replace(tmp, out)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "source": _source_fingerprint(src),
        "n_rows": n_rows,
        "n_events": n_events,
        "n_null_host": n_null_host,
        "ts_min": str(ts_min),
        "ts_max": str(ts_max),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def _cache_valid(split: str, data_dir: Path, cache_dir: Path) -> bool:
    out, meta_path = _cache_paths(split, cache_dir)
    if not out.exists() or not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return False
    return (
        meta.get("schema_version") == SCHEMA_VERSION
        and meta.get("source") == _source_fingerprint(data_dir / f"{split}_df.parquet")
    )


def load_events(split: str, rebuild: bool = False, data_dir: Path | None = None,
                cache_dir: Path | None = None) -> pl.DataFrame:
    """Event rows ``(sample_id, ts, host, path)`` for a split, cached."""
    data_dir, cache_dir = _dirs(data_dir, cache_dir)
    if rebuild or not _cache_valid(split, data_dir, cache_dir):
        build_cache(split, data_dir, cache_dir)
    out, _ = _cache_paths(split, cache_dir)
    return pl.read_parquet(out)


def scan_events(split: str, rebuild: bool = False, data_dir: Path | None = None,
                cache_dir: Path | None = None) -> pl.LazyFrame:
    data_dir, cache_dir = _dirs(data_dir, cache_dir)
    if rebuild or not _cache_valid(split, data_dir, cache_dir):
        build_cache(split, data_dir, cache_dir)
    out, _ = _cache_paths(split, cache_dir)
    return pl.scan_parquet(out)


def cache_meta(split: str, cache_dir: Path | None = None) -> dict:
    _, cache_dir = _dirs(None, cache_dir)
    _, meta_path = _cache_paths(split, cache_dir)
    return json.loads(meta_path.read_text())


# --------------------------------------------------------------------------
# row-level views and labels (labels are evaluator-only for test/oot)
# --------------------------------------------------------------------------
def load_split(split: str, with_labels: bool = False, rebuild: bool = False,
               data_dir: Path | None = None, cache_dir: Path | None = None) -> pl.DataFrame:
    """Row-level view: sample_id, n_events, ts_min, ts_max (+flag only if asked).

    ``with_labels=True`` on test/oot is reserved for the evaluator
    (docs/metrics.md §2); feature code must never request it.
    """
    data_dir, cache_dir = _dirs(data_dir, cache_dir)
    ev = scan_events(split, rebuild, data_dir, cache_dir)
    rows = (
        ev.group_by("sample_id")
        .agg(
            pl.len().alias("n_events"),
            pl.col("ts").min().alias("ts_min"),
            pl.col("ts").max().alias("ts_max"),
        )
        .sort("sample_id")
        .collect()
    )
    if with_labels:
        rows = rows.join(load_labels(split, data_dir), on="sample_id", how="left")
    return rows


def load_labels(split: str, data_dir: Path | None = None) -> pl.DataFrame:
    """ ``(sample_id, flag)``. test/oot: evaluator-only, aggregate outputs."""
    data_dir, _ = _dirs(data_dir, None)
    return (
        pl.scan_parquet(data_dir / f"{split}_df.parquet", n_rows=None)
        .select(["sample_id", "flag"])
        .collect()
        .sort("sample_id")
    )


def raw_stats(split: str, rebuild: bool = False, data_dir: Path | None = None,
              cache_dir: Path | None = None, include_labels: bool = False) -> dict:
    """Aggregate survey of a split (no per-sample output)."""
    data_dir, cache_dir = _dirs(data_dir, cache_dir)
    meta = cache_meta(split, cache_dir) if _cache_valid(split, data_dir, cache_dir) else build_cache(split, data_dir, cache_dir)
    ev = scan_events(split, False, data_dir, cache_dir)
    per_user = ev.group_by("sample_id").agg(pl.len().alias("n")).collect()["n"]
    stats = {
        "split": split,
        "n_rows": meta["n_rows"],
        "n_events": meta["n_events"],
        "n_null_host": meta["n_null_host"],
        "ts_min": meta["ts_min"],
        "ts_max": meta["ts_max"],
        "events_per_row_mean": float(per_user.mean()),
        "events_per_row_median": float(per_user.median()),
        "events_per_row_min": int(per_user.min()),
        "events_per_row_max": int(per_user.max()),
        "n_unique_hosts": ev.select(pl.col("host").n_unique()).collect().item(),
    }
    if include_labels:  # train by convention; evaluator-only elsewhere
        lab = load_labels(split, data_dir)
        stats["n_pos"] = int(lab["flag"].sum())
        stats["pos_rate"] = float(lab["flag"].mean())
    return stats


# --------------------------------------------------------------------------
# aggregations for feature engineering (W3 reuses these)
# --------------------------------------------------------------------------
def host_user_counts(split: str, rebuild: bool = False, data_dir: Path | None = None,
                     cache_dir: Path | None = None) -> pl.DataFrame:
    """Per ``(sample_id, host)``: event count, active days, first/last ts."""
    data_dir, cache_dir = _dirs(data_dir, cache_dir)
    ev = scan_events(split, rebuild, data_dir, cache_dir)
    return (
        ev.group_by(["sample_id", "host"])
        .agg(
            pl.len().alias("n_events"),
            pl.col("ts").dt.date().n_unique().alias("n_days"),
            pl.col("ts").min().alias("first_ts"),
            pl.col("ts").max().alias("last_ts"),
        )
        .collect()
    )


def host_vocab(split: str = "train", top_n: int = 200, rebuild: bool = False,
               data_dir: Path | None = None, cache_dir: Path | None = None) -> list[str]:
    """Top-N hosts by user frequency, fit on ONE split only (default train).

    Tie-break: total events desc, then host asc (deterministic).
    """
    data_dir, cache_dir = _dirs(data_dir, cache_dir)
    hc = host_user_counts(split, rebuild, data_dir, cache_dir)
    ranked = (
        hc.group_by("host")
        .agg(pl.len().alias("n_users"), pl.col("n_events").sum().alias("n_events"))
        .sort(["n_users", "n_events", "host"], descending=[True, True, False])
    )
    return ranked["host"].head(top_n).to_list()


def sessionize(events: pl.DataFrame | pl.LazyFrame,
               gap_seconds: int = SESSION_GAP_SECONDS) -> pl.LazyFrame:
    """Add ``session_id`` (30-min inactivity split) and ``gap_s`` columns."""
    lf = events.lazy() if isinstance(events, pl.DataFrame) else events
    return (
        lf.sort(["sample_id", "ts"])
        .with_columns(
            pl.col("ts").diff().dt.total_seconds().over("sample_id").alias("gap_s")
        )
        .with_columns(
            (pl.col("gap_s").is_null() | (pl.col("gap_s") > gap_seconds))
            .cast(pl.Int64)
            .cum_sum()
            .alias("session_id")
        )
    )


def source_sha256(split: str, data_dir: Path | None = None) -> str:
    """First 16 hex chars of the source file sha256 (data fingerprint for reports)."""
    data_dir, _ = _dirs(data_dir, None)
    h = hashlib.sha256()
    with open(data_dir / f"{split}_df.parquet", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Build/inspect the event cache")
    ap.add_argument("--split", choices=[*SPLITS, "all"], default="all")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = ap.parse_args()

    splits = SPLITS if args.split == "all" else (args.split,)
    for s in splits:
        if args.rebuild or not _cache_valid(s, args.data_dir, args.cache_dir):
            meta = build_cache(s, args.data_dir, args.cache_dir)
            print(f"[{s}] built cache: {meta['n_events']:,} events, {meta['n_rows']} rows")
        if args.stats:
            print(json.dumps(raw_stats(s, False, args.data_dir, args.cache_dir), indent=2))


if __name__ == "__main__":
    main()