"""From tags to features (W3) — method.md §5.3.

A **fixed feature-template library** (configured once, identical across rounds
and across splits) is applied to every featured tag, so that a tag is always
represented by the same operators and rounds stay comparable:

============= =========================================================== ==========
template      definition                                                  no hit
============= =========================================================== ==========
count         hit events                                                  0
share         hit events / all events of the user (same window)           0
n_hosts       distinct hosts hit                                          0
n_sessions    distinct 30-min sessions with ≥1 hit                        0
active_days   distinct calendar days with ≥1 hit                          0
night_frac    share of hit events at 00:00–06:59                          NaN
weekend_frac  share of hit events on Sat/Sun                              NaN
revisit_rate  share of hit hosts visited on ≥2 distinct days              NaN
recency       days between the user's last event and the last hit         NaN
revisit_interval_p50  median hours between consecutive hit events         NaN
top1_share    share of the most-visited hit host                          NaN
entropy       Shannon entropy of the hit-host distribution                NaN
trend         (late − early) / (late + early) around the user's midpoint  NaN
decay_count   Σ 2^(−age/7d) over hit events (age from the user's last)    0
repeat_frac   1 − n_hosts / count                                         NaN
============= =========================================================== ==========

"no hit" is the XGBoost sparse-aware default direction: count-like templates
are 0, ratios are NaN (XGBoost handles NaN natively), never an imputed 0 that
would pretend "no hit" = "hit with zero night share".

Windows are anchored at the **as-of** = last event timestamp of the frame
(``all`` = the whole split window, ``30d`` / ``7d`` = trailing windows).  The
``all`` window inherits the split-length drift documented in docs/metrics.md §7
(test is one month, train/oot eight); trailing windows exist to make counts
comparable across splits.

Feature names are ``<tag_id>__<template>__<window>``; ``df.attrs["lineage"]``
maps every column back to its tag / template / window / definition version /
matcher version, and ``df.attrs["tag_columns"]`` is the reverse map used for
attribution.

No label of any split is read here.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import polars as pl

from agentxgb import data, taxonomy as tx

WINDOW_RE = re.compile(r"^(\d+)d$")
DECAY_HALF_LIFE_DAYS = 7.0


@dataclass(frozen=True)
class TemplateSpec:
    name: str
    kind: str  # "count" | "ratio"
    needs_host_level: bool
    description: str


TEMPLATES: dict[str, TemplateSpec] = {
    "count": TemplateSpec("count", "count", False, "hit events"),
    "share": TemplateSpec("share", "ratio", False, "hit events / all events (same window)"),
    "n_hosts": TemplateSpec("n_hosts", "count", False, "distinct hosts hit"),
    "n_sessions": TemplateSpec("n_sessions", "count", False, "distinct 30-min sessions with a hit"),
    "active_days": TemplateSpec("active_days", "count", False, "distinct days with a hit"),
    "night_frac": TemplateSpec("night_frac", "ratio", False, "share of hit events at 00:00-06:59"),
    "weekend_frac": TemplateSpec("weekend_frac", "ratio", False, "share of hit events on Sat/Sun"),
    "revisit_rate": TemplateSpec("revisit_rate", "ratio", True, "share of hit hosts visited on >=2 days"),
    "recency": TemplateSpec("recency", "ratio", False, "days from the user's last event to the last hit"),
    "revisit_interval_p50": TemplateSpec("revisit_interval_p50", "ratio", False,
                                         "median hours between consecutive hit events"),
    "top1_share": TemplateSpec("top1_share", "ratio", True, "share of the most-visited hit host"),
    "entropy": TemplateSpec("entropy", "ratio", True, "entropy of the hit-host distribution"),
    "trend": TemplateSpec("trend", "ratio", False, "(late-early)/(late+early) around the user midpoint"),
    "decay_count": TemplateSpec("decay_count", "count", False, "7-day half-life decayed count"),
    "repeat_frac": TemplateSpec("repeat_frac", "ratio", False, "1 - n_hosts / count"),
}

#: Templates used for every tag that does not carry its own ``features`` spec.
DEFAULT_TEMPLATES: tuple[str, ...] = (
    "count", "share", "n_hosts", "n_sessions", "active_days",
    "night_frac", "weekend_frac", "revisit_rate", "recency",
)
DEFAULT_WINDOWS: tuple[str, ...] = ("all",)


def parse_window(window: str) -> int | None:
    """``"all"`` → ``None``; ``"30d"`` → ``30`` (days before the as-of)."""
    if window == "all":
        return None
    m = WINDOW_RE.match(window)
    if not m:
        raise ValueError(f"unknown window {window!r}; expected 'all' or '<N>d'")
    return int(m.group(1))


def feature_name(tag_id: str, template: str, window: str) -> str:
    return f"{tag_id}__{template}__{window}"


def templates_hash(templates: Iterable[str] = DEFAULT_TEMPLATES, windows: Iterable[str] = DEFAULT_WINDOWS) -> str:
    """Version of the operator library (part of the joint taxonomy version)."""
    return tx.sha256_hex({"templates": list(templates), "windows": list(windows),
                          "decay_half_life_days": DECAY_HALF_LIFE_DAYS,
                          "session_gap_s": data.SESSION_GAP_SECONDS})


# --------------------------------------------------------------------------
# event frames
# --------------------------------------------------------------------------
def as_sessionized(events: str | Sequence[str] | pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """Return a materialised, sessionised event frame.

    Columns: ``sample_id, ts, host, path, session_id`` sorted by
    ``(sample_id, ts)``.  ``events`` may be a split name (uses the W1 event
    cache through :func:`agentxgb.data.scan_events`), a list of split names, or
    any event frame with ``sample_id, ts, host, path`` (a frame that already
    carries ``session_id`` is kept as is, which is how filtered event streams —
    e.g. a shortened feature window — reuse the global session ids).
    """
    if isinstance(events, str):
        lf = data.scan_events(events).select(["sample_id", "ts", "host", "path"])
        lf = data.sessionize(lf).select(["sample_id", "ts", "host", "path", "session_id"])
        return lf.collect()
    if isinstance(events, (list, tuple)) and events and all(isinstance(e, str) for e in events):
        frames = [data.scan_events(e).select(["sample_id", "ts", "host", "path"]) for e in events]
        lf = data.sessionize(pl.concat(frames)).select(["sample_id", "ts", "host", "path", "session_id"])
        return lf.collect()
    lf = events.lazy() if isinstance(events, pl.DataFrame) else events
    cols = set(lf.collect_schema().names())
    missing = {"sample_id", "ts", "host", "path"} - cols
    if missing:
        raise ValueError(f"events frame is missing columns {sorted(missing)}")
    if "session_id" not in cols:
        lf = data.sessionize(lf.select(["sample_id", "ts", "host", "path"]))
    return lf.select(["sample_id", "ts", "host", "path", "session_id"]).sort(["sample_id", "ts"]).collect()


def _window_filter(lf: pl.LazyFrame | pl.DataFrame, window_days: int | None, as_of) -> pl.LazyFrame:
    lf = lf.lazy() if isinstance(lf, pl.DataFrame) else lf
    if window_days is None:
        return lf
    return lf.filter(pl.col("ts") > as_of - pl.duration(days=window_days))


def _user_totals(base: pl.DataFrame, window_days: int | None, as_of) -> pl.DataFrame:
    lf = _window_filter(base, window_days, as_of)
    return lf.group_by("sample_id").agg(
        pl.len().alias("n_total"),
        pl.col("session_id").n_unique().alias("n_sessions_total"),
        pl.col("ts").dt.date().n_unique().alias("n_days_total"),
        pl.col("host").n_unique().alias("n_hosts_total"),
        pl.col("ts").min().alias("ts_min"),
        pl.col("ts").max().alias("ts_max"),
    ).collect()


def _aligned(df: pl.DataFrame, col: str, index: pd.Index) -> np.ndarray:
    """Column of a per-user frame aligned to ``index`` (NaN / NaT where absent)."""
    values = df[col].to_numpy()
    if not df.schema[col].is_temporal():
        values = values.astype(float)
    s = pd.Series(values, index=pd.Index(df["sample_id"].to_list()))
    return s.reindex(index).to_numpy()


# --------------------------------------------------------------------------
# lineage
# --------------------------------------------------------------------------
def tag_feature_specs(taxonomy: tx.Taxonomy, tag_id: str, templates: Sequence[str] | None = None,
                      windows: Sequence[str] | None = None) -> list[tuple[str, str]]:
    """``(template, window)`` pairs of one tag: its own ``features`` spec if it
    has one, else the library default."""
    node = taxonomy.get(tag_id)
    if node.features:
        specs = [(str(f["template"]), str(f.get("window", "all"))) for f in node.features]
    else:
        specs = [(t, w) for w in (windows or DEFAULT_WINDOWS) for t in (templates or DEFAULT_TEMPLATES)]
    for t, w in specs:
        if t not in TEMPLATES:
            raise ValueError(f"tag {tag_id}: unknown template {t!r}")
        parse_window(w)
    return specs


def tag_feature_lineage(taxonomy: tx.Taxonomy, tags: Sequence[str] | None = None,
                        templates: Sequence[str] | None = None,
                        windows: Sequence[str] | None = None) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """``(column -> lineage, tag -> [columns])`` without touching any data."""
    tag_ids = list(tags) if tags is not None else taxonomy.feature_tags()
    for t in tag_ids:
        taxonomy.get(t)
    lineage: dict[str, dict] = {}
    by_tag: dict[str, list[str]] = {}
    for tag_id in tag_ids:
        node = taxonomy.get(tag_id)
        cols = []
        for t, w in tag_feature_specs(taxonomy, tag_id, templates, windows):
            name = feature_name(tag_id, t, w)
            lineage[name] = {"tag_id": tag_id, "template": t, "window": w, "axis": node.axis,
                             "definition_v": node.definition_v, "matcher_v": node.matcher_v,
                             "state": node.state, "taxonomy_version": taxonomy.version}
            cols.append(name)
        by_tag[tag_id] = cols
    return lineage, by_tag


# --------------------------------------------------------------------------
# main builder
# --------------------------------------------------------------------------
def build_tag_features(
    events: str | Sequence[str] | pl.DataFrame | pl.LazyFrame,
    taxonomy: tx.Taxonomy,
    templates: Sequence[str] | None = None,
    windows: Sequence[str] | None = None,
    tags: Sequence[str] | None = None,
    sample_ids: Sequence[str] | None = None,
    states: Iterable[str] | str | None = "feature",
    units: pl.DataFrame | None = None,
    as_of: Any = None,
) -> pd.DataFrame:
    """User-level tag features, indexed by ``sample_id``.

    Parameters
    ----------
    events:
        Split name(s) or an event frame — see :func:`as_sessionized`.
    taxonomy:
        Taxonomy whose tags are featurised.  By default the *active leaves*
        (:meth:`agentxgb.taxonomy.Taxonomy.feature_tags`, ``states="feature"``);
        pass ``tags`` to featurise specific nodes (e.g. one proposed candidate)
        or ``states`` (an iterable of states, or ``None`` for every node).
    templates, windows:
        Library defaults for tags without their own ``features`` spec.
    sample_ids:
        Row order of the result (defaults to the sorted users of ``events``).
    units:
        Pre-computed unit table (see :func:`agentxgb.taxonomy.unit_table`).

    Returns
    -------
    pandas.DataFrame
        float64 columns ``<tag>__<template>__<window>``; ``attrs["lineage"]``,
        ``attrs["tag_columns"]``, ``attrs["skipped"]``, ``attrs["as_of"]``,
        ``attrs["templates_hash"]``.
    """
    templates = tuple(templates or DEFAULT_TEMPLATES)
    windows = tuple(windows or DEFAULT_WINDOWS)
    for t in templates:
        if t not in TEMPLATES:
            raise ValueError(f"unknown template {t!r}; known: {sorted(TEMPLATES)}")
    for w in windows:
        parse_window(w)

    base = as_sessionized(events)
    if as_of is None:
        as_of = base.select(pl.col("ts").max()).item()
    if sample_ids is None:
        sample_ids = sorted(base["sample_id"].unique().to_list())
    index = pd.Index(list(sample_ids), name="sample_id")

    if tags is not None:
        tag_ids = taxonomy.select_tags(tags)
    elif states == "feature":
        tag_ids = taxonomy.feature_tags()
    else:
        tag_ids = taxonomy.select_tags(None, states)
    units = tx.unit_table(base) if units is None else units
    unit_hits = taxonomy.match_units(units.select("host", "path"), tag_ids)

    skipped: dict[str, str] = {}
    featured: list[str] = []
    for tag_id in tag_ids:
        ct = taxonomy.compile(tag_id)
        if not ct.compilable:
            skipped[tag_id] = ct.reason or "not compilable"
        else:
            featured.append(tag_id)

    totals_all = _user_totals(base, None, as_of)
    n_total_all = _aligned(totals_all, "n_total", index)
    ts_max_all = _aligned(totals_all, "ts_max", index)  # datetime64[us] with NaT
    totals_by_window = {w: _user_totals(base, parse_window(w), as_of) for w in windows}

    cols: dict[str, np.ndarray] = {}
    lineage: dict[str, dict] = {}
    by_tag: dict[str, list[str]] = {}
    version = taxonomy.version

    for tag_id in featured:
        node = taxonomy.get(tag_id)
        hit_units = units.filter(unit_hits[tx.hit_column(tag_id)]).select("host", "path")
        specs = tag_feature_specs(taxonomy, tag_id, templates, windows)
        specs_by_window: dict[str, list[str]] = {}
        for t, w in specs:
            specs_by_window.setdefault(w, []).append(t)
        by_tag[tag_id] = []
        if hit_units.height == 0:
            empty = _empty_columns_for(tag_id, specs, len(index))
            for name, values in empty.items():
                cols[name] = values
                lineage[name] = _lineage_entry(node, *name.split("__")[1:], version)
                by_tag[tag_id].append(name)
            continue
        hits_all = base.join(hit_units, on=["host", "path"], how="semi")
        for w, tmpls in specs_by_window.items():
            w_days = parse_window(w)
            hit = _window_filter(hits_all, w_days, as_of)
            totals_w = totals_by_window.get(w)
            if totals_w is None:
                totals_w = _user_totals(base, w_days, as_of)
            need_host = any(TEMPLATES[t].needs_host_level for t in tmpls)
            mid = pl.col("ts_min") + (pl.col("ts_max") - pl.col("ts_min")) / 2
            q_ev = (
                hit.join(totals_all.select(["sample_id", "ts_min", "ts_max"]).lazy(), on="sample_id", how="left")
                .sort(["sample_id", "ts"])
                .group_by("sample_id")
                .agg(
                    pl.len().alias("n"),
                    pl.col("host").n_unique().alias("u"),
                    pl.col("session_id").n_unique().alias("s"),
                    pl.col("ts").dt.date().n_unique().alias("d"),
                    (pl.col("ts").dt.hour() < 7).sum().alias("night"),
                    (pl.col("ts").dt.weekday() >= 6).sum().alias("weekend"),
                    pl.col("ts").diff().dt.total_seconds().median().alias("gap_med_s"),
                    pl.col("ts").max().alias("t_last"),
                    (pl.col("ts") > mid).sum().alias("n_late"),
                    ((pl.col("ts_max") - pl.col("ts")).dt.total_seconds()
                     * (-math.log(2.0) / (DECAY_HALF_LIFE_DAYS * 86400.0))).exp().sum().alias("decay"),
                )
            )
            queries = [q_ev]
            if need_host:
                queries.append(
                    hit.group_by(["sample_id", "host"])
                    .agg(pl.len().alias("n"), pl.col("ts").dt.date().n_unique().alias("d"))
                    .group_by("sample_id")
                    .agg(
                        pl.col("n").max().alias("top1_n"),
                        (-((pl.col("n") / pl.col("n").sum()) * (pl.col("n") / pl.col("n").sum()).log())
                         .sum()).alias("ent"),
                        (pl.col("d") >= 2).mean().alias("revisit_rate"),
                    )
                )
            res = pl.collect_all(queries)
            ev, hd = res[0], (res[1] if need_host else None)

            n = np.nan_to_num(_aligned(ev, "n", index), nan=0.0)
            has = n > 0
            n_total = np.nan_to_num(_aligned(totals_w, "n_total", index), nan=0.0)
            t_last = _aligned(ev, "t_last", index)
            for t in tmpls:
                name = feature_name(tag_id, t, w)
                cols[name] = _template_column(
                    t, n=n, has=has, n_total=n_total, ev=ev, hd=hd, index=index,
                    ts_max_all=ts_max_all, t_last=t_last)
                lineage[name] = _lineage_entry(node, t, w, version)
                by_tag[tag_id].append(name)

    out = pd.DataFrame(cols, index=index).astype(np.float64) if cols else pd.DataFrame(index=index)
    out.attrs["lineage"] = lineage
    out.attrs["tag_columns"] = by_tag
    out.attrs["skipped"] = skipped
    out.attrs["as_of"] = str(as_of)
    out.attrs["templates_hash"] = templates_hash(templates, windows)
    return out


def _lineage_entry(node: tx.TagNode, template: str, window: str, version: str) -> dict:
    return {"tag_id": node.id, "template": template, "window": window, "axis": node.axis,
            "definition_v": node.definition_v, "matcher_v": node.matcher_v, "state": node.state,
            "taxonomy_version": version}


def _template_column(template: str, *, n, has, n_total, ev: pl.DataFrame, hd: pl.DataFrame | None,
                     index: pd.Index, ts_max_all: np.ndarray, t_last: np.ndarray) -> np.ndarray:
    """One template column aligned to ``index`` (see the module docstring for fills)."""
    N = len(index)
    nan = np.full(N, np.nan)

    def z(col: str) -> np.ndarray:
        return np.nan_to_num(_aligned(ev, col, index), nan=0.0)

    if template == "count":
        return n.copy()
    if template == "share":
        return np.where(n_total > 0, n / np.where(n_total > 0, n_total, 1.0), nan)
    if template == "n_hosts":
        return z("u")
    if template == "n_sessions":
        return z("s")
    if template == "active_days":
        return z("d")
    if template == "night_frac":
        return np.where(has, z("night") / np.where(has, n, 1.0), nan)
    if template == "weekend_frac":
        return np.where(has, z("weekend") / np.where(has, n, 1.0), nan)
    if template == "revisit_rate":
        return np.where(has, _aligned(hd, "revisit_rate", index), nan) if hd is not None else nan
    if template == "recency":
        age = (ts_max_all - t_last) / np.timedelta64(1, "D")
        return np.where(has, age.astype(float), nan)
    if template == "revisit_interval_p50":
        gap = _aligned(ev, "gap_med_s", index) / 3600.0
        return np.where(n >= 2, gap, nan)
    if template == "top1_share":
        return np.where(has, _aligned(hd, "top1_n", index) / np.where(has, n, 1.0), nan) if hd is not None else nan
    if template == "entropy":
        return np.where(has, _aligned(hd, "ent", index), nan) if hd is not None else nan
    if template == "trend":
        return np.where(has, (2.0 * z("n_late") - n) / np.where(has, n, 1.0), nan)
    if template == "decay_count":
        return z("decay")
    if template == "repeat_frac":
        return np.where(has, 1.0 - z("u") / np.where(has, n, 1.0), nan)
    raise ValueError(f"unhandled template {template!r}")


def _empty_columns_for(tag_id: str, specs: Sequence[tuple[str, str]], n_rows: int) -> dict[str, np.ndarray]:
    """Columns of a tag with no hit unit at all (every user is a "no hit")."""
    out = {}
    for t, w in specs:
        fill = 0.0 if TEMPLATES[t].kind == "count" or t == "share" else np.nan
        out[feature_name(tag_id, t, w)] = np.full(n_rows, fill, dtype=float)
    return out
