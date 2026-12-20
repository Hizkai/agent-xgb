"""C3 Round 2 — the compact semantic block ``sem_`` (15 dims) on top of C4's ``struct``.

Design rules (PROTOCOL_V2 §3.5 / C4 MODEL_1 §5.3):

* **compact**: 15 columns, every one a deterministic function of the row's own
  window events (no fitted vocabulary / IDF / SVD → fold-local holds trivially,
  no cross-window information → as-of holds trivially, no flag is ever touched);
* **window-length robust**: shares, per-active-day rates and positions inside
  the user's own window (train 8 months, test 1 month, D1 sub-windows 2–6
  months) — no absolute dates, no raw counts;
* **sparse-safe**: no hit → 0 for hit indicators, NaN for ratios / positions
  (XGBoost's native missing handling; never "hit with value 0").

Only the parts of SEMANTICS_1 that carried signal are used: the three scenario
pages (leak document, keylogger product page, JobHunting page).  The JobHunting
page is a background page (≈ 1/3 of all users), so it is encoded by *when* and
*how concentrated* it is (C2 EDA_1 §4.4), not by presence alone.  The
remote-access pair (gotomeeting / logmein, C2 EDA_1 P2-a) is kept as a separate
2-dim group so that it can be ablated on its own.

Groups
------
G_scen  (5): sem_leak_hit, sem_keylogger_hit, sem_scenario_hit,
             sem_scenario_night_frac, sem_scenario_last_pos
G_job   (8): sem_job_hit, sem_job_employer_share, sem_job_board_share,
             sem_job_per_active_day, sem_job_first_pos, sem_job_last_pos,
             sem_job_span_frac, sem_job_lastq_share
G_remote(2): sem_remote_share, sem_remote_per_active_day
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import polars as pl

from agentxgb import data
from agentxgb import taxonomy as tx
from experiments.campaign import semantics_v2 as sv

REMOTE_HOSTS = ["gotomeeting.com", "logmein.com"]
TAGS = ("intent.leak_doc", "intent.keylogger_any", "intent.job_hunt_token",
        "intent.job_hunt_on_employer", "intent.job_hunt_on_board")

G_SCEN = ["sem_leak_hit", "sem_keylogger_hit", "sem_scenario_hit",
          "sem_scenario_night_frac", "sem_scenario_last_pos"]
G_JOB = ["sem_job_hit", "sem_job_employer_share", "sem_job_board_share", "sem_job_per_active_day",
         "sem_job_first_pos", "sem_job_last_pos", "sem_job_span_frac", "sem_job_lastq_share"]
G_REMOTE = ["sem_remote_share", "sem_remote_per_active_day"]
SEM_COLUMNS = [*G_SCEN, *G_JOB, *G_REMOTE]
GROUPS = {"scen": G_SCEN, "job": G_JOB, "remote": G_REMOTE}


def _taxonomy() -> tx.Taxonomy:
    """Seed + v2 nodes; only the path-level scenario tags are used here."""
    return sv.semantic_taxonomy_v2(ids=list(TAGS), state="active")


def sem_features(events: pl.DataFrame | pl.LazyFrame, tax: tx.Taxonomy | None = None) -> pd.DataFrame:
    """``sem_`` block for one event frame (one window / sub-window), indexed by ``sample_id``."""
    lf = events.lazy() if isinstance(events, pl.DataFrame) else events
    lf = lf.select(["sample_id", "ts", "host", "path"])
    tax = _taxonomy() if tax is None else tax
    units = tx.unit_table(lf)
    uh = tax.match_units(units.select("host", "path"), list(TAGS))
    hit_cols = [tx.hit_column(t) for t in TAGS]
    uh = uh.with_columns(pl.col("host").is_in(REMOTE_HOSTS).alias("hit::sem.remote"))
    ev = lf.join(uh.select(["host", "path", *hit_cols, "hit::sem.remote"]).lazy(),
                 on=["host", "path"], how="left").collect()
    ev = ev.with_columns([pl.col(c).fill_null(False) for c in [*hit_cols, "hit::sem.remote"]])

    # position of every event inside the user's own window (0 = first event, 1 = last event)
    ev = ev.with_columns(
        (pl.col("ts") - pl.col("ts").min().over("sample_id")).dt.total_seconds().alias("_dt"),
        ((pl.col("ts").max() - pl.col("ts").min()).over("sample_id").dt.total_seconds()).alias("_span"),
    ).with_columns(
        pl.when(pl.col("_span") > 0).then(pl.col("_dt") / pl.col("_span")).otherwise(0.5).alias("_pos"),
        (pl.col("ts").dt.hour() < 7).alias("_night"),
    )

    leak, keyl, job = (tx.hit_column(t) for t in ("intent.leak_doc", "intent.keylogger_any", "intent.job_hunt_token"))
    jemp, jbrd = tx.hit_column("intent.job_hunt_on_employer"), tx.hit_column("intent.job_hunt_on_board")
    scen = pl.col(leak) | pl.col(keyl) | pl.col(job)
    rem = pl.col("hit::sem.remote")

    def n(mask: pl.Expr) -> pl.Expr:
        return pl.col("ts").filter(mask).len().cast(pl.Float64)

    def first(mask: pl.Expr) -> pl.Expr:
        return pl.col("_pos").filter(mask).min()

    def last(mask: pl.Expr) -> pl.Expr:
        return pl.col("_pos").filter(mask).max()

    agg = ev.group_by("sample_id").agg(
        pl.len().cast(pl.Float64).alias("n_events"),
        pl.col("ts").dt.date().n_unique().cast(pl.Float64).alias("n_active_days"),
        n(pl.col(leak)).alias("n_leak"),
        n(pl.col(keyl)).alias("n_keyl"),
        n(pl.col(job)).alias("n_job"),
        n(pl.col(jemp)).alias("n_jemp"),
        n(pl.col(jbrd)).alias("n_jbrd"),
        n(rem).alias("n_rem"),
        first(pl.col(job)).alias("job_first"),
        last(pl.col(job)).alias("job_last"),
        first(scen).alias("scen_first"),
        last(scen).alias("scen_last"),
        n(scen & pl.col("_night")).alias("scen_night"),
        n(pl.col(job) & (pl.col("_pos") >= 0.75)).alias("job_lastq"),
    )
    agg = agg.with_columns((pl.col("n_leak") + pl.col("n_keyl") + pl.col("n_job")).alias("n_scen"))
    out = agg.sort("sample_id").select(
        pl.col("sample_id"),
        (pl.col("n_leak") > 0).cast(pl.Float64).alias("sem_leak_hit"),
        (pl.col("n_keyl") > 0).cast(pl.Float64).alias("sem_keylogger_hit"),
        (pl.col("n_scen") > 0).cast(pl.Float64).alias("sem_scenario_hit"),
        pl.when(pl.col("n_scen") > 0).then(pl.col("scen_night") / pl.col("n_scen")).otherwise(None)
        .alias("sem_scenario_night_frac"),
        pl.when(pl.col("n_scen") > 0).then(pl.col("scen_last")).otherwise(None).alias("sem_scenario_last_pos"),
        (pl.col("n_job") > 0).cast(pl.Float64).alias("sem_job_hit"),
        pl.when(pl.col("n_job") > 0).then(pl.col("n_jemp") / pl.col("n_events")).otherwise(None)
        .alias("sem_job_employer_share"),
        pl.when(pl.col("n_job") > 0).then(pl.col("n_jbrd") / pl.col("n_events")).otherwise(None)
        .alias("sem_job_board_share"),
        pl.when(pl.col("n_job") > 0).then(pl.col("n_job") / pl.col("n_active_days")).otherwise(None)
        .alias("sem_job_per_active_day"),
        pl.when(pl.col("n_job") > 0).then(pl.col("job_first")).otherwise(None).alias("sem_job_first_pos"),
        pl.when(pl.col("n_job") > 0).then(pl.col("job_last")).otherwise(None).alias("sem_job_last_pos"),
        pl.when(pl.col("n_job") > 0).then(pl.col("job_last") - pl.col("job_first")).otherwise(None)
        .alias("sem_job_span_frac"),
        pl.when(pl.col("n_job") > 0).then(pl.col("job_lastq") / pl.col("n_job")).otherwise(None)
        .alias("sem_job_lastq_share"),
        pl.when(pl.col("n_rem") > 0).then(pl.col("n_rem") / pl.col("n_events")).otherwise(None)
        .alias("sem_remote_share"),
        pl.when(pl.col("n_rem") > 0).then(pl.col("n_rem") / pl.col("n_active_days")).otherwise(None)
        .alias("sem_remote_per_active_day"),
    )
    df = out.to_pandas().set_index("sample_id").astype(np.float32)
    return df[SEM_COLUMNS]


def sem_split(split: str) -> pd.DataFrame:
    """``sem_`` block of a whole split (train / test; never oot in discovery code)."""
    return sem_features(data.scan_events(split))


def sem_frame(events: pl.DataFrame | pl.LazyFrame) -> pd.DataFrame:
    return sem_features(events)


def describe() -> dict:
    return {
        "columns": SEM_COLUMNS,
        "groups": GROUPS,
        "tags": list(TAGS),
        "remote_hosts": REMOTE_HOSTS,
        "no_hit": {"hit": 0.0, "ratio_or_position": "NaN"},
        "fit": "none (deterministic regexes / host lists; fold-local and as-of hold trivially)",
    }


if __name__ == "__main__":
    import json

    for s in ("train", "test"):
        df = sem_split(s)
        print(s, df.shape)
        print(df.describe().T[["count", "mean", "50%", "max"]])
    print(json.dumps(describe(), indent=1))
