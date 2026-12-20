"""Round-2 (C2) behavior/time feature block `beh_` + EDA sparse-predicate block `eda_`.

All features are label-free and window-length robust: counts are normalized by
active days / events / fixed calendar-window fractions, and temporal positions
are relative to the row's own window (so they can be computed on D1 sub-windows).

Also provides a parameterized copy of C4's 48-d `struct` feature definition
(``struct_features``) so D1 sub-window baselines use the same definitions as the
full-window cached ``model1_feats_*``.
"""

from __future__ import annotations

import datetime as dt
import math
import time

import numpy as np
import pandas as pd
import polars as pl

from agentxgb import data

# Calendar windows (naive datetimes matching cache timestamps).
WINDOWS = {
    "train": (dt.datetime(2010, 1, 1, 0, 0, 0), dt.datetime(2010, 8, 31, 23, 59, 59)),
    "test": (dt.datetime(2010, 9, 1, 0, 0, 0), dt.datetime(2010, 9, 30, 23, 59, 59)),
}
D1_CUTS = {
    "main": (dt.datetime(2010, 6, 30, 23, 59, 59), dt.datetime(2010, 7, 1, 0, 0, 0)),
    "sens": (dt.datetime(2010, 4, 30, 23, 59, 59), dt.datetime(2010, 5, 1, 0, 0, 0)),
}

EMPLOYER_HOSTS = [
    "lockheedmartin.com",
    "northropgrumman.com",
    "raytheon.com",
    "boeing.com",
    "harris.com",
    "hp.com",
]


def _keylogger_cond() -> pl.Expr:
    """Label-free keylogger-vendor / special-keylogger-path predicate."""
    p = pl.col("path")
    h = pl.col("host")
    return (
        p.str.contains("NNXrlybttre", literal=True)
        | p.str.contains("free-keylogger", literal=True)
        | p.str.contains("SpectorPro_Windows", literal=True)
        | p.str.contains("computer-monitoring", literal=True)
        | p.str.contains("/keylogger/", literal=True)
        | p.str.contains("/wetest/", literal=True)
        | h.str.contains("softactivity", literal=True)
        | h.str.contains("relytec", literal=True)
        | h.str.contains("refog", literal=True)
        | h.str.contains("spectorsoft", literal=True)
        | h.str.contains("keylogger", literal=True)
        | h.str.contains("webwatcher", literal=True)
        | h.str.contains("wellresearchedreviews", literal=True)
    )


def _wikileaks_cond() -> pl.Expr:
    return (pl.col("host") == "wikileaks.org") | pl.col("path").str.contains(
        "Gur_Erny_Fgbel_Nobhg_QGNN", literal=True
    )


def _jobhunt_cond() -> pl.Expr:
    return pl.col("path").str.contains("WboUhagvat", literal=True)


def _gini(x: np.ndarray) -> float:
    if x.size == 0 or x.sum() == 0:
        return 0.0
    v = np.sort(x.astype(float))
    n = v.size
    idx = np.arange(1, n + 1)
    return float((2.0 * (idx * v).sum() / (n * v.sum())) - (n + 1.0) / n)


def _entropy(counts: np.ndarray) -> float:
    s = counts.sum()
    if s <= 0:
        return 0.0
    p = counts / s
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _window_weekend_frac(ws: dt.datetime, we: dt.datetime) -> float:
    days = pd.date_range(ws.date(), we.date(), freq="D")
    return float(np.mean(days.weekday >= 5))


def _base_dates(ws: dt.datetime, we: dt.datetime):
    return ws, we, (we - ws).total_seconds(), (we - ws).total_seconds() / 86400.0


def behavior_and_eda_features(events: pl.LazyFrame, ws: dt.datetime, we: dt.datetime) -> pd.DataFrame:
    """Compute per-sample_id ``beh_*`` and ``eda_*`` features for one window."""
    t0 = time.time()
    _, _, span_s, wd = _base_dates(ws, we)
    half_ts = ws + dt.timedelta(seconds=span_s / 2.0)
    q1_end = ws + dt.timedelta(seconds=span_s * 0.25)
    q3_start = ws + dt.timedelta(seconds=span_s * 0.75)
    last7_start = we - dt.timedelta(days=7)

    lf = events.select(["sample_id", "ts", "host", "path"])

    base = lf.group_by("sample_id").agg(
        pl.len().alias("n_events"),
        pl.col("host").n_unique().alias("n_hosts"),
        pl.col("ts").dt.date().n_unique().alias("n_days"),
        pl.col("ts").min().alias("ts_min"),
        pl.col("ts").max().alias("ts_max"),
        pl.col("ts").dt.hour().is_between(0, 5).sum().alias("n_night0005"),
        pl.col("ts").dt.hour().is_between(0, 5).any().alias("has_night0005"),
        (pl.col("ts").dt.hour() == 6).sum().alias("n_hour06"),
        (pl.col("ts").dt.hour() >= 21).sum().alias("n_late2123"),
        ((pl.col("ts").dt.hour() < 7) | (pl.col("ts").dt.hour() >= 21)).sum().alias("n_after_ext"),
        (pl.col("ts").dt.weekday() >= 6).sum().alias("n_weekend"),
        pl.col("ts")
        .filter(pl.col("ts").dt.hour().is_between(0, 5))
        .dt.date()
        .n_unique()
        .alias("n_days_night0005"),
        (pl.col("ts") >= pl.lit(last7_start)).sum().alias("n_last7d"),
        (pl.col("ts") <= pl.lit(q1_end)).sum().alias("n_q1"),
        (pl.col("ts") >= pl.lit(q3_start)).sum().alias("n_q4"),
        _jobhunt_cond().sum().alias("n_jobhunt"),
        _wikileaks_cond().sum().alias("n_wiki"),
        _keylogger_cond().sum().alias("n_keylog"),
        (pl.col("host") == "gotomeeting.com").sum().alias("n_gotomeeting"),
        (pl.col("host") == "logmein.com").sum().alias("n_logmein"),
        pl.col("host").is_in(EMPLOYER_HOSTS).sum().alias("n_employers"),
    ).collect()

    base = base.with_columns(
        [
            ((pl.col("ts_max") - pl.lit(ws)).dt.total_seconds() / span_s).alias("_last_pos"),
            (pl.col("n_days") / wd).alias("_active_day_coverage"),
            (pl.col("n_events") / pl.col("n_days")).alias("_ev_per_day"),
        ]
    ).with_columns(
        [
            (pl.col("n_night0005").log1p()).alias("beh_n_night0005"),
            (pl.col("n_night0005") / pl.col("n_events")).alias("beh_frac_night0005"),
            (pl.col("n_days_night0005") / pl.col("n_days")).alias("beh_days_night0005_frac"),
            (pl.col("n_hour06") / pl.col("n_events")).alias("beh_frac_hour06"),
            (pl.col("n_late2123") / pl.col("n_events")).alias("beh_frac_late2123"),
            (pl.col("n_after_ext") / pl.col("n_events")).alias("beh_frac_after_hours_ext"),
            ((pl.col("n_q4") + 1.0).log() - (pl.col("n_q1") + 1.0).log()).alias(
                "beh_volume_trend_q4_q1"
            ),
            (
                (pl.col("n_last7d") / pl.col("n_events")) / max(7.0 / wd, 1e-9)
            ).alias("beh_last7d_rate_ratio"),
            pl.col("_active_day_coverage").alias("beh_active_day_coverage"),
            pl.col("_last_pos").clip(0.0, 1.0).alias("beh_last_event_pos"),
            (
                (pl.col("n_weekend") / pl.col("n_events"))
                / max(_window_weekend_frac(ws, we), 1e-9)
            ).alias("beh_weekend_rate_ratio"),
        ]
    )

    # --- hour histogram shape ---
    hc = (
        lf.group_by(["sample_id", pl.col("ts").dt.hour().alias("hour")])
        .len()
        .collect()
        .to_pandas()
    )
    hc["p"] = hc["len"] / hc.groupby("sample_id")["len"].transform("sum")
    hg = hc.groupby("sample_id")
    hour_stats = pd.DataFrame(
        {
            "beh_hour_top1_share": hg["p"].max(),
            "beh_hour_hhi": hg["p"].apply(lambda v: float((v * v).sum())),
        }
    )
    idx_max = hc.loc[hg["p"].idxmax()].set_index("sample_id")["hour"]
    peak = idx_max.astype(float)
    hour_stats["beh_peak_hour_sin"] = np.sin(2 * np.pi * peak / 24.0)
    hour_stats["beh_peak_hour_cos"] = np.cos(2 * np.pi * peak / 24.0)

    # --- weekday distribution entropy ---
    wc = (
        lf.group_by(["sample_id", pl.col("ts").dt.weekday().alias("wd")])
        .len()
        .collect()
        .to_pandas()
    )
    wd_stats = wc.groupby("sample_id")["len"].apply(lambda v: _entropy(v.to_numpy()) / math.log(7.0))
    wd_stats.name = "beh_weekday_entropy_norm"

    # --- day-level burst / shape ---
    dc = (
        lf.group_by(["sample_id", pl.col("ts").dt.date().alias("day")])
        .agg(
            pl.len().alias("n"),
            pl.col("ts").dt.hour().min().alias("hmin"),
            pl.col("ts").dt.hour().max().alias("hmax"),
            pl.col("host").n_unique().alias("n_hosts_day"),
        )
        .collect()
        .to_pandas()
    )
    dg = dc.groupby("sample_id")["n"]
    day_stats = pd.DataFrame(
        {
            "beh_day_q10": np.log1p(dg.quantile(0.10)),
            "beh_day_q50": np.log1p(dg.quantile(0.50)),
            "beh_day_q90": np.log1p(dg.quantile(0.90)),
            "beh_day_cv": dg.std(ddof=1) / dg.mean().clip(lower=1.0),
            "beh_days_above_mean_frac": dg.apply(
                lambda v: float(np.mean(v.to_numpy() > 1.5 * v.mean()))
            ),
            "beh_day_gini": dg.apply(lambda v: _gini(v.to_numpy())),
        }
    )
    dg2 = dc.groupby("sample_id")
    day_stats["beh_day_first_hour_mean"] = dg2["hmin"].mean()
    day_stats["beh_day_last_hour_mean"] = dg2["hmax"].mean()
    day_stats["beh_daily_hosts_q90"] = dg2["n_hosts_day"].quantile(0.90)

    # --- sessions / gaps ---
    evs = data.sessionize(lf)
    sc = (
        evs.group_by(["sample_id", "session_id"])
        .agg(
            pl.len().alias("n"),
            (pl.col("ts").max() - pl.col("ts").min()).dt.total_seconds().alias("dur"),
        )
        .collect()
        .to_pandas()
    )
    sg = sc.groupby("sample_id")
    sess_stats = pd.DataFrame(
        {
            "beh_sess_dur_mean": np.log1p(sg["dur"].mean()),
            "beh_sess_dur_q90": np.log1p(sg["dur"].quantile(0.90)),
            "beh_sess_events_q90": np.log1p(sg["n"].quantile(0.90)),
        }
    )
    inner = (
        evs.select(["sample_id", "gap_s"])
        .filter(pl.col("gap_s").is_not_null() & (pl.col("gap_s") <= 1800))
        .group_by("sample_id")
        .agg(
            pl.col("gap_s").median().alias("inner_gap_median"),
            pl.col("gap_s").quantile(0.9).alias("inner_gap_p90"),
        )
        .collect()
        .to_pandas()
        .set_index("sample_id")
    )
    sess_stats["beh_inner_gap_median"] = np.log1p(inner["inner_gap_median"])
    sess_stats["beh_inner_gap_p90"] = np.log1p(inner["inner_gap_p90"])

    # --- host diversity over time ---
    hh = (
        lf.with_columns(
            pl.when(pl.col("ts") < pl.lit(half_ts)).then(0).otherwise(1).alias("half")
        )
        .group_by(["sample_id", "half", "host"])
        .len()
        .collect()
        .to_pandas()
    )
    hh["p"] = hh["len"] / hh.groupby(["sample_id", "half"])["len"].transform("sum")
    h_ent = hh.groupby(["sample_id", "half"])["p"].apply(
        lambda v: float(-(v * np.log(v)).sum())
    ).unstack("half")
    h_ent = h_ent.reindex(columns=[0, 1]).fillna(0.0)
    host_stats = pd.DataFrame(
        {
            "beh_host_entropy_diff": h_ent[1] - h_ent[0],
        }
    )
    hf = (
        lf.group_by(["sample_id", "host"])
        .agg(pl.col("ts").min().alias("first_ts"))
        .collect()
        .to_pandas()
    )
    hf["first_pos"] = (hf["first_ts"] - ws).dt.total_seconds() / span_s
    host_stats["beh_host_new_frac_h2"] = hf.groupby("sample_id")["first_pos"].apply(
        lambda v: float(np.mean(v.to_numpy() >= 0.5))
    )

    # --- jobhunt temporal position (EDA sparse block) ---
    jh = (
        lf.filter(_jobhunt_cond())
        .group_by("sample_id")
        .agg(
            pl.len().alias("n"),
            pl.col("ts").min().alias("first_ts"),
            pl.col("ts").max().alias("last_ts"),
            (pl.col("ts") >= pl.lit(q3_start)).sum().alias("n_lastq"),
        )
        .collect()
        .to_pandas()
    )
    jobhunt_stats = pd.DataFrame(index=jh["sample_id"])
    jobhunt_stats.index.name = "sample_id"
    jobhunt_stats["eda_jobhunt_any"] = 1.0
    jobhunt_stats["eda_jobhunt_first_pos"] = (
        (jh["first_ts"] - ws).dt.total_seconds() / span_s
    ).to_numpy()
    jobhunt_stats["eda_jobhunt_late"] = (
        jobhunt_stats["eda_jobhunt_first_pos"] >= 0.75
    ).astype(float)
    jobhunt_stats["eda_jobhunt_lastq_frac"] = (
        jh["n_lastq"] / jh["n"].clip(lower=1)
    ).to_numpy()

    # --- EDA predicates (train-derived from EDA_1, applied label-free) ---
    eda = base.select(
        [
            "sample_id",
            "has_night0005",
            "n_hour06",
            "n_wiki",
            "n_keylog",
            "n_jobhunt",
            "n_gotomeeting",
            "n_logmein",
            "n_employers",
            "_ev_per_day",
        ]
    ).to_pandas().set_index("sample_id")
    eda["eda_night_hit"] = eda["has_night0005"].astype(float)
    eda["eda_hour06_hit"] = (eda["n_hour06"] > 0).astype(float)
    eda["eda_wikileaks_hit"] = (eda["n_wiki"] > 0).astype(float)
    eda["eda_keylogger_hit"] = (eda["n_keylog"] > 0).astype(float)
    eda["eda_n_keylogger"] = np.log1p(eda["n_keylog"].to_numpy())
    eda["eda_early_stop_heavy"] = (
        (base["_last_pos"].to_numpy() <= 0.94) & (eda["_ev_per_day"].to_numpy() >= 80.0)
    ).astype(float)
    gm_rate = eda["n_gotomeeting"].to_numpy() / np.maximum(
        base["n_days"].to_numpy(), 1
    )
    lm_rate = eda["n_logmein"].to_numpy() / np.maximum(
        base["n_days"].to_numpy(), 1
    )
    eda["eda_gotomeeting_rate"] = np.log1p(gm_rate)
    eda["eda_logmein_rate"] = np.log1p(lm_rate)
    eda["eda_remote_high"] = ((gm_rate >= 0.5) | (lm_rate >= 0.1)).astype(float)
    eda["eda_employer_any"] = (eda["n_employers"] > 0).astype(float)
    eda = eda[
        [
            "eda_night_hit",
            "eda_hour06_hit",
            "eda_wikileaks_hit",
            "eda_keylogger_hit",
            "eda_n_keylogger",
            "eda_early_stop_heavy",
            "eda_remote_high",
            "eda_gotomeeting_rate",
            "eda_logmein_rate",
            "eda_employer_any",
        ]
    ]
    eda = eda.join(jobhunt_stats, how="left")
    eda["eda_jobhunt_any"] = eda["eda_jobhunt_any"].fillna(0.0)
    eda["eda_jobhunt_late"] = eda["eda_jobhunt_late"].fillna(0.0)
    eda["eda_jobhunt_lastq_frac"] = eda["eda_jobhunt_lastq_frac"].fillna(0.0)

    # interactions
    base_pd = base.to_pandas().set_index("sample_id")
    beh = pd.DataFrame(index=base_pd.index)
    for c in base_pd.columns:
        if c.startswith("beh_"):
            beh[c] = base_pd[c]
    beh = beh.join([hour_stats, wd_stats, day_stats, sess_stats, host_stats], how="left")
    beh["beh_night_x_burst"] = (
        beh["beh_frac_night0005"] * np.log1p(base_pd["n_events"])
    )
    beh["beh_weekend_x_burst"] = (
        (base_pd["n_weekend"] / base_pd["n_events"]) * np.log1p(base_pd["n_events"])
    )
    beh = beh.sort_index().astype(np.float32)
    eda = eda.sort_index().astype(np.float32)
    out = beh.join(eda, how="outer")
    out.index.name = "sample_id"
    print(f"    beh+eda features: {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Parameterized copy of C4's 48-D struct features (for D1 sub-windows only).
# Keep this implementation byte-aligned with model1_features.structural_features.
# ---------------------------------------------------------------------------
def struct_features(events: pl.LazyFrame) -> pd.DataFrame:
    t0 = time.time()
    evs = data.sessionize(events.select(["sample_id", "ts", "host", "path"]))

    base = (
        evs.group_by("sample_id")
        .agg(
            pl.len().alias("st_n_events"),
            pl.col("host").n_unique().alias("st_n_unique_hosts"),
            pl.col("ts").dt.date().n_unique().alias("st_n_active_days"),
            pl.col("ts").min().alias("ts_min"),
            pl.col("ts").max().alias("ts_max"),
            pl.col("session_id").n_unique().alias("st_n_sessions"),
            pl.col("gap_s").mean().alias("st_mean_gap_s"),
            pl.col("gap_s").median().alias("st_median_gap_s"),
            pl.col("gap_s").quantile(0.9).alias("st_p90_gap_s"),
            pl.col("gap_s").max().alias("st_max_gap_s"),
            pl.col("gap_s").std().alias("st_std_gap_s"),
            (pl.col("gap_s") > data.SESSION_GAP_SECONDS).sum().alias("n_long_gaps"),
            pl.col("gap_s").is_not_null().sum().alias("n_gaps"),
            (pl.col("gap_s") < 60).sum().alias("n_short_gaps"),
            (pl.col("gap_s") < 10).sum().alias("n_very_short_gaps"),
            (pl.col("ts").dt.hour() < 7).mean().alias("st_night_frac"),
            ((pl.col("ts").dt.hour() >= 9) & (pl.col("ts").dt.hour() < 17)).mean().alias("st_work_frac"),
            (pl.col("ts").dt.hour() >= 18).mean().alias("st_evening_frac"),
            ((pl.col("ts").dt.hour() < 9) | (pl.col("ts").dt.hour() >= 18)).mean().alias("st_after_hours_frac"),
            (pl.col("ts").dt.weekday() >= 6).mean().alias("st_weekend_frac"),
            (pl.col("ts") >= pl.col("ts").max() - pl.duration(days=7)).mean().alias("st_last7d_frac"),
            (pl.col("ts") > pl.col("ts").min() + (pl.col("ts").max() - pl.col("ts").min()) / 2)
            .mean().alias("st_late_frac"),
            ((pl.col("ts").dt.hour().cast(pl.Float64) * (2 * math.pi / 24)).sin()).mean().alias("st_hour_sin_mean"),
            ((pl.col("ts").dt.hour().cast(pl.Float64) * (2 * math.pi / 24)).cos()).mean().alias("st_hour_cos_mean"),
        )
        .collect()
    )
    base = base.with_columns(
        ((pl.col("ts_max") - pl.col("ts_min")).dt.total_days() + 1).alias("st_span_days"),
        (pl.col("st_n_events") / pl.col("st_n_active_days")).alias("st_events_per_active_day"),
        (pl.col("st_n_events") / pl.col("st_n_sessions")).alias("st_events_per_session"),
        (pl.col("st_n_unique_hosts") / pl.col("st_n_active_days")).alias("st_hosts_per_active_day"),
        (pl.col("st_n_sessions") / pl.col("st_n_active_days")).alias("st_sessions_per_active_day"),
        (pl.col("n_long_gaps") / pl.col("n_gaps")).alias("st_frac_long_gaps"),
        (pl.col("n_short_gaps") / pl.col("n_gaps")).alias("st_frac_short_gaps"),
        (pl.col("n_very_short_gaps") / pl.col("n_gaps")).alias("st_frac_very_short_gaps"),
        (1.0 - pl.col("st_n_unique_hosts") / pl.col("st_n_events")).alias("st_host_revisit_frac"),
    ).with_columns(
        (pl.col("st_n_events") / pl.col("st_span_days")).alias("st_events_per_span_day"),
        (pl.col("st_n_active_days") / pl.col("st_span_days")).alias("st_active_day_frac"),
        (pl.col("st_n_events").log1p()).alias("st_log_n_events"),
        (2.0 * pl.col("st_late_frac") - 1.0).alias("st_trend"),
    )
    hc = evs.group_by(["sample_id", pl.col("ts").dt.hour().alias("hour")]).agg(pl.len().alias("n")).collect()
    hour_agg = (
        hc.with_columns((pl.col("n") / pl.col("n").sum().over("sample_id")).alias("p"))
        .group_by("sample_id")
        .agg(-(pl.col("p") * pl.col("p").log()).sum().alias("st_hour_entropy"),
             pl.len().alias("st_n_active_hours"))
    )
    dc = (
        evs.group_by(["sample_id", pl.col("ts").dt.date().alias("day")])
        .agg(
            pl.len().alias("n"),
            (pl.col("ts").dt.hour() < 7).any().alias("any_night"),
            (pl.col("ts").dt.weekday() >= 6).any().alias("any_weekend"),
        )
        .collect()
    )
    day_agg = dc.group_by("sample_id").agg(
        pl.col("n").max().alias("st_max_day_events"),
        pl.col("n").mean().alias("mean_day_events"),
        pl.col("n").std().alias("st_std_day_events"),
        pl.col("any_night").sum().alias("st_night_active_days"),
        pl.col("any_weekend").sum().alias("st_weekend_active_days"),
    )
    sc = evs.group_by(["sample_id", "session_id"]).agg(pl.len().alias("n")).collect()
    sess_agg = sc.group_by("sample_id").agg(
        pl.col("n").max().alias("st_max_session_events"),
        (pl.col("n") == 1).mean().alias("st_single_event_session_frac"),
        pl.col("n").std().alias("st_std_session_events"),
    )
    hcn = evs.group_by(["sample_id", "host"]).agg(pl.len().alias("n")).collect()
    host_agg = (
        hcn.with_columns(
            (pl.col("n") / pl.col("n").sum().over("sample_id")).alias("p"),
            pl.col("n").rank("ordinal", descending=True).over("sample_id").alias("rk"),
        )
        .group_by("sample_id")
        .agg(
            pl.col("p").max().alias("st_top1_host_share"),
            pl.col("p").filter(pl.col("rk") <= 3).sum().alias("st_top3_host_share"),
            pl.col("p").filter(pl.col("rk") <= 5).sum().alias("st_top5_host_share"),
            pl.col("p").filter(pl.col("rk") <= 10).sum().alias("st_top10_host_share"),
            -(pl.col("p") * pl.col("p").log()).sum().alias("st_host_entropy"),
            (pl.col("p") ** 2).sum().alias("st_host_hhi"),
            (pl.col("n") == 1).mean().alias("st_host_singleton_frac"),
        )
    )
    hdc = (
        evs.select(["sample_id", "host", pl.col("ts").dt.date().alias("day")])
        .unique()
        .group_by(["sample_id", "host"])
        .agg(pl.len().alias("n_days"))
        .collect()
    )
    host_day_agg = hdc.group_by("sample_id").agg(
        (pl.col("n_days") >= 2).mean().alias("st_host_multi_day_frac")
    )
    out = (
        base.join(hour_agg, on="sample_id", how="left")
        .join(day_agg, on="sample_id", how="left")
        .join(sess_agg, on="sample_id", how="left")
        .join(host_agg, on="sample_id", how="left")
        .join(host_day_agg, on="sample_id", how="left")
        .with_columns(
            (pl.col("st_max_day_events") / pl.col("mean_day_events")).alias("st_day_burst_ratio"),
            (pl.col("st_night_active_days") / pl.col("st_n_active_days")).alias("st_night_active_day_frac"),
            (pl.col("st_weekend_active_days") / pl.col("st_n_active_days")).alias("st_weekend_active_day_frac"),
        )
        .drop(["ts_min", "ts_max", "mean_day_events", "n_long_gaps", "n_gaps",
               "n_short_gaps", "n_very_short_gaps", "st_late_frac",
               "st_night_active_days", "st_weekend_active_days"])
        .sort("sample_id")
        .to_pandas()
        .set_index("sample_id")
    )
    out = out.astype(np.float32)
    print(f"    struct(subwindow): {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


def subset_events(split: str, ws: dt.datetime, we: dt.datetime) -> pl.LazyFrame:
    return data.scan_events(split).filter(
        (pl.col("ts") >= pl.lit(ws)) & (pl.col("ts") <= pl.lit(we))
    )
