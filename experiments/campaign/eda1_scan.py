"""EDA_1 step 5: single-feature / predicate scan leaderboard (train only)."""

from __future__ import annotations

import numpy as np
import polars as pl

from .eda1_common import (
    auc_from_scores,
    hypergeom_p,
    load_events,
    train_labels,
    write_json,
)


def main() -> None:
    labels = train_labels().sort("sample_id")
    ev = load_events("train").sort(["sample_id", "ts"])

    base = (
        ev.group_by("sample_id")
        .agg(
            pl.len().alias("n_events"),
            pl.col("ts").dt.date().n_unique().alias("n_active_days"),
            pl.col("ts").max().alias("ts_max"),
            pl.col("ts").min().alias("ts_min"),
            pl.col("host").n_unique().alias("n_hosts"),
            pl.col("path").n_unique().alias("n_paths"),
            (pl.col("ts").dt.hour().is_between(0, 5)).sum().alias("n_night"),
            (pl.col("ts").dt.hour().is_between(0, 5)).mean().alias("f_night"),
            (pl.col("ts").dt.hour() == 6).sum().alias("n_hour6"),
            (pl.col("ts").dt.weekday() >= 6).sum().alias("n_weekend"),
            pl.col("path").str.contains("WboUhagvat", literal=True).sum().alias("n_jobhunt"),
            pl.col("path").str.contains("NNXrlybttre", literal=True).sum().alias("n_keylog_path"),
            pl.col("path").str.contains("Gur_Erny", literal=True).sum().alias("n_wiki_path"),
            (pl.col("host") == "wikileaks.org").sum().alias("n_wiki_host"),
            (pl.col("host") == "dropbox.com").sum().alias("n_dropbox"),
            (pl.col("host") == "gotomeeting.com").sum().alias("n_gotomeeting"),
            (pl.col("host") == "logmein.com").sum().alias("n_logmein"),
            (
                pl.col("host").is_in(
                    [
                        "job-hunt.org",
                        "monster.com",
                        "careerbuilder.com",
                        "linkedin.com",
                        "simplyhired.com",
                        "indeed.com",
                        "jobhuntersbible.com",
                        "taleo.net",
                    ]
                )
            )
            .sum()
            .alias("n_jobsites"),
            (
                pl.col("host").is_in(
                    [
                        "lockheedmartin.com",
                        "northropgrumman.com",
                        "raytheon.com",
                        "boeing.com",
                        "harris.com",
                        "hp.com",
                    ]
                )
            )
            .sum()
            .alias("n_employers"),
            (pl.col("host") == "blackhatworld.com").sum().alias("n_blackhat"),
            (
                (pl.col("host") == "gotomeeting.com")
                | (pl.col("host") == "logmein.com")
                | (pl.col("host") == "citrixonline.com")
            )
            .sum()
            .alias("n_remote"),
        )
        .collect()
    )

    # jobhunt temporal features
    jh = (
        ev.filter(pl.col("path").str.contains("WboUhagvat", literal=True))
        .group_by("sample_id")
        .agg(
            pl.len().alias("jh_n"),
            pl.col("ts").min().alias("jh_tmin"),
            pl.col("ts").max().alias("jh_tmax"),
            (pl.col("ts") >= pl.datetime(2010, 7, 1)).sum().alias("jh_n_l2m"),
        )
        .collect()
        .with_columns(
            [
                pl.col("jh_tmin").dt.month().alias("jh_start_month"),
                (pl.col("jh_n_l2m") / pl.col("jh_n")).alias("jh_f_last2m"),
                ((pl.col("jh_tmax") - pl.col("jh_tmin")).dt.total_days()).alias("jh_span_days"),
            ]
        )
    )
    # session / daily burst features
    sess = (
        ev.with_columns(pl.col("ts").diff().dt.total_seconds().over("sample_id").alias("gap"))
        .with_columns(
            ((pl.col("gap").is_null()) | (pl.col("gap") > 1800)).cast(pl.Int64).cum_sum().over("sample_id").alias("sid")
        )
        .group_by(["sample_id", "sid"])
        .agg(
            pl.len().alias("n"),
            (pl.col("ts").max() - pl.col("ts").min()).dt.total_seconds().alias("dur"),
        )
        .group_by("sample_id")
        .agg(
            pl.len().alias("n_sessions"),
            pl.col("n").mean().alias("sess_n_mean"),
            pl.col("dur").mean().alias("sess_dur_mean"),
        )
        .collect()
    )
    day = (
        ev.group_by(["sample_id", pl.col("ts").dt.date().alias("d")])
        .len()
        .collect()
        .group_by("sample_id")
        .agg(
            pl.col("len").max().alias("day_n_max"),
            pl.col("len").std().alias("day_n_std"),
            pl.col("len").mean().alias("day_n_mean"),
        )
    )
    gap = (
        ev.with_columns(pl.col("ts").diff().dt.total_seconds().over("sample_id").alias("gap"))
        .filter(pl.col("gap").is_not_null())
        .group_by("sample_id")
        .agg(pl.col("gap").max().alias("gap_max"), pl.col("gap").median().alias("gap_median"))
        .collect()
    )
    df = (
        base.join(jh, on="sample_id", how="left")
        .join(sess, on="sample_id", how="left")
        .join(day, on="sample_id", how="left")
        .join(gap, on="sample_id", how="left")
        .join(labels, on="sample_id", how="left")
    )
    df = df.with_columns(
        [
            (pl.col("n_events") / pl.col("n_active_days")).alias("events_per_day"),
            ((pl.datetime(2010, 8, 31, 23, 59, 59) - pl.col("ts_max")).dt.total_days()).alias(
                "days_before_end"
            ),
            (pl.col("ts_max") < pl.datetime(2010, 8, 15)).alias("m_early"),
            (pl.col("n_events") > 8000).alias("heavy"),
            (pl.col("n_night") > 0).alias("m_night"),
            (pl.col("n_wiki_path") > 0).alias("m_wiki"),
            (pl.col("n_keylog_path") > 0).alias("m_keylog"),
            (
                (pl.col("n_jobhunt") > 0)
                & (pl.col("jh_start_month") >= 7)
            ).alias("m_jobhunt_late"),
            (
                (pl.col("n_gotomeeting") >= 100) | (pl.col("n_logmein") >= 20)
            ).alias("m_remote_high"),
            (pl.col("n_dropbox") > 0).alias("m_dropbox"),
            (pl.col("n_employers") > 0).alias("m_employers"),
            (pl.col("n_hour6") > 0).alias("m_hour6"),
            (pl.col("n_weekend") > 0).alias("m_weekend"),
        ]
    ).with_columns(
        [
            (pl.col("m_early") & pl.col("heavy")).alias("m_early_heavy"),
            (pl.col("n_blackhat") > 0).alias("m_blackhat"),
        ]
    )

    y = df["flag"].to_numpy()
    n_pos_total = int(y.sum())
    n_total = len(y)
    base_rate = n_pos_total / n_total

    rows = []

    def add_binary(name: str, col: str, family: str, note: str) -> None:
        s = df[col].fill_null(False).to_numpy().astype(bool)
        n = int(s.sum())
        npos = int(y[s].sum())
        rows.append(
            {
                "feature": name,
                "family": family,
                "kind": "binary",
                "users_with": n,
                "pos_with": npos,
                "precision": npos / n if n else 0.0,
                "recall": npos / n_pos_total,
                "lift": (npos / n) / base_rate if n else 0.0,
                "auc": auc_from_scores(y, s.astype(float)),
                "p": hypergeom_p(npos, n),
                "note": note,
            }
        )

    def add_cont(name: str, col: str, family: str, note: str, subset: np.ndarray | None = None) -> None:
        s = df[col].fill_null(0).to_numpy().astype(float)
        yv = y
        if subset is not None:
            s = s[subset]
            yv = y[subset]
        rows.append(
            {
                "feature": name,
                "family": family,
                "kind": "continuous",
                "users_with": None if subset is None else int(subset.sum()),
                "pos_with": None if subset is None else int(yv.sum()),
                "precision": None,
                "recall": None,
                "lift": None,
                "auc": auc_from_scores(yv, s),
                "p": None,
                "note": note,
            }
        )

    # binary predicates
    add_binary("night_00_05", "m_night", "temporal", "any event hour 00-05")
    add_binary("wikileaks_special_path", "m_wiki", "path", "The_Real_Story_About_DTAA path on wikileaks.org")
    add_binary("keylogger_special_path", "m_keylog", "path", "AAKeylogger token (keylogger vendor hosts)")
    add_binary("early_stop_heavy", "m_early_heavy", "temporal", "last event < Aug-15 AND n_events>8000")
    add_binary("remote_high", "m_remote_high", "host", "gotomeeting>=100 or logmein>=20 events")
    add_binary("jobhunt_late", "m_jobhunt_late", "path", "JobHunting path present AND first seen Jul-Aug")
    s_jh = (df["n_jobhunt"].fill_null(0) > 0).to_numpy()
    n_jh, p_jh = int(s_jh.sum()), int(y[s_jh].sum())
    rows.append(
        {
            "feature": "jobhunt_any",
            "family": "path",
            "kind": "binary",
            "users_with": n_jh,
            "pos_with": p_jh,
            "precision": p_jh / n_jh,
            "recall": p_jh / n_pos_total,
            "lift": (p_jh / n_jh) / base_rate,
            "auc": auc_from_scores(y, s_jh.astype(float)),
            "p": hypergeom_p(p_jh, n_jh),
            "note": "any WboUhagvat (JobHunting) path",
        }
    )
    add_binary("hour_06_any", "m_hour6", "temporal", "any event at 06:00")
    add_binary("weekend_any", "m_weekend", "temporal", "any weekend event")
    add_binary("dropbox_any", "m_dropbox", "host", "any dropbox.com event")
    add_binary("employers_any", "m_employers", "host", "any defense-contractor employer host")
    add_binary("blackhatworld", "m_blackhat", "host", "blackhatworld.com presence")
    add_binary("early_stop", "m_early", "temporal", "last event before Aug-15 (any volume)")

    # continuous
    add_cont("gap_max", "gap_max", "temporal", "max inter-event gap (s)")
    add_cont("day_n_std", "day_n_std", "temporal", "std of events per active day")
    add_cont("day_n_max", "day_n_max", "temporal", "max events in one day")
    add_cont("n_hosts", "n_hosts", "breadth", "distinct hosts")
    add_cont("n_paths", "n_paths", "breadth", "distinct paths")
    add_cont("n_events", "n_events", "volume", "total events")
    add_cont("events_per_day", "events_per_day", "volume", "events / active day")
    add_cont("n_sessions", "n_sessions", "temporal", "sessions (30-min split)")
    add_cont("sess_n_mean", "sess_n_mean", "temporal", "mean events per session")
    add_cont("sess_dur_mean", "sess_dur_mean", "temporal", "mean session duration (s)")
    add_cont("days_before_end", "days_before_end", "temporal", "days from last event to Aug-31")
    add_cont("n_gotomeeting", "n_gotomeeting", "host", "gotomeeting.com events")
    add_cont("n_logmein", "n_logmein", "host", "logmein.com events")
    add_cont("n_dropbox", "n_dropbox", "host", "dropbox.com events")
    add_cont("n_employers", "n_employers", "host", "employer-host events")
    add_cont("n_jobhunt", "n_jobhunt", "path", "JobHunting path events")
    jh_visitors = (df["n_jobhunt"].fill_null(0) > 0).to_numpy()
    add_cont("jh_f_last2m", "jh_f_last2m", "temporal-path", "jobhunt share in Jul-Aug (visitors only)", jh_visitors)
    add_cont("jh_span_days", "jh_span_days", "temporal-path", "jobhunt first-last span (visitors only)", jh_visitors)
    add_cont("jh_start_month", "jh_start_month", "temporal-path", "jobhunt first month (visitors only)", jh_visitors)

    # union rules
    union_defs = {
        "union_precise_v1": [
            "m_night",
            "m_wiki",
            "m_keylog",
            "m_early_heavy",
            "m_remote_high",
            "m_jobhunt_late",
        ],
        "union_precise_v1_plus_weekend_hour6": [
            "m_night",
            "m_wiki",
            "m_keylog",
            "m_early_heavy",
            "m_remote_high",
            "m_jobhunt_late",
            "m_hour6",
        ],
    }
    union_stats = {}
    for name, cols in union_defs.items():
        mask = np.zeros(n_total, dtype=bool)
        for c in cols:
            mask |= df[c].fill_null(False).to_numpy().astype(bool)
        n, npos = int(mask.sum()), int(y[mask].sum())
        union_stats[name] = {
            "components": cols,
            "users": n,
            "pos_users": npos,
            "precision": npos / n if n else 0.0,
            "recall": npos / n_pos_total,
            "lift": (npos / n) / base_rate if n else 0.0,
            "p": hypergeom_p(npos, n),
        }

    # rank: binary by p (uncorrected) / AUC; continuous by AUC
    binary = sorted([r for r in rows if r["kind"] == "binary"], key=lambda r: (r["p"] if r["p"] is not None else 1.0))
    cont = sorted([r for r in rows if r["kind"] == "continuous"], key=lambda r: max(r["auc"], 1 - r["auc"]), reverse=True)

    out = {
        "base_rate": base_rate,
        "n_users": n_total,
        "n_pos": n_pos_total,
        "binary_by_p": binary,
        "continuous_by_abs_auc": cont,
        "union_rules": union_stats,
        "caveats": [
            "All stats are in-sample on train (99 positives / 2000 users); p-values are uncorrected for the many features scanned.",
            "Wikileaks/keylogger/night rules are rare (3-11 users) => high precision, limited recall.",
            "Host presence is nearly uninformative: 465/467 hosts appear in >=1 positive user.",
            "Test is a 1-month window (Sep) vs train 8 months: raw count features drift; use per-day / within-window rates.",
            "Any feature whose signal comes only from cross-window user overlap is memory, not generalization.",
        ],
    }

    path = write_json("eda1_scan.json", out)
    print(f"wrote {path}")
    print("binary predicates by p:")
    for r in binary[:12]:
        print(f"  {r['feature']:24s} users={r['users_with']:4d} pos={r['pos_with']:3d} "
              f"prec={r['precision']:.3f} rec={r['recall']:.3f} lift={r['lift']:.1f} p={r['p']:.2e}")
    print("top continuous by |AUC-0.5|:")
    for r in cont[:12]:
        print(f"  {r['feature']:24s} AUC={r['auc']:.3f}")
    print("union rules:")
    for k, v in union_stats.items():
        print(f"  {k}: users={v['users']} pos={v['pos_users']} prec={v['precision']:.3f} rec={v['recall']:.3f} p={v['p']:.2e}")


if __name__ == "__main__":
    main()
