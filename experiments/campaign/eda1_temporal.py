"""EDA_1 step 4: time / behavior features on train (+ unlabeled drift checks)."""

from __future__ import annotations

import numpy as np
import polars as pl

from .eda1_common import (
    SPLITS,
    auc_from_scores,
    hypergeom_p,
    load_events,
    train_labels,
    write_json,
)


def _rule_stats(df: pl.DataFrame, cond: pl.Expr, name: str, n_pos_total: int = 99) -> dict:
    sub = df.filter(cond)
    n = sub.height
    npos = int(sub["flag"].sum())
    return {
        "rule": name,
        "users": n,
        "pos_users": npos,
        "precision": npos / n if n else 0.0,
        "recall": npos / n_pos_total,
        "lift": (npos / n) / (n_pos_total / 2000) if n else 0.0,
        "p": hypergeom_p(npos, n),
    }


def main() -> None:
    labels = train_labels().sort("sample_id")
    ev = load_events("train").sort(["sample_id", "ts"])
    result: dict = {}

    # --- 1. hour-of-day / weekday presence (train) ---
    hours = {}
    hour_rows = []
    for h in range(24):
        sub = (
            ev.filter(pl.col("ts").dt.hour() == h)
            .select("sample_id")
            .unique()
            .collect()
            .join(labels, on="sample_id", how="left")
        )
        n = sub.height
        npos = int(sub["flag"].sum())
        hour_rows.append(
            {
                "hour": h,
                "users": n,
                "pos_users": npos,
                "pos_rate": npos / n if n else 0.0,
                "lift": (npos / n) / (99 / 2000) if n else 0.0,
                "p": hypergeom_p(npos, n),
            }
        )
    for lo, hi, label in [
        (0, 5, "00-05"),
        (6, 6, "06"),
        (7, 7, "07"),
        (21, 23, "21-23"),
        (18, 23, "18-23"),
    ]:
        sub = (
            ev.filter(pl.col("ts").dt.hour().is_between(lo, hi))
            .select("sample_id")
            .unique()
            .collect()
            .join(labels, on="sample_id", how="left")
        )
        n = sub.height
        npos = int(sub["flag"].sum())
        hours[label] = {
            "users": n,
            "pos_users": npos,
            "pos_rate": npos / n if n else 0.0,
            "lift": (npos / n) / (99 / 2000) if n else 0.0,
            "p": hypergeom_p(npos, n),
        }
    result["hour_presence"] = hours
    result["hour_rows"] = hour_rows

    # --- 2. per-user behavior features ---
    per_user = (
        ev.group_by("sample_id")
        .agg(
            pl.len().alias("n_events"),
            pl.col("ts").dt.date().n_unique().alias("n_days"),
            pl.col("ts").min().alias("ts_min"),
            pl.col("ts").max().alias("ts_max"),
            pl.col("ts").dt.hour().is_between(0, 5).sum().alias("n_night"),
            pl.col("ts").dt.hour().is_between(0, 5).mean().alias("f_night"),
            (pl.col("ts").dt.hour() >= 18).sum().alias("n_evening"),
            (pl.col("ts").dt.hour() >= 18).mean().alias("f_evening"),
            (pl.col("ts").dt.weekday() >= 6).sum().alias("n_weekend"),
            (pl.col("ts").dt.weekday() >= 6).mean().alias("f_weekend"),
            (pl.col("ts").dt.hour() * pl.lit(1)).mean().alias("mean_hour"),
        )
        .collect()
        .join(labels, on="sample_id", how="left")
    )
    per_user = per_user.with_columns(
        [
            (pl.col("n_events") / pl.col("n_days")).alias("events_per_day"),
            (pl.datetime(2010, 8, 31, 23, 59, 59) - pl.col("ts_max"))
            .dt.total_hours()
            .alias("hours_before_end"),
            ((pl.datetime(2010, 8, 31, 23, 59, 59) - pl.col("ts_max")).dt.total_days()).alias(
                "days_before_end"
            ),
            (pl.col("n_events") > 8000).alias("heavy"),
            (pl.col("ts_max") < pl.datetime(2010, 8, 15)).alias("early_stop"),
        ]
    )

    # sessions (30-min inactivity split)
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
            pl.col("n").max().alias("sess_n_max"),
            pl.col("dur").mean().alias("sess_dur_mean"),
            pl.col("dur").max().alias("sess_dur_max"),
        )
        .collect()
    )
    day = (
        ev.group_by(["sample_id", pl.col("ts").dt.date().alias("d")])
        .len()
        .collect()
        .group_by("sample_id")
        .agg(
            pl.col("len").mean().alias("day_n_mean"),
            pl.col("len").max().alias("day_n_max"),
            pl.col("len").std().alias("day_n_std"),
        )
    )
    gap_feat = (
        ev.with_columns(pl.col("ts").diff().dt.total_seconds().over("sample_id").alias("gap"))
        .filter(pl.col("gap").is_not_null())
        .group_by("sample_id")
        .agg(
            pl.col("gap").mean().alias("gap_mean"),
            pl.col("gap").median().alias("gap_median"),
            pl.col("gap").max().alias("gap_max"),
        )
        .collect()
    )
    per_user = per_user.join(sess, on="sample_id", how="left").join(day, on="sample_id", how="left").join(
        gap_feat, on="sample_id", how="left"
    )

    y = per_user["flag"].to_numpy()
    aucs = {}
    for c in [
        "n_events",
        "n_days",
        "events_per_day",
        "n_night",
        "f_night",
        "n_evening",
        "n_weekend",
        "f_weekend",
        "mean_hour",
        "days_before_end",
        "n_sessions",
        "sess_n_mean",
        "sess_n_max",
        "sess_dur_mean",
        "day_n_mean",
        "day_n_max",
        "day_n_std",
        "gap_mean",
        "gap_median",
        "gap_max",
    ]:
        s = per_user[c].fill_null(0).to_numpy().astype(float)
        aucs[c] = {
            "auc": auc_from_scores(y, s),
            "pos_median": float(np.median(s[y == 1])),
            "neg_median": float(np.median(s[y == 0])),
        }
    result["behavior_aucs"] = aucs

    # --- 3. rule/predicate stats ---
    rules = [
        _rule_stats(per_user, pl.col("n_night") > 0, "any event 00-05"),
        _rule_stats(per_user, pl.col("n_weekend") > 0, "any weekend event"),
        _rule_stats(per_user, pl.col("early_stop"), "last event before Aug-15"),
        _rule_stats(per_user, pl.col("early_stop") & pl.col("heavy"), "last event before Aug-15 AND n_events>8000"),
        _rule_stats(per_user, pl.col("n_events") > 8000, "n_events > 8000"),
        _rule_stats(per_user, pl.col("n_events") >= 25000, "n_events >= 25000"),
        _rule_stats(per_user, pl.col("n_evening") > 0, "any event 18-23"),
        _rule_stats(per_user, pl.col("n_weekend") > 0, "weekend"),
    ]
    result["basic_rules"] = rules

    # --- 4. job-hunt / dropbox temporal concentration (train only) ---
    focus = {}
    for name, cond in [
        ("jobhunt", pl.col("path").str.contains("WboUhagvat", literal=True)),
        ("dropbox", pl.col("host") == "dropbox.com"),
        ("gotomeeting", pl.col("host") == "gotomeeting.com"),
        ("logmein", pl.col("host") == "logmein.com"),
    ]:
        f = (
            ev.filter(cond)
            .group_by("sample_id")
            .agg(
                pl.len().alias("n"),
                pl.col("ts").min().alias("tmin"),
                pl.col("ts").max().alias("tmax"),
                pl.col("ts").dt.date().n_unique().alias("days"),
                (pl.col("ts") >= pl.datetime(2010, 7, 1)).sum().alias("n_last2m"),
                (pl.col("ts") >= pl.datetime(2010, 8, 1)).sum().alias("n_last1m"),
            )
            .collect()
            .join(labels, on="sample_id", how="left")
            .with_columns(
                [
                    ((pl.col("tmax") - pl.col("tmin")).dt.total_days()).alias("span_days"),
                    (pl.col("n_last2m") / pl.col("n")).alias("f_last2m"),
                    (pl.col("n_last1m") / pl.col("n")).alias("f_last1m"),
                    pl.col("tmin").dt.strftime("%Y-%m").alias("start_month"),
                ]
            )
        )
        yf = f["flag"].to_numpy()
        focus[name] = {
            "users": f.height,
            "pos_users": int(yf.sum()),
            "pos_rate": float(yf.mean()) if f.height else 0.0,
            "aucs": {
                c: auc_from_scores(yf, f[c].fill_null(0).to_numpy().astype(float))
                for c in ["n", "days", "span_days", "f_last2m", "f_last1m"]
            },
            "start_month_pos_rate": [
                {
                    "month": r["start_month"],
                    "users": r["len"],
                    "pos_users": r["pos"],
                    "pos_rate": r["pos"] / r["len"],
                }
                for r in f.group_by("start_month")
                .agg(pl.len().alias("len"), pl.col("flag").sum().alias("pos"))
                .sort("start_month")
                .to_dicts()
            ]
            if name == "jobhunt"
            else [],
        }
        if name == "jobhunt":
            focus[name]["rules"] = [
                _rule_stats(f, pl.col("start_month") >= "2010-07", "jobhunt starts Jul-Aug"),
                _rule_stats(f, pl.col("f_last2m") >= 0.7, "jobhunt last-2m share >= 0.7"),
                _rule_stats(f, pl.col("span_days") < 60, "jobhunt span < 60d"),
                _rule_stats(
                    f,
                    (pl.col("start_month") >= "2010-07") & (pl.col("span_days") < 120),
                    "jobhunt starts Jul-Aug & span<120d",
                ),
            ]
    result["focus_temporal"] = focus

    # --- 5. monthly pos-event share (sanity: no strong label drift within train) ---
    month = (
        ev.with_columns(pl.col("ts").dt.strftime("%Y-%m").alias("month"))
        .join(labels.lazy(), on="sample_id", how="left")
        .group_by("month")
        .agg(pl.len().alias("events"), pl.col("flag").mean().alias("pos_event_rate"))
        .sort("month")
        .collect()
    )
    result["train_monthly"] = month.to_dicts()

    # --- 6. per-split activity summary (unlabeled) ---
    split_activity = {}
    split_night = {}
    for s in SPLITS:
        lf = load_events(s, ["sample_id", "ts"])
        pu = (
            lf.group_by("sample_id")
            .agg(pl.len().alias("n"), pl.col("ts").dt.date().n_unique().alias("days"))
            .collect()
            .with_columns((pl.col("n") / pl.col("days")).alias("per_day"))
        )
        split_activity[s] = {
            "events_per_user_median": float(pu["n"].median()),
            "active_days_median": float(pu["days"].median()),
            "events_per_active_day_median": float(pu["per_day"].median()),
        }
        split_night[s] = {
            "users_with_event_00_05": int(
                lf.filter(pl.col("ts").dt.hour().is_between(0, 5))
                .select("sample_id")
                .unique()
                .collect()
                .height
            ),
            "users_with_event_06": int(
                lf.filter(pl.col("ts").dt.hour() == 6)
                .select("sample_id")
                .unique()
                .collect()
                .height
            ),
        }
    result["split_activity"] = split_activity
    result["split_night_unlabeled"] = split_night

    path = write_json("eda1_temporal.json", result)
    print(f"wrote {path}")
    print("hours 00-05:", hours["00-05"])
    print("hour 06:", hours["06"], "| 21-23:", hours["21-23"])
    for r in rules:
        print(f"{r['rule']:45s} users={r['users']:4d} pos={r['pos_users']:3d} prec={r['precision']:.3f} rec={r['recall']:.3f} p={r['p']:.2e}")
    print("top behavior AUCs:", sorted([(round(v["auc"], 3), k) for k, v in aucs.items()], reverse=True)[:8])
    print("jobhunt rules:", [(r["rule"], r["users"], r["pos_users"], round(r["precision"], 3)) for r in focus["jobhunt"]["rules"]])


if __name__ == "__main__":
    main()
