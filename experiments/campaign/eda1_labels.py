"""EDA_1 step 1: label structure, cross-window user overlap, split drift.

Train labels are used freely for EDA. Test/OOT labels are read *only* to verify
the already-reported cross-window label structure requested by the task
(``test/oot positives subset of train positives`` and persistence); they are
never joined to features or used for signal discovery.
"""

from __future__ import annotations

import polars as pl

from agentxgb.data import load_labels

from .eda1_common import SPLITS, hypergeom_p, load_events, write_json


def main() -> None:
    labels = {s: load_labels(s) for s in SPLITS}

    summary: dict = {"splits": {}}
    for s, lab in labels.items():
        summary["splits"][s] = {
            "rows": lab.height,
            "positives": int(lab["flag"].sum()),
            "pos_rate": round(float(lab["flag"].mean()), 4),
        }

    users = {s: set(labels[s]["sample_id"].to_list()) for s in SPLITS}
    positives = {
        s: set(labels[s].filter(pl.col("flag") == 1)["sample_id"].to_list()) for s in SPLITS
    }

    summary["user_overlap"] = {
        "train": len(users["train"]),
        "test": len(users["test"]),
        "oot": len(users["oot"]),
        "test_not_in_train": len(users["test"] - users["train"]),
        "oot_not_in_train": len(users["oot"] - users["train"]),
        "test_pos_not_in_train_pos": len(positives["test"] - positives["train"]),
        "oot_pos_not_in_train_pos": len(positives["oot"] - positives["train"]),
        "pos_train_test": len(positives["train"] & positives["test"]),
        "pos_train_oot": len(positives["train"] & positives["oot"]),
        "pos_test_oot": len(positives["test"] & positives["oot"]),
        "pos_all_three": len(positives["train"] & positives["test"] & positives["oot"]),
    }

    # How many of the three windows each user appears in (row presence).
    all_users = users["train"] | users["test"] | users["oot"]
    appear = []
    for u in all_users:
        appear.append(sum(u in users[s] for s in SPLITS))
    summary["windows_per_user"] = {
        str(k): appear.count(k) for k in (1, 2, 3)
    }

    # Presence pattern (which splits each user appears in) vs train label.
    # Uses only train flag; membership is unlabeled split structure.
    train_flag = dict(
        zip(labels["train"]["sample_id"].to_list(), labels["train"]["flag"].to_list())
    )
    pat_counts: dict[tuple[str, ...], list[int]] = {}
    for u in sorted(all_users):
        pat = tuple(s for s in SPLITS if u in users[s])
        pat_counts.setdefault(pat, [0, 0])
        pat_counts[pat][0] += 1
        pat_counts[pat][1] += int(train_flag.get(u, 0))
    summary["presence_pattern_label_rate"] = [
        {
            "pattern": "+".join(pat),
            "users": n,
            "positives": npos,
            "pos_rate": round(npos / n, 4),
            "lift": round((npos / n) / (99 / 2000), 2),
            "p": hypergeom_p(npos, n),
        }
        for pat, (n, npos) in sorted(pat_counts.items(), key=lambda kv: -kv[1][0])
    ]

    # Positive persistence across windows.
    pos_users = positives["train"] | positives["test"] | positives["oot"]
    pos_windows = [sum(u in positives[s] for s in SPLITS) for u in pos_users]
    summary["positive_persistence"] = {
        "n_unique_pos_users": len(pos_users),
        "windows_per_pos_user": {str(k): pos_windows.count(k) for k in (1, 2, 3)},
        "pct_train_pos_in_test": round(
            100 * len(positives["train"] & positives["test"]) / max(1, len(positives["train"])), 1
        ),
        "pct_train_pos_in_oot": round(
            100 * len(positives["train"] & positives["oot"]) / max(1, len(positives["train"])), 1
        ),
        "pct_test_pos_in_train": round(
            100 * len(positives["test"] & positives["train"]) / max(1, len(positives["test"])), 1
        ),
        "pct_oot_pos_in_train": round(
            100 * len(positives["oot"] & positives["train"]) / max(1, len(positives["oot"])), 1
        ),
    }

    # Unlabeled distribution drift (no flags involved).
    drift: dict = {}
    host_sets: dict[str, set[str]] = {}
    path_sets: dict[str, set[str]] = {}
    token_sets: dict[str, set[str]] = {}
    for s in SPLITS:
        lf = load_events(s, ["sample_id", "ts", "host", "path"])
        per_user = (
            lf.group_by("sample_id")
            .agg(
                pl.len().alias("n_events"),
                pl.col("ts").dt.date().n_unique().alias("n_days"),
                pl.col("ts").min().alias("ts_min"),
                pl.col("ts").max().alias("ts_max"),
            )
            .with_columns((pl.col("n_events") / pl.col("n_days")).alias("events_per_day"))
            .collect()
        )
        host_sets[s] = set(lf.select("host").unique().collect()["host"].to_list())
        path_sets[s] = set(lf.select("path").unique().collect()["path"].to_list())
        from .eda1_common import parse_path

        toks = set()
        for p in path_sets[s]:
            t = parse_path(p)["tok_dec"]
            if t:
                toks.add(t.lower())
        token_sets[s] = toks
        drift[s] = {
            "n_events": int(per_user["n_events"].sum()),
            "n_hosts": len(host_sets[s]),
            "n_paths": len(path_sets[s]),
            "n_tokens_decoded": len(token_sets[s]),
            "events_per_user_median": float(per_user["n_events"].median()),
            "events_per_user_mean": round(float(per_user["n_events"].mean()), 1),
            "active_days_per_user_median": float(per_user["n_days"].median()),
            "events_per_active_day_median": round(float(per_user["events_per_day"].median()), 1),
            "window_days": int(
                (per_user["ts_max"].max() - per_user["ts_min"].min()).days
            ),
            "ts_min": str(per_user["ts_min"].min()),
            "ts_max": str(per_user["ts_max"].max()),
        }

    summary["unlabeled_split_drift"] = drift
    summary["set_overlaps"] = {
        "hosts_test_not_train": sorted(host_sets["test"] - host_sets["train"]),
        "hosts_oot_not_train": sorted(host_sets["oot"] - host_sets["train"]),
        "hosts_oot_not_test": sorted(host_sets["oot"] - host_sets["test"]),
        "paths_test_not_train": len(path_sets["test"] - path_sets["train"]),
        "paths_oot_not_train": len(path_sets["oot"] - path_sets["train"]),
        "tokens_test_not_train": len(token_sets["test"] - token_sets["train"]),
        "tokens_oot_not_train": len(token_sets["oot"] - token_sets["train"]),
        "token_jaccard_train_test": round(
            len(token_sets["train"] & token_sets["test"])
            / max(1, len(token_sets["train"] | token_sets["test"])),
            4,
        ),
        "token_jaccard_train_oot": round(
            len(token_sets["train"] & token_sets["oot"])
            / max(1, len(token_sets["train"] | token_sets["oot"])),
            4,
        ),
    }

    path = write_json("eda1_labels.json", summary)
    print(f"wrote {path}")
    print(f"pos_overlap test_not_in_train_pos={summary['user_overlap']['test_pos_not_in_train_pos']} "
          f"oot_not_in_train_pos={summary['user_overlap']['oot_pos_not_in_train_pos']}")
    print(f"windows_per_user={summary['windows_per_user']} "
          f"pos_persistence={summary['positive_persistence']['windows_per_pos_user']}")
    for r in summary["presence_pattern_label_rate"]:
        print(f"presence {r['pattern']:16s} users={r['users']:4d} pos={r['positives']:2d} "
              f"rate={r['pos_rate']:.3f} lift={r['lift']:.1f} p={r['p']:.2e}")
    for s in SPLITS:
        d = drift[s]
        print(f"{s:5s}: events/user med={d['events_per_user_median']} "
              f"days med={d['active_days_per_user_median']} "
              f"ev/day med={d['events_per_active_day_median']} "
              f"window_days={d['window_days']}")
    print("oot new hosts:", summary["set_overlaps"]["hosts_oot_not_train"])


if __name__ == "__main__":
    main()
