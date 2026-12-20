"""Dataset authenticity / generator-trace check for CERT_R52 (Round 2 follow-up).

No oot flag is read. Train labels are used for enrichment; test/oot parquet are
read only for ``sample_id`` (presence pattern), never ``flag``.
"""

from __future__ import annotations

import collections
import datetime as dt
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from agentxgb.data import CACHE_DIR
from experiments.campaign.eda1_common import (
    SPLITS,
    hypergeom_p,
    load_events,
    load_labels,
    load_path_table,
    load_user_paths,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path("/Users/hizkai/orca/agent-xgb/CERT_R52")
OUT = ROOT / "results" / "campaign" / "auth_check.json"

WS = dt.datetime(2010, 1, 1)
WE = dt.datetime(2010, 8, 31, 23, 59, 59)


def _j(x):
    if isinstance(x, dict):
        return {str(k): _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def _q(x, qs=(0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)):
    return [float(v) for v in np.quantile(np.asarray(x), qs)]


def main() -> None:
    t0 = time.time()
    out: dict = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "data_dir": str(DATA_DIR),
        "no_oot_flag_read": True,
    }

    # ---------------------------------------------------------------
    # 1. file metadata + raw URL shape (first batches only)
    # ---------------------------------------------------------------
    files = {}
    for s in SPLITS:
        p = DATA_DIR / f"{s}_df.parquet"
        pf = pq.ParquetFile(p)
        files[s] = {
            "bytes": p.stat().st_size,
            "rows": pf.metadata.num_rows,
            "row_groups": pf.metadata.num_row_groups,
            "created_by": pf.metadata.created_by,
            "columns": [f.name for f in pf.schema_arrow],
        }
    out["parquet_files"] = files

    pf = pq.ParquetFile(DATA_DIR / "train_df.parquet")
    raw_urls = []
    raw_rows = 0
    for i, b in enumerate(pf.iter_batches(batch_size=20, columns=["urls"])):
        if i >= 10:
            break
        raw_rows += b.num_rows
        for row in b.column("urls").to_pylist():
            raw_urls.extend(row.split("~"))
    std_re = re.compile(r"^http://[^/]+/[^/]+/[^/]+/[A-Za-z]+[0-9]+\.[a-z]+$")
    out["raw_url_sample"] = {
        "rows_sampled": raw_rows,
        "urls_sampled": len(raw_urls),
        "http_share": float(np.mean([u.startswith("http://") for u in raw_urls])),
        "https_share": float(np.mean([u.startswith("https://") for u in raw_urls])),
        "query_share": float(np.mean(["?" in u for u in raw_urls])),
        "fragment_share": float(np.mean(["#" in u for u in raw_urls])),
        "standard_template_share": float(np.mean([bool(std_re.match(u)) for u in raw_urls])),
        "example": raw_urls[:3],
    }

    # ---------------------------------------------------------------
    # 2. path/template/host statistics from cached events (train)
    # ---------------------------------------------------------------
    pt = load_path_table("train")
    titles = pt.filter(pl.col("title").is_not_null())
    tok = pt.filter(pl.col("tok_dec").is_not_null())
    host_mult = (
        tok.with_columns(pl.col("tok_dec").str.to_lowercase().alias("t"))
        .group_by("t")
        .agg(pl.col("host").n_unique().alias("n_hosts"))
    )
    special_rows = (
        pt.filter(pl.col("tok_raw").is_not_null() & pl.col("tok_raw").str.contains(r"[A-Z_]"))
        .select(["tok_raw", "tok_dec", "host"])
        .unique()
        .to_dicts()
    )
    out["path_templates"] = {
        "unique_paths": pt.height,
        "unique_hosts": pt["host"].n_unique(),
        "unique_titles": pt["title"].n_unique(),
        "unique_mids": pt["mid"].n_unique(),
        "unique_decoded_tokens": pt["tok_dec"].n_unique(),
        "pattern_counts": {
            r["pattern"]: r["len"] for r in pt.group_by("pattern").len().to_dicts()
        },
        "ext_counts": {
            r["ext"]: r["len"]
            for r in pt.filter(pl.col("ext").is_not_null()).group_by("ext").len().to_dicts()
        },
        "special_token_families": sorted(
            {(r["tok_raw"], r["tok_dec"]) for r in special_rows}
        ),
        "special_token_hosts": sorted(
            {(r["tok_raw"], r["tok_dec"], r["host"]) for r in special_rows}
        ),
        "n_special_token_paths": int(
            pt.filter(pl.col("tok_raw").str.contains(r"[A-Z_]")).height
        ),
        "tokens_on_one_host": int((host_mult["n_hosts"] == 1).sum()),
        "tokens_on_ge4_hosts": host_mult.filter(pl.col("n_hosts") >= 4)
        .sort("n_hosts", descending=True)
        .head(5)
        .to_dicts(),
        "titles_across_hosts": titles.group_by("title")
        .agg(pl.col("host").n_unique().alias("n_hosts"))
        .sort("n_hosts", descending=True)
        .head(5)
        .to_dicts(),
        "titles_per_host_mean": float(
            pt.group_by("host").agg(pl.col("title").n_unique().alias("n")).select(pl.col("n").mean()).item()
        ),
    }

    # ---------------------------------------------------------------
    # 3. user/path pool sharing and sequence reuse
    # ---------------------------------------------------------------
    up = load_user_paths("train")
    users = sorted(up["sample_id"].unique().to_list())
    psets = {u: set() for u in users}
    for u, p in zip(up["sample_id"].to_list(), up["path"].to_list()):
        psets[u].add(p)
    rng = random.Random(0)
    overlaps = []
    jaccards = []
    for _ in range(1500):
        a, b = rng.sample(users, 2)
        inter = len(psets[a] & psets[b])
        uni = len(psets[a] | psets[b])
        overlaps.append(inter)
        jaccards.append(inter / uni)
    pc = up.group_by("path").agg(pl.col("sample_id").n_unique().alias("n_users"))
    ev = load_events("train")
    sample_users = users[:120]
    sub = (
        ev.filter(pl.col("sample_id").is_in(sample_users))
        .select(["sample_id", "ts", "path"])
        .collect()
        .sort(["sample_id", "ts"])
    )
    ngram_maps = {10: collections.defaultdict(set), 20: collections.defaultdict(set)}
    for sid, g in sub.group_by("sample_id", maintain_order=True):
        arr = g["path"].to_list()
        for k in (10, 20):
            for i in range(0, max(0, len(arr) - k + 1), 100):
                ngram_maps[k][tuple(arr[i : i + k])].add(sid)
    out["pool_and_sequence"] = {
        "random_pair_path_overlap_mean": float(np.mean(overlaps)),
        "random_pair_path_overlap_median": float(np.median(overlaps)),
        "random_pair_jaccard_mean": float(np.mean(jaccards)),
        "users_per_path_quantiles": _q(pc["n_users"].to_numpy()),
        "ngram_sample_users": len(sample_users),
        "ngram_10_total": len(ngram_maps[10]),
        "ngram_10_shared_across_users": sum(1 for v in ngram_maps[10].values() if len(v) >= 2),
        "ngram_20_total": len(ngram_maps[20]),
        "ngram_20_shared_across_users": sum(1 for v in ngram_maps[20].values() if len(v) >= 2),
    }

    # ---------------------------------------------------------------
    # 4. time / volume generator traces
    # ---------------------------------------------------------------
    uev = (
        ev.group_by("sample_id")
        .agg(
            pl.len().alias("n_events"),
            pl.col("ts").dt.date().n_unique().alias("n_days"),
            pl.col("ts").dt.hour().is_between(0, 5).sum().alias("n_night"),
            pl.col("ts").dt.weekday().ge(6).mean().alias("f_weekend"),
            pl.col("ts").min().alias("tmin"),
            pl.col("ts").max().alias("tmax"),
        )
        .collect()
    )
    uev = uev.with_columns((pl.col("n_events") / pl.col("n_days")).alias("ev_per_day"))
    ud = (
        ev.group_by(["sample_id", pl.col("ts").dt.date().alias("day")])
        .len()
        .collect()
    )
    day_vals = ud["len"].to_numpy()
    day_counts = collections.Counter(day_vals.tolist())
    event_counts = collections.Counter(uev["n_events"].to_list())
    # global hour distribution from cached events (sample via group_by)
    hour = ev.group_by(pl.col("ts").dt.hour().alias("h")).len().collect().sort("h")
    out["time_volume_traces"] = {
        "user_events_quantiles": _q(uev["n_events"].to_numpy()),
        "user_days_quantiles": _q(uev["n_days"].to_numpy()),
        "events_per_active_day_quantiles": _q(uev["ev_per_day"].to_numpy()),
        "share_user_days_n_equals_95": float(np.mean(day_vals == 95)),
        "share_user_days_n_multiple_of_5": float(np.mean(day_vals % 5 == 0)),
        "top_user_day_counts": [{"n": int(v), "days": int(c)} for v, c in day_counts.most_common(12)],
        "top_user_total_event_counts": [
            {"n": int(v), "users": int(c)} for v, c in event_counts.most_common(12)
        ],
        "weekend_event_share_overall": float(
            (uev["n_events"] * uev["f_weekend"]).sum() / uev["n_events"].sum()
        ),
        "users_with_night_event": int((uev["n_night"] > 0).sum()),
        "night_event_count": int(uev["n_night"].sum()),
        "hour_counts": hour.to_dicts(),
    }

    # ---------------------------------------------------------------
    # 5. label / presence structure (train label only; membership no flags)
    # ---------------------------------------------------------------
    lab = load_labels("train").sort("sample_id")
    pos = set(lab.filter(pl.col("flag") == 1)["sample_id"].to_list())
    y = lab["flag"].to_numpy()

    ids_by_split = {}
    for s in SPLITS:
        if s == "train":
            ids_by_split[s] = set(users)
        else:
            # ONLY sample_id column; never read test/oot flag.
            ids_by_split[s] = set(
                pq.read_table(DATA_DIR / f"{s}_df.parquet", columns=["sample_id"])
                .column("sample_id")
                .to_pylist()
            )
    pat_stats = {}
    for label, pred in [
        ("train_only", lambda u: u in ids_by_split["train"] and u not in ids_by_split["test"] and u not in ids_by_split["oot"]),
        ("train+test_only", lambda u: u in ids_by_split["train"] and u in ids_by_split["test"] and u not in ids_by_split["oot"]),
        ("all_three", lambda u: u in ids_by_split["train"] and u in ids_by_split["test"] and u in ids_by_split["oot"]),
    ]:
        us = [u for u in users if pred(u)]
        npos = len(set(us) & pos)
        pat_stats[label] = {
            "users": len(us),
            "positives": npos,
            "pos_rate": npos / len(us) if us else 0.0,
            "lift": (npos / len(us)) / (99 / 2000) if us else 0.0,
            "p": hypergeom_p(npos, len(us)),
        }
    out["presence_pattern_train_label"] = pat_stats
    out["label_structure_note"] = (
        "Train labels only in this script; positive nesting oot(76) subset test(86) subset train(99), "
        "1->0/0->1=0 persistence are documented in EDA_1 / PROTOCOL_V2 (C1 audit)."
    )

    # ---------------------------------------------------------------
    # 6. semantic / behavioral clue coverage (train)
    # ---------------------------------------------------------------
    flags = (
        ev.group_by("sample_id")
        .agg(
            pl.len().alias("n_events"),
            pl.col("ts").max().alias("ts_max"),
            pl.col("ts").min().alias("ts_min"),
            pl.col("ts").dt.date().n_unique().alias("n_days"),
            pl.col("ts").dt.hour().is_between(0, 5).any().alias("night"),
            (pl.col("host") == "wikileaks.org").any().alias("wiki_host"),
            pl.col("path").str.contains("Gur_Erny_Fgbel_Nobhg_QGNN", literal=True).any().alias("wiki_path"),
            pl.col("path").str.contains("NNXrlybttre", literal=True).any().alias("keylog_token"),
            (
                pl.col("host").str.contains("softactivity")
                | pl.col("host").str.contains("relytec")
                | pl.col("host").str.contains("refog")
                | pl.col("host").str.contains("spectorsoft")
            ).any().alias("keylog_host"),
            pl.col("path").str.contains("WboUhagvat", literal=True).any().alias("jobhunt"),
            (pl.col("host") == "gotomeeting.com").sum().alias("n_gotomeeting"),
            (pl.col("host") == "logmein.com").sum().alias("n_logmein"),
            (pl.col("host") == "dropbox.com").any().alias("dropbox"),
            pl.col("host").is_in(
                ["lockheedmartin.com", "northropgrumman.com", "raytheon.com", "boeing.com", "harris.com", "hp.com"]
            ).any().alias("employer"),
        )
        .collect()
        .join(lab, on="sample_id", how="left")
    )
    # jobhunt late = first JobHunting event in Jul/Aug (EDA_1 definition)
    jh = (
        ev.filter(pl.col("path").str.contains("WboUhagvat", literal=True))
        .group_by("sample_id")
        .agg(pl.col("ts").min().alias("jh_first"))
        .collect()
        .with_columns(pl.col("jh_first").dt.month().alias("jh_start_month"))
    )
    flags = flags.join(jh.select(["sample_id", "jh_start_month"]), on="sample_id", how="left")
    flags = flags.with_columns(
        [
            (pl.col("wiki_host") | pl.col("wiki_path")).alias("wiki"),
            (pl.col("keylog_token") | pl.col("keylog_host")).alias("keylog"),
            ((pl.col("n_gotomeeting") >= 100) | (pl.col("n_logmein") >= 20)).alias("remote_high"),
            ((pl.col("ts_max") < pl.datetime(2010, 8, 15)) & (pl.col("n_events") > 8000)).alias(
                "early_stop_heavy"
            ),
            ((pl.col("jobhunt")) & (pl.col("jh_start_month") >= 7)).alias("jobhunt_late"),
        ]
    ).sort("sample_id")

    def _stat(name: str, expr: pl.Expr) -> dict:
        sub = flags.filter(expr)
        n = sub.height
        npos = int(sub["flag"].sum())
        return {
            "clue": name,
            "users": n,
            "positives": npos,
            "precision": npos / n if n else 0.0,
            "recall": npos / 99,
            "lift": (npos / n) / (99 / 2000) if n else 0.0,
            "p": hypergeom_p(npos, n),
        }

    clues = [
        _stat("night_00_05", pl.col("night")),
        _stat("wikileaks_special", pl.col("wiki")),
        _stat("keylogger_special", pl.col("keylog")),
        _stat("jobhunt_any", pl.col("jobhunt")),
        _stat("jobhunt_late_JulAug", pl.col("jobhunt_late")),
        _stat("remote_high_gm100_lm20", pl.col("remote_high")),
        _stat("early_stop_heavy", pl.col("early_stop_heavy")),
        _stat("employer_any", pl.col("employer")),
        _stat("dropbox_any", pl.col("dropbox")),
    ]
    union6 = (
        pl.col("night")
        | pl.col("wiki")
        | pl.col("keylog")
        | pl.col("early_stop_heavy")
        | pl.col("remote_high")
        | pl.col("jobhunt_late")
    )
    broad_sem = pl.col("wiki") | pl.col("keylog") | pl.col("jobhunt") | pl.col("remote_high")
    clues.append(_stat("union_eda6", union6))
    clues.append(_stat("broad_semantic_union", broad_sem))
    out["clue_stats"] = clues
    out["clue_union_detail"] = {
        "union_eda6_users": int(flags.filter(union6).height),
        "union_eda6_pos": int(flags.filter(union6)["flag"].sum()),
        "broad_semantic_users": int(flags.filter(broad_sem).height),
        "broad_semantic_pos": int(flags.filter(broad_sem)["flag"].sum()),
        "broad_semantic_recall": float(flags.filter(broad_sem)["flag"].sum() / 99),
        "uncovered_positives": int(flags.filter((pl.col("flag") == 1) & ~broad_sem).height),
    }
    unc = flags.filter((pl.col("flag") == 1) & ~broad_sem)
    neg_ids = set(flags.filter(pl.col("flag") == 0)["sample_id"].to_list())
    unc_ids = set(unc["sample_id"].to_list())
    out["uncovered_positives_profile"] = {
        "n": unc.height,
        "dropbox_any": int(unc.filter(pl.col("dropbox")).height),
        "dropbox_rate_uncovered_pos": float(unc["dropbox"].mean()),
        "dropbox_rate_negatives": float(flags.filter(pl.col("flag") == 0)["dropbox"].mean()),
        "employer_any": int(unc.filter(pl.col("employer")).height),
        "night_any": int(unc.filter(pl.col("night")).height),
        "keylog_any": int(unc.filter(pl.col("keylog")).height),
        "wiki_any": int(unc.filter(pl.col("wiki")).height),
    }
    uh = ev.select(["sample_id", "host"]).unique().collect()
    hg = (
        uh.with_columns(
            pl.col("sample_id").is_in(unc_ids).alias("up"),
            pl.col("sample_id").is_in(neg_ids).alias("neg"),
        )
        .group_by("host")
        .agg(
            pl.col("up").sum().alias("uncovered_pos_users"),
            pl.col("neg").sum().alias("neg_users"),
            pl.len().alias("users"),
        )
        .with_columns((pl.col("uncovered_pos_users") / pl.col("users")).alias("precision"))
        .filter(pl.col("uncovered_pos_users") >= 2)
        .sort("precision", descending=True)
    )
    out["uncovered_positives_profile"]["top_hosts_by_precision_n_ge_2"] = hg.head(8).to_dicts()
    out["uncovered_positives_profile"]["host_precision_max"] = float(hg["precision"].max()) if hg.height else None
    semantic_groups = {
        "dropbox": ["dropbox.com"],
        "email": ["inbox.com", "mailchimp.com", "constantcontact.com", "me.com", "yahoo.com", "aol.com"],
        "fileshare": ["mediafire.com", "megaupload.com", "4shared.com", "fileserve.com", "filesonic.com", "yousendit.com", "ilivid.com", "filestube.com", "amazonaws.com"],
        "remote_any": ["logmein.com", "gotomeeting.com", "citrixonline.com"],
    }
    group_rates = {}
    for gname, hosts in semantic_groups.items():
        ids = set(
            ev.filter(pl.col("host").is_in(hosts))
            .select("sample_id")
            .unique()
            .collect()["sample_id"]
            .to_list()
        )
        group_rates[gname] = {
            "uncovered_pos_rate": len(ids & unc_ids) / len(unc_ids),
            "negatives_rate": len(ids & neg_ids) / len(neg_ids),
            "uncovered_pos_users": len(ids & unc_ids),
            "neg_users": len(ids & neg_ids),
        }
    out["uncovered_positives_profile"]["group_rates"] = group_rates

    # ---------------------------------------------------------------
    # 7. placebo: permute train labels, compare clue enrichments
    # ---------------------------------------------------------------
    B = 2000
    rng_np = np.random.default_rng(20261220)
    y_by_user = dict(zip(lab["sample_id"].to_list(), y.tolist()))
    user_arr = flags["sample_id"].to_list()
    yv = np.array([y_by_user[u] for u in user_arr], dtype=np.int8)
    perms = np.array([rng_np.permutation(yv) for _ in range(B)], dtype=np.int8)
    # user-level indicator masks (need boolean arrays aligned to flags order)
    flag_to_mask = {
        "night_00_05": flags["night"].to_numpy(),
        "wikileaks_special": flags["wiki"].to_numpy(),
        "keylogger_special": flags["keylog"].to_numpy(),
        "jobhunt_late_JulAug": flags["jobhunt_late"].to_numpy(),
        "remote_high_gm100_lm20": flags["remote_high"].to_numpy(),
        "early_stop_heavy": flags["early_stop_heavy"].to_numpy(),
        "union_eda6": flags.select(union6).to_series().to_numpy(),
        "broad_semantic_union": flags.select(broad_sem).to_series().to_numpy(),
        "dropbox_any (noise control)": flags["dropbox"].to_numpy(),
    }
    placebo = {}
    for name, mask in flag_to_mask.items():
        obs = int(yv[mask].sum())
        null_a = perms[:, mask].sum(axis=1)
        placebo[name] = {
            "users": int(mask.sum()),
            "observed_positives": obs,
            "null_mean": float(null_a.mean()),
            "null_p95": float(np.quantile(null_a, 0.95)),
            "null_max": int(null_a.max()),
            "empirical_p_ge_obs": float((1 + (null_a >= obs).sum()) / (B + 1)),
            "B": B,
        }
    out["placebo_label_permutation"] = placebo

    # filler/noise control by label permutation: token `automotivetravel` users
    auto_tokens = (
        load_path_table("train")
        .filter(pl.col("tok_dec").str.contains("automotivetravel", literal=True))
        .select("path")
    )
    auto_users = set(
        up.filter(pl.col("path").is_in(auto_tokens["path"].to_list()))["sample_id"].unique().to_list()
    )
    auto_mask = np.array([u in auto_users for u in user_arr])
    obs_auto = int(yv[auto_mask].sum())
    null_auto = perms[:, auto_mask].sum(axis=1)
    out["placebo_label_permutation"]["automotivetravel (weak filler)"] = {
        "users": int(auto_mask.sum()),
        "observed_positives": obs_auto,
        "null_mean": float(null_auto.mean()),
        "null_p95": float(np.quantile(null_auto, 0.95)),
        "empirical_p_ge_obs": float((1 + (null_auto >= obs_auto).sum()) / (B + 1)),
        "B": B,
    }

    out["runtime_s"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_j(out), indent=2, ensure_ascii=False))
    print(f"wrote {OUT} ({out['runtime_s']}s)")
    print("raw template:", out["raw_url_sample"]["standard_template_share"],
          "http:", out["raw_url_sample"]["http_share"],
          "query:", out["raw_url_sample"]["query_share"])
    print("user totals top:", out["time_volume_traces"]["top_user_total_event_counts"][:5])
    print("day counts top:", out["time_volume_traces"]["top_user_day_counts"][:5])
    print("presence:", out["presence_pattern_train_label"])
    print("clues:", [(c["clue"], c["users"], c["positives"], round(c["p"], 6)) for c in clues])
    print("uncovered positives:", out["uncovered_positives_profile"]["n"],
          "dropbox:", out["uncovered_positives_profile"]["dropbox_rate_uncovered_pos"])
    print("placebo:", {k: (v["observed_positives"], round(v["empirical_p_ge_obs"], 4)) for k, v in placebo.items()})


if __name__ == "__main__":
    main()
