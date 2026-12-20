"""EDA_1 step 2: path / ROT13 token semantics (train labels only for stats)."""

from __future__ import annotations

import codecs
import re
from collections import Counter, defaultdict

import numpy as np
import polars as pl
from scipy.stats import hypergeom

from .eda1_common import (
    SPLITS,
    hypergeom_p,
    load_events,
    load_path_table,
    load_user_paths,
    parse_path,
    split_token,
    train_labels,
    write_json,
)

N_TOTAL = 2000
N_POS = 99


def _token_user_table(split: str) -> pl.DataFrame:
    up = load_user_paths(split)
    pt = load_path_table(split).select(["host", "path", "tok_dec", "ext", "pattern"])
    out = up.join(pt, on=["host", "path"], how="left")
    out = out.filter(pl.col("tok_dec").is_not_null())
    return out.with_columns(pl.col("tok_dec").str.to_lowercase().alias("tok_l"))


def main() -> None:
    result: dict = {}
    labels = train_labels()

    # --- 1. structural parsing across splits (unlabeled) ---
    structure = {}
    special_tokens = {}
    special_dirs = {}
    for s in SPLITS:
        pt = load_path_table(s)
        structure[s] = {
            "unique_paths": pt.height,
            "patterns": {
                r["pattern"]: r["len"]
                for r in pt.group_by("pattern").len().sort("len", descending=True).to_dicts()
            },
            "ext": {
                str(r["ext"]): r["len"]
                for r in pt.filter(pl.col("ext").is_not_null())
                .group_by("ext")
                .len()
                .sort("len", descending=True)
                .to_dicts()
            },
            "tokens_with_upper_or_underscore": int(
                pt.filter(pl.col("tok_raw").is_not_null())
                .filter(pl.col("tok_raw").str.contains(r"[A-Z_]"))
                .height
            ),
        }
        pt_bad = pt.filter(pl.col("tok_raw").is_not_null()).filter(
            pl.col("tok_raw").str.contains(r"[A-Z_]")
        )
        special_tokens[s] = [
            {"host": r["host"], "tok_raw": r["tok_raw"], "tok_dec": r["tok_dec"]}
            for r in pt_bad.select(["host", "tok_raw", "tok_dec"]).unique().to_dicts()
        ]

        # Plaintext special directories / path fragments (no labels).
        dir_patterns = [
            "hotjobs",
            "/jobs/",
            "free-keylogger",
            "SpectorPro_Windows",
            "computer-monitoring",
            "/keylogger/",
            "/wetest/",
            "/products/",
            "Julian_Assange",
        ]
        lf = load_events(s)
        dir_stats = {}
        for d in dir_patterns:
            sub = lf.filter(pl.col("path").str.contains(d, literal=True))
            dir_stats[d] = {
                "users": int(sub.select("sample_id").unique().collect().height),
                "events": int(sub.select(pl.len()).collect().item()),
            }
        special_dirs[s] = dir_stats

    result["path_structure"] = structure
    result["special_tokens"] = special_tokens
    result["special_dirs"] = special_dirs

    # --- 2. train token enrichment ---
    tu = _token_user_table("train")
    pos = set(labels.filter(pl.col("flag") == 1)["sample_id"].to_list())
    tu = tu.join(labels, on="sample_id", how="left")
    tok = (
        tu.group_by("tok_l")
        .agg(
            pl.len().alias("user_paths"),
            pl.col("sample_id").n_unique().alias("n_users"),
            pl.col("sample_id").filter(pl.col("flag") == 1).n_unique().alias("n_pos"),
        )
        .with_columns((pl.col("n_pos") / pl.col("n_users")).alias("pos_rate"))
        .with_columns((pl.col("pos_rate") / (N_POS / N_TOTAL)).alias("lift"))
    )
    tok = tok.with_columns(
        pl.struct(["n_users", "n_pos"])
        .map_elements(
            lambda r: hypergeom_p(int(r["n_pos"]), int(r["n_users"])), return_dtype=pl.Float64
        )
        .alias("p")
    )
    result["token_stats"] = {
        "n_unique_tokens": tok.height,
        "top_enriched_n_users_ge_2": tok.filter(pl.col("n_users") >= 2)
        .sort("p")
        .head(30)
        .select(["tok_l", "n_users", "n_pos", "pos_rate", "lift", "p"])
        .to_dicts(),
        "pure_pos_n_users_ge_2": tok.filter(
            (pl.col("n_users") >= 2) & (pl.col("pos_rate") == 1.0)
        )
        .sort("n_users", descending=True)
        .select(["tok_l", "n_users", "n_pos", "pos_rate", "p"])
        .to_dicts(),
    }

    # Keyword-containing decoded tokens (illustrates table-wide topic words).
    kws = [
        "job",
        "keylog",
        "wikileak",
        "resume",
        "dropbox",
        "career",
        "recruit",
        "unemploy",
        "hack",
        "security",
        "email",
        "cloud",
        "backup",
        "network",
        "virtualmachine",
        "internettax",
        "linux",
        "automotive",
    ]
    kw_stats = {}
    for kw in kws:
        sub = tok.filter(pl.col("tok_l").str.contains(kw, literal=True))
        kw_stats[kw] = {
            "n_tokens": sub.height,
            "users": int(tu.filter(pl.col("tok_l").str.contains(kw, literal=True))["sample_id"].n_unique())
            if sub.height
            else 0,
            "best_by_p": sub.sort("p").head(3).select(["tok_l", "n_users", "n_pos", "pos_rate", "p"]).to_dicts()
            if sub.height
            else [],
        }
    result["keyword_token_stats"] = kw_stats

    # --- 3. token <-> host multiplicity (across split) ---
    mult = {}
    for s in SPLITS:
        pt = load_path_table(s).filter(pl.col("tok_dec").is_not_null())
        g = pt.with_columns(pl.col("tok_dec").str.to_lowercase().alias("tok_l")).group_by("tok_l").agg(
            pl.col("host").n_unique().alias("n_hosts"), pl.col("host").unique().alias("hosts")
        )
        dist = {
            str(r["n_hosts"]): r["len"]
            for r in g.group_by("n_hosts").len().sort("n_hosts").to_dicts()
        }
        multi = g.filter(pl.col("n_hosts") >= 4).sort("n_hosts", descending=True)
        mult[s] = {
            "host_multiplicity": dist,
            "tokens_on_ge4_hosts": [
                {"tok": r["tok_l"], "n_hosts": r["n_hosts"], "hosts": r["hosts"][:8]}
                for r in multi.to_dicts()
            ][:20],
            "jobhunting_hosts": sorted(
                g.filter(pl.col("tok_l") == "jobhunting")["hosts"].to_list()[0]
            )
            if g.filter(pl.col("tok_l") == "jobhunting").height
            else [],
        }
    result["token_host_multiplicity"] = mult

    # --- 4. ext / pattern pos rates (train) ---
    train_pat = (
        tu.select(["sample_id", "ext", "pattern", "flag"])
        .group_by(["ext"])
        .agg(pl.len().alias("rows"), pl.col("sample_id").n_unique().alias("users"), pl.col("flag").mean().alias("pos_rate"))
        .sort("rows", descending=True)
        .to_dicts()
    )
    train_pattern = (
        tu.select(["sample_id", "pattern", "flag"])
        .group_by("pattern")
        .agg(pl.len().alias("rows"), pl.col("sample_id").n_unique().alias("users"), pl.col("flag").mean().alias("pos_rate"))
        .sort("rows", descending=True)
        .to_dicts()
    )
    result["train_ext_stats"] = train_pat
    result["train_pattern_stats"] = train_pattern

    # --- 5. decoded-word components + substring scan ---
    uniq_tokens = sorted(set(tu["tok_l"].to_list()))
    comp_tokens: dict[str, set[str]] = defaultdict(set)
    for t in uniq_tokens:
        for c in set(split_token(t)):
            if len(c) >= 3:
                comp_tokens[c].add(t)
    tok_users: dict[str, set[str]] = defaultdict(set)
    for sid, t in zip(tu["sample_id"].to_list(), tu["tok_l"].to_list()):
        tok_users[t].add(sid)
    comp_stats = []
    for c, ts in comp_tokens.items():
        us: set[str] = set()
        for t in ts:
            us |= tok_users[t]
        nu = len(us)
        if nu < 20:
            continue
        npos = len(us & pos)
        comp_stats.append(
            {
                "component": c,
                "n_tokens": len(ts),
                "n_users": nu,
                "n_pos": npos,
                "pos_rate": npos / nu,
                "lift": (npos / nu) / (N_POS / N_TOTAL),
                "p": hypergeom_p(npos, nu),
            }
        )
    comp_stats.sort(key=lambda r: r["p"])
    result["component_stats"] = {
        "n_components": len(comp_tokens),
        "top_enriched": comp_stats[:30],
        "top_depleted": comp_stats[-15:],
    }

    # Substring scan (splitting ambiguity resistant): substrings in >=8 tokens.
    all_users = labels["sample_id"].to_list()
    uidx = {u: i for i, u in enumerate(all_users)}
    y_mask = sum(1 << uidx[u] for u in pos)
    tok_mask = {
        t: sum(1 << uidx[u] for u in users) for t, users in tok_users.items()
    }
    sub_tokens: dict[str, set[str]] = defaultdict(set)
    for t in tok_users:
        L = len(t)
        for i in range(L):
            for j in range(i + 4, min(L, i + 31) + 1):
                sub_tokens[t[i:j]].add(t)
    cand = [(s, ts) for s, ts in sub_tokens.items() if len(ts) >= 8]
    sub_rows = []
    for s, ts in cand:
        m = 0
        for t in ts:
            m |= tok_mask[t]
        nu = m.bit_count()
        if nu < 20 or nu > 1900:
            continue
        npos = (m & y_mask).bit_count()
        sub_rows.append(
            {
                "substring": s,
                "n_tokens": len(ts),
                "n_users": nu,
                "n_pos": npos,
                "pos_rate": npos / nu,
                "lift": (npos / nu) / (N_POS / N_TOTAL),
                "p": hypergeom_p(npos, nu),
            }
        )
    sub_rows.sort(key=lambda r: r["p"])
    result["substring_scan"] = {
        "n_candidate_substrings": len(cand),
        "bonferroni_alpha": 0.05 / max(1, len(cand)),
        "n_significant_after_bonferroni": sum(1 for r in sub_rows if r["p"] < 0.05 / max(1, len(cand))),
        "top20": sub_rows[:20],
    }

    # --- 6. special tokens user counts, all splits (unlabeled) ---
    special_usage = {}
    for s in SPLITS:
        lf = load_events(s)
        usage = {}
        for name, pat in [
            ("jobhunting", "WboUhagvat"),
            ("keylogger", "NNXrlybttre"),
            ("wikileaks_story", "Gur_Erny"),
        ]:
            sub = lf.filter(pl.col("path").str.contains(pat, literal=True))
            usage[name] = {
                "events": int(sub.select(pl.len()).collect().item()),
                "users": int(sub.select("sample_id").unique().collect().height),
                "hosts": int(sub.select("host").unique().collect().height),
            }
        special_usage[s] = usage
    result["special_token_usage"] = special_usage

    # --- 7. encoding checks: baseline filler tokens are lowercase alpha(/+-); no base64 ---
    charset = Counter()
    digit_tokens = 0
    for t in uniq_tokens:
        charset.update(t)
        if any(c.isdigit() for c in t):
            digit_tokens += 1
    result["encoding_checks"] = {
        "charset": "".join(sorted(charset)),
        "tokens_with_digits": digit_tokens,
        "base64_only_charset": bool(set(charset) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")),
        "note": "all filler tokens are lowercase alpha (plus c++/on-line); only 3 special token families carry upper/underscore",
    }

    path = write_json("eda1_paths.json", result)
    print(f"wrote {path}")
    print("special tokens (train):", [x["tok_dec"] for x in special_tokens["train"]][:5])
    print("special usage train:", special_usage["train"])
    print("substring candidates:", len(cand), "significant after Bonferroni:",
          result["substring_scan"]["n_significant_after_bonferroni"])
    print("top components:", [(r["component"], r["n_users"], r["n_pos"], round(r["p"], 5)) for r in comp_stats[:6]])


if __name__ == "__main__":
    main()
