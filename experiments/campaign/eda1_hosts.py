"""EDA_1 step 3: host-level label association and special-host groups (train)."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import hypergeom

from .eda1_common import (
    SPLITS,
    auc_from_scores,
    hypergeom_p,
    load_events,
    train_labels,
    write_json,
)

N_TOTAL = 2000
N_POS = 99
BASE = N_POS / N_TOTAL


def main() -> None:
    labels = train_labels()
    ev = load_events("train")
    uh = ev.select(["sample_id", "host"]).unique().collect()

    # --- 1. per-host presence stats ---
    hs = (
        uh.join(labels, on="sample_id", how="left")
        .group_by("host")
        .agg(
            pl.len().alias("n_users"),
            pl.col("flag").sum().alias("n_pos"),
            pl.col("flag").mean().alias("pos_rate"),
        )
        .with_columns((pl.col("pos_rate") / BASE).alias("lift"))
        .sort("pos_rate", descending=True)
    )
    hs = hs.with_columns(
        pl.struct(["n_users", "n_pos"])
        .map_elements(lambda r: hypergeom_p(int(r["n_pos"]), int(r["n_users"])), return_dtype=pl.Float64)
        .alias("p")
    )
    # presence AUC per host (over all 2000 users)
    piv = (
        uh.with_columns(pl.lit(1).alias("v"))
        .pivot(index="sample_id", on="host", values="v", aggregate_function="first")
        .fill_null(0)
        .join(labels, on="sample_id", how="left")
    )
    y = piv["flag"].to_numpy()
    host_cols = [c for c in piv.columns if c not in ("sample_id", "flag")]
    auc_rows = []
    for h in host_cols:
        s = piv[h].to_numpy().astype(float)
        auc_rows.append({"host": h, "auc_presence": auc_from_scores(y, s)})
    auc_df = pl.DataFrame(auc_rows)
    hs = hs.join(auc_df, on="host", how="left")

    result: dict = {
        "n_hosts_train": hs.height,
        "hosts_with_zero_pos": hs.filter(pl.col("n_pos") == 0).select(["host", "n_users"]).to_dicts(),
        "hosts_with_all_pos_n_users_ge_2": hs.filter(
            (pl.col("n_pos") == pl.col("n_users")) & (pl.col("n_users") >= 2)
        )
        .sort("n_users", descending=True)
        .select(["host", "n_users", "n_pos", "pos_rate", "lift", "p"])
        .to_dicts(),
        "rare_pure_hosts_n_users_le_10": hs.filter(
            (pl.col("n_users") <= 10) & (pl.col("pos_rate") >= 0.5)
        )
        .sort("pos_rate", descending=True)
        .select(["host", "n_users", "n_pos", "pos_rate", "p"])
        .to_dicts(),
        "top_by_pos_rate_n_users_ge_20": hs.filter(pl.col("n_users") >= 20)
        .sort(["pos_rate", "n_users"], descending=[True, True])
        .head(25)
        .select(["host", "n_users", "n_pos", "pos_rate", "lift", "p", "auc_presence"])
        .to_dicts(),
        "top_by_hypergeom_p": hs.sort("p").head(25).select(["host", "n_users", "n_pos", "pos_rate", "lift", "p"]).to_dicts(),
        "top_by_presence_auc": hs.sort("auc_presence", descending=True)
        .head(20)
        .select(["host", "n_users", "n_pos", "pos_rate", "auc_presence"])
        .to_dicts(),
        "bottom_by_presence_auc": hs.sort("auc_presence")
        .head(15)
        .select(["host", "n_users", "n_pos", "pos_rate", "auc_presence"])
        .to_dicts(),
    }

    # --- 2. curated semantic host groups ---
    all_hosts = set(hs["host"].to_list())
    groups = {
        "job_sites": ["job-hunt.org", "monster.com", "careerbuilder.com", "linkedin.com", "simplyhired.com", "indeed.com", "jobhuntersbible.com", "taleo.net"],
        "employers": ["lockheedmartin.com", "northropgrumman.com", "raytheon.com", "boeing.com", "harris.com", "hp.com"],
        "dropbox": ["dropbox.com"],
        "fileshare": ["mediafire.com", "megaupload.com", "4shared.com", "fileserve.com", "filesonic.com", "yousendit.com", "ilivid.com", "filestube.com", "amazonaws.com"],
        "email": ["inbox.com", "mailchimp.com", "constantcontact.com", "me.com", "yahoo.com", "aol.com"],
        "remote_access": ["logmein.com", "gotomeeting.com", "citrixonline.com"],
        "wikileaks": ["wikileaks.org"],
        "keylogger_vendors": ["www.softactivity.com", "www.relytec.com", "www.refog.com", "www.spectorsoft.com"],
        "hacking": ["blackhatworld.com", "lifehacker.com", "sourceforge.net", "stackoverflow.com", "seomoz.org", "digitalpoint.com"],
        "banking": ["paypal.com", "chase.com", "bankofamerica.com", "wellsfargo.com", "citi.com", "citibank.com", "usbank.com", "pnc.com", "fidelity.com", "americanexpress.com"],
        "social": ["facebook.com", "twitter.com", "myspace.com", "linkedin.com", "reddit.com", "digg.com", "stumbleupon.com"],
        "news": ["cnn.com", "nytimes.com", "huffingtonpost.com", "foxnews.com", "msn.com", "bbc.co.uk", "reuters.com", "ap.org", "washingtonpost.com"],
        "shopping": ["amazon.com", "ebay.com", "walmart.com", "target.com", "bestbuy.com", "costco.com", "buy.com", "woot.com", "1saleaday.com", "shopathome.com", "fatwallet.com"],
    }
    tot = ev.group_by("sample_id").len().collect().rename({"len": "tot"})
    group_stats = {}
    for name, hosts in groups.items():
        hosts = [h for h in hosts if h in all_hosts]
        if not hosts:
            continue
        sub = (
            ev.filter(pl.col("host").is_in(hosts))
            .group_by("sample_id")
            .agg(pl.len().alias("n_events"), pl.col("host").n_unique().alias("n_hosts_grp"))
            .collect()
        )
        users_all = labels.join(sub, on="sample_id", how="left").fill_null(0)
        users_all = users_all.join(tot, on="sample_id", how="left").with_columns(
            (pl.col("n_events") / pl.col("tot")).alias("share")
        )
        sub_users = users_all.filter(pl.col("n_events") > 0)
        n_users = sub_users.height
        n_pos = int(sub_users["flag"].sum())
        group_stats[name] = {
            "hosts_present": hosts,
            "users": n_users,
            "pos_users": n_pos,
            "pos_rate": n_pos / n_users if n_users else 0.0,
            "lift": (n_pos / n_users) / BASE if n_users else 0.0,
            "p": hypergeom_p(n_pos, n_users),
            "auc_event_count_all_users": auc_from_scores(
                users_all["flag"].to_numpy(), users_all["n_events"].to_numpy()
            ),
            "auc_share_all_users": auc_from_scores(
                users_all["flag"].to_numpy(), users_all["share"].to_numpy()
            ),
            "share_pos_mean": float(sub_users.filter(pl.col("flag") == 1)["share"].mean())
            if n_pos
            else 0.0,
            "share_neg_mean": float(sub_users.filter(pl.col("flag") == 0)["share"].mean())
            if n_users > n_pos
            else 0.0,
        }
    result["host_groups"] = group_stats

    # --- 3. within-visitor activity (counts) for remote-access hosts ---
    within = {}
    for h in ["gotomeeting.com", "logmein.com", "citrixonline.com", "dropbox.com", "wikileaks.org"]:
        s = (
            ev.filter(pl.col("host") == h)
            .group_by("sample_id")
            .agg(pl.len().alias("n"), pl.col("ts").dt.date().n_unique().alias("days"))
            .collect()
            .join(labels, on="sample_id", how="left")
        )
        yv = s["flag"].to_numpy()
        within[h] = {
            "users": s.height,
            "pos_users": int(yv.sum()),
            "auc_n_within_visitors": auc_from_scores(yv, s["n"].to_numpy()),
            "auc_days_within_visitors": auc_from_scores(yv, s["days"].to_numpy()),
            "n_quantiles_by_flag": {
                str(f): [float(x) for x in np.quantile(s.filter(pl.col("flag") == f)["n"].to_numpy(), [0, 0.25, 0.5, 0.75, 0.9, 1.0])]
                for f in (0, 1)
                if s.filter(pl.col("flag") == f).height
            },
        }
        if h in ("gotomeeting.com", "logmein.com", "dropbox.com"):
            within[h]["thresholds"] = []
            for t in (5, 10, 20, 50, 100, 200, 500):
                sub = s.filter(pl.col("n") >= t)
                if sub.height:
                    within[h]["thresholds"].append(
                        {
                            "min_events": t,
                            "users": sub.height,
                            "pos_users": int(sub["flag"].sum()),
                            "precision": float(sub["flag"].mean()),
                        }
                    )
    result["within_visitor_activity"] = within

    # --- 4. host-pair scan (excluding special pure hosts) ---
    hosts20 = [
        r["host"]
        for r in hs.filter(pl.col("n_users") >= 20).select(["host"]).to_dicts()
    ]
    X = np.asarray(piv.select(hosts20).to_numpy(), dtype=np.int32)
    y2 = np.asarray(piv["flag"].to_numpy(), dtype=np.int32)
    n_all = len(y2)
    k = int(y2.sum())
    C = X.T @ X
    CP = (X * y2[:, None]).T @ X
    special = {"wikileaks.org", "www.softactivity.com", "www.relytec.com", "www.refog.com", "www.spectorsoft.com"}
    pairs = []
    for i in range(len(hosts20)):
        for j in range(i + 1, len(hosts20)):
            if hosts20[i] in special or hosts20[j] in special:
                continue
            nu = int(C[i, j])
            npos = int(CP[i, j])
            if nu >= 20 and npos >= 4:
                pairs.append(
                    {
                        "host_a": hosts20[i],
                        "host_b": hosts20[j],
                        "users": nu,
                        "pos_users": npos,
                        "pos_rate": npos / nu,
                        "p": float(hypergeom.sf(npos - 1, n_all, k, nu)),
                    }
                )
    pairs.sort(key=lambda r: r["p"])
    result["host_pairs"] = {
        "n_pairs_tested": len(pairs),
        "top12_excluding_special": pairs[:12],
    }

    # --- 5. oot host drift (unlabeled) ---
    host_sets = {}
    for s in SPLITS:
        host_sets[s] = set(load_events(s).select("host").unique().collect()["host"].to_list())
    result["host_drift"] = {
        "train": len(host_sets["train"]),
        "test": len(host_sets["test"]),
        "oot": len(host_sets["oot"]),
        "test_not_train": sorted(host_sets["test"] - host_sets["train"]),
        "oot_not_train": sorted(host_sets["oot"] - host_sets["train"]),
        "train_not_test": sorted(host_sets["train"] - host_sets["test"]),
    }

    path = write_json("eda1_hosts.json", result)
    print(f"wrote {path}")
    print("hosts with zero pos:", result["hosts_with_zero_pos"])
    print("all-pos n>=2:", [(r["host"], r["n_users"]) for r in result["hosts_with_all_pos_n_users_ge_2"]])
    print("remote group:", {k: (v["users"], v["pos_users"], round(v["pos_rate"], 3), round(v["p"], 4)) for k, v in group_stats.items() if k in ("remote_access", "employers", "dropbox", "wikileaks", "keylogger_vendors")})
    print("within visitors AUC n:", {k: round(v["auc_n_within_visitors"], 3) for k, v in within.items()})
    print("oot new hosts:", result["host_drift"]["oot_not_train"])


if __name__ == "__main__":
    main()
