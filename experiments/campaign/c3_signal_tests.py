"""C3 exploration step 2 — where does label signal live? (train only)

Global permutation tests (label permutation over the 2000 train users) for three
unit layers, so that single-predicate p-values can be read against the right
noise floor:

1. host layer (467 hosts)
2. unit layer (host, path) — 6300 pages
3. decoded ROT13 word layer (path token words)
4. decoded token-suffix layer ("page type" suffix of the ROT13 token)

plus a deep dive on the JobHunting pages (the only broad path-level intent).

Run: ``uv run python -m experiments.campaign.c3_signal_tests``
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

from agentxgb import data

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "campaign"
OUT = ROOT / "results" / "campaign"
SEED = 20261220
N_PERM = 2000


def user_item_matrix(items: pl.DataFrame, users: list[str], col: str) -> sparse.csr_matrix:
    """Binary user × item incidence from a (sample_id, item) frame."""
    idx = {u: i for i, u in enumerate(users)}
    rows = items["sample_id"].to_list()
    cols = items[col].to_list()
    uniq = sorted(set(cols))
    cidx = {c: j for j, c in enumerate(uniq)}
    r = np.fromiter((idx[x] for x in rows), dtype=np.int64, count=len(rows))
    c = np.fromiter((cidx[x] for x in cols), dtype=np.int64, count=len(cols))
    m = sparse.coo_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(users), len(uniq))).tocsr()
    m.data[:] = 1.0
    return m, uniq


def perm_test(m: sparse.csr_matrix, y: np.ndarray, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Label-permutation test of the item layer.

    Statistics: (a) sum of squared z-scores of item-level positive counts,
    (b) max |z|, (c) number of items with |z| >= 3.
    """
    n_users, n_items = m.shape
    n_pos = int(y.sum())
    cnt = np.asarray(m.sum(axis=0)).ravel().astype(np.float64)  # users per item
    p0 = n_pos / n_users
    mu = cnt * p0
    sd = np.sqrt(np.maximum(cnt * p0 * (1 - p0) * (n_users - cnt) / (n_users - 1), 1e-9))

    def stats(pos_counts: np.ndarray) -> tuple[float, float, int]:
        z = (pos_counts - mu) / sd
        return float((z ** 2).sum()), float(np.abs(z).max()), int((np.abs(z) >= 3).sum())

    obs = stats(np.asarray(m.T @ y).ravel())
    rng = np.random.default_rng(seed)
    null = np.empty((n_perm, 3))
    for b in range(n_perm):
        yp = rng.permutation(y)
        null[b] = stats(np.asarray(m.T @ yp).ravel())
    out = {"n_items": int(n_items), "n_users": int(n_users), "n_pos": n_pos, "n_perm": n_perm,
           "obs": {"chi2": obs[0], "max_abs_z": obs[1], "n_z3": obs[2]}}
    for j, name in enumerate(("chi2", "max_abs_z", "n_z3")):
        col = null[:, j]
        out[name] = {"null_mean": float(col.mean()), "null_q95": float(np.quantile(col, 0.95)),
                     "null_max": float(col.max()),
                     "p": float((1 + (col >= obs[j]).sum()) / (n_perm + 1)),
                     "z_vs_null": float((obs[j] - col.mean()) / (col.std() + 1e-12))}
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lab = data.load_labels("train").sort("sample_id")
    users = lab["sample_id"].to_list()
    y = lab["flag"].to_numpy().astype(np.float64)
    print(f"users={len(users)} pos={int(y.sum())}")

    uu = (data.scan_events("train").select(["sample_id", "host", "path"])
          .group_by(["sample_id", "host", "path"]).len().collect())
    uu = uu.with_columns((pl.col("host") + " " + pl.col("path")).alias("unit"))
    res: dict = {}

    m_host, _ = user_item_matrix(uu.select(["sample_id", "host"]), users, "host")
    res["host"] = perm_test(m_host, y)
    print("host:", json.dumps(res["host"], indent=1))

    m_unit, _ = user_item_matrix(uu.select(["sample_id", "unit"]), users, "unit")
    res["unit"] = perm_test(m_unit, y)
    print("unit:", json.dumps(res["unit"], indent=1))

    units = pl.read_parquet(CACHE / "c3_units_train.parquet")
    # decoded words (third segment)
    w = (units.select(["host", "path", "dec_words"]).filter(pl.col("dec_words").str.len_chars() > 0)
         .with_columns(pl.col("dec_words").str.split(" ").alias("ws"))
         .explode("ws").rename({"ws": "word"}).select(["host", "path", "word"]).unique())
    uw = uu.select(["sample_id", "host", "path"]).join(w, on=["host", "path"], how="inner").select(["sample_id", "word"])
    m_word, _ = user_item_matrix(uw, users, "word")
    res["decoded_word"] = perm_test(m_word, y)
    print("decoded_word:", json.dumps(res["decoded_word"], indent=1))

    # token suffix structure
    def _suffix(d: str | None) -> str | None:
        parts = re.split(r"[-+]", d or "")
        return parts[-1] if len(parts) > 1 else None

    def _nparts(d: str | None) -> int:
        return len(re.split(r"[-+]", d or ""))

    suf = units.filter(pl.col("generic")).with_columns(
        pl.col("dec").map_elements(_suffix, return_dtype=pl.String).alias("suffix_raw"),
        pl.col("dec").map_elements(_nparts, return_dtype=pl.Int64).alias("n_parts"),
        pl.col("dec").str.len_chars().alias("dec_len"),
        pl.col("num_len"),
    )
    print("\nby number of hyphen/plus-separated parts in the decoded token:")
    print(suf.group_by("n_parts").agg(pl.len().alias("units"), pl.col("n_users").sum(), pl.col("n_pos_users").sum())
          .sort("n_parts"))
    inv = (suf.group_by("suffix_raw").agg(pl.len().alias("units"), pl.col("n_events").sum().alias("events"),
                                          pl.col("n_users").sum().alias("user_unit_sum"),
                                          pl.col("n_pos_users").sum().alias("pos_user_unit_sum"))
           .sort("units", descending=True))
    print("\nsuffix inventory (decoded, top 30):")
    print(inv.head(30))
    inv.write_csv(OUT / "c3_suffix_inventory.csv")
    res["suffix_inventory"] = inv.head(60).to_dicts()

    # extension / digit-length / dec_len structure vs label (unit level)
    print("\nby extension:")
    print(suf.group_by("ext").agg(pl.len().alias("units"), pl.col("n_users").sum(), pl.col("n_pos_users").sum())
          .sort("units", descending=True))
    print("\nby num_len:")
    print(suf.group_by("num_len").agg(pl.len().alias("units"), pl.col("n_users").sum(), pl.col("n_pos_users").sum())
          .sort("num_len"))
    print("\nby dec_len bucket:")
    print(suf.with_columns((pl.col("dec_len") // 10 * 10).alias("bucket"))
          .group_by("bucket").agg(pl.len().alias("units"), pl.col("n_users").sum(), pl.col("n_pos_users").sum())
          .sort("bucket"))

    # JobHunting deep dive
    jh = units.filter(pl.col("path").str.contains("WboUhagvat"))
    print(f"\nJobHunting units: {jh.height}")
    print(jh.select(["host", "path", "n_events", "n_users", "n_pos_users"]).sort("n_users", descending=True))
    jh_units = jh.select(["host", "path"])
    ev = (data.scan_events("train").join(jh_units.lazy(), on=["host", "path"], how="semi")
          .group_by("sample_id").agg(pl.len().alias("jh_events"), pl.col("ts").dt.date().n_unique().alias("jh_days"),
                                     pl.col("ts").min().alias("jh_first"), pl.col("ts").max().alias("jh_last"))
          .collect())
    tot = (data.scan_events("train").group_by("sample_id").agg(pl.len().alias("n_events"),
                                                              pl.col("ts").min().alias("t0"),
                                                              pl.col("ts").max().alias("t1")).collect())
    d = (tot.join(ev, on="sample_id", how="left").join(lab, on="sample_id", how="left")
         .with_columns(pl.col("jh_events").fill_null(0), pl.col("jh_days").fill_null(0),
                       (pl.col("jh_events").fill_null(0) / pl.col("n_events")).alias("jh_share"),
                       ((pl.col("jh_last") - pl.col("t0")).dt.total_days()).alias("jh_last_day"),
                       ((pl.col("jh_first") - pl.col("t0")).dt.total_days()).alias("jh_first_day")))
    print("\nJobHunting user-level stats by flag (mean / median):")
    print(d.group_by("flag").agg(
        pl.len().alias("users"),
        (pl.col("jh_events") > 0).mean().alias("hit_rate"),
        pl.col("jh_events").mean().alias("jh_ev_mean"), pl.col("jh_events").median().alias("jh_ev_med"),
        pl.col("jh_share").mean().alias("jh_share_mean"), pl.col("jh_share").median().alias("jh_share_med"),
        pl.col("jh_days").mean().alias("jh_days_mean"), pl.col("jh_days").median().alias("jh_days_med"),
        pl.col("jh_last_day").mean().alias("jh_last_day_mean"), pl.col("jh_last_day").median().alias("jh_last_day_med"),
        pl.col("n_events").mean().alias("n_events_mean"), pl.col("n_events").median().alias("n_events_med"),
    ))
    d.write_parquet(CACHE / "c3_jobhunt_users.parquet")

    # ---- residual layers: the 21 scenario pages removed -------------------
    scen_rx = "WboUhagvat|NNXrlybttre|Assange|Gur_Erny_Fgbel"
    res_uu = uu.filter(~pl.col("path").str.contains(scen_rx))
    res["residual_no_scenario"] = {}
    m_host_r, _ = user_item_matrix(res_uu.select(["sample_id", "host"]), users, "host")
    res["residual_no_scenario"]["host"] = perm_test(m_host_r, y)
    m_unit_r, _ = user_item_matrix(res_uu.select(["sample_id", "unit"]), users, "unit")
    res["residual_no_scenario"]["unit"] = perm_test(m_unit_r, y)
    w_r = (units.filter(~pl.col("path").str.contains(scen_rx)).select(["host", "path", "dec_words"])
           .filter(pl.col("dec_words").str.len_chars() > 0)
           .with_columns(pl.col("dec_words").str.split(" ").alias("ws")).explode("ws").rename({"ws": "word"})
           .select(["host", "path", "word"]).unique())
    uw_r = res_uu.select(["sample_id", "host", "path"]).join(w_r, on=["host", "path"], how="inner").select(["sample_id", "word"])
    m_word_r, _ = user_item_matrix(uw_r, users, "word")
    res["residual_no_scenario"]["decoded_word"] = perm_test(m_word_r, y)
    for k, v in res["residual_no_scenario"].items():
        print(f"residual {k}: chi2 p={v['chi2']['p']:.4f} (z={v['chi2']['z_vs_null']:+.2f}), "
              f"max|z| p={v['max_abs_z']['p']:.4f}, n_z3 p={v['n_z3']['p']:.4f}")

    (OUT / "c3_signal_tests.json").write_text(json.dumps(res, indent=1))
    print("\nwrote", OUT / "c3_signal_tests.json")


if __name__ == "__main__":
    main()
