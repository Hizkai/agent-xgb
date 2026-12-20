"""Campaign harness (PROTOCOL_V2 §8.1) — pools, folds, as-of features, D1, milestone gate.

Data discipline (PROTOCOL_V2 §3.7 / §8.3):
- oot rows/events/labels are evaluator-only.  ``load_pool(windows=...)`` refuses
  any window set containing "oot" unless ``evaluator=True``; discovery code
  only ever sees ("train", "test").
- labels are never features.  ``with_labels=True`` on oot requires evaluator.
- every T1/T2/U3 milestone read is appended to the v2 read ledger BEFORE the
  oot flag is touched; budget <= 3 reads.

Everything here is deterministic (explicit seeds); no metric implementation
lives here (all metrics go through agentxgb.evaluation).
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from agentxgb import BOOTSTRAP_SEED, SEED, data
from agentxgb.baselines import B1_CATEGORIES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
LEDGER_PATH = RESULTS_DIR / "campaign_v2_read_ledger.jsonl"
FREEZE_PATH = RESULTS_DIR / "campaign_v2_candidate_freeze.json"

WINDOWS = ("train", "test", "oot")
WINDOW_ORDER = {w: i for i, w in enumerate(WINDOWS)}
WINDOW_END = {"train": "2010-08-31", "test": "2010-09-30", "oot": "2011-06-01"}
WINDOW_DAYS = {"train": 241, "test": 30, "oot": 243}
READ_BUDGET_MAX = 3
DISCOVERY_WINDOWS = ("train", "test")
FREEZE_FINAL_TRACKS = ("final", "u3", "confirmed")


class BudgetExceededError(RuntimeError):
    """Raised when the pre-registered oot read budget (<=3) is exhausted."""


# --------------------------------------------------------------------------
# pool / labels
# --------------------------------------------------------------------------
def load_pool(
    windows=DISCOVERY_WINDOWS,
    with_labels: bool = False,
    evaluator: bool = False,
    data_dir: str | Path | None = None,
) -> pl.DataFrame:
    """Load raw rows ``(sample_id, window, urls, timestamps[, flag])``.

    ``windows`` containing "oot" requires ``evaluator=True`` (discovery code
    must never see oot rows/events/labels).  Labels on oot likewise require
    evaluator=True.
    """
    windows = tuple(windows)
    if not windows:
        raise ValueError("windows must be non-empty")
    for w in windows:
        if w not in WINDOWS:
            raise ValueError(f"unknown window {w!r}; expected subset of {WINDOWS}")
    if "oot" in windows and not evaluator:
        raise PermissionError("oot is evaluator-only (PROTOCOL_V2 §3.7/§8.3)")
    if with_labels and "oot" in windows and not evaluator:
        raise PermissionError("oot labels are evaluator-only (PROTOCOL_V2 §3.7)")
    data_dir = Path(data_dir) if data_dir is not None else data.DATA_DIR
    cols = ["sample_id", "urls", "timestamps"] + (["flag"] if with_labels else [])
    frames = []
    for w in windows:
        df = pl.read_parquet(data_dir / f"{w}_df.parquet", columns=cols)
        df = df.with_columns(pl.lit(w).alias("window"))
        out_cols = ["sample_id", "window", "urls", "timestamps"] + (["flag"] if with_labels else [])
        frames.append(df.select(out_cols).sort("sample_id"))
    return pl.concat(frames, how="vertical")


def load_window_labels(window: str, evaluator: bool = False,
                       data_dir: str | Path | None = None) -> pl.DataFrame:
    """``(sample_id, flag)`` for a single window; oot requires evaluator."""
    if window not in WINDOWS:
        raise ValueError(f"unknown window {window!r}")
    if window == "oot" and not evaluator:
        raise PermissionError("oot labels are evaluator-only")
    data_dir = Path(data_dir) if data_dir is not None else data.DATA_DIR
    return pl.read_parquet(data_dir / f"{window}_df.parquet", columns=["sample_id", "flag"]).sort("sample_id")


def _canonical_hash(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


# --------------------------------------------------------------------------
# user-grouped folds (PROTOCOL_V2 §3.3)
# --------------------------------------------------------------------------
def user_folds(pool: pl.DataFrame, n_splits: int = 5, seed: int = 42) -> dict:
    """StratifiedGroupKFold by sample_id; stratify = user ever-positive.

    All rows of one user stay in the same fold (asserted).  Returns fold
    mapping, per-row fold, sizes, and a sha256 hash of the user->fold map.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    if "flag" not in pool.columns:
        raise ValueError("user_folds requires a 'flag' column (labels are used only "
                         "to stratify folds, never as features)")
    if "sample_id" not in pool.columns:
        raise ValueError("pool must contain sample_id")
    users = pool["sample_id"].to_list()
    flags = pool["flag"].to_list()
    ever: dict[str, int] = {}
    for u, f in zip(users, flags):
        ever[u] = max(ever.get(u, 0), int(f))
    y_row = np.array([ever[u] for u in users], dtype=int)
    groups = np.asarray(users)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros(len(y_row)), y_row, groups=groups))
    row_fold = np.full(len(users), -1, dtype=int)
    seen: dict[str, int] = {}
    for k, (_, va) in enumerate(folds):
        row_fold[va] = k
        for u in set(groups[va].tolist()):
            if u in seen:
                raise AssertionError(f"user {u} assigned to multiple folds")
            seen[u] = k
    if (row_fold < 0).any():
        raise AssertionError("some rows were not assigned to a fold")
    fold_of_user = {u: int(seen[u]) for u in sorted(seen)}
    fold_sizes = {str(k): int((row_fold == k).sum()) for k in range(n_splits)}
    fold_pos_users = {}
    fold_neg_users = {}
    for k in range(n_splits):
        us = [u for u, f in fold_of_user.items() if f == k]
        fold_pos_users[str(k)] = int(sum(ever[u] for u in us))
        fold_neg_users[str(k)] = int(len(us) - fold_pos_users[str(k)])
    return {
        "n_splits": int(n_splits),
        "seed": int(seed),
        "fold_of_user": fold_of_user,
        "row_fold": row_fold.tolist(),
        "fold_sizes": fold_sizes,
        "fold_pos_users": fold_pos_users,
        "fold_neg_users": fold_neg_users,
        "hash": _canonical_hash(sorted(fold_of_user.items())),
    }


# --------------------------------------------------------------------------
# event parsing / per-window feature table (shared by asof_features)
# --------------------------------------------------------------------------
def parse_pool_events(pool: pl.DataFrame) -> pl.DataFrame:
    """Parse a raw pool into event rows ``(sample_id, window, ts, host, path)``."""
    frames = []
    for w in pool["window"].unique().to_list():
        sub = pool.filter(pl.col("window") == w).select(["sample_id", "urls", "timestamps"])
        if sub.height == 0:
            continue
        ev = data.parse_batch(sub).with_columns(pl.lit(w).alias("window"))
        frames.append(ev.select(["sample_id", "window", "ts", "host", "path"]))
    if not frames:
        return pl.DataFrame(schema={
            "sample_id": pl.Utf8, "window": pl.Utf8,
            "ts": pl.Datetime("us"), "host": pl.Utf8, "path": pl.Utf8})
    return pl.concat(frames, how="vertical")


def _window_cutoffs() -> dict[str, datetime]:
    return {w: datetime.strptime(s + " 23:59:59", "%Y-%m-%d %H:%M:%S") for w, s in WINDOW_END.items()}


def _host_vocab_from_events(events: pl.DataFrame, fit_windows, fit_users=None,
                            top_n: int = 200) -> list[str]:
    ev = events.filter(pl.col("window").is_in(list(fit_windows)))
    if fit_users is not None:
        fset = set(fit_users)
        ev = ev.filter(pl.col("sample_id").is_in(list(fset)))
    if ev.height == 0:
        return []
    ranked = (
        ev.group_by(["sample_id", "host"]).agg(pl.len().alias("n"))
        .group_by("host")
        .agg(pl.col("sample_id").n_unique().alias("n_users"),
             pl.col("n").sum().alias("n_events"))
        .sort(["n_users", "n_events", "host"], descending=[True, True, False])
        .head(top_n)
    )
    return ranked["host"].to_list()


def _b1_per_window(ev: pl.DataFrame, keys=("window", "sample_id")) -> pl.DataFrame:
    """B1 five-category counts/fracs per (window, sample_id)."""
    exprs = []
    ev = ev.with_columns(pl.col("host"))
    cat_hits = []
    for cat, spec in B1_CATEGORIES.items():
        hit = pl.col("host").is_in(spec["hosts"])
        if spec.get("keywords"):
            hit = hit | pl.col("host").str.contains(spec["keywords"])
        ev = ev.with_columns(hit.alias(f"_hit_{cat}"))
        cat_hits.append(cat)
        exprs.extend([
            pl.col(f"_hit_{cat}").sum().alias(f"b1_{cat}_n_events"),
            pl.col("host").filter(pl.col(f"_hit_{cat}")).n_unique().alias(f"b1_{cat}_n_hosts"),
            (pl.col(f"_hit_{cat}").sum() > 0).cast(pl.Int64).alias(f"b1_{cat}_hit"),
            pl.col(f"_hit_{cat}").mean().alias(f"b1_{cat}_frac"),
        ])
    return ev.group_by(list(keys)).agg(exprs)


def _per_window_table(ev: pl.DataFrame, vocab: list[str]) -> pd.DataFrame:
    """Compact per-(window, sample_id) table for as-of/history features."""
    if ev.height == 0:
        return pd.DataFrame()
    ev = ev.filter(pl.col("window").is_in(list(WINDOW_ORDER)))
    base = ev.group_by(["window", "sample_id"]).agg(
        pl.len().alias("n_events"),
        pl.col("ts").dt.date().n_unique().alias("n_active_days"),
        (pl.col("ts").dt.hour() < 7).mean().alias("night_frac"),
        (pl.col("ts").dt.weekday() >= 6).mean().alias("weekend_frac"),
        pl.col("ts").min().alias("ts_min"),
        pl.col("ts").max().alias("ts_max"),
    )
    base = base.with_columns(
        (pl.col("n_events") / pl.max_horizontal(pl.col("n_active_days"), pl.lit(1))).alias("event_rate")
    )
    hc = ev.group_by(["window", "sample_id", "host"]).agg(pl.len().alias("n"))
    hc = hc.with_columns(
        (pl.col("n") / pl.col("n").sum().over(["window", "sample_id"])).alias("p"),
        pl.col("n").rank("ordinal", descending=True).over(["window", "sample_id"]).alias("rk"),
    )
    hagg = hc.group_by(["window", "sample_id"]).agg(
        -(pl.col("p") * pl.col("p").log()).sum().alias("host_entropy"),
        pl.col("p").filter(pl.col("rk") == 1).sum().alias("top1_host_share"),
    )
    b1 = _b1_per_window(ev)
    df = base.join(hagg, on=["window", "sample_id"], how="left").join(
        b1, on=["window", "sample_id"], how="left")
    # host bag counts (current window)
    if vocab:
        vh = hc.filter(pl.col("host").is_in(vocab)).pivot(
            values="n", index=["window", "sample_id"], on="host")
        for h in vocab:
            if h not in vh.columns:
                vh = vh.with_columns(pl.lit(0).alias(h))
        vh = vh.select(["window", "sample_id"] + vocab)
        df = df.join(vh, on=["window", "sample_id"], how="left")
        df = df.with_columns([pl.col(h).fill_null(0).cast(pl.Float64).alias(f"hostbag_{h}") for h in vocab])
        df = df.drop(vocab)
    else:
        df = df.with_columns(pl.lit(0.0).alias("_dummy_hostbag"))
    # host sets per (window, sample_id) for new-host / similarity features
    b1_cols = [c for c in df.columns if c.startswith("b1_") and c.endswith("_frac")]
    df = df.with_columns(
        pl.sum_horizontal([pl.col(c) for c in b1_cols]).alias("b1_any_frac")
    ) if b1_cols else df
    pdf = df.to_pandas().sort_values(["window", "sample_id"]).reset_index(drop=True)
    return pdf


def _asof_from_tables(
    rows: pd.DataFrame,
    table: pd.DataFrame,
    host_sets: dict[tuple[str, str], set[str]],
    events: pl.DataFrame,
    window_dates: bool = True,
) -> pd.DataFrame:
    """Assemble strictly as-of row features from per-window tables.

    ``rows`` has columns sample_id, window; ``table`` is the output of
    ``_per_window_table`` (one row per (window, sample_id) present in events).
    History uses only windows with WINDOW_ORDER < current window.
    """
    tmap = {(str(r["window"]), str(r["sample_id"])): r for _, r in table.iterrows()}
    base_cols = [c for c in table.columns if c not in ("window", "sample_id", "ts_min", "ts_max")]
    bag_cols = [c for c in base_cols if c.startswith("hostbag_")]
    lag_cols = ["n_events", "n_active_days", "event_rate", "night_frac",
                "weekend_frac", "host_entropy", "top1_host_share", "b1_any_frac"] + \
               [c for c in base_cols if c.startswith("b1_") and c.endswith("_frac") and c != "b1_any_frac"]
    cat_names = [k for k in B1_CATEGORIES]

    out_rows = []
    for _, row in rows.iterrows():
        u, w = str(row["sample_id"]), str(row["window"])
        ord_w = WINDOW_ORDER[w]
        cur = tmap.get((w, u))
        hist_windows = [(ww, tmap.get((ww, u))) for ww in WINDOWS
                        if WINDOW_ORDER[ww] < ord_w and tmap.get((ww, u)) is not None]
        hist_windows.sort(key=lambda x: WINDOW_ORDER[x[0]], reverse=True)
        rec = {"sample_id": u, "window": w, "row_key": f"{u}::{w}"}
        if window_dates:
            rec["window_days"] = float(WINDOW_DAYS[w])
        if cur is not None:
            rec["cur_n_events"] = float(cur["n_events"])
            rec["cur_n_active_days"] = float(cur["n_active_days"])
            rec["cur_event_rate"] = float(cur["event_rate"])
            rec["cur_night_frac"] = float(cur["night_frac"])
            rec["cur_weekend_frac"] = float(cur["weekend_frac"])
            rec["cur_host_entropy"] = float(cur["host_entropy"])
            rec["cur_top1_host_share"] = float(cur["top1_host_share"])
            rec["cur_b1_any_frac"] = float(cur["b1_any_frac"])
            for c in cat_names:
                rec[f"cur_b1_{c}_frac"] = float(cur[f"b1_{c}_frac"])
                rec[f"cur_b1_{c}_hit"] = float(cur[f"b1_{c}_hit"])
            for bc in bag_cols:
                rec[bc] = float(cur[bc])
        else:
            rec["cur_n_events"] = 0.0
            for k in ["cur_n_active_days", "cur_event_rate", "cur_night_frac", "cur_weekend_frac",
                      "cur_host_entropy", "cur_top1_host_share", "cur_b1_any_frac"]:
                rec[k] = np.nan
            for c in cat_names:
                rec[f"cur_b1_{c}_frac"] = np.nan
                rec[f"cur_b1_{c}_hit"] = 0.0
            for bc in bag_cols:
                rec[bc] = 0.0
        rec["hist_n_windows"] = float(len(hist_windows))
        # per-lag features (lag1 = most recent prior window, lag2 = earlier)
        for lag in (1, 2):
            if len(hist_windows) >= lag:
                hw, h = hist_windows[lag - 1]
                for c in lag_cols:
                    rec[f"hist{lag}_{c}"] = float(h[c])
                for bc in bag_cols:
                    rec[f"hist{lag}_{bc}"] = float(h[bc])
            else:
                for c in lag_cols:
                    rec[f"hist{lag}_{c}"] = np.nan
                for bc in bag_cols:
                    rec[f"hist{lag}_{bc}"] = 0.0
        # history aggregates
        if hist_windows:
            hvals_n = np.array([float(h["n_events"]) for _, h in hist_windows])
            rec["hist_n_events_sum"] = float(hvals_n.sum())
            for metric in ("event_rate", "night_frac", "weekend_frac", "b1_any_frac"):
                harr = np.array([float(h[metric]) for _, h in hist_windows])
                hmean = float(harr.mean())
                rec[f"hist_mean_{metric}"] = hmean
                cur_v = rec.get(f"cur_{metric}", np.nan)
                rec[f"diff_cur_minus_hist_{metric}"] = float(cur_v - hmean) if not np.isnan(cur_v) else np.nan
                rec[f"ratio_cur_over_hist_{metric}"] = (float(cur_v / hmean) if hmean > 0 and not np.isnan(cur_v)
                                                         else np.nan)
            # new hosts / similarity (current window vs union of history windows)
            cur_hosts = host_sets.get((w, u), set())
            hist_hosts = set()
            for hw, _ in hist_windows:
                hist_hosts |= host_sets.get((hw, u), set())
            if cur_hosts:
                new_h = len(cur_hosts - hist_hosts)
                rec["new_host_count"] = float(new_h)
                rec["new_host_frac"] = float(new_h / len(cur_hosts))
                inter = len(cur_hosts & hist_hosts)
                union = len(cur_hosts | hist_hosts)
                rec["host_jaccard_hist"] = float(inter / union) if union else 0.0
            else:
                rec["new_host_count"] = 0.0
                rec["new_host_frac"] = np.nan
                rec["host_jaccard_hist"] = np.nan
            # host bag mean profile cosine / l1 diff vs history mean
            if bag_cols and cur is not None:
                cur_vec = np.array([float(cur[c]) for c in bag_cols])
                hvec = np.mean([np.array([float(h[c]) for c in bag_cols]) for _, h in hist_windows], axis=0)
                nc, nh = np.linalg.norm(cur_vec), np.linalg.norm(hvec)
                rec["host_bag_cos_hist"] = float(np.dot(cur_vec, hvec) / (nc * nh)) if nc > 0 and nh > 0 else np.nan
            else:
                rec["host_bag_cos_hist"] = np.nan
            # scenario trajectory: first window index with category hit + #windows with hit
            for c in cat_names:
                seq = [(WINDOW_ORDER[hw], int(h[f"b1_{c}_hit"])) for hw, h in hist_windows]
                if cur is not None:
                    seq.append((ord_w, int(cur[f"b1_{c}_hit"])))
                hits = [idx for idx, hit in sorted(seq) if hit > 0]
                rec[f"first_window_idx_{c}"] = float(min(hits)) if hits else np.nan
                rec[f"n_windows_hit_{c}"] = float(len(hits))
        else:
            rec["hist_n_events_sum"] = float(0.0)
            for metric in ("event_rate", "night_frac", "weekend_frac", "b1_any_frac"):
                rec[f"hist_mean_{metric}"] = np.nan
                rec[f"diff_cur_minus_hist_{metric}"] = np.nan
                rec[f"ratio_cur_over_hist_{metric}"] = np.nan
            rec["new_host_count"] = np.nan
            rec["new_host_frac"] = np.nan
            rec["host_jaccard_hist"] = np.nan
            rec["host_bag_cos_hist"] = np.nan
            for c in cat_names:
                rec[f"first_window_idx_{c}"] = (float(ord_w) if cur is not None and cur[f"b1_{c}_hit"] > 0
                                                else np.nan)
                rec[f"n_windows_hit_{c}"] = float(1 if cur is not None and cur[f"b1_{c}_hit"] > 0 else 0)
        # recency-weighted (half-life 90d) host counts for top recency hosts (filled separately)
        out_rows.append(rec)
    return pd.DataFrame(out_rows)


def asof_features(
    pool: pl.DataFrame | None = None,
    spec: dict | None = None,
    fit_windows=("train",),
    vocab: list[str] | None = None,
    fit_users=None,
    events: pl.DataFrame | None = None,
    top_n_hosts: int = 200,
) -> pd.DataFrame:
    """Strictly as-of features for pool rows ``(sample_id, window)``.

    PROTOCOL_V2 §3.5 template (implemented subset; see TODO below):
      * window_days;
      * current window: n_events, active_days, event_rate, night/weekend frac,
        host entropy/top1 share, B1 five-category fracs + hits, host-bag counts
        (vocabulary fit on ``fit_windows`` / ``fit_users`` events only);
      * per-history-window lag1/lag2: event count, active days, event rate,
        night/weekend frac, host entropy/top1, B1 category fracs, host-bag counts;
      * cross-window: history event sum, current-vs-history diff/ratio of key
        rates, new-host count/frac, host Jaccard/cosine, B1 category first
        window index / persistence count;
      * recency-weighted (90-day half-life) host counts for the top-20 vocab
        hosts + total decayed events (`rec_*`).

    as-of guarantee: row (u, w) only uses events of u with timestamp <=
    end-of-window(w); history = strictly earlier windows (WINDOW_ORDER).
    No label is read anywhere.

    TODO (documented §3.5 template remainder): full-vocab recency-weighted host
    counts (current: top-20), category trend slope/mutation indicator, and
    sequence-of-windows event-count trajectory beyond lag1/lag2.
    """
    spec = spec or {}
    top_n_hosts = int(spec.get("top_n_hosts", top_n_hosts))
    recency_hosts = int(spec.get("recency_hosts", 20))
    if events is None:
        if pool is None or not {"sample_id", "window", "urls", "timestamps"}.issubset(pool.columns):
            raise ValueError("asof_features needs pool with urls/timestamps or pre-parsed events")
        events = parse_pool_events(pool)
        rows = pool.select(["sample_id", "window"]).unique().sort(["window", "sample_id"]).to_pandas()
    else:
        if pool is None:
            rows = events.select(["sample_id", "window"]).unique().sort(["window", "sample_id"]).to_pandas()
        else:
            rows = pool.select(["sample_id", "window"]).unique().sort(["window", "sample_id"]).to_pandas()
    # enforce as-of cutoff per row window (drops any timestamp after window end)
    cutoffs = _window_cutoffs()
    if events.height:
        cutoff_df = pl.DataFrame({
            "window": list(cutoffs.keys()),
            "_cut": [cutoffs[w] for w in cutoffs.keys()],
        })
        events = (events.join(cutoff_df, on="window", how="left")
                  .filter(pl.col("ts") <= pl.col("_cut"))
                  .drop("_cut"))
    if vocab is None:
        vocab = _host_vocab_from_events(events, fit_windows, fit_users=fit_users, top_n=top_n_hosts)
    elif vocab is not None and not isinstance(vocab, (list, tuple)):
        vocab = list(vocab)
    vocab = list(vocab)
    table = _per_window_table(events, vocab)
    host_sets: dict[tuple[str, str], set[str]] = {}
    if events.height:
        hu = events.select(["window", "sample_id", "host"]).unique()
        for r in hu.to_dicts():
            host_sets.setdefault((r["window"], r["sample_id"]), set()).add(r["host"])
    if len(table) == 0:
        # empty events: build skeleton rows with NaN/0
        table = pd.DataFrame(columns=["window", "sample_id", "n_events", "n_active_days", "event_rate",
                                      "night_frac", "weekend_frac", "host_entropy", "top1_host_share",
                                      "b1_any_frac"] +
                             [f"b1_{k}_n_events" for k in B1_CATEGORIES] +
                             [f"b1_{k}_frac" for k in B1_CATEGORIES] +
                             [f"b1_{k}_hit" for k in B1_CATEGORIES] +
                             [f"hostbag_{h}" for h in vocab])
    feat = _asof_from_tables(rows, table, host_sets, events)
    # recency-weighted host counts (90-day half-life) for top recency_hosts vocab hosts
    rec_hosts = vocab[:recency_hosts]
    rec_cols = [f"rec_host_{h}" for h in rec_hosts] + ["rec_decayed_events", "rec_decayed_host_entropy"]
    for c in rec_cols:
        feat[c] = 0.0 if c.startswith("rec_host_") or c == "rec_decayed_events" else np.nan
    if events.height and rec_hosts:
        cut_epoch = {w: float(_window_cutoffs()[w].timestamp()) for w in WINDOWS}
        ev = events.with_columns(
            pl.col("window").replace_strict(cut_epoch, return_dtype=pl.Float64).alias("_wend_f"),
            pl.col("ts").dt.epoch("s").cast(pl.Float64).alias("_ts_s"),
        ).with_columns(
            (-math.log(2.0) * (pl.col("_wend_f") - pl.col("_ts_s")) / (90.0 * 86400.0)).exp().alias("_decay")
        )
        # per (window, sample_id) recency totals & per-host decay for rec_hosts
        per = ev.group_by(["window", "sample_id"]).agg(
            pl.col("_decay").sum().alias("rec_decayed_events"),
        )
        pd_per = per.to_pandas().set_index(["window", "sample_id"])
        if rec_hosts:
            hrec = ev.filter(pl.col("host").is_in(rec_hosts)).group_by(
                ["window", "sample_id", "host"]).agg(pl.col("_decay").sum().alias("dec"))
            hp = hrec.to_pandas()
            hp_map = {(str(r["window"]), str(r["sample_id"]), r["host"]): float(r["dec"])
                      for _, r in hp.iterrows()}
        else:
            hp_map = {}
        # combine across windows with decay shift between window ends
        end_dt = {w: datetime.strptime(WINDOW_END[w], "%Y-%m-%d") for w in WINDOWS}

        def shift(w_from: str, w_to: str) -> float:
            days = (end_dt[w_to] - end_dt[w_from]).days
            return float(0.5 ** (max(days, 0) / 90.0))

        for idx_row, rec in enumerate(feat.to_dict("records")):
            u = rec["sample_id"]
            w = rec["window"]
            ord_w = WINDOW_ORDER[w]
            total = 0.0
            vals = {h: 0.0 for h in rec_hosts}
            for ww in WINDOWS:
                if WINDOW_ORDER[ww] > ord_w:
                    continue
                key = (ww, u)
                if key in pd_per.index:
                    f = shift(ww, w)
                    total += float(pd_per.loc[key, "rec_decayed_events"]) * f
                    for h in rec_hosts:
                        vals[h] += hp_map.get((ww, u, h), 0.0) * f
            feat.at[idx_row, "rec_decayed_events"] = total
            for h in rec_hosts:
                feat.at[idx_row, f"rec_host_{h}"] = vals[h]
            if total > 0:
                ps = np.array([vals[h] for h in rec_hosts], dtype=float) / total
                ps = ps[ps > 0]
                feat.at[idx_row, "rec_decayed_host_entropy"] = float(-(ps * np.log(ps)).sum())
    out = feat.drop(columns=["sample_id", "window"]).set_index("row_key")
    out.index.name = "row_key"
    return out.astype(np.float64)


# --------------------------------------------------------------------------
# D1 temporal proxy (train 1~6 -> 7~8; PROTOCOL_V2 §3.4)
# --------------------------------------------------------------------------
def _b0_from_events(ev: pl.DataFrame) -> pd.DataFrame:
    """Exact B0 22 structural features from an event frame (W1 parity)."""
    from agentxgb.baselines import B0_FEATURES

    if ev.height == 0:
        return pd.DataFrame(columns=B0_FEATURES)
    ev = ev.select(["sample_id", "ts", "host", "path"])
    evs = data.sessionize(ev.lazy())
    base = (
        evs.group_by("sample_id")
        .agg(
            pl.len().alias("n_events"),
            pl.col("host").n_unique().alias("n_unique_hosts"),
            pl.col("ts").dt.date().n_unique().alias("n_active_days"),
            pl.col("ts").min().alias("ts_min"),
            pl.col("ts").max().alias("ts_max"),
            (pl.col("gap_s").is_null() | (pl.col("gap_s") > data.SESSION_GAP_SECONDS))
            .sum().alias("n_sessions"),
            pl.col("gap_s").mean().alias("mean_gap_s"),
            pl.col("gap_s").median().alias("median_gap_s"),
            pl.col("gap_s").max().alias("max_gap_s"),
            (pl.col("gap_s") > data.SESSION_GAP_SECONDS).sum().alias("n_long_gaps"),
            pl.col("gap_s").is_not_null().sum().alias("n_gaps"),
            (pl.col("ts").dt.hour() < 7).mean().alias("night_frac"),
            ((pl.col("ts").dt.hour() >= 9) & (pl.col("ts").dt.hour() < 17)).mean().alias("work_frac"),
            (pl.col("ts").dt.hour() >= 18).mean().alias("evening_frac"),
            (pl.col("ts").dt.weekday() >= 6).mean().alias("weekend_frac"),
            (pl.col("ts") >= pl.col("ts").max() - pl.duration(days=7)).mean().alias("last7d_frac"),
        )
        .with_columns(
            ((pl.col("ts_max") - pl.col("ts_min")).dt.total_days() + 1).alias("span_days"),
            (pl.col("n_events") / pl.col("n_active_days")).alias("events_per_active_day"),
            (pl.col("n_events") / pl.col("n_sessions")).alias("events_per_session"),
            (pl.col("n_unique_hosts") / pl.col("n_active_days")).alias("hosts_per_active_day"),
            (pl.col("n_long_gaps") / pl.col("n_gaps")).alias("frac_long_gaps"),
            (1.0 - pl.col("n_unique_hosts") / pl.col("n_events")).alias("host_revisit_frac"),
        )
        .collect()
    )
    hour_counts = evs.group_by(["sample_id", pl.col("ts").dt.hour().alias("hour")]).agg(pl.len().alias("n"))
    hour_entropy = (
        hour_counts.with_columns((pl.col("n") / pl.col("n").sum().over("sample_id")).alias("p"))
        .group_by("sample_id")
        .agg(-(pl.col("p") * pl.col("p").log()).sum().alias("hour_entropy"))
        .collect()
    )
    host_counts = evs.group_by(["sample_id", "host"]).agg(pl.len().alias("n")).collect()
    host_agg = (
        host_counts.with_columns(
            (pl.col("n") / pl.col("n").sum().over("sample_id")).alias("p"),
            pl.col("n").rank("ordinal", descending=True).over("sample_id").alias("rk"),
        )
        .group_by("sample_id")
        .agg(
            pl.col("p").max().alias("top1_host_share"),
            pl.col("n").filter(pl.col("rk") <= 5).sum().alias("top5_n"),
            -(pl.col("p") * pl.col("p").log()).sum().alias("host_entropy"),
        )
        .join(base.select(["sample_id", "n_events"]), on="sample_id", how="left")
        .with_columns((pl.col("top5_n") / pl.col("n_events")).alias("top5_host_share"))
    )
    feat = (
        base.join(hour_entropy, on="sample_id", how="left")
        .join(host_agg.select(["sample_id", "top1_host_share", "top5_host_share", "host_entropy"]),
              on="sample_id", how="left")
        .select(["sample_id", *B0_FEATURES])
        .sort("sample_id")
        .to_pandas()
        .set_index("sample_id")
    )
    return feat.astype(np.float64)


def _b1_from_events(ev: pl.DataFrame) -> pd.DataFrame:
    if ev.height == 0:
        return pd.DataFrame()
    out = _b1_per_window(ev, keys=("sample_id",))
    cols = [c for c in out.columns if c != "sample_id"]
    new_cols = []
    for c in cols:
        if c.startswith("b1_") and c.endswith("_hit"):
            new_cols.append(c.replace("b1_", "").replace("_hit", "_hit"))
        elif c.startswith("b1_"):
            new_cols.append(c.replace("b1_", ""))
        else:
            new_cols.append(c)
    out = out.sort("sample_id").to_pandas().set_index("sample_id")
    out.columns = new_cols
    return out.astype(np.float64)


def _host_bag_from_events(ev: pl.DataFrame, vocab: list[str]) -> pd.DataFrame:
    if ev.height == 0 or not vocab:
        return pd.DataFrame(columns=vocab)
    hc = ev.select(["sample_id", "host"]).group_by(["sample_id", "host"]).agg(pl.len().alias("n"))
    piv = hc.filter(pl.col("host").is_in(vocab)).to_pandas()
    if piv.empty:
        ids = sorted(ev["sample_id"].unique().to_list())
        return pd.DataFrame(0.0, index=ids, columns=vocab)
    pdf = piv.pivot_table(index="sample_id", columns="host", values="n", fill_value=0)
    ids = sorted(ev["sample_id"].unique().to_list())
    pdf = pdf.reindex(ids).fillna(0.0)
    for h in vocab:
        if h not in pdf.columns:
            pdf[h] = 0.0
    pdf = pdf[vocab].astype(np.float64)
    pdf.index.name = "sample_id"
    return pdf


def temporal_proxy(cut: str = "2010-06-30", top_n_hosts: int = 200) -> dict:
    """D1 temporal proxy: fit features on events <= cut, score features on > cut.

    Labels = train full-window flag (PROTOCOL_V2 §3.4).  Feature blocks:
    B0 (22) + B1 (20) + B2b host bag (top-N vocab fit on the fit half only).
    Returns dict with X_fit / X_score (same columns), y, ids, cut, hashes.
    """
    end_of_cut = datetime.strptime(cut + " 23:59:59", "%Y-%m-%d %H:%M:%S")
    lf = data.scan_events("train").select(["sample_id", "ts", "host", "path"])
    fit_ev = lf.filter(pl.col("ts") <= pl.lit(end_of_cut).cast(pl.Datetime("us"))).collect()
    score_ev = lf.filter(pl.col("ts") > pl.lit(end_of_cut).cast(pl.Datetime("us"))).collect()
    lab = data.load_labels("train").sort("sample_id")
    ids = lab["sample_id"].to_list()
    y = lab["flag"].to_numpy().astype(int)
    all_users = sorted(set(fit_ev["sample_id"].unique().to_list()) |
                       set(score_ev["sample_id"].unique().to_list()) | set(ids))
    fit_hosts = fit_ev.select(["sample_id", "host"]).unique()
    ranked = (fit_hosts.group_by("host").agg(pl.len().alias("n_users"))
              .sort(["n_users", "host"], descending=[True, False]).head(top_n_hosts))
    vocab = ranked["host"].to_list()
    frames = {}
    blocks_fit, blocks_score = {}, {}
    for name, ev in (("fit", fit_ev), ("score", score_ev)):
        b0 = _b0_from_events(ev).reindex(all_users)
        b1 = _b1_from_events(ev).reindex(all_users).fillna(0.0)
        hb = _host_bag_from_events(ev, vocab).reindex(all_users).fillna(0.0)
        b2b = b0.join(hb, how="left").reindex(ids)
        b2c = b0.join(b1, how="left").join(hb, how="left").reindex(ids)
        frames[name] = b2c
        target = blocks_fit if name == "fit" else blocks_score
        target["B0"] = b0.reindex(ids).astype(np.float64)
        target["B1"] = b0.join(b1, how="left").reindex(ids).astype(np.float64)
        target["B2b"] = b2b.astype(np.float64)
        target["B2c"] = b2c.astype(np.float64)
    return {
        "cut": cut,
        "ids": ids,
        "y": y,
        "X_fit": frames["fit"].astype(np.float64),
        "X_score": frames["score"].astype(np.float64),
        "blocks_fit": blocks_fit,
        "blocks_score": blocks_score,
        "feature_names": list(frames["fit"].columns),
        "vocab": vocab,
        "n_events_fit": int(fit_ev.height),
        "n_events_score": int(score_ev.height),
        "hash": _canonical_hash({"cut": cut, "vocab": vocab}),
    }


# --------------------------------------------------------------------------
# milestone read ledger / budget / candidate freeze
# --------------------------------------------------------------------------
def ledger_read_count(ledger_path: str | Path | None = None) -> int:
    p = Path(ledger_path) if ledger_path is not None else LEDGER_PATH
    if not p.exists():
        return 0
    return len([ln for ln in p.read_text().splitlines() if ln.strip()])


def read_ledger(ledger_path: str | Path | None = None) -> list[dict]:
    p = Path(ledger_path) if ledger_path is not None else LEDGER_PATH
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def freeze_candidate(candidate: dict, freeze_path: str | Path | None = None) -> dict:
    """Hash-freeze a candidate (feature spec / params / model seed) before final read."""
    p = Path(freeze_path) if freeze_path is not None else FREEZE_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(candidate)
    h = _canonical_hash(payload)
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidate_hash": h,
        "candidate": payload,
    }
    p.write_text(json.dumps(rec, indent=2, sort_keys=True, default=str))
    return rec


def verify_frozen(candidate_hash: str, freeze_path: str | Path | None = None) -> dict:
    """Validate candidate hash against the freeze record; reject mismatch/missing."""
    p = Path(freeze_path) if freeze_path is not None else FREEZE_PATH
    if not p.exists():
        raise PermissionError("no frozen candidate record; final read rejected")
    rec = json.loads(p.read_text())
    stored = rec.get("candidate_hash")
    recomputed = _canonical_hash(rec.get("candidate", {}))
    if stored != candidate_hash or recomputed != stored:
        raise PermissionError("candidate hash mismatch with frozen record; final read rejected")
    return rec


def milestone_read(
    track: str,
    candidate_hash: str,
    purpose: str,
    B: int = 5000,
    ledger_path: str | Path | None = None,
    evaluator_fn=None,
    require_freeze: bool = False,
    freeze_path: str | Path | None = None,
) -> dict:
    """Evaluator-only milestone read with pre-registered read budget (<=3).

    Appends the ledger record BEFORE ``evaluator_fn`` runs (so any oot flag
    read happens only after the ledger entry exists), checks the budget,
    requires a non-empty candidate_hash, and (for final tracks) validates the
    frozen candidate hash.  Returns a ledger record plus ``result`` (the
    aggregate-only return value of ``evaluator_fn`` if given).
    """
    if not track or not candidate_hash or not purpose:
        raise ValueError("track, candidate_hash and purpose are required")
    p = Path(ledger_path) if ledger_path is not None else LEDGER_PATH
    n = ledger_read_count(p)
    if n >= READ_BUDGET_MAX:
        raise BudgetExceededError(f"oot read budget exhausted: {n}/{READ_BUDGET_MAX} reads already logged")
    if require_freeze or str(track).lower() in FREEZE_FINAL_TRACKS:
        verify_frozen(candidate_hash, freeze_path=freeze_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "track": track,
        "candidate_hash": candidate_hash,
        "purpose": purpose,
        "aggregate_only": True,
        "read_index": n + 1,
        "budget_max": READ_BUDGET_MAX,
        "B": int(B),
    }
    with open(p, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    out = {"ledger": rec, "read_index": rec["read_index"], "aggregate_only": True}
    if evaluator_fn is not None:
        res = evaluator_fn()
        out["result"] = res
    return out
