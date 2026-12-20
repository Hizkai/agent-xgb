"""C4 / MODEL_1 · Strong-baseline feature engineering (campaign Round 1).

Label-free features built from the event caches (sample_id, ts, host, path)
for each split independently; vocabulary / IDF / SVD loadings are fit on the
TRAIN split events only (never on labels, never on test/oot events).

Feature classes (column prefixes):
  st_ : extended structural / behavioural features (B0 superset)
  ho_ : host features (full host count bag + top-N shares, IDF-weighted rare
        host summaries, unseen-host indicators, host token features,
        top-50 host transition bigrams, top-15 host co-occurrence)
  pa_ : path features (path structural, token share top-N, ROT13-decoded
        keyword indicators, token TF-IDF SVD, n-gram TF-IDF SVD)
  se_ : B1 scenario seed-rule features (re-used from agentxgb.baselines)
  cx_ : cross-window user features (optional, protocol-dependent; computed in
        model1_run.py from all three windows without labels)

Cache: .cache/campaign/model1_feats_<split>.parquet (gitignored).
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

from agentxgb import SEED, baselines as B, data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".cache" / "campaign"
FEATURE_VERSION = 1

ROT = str.maketrans(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "nopqrstuvwxyzabcdefghijklmNOPQRSTUVWXYZABCDEFGHIJKLM",
)
TLD_STOP = {"com", "org", "net", "www", "edu", "gov", "co", "uk", "us", "tv",
            "info", "biz", "io", "me", "ca", "de", "fr", "jp", "cn", "au"}
EXT_NAMES = ["php", "html", "aspx", "jsp", "asp", "htm"]

# label-free keyword dictionary (scenario vocabulary from DATA_SCHEMA; no flags)
KEYWORDS = [
    "keylog", "spyware", "webwatcher", "monitor", "job", "career", "hire",
    "resume", "dropbox", "upload", "share", "file", "wikileak", "assange",
    "leak", "usb", "email", "mail", "personal", "secret", "steal", "layoff",
    "resign", "quit", "salary", "backup", "cloud", "storage", "hack", "password",
]
N_TOKENS = 300
N_HOST_TOKENS = 50
N_BIGRAMS = 120
TOP_HOSTS_FOR_BIGRAMS = 50
N_COOC_HOSTS = 15


def _rot13(s: str) -> str:
    return s.translate(ROT)


# --------------------------------------------------------------------------
# path table (built from the union of unique paths in all splits; label-free)
# --------------------------------------------------------------------------
def _build_path_table(paths: list[str] | None = None) -> tuple[pl.DataFrame, list[str], dict[str, np.ndarray]]:
    if paths is None:
        paths = pl.concat([
            pl.scan_parquet(f".cache/events_{s}.parquet").select("path").unique().collect()
            for s in data.SPLITS
        ]).unique().sort("path")["path"].to_list()
    else:
        paths = sorted(set(paths))
    n = len(paths)
    depth = np.zeros(n, np.float32)
    plen = np.zeros(n, np.float32)
    digits = np.zeros(n, np.float32)
    maxrun = np.zeros(n, np.float32)
    numsuf = np.zeros(n, np.float32)
    title_toks = np.zeros(n, np.float32)
    ext = np.zeros((n, len(EXT_NAMES)), np.float32)
    kw = np.zeros((n, len(KEYWORDS)), np.float32)
    tok_lists: list[list[str]] = []
    for i, p in enumerate(paths):
        body = p.strip("/")
        parts = body.split("/")
        depth[i] = len(parts)
        plen[i] = len(p)
        ds = re.findall(r"\d+", p)
        digits[i] = sum(len(d) for d in ds)
        maxrun[i] = max((len(d) for d in ds), default=0)
        numsuf[i] = 1.0 if (parts and re.search(r"\d+\.[A-Za-z0-9]+$", parts[-1])) else 0.0
        title_toks[i] = len([t for t in re.findall(r"[A-Za-z]+", parts[0]) if len(t) >= 2])
        m = re.search(r"\.([A-Za-z0-9]+)$", p)
        e = m.group(1).lower() if m else ""
        if e in EXT_NAMES:
            ext[i, EXT_NAMES.index(e)] = 1.0
        base = re.sub(r"\.[A-Za-z0-9]+$", "", p)
        raw = re.findall(r"[a-z]+", base.lower())
        dec = _rot13(base).lower()
        dtoks = re.findall(r"[a-z]+", dec)
        toks = sorted({t for t in raw if len(t) >= 2} | {t for t in dtoks if len(t) >= 2})
        tok_lists.append(toks)
        text = base.lower() + " " + dec
        for j, k in enumerate(KEYWORDS):
            if k in text:
                kw[i, j] = 1.0
    tbl = pl.DataFrame({"path": paths, "tok_list": tok_lists})
    attrs = {
        "depth": depth, "plen": plen, "digits": digits, "maxrun": maxrun,
        "numsuf": numsuf, "title_toks": title_toks, "ext": ext, "kw": kw,
    }
    return tbl, paths, attrs


class PathIndex:
    """Path-level structures shared across splits (or a provided path list)."""

    def __init__(self, paths: list[str] | None = None):
        self.tbl, self.paths, self.attrs = _build_path_table(paths)
        self.path_to_idx = {p: i for i, p in enumerate(self.paths)}
        # full token vocab
        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        for i, toks in enumerate(self.tbl["tok_list"].to_list()):
            for t in toks:
                j = vocab.setdefault(t, len(vocab))
                rows.append(i)
                cols.append(j)
        self.tok_vocab = sorted(vocab, key=vocab.get)  # index-aligned with `cols`
        self.P_tok = sp.csr_matrix(
            (np.ones(len(rows), np.float32), (rows, cols)),
            shape=(len(self.paths), len(vocab)),
        )
        self.P_kw = sp.csr_matrix(self.attrs["kw"].astype(np.float32))


def _user_path_matrix(split: str, pidx: PathIndex, events=None) -> tuple[sp.csr_matrix, list[str]]:
    if events is None:
        ev = pl.scan_parquet(f".cache/events_{split}.parquet").select(["sample_id", "path"])
    else:
        ev = events.lazy() if isinstance(events, pl.DataFrame) else events
        ev = ev.select(["sample_id", "path"])
    up = ev.group_by(["sample_id", "path"]).len().collect()
    ids = sorted(up["sample_id"].unique().to_list())
    id_to_row = {s: i for i, s in enumerate(ids)}
    rows = np.fromiter((id_to_row[s] for s in up["sample_id"].to_list()), np.int32, up.height)
    cols = np.fromiter((pidx.path_to_idx[p] for p in up["path"].to_list()), np.int32, up.height)
    vals = up["len"].to_numpy().astype(np.float32)
    U = sp.csr_matrix((vals, (rows, cols)), shape=(len(ids), len(pidx.paths)))
    return U, ids


# --------------------------------------------------------------------------
# structural features (st_)
# --------------------------------------------------------------------------
def structural_features(split: str, events: pl.DataFrame | None = None) -> pd.DataFrame:
    t0 = time.time()
    lf = events.lazy() if events is not None else data.scan_events(split)
    evs = data.sessionize(lf)  # lazy: sample_id, ts, host, path, gap_s, session_id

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

    # hour distribution entropy + active hours
    hc = (
        evs.group_by(["sample_id", pl.col("ts").dt.hour().alias("hour")])
        .agg(pl.len().alias("n"))
        .collect()
    )
    hour_agg = (
        hc.with_columns((pl.col("n") / pl.col("n").sum().over("sample_id")).alias("p"))
        .group_by("sample_id")
        .agg(
            -(pl.col("p") * pl.col("p").log()).sum().alias("st_hour_entropy"),
            pl.len().alias("st_n_active_hours"),
        )
    )

    # day-level burst + weekday distribution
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

    # session-level burst
    sc = (
        evs.group_by(["sample_id", "session_id"]).agg(pl.len().alias("n")).collect()
    )
    sess_agg = sc.group_by("sample_id").agg(
        pl.col("n").max().alias("st_max_session_events"),
        (pl.col("n") == 1).mean().alias("st_single_event_session_frac"),
        pl.col("n").std().alias("st_std_session_events"),
    )

    # host concentration & revisit-day features
    hcn = (
        evs.group_by(["sample_id", "host"]).agg(pl.len().alias("n")).collect()
    )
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
    print(f"    struct {split}: {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


# --------------------------------------------------------------------------
# host features (ho_)
# --------------------------------------------------------------------------
class HostStats:
    """Train-fit host vocabulary / IDF / token / bigram structures."""

    def __init__(self, fit_events=None):
        if fit_events is None:
            hc = data.host_user_counts("train")  # sample_id, host, n_events, n_days, ...
        else:
            lf = fit_events.lazy() if isinstance(fit_events, pl.DataFrame) else fit_events
            hc = (lf.select(["sample_id", "host"]).group_by(["sample_id", "host"])
                  .agg(pl.len().alias("n_events")).collect())
        # user x host presence
        hc = hc.with_columns(pl.col("n_events").cast(pl.Float64))
        self.users_train = sorted(hc["sample_id"].unique().to_list())
        df = (
            hc.group_by("host")
            .agg(
                pl.col("sample_id").n_unique().alias("df"),
                pl.col("n_events").sum().alias("n_events"),
            )
            .sort(["df", "n_events", "host"], descending=[True, True, False])
        )
        self.host_rank = df["host"].to_list()
        self.df = dict(zip(df["host"].to_list(), df["df"].to_list()))
        self.n_users = len(self.users_train)
        self.idf = {
            h: float(math.log((self.n_users + 1) / (self.df[h] + 1)) + 1.0)
            for h in self.host_rank
        }
        self.idf_max = float(math.log(self.n_users + 1) + 1.0)
        self.top200 = self.host_rank[:200]
        self.tail = self.host_rank[200:]
        self.rare_hosts = {h for h, d in self.df.items() if d <= 20}
        self.singleton_hosts = {h for h, d in self.df.items() if d <= 5}
        self.all_hosts = set(self.host_rank)

        # host token vocabulary (train only)
        host_tokens: dict[str, set[str]] = {}
        for h in self.host_rank:
            toks = {t for t in re.split(r"[^a-z0-9]+", h.lower())
                    if len(t) >= 3 and t not in TLD_STOP and not t.isdigit()}
            host_tokens[h] = toks
        # user x host binary matrix
        u2i = {u: i for i, u in enumerate(self.users_train)}
        h2j = {h: j for j, h in enumerate(self.host_rank)}
        rows = np.fromiter((u2i[u] for u in hc["sample_id"].to_list()), np.int32, hc.height)
        cols = np.fromiter((h2j[h] for h in hc["host"].to_list()), np.int32, hc.height)
        Hbin = sp.csr_matrix((np.ones(hc.height, np.float32), (rows, cols)),
                             shape=(len(self.users_train), len(self.host_rank)))
        tok_v = sorted({t for ts in host_tokens.values() for t in ts})
        t2j = {t: j for j, t in enumerate(tok_v)}
        tr, tc = [], []
        for h, toks in host_tokens.items():
            j = h2j[h]
            for t in toks:
                tr.append(j)
                tc.append(t2j[t])
        Htok = sp.csr_matrix((np.ones(len(tr), np.float32), (tr, tc)),
                             shape=(len(self.host_rank), len(tok_v)))
        tok_df = np.asarray((Hbin @ Htok > 0).sum(axis=0)).ravel()
        order = sorted(range(len(tok_v)), key=lambda k: (-tok_df[k], tok_v[k]))[:N_HOST_TOKENS]
        self.host_tok_names = [tok_v[k] for k in order]
        self.Htok_sel = Htok[:, order].toarray().astype(np.float32)  # host x token

        # transition bigram vocabulary from the fit event frame (or train cache)
        if fit_events is None:
            ev = pl.scan_parquet(".cache/events_train.parquet").select(["sample_id", "ts", "host"])
        else:
            ev = fit_events.lazy() if isinstance(fit_events, pl.DataFrame) else fit_events
            ev = ev.select(["sample_id", "ts", "host"])
        tr_ev = (
            ev.sort(["sample_id", "ts"])
            .with_columns(pl.col("host").shift(1).over("sample_id").alias("prev"))
            .filter(pl.col("prev").is_not_null())
            .collect()
        )
        top_h = self.host_rank[:TOP_HOSTS_FOR_BIGRAMS]
        tr_ev = tr_ev.filter(pl.col("host").is_in(top_h) & pl.col("prev").is_in(top_h))
        pairs = tr_ev.group_by(["sample_id", "prev", "host"]).agg(pl.len().alias("n"))
        pdf = (
            pairs.group_by(["prev", "host"])
            .agg(pl.col("sample_id").n_unique().alias("u_df"), pl.col("n").sum().alias("tot"))
            .sort(["u_df", "tot", "prev", "host"], descending=[True, True, False, False])
            .head(N_BIGRAMS)
        )
        self.bigrams = [(r["prev"], r["host"]) for r in pdf.to_dicts()]
        self.bigram_set = set(self.bigrams)
        self.top_hosts_bigram = set(top_h)
        print(f"    host stats: {len(self.host_rank)} hosts, {len(self.host_tok_names)} tokens, "
              f"{len(self.bigrams)} bigrams", flush=True)


def host_features(split: str, hs: HostStats, pidx: PathIndex | None = None, events=None) -> pd.DataFrame:
    t0 = time.time()
    if events is None:
        ev = pl.scan_parquet(f".cache/events_{split}.parquet").select(["sample_id", "ts", "host"])
    else:
        ev = events.lazy() if isinstance(events, pl.DataFrame) else events
        ev = ev.select(["sample_id", "ts", "host"])
    ids = sorted(ev.select("sample_id").unique().collect()["sample_id"].to_list())
    n = len(ids)
    id_to_row = {s: i for i, s in enumerate(ids)}

    # dense user x host count matrix (train hosts only)
    hc = ev.group_by(["sample_id", "host"]).agg(pl.len().alias("n")).collect()
    h2j = {h: j for j, h in enumerate(hs.host_rank)}
    rows = np.fromiter((id_to_row[s] for s in hc["sample_id"].to_list()), np.int32, hc.height)
    cols = np.fromiter((h2j.get(h, -1) for h in hc["host"].to_list()), np.int32, hc.height)
    vals = hc["n"].to_numpy().astype(np.float32)
    keep = cols >= 0
    H = np.zeros((n, len(hs.host_rank)), np.float32)
    np.add.at(H, (rows[keep], cols[keep]), vals[keep])

    # unseen hosts (not in train host vocab) from events
    unseen_df = (
        ev.filter(~pl.col("host").is_in(list(hs.all_hosts)))
        .group_by("sample_id").agg(pl.len().alias("unseen_n")).collect()
    )
    unseen_n = np.zeros(n, np.float32)
    if unseen_df.height:
        for r in unseen_df.to_dicts():
            unseen_n[id_to_row[r["sample_id"]]] = r["unseen_n"]
    n_events = H.sum(axis=1) + unseen_n

    host_names = hs.host_rank
    cols_out: dict[str, np.ndarray] = {}

    # full host count bag (log1p) + top-200 share
    counts = H / np.maximum(n_events[:, None], 1.0)
    for j, h in enumerate(host_names):
        cols_out[f"ho_cnt_{h}"] = np.log1p(H[:, j])
    for h in hs.top200:
        j = h2j[h]
        cols_out[f"ho_share_{h}"] = counts[:, j]

    # aggregate host features
    idf_vec = np.array([hs.idf[h] for h in host_names], np.float32)
    mask_present = H > 0
    present_n = mask_present.sum(axis=1)
    cols_out["ho_n_hosts_present"] = present_n.astype(np.float32)
    cols_out["ho_tail_event_count"] = np.log1p(H[:, 200:].sum(axis=1))
    cols_out["ho_tail_event_frac"] = H[:, 200:].sum(axis=1) / np.maximum(n_events, 1.0)
    cols_out["ho_top200_event_frac"] = H[:, :200].sum(axis=1) / np.maximum(n_events, 1.0)
    rare_idx = np.array([j for j, h in enumerate(host_names) if h in hs.rare_hosts], np.int32)
    sing_idx = np.array([j for j, h in enumerate(host_names) if h in hs.singleton_hosts], np.int32)
    cols_out["ho_rare_host_count"] = (H[:, rare_idx] > 0).sum(axis=1).astype(np.float32)
    cols_out["ho_rare_event_frac"] = H[:, rare_idx].sum(axis=1) / np.maximum(n_events, 1.0)
    cols_out["ho_singleton_host_count"] = (H[:, sing_idx] > 0).sum(axis=1).astype(np.float32)
    cols_out["ho_singleton_event_frac"] = H[:, sing_idx].sum(axis=1) / np.maximum(n_events, 1.0)
    cols_out["ho_unseen_host_count"] = (unseen_n > 0).astype(np.float32)
    cols_out["ho_unseen_event_frac"] = unseen_n / np.maximum(n_events + unseen_n, 1.0)
    # idf-weighted summaries
    idf_share = (H * idf_vec[None, :]).sum(axis=1) / np.maximum(n_events, 1.0)
    idf_mean = np.where(mask_present, idf_vec[None, :], 0.0).sum(axis=1) / np.maximum(present_n, 1)
    idf_max = np.where(mask_present, idf_vec[None, :], 0.0).max(axis=1)
    idf_min = np.where(mask_present, idf_vec[None, :], np.inf).min(axis=1)
    idf_min[~np.isfinite(idf_min)] = 0.0
    cols_out["ho_idf_share"] = idf_share
    cols_out["ho_idf_mean_present"] = idf_mean
    cols_out["ho_idf_max"] = idf_max
    cols_out["ho_idf_min"] = idf_min
    cols_out["ho_log_idf_share"] = np.log1p(idf_share)

    # host token shares
    tok_events = H @ hs.Htok_sel  # n x T
    for k, tname in enumerate(hs.host_tok_names):
        cols_out[f"ho_tok_{tname}"] = tok_events[:, k] / np.maximum(n_events, 1.0)
    cols_out["ho_tok_hit_count"] = (tok_events > 0).sum(axis=1).astype(np.float32)

    # top-15 host co-occurrence: min(share_a, share_b)
    top15 = host_names[:N_COOC_HOSTS]
    for a in range(len(top15)):
        ja = h2j[top15[a]]
        for b in range(a + 1, len(top15)):
            jb = h2j[top15[b]]
            cols_out[f"ho_cooc_{a}_{b}"] = np.minimum(counts[:, ja], counts[:, jb])

    # transition bigrams among top-50 hosts
    tr = (
        ev.sort(["sample_id", "ts"])
        .with_columns(pl.col("host").shift(1).over("sample_id").alias("prev"))
        .filter(pl.col("prev").is_not_null()
                & pl.col("host").is_in(hs.host_rank[:TOP_HOSTS_FOR_BIGRAMS])
                & pl.col("prev").is_in(hs.host_rank[:TOP_HOSTS_FOR_BIGRAMS]))
        .collect()
    )
    if tr.height:
        tr = tr.with_columns(
            (pl.col("prev") + "||" + pl.col("host")).alias("pair")
        )
        pc = tr.group_by(["sample_id", "pair"]).agg(pl.len().alias("n"))
        # build dense for selected bigrams
        pair_to_col = {p: j for j, p in enumerate(hs.bigrams)}
        pr = np.fromiter((id_to_row[s] for s in pc["sample_id"].to_list()), np.int32, pc.height)
        pcol = np.fromiter((pair_to_col.get(p, -1) for p in pc["pair"].to_list()), np.int32, pc.height)
        pv = pc["n"].to_numpy().astype(np.float32)
        kb = pcol >= 0
        Bmat = np.zeros((n, len(hs.bigrams)), np.float32)
        np.add.at(Bmat, (pr[kb], pcol[kb]), pv[kb])
        for j, (a, b) in enumerate(hs.bigrams):
            cols_out[f"ho_bg_{j}"] = np.log1p(Bmat[:, j])
        # aggregates on all filtered top-50 transitions
        self_frac = np.zeros(n, np.float32)
        tot_tr = np.zeros(n, np.float32)
        n_pairs = np.zeros(n, np.float32)
        agg = (
            tr.group_by("sample_id")
            .agg(
                pl.len().alias("tot"),
                (pl.col("prev") == pl.col("host")).mean().alias("self_frac"),
                pl.col("pair").n_unique().alias("n_pairs"),
            )
        )
        for r in agg.to_dicts():
            i = id_to_row[r["sample_id"]]
            tot_tr[i] = r["tot"]
            self_frac[i] = r["self_frac"]
            n_pairs[i] = r["n_pairs"]
        cols_out["ho_bg_self_frac"] = self_frac
        cols_out["ho_bg_top50_transition_count"] = np.log1p(tot_tr)
        cols_out["ho_bg_n_distinct_pairs"] = np.log1p(n_pairs)
        # pair-count concentration (top bigram share among restricted transitions)
        top_pair_share = np.zeros(n, np.float32)
        if Bmat.shape[1]:
            top_pair_share = Bmat.sum(axis=1) / np.maximum(tot_tr, 1.0)
        cols_out["ho_bg_vocab_frac"] = top_pair_share
    else:
        for j in range(len(hs.bigrams)):
            cols_out[f"ho_bg_{j}"] = np.zeros(n, np.float32)

    out = pd.DataFrame(cols_out, index=ids)
    out.index.name = "sample_id"
    out = out.astype(np.float32)
    print(f"    host {split}: {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


# --------------------------------------------------------------------------
# path features (pa_)
# --------------------------------------------------------------------------
class PathStats:
    def __init__(self, pidx: PathIndex, fit_events=None):
        self.pidx = pidx
        self.fit_events = fit_events
        # fit-domain user-path matrix
        U, ids = _user_path_matrix("train", pidx, events=fit_events)
        n_users = U.shape[0]
        self.users_train = ids
        # token df over users
        tok_user = U @ pidx.P_tok  # csr n_users x V (counts)
        df = np.asarray((tok_user > 0).sum(axis=0)).ravel()
        order = np.argsort(-df, kind="stable")
        self.vocab = pidx.tok_vocab
        max_df = int(0.9 * n_users)
        sel = [int(j) for j in order if 3 <= df[j] <= max_df][:N_TOKENS]
        self.tok_sel_idx = np.array(sel, np.int32)
        self.tok_sel_names = [self.vocab[j] for j in sel]
        self.tok_sel_df = df[sel]
        self.df_all = df
        self.idf_all = np.log((1.0 + n_users) / (1.0 + df.astype(np.float64))) + 1.0
        self.P_tok_sel = pidx.P_tok[:, self.tok_sel_idx]
        # SVD on token TF-IDF (fit on train)
        self._fit_svd(tok_user, n_users, n_comp=48, tag="tok")
        # n-gram TF-IDF SVD: 4-grams of decoded path content
        self._build_ngram_svd(pidx, fit_events=fit_events)

    def _tfidf(self, U, P, idf, n_users):
        X = (U @ P).astype(np.float64)
        X.data = np.log1p(X.data)
        X = X @ sp.diags(idf)
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        X = sp.diags(1.0 / norms) @ X
        return X.tocsr()

    def _fit_svd(self, tf_train, n_users, n_comp, tag):
        X = tf_train.astype(np.float64)
        X.data = np.log1p(X.data)
        X = X @ sp.diags(self.idf_all)
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        X = sp.diags(1.0 / norms) @ X
        svd = TruncatedSVD(n_components=n_comp, random_state=SEED, n_iter=7)
        svd.fit(X)
        setattr(self, f"svd_{tag}", svd)
        if tag == "tok":
            self.tok_idf = self.idf_all
        print(f"    path SVD[{tag}]: {X.shape} -> {n_comp} comps, "
              f"evr={svd.explained_variance_ratio_.sum():.3f}", flush=True)

    def _build_ngram_svd(self, pidx: PathIndex, fit_events=None):
        paths = pidx.paths
        ng_vocab: dict[str, int] = {}
        rows, cols = [], []
        for i, p in enumerate(paths):
            base = re.sub(r"\.[A-Za-z0-9]+$", "", p)
            dec = _rot13(base).lower()
            ngs = set()
            for run in re.findall(r"[a-z]+", dec):
                if len(run) >= 4:
                    for k in range(len(run) - 3):
                        ngs.add(run[k:k + 4])
            for g in ngs:
                j = ng_vocab.setdefault(g, len(ng_vocab))
                rows.append(i)
                cols.append(j)
        P_ng = sp.csr_matrix(
            (np.ones(len(rows), np.float32), (rows, cols)),
            shape=(len(paths), len(ng_vocab)),
        )
        self.pidx.P_ng = P_ng
        self.ng_vocab = sorted(ng_vocab, key=ng_vocab.get)
        U, _ = _user_path_matrix("train", pidx, events=fit_events)
        nu = U.shape[0]
        ng_user = U @ P_ng
        df = np.asarray((ng_user > 0).sum(axis=0)).ravel()
        max_df = int(0.9 * nu)
        keep = np.where((df >= 5) & (df <= max_df))[0]
        P_ng_sel = P_ng[:, keep]
        df_sel = df[keep]
        idf = np.log((1.0 + nu) / (1.0 + df_sel.astype(np.float64))) + 1.0
        self.P_ng_sel = P_ng_sel
        self.idf_ng = idf
        X = (U @ P_ng_sel).astype(np.float64)
        X.data = np.log1p(X.data)
        X = X @ sp.diags(idf)
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        X = sp.diags(1.0 / norms) @ X
        svd = TruncatedSVD(n_components=32, random_state=SEED, n_iter=7)
        svd.fit(X)
        self.svd_ng = svd
        print(f"    path SVD[ng4]: {X.shape} -> 32 comps, "
              f"evr={svd.explained_variance_ratio_.sum():.3f}", flush=True)

    def transform_svd(self, U, kind: str, n_comp: int) -> np.ndarray:
        pidx = self.pidx
        if kind == "tok":
            X = (U @ pidx.P_tok).astype(np.float64)
            X.data = np.log1p(X.data)
            X = X @ sp.diags(self.tok_idf)
            norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
            norms[norms == 0] = 1.0
            X = sp.diags(1.0 / norms) @ X
            return getattr(self, "svd_tok").transform(X).astype(np.float32)
        X = (U @ self.P_ng_sel).astype(np.float64)
        X.data = np.log1p(X.data)
        X = X @ sp.diags(self.idf_ng)
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        X = sp.diags(1.0 / norms) @ X
        return self.svd_ng.transform(X).astype(np.float32)


def path_features(split: str, pstats: PathStats, events=None) -> pd.DataFrame:
    t0 = time.time()
    pidx = pstats.pidx
    U, ids = _user_path_matrix(split, pidx, events=events)
    n = U.shape[0]
    n_events = np.asarray(U.sum(axis=1)).ravel()
    cols_out: dict[str, np.ndarray] = {}

    # structural weighted means
    attrs = pidx.attrs
    for name in ["depth", "plen", "digits", "maxrun", "numsuf", "title_toks"]:
        v = np.asarray(U @ attrs[name]).ravel() / np.maximum(n_events, 1.0)
        cols_out[f"pa_mean_{name}"] = v.astype(np.float32)
    ext = np.asarray(U @ attrs["ext"]) / np.maximum(n_events[:, None], 1.0)
    for j, e in enumerate(EXT_NAMES):
        cols_out[f"pa_ext_{e}_frac"] = ext[:, j].astype(np.float32)

    # path concentration
    Ubin = (U > 0).astype(np.float32)
    n_paths = np.asarray(Ubin.sum(axis=1)).ravel()
    cols_out["pa_n_unique_paths"] = n_paths.astype(np.float32)
    cols_out["pa_path_repeat_frac"] = 1.0 - n_paths / np.maximum(n_events, 1.0)
    max_cnt = np.asarray(U.max(axis=1).todense()).ravel()
    cols_out["pa_top1_path_share"] = max_cnt / np.maximum(n_events, 1.0)
    # path entropy
    data = U.data
    row_n = np.repeat(n_events, np.diff(U.indptr))
    p = data / np.maximum(row_n, 1.0)
    ent = -p * np.log(np.maximum(p, 1e-12))
    ent_sum = np.add.reduceat(ent, U.indptr[:-1]) if U.nnz else np.zeros(n)
    # reduceat with empty rows returns wrong; fix empty rows
    empty = np.diff(U.indptr) == 0
    ent_sum = np.asarray(ent_sum).ravel()
    ent_sum[empty] = 0.0
    cols_out["pa_path_entropy"] = ent_sum.astype(np.float32)

    # keyword shares
    kw_ev = (U @ pidx.P_kw).toarray()  # n x K
    kw_share = kw_ev / np.maximum(n_events[:, None], 1.0)
    for j, kw in enumerate(KEYWORDS):
        cols_out[f"pa_kw_{kw}"] = kw_share[:, j].astype(np.float32)
    cols_out["pa_kw_any_frac"] = (kw_ev > 0).any(axis=1).astype(np.float32)
    cols_out["pa_kw_distinct_count"] = (kw_ev > 0).sum(axis=1).astype(np.float32)

    # token share features (top-N vocab)
    tok_ev = np.asarray((U @ pstats.P_tok_sel).todense())
    tok_share = tok_ev / np.maximum(n_events[:, None], 1.0)
    for k, name in enumerate(pstats.tok_sel_names):
        cols_out[f"pa_tok_{name}"] = tok_share[:, k].astype(np.float32)
    cols_out["pa_tok_distinct"] = (tok_ev > 0).sum(axis=1).astype(np.float32)
    # entropy over selected token shares
    tp = tok_share
    cols_out["pa_tok_entropy"] = (-tp * np.log(np.maximum(tp, 1e-12))).sum(axis=1).astype(np.float32)

    # token tfidf aggregates (selected vocab)
    idf_sel = pstats.idf_all[pstats.tok_sel_idx].astype(np.float32)
    tfidf_sel = tok_share * idf_sel[None, :]
    cols_out["pa_tok_tfidf_sum"] = tfidf_sel.sum(axis=1).astype(np.float32)
    cols_out["pa_tok_tfidf_max"] = tfidf_sel.max(axis=1).astype(np.float32)
    cols_out["pa_tok_tfidf_mean"] = tfidf_sel.mean(axis=1).astype(np.float32)
    cols_out["pa_tok_tfidf_l2"] = np.sqrt((tfidf_sel ** 2).sum(axis=1)).astype(np.float32)

    # SVD components
    svd_tok = pstats.transform_svd(U, "tok", 48)
    for k in range(svd_tok.shape[1]):
        cols_out[f"pa_toksvd_{k}"] = svd_tok[:, k]
    svd_ng = pstats.transform_svd(U, "ng", 32)
    for k in range(svd_ng.shape[1]):
        cols_out[f"pa_ngsvd_{k}"] = svd_ng[:, k]

    out = pd.DataFrame(cols_out, index=ids)
    out.index.name = "sample_id"
    out = out.astype(np.float32)
    print(f"    path {split}: {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


# --------------------------------------------------------------------------
# full build + cache
# --------------------------------------------------------------------------
def _cache_path(split: str) -> Path:
    return CACHE_DIR / f"model1_feats_{split}.parquet"


def build_split(split: str, pidx: PathIndex, hs: HostStats, pstats: PathStats) -> pd.DataFrame:
    st = structural_features(split)
    ho = host_features(split, hs, pidx)
    pa = path_features(split, pstats)
    se = B.seed_rule_features(split).astype(np.float32)
    se.columns = [f"se_{c}" for c in se.columns]
    df = st.join(ho, how="left").join(pa, how="left").join(se, how="left")
    df = df.sort_index()
    df.index.name = "sample_id"
    return df.astype(np.float32)


def build_all(force: bool = False) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / "model1_feats_meta.json"
    ok = not force and meta_path.exists() and all(_cache_path(s).exists() for s in data.SPLITS)
    if ok:
        meta = json.loads(meta_path.read_text())
        if meta.get("feature_version") != FEATURE_VERSION:
            ok = False
    if ok:
        out = {}
        for s in data.SPLITS:
            df = pd.read_parquet(_cache_path(s))
            df = df.set_index("sample_id")
            out[s] = df.astype(np.float32)
        print(f"loaded cached features in {time.time()-t0:.1f}s", flush=True)
        return out

    print("[features] building path table & train-only stats ...", flush=True)
    pidx = PathIndex()
    hs = HostStats()
    pstats = PathStats(pidx)
    out = {}
    for s in data.SPLITS:
        print(f"[features] {s} ...", flush=True)
        out[s] = build_split(s, pidx, hs, pstats)
        out[s].reset_index().to_parquet(_cache_path(s), index=False)
    meta = {
        "feature_version": FEATURE_VERSION,
        "n_features": {s: int(out[s].shape[1]) for s in out},
        "n_rows": {s: int(out[s].shape[0]) for s in out},
        "classes": {
            "struct": int(sum(c.startswith("st_") for c in out["train"].columns)),
            "host": int(sum(c.startswith("ho_") for c in out["train"].columns)),
            "path": int(sum(c.startswith("pa_") for c in out["train"].columns)),
            "seed": int(sum(c.startswith("se_") for c in out["train"].columns)),
        },
        "path_svd_tok_evr": float(pstats.svd_tok.explained_variance_ratio_.sum()),
        "path_svd_ng_evr": float(pstats.svd_ng.explained_variance_ratio_.sum()),
        "path_token_vocab_size": len(pidx.tok_vocab),
        "path_token_sel": int(len(pstats.tok_sel_names)),
        "host_token_sel": hs.host_tok_names,
        "n_bigrams": len(hs.bigrams),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[features] done in {time.time()-t0:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    build_all(force=args.force)
