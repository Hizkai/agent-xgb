"""Feature builders for PROTOCOL_V2.1 baseline freeze (C4 Round 2).

Pre-registered baseline family:
  B0  (22 structural, W1 exact)          -> agentxgb.baselines.structural_features
  B1  (B0 + 20 seed rules, W1 exact)     -> agentxgb.baselines.seed_rule_features
  B2b (B0 + Top-200 host counts)         -> host vocab fit on the fit domain only
  B2c (B0 + B1 + Top-200 host counts)    -> union of B0/B1/B2b
  B2ch (B2c + §3.5 as-of history block)  -> HistoryBuilder below (fold-local vocab)
  B2c-tuned (B2c features + D1-selected XGB grid)
  B3  (B0 + W3 seed taxonomy 292 cols)   -> historical reference only

HistoryBuilder is an efficient, fold-local-vocab builder of the PROTOCOL_V2
§3.5 template (current/history per-window stats, B1 fracs, per-history-window
host-bag counts, cross-window diffs/ratios/new-host/similarity, B1 trajectory,
90-day half-life recency-weighted host counts for top-20 vocab hosts).
It is strictly as-of: row (u, w) only uses windows <= w, history = strictly
earlier windows.  No label is read anywhere in this module.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from agentxgb import baselines as B, campaign as C, data, features as F, taxonomy as tx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE = PROJECT_ROOT / ".cache" / "campaign_v2"

LAG_BASE_COLS = ["n_events", "n_active_days", "event_rate", "night_frac",
                 "weekend_frac", "host_entropy", "top1_host_share", "b1_any_frac"] + \
                [f"b1_{k}_frac" for k in B.B1_CATEGORIES]
CATS = list(B.B1_CATEGORIES.keys())


def _events_with_window(windows=("train", "test"), one_split=None) -> pl.DataFrame:
    frames = []
    for w in windows:
        ev = data.scan_events(w).select(["sample_id", "ts", "host", "path"]).collect()
        frames.append(ev.with_columns(pl.lit(w).alias("window")))
    return pl.concat(frames, how="vertical")


class HistoryBuilder:
    """Strictly as-of history feature builder with fold-local vocab support."""

    def __init__(self, events: pl.DataFrame, windows=("train", "test", "oot"),
                 window_end: dict[str, str] | None = None,
                 window_days: dict[str, int] | None = None):
        self.windows = [w for w in windows if w in set(events["window"].unique().to_list())]
        self.order = {w: i for i, w in enumerate(self.windows)}
        self.window_end = window_end or {w: C.WINDOW_END[w] for w in self.windows}
        self.window_days = window_days or {w: C.WINDOW_DAYS.get(w, 1) for w in self.windows}
        ev = events.filter(pl.col("window").is_in(self.windows))
        self.hosts = sorted(ev["host"].unique().to_list())
        self.host_to_col = {h: j for j, h in enumerate(self.hosts)}
        base = C._per_window_table(ev, [])
        self.base = base
        self.base_lookup = {(str(r["window"]), str(r["sample_id"])): r
                            for _, r in base.iterrows()}
        keys = [(str(r["window"]), str(r["sample_id"])) for _, r in base.iterrows()]
        self.keys = keys
        self.key_to_row = {k: i for i, k in enumerate(keys)}
        # dense event counts per (window, sample_id) x all hosts
        hc = ev.group_by(["window", "sample_id", "host"]).agg(pl.len().alias("n"))
        hp = hc.to_pandas()
        piv = hp.pivot_table(index=["window", "sample_id"], columns="host", values="n",
                             fill_value=0.0) if len(hp) else pd.DataFrame()
        mi = pd.MultiIndex.from_tuples(keys, names=["window", "sample_id"])
        if len(hp):
            piv = piv.reindex(columns=self.hosts, fill_value=0.0).reindex(mi).fillna(0.0)
        else:
            piv = pd.DataFrame(0.0, index=mi, columns=self.hosts)
        self.dense = piv.astype(np.float32).to_numpy()
        # decay-weighted host counts relative to each window end (90-day half-life)
        cut_epoch = {}
        for w in self.windows:
            dt = datetime.strptime(self.window_end[w] + " 23:59:59", "%Y-%m-%d %H:%M:%S")
            cut_epoch[w] = float(dt.timestamp())
        ev2 = ev.with_columns(
            pl.col("window").replace_strict(cut_epoch, return_dtype=pl.Float64).alias("_wend_f"),
            pl.col("ts").dt.epoch("s").cast(pl.Float64).alias("_ts_s"),
        ).with_columns(
            (-math.log(2.0) * (pl.col("_wend_f") - pl.col("_ts_s")) / (90.0 * 86400.0)).exp().alias("_decay")
        )
        hd = ev2.group_by(["window", "sample_id", "host"]).agg(pl.col("_decay").sum().alias("d"))
        hp2 = hd.to_pandas()
        if len(hp2):
            pivd = hp2.pivot_table(index=["window", "sample_id"], columns="host", values="d",
                                   fill_value=0.0).reindex(columns=self.hosts, fill_value=0.0).reindex(mi).fillna(0.0)
        else:
            pivd = pd.DataFrame(0.0, index=mi, columns=self.hosts)
        self.decay = pivd.astype(np.float32).to_numpy()
        self._presence = self.dense > 0
        self._window_end_dt = {w: datetime.strptime(self.window_end[w], "%Y-%m-%d")
                               for w in self.windows}
        self._row_cache: dict[tuple[str, str], dict] = {}

    def _hist_windows_for(self, u: str, w: str) -> list[str]:
        ow = self.order[w]
        return [hw for hw in self.windows if self.order[hw] < ow and (hw, u) in self.base_lookup]

    def _row_precompute(self, u: str, w: str) -> dict:
        key = (u, w)
        if key in self._row_cache:
            return self._row_cache[key]
        cur = self.base_lookup.get((w, u))
        hist = sorted(self._hist_windows_for(u, w), key=lambda hw: self.order[hw], reverse=True)
        out = {"u": u, "w": w, "hist": hist, "cur": cur}
        # base history features (non-vocab)
        out["window_days"] = float(self.window_days.get(w, np.nan))
        out["hist_n_windows"] = float(len(hist))
        for lag in (1, 2):
            if len(hist) >= lag:
                h = self.base_lookup[(hist[lag - 1], u)]
                for c in LAG_BASE_COLS:
                    out[f"hist{lag}_{c}"] = float(h[c])
            else:
                for c in LAG_BASE_COLS:
                    out[f"hist{lag}_{c}"] = np.nan
        if hist:
            out["hist_n_events_sum"] = float(sum(float(self.base_lookup[(hw, u)]["n_events"]) for hw in hist))
            for metric in ("event_rate", "night_frac", "weekend_frac", "b1_any_frac"):
                harr = np.array([float(self.base_lookup[(hw, u)][metric]) for hw in hist])
                hmean = float(harr.mean())
                out[f"hist_mean_{metric}"] = hmean
                cur_v = float(cur[metric]) if cur is not None else np.nan
                out[f"diff_cur_minus_hist_{metric}"] = cur_v - hmean if not np.isnan(cur_v) else np.nan
                out[f"ratio_cur_over_hist_{metric}"] = (cur_v / hmean if hmean > 0 and not np.isnan(cur_v)
                                                         else np.nan)
        else:
            out["hist_n_events_sum"] = 0.0
            for metric in ("event_rate", "night_frac", "weekend_frac", "b1_any_frac"):
                out[f"hist_mean_{metric}"] = np.nan
                out[f"diff_cur_minus_hist_{metric}"] = np.nan
                out[f"ratio_cur_over_hist_{metric}"] = np.nan
        # new hosts / jaccard (all-host sets)
        cur_idx = self.key_to_row.get((w, u))
        if cur_idx is not None:
            cur_b = self._presence[cur_idx]
            h_idx = [self.key_to_row[(hw, u)] for hw in hist if (hw, u) in self.key_to_row]
            if h_idx:
                hb = self._presence[h_idx].any(axis=0)
                inter = int(np.logical_and(cur_b, hb).sum())
                union = int(np.logical_or(cur_b, hb).sum())
                ncur = int(cur_b.sum())
                out["new_host_count"] = float(ncur - inter)
                out["new_host_frac"] = float((ncur - inter) / ncur) if ncur else np.nan
                out["host_jaccard_hist"] = float(inter / union) if union else 0.0
            else:
                out["new_host_count"] = np.nan
                out["new_host_frac"] = np.nan
                out["host_jaccard_hist"] = np.nan
        else:
            out["new_host_count"] = np.nan
            out["new_host_frac"] = np.nan
            out["host_jaccard_hist"] = np.nan
        # scenario trajectory per B1 category
        for cat in CATS:
            seq = []
            for hw in WINDOWS_ORDER(self.windows):
                if self.order[hw] > self.order[w]:
                    continue
                r = self.base_lookup.get((hw, u))
                if r is not None and int(r[f"b1_{cat}_hit"]) > 0:
                    seq.append(self.order[hw])
            out[f"first_window_idx_{cat}"] = float(min(seq)) if seq else np.nan
            out[f"n_windows_hit_{cat}"] = float(len(seq))
        # precompute combined decay vector across windows <= w (row -> all hosts)
        dec_vec = np.zeros(len(self.hosts), dtype=np.float32)
        for hw in WINDOWS_ORDER(self.windows):
            if self.order[hw] > self.order[w]:
                continue
            idx = self.key_to_row.get((hw, u))
            if idx is None:
                continue
            days = (self._window_end_dt[w] - self._window_end_dt[hw]).days
            factor = float(0.5 ** (max(days, 0) / 90.0))
            dec_vec += self.decay[idx] * factor
        out["_decay_vec"] = dec_vec
        out["_decay_total"] = float(dec_vec.sum())
        out["_hist_dense_idx"] = [self.key_to_row[(hw, u)] for hw in hist if (hw, u) in self.key_to_row]
        out["_cur_dense_idx"] = cur_idx
        self._row_cache[key] = out
        return out

    def transform(self, rows: list[tuple[str, str]], vocab: list[str], recency_hosts: int = 20,
                  row_keys: list[str] | None = None) -> pd.DataFrame:
        """History block for rows ``(sample_id, window)`` under a given vocab."""
        vocab = list(vocab)
        rec_hosts = vocab[:recency_hosts]
        vidx = np.array([self.host_to_col[h] for h in vocab], dtype=np.int32) if vocab else np.array([], np.int32)
        ridx = [self.host_to_col[h] for h in rec_hosts]
        hist_hostbag_cols = [f"hist1_hostbag_{h}" for h in vocab] + [f"hist2_hostbag_{h}" for h in vocab]
        base_cols = ["window_days", "hist_n_windows", "hist_n_events_sum"] + \
                    [f"hist{lag}_{c}" for lag in (1, 2) for c in LAG_BASE_COLS] + \
                    [f"hist_mean_{m}" for m in ("event_rate", "night_frac", "weekend_frac", "b1_any_frac")] + \
                    [f"diff_cur_minus_hist_{m}" for m in ("event_rate", "night_frac", "weekend_frac", "b1_any_frac")] + \
                    [f"ratio_cur_over_hist_{m}" for m in ("event_rate", "night_frac", "weekend_frac", "b1_any_frac")] + \
                    ["new_host_count", "new_host_frac", "host_jaccard_hist", "host_bag_cos_hist"] + \
                    [f"first_window_idx_{c}" for c in CATS] + [f"n_windows_hit_{c}" for c in CATS] + \
                    [f"rec_host_{h}" for h in rec_hosts] + ["rec_decayed_events", "rec_decayed_host_entropy"]
        out = []
        for i, (u, w) in enumerate(rows):
            rc = self._row_precompute(u, w)
            rec = {c: rc.get(c, np.nan) for c in base_cols if c not in hist_hostbag_cols}
            # history hostbag counts
            hrows = rc["_hist_dense_idx"]
            for lag in (1, 2):
                if len(hrows) >= lag and len(vidx):
                    vec = self.dense[hrows[lag - 1]][vidx]
                    for h, val in zip(vocab, vec):
                        rec[f"hist{lag}_hostbag_{h}"] = float(val)
                else:
                    for h in vocab:
                        rec[f"hist{lag}_hostbag_{h}"] = 0.0
            # host bag cosine vs history mean (vocab columns)
            if rc["_cur_dense_idx"] is not None and len(hrows) and len(vidx):
                cv = self.dense[rc["_cur_dense_idx"]][vidx].astype(float)
                hv = self.dense[hrows][:, vidx].astype(float).mean(axis=0)
                nc, nh = np.linalg.norm(cv), np.linalg.norm(hv)
                rec["host_bag_cos_hist"] = float(np.dot(cv, hv) / (nc * nh)) if nc > 0 and nh > 0 else np.nan
            else:
                rec["host_bag_cos_hist"] = np.nan
            # recency-weighted host counts
            dv = rc["_decay_vec"]
            rec["rec_decayed_events"] = rc["_decay_total"]
            if ridx:
                vals = dv[ridx].astype(float)
                for h, val in zip(rec_hosts, vals):
                    rec[f"rec_host_{h}"] = float(val)
                tot = vals.sum()
                if tot > 0:
                    p = vals / tot
                    p = p[p > 0]
                    rec["rec_decayed_host_entropy"] = float(-(p * np.log(p)).sum())
                else:
                    rec["rec_decayed_host_entropy"] = np.nan
            else:
                rec["rec_decayed_host_entropy"] = np.nan
            out.append(rec)
        df = pd.DataFrame(out)
        # stable column order
        cols = ["window_days", "hist_n_windows", "hist_n_events_sum"] + \
               [f"hist{lag}_{c}" for lag in (1, 2) for c in LAG_BASE_COLS] + hist_hostbag_cols + \
               [f"hist_mean_{m}" for m in ("event_rate", "night_frac", "weekend_frac", "b1_any_frac")] + \
               [f"diff_cur_minus_hist_{m}" for m in ("event_rate", "night_frac", "weekend_frac", "b1_any_frac")] + \
               [f"ratio_cur_over_hist_{m}" for m in ("event_rate", "night_frac", "weekend_frac", "b1_any_frac")] + \
               ["new_host_count", "new_host_frac", "host_jaccard_hist", "host_bag_cos_hist"] + \
               [f"first_window_idx_{c}" for c in CATS] + [f"n_windows_hit_{c}" for c in CATS] + \
               [f"rec_host_{h}" for h in rec_hosts] + ["rec_decayed_events", "rec_decayed_host_entropy"]
        missing = [c for c in cols if c not in df.columns]
        for c in missing:
            df[c] = np.nan
        df = df[cols]
        if row_keys is not None:
            df.index = row_keys
        df.index.name = "row_key"
        return df.astype(np.float64)


def WINDOWS_ORDER(windows):
    return list(windows)


# --------------------------------------------------------------------------
# dense host counts / vocab
# --------------------------------------------------------------------------
def events_dense_counts(ev: pl.DataFrame, rows_keys: list[tuple[str, str]], hosts: list[str]) -> np.ndarray:
    """Dense (n_rows x n_hosts) event counts for rows [(window, sample_id)]."""
    hc = ev.group_by(["window", "sample_id", "host"]).agg(pl.len().alias("n"))
    hp = hc.to_pandas()
    if not len(hp):
        return np.zeros((len(rows_keys), len(hosts)), dtype=np.float32)
    piv = hp.pivot_table(index=["window", "sample_id"], columns="host", values="n", fill_value=0.0)
    mi = pd.MultiIndex.from_tuples(rows_keys, names=["window", "sample_id"])
    piv = piv.reindex(columns=hosts, fill_value=0.0).reindex(mi).fillna(0.0)
    return piv.to_numpy(dtype=np.float32)


def vocab_from_dense(dense: np.ndarray, hosts: list[str], row_users: np.ndarray,
                     fit_mask: np.ndarray, top_n: int = 200) -> list[str]:
    """Top-N host vocab by user frequency (+ total events tiebreak) in fit rows."""
    fit_users = np.unique(row_users[fit_mask])
    user_pos = {u: np.where(row_users == u)[0] for u in fit_users}
    # user x host counts collapse across fit windows of the same user
    uc = np.zeros((len(fit_users), dense.shape[1]), dtype=np.float64)
    for k, u in enumerate(fit_users):
        idx = [i for i in user_pos[u] if fit_mask[i]]
        if idx:
            uc[k] = dense[idx].sum(axis=0)
    n_users = (uc > 0).sum(axis=0)
    n_events = uc.sum(axis=0)
    order = sorted(range(len(hosts)), key=lambda j: (-n_users[j], -n_events[j], hosts[j]))[:top_n]
    return [hosts[j] for j in order]


def hostbag_frame(dense: np.ndarray, hosts: list[str], vocab: list[str],
                  row_index: pd.Index) -> pd.DataFrame:
    idx = [hosts.index(h) for h in vocab]
    df = pd.DataFrame(dense[:, idx].astype(np.float64),
                      index=row_index,
                      columns=[f"hostbag_{h}" for h in vocab])
    return df


def family_frames_for(b0: pd.DataFrame, b1_seed: pd.DataFrame, hostbag: pd.DataFrame,
                      hist_block: pd.DataFrame | None = None, with_hist: bool = True) -> dict[str, pd.DataFrame]:
    b0 = b0.astype(np.float64)
    b1_seed = b1_seed.astype(np.float64)
    out = {
        "B0": b0,
        "B1": b0.join(b1_seed, how="left"),
        "B2b": b0.join(hostbag, how="left"),
        "B2c": b0.join(b1_seed, how="left").join(hostbag, how="left"),
    }
    if with_hist:
        if hist_block is None:
            out["B2ch"] = out["B2c"]
        else:
            out["B2ch"] = out["B2c"].join(hist_block, how="left")
    return out


# --------------------------------------------------------------------------
# exact W1 feature caches
# --------------------------------------------------------------------------
def cached_parquet(name: str, builder) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.parquet"
    if p.exists():
        df = pd.read_parquet(p)
        df = df.set_index("sample_id") if "sample_id" in df.columns else df
        return df
    df = builder()
    out = df.reset_index()
    out.to_parquet(p, index=False)
    return df


def get_b0(split: str) -> pd.DataFrame:
    return cached_parquet(f"B0_{split}", lambda: B.structural_features(split))


def get_seed_rules(split: str) -> pd.DataFrame:
    return cached_parquet(f"seed_rules_{split}", lambda: B.seed_rule_features(split))


def b3_taxonomy():
    train_hosts = sorted(data.host_user_counts("train")["host"].unique().to_list())
    return tx.seed_taxonomy(restrict_to_hosts=train_hosts)


def get_b3(split: str) -> pd.DataFrame:
    def build():
        tax = b3_taxonomy()
        return F.build_tag_features(split, tax)

    return cached_parquet(f"B3_{split}", build)


def b3_from_events(ev: pl.DataFrame, ids: list[str], tax=None) -> pd.DataFrame:
    tax = tax or b3_taxonomy()
    df = F.build_tag_features(ev, tax)
    return df.reindex(ids).astype(np.float64)
