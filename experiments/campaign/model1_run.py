"""C4 / MODEL_1 · strong-baseline ablation, tuning, linear/ensemble + v2 tracks.

Aligned with docs/campaign/PROTOCOL_V2.md (C1, pre-registered):
- U  track (discovery, primary for model/feature selection):
     train+test pool = 3910 rows / 185 pos rows / 2000 users / 99 pos users;
     StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed),
     group=sample_id, seeds {42, 20261220, 7} (primary seed 42);
     user-cluster paired bootstrap; per-window stratification + user-mean
     aggregated sensitivity reported.
- D3 track (legacy comparability): train-only 2-fold OOF (StratifiedKFold 2,
  seed 42).
- T1 / T2 (confirmation milestone reads ONLY; never used for selection):
     T1 = fit train(2000) -> test(1910);
     T2 = fit train+test(3910) -> oot(1888)  [v2 primary].
     oot flag is read only in the milestone section, after appending the v2
     read ledger (results/campaign_v2_read_ledger.jsonl); aggregate-only output.

Feature statistics (vocab / IDF / SVD) were fit on TRAIN-split events only
(label-free); fold-local refit is not implemented in this Round-1 strong
baseline pass and is disclosed as a deviation from PROTOCOL_V2 §3.3/§3.5.3.
As-of history features (hs_) use only strictly earlier windows (no future
events, no flags), complying with §3.5.

All point metrics / paired deltas use agentxgb.evaluation.evaluate /
paired_delta.  Because pooled rows repeat sample_id, pooled uncertainty is
computed with a user-cluster bootstrap (resampling sample_id clusters,
recomputing ROC-AUC with the same sklearn definition as evaluation.evaluate).
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp
import sklearn
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from agentxgb import BOOTSTRAP_SEED, SEED, data, evaluation
from experiments.campaign import model1_features as MF

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "campaign"
LEDGER = PROJECT_ROOT / "results" / "campaign_v2_read_ledger.jsonl"
B_BOOT = 2000
U_SEEDS = [42, 20261220, 7]

XGB_FIXED = dict(
    n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
    scale_pos_weight=1, tree_method="hist", random_state=SEED, n_jobs=8,
    eval_metric="logloss",
)

FEATURE_SETS = {
    "struct": ["st_"],
    "host_only": ["ho_"],
    "path_only": ["pa_"],
    "struct+host": ["st_", "ho_"],
    "struct+path": ["st_", "pa_"],
    "struct+host+path": ["st_", "ho_", "pa_"],
    "all_base": ["st_", "ho_", "pa_", "se_"],
    "all_base+hist": ["st_", "ho_", "pa_", "se_", "hs_"],
}
KEY_SETS_MULTISEED = ["struct", "struct+host+path", "all_base+hist"]


def _make_xgb(**over):
    p = dict(XGB_FIXED)
    p.update(over)
    return p


XGB_GRID = [
    ("fixed_d4_n400_lr05", _make_xgb()),
    ("d2_n300_lr05_mcw5_lam1", _make_xgb(n_estimators=300, max_depth=2)),
    ("d3_n300_lr05_mcw5_lam1", _make_xgb(n_estimators=300, max_depth=3)),
    ("d3_n400_lr03_mcw10_lam5", _make_xgb(n_estimators=400, max_depth=3, learning_rate=0.03,
                                           min_child_weight=10, reg_lambda=5.0)),
    ("d4_n400_lr05_mcw10_lam5_c05", _make_xgb(n_estimators=400, max_depth=4, min_child_weight=10,
                                              reg_lambda=5.0, colsample_bytree=0.5)),
    ("d3_n400_lr05_mcw20_lam10_c05_s07", _make_xgb(n_estimators=400, max_depth=3, min_child_weight=20,
                                                   reg_lambda=10.0, colsample_bytree=0.5, subsample=0.7)),
    ("d3_n300_lr05_mcw5_lam1_c05", _make_xgb(n_estimators=300, max_depth=3, colsample_bytree=0.5)),
]


def _j(x):
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


# --------------------------------------------------------------------------
# as-of history features (hs_) — PROTOCOL_V2 §3.5
# --------------------------------------------------------------------------
SPLIT_ORDER = {"train": 0, "test": 1, "oot": 2}
HIST_MEAN_COLS = {
    "st_log_n_events": "log_n_events",
    "st_n_unique_hosts": "n_unique_hosts",
    "st_host_entropy": "host_entropy",
    "st_night_frac": "night_frac",
    "st_weekend_frac": "weekend_frac",
    "st_top1_host_share": "top1_host_share",
    "st_n_active_days": "n_active_days",
    "st_events_per_active_day": "events_per_active_day",
    "ho_tail_event_frac": "tail_event_frac",
    "pa_path_entropy": "path_entropy",
    "pa_kw_any_frac": "kw_any_frac",
}


def build_asof_history_features(feats: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Strictly as-of history features: row (u, split) uses only events of u
    from windows strictly earlier than split (train < test < oot). No flags."""
    present = [s for s in data.SPLITS if s in feats]
    parts = []
    for s in present:
        df = feats[s].copy()
        df["_split"] = s
        df["_sid"] = df.index
        parts.append(df)
    allf = pd.concat(parts, axis=0).reset_index(drop=True)
    host_cols = [c for c in allf.columns if c.startswith("ho_cnt_")]
    H = np.expm1(allf[host_cols].to_numpy(dtype=np.float64))
    Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    Hbin = H > 0
    se_hit_cols = [c for c in allf.columns if c.startswith("se_") and c.endswith("_hit")]
    allf["_se_hit_sum"] = allf[se_hit_cols].to_numpy(dtype=np.float64).sum(axis=1)

    cols = (["hs_n_hist_windows", "hs_hist_log_n_events_sum"] +
            [f"hs_hist_{v}_mean" for v in HIST_MEAN_COLS.values()] +
            ["hs_hist_se_hit_sum_mean",
             "hs_diff_log_n_events", "hs_ratio_n_events", "hs_diff_host_entropy",
             "hs_diff_night_frac", "hs_diff_tail_event_frac",
             "hs_host_cos_hist", "hs_host_jaccard_hist", "hs_new_host_frac"])
    data_out = {s: np.full((len(feats[s]), len(cols)), np.nan, np.float32) for s in present}
    offsets = {}
    off = 0
    for s in present:
        offsets[s] = off
        off += len(feats[s])
    by_user: dict[str, list[tuple[int, str, int]]] = {}
    for s in present:
        for i, sid in enumerate(feats[s].index):
            by_user.setdefault(sid, []).append((SPLIT_ORDER[s], s, i))
    for sid, rows in by_user.items():
        rows.sort()
        for ord_w, s, i in rows:
            hist = [(so, ss, ii) for so, ss, ii in rows if so < ord_w]
            if not hist:
                continue
            hist_pos = [offsets[ss] + ii for _, ss, ii in hist]
            cur_pos = offsets[s] + i
            hv = allf.iloc[hist_pos]
            vals = [len(hist)]
            vals.append(float(hv["st_log_n_events"].sum()))
            for c in HIST_MEAN_COLS:
                vals.append(float(hv[c].to_numpy(dtype=np.float64).mean()))
            vals.append(float(hv["_se_hit_sum"].mean()))
            cur_log = float(allf.at[cur_pos, "st_log_n_events"])
            cur_n = float(allf.at[cur_pos, "st_n_events"])
            hist_log = float(hv["st_log_n_events"].mean())
            hist_n = float(hv["st_n_events"].mean())
            vals.append(cur_log - hist_log)
            vals.append(cur_n / (1.0 + hist_n))
            vals.append(float(allf.at[cur_pos, "st_host_entropy"] - hv["st_host_entropy"].mean()))
            vals.append(float(allf.at[cur_pos, "st_night_frac"] - hv["st_night_frac"].mean()))
            vals.append(float(allf.at[cur_pos, "ho_tail_event_frac"] - hv["ho_tail_event_frac"].mean()))
            hm = Hn[hist_pos].mean(axis=0)
            hm_norm = max(np.linalg.norm(hm), 1e-12)
            vals.append(float(np.dot(Hn[cur_pos], hm / hm_norm)))
            hb = Hbin[hist_pos].any(axis=0)
            cur_b = Hbin[cur_pos]
            inter = int(np.logical_and(cur_b, hb).sum())
            union = int(np.logical_or(cur_b, hb).sum())
            cur_n_hosts = int(cur_b.sum())
            vals.append(float(inter / union) if union else 0.0)
            vals.append(float(1.0 - inter / cur_n_hosts) if cur_n_hosts else np.nan)
            data_out[s][i] = np.asarray(vals, np.float32)
    out = {}
    for s in present:
        df = pd.DataFrame(data_out[s], index=feats[s].index, columns=cols).astype(np.float32)
        df.index.name = "sample_id"
        out[s] = df
    return out


# --------------------------------------------------------------------------
# user-cluster bootstrap
# --------------------------------------------------------------------------
def _cluster_index(groups: np.ndarray):
    uniq = np.unique(groups)
    idx_map = {u: np.where(groups == u)[0] for u in uniq}
    return uniq, idx_map


def cluster_auc_ci(y, score, groups, B=B_BOOT, seed=BOOTSTRAP_SEED) -> dict:
    uniq, idx_map = _cluster_index(groups)
    point = float(roc_auc_score(y, score))
    rng = np.random.default_rng(seed)
    vals = []
    n_skip = 0
    for _ in range(B):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_map[u] for u in samp])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            n_skip += 1
            continue
        vals.append(roc_auc_score(yb, score[idx]))
    vals = np.asarray(vals)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"auc": point, "ci_low": float(lo), "ci_high": float(hi),
            "se": float(vals.std(ddof=1)), "B": B, "n_skipped": n_skip,
            "method": "user_cluster_bootstrap_auc"}


def cluster_delta_ci(y, score_a, score_b, groups, B=B_BOOT, seed=BOOTSTRAP_SEED) -> dict:
    uniq, idx_map = _cluster_index(groups)
    point = float(roc_auc_score(y, score_a) - roc_auc_score(y, score_b))
    rng = np.random.default_rng(seed)
    ds = []
    n_skip = 0
    for _ in range(B):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_map[u] for u in samp])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            n_skip += 1
            continue
        ds.append(roc_auc_score(yb, score_a[idx]) - roc_auc_score(yb, score_b[idx]))
    ds = np.asarray(ds)
    lo, hi = np.quantile(ds, [0.025, 0.975])
    se = float(ds.std(ddof=1))
    p = 2.0 * min(float(np.mean(ds <= 0)), float(np.mean(ds >= 0)))
    return {"delta": point, "ci_low": float(lo), "ci_high": float(hi),
            "se": se, "mde80": 2.8 * se, "p_two_sided": min(1.0, p),
            "B": B, "n_skipped": n_skip, "method": "user_cluster_bootstrap_auc"}


# --------------------------------------------------------------------------
# model helpers
# --------------------------------------------------------------------------
def xgb_oof(X: np.ndarray, y: np.ndarray, folds, params: dict) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in folds:
        m = xgb.XGBClassifier(**params)
        m.fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    return oof


def lr_oof(X: sp.csr_matrix, y: np.ndarray, folds, C: float) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in folds:
        m = LogisticRegression(C=C, solver="liblinear", max_iter=2000, random_state=SEED)
        m.fit(X[tr], y[tr])
        oof[va] = m.decision_function(X[va])
    return oof


def rank_average(scores_list: list[np.ndarray]) -> np.ndarray:
    ranks = []
    for s in scores_list:
        r = pd.Series(s).rank(method="average").to_numpy()
        r = (r - 1) / max(len(r) - 1, 1)
        ranks.append(r)
    return np.mean(ranks, axis=0)


def _cols(df: pd.DataFrame, prefixes: list[str]) -> list[str]:
    return [c for c in df.columns if any(c.startswith(p) for p in prefixes)]


def aggregate_user_mean(y_rows, score_rows, users):
    """Mean row score per user (2000 users); returns (y_user, score_user, user_ids)."""
    df = pd.DataFrame({"u": users, "y": y_rows, "s": score_rows})
    g = df.groupby("u", sort=True).agg(y=("y", "first"), s=("s", "mean"))
    return g["y"].to_numpy(int), g["s"].to_numpy(float), g.index.to_numpy()


def make_folds(y, groups, seed):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros(len(y)), y, groups=groups))
    for k, (tr, va) in enumerate(folds):
        assert len(np.intersect1d(groups[tr], groups[va])) == 0, f"user leakage fold {k}"
    assign = np.empty(len(y), dtype=int)
    for k, (_, va) in enumerate(folds):
        assign[va] = k
    h = hashlib.sha256(json.dumps(sorted(zip(groups.tolist(), assign.tolist()))).encode()).hexdigest()[:16]
    return folds, h


def build_linear_matrix(feats: dict[str, pd.DataFrame]):
    """Sparse host TF-IDF + path-token TF-IDF (+ standardized st_) matrices.
    Vocabulary/IDF/scaler fit on train split events only (label-free)."""
    host_cols = [c for c in feats["train"].columns if c.startswith("ho_cnt_")]
    H_tr = np.expm1(feats["train"][host_cols].to_numpy(np.float64))
    df_host = (H_tr > 0).sum(axis=0)
    N_tr = H_tr.shape[0]
    idf_host = np.log((1.0 + N_tr) / (1.0 + df_host)) + 1.0

    def host_tfidf(split):
        H = np.expm1(feats[split][host_cols].to_numpy(np.float64))
        X = np.log1p(H) * idf_host[None, :]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return sp.csr_matrix(X / norms)

    pidx = MF.PathIndex()
    pstats = MF.PathStats(pidx)
    U_tr, _ = MF._user_path_matrix("train", pidx)
    keep = np.where((pstats.df_all >= 3) & (pstats.df_all <= 0.9 * U_tr.shape[0]))[0]
    idf_tok = pstats.idf_all[keep]
    P_tok_keep = pidx.P_tok[:, keep]

    def path_tfidf(split):
        U, _ = MF._user_path_matrix(split, pidx)
        X = (U @ P_tok_keep).astype(np.float64)
        X.data = np.log1p(X.data)
        X = X @ sp.diags(idf_tok)
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        return sp.diags(1.0 / norms) @ X

    st_cols = [c for c in feats["train"].columns if c.startswith("st_")]
    Xtr_st = feats["train"][st_cols].to_numpy(np.float64)
    mu = np.nanmean(Xtr_st, axis=0)
    sd = np.nanstd(Xtr_st, axis=0)
    sd[sd == 0] = 1.0

    def std_dense(split):
        X = feats[split][st_cols].to_numpy(np.float64)
        X = np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        return sp.csr_matrix(X)

    mats, mats_s = {}, {}
    for split in data.SPLITS:
        Xtf = sp.hstack([host_tfidf(split), path_tfidf(split)], format="csr")
        mats[split] = Xtf
        mats_s[split] = sp.hstack([Xtf, std_dense(split)], format="csr")
    info = {"n_host_features": len(host_cols), "n_path_token_features": int(len(keep)),
            "n_st_features": len(st_cols),
            "tfidf_dims": int(mats["train"].shape[1]),
            "tfidf_struct_dims": int(mats_s["train"].shape[1])}
    return mats, mats_s, info


def append_ledger(record: dict) -> dict:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if LEDGER.exists():
        existing = [ln for ln in LEDGER.read_text().splitlines() if ln.strip()]
    if len(existing) >= 3:
        raise RuntimeError("v2 oot read budget (<=3) exhausted")
    rec = dict(record)
    rec["read_index"] = len(existing) + 1
    rec["budget_max"] = 3
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return rec


def main():
    t_all = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[1] loading features + as-of history ...", flush=True)
    feats = MF.build_all(force=False)
    hs = build_asof_history_features(feats)
    for s in data.SPLITS:
        feats[s] = feats[s].join(hs[s], how="left")
    meta = json.loads((MF.CACHE_DIR / "model1_feats_meta.json").read_text())
    print(f"    base classes: {meta['classes']}, hist cols: {hs['train'].shape[1]}", flush=True)

    # labels: train + test only in discovery; oot deferred to milestone
    lab = {}
    for s in ("train", "test"):
        l = data.load_labels(s).sort("sample_id")
        lab[s] = (l["sample_id"].to_list(), l["flag"].to_numpy())
    for s in ("train", "test"):
        assert feats[s].index.to_list() == lab[s][0]

    # ---------------- U pool (train+test) ----------------
    parts_rows, y_parts, split_parts, rid_parts, user_parts = [], [], [], [], []
    for s in ("train", "test"):
        ids_s, y_s = lab[s]
        parts_rows.append(feats[s])
        y_parts.append(y_s)
        split_parts.extend([s] * len(ids_s))
        rid_parts.extend(f"{sid}::{s}" for sid in ids_s)
        user_parts.extend(ids_s)
    U = pd.concat(parts_rows, axis=0).reset_index(drop=True)
    y_U = np.concatenate(y_parts).astype(int)
    split_U = np.array(split_parts)
    rid_U = np.array(rid_parts)  # "{user}::{window}" per PROTOCOL_V2 §4.1
    users_U = np.array(user_parts)
    assert len(U) == 3910 and y_U.sum() == 185
    chk = pd.DataFrame({"u": users_U, "y": y_U}).groupby("u")["y"].nunique()
    assert (chk == 1).all(), "labels differ within user in train+test pool"
    sorted_users = sorted(set(users_U))
    y_user_U = np.array([y_U[users_U == u][0] for u in sorted_users])
    user_ids_U = np.array(sorted_users)
    assert len(y_user_U) == 2000 and y_user_U.sum() == 99
    train_U_mask = split_U == "train"
    test_U_mask = split_U == "test"

    folds_by_seed, fold_hash = {}, {}
    for seed in U_SEEDS:
        folds_by_seed[seed], fold_hash[seed] = make_folds(y_U, users_U, seed)
    print(f"    U pool: n={len(U)}, pos={y_U.sum()}, users={len(user_ids_U)}, "
          f"pos_users={y_user_U.sum()}; fold hashes={fold_hash}", flush=True)

    protocol = {
        "protocol": "v2",
        "metrics_version": evaluation.METRICS_VERSION,
        "U": "train+test pool 3910 rows; StratifiedGroupKFold(5, shuffle, seed) groups=sample_id; seeds [42, 20261220, 7]; primary=42; user-cluster bootstrap",
        "D3": "train-only 2-fold StratifiedKFold OOF (seed=42), v1-comparable",
        "T1": "train(2000) fit -> test(1910) milestone",
        "T2": "train+test(3910) fit -> oot(1888) milestone (v2 primary)",
        "bootstrap": {"B": B_BOOT, "seed": BOOTSTRAP_SEED},
        "deviation": "vocab/IDF/SVD fit on train-split events only (label-free), NOT fold-local refit (§3.3/§3.5.3); hs_ history features are strictly as-of",
    }
    base_meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": protocol,
        "versions": {"xgboost": xgb.__version__, "sklearn": sklearn.__version__,
                     "polars": pl.__version__, "python": platform.python_version()},
        "feature_counts": {**meta["classes"], "hist": int(hs["train"].shape[1])},
        "feature_meta": {k: meta[k] for k in ("path_svd_tok_evr", "path_svd_ng_evr",
                                              "path_token_vocab_size", "path_token_sel",
                                              "n_bigrams", "runtime_seconds")},
        "fold_hashes": fold_hash,
        "data_fingerprint": {s: data.source_sha256(s) for s in data.SPLITS},
        "U_pool": {"n": len(U), "n_pos": int(y_U.sum()), "n_users": len(user_ids_U),
                   "n_pos_users": int(y_user_U.sum())},
    }

    # ------------------------------------------------------------------
    # [2] U feature-set ablation (fixed XGB, seed 42) + multi-seed stability
    # ------------------------------------------------------------------
    print("[2] U feature-set ablation (fixed XGB) ...", flush=True)
    ablation = {"U_seed42": {"feature_sets": {}, "cluster_deltas": {}},
                "U_multiseed": {}, "D3_train_oof": {}}
    U_oofs = {}
    folds42 = folds_by_seed[42]
    for set_name, prefixes in FEATURE_SETS.items():
        cols = _cols(U, prefixes)
        ablation["U_seed42"]["feature_sets"][set_name] = {"n_features": len(cols)}
        X = U[cols].to_numpy(np.float32)
        t0 = time.time()
        oof = xgb_oof(X, y_U, folds42, XGB_FIXED)
        U_oofs[set_name] = oof
        m = evaluation.evaluate(y_U, oof, rid_U)
        ci = cluster_auc_ci(y_U, oof, users_U)
        fold_aucs = [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"])
                     for _, va in folds42]
        strat = {
            "train_rows": evaluation.evaluate(y_U[train_U_mask], oof[train_U_mask], rid_U[train_U_mask]),
            "test_rows": evaluation.evaluate(y_U[test_U_mask], oof[test_U_mask], rid_U[test_U_mask]),
        }
        y_um, s_um, uid_um = aggregate_user_mean(y_U, oof, users_U)
        um = evaluation.evaluate(y_um, s_um, uid_um)
        ablation["U_seed42"]["feature_sets"][set_name].update({
            "metrics": m, "cluster_auc_ci": ci, "fold_aucs": fold_aucs,
            "stratified_by_window": {k: {"roc_auc": v["roc_auc"],
                                         "average_precision": v["average_precision"],
                                         "recall_at_5pct": v["recall_at_5pct"],
                                         "n": v["n"], "n_pos": v["n_pos"]}
                                     for k, v in strat.items()},
            "user_mean_metrics": {"roc_auc": um["roc_auc"],
                                  "average_precision": um["average_precision"],
                                  "recall_at_5pct": um["recall_at_5pct"]},
            "runtime_s": round(time.time() - t0, 1),
        })
        print(f"    {set_name:18s} nf={len(cols):4d} U AUC={m['roc_auc']:.4f} "
              f"CI=[{ci['ci_low']:.4f},{ci['ci_high']:.4f}] userMean={um['roc_auc']:.4f} "
              f"({time.time()-t0:.1f}s)", flush=True)

    print("[2b] U multi-seed stability (key sets) ...", flush=True)
    for set_name in KEY_SETS_MULTISEED:
        cols = _cols(U, FEATURE_SETS[set_name])
        X = U[cols].to_numpy(np.float32)
        res = {"42": {k: ablation["U_seed42"]["feature_sets"][set_name]["metrics"][k]
                      for k in ("roc_auc", "average_precision", "recall_at_5pct")}}
        res["42"]["fold_aucs"] = ablation["U_seed42"]["feature_sets"][set_name]["fold_aucs"]
        for seed in U_SEEDS:
            if seed == 42:
                continue
            t0 = time.time()
            oof = xgb_oof(X, y_U, folds_by_seed[seed], XGB_FIXED)
            m = evaluation.evaluate(y_U, oof, rid_U)
            res[str(seed)] = {"roc_auc": m["roc_auc"],
                              "average_precision": m["average_precision"],
                              "recall_at_5pct": m["recall_at_5pct"],
                              "fold_aucs": [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"])
                                            for _, va in folds_by_seed[seed]]}
            print(f"    {set_name:18s} seed={seed} AUC={m['roc_auc']:.4f} ({time.time()-t0:.1f}s)", flush=True)
        aucs = [res[str(s)]["roc_auc"] for s in U_SEEDS]
        res["mean_auc"] = float(np.mean(aucs))
        res["std_auc"] = float(np.std(aucs, ddof=1))
        ablation["U_multiseed"][set_name] = res

    print("[2c] U cluster paired deltas (seed 42) ...", flush=True)
    for a, b in [("struct+host", "struct"), ("struct+path", "struct"),
                 ("struct+host+path", "struct"), ("struct+host+path", "struct+host"),
                 ("all_base", "struct+host+path"), ("all_base+hist", "all_base")]:
        cd = cluster_delta_ci(y_U, U_oofs[a], U_oofs[b], users_U)
        ablation["U_seed42"]["cluster_deltas"][f"{a} - {b}"] = cd
        print(f"    {a} - {b}: dAUC={cd['delta']:+.4f} CI=[{cd['ci_low']:+.4f},{cd['ci_high']:+.4f}]", flush=True)
    y_um, s_a, _ = aggregate_user_mean(y_U, U_oofs["all_base+hist"], users_U)
    _, s_b, _ = aggregate_user_mean(y_U, U_oofs["struct+host+path"], users_U)
    ablation["U_seed42"]["user_mean_paired_delta"] = {
        "all_base+hist - struct+host+path": evaluation.paired_delta(
            y_um, s_a, s_b, user_ids_U, B=B_BOOT, seed=BOOTSTRAP_SEED)}

    # ------------------------------------------------------------------
    # [3] D3 train OOF (legacy comparable)
    # ------------------------------------------------------------------
    print("[3] D3 train 2-fold OOF (legacy comparable) ...", flush=True)
    y_tr = lab["train"][1]
    ids_tr = np.array([f"{sid}::train" for sid in lab["train"][0]])
    skf2 = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    train_folds = list(skf2.split(np.zeros(len(y_tr)), y_tr))
    D3_oofs = {}
    for set_name in ["struct", "struct+host", "struct+path", "struct+host+path", "all_base"]:
        cols = _cols(feats["train"], FEATURE_SETS[set_name])
        X = feats["train"][cols].to_numpy(np.float32)
        oof = xgb_oof(X, y_tr, train_folds, XGB_FIXED)
        D3_oofs[set_name] = oof
        m = evaluation.evaluate(y_tr, oof, ids_tr)
        fold_aucs = [float(evaluation.evaluate(y_tr[va], oof[va], ids_tr[va])["roc_auc"])
                     for _, va in train_folds]
        ablation["D3_train_oof"][set_name] = {
            "n_features": len(cols), "metrics": m, "fold_aucs": fold_aucs,
        }
        print(f"    D3 {set_name:18s} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f}", flush=True)
    for a, b in [("struct+host+path", "struct"), ("all_base", "struct+host+path")]:
        ablation["D3_train_oof"][f"paired_delta:{a} - {b}"] = evaluation.paired_delta(
            y_tr, D3_oofs[a], D3_oofs[b], ids_tr, B=B_BOOT, seed=BOOTSTRAP_SEED)
    (RESULTS_DIR / "model1_ablation.json").write_text(json.dumps(ablation, indent=2, default=_j))
    print(f"    wrote model1_ablation.json ({time.time()-t_all:.1f}s)", flush=True)
    if "--ablation-only" in sys.argv:
        print("stopping after ablation (--ablation-only)", flush=True)
        return

    # ------------------------------------------------------------------
    # [4] XGB small grid on all_base+hist (U seed 42)
    # ------------------------------------------------------------------
    print("[4] XGB small grid (all_base+hist, U seed42) ...", flush=True)
    cols_full = _cols(U, FEATURE_SETS["all_base+hist"])
    X_full = U[cols_full].to_numpy(np.float32)
    tuning = {"feature_set": "all_base+hist", "n_features": len(cols_full),
              "track": "U_seed42", "grid": {}}
    for name, params in XGB_GRID:
        t0 = time.time()
        oof = xgb_oof(X_full, y_U, folds42, params)
        m = evaluation.evaluate(y_U, oof, rid_U)
        fold_aucs = [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"])
                     for _, va in folds42]
        tuning["grid"][name] = {"metrics": {k: m[k] for k in
                                            ("roc_auc", "average_precision", "recall_at_5pct",
                                             "precision_at_5pct", "ks", "n", "n_pos")},
                                "fold_aucs": fold_aucs, "params": params,
                                "runtime_s": round(time.time() - t0, 1)}
        print(f"    {name:34s} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f} ({time.time()-t0:.1f}s)",
              flush=True)
    best_name = max(tuning["grid"], key=lambda k: tuning["grid"][k]["metrics"]["roc_auc"])
    best_params = tuning["grid"][best_name]["params"]
    tuning["best_config"] = best_name
    tuning["best_params"] = best_params
    tuning["best_pooled_auc"] = tuning["grid"][best_name]["metrics"]["roc_auc"]
    ms = {}
    for seed in U_SEEDS:
        if seed == 42:
            ms["42"] = {"roc_auc": tuning["best_pooled_auc"],
                        "average_precision": tuning["grid"][best_name]["metrics"]["average_precision"],
                        "fold_aucs": tuning["grid"][best_name]["fold_aucs"]}
            tuning_best_oof = xgb_oof(X_full, y_U, folds42, best_params)
            continue
        oof = xgb_oof(X_full, y_U, folds_by_seed[seed], best_params)
        m = evaluation.evaluate(y_U, oof, rid_U)
        ms[str(seed)] = {"roc_auc": m["roc_auc"], "average_precision": m["average_precision"],
                         "fold_aucs": [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"])
                                       for _, va in folds_by_seed[seed]]}
    ms["mean_auc"] = float(np.mean([ms[str(s)]["roc_auc"] for s in U_SEEDS]))
    ms["std_auc"] = float(np.std([ms[str(s)]["roc_auc"] for s in U_SEEDS], ddof=1))
    tuning["best_multiseed"] = ms
    print(f"    best={best_name} U AUC={tuning['best_pooled_auc']:.4f} "
          f"3seed mean={ms['mean_auc']:.4f}", flush=True)
    (RESULTS_DIR / "model1_tuning.json").write_text(json.dumps(tuning, indent=2, default=_j))

    # ------------------------------------------------------------------
    # [5] linear TF-IDF + ensemble on U
    # ------------------------------------------------------------------
    print("[5] linear TF-IDF models ...", flush=True)
    mats, mats_s, lin_info = build_linear_matrix(feats)
    X_lr_tfidf = sp.vstack([mats[s] for s in ("train", "test", "oot")], format="csr")
    X_lr_struct = sp.vstack([mats_s[s] for s in ("train", "test", "oot")], format="csr")
    n_tr, n_te = len(lab["train"][0]), len(lab["test"][0])
    u_idx = np.concatenate([np.arange(n_tr), np.arange(n_tr, n_tr + n_te)])
    oot_idx = np.arange(n_tr + n_te, n_tr + n_te + len(feats["oot"]))
    X_lr_tfidf_U = X_lr_tfidf[u_idx]
    X_lr_struct_U = X_lr_struct[u_idx]
    linear = {"info": lin_info, "variants": {}}
    lr_oofs = {}
    for vname, Xv in [("tfidf", X_lr_tfidf_U), ("tfidf+struct", X_lr_struct_U)]:
        d = {}
        best = None
        for C in [0.01, 0.1, 1.0]:
            t0 = time.time()
            oof = lr_oof(Xv, y_U, folds42, C)
            m = evaluation.evaluate(y_U, oof, rid_U)
            y_um, s_um, uid_um = aggregate_user_mean(y_U, oof, users_U)
            um = evaluation.evaluate(y_um, s_um, uid_um)
            d[f"C={C}"] = {"roc_auc": m["roc_auc"], "average_precision": m["average_precision"],
                           "recall_at_5pct": m["recall_at_5pct"],
                           "user_mean_roc_auc": um["roc_auc"],
                           "fold_aucs": [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"])
                                         for _, va in folds42],
                           "runtime_s": round(time.time() - t0, 1)}
            print(f"    LR {vname:12s} C={C:<5} U AUC={m['roc_auc']:.4f} userMean={um['roc_auc']:.4f} ({time.time()-t0:.1f}s)",
                  flush=True)
            if best is None or m["roc_auc"] > best[1]:
                best = (C, m["roc_auc"], oof)
        d["best_C"] = best[0]
        d["best_auc"] = best[1]
        lr_oofs[vname] = best[2]
        ms_lr = {}
        for seed in U_SEEDS:
            if seed == 42:
                ms_lr["42"] = {"roc_auc": d["best_auc"]}
                continue
            oof = lr_oof(Xv, y_U, folds_by_seed[seed], best[0])
            m = evaluation.evaluate(y_U, oof, rid_U)
            ms_lr[str(seed)] = {"roc_auc": m["roc_auc"]}
        ms_lr["mean_auc"] = float(np.mean([ms_lr[str(s)]["roc_auc"] for s in U_SEEDS]))
        d["multiseed"] = ms_lr
        linear["variants"][vname] = d
    best_lr_variant = max(linear["variants"],
                          key=lambda v: linear["variants"][v]["best_auc"])
    # D3 train OOF for LR
    for vname, Xfull in [("tfidf", X_lr_tfidf), ("tfidf+struct", X_lr_struct)]:
        C = linear["variants"][vname]["best_C"]
        oof = lr_oof(Xfull[:n_tr], y_tr, train_folds, C)
        m = evaluation.evaluate(y_tr, oof, ids_tr)
        linear["variants"][vname]["D3_train_oof"] = {
            "metrics": {k: m[k] for k in ("roc_auc", "average_precision", "recall_at_5pct")}}
        if vname == best_lr_variant:
            lr_D3_best = oof
    (RESULTS_DIR / "model1_linear.json").write_text(json.dumps(linear, indent=2, default=_j))

    # ------------------------------------------------------------------
    # [6] final U comparison: best XGB / best LR / ensemble
    # ------------------------------------------------------------------
    print("[6] final U comparison + ensemble ...", flush=True)
    oof_best_xgb = tuning_best_oof
    oof_best_lr = lr_oofs[best_lr_variant]
    oof_ens = rank_average([oof_best_xgb, oof_best_lr])
    final_U = {}
    for name, oof in [("xgb_best", oof_best_xgb), ("lr_best", oof_best_lr),
                      ("ensemble_xgb_lr", oof_ens)]:
        m = evaluation.evaluate(y_U, oof, rid_U)
        ci = cluster_auc_ci(y_U, oof, users_U)
        fold_aucs = [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"])
                     for _, va in folds42]
        strat = {
            "train_rows": evaluation.evaluate(y_U[train_U_mask], oof[train_U_mask], rid_U[train_U_mask]),
            "test_rows": evaluation.evaluate(y_U[test_U_mask], oof[test_U_mask], rid_U[test_U_mask]),
        }
        y_um, s_um, uid_um = aggregate_user_mean(y_U, oof, users_U)
        um = evaluation.evaluate(y_um, s_um, uid_um)
        final_U[name] = {"metrics": m, "cluster_auc_ci": ci, "fold_aucs": fold_aucs,
                         "stratified_by_window": {k: {"roc_auc": v["roc_auc"],
                                                      "average_precision": v["average_precision"],
                                                      "recall_at_5pct": v["recall_at_5pct"]}
                                                  for k, v in strat.items()},
                         "user_mean_metrics": {"roc_auc": um["roc_auc"],
                                               "average_precision": um["average_precision"],
                                               "recall_at_5pct": um["recall_at_5pct"]}}
        print(f"    {name:18s} U AUC={m['roc_auc']:.4f} CI=[{ci['ci_low']:.4f},{ci['ci_high']:.4f}] "
              f"userMean={um['roc_auc']:.4f} AP={m['average_precision']:.4f}", flush=True)
    final_U["cluster_deltas"] = {
        "xgb_best - struct+xgb_fixed": cluster_delta_ci(y_U, oof_best_xgb, U_oofs["struct"], users_U),
        "xgb_best - all_base+xgb_fixed": cluster_delta_ci(y_U, oof_best_xgb, U_oofs["all_base"], users_U),
        "ensemble_xgb_lr - xgb_best": cluster_delta_ci(y_U, oof_ens, oof_best_xgb, users_U),
        "lr_best - xgb_best": cluster_delta_ci(y_U, oof_best_lr, oof_best_xgb, users_U),
    }
    ms_ens = {}
    for seed in U_SEEDS:
        oof_x = xgb_oof(X_full, y_U, folds_by_seed[seed], best_params)
        Xlr = X_lr_struct_U if best_lr_variant == "tfidf+struct" else X_lr_tfidf_U
        oof_l = lr_oof(Xlr, y_U, folds_by_seed[seed], linear["variants"][best_lr_variant]["best_C"])
        oof_e = rank_average([oof_x, oof_l])
        m = evaluation.evaluate(y_U, oof_e, rid_U)
        ms_ens[str(seed)] = {"roc_auc": m["roc_auc"]}
    ms_ens["mean_auc"] = float(np.mean([ms_ens[str(s)]["roc_auc"] for s in U_SEEDS]))
    final_U["ensemble_multiseed"] = ms_ens

    print("[6b] D3 train OOF final models ...", flush=True)
    cols_tr_full = _cols(feats["train"], FEATURE_SETS["all_base"])
    Xtr_full = feats["train"][cols_tr_full].to_numpy(np.float32)
    oof_d3_xgb = xgb_oof(Xtr_full, y_tr, train_folds, best_params)
    oof_d3_ens = rank_average([oof_d3_xgb, lr_D3_best])
    final_D3 = {}
    for name, oof in [("xgb_best_all_base", oof_d3_xgb), ("lr_best", lr_D3_best),
                      ("ensemble_xgb_lr", oof_d3_ens)]:
        m = evaluation.evaluate(y_tr, oof, ids_tr)
        final_D3[name] = {"metrics": {k: m[k] for k in
                                      ("roc_auc", "average_precision", "recall_at_5pct",
                                       "precision_at_5pct", "ks", "n", "n_pos")},
                          "fold_aucs": [float(evaluation.evaluate(y_tr[va], oof[va], ids_tr[va])["roc_auc"])
                                        for _, va in train_folds]}
        print(f"    D3 {name:20s} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f}", flush=True)
    final_D3["paired_delta"] = {
        "xgb_best_all_base - struct_xgb_fixed": evaluation.paired_delta(
            y_tr, oof_d3_xgb, D3_oofs["struct"], ids_tr, B=B_BOOT, seed=BOOTSTRAP_SEED),
        "lr_best - struct_xgb_fixed": evaluation.paired_delta(
            y_tr, lr_D3_best, D3_oofs["struct"], ids_tr, B=B_BOOT, seed=BOOTSTRAP_SEED),
    }

    # ------------------------------------------------------------------
    # [7] T1 / T2 milestone reads — oot flag read AFTER ledger append
    # ------------------------------------------------------------------
    print("[7] milestone reads T1 (train->test) + T2 (train+test->oot) ...", flush=True)
    ledger_rec = append_ledger({
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "track": "T1+T2",
        "purpose": "C4 MODEL_1 Round-1 strong-baseline milestone read (T1 train->test, T2 train+test->oot; aggregate only)",
        "candidate_hash": "model1_r1_strong_baseline_v1",
        "aggregate_only": True,
    })
    print(f"    ledger: {ledger_rec}", flush=True)
    lab_oot = data.load_labels("oot").sort("sample_id")
    assert feats["oot"].index.to_list() == lab_oot["sample_id"].to_list()
    y_oot = lab_oot["flag"].to_numpy().astype(int)
    ids_oot = np.array([f"{sid}::oot" for sid in lab_oot["sample_id"].to_list()])
    y_te = lab["test"][1]
    ids_te = np.array([f"{sid}::test" for sid in lab["test"][0]])

    def fit_predict_xgb(Xtr, ytr, Xte, params):
        m = xgb.XGBClassifier(**params).fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]

    def fit_predict_lr(Xtr, ytr, Xte, C):
        m = LogisticRegression(C=C, solver="liblinear", max_iter=2000, random_state=SEED).fit(Xtr, ytr)
        return m.decision_function(Xte)

    cols_all_base = _cols(U, FEATURE_SETS["all_base"])
    X_all_base = U[cols_all_base].to_numpy(np.float32)
    X_oot_full = feats["oot"][cols_full].to_numpy(np.float32)
    X_oot_base = feats["oot"][cols_all_base].to_numpy(np.float32)
    X_oot_lr = (X_lr_struct if best_lr_variant == "tfidf+struct" else X_lr_tfidf)[oot_idx]
    C_best_lr = linear["variants"][best_lr_variant]["best_C"]

    # T1: train only -> test
    X_test_full = feats["test"][cols_full].to_numpy(np.float32)
    X_test_lr = mats_s["test"] if best_lr_variant == "tfidf+struct" else mats["test"]
    lr_train_X = X_lr_struct[:n_tr] if best_lr_variant == "tfidf+struct" else X_lr_tfidf[:n_tr]
    sc_t1 = {
        "xgb_best_all_base+hist": fit_predict_xgb(Xtr_full, y_tr, X_test_full, best_params),
        "lr_best": fit_predict_lr(lr_train_X, y_tr, X_test_lr, C_best_lr),
    }
    sc_t1["ensemble_xgb_lr"] = rank_average([sc_t1["xgb_best_all_base+hist"], sc_t1["lr_best"]])
    # T2: train+test -> oot
    X_tt_full = np.vstack([feats["train"][cols_full].to_numpy(np.float32), X_test_full])
    y_tt = np.concatenate([y_tr, y_te])
    X_tt_lr = (X_lr_struct if best_lr_variant == "tfidf+struct" else X_lr_tfidf)[:n_tr + n_te]
    sc_t2 = {
        "xgb_best_all_base+hist": fit_predict_xgb(X_tt_full, y_tt, X_oot_full, best_params),
        "lr_best": fit_predict_lr(X_tt_lr, y_tt, X_oot_lr, C_best_lr),
    }
    sc_t2["ensemble_xgb_lr"] = rank_average([sc_t2["xgb_best_all_base+hist"], sc_t2["lr_best"]])
    sc_t2_fixed = {
        "xgb_fixed_all_base": fit_predict_xgb(X_all_base, y_U, X_oot_base, XGB_FIXED),
    }
    base_ref = json.loads((PROJECT_ROOT / "results" / "baseline.json").read_text())
    milestone = {"ledger": ledger_rec, "T1": {"models": {}}, "T2": {"models": {}},
                 "reference_baselines": {}, "B_persist_diagnostic_upper": 1.0}
    for name, score in sc_t1.items():
        m = evaluation.evaluate(y_te, score, ids_te)
        entry = {"metrics": m}
        if name in ("xgb_best_all_base+hist", "lr_best"):
            entry["single_ci"] = evaluation.single_ci(y_te, score, ids_te, B=B_BOOT, seed=BOOTSTRAP_SEED)
        milestone["T1"]["models"][name] = entry
        print(f"    T1 {name:26s} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f}", flush=True)
    for name, score in {**sc_t2, **sc_t2_fixed}.items():
        m = evaluation.evaluate(y_oot, score, ids_oot)
        entry = {"metrics": m}
        if name in ("xgb_best_all_base+hist", "lr_best", "ensemble_xgb_lr"):
            entry["single_ci"] = evaluation.single_ci(y_oot, score, ids_oot, B=B_BOOT, seed=BOOTSTRAP_SEED)
        milestone["T2"]["models"][name] = entry
        print(f"    T2 {name:26s} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f}", flush=True)
    for s in ("test", "oot"):
        milestone["reference_baselines"][s] = {
            b: {k: base_ref["splits"][s]["models"][b][k]
                for k in ("roc_auc", "average_precision", "recall_at_5pct")}
            for b in ("B0", "B1", "B2b")}
    milestone["T2"]["paired_delta_ensemble_vs_xgb"] = evaluation.paired_delta(
        y_oot, sc_t2["ensemble_xgb_lr"], sc_t2["xgb_best_all_base+hist"],
        ids_oot, B=B_BOOT, seed=BOOTSTRAP_SEED)
    milestone["T2"]["paired_delta_xgb_vs_fixed_all_base"] = evaluation.paired_delta(
        y_oot, sc_t2["xgb_best_all_base+hist"], sc_t2_fixed["xgb_fixed_all_base"],
        ids_oot, B=B_BOOT, seed=BOOTSTRAP_SEED)

    m_t2_xgb = xgb.XGBClassifier(**best_params).fit(X_tt_full, y_tt)
    imp = sorted(zip(cols_full, m_t2_xgb.feature_importances_.tolist()), key=lambda kv: -kv[1])

    # ------------------------------------------------------------------
    # [8] write final json
    # ------------------------------------------------------------------
    print("[8] writing outputs ...", flush=True)
    final = {
        **base_meta,
        "xgb_best_config": best_name,
        "xgb_best_params": best_params,
        "U_final": final_U,
        "D3_final": final_D3,
        "linear": linear,
        "milestone_T1_T2": milestone,
        "feature_importance_gain_top40": [{"feature": f, "gain": g} for f, g in imp[:40]],
        "runtime_seconds": round(time.time() - t_all, 1),
        "protocol_deviations": [
            "vocab/IDF/SVD statistics fit on train-split events only (label-free), not fold-local refit (PROTOCOL_V2 §3.3 / §3.5.3)",
            "U user-mean sensitivity uses evaluation.evaluate on per-user mean OOF scores; paired_delta used for one key user-mean comparison",
            "This Round-1 strong-baseline pass is exploratory; frozen-candidate / harness §8 validation is a follow-up",
        ],
    }
    (RESULTS_DIR / "model1_final.json").write_text(json.dumps(final, indent=2, default=_j))
    print(f"done in {time.time()-t_all:.1f}s -> results/campaign/model1_*.json", flush=True)


if __name__ == "__main__":
    main()
