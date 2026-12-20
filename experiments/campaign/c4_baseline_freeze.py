"""C4 Round 2 — PROTOCOL_V2.1 baseline freeze (read_index=2) + candidate preview.

Usage:
  uv run python -m experiments.campaign.c4_baseline_freeze --dry-run
  uv run python -m experiments.campaign.c4_baseline_freeze --execute

Dry-run validates every feature builder / model path (uses test as pseudo-target
for the T2 pipeline; touches no oot events/labels).  Execute performs exactly
one ledgered oot read (read_index=2) AFTER all discovery-track checks, writing
results/campaign_v2_baseline_freeze.json and reports/campaign*/BASELINE_FREEZE.md.

Pre-registered baseline family (PROTOCOL_V2.1 §1.1):
  B0, B1, B2b, B2c, B2ch, B2c-tuned (B3 = historical reference only).
Candidates (PROTOCOL_V2.1 §1.2): struct, all_base, all_base+hist (Round-1
features; struct is fold-local compliant; all_base/all_base+hist host/path
blocks are Round-1 train-fit pipeline -> flagged exploratory per §4.4).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from agentxgb import BOOTSTRAP_SEED, SEED, baselines as B, campaign as C, data, evaluation
from experiments.campaign import freeze_features as FF
from experiments.campaign import model1_features as M1F
from experiments.campaign import model1_run as M1R

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
CAMP_REPORTS = REPORTS_DIR / "campaign"
CACHE = PROJECT_ROOT / ".cache" / "campaign_v2"
B_BOOT = 2000
FOLD_SEEDS = [42, 20261220, 7]
MODEL_SEEDS = [42, 43, 44]
XGB_FIXED = dict(B.XGB_PARAMS)
FAMILY = ["B0", "B1", "B2b", "B2c", "B2ch", "B2c-tuned"]
FAMILY_ALL = FAMILY + ["B3"]
CANDIDATES = ["struct", "all_base", "all_base+hist"]
MODELS_ALL = FAMILY_ALL + CANDIDATES

GRID = [(depth, n_est, lr) for depth in (3, 4, 6)
        for n_est in (300, 600) for lr in (0.03, 0.05, 0.1)]


def _xgb_params(depth=None, n_est=None, lr=None):
    p = dict(XGB_FIXED)
    if depth is not None:
        p["max_depth"] = int(depth)
    if n_est is not None:
        p["n_estimators"] = int(n_est)
    if lr is not None:
        p["learning_rate"] = float(lr)
    return p


def _j(x):
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def _eval_dict(y, score, ids, groups=None):
    m = evaluation.evaluate(y, score, ids, groups=groups)
    return {k: _j(v) for k, v in m.items()}


def _fit_xgb(X, y, Xte, params):
    m = xgb.XGBClassifier(**params)
    m.fit(X, y)
    return m.predict_proba(Xte)[:, 1]


def _rowkey_frame(df: pd.DataFrame, split: str) -> pd.DataFrame:
    out = df.copy()
    out.index = [f"{sid}::{split}" for sid in out.index]
    out.index.name = "row_key"
    return out


def _fast_cluster_auc_ci(y, score, groups, B=B_BOOT, seed=BOOTSTRAP_SEED):
    """AUC-only user-cluster bootstrap using evaluation's exact resampling
    (_prepare_groups/_draw_indices); identical draw sequence to evaluation.groups,
    ~30x faster than single_ci (which recomputes all 10 metrics per draw)."""
    from sklearn.metrics import roc_auc_score
    gstat = evaluation._prepare_groups(np.asarray(y), groups)
    rng = np.random.default_rng(seed)
    vals = []
    n_skip = 0
    n = len(y)
    for _ in range(B):
        idx = evaluation._draw_indices(rng, n, gstat)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            n_skip += 1
            continue
        vals.append(roc_auc_score(yb, score[idx]))
    vals = np.asarray(vals)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"low": float(lo), "high": float(hi), "se": float(vals.std(ddof=1)),
            "B": B, "n_skipped": n_skip, "method": "user_cluster_bootstrap_auc_same_draws_as_evaluation"}


def _split_metrics(y, score, ids, groups, train_mask, test_mask):
    ids = np.asarray(ids)
    out = {"overall": _eval_dict(y, score, ids, groups=groups)}
    out["by_window"] = {
        "train_rows": _eval_dict(y[train_mask], score[train_mask], ids[train_mask]),
        "test_rows": _eval_dict(y[test_mask], score[test_mask], ids[test_mask]),
    }
    udf = pd.DataFrame({"u": groups, "y": y, "s": score})
    g = udf.groupby("u", sort=True).agg(y=("y", "first"), s=("s", "mean"))
    out["user_mean"] = _eval_dict(g["y"].to_numpy(int), g["s"].to_numpy(float), g.index.to_numpy())
    return out


def _prepare_discovery():
    """Load train+test labels/features/events (no oot)."""
    t0 = time.time()
    print("[prep] labels + W1/ B3 features ...", flush=True)
    lab = {}
    for s in ("train", "test"):
        l = data.load_labels(s).sort("sample_id")
        lab[s] = (l["sample_id"].to_list(), l["flag"].to_numpy().astype(int))
    b0 = {}
    b1s = {}
    b3 = {}
    for s in ("train", "test"):
        b0[s] = FF.get_b0(s)
        b1s[s] = FF.get_seed_rules(s)
        b3[s] = FF.get_b3(s)  # cached after first build
    print(f"  W1/B3 loaded ({time.time()-t0:.1f}s)", flush=True)
    # model1 candidate base features (train/test) + hs
    m1_base = {}
    for s in ("train", "test"):
        df = pd.read_parquet(PROJECT_ROOT / f".cache/campaign/model1_feats_{s}.parquet")
        m1_base[s] = df.set_index("sample_id").astype(np.float32)
    hs_tt = M1R.build_asof_history_features(m1_base)
    for s in ("train", "test"):
        m1_base[s] = m1_base[s].join(hs_tt[s], how="left")
    cols = list(m1_base["train"].columns)
    st_cols = [c for c in cols if c.startswith("st_")]
    all_cols = [c for c in cols if c.startswith(("st_", "ho_", "pa_", "se_"))]
    allh_cols = all_cols + [c for c in cols if c.startswith("hs_")]
    cand = {}
    for s in ("train", "test"):
        cand[s] = {
            "struct": m1_base[s][st_cols].astype(np.float64),
            "all_base": m1_base[s][all_cols].astype(np.float64),
            "all_base+hist": m1_base[s][allh_cols].astype(np.float64),
        }
    # events train+test (sample_id, ts, host, path)
    ev_tt = FF._events_with_window(("train", "test"))
    rows_U = [(sid, "train") for sid in lab["train"][0]] + [(sid, "test") for sid in lab["test"][0]]
    row_keys_U = [f"{u}::{w}" for u, w in rows_U]
    users_U = np.array([u for u, _ in rows_U])
    windows_U = np.array([w for _, w in rows_U])
    y_U = np.concatenate([lab["train"][1], lab["test"][1]])
    hosts = sorted(ev_tt["host"].unique().to_list())
    dense_U = FF.events_dense_counts(ev_tt, [(w, u) for u, w in rows_U], hosts)
    print(f"  U pool {len(rows_U)} rows, {len(hosts)} hosts, dense {dense_U.shape} ({time.time()-t0:.1f}s)", flush=True)
    # U rowkey frames
    b0_U = pd.concat([_rowkey_frame(b0["train"], "train"), _rowkey_frame(b0["test"], "test")]).reindex(row_keys_U)
    b1_U = pd.concat([_rowkey_frame(b1s["train"], "train"), _rowkey_frame(b1s["test"], "test")]).reindex(row_keys_U)
    b3_U = pd.concat([_rowkey_frame(b3["train"], "train"), _rowkey_frame(b3["test"], "test")]).reindex(row_keys_U)
    cand_U = {m: pd.concat([_rowkey_frame(cand["train"][m], "train"),
                            _rowkey_frame(cand["test"][m], "test")]).reindex(row_keys_U)
              for m in CANDIDATES}
    # folds via campaign.user_folds (row order MUST match U frames)
    pool_flags = pl.DataFrame({"sample_id": users_U, "window": windows_U, "flag": y_U})
    folds = {seed: C.user_folds(pool_flags, n_splits=5, seed=seed) for seed in FOLD_SEEDS}
    for seed in FOLD_SEEDS:
        assert len(folds[seed]["row_fold"]) == len(row_keys_U)
    print(f"  folds hashes: { {s: folds[s]['hash'][:16] for s in FOLD_SEEDS} }", flush=True)
    # vocab/fit helper for train-only domains
    train_mask_U = windows_U == "train"
    test_mask_U = windows_U == "test"
    return {
        "t0": t0, "lab": lab, "b0": b0, "b1s": b1s, "b3": b3, "cand": cand,
        "ev_tt": ev_tt, "rows_U": rows_U, "row_keys_U": row_keys_U,
        "users_U": users_U, "windows_U": windows_U, "y_U": y_U,
        "hosts": hosts, "dense_U": dense_U, "b0_U": b0_U, "b1_U": b1_U, "b3_U": b3_U,
        "cand_U": cand_U, "folds": folds,
        "train_mask_U": train_mask_U, "test_mask_U": test_mask_U,
        "m1_base": m1_base, "cand_cols": {"struct": st_cols, "all_base": all_cols, "all_base+hist": allh_cols},
    }


def _history_builder_U(prep):
    print("[prep] HistoryBuilder (train+test events) ...", flush=True)
    t = time.time()
    hb = FF.HistoryBuilder(prep["ev_tt"], windows=("train", "test"))
    print(f"  HistoryBuilder ready ({time.time()-t:.1f}s)", flush=True)
    return hb


# --------------------------------------------------------------------------
# U, D3, D1, T1 tracks
# --------------------------------------------------------------------------
def run_u_track(prep, hb, tuned_params):
    t0 = time.time()
    print("[U] 5-fold grouped CV x 3 seeds (fold-local vocab) ...", flush=True)
    U = prep
    dense, hosts = U["dense_U"], U["hosts"]
    rows_U, row_keys_U, users_U, y_U = U["rows_U"], U["row_keys_U"], U["users_U"], U["y_U"]
    results = {}
    oofs_store = {}
    for seed in FOLD_SEEDS:
        fold_assign = np.array(U["folds"][seed]["row_fold"])
        oofs = {m: np.zeros(len(y_U)) for m in MODELS_ALL}
        t_seed = time.time()
        for k in range(5):
            tr = np.where(fold_assign != k)[0]
            va = np.where(fold_assign == k)[0]
            fit_mask = fold_assign != k
            vocab = FF.vocab_from_dense(dense, hosts, users_U, fit_mask, top_n=200)
            bag = FF.hostbag_frame(dense, hosts, vocab, row_keys_U)
            b0_U, b1_U = U["b0_U"], U["b1_U"]
            b2b = b0_U.join(bag, how="left")
            b2c = b0_U.join(b1_U, how="left").join(bag, how="left")
            hist_block = hb.transform(rows_U, vocab, row_keys=row_keys_U)
            b2ch = b2c.join(hist_block, how="left")
            frames = {
                "B0": b0_U, "B1": b0_U.join(b1_U, how="left"),
                "B2b": b2b, "B2c": b2c, "B2ch": b2ch,
                "B3": U["b3_U"], "struct": U["cand_U"]["struct"],
                "all_base": U["cand_U"]["all_base"],
                "all_base+hist": U["cand_U"]["all_base+hist"],
            }
            for m in MODELS_ALL:
                params = tuned_params if m == "B2c-tuned" else XGB_FIXED
                X = (b2c if m == "B2c-tuned" else frames[m]).to_numpy(np.float32)
                model = xgb.XGBClassifier(**params)
                model.fit(X[tr], y_U[tr])
                oofs[m][va] = model.predict_proba(X[va])[:, 1]
        oofs_store[seed] = oofs
        seed_res = {}
        for m in MODELS_ALL:
            r = _split_metrics(y_U, oofs[m], row_keys_U, users_U,
                               U["train_mask_U"], U["test_mask_U"])
            r["fold_aucs"] = [float(evaluation.evaluate(
                y_U[fold_assign == k], oofs[m][fold_assign == k],
                [rk for rk, f in zip(row_keys_U, fold_assign) if f == k])["roc_auc"])
                for k in range(5)]
            if seed == 42:
                ci = _fast_cluster_auc_ci(y_U, oofs[m], users_U, B=B_BOOT, seed=BOOTSTRAP_SEED)
                r["cluster_ci_auc"] = {"low": _j(ci["low"]), "high": _j(ci["high"]),
                                       "se": _j(ci["se"]), "method": ci["method"]}
            seed_res[m] = r
            print(f"    U seed={seed} {m:14s} AUC={r['overall']['roc_auc']:.4f} "
                  f"AP={r['overall']['average_precision']:.4f}", flush=True)
        results[str(seed)] = seed_res
        print(f"  U seed {seed} done ({time.time()-t_seed:.1f}s)", flush=True)
    # multiseed summaries
    for m in MODELS_ALL:
        aucs = [results[str(s)][m]["overall"]["roc_auc"] for s in FOLD_SEEDS]
        results.setdefault("multiseed", {})[m] = {
            "aucs": aucs, "mean_auc": float(np.mean(aucs)),
            "std_auc": float(np.std(aucs, ddof=1)),
        }
    print(f"[U] done ({time.time()-t0:.1f}s)", flush=True)
    return results, oofs_store


def run_d3_track(prep, tuned_params):
    t0 = time.time()
    print("[D3] train-only 2-fold OOF ...", flush=True)
    ids_tr = prep["lab"]["train"][0]
    y_tr = prep["lab"]["train"][1]
    row_keys_tr = [f"{u}::train" for u in ids_tr]
    dense_tr = prep["dense_U"][:len(ids_tr)]
    hosts = prep["hosts"]
    users_tr = prep["users_U"][:len(ids_tr)]
    vocab = FF.vocab_from_dense(dense_tr, hosts, users_tr, np.ones(len(ids_tr), bool), top_n=200)
    bag = FF.hostbag_frame(dense_tr, hosts, vocab, row_keys_tr)
    b0 = _rowkey_frame(prep["b0"]["train"], "train").reindex(row_keys_tr)
    b1 = _rowkey_frame(prep["b1s"]["train"], "train").reindex(row_keys_tr)
    b3 = _rowkey_frame(prep["b3"]["train"], "train").reindex(row_keys_tr)
    b2b = b0.join(bag, how="left")
    b2c = b0.join(b1, how="left").join(bag, how="left")
    frames = {"B0": b0, "B1": b0.join(b1, how="left"), "B2b": b2b, "B2c": b2c,
              "B2ch": b2c,  # no earlier window for train rows -> history block degenerate
              "B3": b3, "struct": _rowkey_frame(prep["cand"]["train"]["struct"], "train").reindex(row_keys_tr),
              "all_base": _rowkey_frame(prep["cand"]["train"]["all_base"], "train").reindex(row_keys_tr),
              "all_base+hist": _rowkey_frame(prep["cand"]["train"]["all_base+hist"], "train").reindex(row_keys_tr)}
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(len(y_tr)), y_tr))
    oofs = {}
    for m in MODELS_ALL:
        params = tuned_params if m == "B2c-tuned" else XGB_FIXED
        X = (b2c if m == "B2c-tuned" else frames[m]).to_numpy(np.float32)
        oof = np.zeros(len(y_tr))
        for tr, va in folds:
            model = xgb.XGBClassifier(**params)
            model.fit(X[tr], y_tr[tr])
            oof[va] = model.predict_proba(X[va])[:, 1]
        oofs[m] = oof
    out = {}
    for m in MODELS_ALL:
        r = _eval_dict(y_tr, oofs[m], row_keys_tr)
        r["fold_aucs"] = [float(evaluation.evaluate(y_tr[va], oofs[m][va],
                                                     [row_keys_tr[i] for i in va])["roc_auc"])
                          for _, va in folds]
        out[m] = r
        print(f"    D3 {m:14s} AUC={r['roc_auc']:.4f} AP={r['average_precision']:.4f}", flush=True)
    print(f"[D3] done ({time.time()-t0:.1f}s)", flush=True)
    return out


def _d1_events_cols(cut: str, cols=("sample_id", "ts", "host")):
    end_cut = datetime.strptime(cut + " 23:59:59", "%Y-%m-%d %H:%M:%S")
    lf = data.scan_events("train").select(list(cols))
    fit = lf.filter(pl.col("ts") <= pl.lit(end_cut).cast(pl.Datetime("us"))).collect()
    score = lf.filter(pl.col("ts") > pl.lit(end_cut).cast(pl.Datetime("us"))).collect()
    return fit, score


def run_d1_track(prep, tuned_params, cuts=("2010-06-30", "2010-04-30")):
    t0 = time.time()
    print("[D1] temporal proxy (two cutoffs) ...", flush=True)
    ids_tr = prep["lab"]["train"][0]
    y_tr = prep["lab"]["train"][1]
    out = {}
    for cut in cuts:
        t = time.time()
        d = C.temporal_proxy(cut, top_n_hosts=200)
        blocks_fit = {k: v.reindex(ids_tr).astype(np.float64) for k, v in d["blocks_fit"].items()}
        blocks_score = {k: v.reindex(ids_tr).astype(np.float64) for k, v in d["blocks_score"].items()}
        vocab = d["vocab"]
        # B2ch history block via HistoryBuilder on the two halves
        fit_ev, score_ev = _d1_events_cols(cut, cols=("sample_id", "ts", "host"))
        ev_half = pl.concat([
            fit_ev.with_columns(pl.lit("train").alias("window")),
            score_ev.with_columns(pl.lit("test").alias("window")),
        ], how="vertical")
        # calendar days for halves
        cut_dt = datetime.strptime(cut, "%Y-%m-%d")
        end_dt = datetime.strptime("2010-08-31", "%Y-%m-%d")
        start_dt = datetime.strptime("2010-01-02", "%Y-%m-%d")
        wd = {"train": (cut_dt - start_dt).days + 1, "test": (end_dt - cut_dt).days}
        hb = FF.HistoryBuilder(ev_half, windows=("train", "test"),
                               window_end={"train": cut, "test": "2010-08-31"}, window_days=wd)
        rows_h = [(u, "train") for u in ids_tr] + [(u, "test") for u in ids_tr]
        keys_h = [f"{u}::train" for u in ids_tr] + [f"{u}::test" for u in ids_tr]
        hist = hb.transform(rows_h, vocab, row_keys=keys_h)
        hist_fit = hist.loc[[f"{u}::train" for u in ids_tr]].copy()
        hist_fit.index = ids_tr  # align with blocks_* sample_id index
        hist_score = hist.loc[[f"{u}::test" for u in ids_tr]].copy()
        hist_score.index = ids_tr
        X_b2ch_fit = blocks_fit["B2c"].join(hist_fit, how="left")
        X_b2ch_score = blocks_score["B2c"].join(hist_score, how="left")
        # B0/B1/B2b/B2c/B2ch/B2c-tuned; B3 D1 optional (main cut only, if feasible)
        model_feats = {
            "B0": (blocks_fit["B0"], blocks_score["B0"], XGB_FIXED),
            "B1": (blocks_fit["B1"], blocks_score["B1"], XGB_FIXED),
            "B2b": (blocks_fit["B2b"], blocks_score["B2b"], XGB_FIXED),
            "B2c": (blocks_fit["B2c"], blocks_score["B2c"], XGB_FIXED),
            "B2ch": (X_b2ch_fit, X_b2ch_score, XGB_FIXED),
            "B2c-tuned": (blocks_fit["B2c"], blocks_score["B2c"], tuned_params),
        }
        # candidate struct (fold-local compliant: no fitted vocab)
        fit_struct_ev, score_struct_ev = _d1_events_cols(cut, cols=("sample_id", "ts", "host"))
        st_fit = M1F.structural_features("train", events=fit_struct_ev).reindex(ids_tr)
        st_score = M1F.structural_features("train", events=score_struct_ev).reindex(ids_tr)
        model_feats["struct"] = (st_fit, st_score, XGB_FIXED)
        cut_res = {"vocab_size": len(vocab), "n_events_fit": d["n_events_fit"],
                   "n_events_score": d["n_events_score"], "models": {}}
        for m, (Xf, Xs, params) in model_feats.items():
            model = xgb.XGBClassifier(**params)
            model.fit(Xf.to_numpy(np.float32), y_tr)
            score = model.predict_proba(Xs.to_numpy(np.float32))[:, 1]
            r = _eval_dict(y_tr, score, ids_tr)
            cut_res["models"][m] = r
            print(f"    D1 {cut} {m:10s} AUC={r['roc_auc']:.4f} AP={r['average_precision']:.4f}", flush=True)
        # B3 main cut (reference; may be skipped with --skip-b3-d1)
        if cut == cuts[0] and not SKIP_B3_D1:
            try:
                b3fit, b3score = _d1_events_cols(cut, cols=("sample_id", "ts", "host", "path"))
                tax = FF.b3_taxonomy()
                Xf = FF.b3_from_events(b3fit, ids_tr, tax)
                Xs = FF.b3_from_events(b3score, ids_tr, tax)
                model = xgb.XGBClassifier(**XGB_FIXED)
                model.fit(Xf.to_numpy(np.float32), y_tr)
                score = model.predict_proba(Xs.to_numpy(np.float32))[:, 1]
                r = _eval_dict(y_tr, score, ids_tr)
                cut_res["models"]["B3"] = r
                print(f"    D1 {cut} B3         AUC={r['roc_auc']:.4f} AP={r['average_precision']:.4f}", flush=True)
            except Exception as e:  # pragma: no cover - reference only
                cut_res["models"]["B3_error"] = str(e)
        out[cut] = cut_res
        print(f"  D1 {cut} done ({time.time()-t:.1f}s)", flush=True)
    print(f"[D1] done ({time.time()-t0:.1f}s)", flush=True)
    return out


SKIP_B3_D1 = False


def _t1_training_features(prep, hb, tuned_params):
    """Build T1 feature frames: fit on train rows (no history), score test rows (train history)."""
    ids_tr = prep["lab"]["train"][0]
    ids_te = prep["lab"]["test"][0]
    keys_tr = [f"{u}::train" for u in ids_tr]
    keys_te = [f"{u}::test" for u in ids_te]
    dense_all, hosts = prep["dense_U"], prep["hosts"]
    users_U = prep["users_U"]
    n_tr = len(ids_tr)
    dense_tr = dense_all[:n_tr]
    dense_te = dense_all[n_tr:]
    vocab_t1 = FF.vocab_from_dense(dense_tr, hosts, prep["users_U"][:n_tr],
                                   np.ones(n_tr, bool), top_n=200)
    bag_tr = FF.hostbag_frame(dense_tr, hosts, vocab_t1, keys_tr)
    bag_te = FF.hostbag_frame(dense_te, hosts, vocab_t1, keys_te)
    b0_tr = _rowkey_frame(prep["b0"]["train"], "train").reindex(keys_tr)
    b0_te = _rowkey_frame(prep["b0"]["test"], "test").reindex(keys_te)
    b1_tr = _rowkey_frame(prep["b1s"]["train"], "train").reindex(keys_tr)
    b1_te = _rowkey_frame(prep["b1s"]["test"], "test").reindex(keys_te)
    b3_tr = _rowkey_frame(prep["b3"]["train"], "train").reindex(keys_tr)
    b3_te = _rowkey_frame(prep["b3"]["test"], "test").reindex(keys_te)
    # B2ch history block: train rows have no history; test rows have train history
    rows = [(u, "train") for u in ids_tr] + [(u, "test") for u in ids_te]
    keys = keys_tr + keys_te
    hist = hb.transform(rows, vocab_t1, row_keys=keys)
    hist_tr = hist.loc[keys_tr]
    hist_te = hist.loc[keys_te]
    b2b_tr = b0_tr.join(bag_tr, how="left")
    b2b_te = b0_te.join(bag_te, how="left")
    b2c_tr = b0_tr.join(b1_tr, how="left").join(bag_tr, how="left")
    b2c_te = b0_te.join(b1_te, how="left").join(bag_te, how="left")
    b2ch_tr = b2c_tr.join(hist_tr, how="left")
    b2ch_te = b2c_te.join(hist_te, how="left")
    c_tr = {m: _rowkey_frame(prep["cand"]["train"][m], "train").reindex(keys_tr) for m in CANDIDATES}
    c_te = {m: _rowkey_frame(prep["cand"]["test"][m], "test").reindex(keys_te) for m in CANDIDATES}
    frames_tr = {"B0": b0_tr, "B1": b0_tr.join(b1_tr, how="left"), "B2b": b2b_tr,
                 "B2c": b2c_tr, "B2ch": b2ch_tr, "B3": b3_tr, **c_tr}
    frames_te = {"B0": b0_te, "B1": b0_te.join(b1_te, how="left"), "B2b": b2b_te,
                 "B2c": b2c_te, "B2ch": b2ch_te, "B3": b3_te, **c_te}
    # align candidate column sets
    for m in CANDIDATES:
        frames_tr[m] = frames_tr[m].reindex(columns=c_tr[m].columns)
        frames_te[m] = frames_te[m].reindex(columns=c_te[m].columns)
    return frames_tr, frames_te, vocab_t1


def run_t1_track(prep, hb, tuned_params, model_seeds=MODEL_SEEDS):
    t0 = time.time()
    print("[T1] train -> test ...", flush=True)
    ids_tr, y_tr = prep["lab"]["train"]
    ids_te, y_te = prep["lab"]["test"]
    keys_te = [f"{u}::test" for u in ids_te]
    frames_tr, frames_te, vocab_t1 = _t1_training_features(prep, hb, tuned_params)
    out = {"vocab_size": len(vocab_t1), "models": {}}
    scores42 = {}
    for m in FAMILY_ALL + CANDIDATES:
        params = tuned_params if m == "B2c-tuned" else XGB_FIXED
        Xtr = (frames_tr["B2c"] if m == "B2c-tuned" else frames_tr[m])
        Xte = (frames_te["B2c"] if m == "B2c-tuned" else frames_te[m])
        seeds = MODEL_SEEDS if m in CANDIDATES else [42]
        seed_res = {}
        for sd in seeds:
            p = dict(params)
            p["random_state"] = sd
            score = _fit_xgb(Xtr.to_numpy(np.float32), y_tr, Xte.to_numpy(np.float32), p)
            r = _eval_dict(y_te, score, keys_te)
            seed_res[str(sd)] = r
            if sd == 42:
                scores42[m] = score
                print(f"    T1 {m:14s} AUC={r['roc_auc']:.4f} AP={r['average_precision']:.4f}", flush=True)
        out["models"][m] = {"n_features": int(Xtr.shape[1]), "seeds": seed_res}
    out["_scores_seed42"] = scores42
    out["_keys_te"] = keys_te
    print(f"[T1] done ({time.time()-t0:.1f}s)", flush=True)
    return out


# --------------------------------------------------------------------------
# T2 pipeline (invoked inside milestone evaluator; also dry-run on test)
# --------------------------------------------------------------------------
def build_target_features_oot(prep, hb_tt, tuned_params):
    """Build all target (oot) feature frames for family + candidates.
    Called ONLY inside the ledgered evaluator context."""
    print("[T2] building oot features (evaluator context) ...", flush=True)
    t0 = time.time()
    ids_oot = data.load_labels("oot").sort("sample_id")["sample_id"].to_list()
    y_oot = data.load_labels("oot").sort("sample_id")["flag"].to_numpy().astype(int)
    keys_oot = [f"{u}::oot" for u in ids_oot]
    ev_oot = data.scan_events("oot").select(["sample_id", "ts", "host", "path"]).collect()
    ev_oot = ev_oot.with_columns(pl.lit("oot").alias("window"))
    # W1 / B3 target features
    b0_oot = FF.get_b0("oot")
    b1s_oot = FF.get_seed_rules("oot")
    b3_oot = FF.get_b3("oot")
    # host bag / history target features with T2 vocab (fit on train+test)
    vocab_T2 = FF.vocab_from_dense(prep["dense_U"], prep["hosts"], prep["users_U"],
                                   np.ones(len(prep["users_U"]), bool), top_n=200)
    dense_oot = FF.events_dense_counts(ev_oot, [("oot", u) for u in ids_oot], prep["hosts"])
    bag_oot = FF.hostbag_frame(dense_oot, prep["hosts"], vocab_T2, keys_oot)
    b0o = _rowkey_frame(b0_oot, "oot").reindex(keys_oot)
    b1o = _rowkey_frame(b1s_oot, "oot").reindex(keys_oot)
    b3o = _rowkey_frame(b3_oot, "oot").reindex(keys_oot)
    # HistoryBuilder with train+test+oot events (fit-domain vocab train+test)
    ev_all = pl.concat([prep["ev_tt"], ev_oot], how="vertical")
    hb_all = FF.HistoryBuilder(ev_all, windows=("train", "test", "oot"))
    rows_oot = [(u, "oot") for u in ids_oot]
    hist_oot = hb_all.transform(rows_oot, vocab_T2, row_keys=keys_oot)
    # also history blocks for train+test training rows (same hb_all, vocab_T2)
    ids_tr, ids_te = prep["lab"]["train"][0], prep["lab"]["test"][0]
    rows_tt = [(u, "train") for u in ids_tr] + [(u, "test") for u in ids_te]
    keys_tt = [f"{u}::train" for u in ids_tr] + [f"{u}::test" for u in ids_te]
    hist_tt = hb_all.transform(rows_tt, vocab_T2, row_keys=keys_tt)
    # build T2 frames: train+test rows and oot rows
    frames_fit, frames_oot = {}, {}
    b0_tr, b1_tr = _rowkey_frame(prep["b0"]["train"], "train"), _rowkey_frame(prep["b1s"]["train"], "train")
    b0_te, b1_te = _rowkey_frame(prep["b0"]["test"], "test"), _rowkey_frame(prep["b1s"]["test"], "test")
    b3_tr, b3_te = _rowkey_frame(prep["b3"]["train"], "train"), _rowkey_frame(prep["b3"]["test"], "test")
    # hostbag for train/test with T2 vocab
    dense_tr = prep["dense_U"][:len(ids_tr)]
    dense_te = prep["dense_U"][len(ids_tr):]
    keys_tr = [f"{u}::train" for u in ids_tr]
    keys_te = [f"{u}::test" for u in ids_te]
    bag_tr = FF.hostbag_frame(dense_tr, prep["hosts"], vocab_T2, keys_tr)
    bag_te = FF.hostbag_frame(dense_te, prep["hosts"], vocab_T2, keys_te)
    # align on keys_tt order = train then test
    b0_tt = pd.concat([b0_tr.reindex(keys_tr), b0_te.reindex(keys_te)]).reindex(keys_tt)
    b1_tt = pd.concat([b1_tr.reindex(keys_tr), b1_te.reindex(keys_te)]).reindex(keys_tt)
    bag_tt = pd.concat([bag_tr.reindex(keys_tr), bag_te.reindex(keys_te)]).reindex(keys_tt)
    b3_tt = pd.concat([b3_tr.reindex(keys_tr), b3_te.reindex(keys_te)]).reindex(keys_tt)
    b0_t, b1_t = b0_tr.reindex(keys_tr), b1_tr.reindex(keys_tr)
    b0_e, b1_e = b0_te.reindex(keys_te), b1_te.reindex(keys_te)
    # B2c/B2ch training frames (train rows first then test rows in keys_tt order)
    b2b_tr = b0_tr.reindex(keys_tr).join(bag_tr.reindex(keys_tr), how="left")
    b2b_te = b0_te.reindex(keys_te).join(bag_te.reindex(keys_te), how="left")
    b2c_tr = b0_tr.reindex(keys_tr).join(b1_tr.reindex(keys_tr), how="left").join(bag_tr.reindex(keys_tr), how="left")
    b2c_te = b0_te.reindex(keys_te).join(b1_te.reindex(keys_te), how="left").join(bag_te.reindex(keys_te), how="left")
    b2ch_tr = b2c_tr.join(hist_tt.loc[keys_tr], how="left")
    b2ch_te = b2c_te.join(hist_tt.loc[keys_te], how="left")
    b2b_tt = pd.concat([b2b_tr, b2b_te]).reindex(keys_tt)
    b2c_tt = pd.concat([b2c_tr, b2c_te]).reindex(keys_tt)
    b2ch_tt = pd.concat([b2ch_tr, b2ch_te]).reindex(keys_tt)
    b2b_oot = b0o.join(bag_oot, how="left")
    b2c_oot = b0o.join(b1o, how="left").join(bag_oot, how="left")
    b2ch_oot = b2c_oot.join(hist_oot, how="left")
    frames_fit = {
        "B0": b0_tt, "B1": pd.concat([b0_tr.reindex(keys_tr).join(b1_tr.reindex(keys_tr), how="left"),
                                      b0_te.reindex(keys_te).join(b1_te.reindex(keys_te), how="left")]).reindex(keys_tt),
        "B2b": b2b_tt, "B2c": b2c_tt, "B2ch": b2ch_tt,
        "B3": b3_tt,
    }
    frames_oot = {
        "B0": b0o, "B1": b0o.join(b1o, how="left"), "B2b": b2b_oot,
        "B2c": b2c_oot, "B2ch": b2ch_oot, "B3": b3o,
    }
    # candidates: train+test features + oot features (model1 cache + hs)
    # hs for oot: compute from base features (train/test/oot); no labels used
    base_only = {}
    for s in ("train", "test", "oot"):
        b = pd.read_parquet(PROJECT_ROOT / f".cache/campaign/model1_feats_{s}.parquet").set_index("sample_id").astype(np.float32)
        base_only[s] = b
    hs_all = M1R.build_asof_history_features(base_only)
    cols_all = prep["cand_cols"]
    all_cols = cols_all["all_base"]
    for m in CANDIDATES:
        c_train = pd.concat([_rowkey_frame(prep["m1_base"]["train"][cols_all[m]], "train"),
                             _rowkey_frame(prep["m1_base"]["test"][cols_all[m]], "test")]).reindex(keys_tt)
        if m == "all_base+hist":
            oot_df = base_only["oot"][all_cols].join(hs_all["oot"], how="left").reindex(columns=cols_all[m])
        else:
            oot_df = base_only["oot"][cols_all[m]]
        frames_fit[m] = c_train
        frames_oot[m] = _rowkey_frame(oot_df, "oot").reindex(keys_oot)
    print(f"  oot feature build done ({time.time()-t0:.1f}s)", flush=True)
    return {
        "ids_oot": ids_oot, "y_oot": y_oot, "keys_oot": keys_oot,
        "keys_tt": keys_tt, "ev_all": ev_all, "vocab_T2": vocab_T2,
        "frames_fit": frames_fit, "frames_oot": frames_oot,
        "frames_tt": {"B0": frames_fit["B0"]},
        "cand": {m: (frames_fit[m], frames_oot[m]) for m in CANDIDATES},
    }


def run_t2_models(prep, target, tuned_params, model_seeds=MODEL_SEEDS):
    """Fit T2 models on train+test rows and score target (oot in execute / test in dry-run)."""
    ids_tr, y_tr = prep["lab"]["train"]
    ids_te, y_te = prep["lab"]["test"]
    y_tt = np.concatenate([y_tr, y_te])
    keys_tt = target["keys_tt"]
    ids_tgt = target["ids_tgt"]
    keys_tgt = target["keys_tgt"]
    y_tgt = target["y_tgt"]
    frames_fit = target["frames_fit"]
    frames_tgt = target["frames_tgt"]
    out = {"models": {}, "scores_seed42": {}}
    for m in FAMILY_ALL + CANDIDATES:
        params = tuned_params if m == "B2c-tuned" else XGB_FIXED
        Xtr = (frames_fit["B2c"] if m == "B2c-tuned" else frames_fit[m])
        Xte = (frames_tgt["B2c"] if m == "B2c-tuned" else frames_tgt[m])
        Xtr = Xtr.reindex(keys_tt)
        Xte = Xte.reindex(keys_tgt)
        seeds = MODEL_SEEDS if m in CANDIDATES else [42]
        seed_res = {}
        for sd in seeds:
            p = dict(params)
            p["random_state"] = sd
            score = _fit_xgb(Xtr.to_numpy(np.float32), y_tt, Xte.to_numpy(np.float32), p)
            r = _eval_dict(y_tgt, score, keys_tgt)
            seed_res[str(sd)] = r
            if sd == 42:
                out["scores_seed42"][m] = score
                print(f"    T2 {m:14s} AUC={r['roc_auc']:.4f} AP={r['average_precision']:.4f}", flush=True)
        out["models"][m] = {"n_features": int(Xtr.shape[1]), "seeds": seed_res}
    out["_keys_tgt"] = keys_tgt
    out["_y_tgt"] = y_tgt
    return out


def _pair_delta(y, a, b, ids, groups=None, B=B_BOOT, seed=BOOTSTRAP_SEED):
    d = evaluation.paired_delta(y, a, b, ids, B=B, seed=seed, groups=groups)
    return {
        "delta": {m: _j(d["delta"][m]) for m in ("roc_auc", "average_precision", "recall_at_5pct")},
        "ci_low": {m: _j(d["ci_low"][m]) for m in ("roc_auc", "average_precision", "recall_at_5pct")},
        "ci_high": {m: _j(d["ci_high"][m]) for m in ("roc_auc", "average_precision", "recall_at_5pct")},
        "se": {m: _j(d["se"][m]) for m in ("roc_auc", "average_precision", "recall_at_5pct")},
        "mde80": {m: _j(d["mde80"][m]) for m in ("roc_auc", "average_precision", "recall_at_5pct")},
        "p_two_sided": {m: _j(d["p_two_sided"][m]) for m in ("roc_auc", "average_precision", "recall_at_5pct")},
        "B": d["B"], "seed": d["seed"], "n_skipped": d["n_skipped"],
        "n_groups": d.get("n_groups"), "n_pos_groups": d.get("n_pos_groups"),
    }


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--skip-b3-d1", action="store_true")
    args = ap.parse_args()
    global SKIP_B3_D1
    SKIP_B3_D1 = args.skip_b3_d1
    if args.dry_run == args.execute:
        ap.error("pass exactly one of --dry-run / --execute")
    t_all = time.time()
    if args.execute:
        n_reads = C.ledger_read_count()
        if n_reads >= 2:
            raise SystemExit(f"refusing read2: ledger already has {n_reads} reads")

    prep = _prepare_discovery()
    hb_tt = _history_builder_U(prep)

    # ---- fast dry-run: validate T2 pipeline code path with test as pseudo-target ----
    if args.dry_run:
        print("[dry-run] fast validation: T2 pipeline with test rows as pseudo-target (no oot touched) ...", flush=True)
        tuned_params = dict(XGB_FIXED)
        ids_tr = prep["lab"]["train"][0]
        ids_te = prep["lab"]["test"][0]
        keys_tr = [f"{u}::train" for u in ids_tr]
        keys_te = [f"{u}::test" for u in ids_te]
        frames_tr, frames_te, _ = _t1_training_features(prep, hb_tt, tuned_params)
        keys_tt = keys_tr + keys_te
        pseudo_fit = {m: pd.concat([frames_tr[m], frames_te[m]]).reindex(keys_tt) for m in frames_tr}
        pseudo = {
            "keys_tt": keys_tt, "keys_tgt": keys_te, "ids_tgt": ids_te,
            "y_tgt": prep["lab"]["test"][1],
            "frames_fit": pseudo_fit, "frames_tgt": frames_te,
        }
        _ = run_t2_models(prep, pseudo, tuned_params)
        print("[dry-run] fast validation OK; no files written, no oot read", flush=True)
        print(f"[dry-run] elapsed {time.time()-t_all:.1f}s", flush=True)
        return

    # ---- D1 + tuned grid selection (only discovery) ----
    d1_main = C.temporal_proxy("2010-06-30", top_n_hosts=200)
    print("[D1] B2c-tuned 18-config grid selection (cut 2010-06-30, seed 42) ...", flush=True)
    t_grid = time.time()
    Xf = d1_main["blocks_fit"]["B2c"].reindex(prep["lab"]["train"][0]).to_numpy(np.float32)
    Xs = d1_main["blocks_score"]["B2c"].reindex(prep["lab"]["train"][0]).to_numpy(np.float32)
    y_tr = prep["lab"]["train"][1]
    grid_rows = []
    for depth, n_est, lr in GRID:
        params = _xgb_params(depth, n_est, lr)
        score = _fit_xgb(Xf, y_tr, Xs, params)
        auc = _eval_dict(y_tr, score, prep["lab"]["train"][0])["roc_auc"]
        grid_rows.append({"depth": depth, "n_estimators": n_est, "learning_rate": lr,
                          "d1_auc": _j(auc)})
    best_g = max(grid_rows, key=lambda r: r["d1_auc"])
    tuned_params = _xgb_params(best_g["depth"], best_g["n_estimators"], best_g["learning_rate"])
    print(f"  best grid: {best_g} ({time.time()-t_grid:.1f}s)", flush=True)

    # ---- discovery tracks ----
    u_res, u_oofs = run_u_track(prep, hb_tt, tuned_params)
    d3_res = run_d3_track(prep, tuned_params)
    # save b2c grid first? Keep in memory.
    # D1 detailed track (includes recomputing B2c/proxy; reuse? temporal_proxy cached? recompute; ok)
    d1_res = run_d1_track(prep, tuned_params)
    t1_res = run_t1_track(prep, hb_tt, tuned_params)
    t1_scores = t1_res.pop("_scores_seed42")
    t1_keys = t1_res.pop("_keys_te")

    # ---- T2/T1 selected comparisons helper ----
    def analyze_after_t2(t2_res, target, t2_is_oot: bool, read_info=None):
        keys_tt = target["keys_tt"]
        keys_tgt = target["keys_tgt"]
        y_tgt = target["y_tgt"]
        y_tt = np.concatenate([prep["lab"]["train"][1], prep["lab"]["test"][1]])
        t2_models = t2_res["models"]
        # strongest baseline = max T2 AUC seed42 among FAMILY; tie fewer features
        fam_auc = {m: t2_models[m]["seeds"]["42"]["roc_auc"] for m in FAMILY}
        max_auc = max(fam_auc.values())
        tied = [m for m in FAMILY if abs(fam_auc[m] - max_auc) < 1e-12]
        strongest = min(tied, key=lambda m: t2_models[m]["n_features"])
        base_hash = C._canonical_hash({
            "strongest_baseline": strongest,
            "n_features": t2_models[strongest]["n_features"],
            "params": (tuned_params if strongest == "B2c-tuned" else XGB_FIXED),
            "seed": 42,
        })
        # fit strongest baseline for model seeds 43/44 too (S4 same-seed comparison)
        Xtr_b = target["frames_fit"]["B2c" if strongest == "B2c-tuned" else strongest].reindex(keys_tt)
        Xte_b = target["frames_tgt"]["B2c" if strongest == "B2c-tuned" else strongest].reindex(keys_tgt)
        for msd in MODEL_SEEDS:
            if str(msd) in t2_models[strongest]["seeds"]:
                continue
            p = dict(tuned_params if strongest == "B2c-tuned" else XGB_FIXED)
            p["random_state"] = msd
            sc = _fit_xgb(Xtr_b.to_numpy(np.float32), y_tt, Xte_b.to_numpy(np.float32), p)
            t2_models[strongest]["seeds"][str(msd)] = _eval_dict(y_tgt, sc, keys_tgt)
        # candidate deltas vs strongest baseline on T2
        tgt_comparisons = {}
        for cand in CANDIDATES:
            for label, scores in (("seed42", t2_res["scores_seed42"]),):
                if strongest in scores and cand in scores:
                    tgt_comparisons[f"{cand} - {strongest}"] = _pair_delta(
                        y_tgt, scores[cand], scores[strongest], keys_tgt)
        # T2 candidate vs baseline seeds 43/44 point deltas (same model seed)
        seed_deltas = {}
        base_scores_by_seed = t2_models[strongest]["seeds"]
        for cand in CANDIDATES:
            sd = {}
            for msd in MODEL_SEEDS:
                ca = t2_models[cand]["seeds"][str(msd)]["roc_auc"]
                ba = base_scores_by_seed[str(msd)]["roc_auc"]
                sd[str(msd)] = {"cand_auc": _j(ca), "baseline_auc": _j(ba), "delta": _j(ca - ba)}
            seed_deltas[cand] = sd
        # T1 deltas candidate vs strongest
        t1_comp = {}
        for cand in CANDIDATES:
            t1_comp[f"{cand} - {strongest}"] = _pair_delta(
                prep["lab"]["test"][1], t1_scores[cand], t1_scores[strongest], t1_keys)
        # U deltas candidate vs strongest (seed 42 primary; cluster bootstrap groups)
        u_comp = {}
        for cand in CANDIDATES:
            u_comp[f"{cand} - {strongest}_seed42"] = _pair_delta(
                prep["y_U"], u_oofs[42][cand], u_oofs[42][strongest],
                prep["row_keys_U"], groups=prep["users_U"])
        # D1 deltas candidate vs strongest (main cut; if candidate missing skip)
        d1_comp = {}
        main_cut = next(iter(d1_res))
        for cand in CANDIDATES:
            if cand in d1_res[main_cut]["models"] and strongest in d1_res[main_cut]["models"]:
                d1_comp[f"{cand} - {strongest}"] = {
                    "cand_auc": d1_res[main_cut]["models"][cand]["roc_auc"],
                    "baseline_auc": d1_res[main_cut]["models"][strongest]["roc_auc"],
                    "delta": d1_res[main_cut]["models"][cand]["roc_auc"] - d1_res[main_cut]["models"][strongest]["roc_auc"],
                }
        # ceiling branch & S1 preview (based on strongest baseline T2 AUC seed42)
        auc_base = max_auc
        headroom = 1.0 - auc_base
        branch = "C" if auc_base >= 0.97 else "O"
        s1_preview = {}
        for cand in CANDIDATES:
            d = tgt_comparisons.get(f"{cand} - {strongest}")
            if d is None:
                continue
            delta = d["delta"]["roc_auc"]
            ci_lo, ci_hi = d["ci_low"]["roc_auc"], d["ci_high"]["roc_auc"]
            mde = d["mde80"]["roc_auc"]
            rho_err = (delta / headroom) if headroom > 0 else None
            if branch == "C":
                reachable = not (auc_base >= 1.0 or headroom < (mde if mde is not None else 0.0))
                pass_s1 = bool(reachable and ci_lo is not None and ci_lo > 0 and
                               delta >= (mde or 0) and rho_err is not None and rho_err >= 0.20)
                reason = ("branch_C" if reachable else "degenerate_unreachable")
            else:
                pass_s1 = bool(ci_lo is not None and ci_lo > 0 and delta >= max(0.02, mde or 0))
                reason = "branch_O"
            # S3 guardrails (T2 AP/R@5% non-inferiority) from same paired delta
            s3 = bool(d["ci_low"]["average_precision"] is not None and d["ci_low"]["average_precision"] >= -0.03
                      and d["ci_low"]["recall_at_5pct"] is not None and d["ci_low"]["recall_at_5pct"] >= -0.05)
            # S2 preview: U seed42 cluster CI lower + 3-seed point deltas vs strongest
            u_ms = {str(sd): u_res[str(sd)][cand]["overall"]["roc_auc"] - u_res[str(sd)][strongest]["overall"]["roc_auc"]
                    for sd in FOLD_SEEDS}
            u_mean = float(np.mean(list(u_ms.values())))
            u_worst = float(min(u_ms.values()))
            s2 = bool(d is not None and u_comp.get(f"{cand} - {strongest}_seed42", {}).get("ci_low", {}).get("roc_auc", -1) >= -0.02
                      and u_mean >= -0.02 and u_worst >= -0.03)
            # S4 preview: T2 same-seed deltas >=2/3 >0 and mean >0
            sd_vals = [seed_deltas[cand][str(msd)]["delta"] for msd in MODEL_SEEDS]
            s4 = bool(sum(1 for x in sd_vals if x > 0) >= 2 and float(np.mean(sd_vals)) > 0)
            s1_preview[cand] = {
                "branch": branch, "auc_base": _j(auc_base), "headroom": _j(headroom),
                "delta_auc": _j(delta), "ci_low": _j(ci_lo), "ci_high": _j(ci_hi),
                "se": d["se"]["roc_auc"], "mde80": mde, "rho_err": _j(rho_err),
                "delta_ap": d["delta"]["average_precision"],
                "delta_r5": d["delta"]["recall_at_5pct"],
                "pass_s1_preview": pass_s1, "reason": reason,
                "absolute_floor_ok": bool(t2_models[cand]["seeds"]["42"]["roc_auc"] >= 0.90),
                "s2_preview": s2, "u_multiseed_deltas": {k: _j(v) for k, v in u_ms.items()},
                "u_mean_delta": _j(u_mean), "u_worst_delta": _j(u_worst),
                "s3_preview": s3, "s4_preview": s4,
            }
        return {
            "strongest_baseline": strongest,
            "strongest_baseline_hash": base_hash,
            "family_t2_auc_seed42": {m: _j(v) for m, v in fam_auc.items()},
            "ceiling_branch": branch,
            "auc_base": _j(auc_base), "headroom": _j(headroom),
            "t2_paired_deltas": tgt_comparisons,
            "t2_seed_deltas": seed_deltas,
            "t1_paired_deltas": t1_comp,
            "u_paired_deltas": u_comp,
            "d1_paired_deltas": d1_comp,
            "s1_preview": s1_preview,
        }

    # ---- dry-run: validate T2 pipeline using test rows as pseudo-target ----
    if args.dry_run:
        print("[dry-run] validating T2 pipeline with test rows as pseudo-target (no oot read) ...", flush=True)
        ids_te = prep["lab"]["test"][0]
        keys_te = [f"{u}::test" for u in ids_te]
        # build pseudo target frames from T1 test frames + B2ch test
        frames_tr, frames_te, _ = _t1_training_features(prep, hb_tt, tuned_params)
        keys_tr = [f"{u}::train" for u in prep["lab"]["train"][0]]
        keys_tt = keys_tr + keys_te
        pseudo_fit = {m: pd.concat([frames_tr[m], frames_te[m]]).reindex(keys_tt)
                      for m in frames_tr}
        pseudo = {
            "keys_tt": keys_tt, "keys_tgt": keys_te, "ids_tgt": ids_te,
            "y_tgt": prep["lab"]["test"][1],
            "frames_fit": pseudo_fit, "frames_tgt": frames_te,
        }
        # note: T1 frames use train-only vocab; just code-path validation
        t2_dry = run_t2_models(prep, pseudo, tuned_params)
        print("[dry-run] code path OK; no files written, no oot touched", flush=True)
        print(f"[dry-run] elapsed {time.time()-t_all:.1f}s", flush=True)
        return

    # ---- EXECUTE: one ledgered oot read ----
    def evaluator_fn():
        print("[read2] inside evaluator: loading oot events/labels ...", flush=True)
        t = time.time()
        ids_oot = data.load_labels("oot").sort("sample_id")["sample_id"].to_list()
        y_oot = data.load_labels("oot").sort("sample_id")["flag"].to_numpy().astype(int)
        keys_oot = [f"{u}::oot" for u in ids_oot]
        target = build_target_features_oot(prep, hb_tt, tuned_params)
        # assert ids align
        assert target["ids_oot"] == ids_oot
        target = {
            "keys_tt": target["keys_tt"], "keys_tgt": keys_oot, "ids_tgt": ids_oot,
            "y_tgt": y_oot, "frames_fit": target["frames_fit"],
            "frames_tgt": target["frames_oot"],
        }
        t2_res = run_t2_models(prep, target, tuned_params)
        t2_res["_keys_tgt"] = keys_oot
        t2_res["_y_tgt"] = y_oot
        print(f"[read2] evaluator done ({time.time()-t:.1f}s)", flush=True)
        return {"ore": target, "t2": t2_res}

    read2_hash = C._canonical_hash({"read": "baseline_freeze_v2.1", "family": FAMILY,
                                    "candidates": CANDIDATES, "B": B_BOOT})
    mill = C.milestone_read(
        track="T2+T1",
        candidate_hash=read2_hash,
        purpose="PROTOCOL_V2.1 read2 baseline freeze: full pre-registered baseline family T2/T1 + current candidates (aggregate only)",
        B=B_BOOT,
        evaluator_fn=evaluator_fn,
    )
    res_inner = mill["result"]
    target = res_inner["ore"]
    t2_res = res_inner["t2"]
    ledger_rec = mill["ledger"]
    print(f"[read2] ledger: {ledger_rec}", flush=True)

    # post-read analysis (T2/T1/U/D1 candidate vs strongest baseline)
    print("[read2] analysis ...", flush=True)
    analysis = analyze_after_t2(t2_res, target, t2_is_oot=True, read_info=ledger_rec)

    # ---- assemble results JSON ----
    baseline_freeze = {
        "protocol": "v2.1",
        "metrics_version": evaluation.METRICS_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "experiments/campaign/c4_baseline_freeze.py",
        "ledger": ledger_rec,
        "seeds": {"folds": FOLD_SEEDS, "models": MODEL_SEEDS, "bootstrap": BOOTSTRAP_SEED},
        "B_bootstrap": B_BOOT,
        "data_fingerprint": {s: data.source_sha256(s) for s in data.SPLITS},
        "fold_hashes": {str(s): prep["folds"][s]["hash"] for s in FOLD_SEEDS},
        "baseline_family": FAMILY,
        "family_includes_B3_reference": True,
        "b2c_tuned_grid": grid_rows,
        "b2c_tuned_best": best_g,
        "b2c_tuned_params": tuned_params,
        "strongest_baseline": analysis["strongest_baseline"],
        "strongest_baseline_hash": analysis["strongest_baseline_hash"],
        "ceiling_branch": analysis["ceiling_branch"],
        "auc_base": analysis["auc_base"],
        "headroom": analysis["headroom"],
        "T2": {"models": t2_res["models"], "paired_deltas": analysis["t2_paired_deltas"],
               "seed_deltas": analysis["t2_seed_deltas"]},
        "T1": {"vocab_size": t1_res["vocab_size"], "models": t1_res["models"],
               "paired_deltas": analysis["t1_paired_deltas"]},
        "U": u_res,
        "U_paired_deltas": analysis["u_paired_deltas"],
        "D1": d1_res,
        "D1_paired_deltas": analysis["d1_paired_deltas"],
        "D3": d3_res,
        "S1_preview": analysis["s1_preview"],
        "candidate_components": {
            "struct": {"dim": 48, "fit_domain": "none (no vocab/IDF/SVD) — fold-local compliant",
                       "source": "Round1 MODEL_1 (commit ef60867) + freeze_features structural patch",
                       "group": "struct"},
            "all_base": {"dim": 1464, "fit_domain": "Round1 train-split fit (host/path vocab/IDF/SVD not fold-local; tokenizer table built from 3-split path union)",
                         "source": "Round1 MODEL_1 (commit ef60867)",
                         "group": "struct+host+path+seed", "compliance_flag": "exploratory_vocab_bias_per_v2.1_4.4"},
            "all_base+hist": {"dim": 1486, "fit_domain": "same as all_base + as-of hs_ (22, strict earlier windows)",
                              "source": "Round1 MODEL_1 + freeze_features",
                              "group": "struct+host+path+seed+hist", "compliance_flag": "exploratory_vocab_bias_per_v2.1_4.4"},
        },
        "fold_local_remediation": {
            "evaluation_groups_extension": "implemented + §8.4 tests green (tests/test_campaign_harness.py)",
            "baseline_B2b_B2c_B2ch_host_vocab": "fold-local per-fold refit for U; T1 train; T2 train+test; D1 fit half; D3 train (B3 reference fixed taxonomy)",
            "history_block": "HistoryBuilder (fold-local vocab, strict as-of) — validated structurally equal to campaign.asof_features on synthetic fixture",
            "candidate_struct": "fully compliant (no fitted stats)",
            "candidate_all_base_all_base_hist": "NOT remediated in this pass — U numbers must be treated as exploratory (v2.1 §4.4); T1/T2 numbers disclosed with same Round-1 pipeline deviation",
            "path_tokenizer_domain": "Round-1 union includes oot paths; unfixed for candidate all_base (remaining TODO)",
        },
        "S5_semantic_ablation": "not computed in read2 (time/TODO); C3 semantic features live in experiments/campaign/semantics_v2.py + semantics_v2_block.py",
        "runtime_seconds": round(time.time() - t_all, 1),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "campaign_v2_baseline_freeze.json").write_text(
        json.dumps(baseline_freeze, indent=2, default=_j)
    )
    print(f"[read2] wrote results/campaign_v2_baseline_freeze.json ({time.time()-t_all:.1f}s)", flush=True)

    # ---- report ----
    write_report(baseline_freeze)
    print(f"[read2] done ({time.time()-t_all:.1f}s)", flush=True)


def _fmt(x, nd=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "NaN"
    return f"{x:.{nd}f}"


def write_report(bf: dict):
    lines = []
    ap = lines.append
    strong = bf["strongest_baseline"]
    led = bf["ledger"]
    ap("# BASELINE FREEZE — PROTOCOL_V2.1 read_index=2（基线冻结 + 候选正式读数）")
    ap("")
    ap(f"> 生成：{bf['generated_utc']} · 协议：PROTOCOL_V2 + PROTOCOL_V2.1 · metrics_version: v1 · "
       f"read_index={led['read_index']}/{led['budget_max']} (ledger `results/campaign_v2_read_ledger.jsonl`)")
    ap(f"> 脚本：`experiments/campaign/c4_baseline_freeze.py` · 结果：`results/campaign_v2_baseline_freeze.json` · "
       f"B_bootstrap={bf['B_bootstrap']} · seeds: folds={bf['seeds']['folds']}, models={bf['seeds']['models']}")
    ap("")
    ap("## 0. 摘要 / 机械判定")
    ap("")
    ap(f"- **最强基线（预注册基线家族，T2 AUC seed42 最高，并列取特征更少者）= `{strong}`**；"
       f"T2 AUC = **{_fmt(bf['auc_base'])}**；冻结哈希 `{bf['strongest_baseline_hash']}`")
    fam = bf["T2"]["models"]
    ap("- 家族 T2 AUC(seed42)：" + "；".join(
        f"`{m}` {_fmt(fam[m]['seeds']['42']['roc_auc'])} (nf={fam[m]['n_features']})" for m in FAMILY))
    ap(f"- **Ceiling 条款分支判定**：AUC_base = {_fmt(bf['auc_base'])}，headroom = {_fmt(bf['headroom'])} → "
       f"**分支 {bf['ceiling_branch']}**（触发阈值 0.97；先于 read2 写死于 PROTOCOL_V2.1 §3.2）")
    ap(f"- 候选正式读数（seed42）：" + "；".join(
        f"`{m}` T2 {_fmt(fam[m]['seeds']['42']['roc_auc'])}, T1 {_fmt(bf['T1']['models'][m]['seeds']['42']['roc_auc'])}"
        for m in CANDIDATES))
    ap("- S1 预览（read2 中间 B=2000，非最终裁决；read3 用 B=5000 冻结候选确认）：")
    for m in CANDIDATES:
        s = bf["S1_preview"].get(m)
        if not s:
            continue
        ap(f"  - `{m}`：Δ={_fmt(s['delta_auc'], 4)} [{_fmt(s['ci_low'], 4)}, {_fmt(s['ci_high'], 4)}], "
           f"SE_Δ={_fmt(s['se'])}, MDE80={_fmt(s['mde80'])}, ρ_err={_fmt(s['rho_err'], 3)}, "
           f"branch={s['branch']}, pass_S1_preview={s['pass_s1_preview']} ({s['reason']}), "
           f"abs_floor(≥0.90)_ok={s['absolute_floor_ok']}, S2_preview={s['s2_preview']}, "
           f"S3_preview={s['s3_preview']}, S4_preview={s['s4_preview']}")
    ap("- **Ceiling / 退化判定说明（PROTOCOL_V2.1 §3.2）**：AUC_base ≥ 0.97 触发分支 C；"
       "当 1 − AUC_base < 实测 MDE80 时按 §3.2 退化条款 S1 数学上不可达（see S1_preview reason）。"
       "read3 沿用同一分支并以 B=5000 最终确认；最近候选是否超过最强基线见 §2.3。")
    ap("- **披露**：read2 的候选 T2/T1 是一次性里程碑披露（PROTOCOL_V2.1 §2.3）；不得进入发现循环/候选排序/冻结；"
       "read3 仍是唯一显著性裁决。T2 = 已知用户跨时间 cohort 识别，不是新用户泛化（U 轨见 §3）。")
    ap("")
    ap("## 1. 设置与 fold-local 整改验收")
    ap("")
    ap(f"- 数据指纹：{json.dumps(bf['data_fingerprint'])}")
    ap(f"- U 折哈希（5 折 × seeds {bf['seeds']['folds']}）：{json.dumps(bf['fold_hashes'])}")
    ap(f"- B2c-tuned 网格（18 组，仅按 D1 cut 2010-06-30 AUC 选择）：best = depth {bf['b2c_tuned_best']['depth']}, "
       f"n_estimators {bf['b2c_tuned_best']['n_estimators']}, lr {bf['b2c_tuned_best']['learning_rate']} "
       f"(D1 AUC {_fmt(bf['b2c_tuned_best']['d1_auc'])})")
    rem = bf["fold_local_remediation"]
    ap("- **V2.1 §4.4 整改验收**：")
    for k, v in rem.items():
        ap(f"  - `{k}`: {v}")
    ap("- **偏差（硬披露）**：候选 `all_base` / `all_base+hist` 的 host/path 块仍为 Round-1 train-fit 管线，"
       "未做 U 折内 fold-local 重拟合；其 U 读数标注「exploratory_vocab_bias_per_v2.1_4.4」，"
       "不得进入 A 门判定/冻结报告。`struct` 全合规。B3 为历史参照（不计最强基线竞选），其 host 字典固定自 train 清单。")
    ap("- **U 轨 cluster CI 实现说明**：read2 报告为中间读数，U 的 AUC 整簇 CI 用 AUC-only 快速 bootstrap"
       "（`_fast_cluster_auc_ci`：复用 `evaluation._prepare_groups/_draw_indices`，抽取序列与 `evaluation(groups=)` "
       "完全一致，B=2000，seed 20261220；仅跳过其余 9 个指标的逐次重算以节省时间）。最终 read3 用统一 "
       "`evaluation` B=5000。T2/T1/U 候选−最强基线配对 Δ 全部走 `evaluation.paired_delta`（U 传 `groups=`）。")
    ap("- **折哈希说明**：`campaign.user_folds` 的 sha256 对唯一 (user, fold) 映射做 canonical hash；"
       "与 Round1 MODEL_1 的 row-multiset 哈希格式不同，但折分配逐行一致（seed42 已验证 assignment 相同）。")
    ap("")
    ap("## 2. 预注册基线家族 + 候选：T2 / T1（里程碑读数）")
    ap("")
    ap("### 2.1 T2（fit train+test → oot；1888 行 / 76 正例；read2 唯一 oot 读）")
    ap("")
    ap("| 模型 | 维度 | T2 AUC(seed42) | AP | R@5% | seeds 43/44 AUC |")
    ap("|---|---:|---:|---:|---:|---|")
    for m in FAMILY_ALL + CANDIDATES:
        e = fam[m]
        s42 = e["seeds"]["42"]
        other = e["seeds"].get("43"); other2 = e["seeds"].get("44")
        ostr = "—"
        if other and other2:
            ostr = f"{other['roc_auc']:.4f} / {other2['roc_auc']:.4f}"
        tag = " (基线★)" if m == strong else (" (候选)" if m in CANDIDATES else "")
        ap(f"| {m}{tag} | {e['n_features']} | {_fmt(s42['roc_auc'])} | {_fmt(s42['average_precision'])} | "
           f"{_fmt(s42['recall_at_5pct'], 3)} | {ostr} |")
    ap("")
    ap("### 2.2 T1（fit train → test；1910 行 / 86 正例）")
    ap("")
    ap("| 模型 | 维度 | T1 AUC(seed42) | AP | R@5% | seeds 43/44 AUC |")
    ap("|---|---:|---:|---:|---:|---|")
    for m in FAMILY_ALL + CANDIDATES:
        e = bf["T1"]["models"][m]
        s42 = e["seeds"]["42"]
        other = e["seeds"].get("43"); other2 = e["seeds"].get("44")
        ostr = f"{other['roc_auc']:.4f} / {other2['roc_auc']:.4f}" if other and other2 else "—"
        ap(f"| {m} | {e['n_features']} | {_fmt(s42['roc_auc'])} | {_fmt(s42['average_precision'])} | "
           f"{_fmt(s42['recall_at_5pct'], 3)} | {ostr} |")
    ap("")
    ap("### 2.3 T2 配对 Δ（候选 − 最强基线，seed42，B=2000，`evaluation.paired_delta`）")
    ap("")
    ap("| 比较 | ΔAUC [95% CI] | SE_Δ | MDE80 | ΔAP [CI] | ΔR@5% [CI] |")
    ap("|---|---|---:|---:|---|---|")
    for k, d in bf["T2"]["paired_deltas"].items():
        ap(f"| {k} | {d['delta']['roc_auc']:+.4f} [{d['ci_low']['roc_auc']:+.4f}, {d['ci_high']['roc_auc']:+.4f}] | "
           f"{_fmt(d['se']['roc_auc'])} | {_fmt(d['mde80']['roc_auc'])} | "
           f"{d['delta']['average_precision']:+.4f} [{d['ci_low']['average_precision']:+.4f}, {d['ci_high']['average_precision']:+.4f}] | "
           f"{d['delta']['recall_at_5pct']:+.3f} [{d['ci_low']['recall_at_5pct']:+.3f}, {d['ci_high']['recall_at_5pct']:+.3f}] |")
    ap("")
    ap("## 3. U 轨（train+test 池，5 折×3 种子，用户整簇，fold-local）")
    ap("")
    ap("| 模型 | seed42 AUC [cluster CI] | AP | R@5% | user-mean AUC | 5 折 AUC | 3-seed mean±sd |")
    ap("|---|---:|---:|---:|---:|---|---:|")
    for m in MODELS_ALL:
        r42 = bf["U"]["42"][m]
        ci = r42["cluster_ci_auc"]
        ms = bf["U"]["multiseed"][m]
        note = " ⚠vocab-bias" if m in ("all_base", "all_base+hist") else ""
        ap(f"| {m}{note} | {_fmt(r42['overall']['roc_auc'])} [{_fmt(ci['low'])}, {_fmt(ci['high'])}] | "
           f"{_fmt(r42['overall']['average_precision'])} | {_fmt(r42['overall']['recall_at_5pct'], 3)} | "
           f"{_fmt(r42['user_mean']['roc_auc'])} | "
           f"{' / '.join(f'{x:.3f}' for x in r42['fold_aucs'])} | "
           f"{_fmt(ms['mean_auc'])} ± {_fmt(ms['std_auc'])} |")
    ap("")
    ap("U 候选 − 最强基线（seed42，用户整簇 bootstrap B=2000）：")
    for k, d in bf["U_paired_deltas"].items():
        ap(f"- {k}: ΔAUC {d['delta']['roc_auc']:+.4f} [{d['ci_low']['roc_auc']:+.4f}, {d['ci_high']['roc_auc']:+.4f}] "
           f"(SE {_fmt(d['se']['roc_auc'])}, MDE80 {_fmt(d['mde80']['roc_auc'])}, n_groups={d.get('n_groups')})")
    ap("")
    ap("## 4. D1（train 内时间代理，两切点）与 D3（train 2 折 OOF）")
    ap("")
    ap("### D1 切点 2010-06-30 / 2010-04-30")
    ap("")
    cuts = list(bf["D1"].keys())
    ap("| 模型 | " + " | ".join(f"{c} AUC" for c in cuts) + " | " + " | ".join(f"{c} AP" for c in cuts) + " |")
    ap("|---|" + "---:|" * (2 * len(cuts)))
    for m in FAMILY_ALL + CANDIDATES:
        row = [m]
        for c in cuts:
            mm = bf["D1"][c]["models"].get(m)
            row.append(_fmt(mm["roc_auc"]) if mm else "—")
        for c in cuts:
            mm = bf["D1"][c]["models"].get(m)
            row.append(_fmt(mm["average_precision"]) if mm else "—")
        ap("| " + " | ".join(row) + " |")
    ap("")
    ap("D1 主切点候选 − 最强基线：" + json.dumps(bf["D1_paired_deltas"]))
    ap("")
    ap("### D3 train 2 折 OOF（seed 42）")
    ap("")
    ap("| 模型 | ROC-AUC | AP | R@5% |")
    ap("|---|---:|---:|---:|")
    for m in MODELS_ALL:
        r = bf["D3"][m]
        ap(f"| {m} | {_fmt(r['roc_auc'])} | {_fmt(r['average_precision'])} | {_fmt(r['recall_at_5pct'], 3)} |")
    ap("")
    ap("## 5. 候选成分表（PROTOCOL_V2.1 §1.2）")
    ap("")
    ap("| 候选 | 维度 | 成分 / 拟合域 | 来源 | 合规 |")
    ap("|---|---:|---|---|---|")
    for k, v in bf["candidate_components"].items():
        ap(f"| {k} | {v['dim']} | {v['group']} · {v['fit_domain']} | {v['source']} | {v.get('compliance_flag', 'fold-local compliant')} |")
    ap("")
    ap("## 6. 未完成 / 后续")
    ap("")
    ap(f"- **S5 语义组消融**：{bf['S5_semantic_ablation']}")
    ap("- **候选 all_base/all_base+hist fold-local 重拟合**：未完成（见 §1 偏差）；若 Round 2 后续把 all_base 送入 A 门/最终冻结，需先按 v2.1 §4.4 重算 U 读数。")
    ap("- **B3 D1**：见 JSON（若缺失则因时间未算；B3 仅历史参照，不入最强基线竞选）。")
    ap("- 最终确认（read3）须使用 B=5000 + 冻结候选哈希 + S1–S5；本报告为 read2 中间读数。")
    ap("")
    CAMP_REPORTS.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines) + "\n"
    (CAMP_REPORTS / "BASELINE_FREEZE.md").write_text(content)
    (REPORTS_DIR / "campaign_v2_baseline_freeze.md").write_text(content)


if __name__ == "__main__":
    main()
