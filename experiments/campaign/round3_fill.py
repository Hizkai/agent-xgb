"""Round 3 fill-in readings (no oot read):
  1) D1 all_base / all_base+hist at both cuts (fit-domain stats on the fit half,
     train+test path tokenizer domain);
  2) U paired cluster deltas (B=2000) for struct/all_base/all_base+hist vs each
     baseline (B0/B1/B2b/B2c/B2ch/B2c-tuned) + 3-fold-seed mean/direction.

Writes results/campaign/round3_fill.json and caches U OOFs / D1 struct features
under .cache/campaign_v3/.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

from agentxgb import BOOTSTRAP_SEED, SEED, data, evaluation
from agentxgb import campaign as C
from experiments.campaign import c4_baseline_freeze as FZ
from experiments.campaign import freeze_features as FF
from experiments.campaign import model1_features as M1F
from experiments.campaign import model1_run as M1R

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "campaign"
OUT = RESULTS_DIR / "round3_fill.json"
CACHE = PROJECT_ROOT / ".cache" / "campaign_v3"
B_BOOT = 2000
U_SEEDS = [42, 20261220, 7]
CUTS = ("2010-06-30", "2010-04-30")
BASE_NAMES = ["B0", "B1", "B2b", "B2c", "B2ch", "B2c-tuned"]
CAND_NAMES = ["struct", "all_base", "all_base+hist"]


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


def _write(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_j(obj), indent=2, ensure_ascii=False))


def _eval_metrics(y, score, ids):
    m = evaluation.evaluate(y, score, ids)
    return {k: m[k] for k in ("roc_auc", "average_precision", "recall_at_5pct",
                              "precision_at_5pct", "ks", "n", "n_pos")}


# --------------------------------------------------------------------------
# Part A: D1 all_base / all_base+hist (and save D1 struct feature frames)
# --------------------------------------------------------------------------
def run_d1_all_base():
    CACHE.mkdir(parents=True, exist_ok=True)
    ids_tr = data.load_labels("train").sort("sample_id")["sample_id"].to_list()
    y_tr = data.load_labels("train").sort("sample_id")["flag"].to_numpy().astype(int)
    # train+test path tokenizer domain (v2.1 §4.4)
    paths_tt = pl.concat([
        data.scan_events(s).select("path").unique().collect() for s in ("train", "test")
    ]).unique()["path"].to_list()
    print(f"[D1] path tokenizer domain train+test: {len(paths_tt)} unique paths", flush=True)
    pidx = M1F.PathIndex(paths=paths_tt)
    out = {}
    d1_scores = {}
    for cut in CUTS:
        t = time.time()
        fit_ev, score_ev = FZ._d1_events_cols(cut, cols=("sample_id", "ts", "host", "path"))
        hs = M1F.HostStats(fit_events=fit_ev)
        pstats = M1F.PathStats(pidx, fit_events=fit_ev)

        def build_half(ev):
            st = M1F.structural_features("train", events=ev)
            ho = M1F.host_features("train", hs, pidx, events=ev)
            pa = M1F.path_features("train", pstats, events=ev)
            se = C._b1_from_events(ev)
            se.columns = [f"se_{c}" for c in se.columns]
            df = st.join(ho, how="left").join(pa, how="left").join(se, how="left")
            return df.reindex(ids_tr).astype(np.float64)

        F_fit = build_half(fit_ev)
        F_score = build_half(score_ev)
        cols = [c for c in F_fit.columns if c.startswith(("st_", "ho_", "pa_", "se_"))]
        F_fit = F_fit[cols]
        F_score = F_score[cols]
        hs_d1 = M1R.build_asof_history_features({"train": F_fit.copy(), "test": F_score.copy()})
        X_fit_hist = F_fit.join(hs_d1["train"], how="left")
        X_score_hist = F_score.join(hs_d1["test"], how="left")
        st_cols = [c for c in cols if c.startswith("st_")]
        st_fit = F_fit[st_cols]
        st_score = F_score[st_cols]
        # save D1 struct frames for candidate-improvement script
        st_fit.assign(sample_id=st_fit.index).reset_index(drop=True).to_parquet(
            CACHE / f"d1_struct_{cut}_fit.parquet", index=False)
        st_score.assign(sample_id=st_score.index).reset_index(drop=True).to_parquet(
            CACHE / f"d1_struct_{cut}_score.parquet", index=False)
        cut_res = {"n_features": {"all_base": len(cols), "all_base+hist": X_fit_hist.shape[1],
                                  "struct": len(st_cols)},
                   "n_fit_users_events": int(fit_ev["sample_id"].n_unique()),
                   "n_score_users_events": int(score_ev["sample_id"].n_unique()),
                   "models": {}}
        scores = {}
        for name, Xf, Xs in (("all_base", F_fit, F_score),
                             ("all_base+hist", X_fit_hist, X_score_hist),
                             ("struct", st_fit, st_score)):
            sc = FZ._fit_xgb(Xf.to_numpy(np.float32), y_tr, Xs.to_numpy(np.float32),
                             {**FZ.XGB_FIXED, "random_state": 42})
            scores[name] = sc
            r = _eval_metrics(y_tr, sc, ids_tr)
            cut_res["models"][name] = r
            print(f"  D1 {cut} {name:14s} AUC={r['roc_auc']:.4f} AP={r['average_precision']:.4f}", flush=True)
        # paired deltas vs struct / B2c-tuned reference for context
        cut_res["paired_vs_struct"] = {
            k: FZ._pair_delta(y_tr, scores[k], scores["struct"], ids_tr)
            for k in ("all_base", "all_base+hist")
        }
        out[cut] = cut_res
        d1_scores[cut] = scores
        print(f"  D1 {cut} done ({time.time()-t:.1f}s)", flush=True)
        del fit_ev, score_ev, F_fit, F_score, X_fit_hist, X_score_hist
    # save D1 scores npz for candidate script
    np.savez(CACHE / "d1_scores.npz",
             y=y_tr, ids=np.array(ids_tr),
             **{f"{cut}__{m}": s for cut, d in d1_scores.items() for m, s in d.items()})
    return out


# --------------------------------------------------------------------------
# Part B: U OOF recompute + paired cluster deltas
# --------------------------------------------------------------------------
def _shared_paired_deltas(y, scores, ids, groups, pairs, B=B_BOOT, seed=BOOTSTRAP_SEED):
    """All pairwise paired cluster bootstrap deltas in one shared resampling loop.

    Uses evaluation._prepare_groups/_draw_indices (exact same resampling draws
    as evaluation.paired_delta(groups=)) and the same sklearn metrics/top-k rule.
    Returns {pair_name: {metric: {delta, ci_low, ci_high, se, mde80, p_two_sided}}}.
    """
    y = np.asarray(y)
    ids = np.asarray(ids)
    gstat = evaluation._prepare_groups(y, groups)
    models = list(scores)
    metrics = ("roc_auc", "average_precision", "recall_at_5pct")
    point = {m: evaluation.evaluate(y, scores[m], ids) for m in models}
    vals = {m: {k: np.full(B, np.nan) for k in metrics} for m in models}
    rng = np.random.default_rng(seed)
    n_skip = 0
    for b in range(B):
        idx = evaluation._draw_indices(rng, len(y), gstat)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            n_skip += 1
            continue
        idsb = ids[idx]
        n_pos = int(yb.sum())
        k = math.ceil(0.05 * len(yb))
        for m in models:
            sb = scores[m][idx]
            vals[m]["roc_auc"][b] = roc_auc_score(yb, sb)
            vals[m]["average_precision"][b] = average_precision_score(yb, sb)
            top = evaluation.top_k_indices(sb, idsb, k)
            vals[m]["recall_at_5pct"][b] = int(yb[top].sum()) / n_pos
    res = {}
    for a, b in pairs:
        name = f"{a} - {b}"
        out = {}
        for k in metrics:
            d_arr = vals[a][k] - vals[b][k]
            d_arr = d_arr[np.isfinite(d_arr)]
            point_d = float(point[a][k] - point[b][k])
            if d_arr.size == 0:
                out[k] = {"delta": point_d, "ci_low": None, "ci_high": None,
                          "se": None, "mde80": None, "p_two_sided": None}
                continue
            lo, hi = np.quantile(d_arr, [0.025, 0.975])
            se = float(np.std(d_arr, ddof=1))
            p = 2.0 * min(float(np.mean(d_arr <= 0)), float(np.mean(d_arr >= 0)))
            out[k] = {"delta": point_d, "ci_low": float(lo), "ci_high": float(hi),
                      "se": se, "mde80": 2.8 * se, "p_two_sided": min(1.0, p)}
        res[name] = out
    return {"pairs": res, "B": B, "seed": seed, "n_skipped": n_skip,
            "n_groups": gstat["n_groups"], "n_pos_groups": gstat["n_pos_groups"],
            "point": {m: {k: point[m][k] for k in metrics} for m in models}}


def run_u_deltas():
    CACHE.mkdir(parents=True, exist_ok=True)
    bf = json.loads((PROJECT_ROOT / "results" / "campaign_v2_baseline_freeze.json").read_text())
    tuned_params = bf["b2c_tuned_params"]
    prep = FZ._prepare_discovery()
    hb = FZ._history_builder_U(prep)
    print("[U] recomputing fold-local U OOFs for 3 seeds (9 models) ...", flush=True)
    t = time.time()
    # use FZ.run_u_track (includes B3; fine) -> returns results and oofs_store
    u_res, u_oofs = FZ.run_u_track(prep, hb, tuned_params)
    print(f"  U OOF done ({time.time()-t:.1f}s)", flush=True)
    keys = prep["row_keys_U"]
    np.savez(CACHE / "u_oofs.npz", y=prep["y_U"],
             users=prep["users_U"], keys=np.array(keys), windows=prep["windows_U"],
             **{f"{seed}__{m}": u_oofs[seed][m] for seed in U_SEEDS for m in u_oofs[seed]})
    pairs = []
    for cand in CAND_NAMES:
        for base in BASE_NAMES:
            pairs.append((cand, base))
    # also candidate-vs-candidate for context
    pairs += [("all_base", "struct"), ("all_base+hist", "struct"), ("all_base+hist", "all_base")]
    print(f"[U] shared paired cluster bootstrap over {len(pairs)} pairs (B={B_BOOT}) ...", flush=True)
    t = time.time()
    shared = _shared_paired_deltas(prep["y_U"], u_oofs[42], keys, prep["users_U"], pairs)
    print(f"  shared paired deltas done ({time.time()-t:.1f}s)", flush=True)
    # validation against evaluation.paired_delta for one pair (struct - B0)
    t = time.time()
    ref = FZ._pair_delta(prep["y_U"], u_oofs[42]["struct"], u_oofs[42]["B0"],
                         keys, groups=prep["users_U"], B=B_BOOT, seed=BOOTSTRAP_SEED)
    fast = shared["pairs"]["struct - B0"]["roc_auc"]
    valid = {
        "pair": "struct - B0", "evaluation_delta": ref["delta"]["roc_auc"],
        "shared_delta": fast["delta"], "evaluation_ci": [ref["ci_low"]["roc_auc"], ref["ci_high"]["roc_auc"]],
        "shared_ci": [fast["ci_low"], fast["ci_high"]],
        "match_delta": abs(ref["delta"]["roc_auc"] - fast["delta"]) < 1e-12,
        "match_ci": abs(ref["ci_low"]["roc_auc"] - fast["ci_low"]) < 1e-9 and
                    abs(ref["ci_high"]["roc_auc"] - fast["ci_high"]) < 1e-9,
    }
    print(f"  evaluation.paired_delta validation: {valid} ({time.time()-t:.1f}s)", flush=True)
    # per-seed point deltas + mean/direction
    perseed = {}
    for a, b in pairs:
        name = f"{a} - {b}"
        d = {}
        aucs = []
        for seed in U_SEEDS:
            da = (u_res[str(seed)][a]["overall"]["roc_auc"] -
                  u_res[str(seed)][b]["overall"]["roc_auc"])
            d[str(seed)] = {
                "cand_auc": u_res[str(seed)][a]["overall"]["roc_auc"],
                "base_auc": u_res[str(seed)][b]["overall"]["roc_auc"],
                "delta_auc": da,
            }
            aucs.append(da)
        d["mean_delta_auc"] = float(np.mean(aucs))
        d["min_delta_auc"] = float(np.min(aucs))
        d["n_seeds_positive"] = int(sum(x > 0 for x in aucs))
        perseed[name] = d
    return {"models": ["B0", "B1", "B2b", "B2c", "B2ch", "B2c-tuned", "B3", "struct",
                       "all_base", "all_base+hist"],
            "u_results": {str(s): {m: {k: v for k, v in u_res[str(s)][m].items()}
                                   for m in ("B0", "B1", "B2b", "B2c", "B2ch", "B2c-tuned", "B3",
                                             "struct", "all_base", "all_base+hist")}
                          for s in U_SEEDS},
            "multiseed": u_res["multiseed"],
            "shared_paired_seed42": shared,
            "paired_validation": valid,
            "perseed_point_deltas": perseed}


def main():
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d1 = run_d1_all_base()
    u = run_u_deltas()
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "v2.1/v2.2 discovery fill (no oot read)",
        "B_bootstrap": B_BOOT,
        "D1": d1,
        "U": u,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    _write(OUT, out)
    print(f"wrote {OUT} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
