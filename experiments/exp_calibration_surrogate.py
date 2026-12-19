"""E2 calibration gate — stage A MECHANICAL DRY-RUN (surrogate candidates).

⚠️ NOT the formal E2 gate.  The formal E2 (docs/validation_plan.md §3.2) needs
30–50 **semantic candidates** produced by W3 (taxonomy/miner/scoring), which are
not landed in stage A.  This script instead runs the exact same protocol with
mechanical, deterministic candidates (seed-category thresholds + host-presence
labels) to:

  1. validate the E2 protocol + ``agentxgb.rsi.spearman_calibration`` end-to-end
     on real train OOF data;
  2. give a preliminary (surrogate, non-semantic) reading of whether residual
     gain G_tag orders retrain ΔAUC.

Protocol (same as formal E2; docs/validation_plan.md §3.2):
  main = B1 (pre-registered growth starting point)
  residual on main train OOF: g_i = p_i − y_i, h_i = p_i(1−p_i)
  G_tag,k = ½·G_k²/(H_k + λ), λ=1.0, over candidate hit mask S_k
  candidates: 40 mechanical labels with coverage 0.5%–20% (E2 profile):
              15 seed-category n_events thresholds + 25 host-presence (tail-ish)
  retrain = main features + 1 binary label feature, frozen 2-fold OOF, XGB frozen params
  ΔAUC_k = AUC(retrain_k) − AUC(main)  (train OOF, frozen evaluator)
  Spearman( G_tag , ΔAUC ) with one-sided permutation p and bootstrap CI.

Writes results/gates_calibration_surrogate.json.  Train-only; never reads
test/oot flags.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import polars as pl

from agentxgb import BOOTSTRAP_SEED, SEED, baselines as B, evaluation, rsi
from experiments import common

LAM = 1.0
N_CAND = 40
# Pre-registered E2 candidate profile: coverage in [0.5%, 20%]
COV_MIN, COV_MAX = 0.005, 0.20
# Deterministic count thresholds chosen so each seed label lands in [0.5%, 20%]
SEED_THRESHOLDS = {
    "job_search": (300, 400, 500, 800, 1200),
    "cloud_upload": (600, 800, 1000, 1200, 1500),
    "webmail": (500, 600, 800, 1000, 1500),
}


def select_surrogate_candidates(ids, y, b1: pd.DataFrame, hc, n_total: int = N_CAND):
    """40 mechanical candidates with coverage in [0.5%, 20%] (E2 profile).

    15 seed-threshold labels (3 categories × 5 fixed n_events thresholds) +
    25 host-presence labels sampled evenly by user count from the ~150 train
    hosts whose coverage lies in [0.5%, 20%].
    """
    n = len(ids)
    names, cols, meta = [], [], []
    for cat, thrs in SEED_THRESHOLDS.items():
        cnt = b1[f"{cat}_n_events"].to_numpy(dtype=float)
        for t in thrs:
            mk = cnt >= t
            names.append(f"seed:{cat}:n_events>={t}")
            cols.append(mk)
            meta.append({"family": "seed", "category": cat, "threshold": t,
                         "n_hit": int(mk.sum())})

    hr = (
        hc.group_by("host")
        .agg(pl.len().alias("n_users"), pl.col("n_events").sum().alias("n_events"))
        .to_pandas()
    )
    lo, hi = int(np.ceil(COV_MIN * n)), int(np.floor(COV_MAX * n))
    elig = hr[(hr["n_users"] >= lo) & (hr["n_users"] <= hi)].sort_values(
        ["n_users", "host"], ascending=[True, True])
    n_host = max(1, n_total - len(names))
    pick = sorted(set(np.linspace(0, len(elig) - 1, n_host).round().astype(int).tolist()))
    sel_hosts = elig.iloc[pick]["host"].tolist()
    hc_pres = hc.filter(pl.col("host").is_in(sel_hosts)).select(
        ["sample_id", "host", "n_events"]).to_pandas()
    piv = (
        hc_pres.assign(present=1)
        .pivot_table(index="sample_id", columns="host", values="present", aggfunc="max")
        .reindex(ids)
        .fillna(0.0)
    )
    for h in sel_hosts:
        mk = (piv[h].to_numpy(dtype=float) > 0) if h in piv.columns else np.zeros(n, bool)
        names.append(f"host:{h}")
        cols.append(mk)
        meta.append({"family": "host", "host": h, "n_hit": int(mk.sum())})

    L = np.column_stack(cols)
    seen, uniq = set(), []
    for i in range(L.shape[1]):
        key = L[:, i].tobytes()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(i)
    return uniq, names, L, meta


def run() -> dict:
    t0 = time.time()
    ids = common.train_ids()
    _, y = common.load_train_labels()
    ids_arr = np.asarray(ids)
    folds = common.make_folds(y)

    feats = common.load_features("full")
    if feats is None:
        raise SystemExit("run `uv run python -m experiments.exp_robustness --build-only` first")
    b1 = feats["B1"].reindex(ids)
    hc = common.host_user_counts_train()

    sel, names, L, meta = select_surrogate_candidates(ids, y, b1, hc)
    print(f"[surrogate] {len(sel)} candidates selected", flush=True)

    # main = B1 OOF + residuals
    main_oof = common.oof_predict(b1, y, folds)
    main_auc = evaluation.evaluate(y, main_oof, ids_arr)["roc_auc"]
    g = main_oof - y
    h = main_oof * (1.0 - main_oof)

    rows = []
    gains, deltas = [], []
    for j, idx in enumerate(sel):
        mask = L[:, idx]
        G_k = float(g[mask].sum())
        H_k = float(h[mask].sum())
        g_tag = 0.5 * G_k * G_k / (H_k + LAM)
        X = pd.concat([b1, pd.DataFrame({"_cand": mask.astype(np.float64)}, index=b1.index)],
                      axis=1)
        oof_c = common.oof_predict(X, y, folds)
        auc_c = evaluation.evaluate(y, oof_c, ids_arr)["roc_auc"]
        delta_auc = float(auc_c - main_auc)
        gains.append(g_tag)
        deltas.append(delta_auc)
        rows.append({
            "candidate": names[idx],
            "family": meta[idx]["family"],
            "n_hit": int(mask.sum()),
            "coverage": float(mask.mean()),
            "G_k_signed": G_k, "H_k": H_k,
            "G_tag": g_tag,
            "retrain_auc": float(auc_c),
            "delta_auc_vs_B1": delta_auc,
        })
        if (j + 1) % 10 == 0:
            print(f"[surrogate] {j+1}/{len(sel)} done ({time.time()-t0:.0f}s)", flush=True)

    cal = rsi.spearman_calibration(gains, deltas, seed=BOOTSTRAP_SEED)

    out = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "A",
            "experiment": "E2 calibration — SURROGATE mechanical dry-run (NOT the formal gate)",
            "warning": ("candidates are mechanical (seed thresholds + host presence), not "
                        "W3 semantic proposals; formal E2 remains pending W3"),
            "main": "B1", "lambda": LAM,
            "metrics_version": evaluation.METRICS_VERSION,
            "seeds": {"model": SEED, "bootstrap": BOOTSTRAP_SEED, "fold": SEED},
            "splits_used": ["train"],
            "oot_reads_stage_a": 0, "test_reads_stage_a": 0,
            "n": int(len(y)), "n_pos": int(y.sum()),
            "main_oof_auc": float(main_auc),
            "n_candidates": len(sel),
            "candidate_profile": {
                "coverage_min": float(L[:, sel].mean(axis=0).min()),
                "coverage_max": float(L[:, sel].mean(axis=0).max()),
                "seed_count": sum(1 for i in sel if meta[i]["family"] == "seed"),
                "host_count": sum(1 for i in sel if meta[i]["family"] == "host"),
            },
            "computation": "point ΔAUC retrain (no per-candidate bootstrap)",
            "runtime_seconds": None,
        },
        "calibration": cal,
        "candidates": rows,
    }
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    common.write_json(common.RESULTS_DIR / "gates_calibration_surrogate.json", out)
    print(json.dumps({"main_oof_auc": main_auc, "calibration": cal}, indent=2, default=float))
    print(f"[surrogate] wrote results/gates_calibration_surrogate.json "
          f"({out['meta']['runtime_seconds']}s)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="E2 calibration surrogate dry-run (train-only)")
    ap.parse_args()
    run()


if __name__ == "__main__":
    main()
