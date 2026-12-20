"""Round 3 fold-local remediation for candidate ``all_base`` / ``all_base+hist`` U readings.

Per fold (3 seeds x 5 folds):
  * host vocabulary / IDF / rare sets / tokens / bigrams fit on the fold-training
    users' events (both train+test windows; unique-user frequency);
  * path token vocabulary / IDF / SVD / n-gram SVD fit on the fold-training
    users' events; tokenizer table built from the train+test unique-path domain
    (v2.1 §4.4 — no oot paths);
  * struct / seed blocks are stateless and reused from the Round-1 cache;
  * U OOF predictions for all_base and all_base+hist (hs_ built as-of from the
    fold-local base frames: train rows no history, test rows use train history).
No oot is read.  Writes results/campaign/round3_foldlocal.json.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation
from experiments.campaign import c4_baseline_freeze as FZ
from experiments.campaign import model1_features as M1F
from experiments.campaign import model1_run as M1R
from experiments.campaign import round3_fill as R3F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "campaign"
CACHE = PROJECT_ROOT / ".cache" / "campaign_v3"
OUT = RESULTS_DIR / "round3_foldlocal.json"
U_SEEDS = [42, 20261220, 7]
B_BOOT = 2000


def _j(x):
    if isinstance(x, dict):
        return {str(k): _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
        return None
    return x


def _rowkey(df: pd.DataFrame, split: str) -> pd.DataFrame:
    out = df.copy()
    out.index = [f"{u}::{split}" for u in out.index]
    out.index.name = "row_key"
    return out


def main():
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    prep = FZ._prepare_discovery()
    keys_U = prep["row_keys_U"]
    users_U = prep["users_U"]
    y_U = prep["y_U"]
    ev_tt = prep["ev_tt"]
    train_ev = ev_tt.filter(pl.col("window") == "train").drop("window")
    test_ev = ev_tt.filter(pl.col("window") == "test").drop("window")
    paths_tt = ev_tt.select("path").unique()["path"].to_list()
    print(f"[foldlocal] train+test path domain: {len(paths_tt)}; events {ev_tt.height}", flush=True)
    pidx = M1F.PathIndex(paths=paths_tt)
    st_train = _rowkey(prep["cand"]["train"]["struct"], "train")
    st_test = _rowkey(prep["cand"]["test"]["struct"], "test")
    se_train = _rowkey(prep["b1s"]["train"].add_prefix("se_"), "train")
    se_test = _rowkey(prep["b1s"]["test"].add_prefix("se_"), "test")
    ids_train = prep["lab"]["train"][0]
    ids_test = prep["lab"]["test"][0]

    oofs = {s: {m: np.zeros(len(keys_U)) for m in ("all_base", "all_base+hist")} for s in U_SEEDS}
    fold_dims = {}
    for seed in U_SEEDS:
        fold_assign = np.array(prep["folds"][seed]["row_fold"])
        for k in range(5):
            t = time.time()
            tr = np.where(fold_assign != k)[0]
            va = np.where(fold_assign == k)[0]
            fit_users = sorted(set(users_U[tr].tolist()))
            fit_events = ev_tt.filter(pl.col("sample_id").is_in(fit_users))
            hs = M1F.HostStats(fit_events=fit_events)
            pstats = M1F.PathStats(pidx, fit_events=fit_events)
            ho_train = _rowkey(M1F.host_features("train", hs, pidx, events=train_ev), "train")
            ho_test = _rowkey(M1F.host_features("test", hs, pidx, events=test_ev), "test")
            pa_train = _rowkey(M1F.path_features("train", pstats, events=train_ev), "train")
            pa_test = _rowkey(M1F.path_features("test", pstats, events=test_ev), "test")
            F_train = st_train.join(ho_train, how="left").join(pa_train, how="left").join(se_train, how="left")
            F_test = st_test.join(ho_test, how="left").join(pa_test, how="left").join(se_test, how="left")
            base_cols = list(F_train.columns)
            F_train = F_train.reindex(columns=base_cols).astype(np.float64)
            F_test = F_test.reindex(columns=base_cols).astype(np.float64)
            hs_u = M1R.build_asof_history_features({"train": F_train.copy(), "test": F_test.copy()})
            H_train = F_train.join(hs_u["train"], how="left")
            H_test = F_test.join(hs_u["test"], how="left")
            X_base = pd.concat([F_train, F_test]).reindex(keys_U).astype(np.float32).to_numpy()
            X_hist = pd.concat([H_train, H_test]).reindex(keys_U).astype(np.float32).to_numpy()
            fold_dims[f"{seed}_fold{k}"] = {"all_base": int(X_base.shape[1]),
                                            "all_base+hist": int(X_hist.shape[1]),
                                            "n_hosts": len(hs.host_rank),
                                            "n_path_tokens": len(pstats.tok_sel_names)}
            for name, X in (("all_base", X_base), ("all_base+hist", X_hist)):
                p = dict(FZ.XGB_FIXED)
                p["random_state"] = SEED
                m = xgb.XGBClassifier(**p)
                m.fit(X[tr], y_U[tr])
                oofs[seed][name][va] = m.predict_proba(X[va])[:, 1]
            print(f"  seed={seed} fold={k} dims={fold_dims[f'{seed}_fold{k}']} ({time.time()-t:.1f}s)", flush=True)
            del fit_events, ho_train, ho_test, pa_train, pa_test, F_train, F_test, H_train, H_test, X_base, X_hist

    # save OOFs
    np.savez(CACHE / "u_oofs_foldlocal.npz",
             y=y_U, users=users_U, keys=np.array(keys_U),
             **{f"{s}__{m}": oofs[s][m] for s in U_SEEDS for m in oofs[s]})

    # metrics + deltas vs read2 OOFs (struct & baselines)
    r2 = np.load(CACHE / "u_oofs.npz", allow_pickle=True)
    ref_models = ["struct", "B0", "B1", "B2b", "B2c", "B2ch", "B2c-tuned"]
    ref_oofs = {m: {s: r2[f"{s}__{m}"] for s in U_SEEDS} for m in ref_models}
    res = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "v2.1 §4.4 fold-local remediation (U; no oot read)",
        "fold_dims_sample": fold_dims,
        "U": {}, "perseed_point_deltas": {}, "seed42_paired": {},
    }
    cand_names = ("all_base", "all_base+hist")
    for name in cand_names:
        per = {}
        for s in U_SEEDS:
            m = evaluation.evaluate(y_U, oofs[s][name], keys_U, groups=users_U)
            per[str(s)] = {k: m[k] for k in ("roc_auc", "average_precision", "recall_at_5pct")}
        aucs = [per[str(s)]["roc_auc"] for s in U_SEEDS]
        per["mean_auc"] = float(np.mean(aucs))
        per["std_auc"] = float(np.std(aucs, ddof=1))
        per["delta_vs_struct_3seed_mean"] = float(np.mean([
            per[str(s)]["roc_auc"] - evaluation.evaluate(y_U, ref_oofs["struct"][s], keys_U)["roc_auc"]
            for s in U_SEEDS
        ]))
        res["U"][name] = per
        print(f"[foldlocal] {name} U AUCs {per['42']['roc_auc']:.4f}/{per['20261220']['roc_auc']:.4f}/"
              f"{per['7']['roc_auc']:.4f} mean={per['mean_auc']:.4f}", flush=True)
    # one shared paired cluster bootstrap for all requested pairs (seed42)
    t_pair = time.time()
    scores42 = {m: ref_oofs[m][42] for m in ref_models}
    for name in cand_names:
        scores42[name] = oofs[42][name]
    pairs = [(c, b) for c in cand_names for b in ref_models]
    shared = R3F._shared_paired_deltas(y_U, scores42, keys_U, users_U, pairs)
    res["seed42_paired"] = shared
    for name in cand_names:
        res["U"][name]["delta_vs_struct_seed42"] = shared["pairs"][f"{name} - struct"]
        for b in ref_models[1:]:
            res["perseed_point_deltas"][f"{name} - {b}"] = {
                "seed42": shared["pairs"][f"{name} - {b}"],
                "3seed_mean_delta": float(np.mean([
                    res["U"][name][str(s)]["roc_auc"]
                    - evaluation.evaluate(y_U, ref_oofs[b][s], keys_U)["roc_auc"]
                    for s in U_SEEDS
                ])),
            }
    print(f"[foldlocal] shared paired deltas {len(pairs)} pairs ({time.time()-t_pair:.1f}s)", flush=True)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(_j(res), indent=2, ensure_ascii=False))
    print(f"wrote {OUT} ({res['runtime_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
