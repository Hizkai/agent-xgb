"""C4 / MODEL_1 follow-up: compact feature blocks, best-set tuning, T1 read.

Uses train+test labels only (U discovery pool + D3 + T1 aggregate); does NOT
read oot flags.  Complements model1_run.py (which owns the single v2 ledgered
T1+T2 milestone read).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation
from experiments.campaign import model1_features as MF
from experiments.campaign import model1_run as R

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "campaign"


def main():
    t0 = time.time()
    feats = MF.build_all(force=False)
    hs = R.build_asof_history_features(feats)
    for s in MF.data.SPLITS:
        feats[s] = feats[s].join(hs[s], how="left")
    lab = {}
    for s in ("train", "test"):
        l = MF.data.load_labels(s).sort("sample_id")
        lab[s] = (l["sample_id"].to_list(), l["flag"].to_numpy())
    parts = [feats["train"], feats["test"]]
    U = pd.concat(parts, axis=0).reset_index(drop=True)
    y_U = np.concatenate([lab["train"][1], lab["test"][1]]).astype(int)
    split_U = np.array(["train"] * len(lab["train"][0]) + ["test"] * len(lab["test"][0]))
    rid_U = np.array([f"{sid}::train" for sid in lab["train"][0]] +
                     [f"{sid}::test" for sid in lab["test"][0]])
    users_U = np.array(list(lab["train"][0]) + list(lab["test"][0]))
    folds_by_seed = {seed: R.make_folds(y_U, users_U, seed)[0] for seed in R.U_SEEDS}
    folds42 = folds_by_seed[42]
    print("[extra] U pool loaded; building compact blocks ...", flush=True)

    all_cols = U.columns.tolist()
    pa_compact = [c for c in all_cols if c.startswith("pa_") and (
        c.startswith("pa_mean_") or c.startswith("pa_ext_") or c.startswith("pa_kw_") or
        c in ("pa_n_unique_paths", "pa_path_repeat_frac", "pa_top1_path_share", "pa_path_entropy",
              "pa_tok_distinct", "pa_tok_entropy", "pa_tok_tfidf_sum", "pa_tok_tfidf_max",
              "pa_tok_tfidf_mean", "pa_tok_tfidf_l2"))]
    ho_compact = [c for c in all_cols if c.startswith("ho_") and not (
        c.startswith("ho_cnt_") or c.startswith("ho_share_") or c.startswith("ho_cooc_") or
        c.startswith("ho_bg_") or c.startswith("ho_tok_"))]
    st_cols = [c for c in all_cols if c.startswith("st_")]
    hs_cols = [c for c in all_cols if c.startswith("hs_")]
    se_cols = [c for c in all_cols if c.startswith("se_")]
    sets = {
        "struct": st_cols,
        "struct+hist": st_cols + hs_cols,
        "struct+seed": st_cols + se_cols,
        "struct+hist+seed": st_cols + hs_cols + se_cols,
        "struct+pa_compact": st_cols + pa_compact,
        "struct+ho_compact": st_cols + ho_compact,
        "struct+ho_compact+pa_compact": st_cols + ho_compact + pa_compact,
        "struct+ho_compact+pa_compact+hist": st_cols + ho_compact + pa_compact + hs_cols,
    }
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "protocol": "v2", "track": "U_seed42 (+ multiseed for best); D3; T1; no oot read",
           "blocks": {"pa_compact": len(pa_compact), "ho_compact": len(ho_compact),
                      "st": len(st_cols), "hs": len(hs_cols), "se": len(se_cols)},
           "U_seed42": {}, "cluster_deltas": {}}
    oofs = {}
    for name, cols in sets.items():
        X = U[cols].to_numpy(np.float32)
        t = time.time()
        oof = R.xgb_oof(X, y_U, folds42, R.XGB_FIXED)
        oofs[name] = oof
        m = evaluation.evaluate(y_U, oof, rid_U)
        ci = R.cluster_auc_ci(y_U, oof, users_U)
        y_um, s_um, uid_um = R.aggregate_user_mean(y_U, oof, users_U)
        um = evaluation.evaluate(y_um, s_um, uid_um)
        out["U_seed42"][name] = {"n_features": len(cols), "roc_auc": m["roc_auc"],
                                 "average_precision": m["average_precision"],
                                 "recall_at_5pct": m["recall_at_5pct"],
                                 "cluster_auc_ci": ci, "user_mean_roc_auc": um["roc_auc"],
                                 "fold_aucs": [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"])
                                               for _, va in folds42]}
        print(f"    {name:34s} nf={len(cols):4d} U AUC={m['roc_auc']:.4f} "
              f"CI=[{ci['ci_low']:.4f},{ci['ci_high']:.4f}] userMean={um['roc_auc']:.4f} "
              f"({time.time()-t:.1f}s)", flush=True)
    for name in sets:
        if name not in ("struct+hist", "struct+ho_compact", "struct+pa_compact"):
            continue
        out["cluster_deltas"][f"{name} - struct"] = R.cluster_delta_ci(
            y_U, oofs[name], oofs["struct"], users_U)

    # best set by U seed42 AUC -> small grid + multiseed + D3 + T1
    best_set = max(out["U_seed42"], key=lambda k: out["U_seed42"][k]["roc_auc"])
    print(f"[extra] best U set: {best_set}", flush=True)
    cols_best = sets[best_set]
    X_best = U[cols_best].to_numpy(np.float32)
    tuning = {"feature_set": best_set, "n_features": len(cols_best), "grid": {}}
    for name, params in R.XGB_GRID:
        t = time.time()
        oof = R.xgb_oof(X_best, y_U, folds42, params)
        m = evaluation.evaluate(y_U, oof, rid_U)
        tuning["grid"][name] = {"roc_auc": m["roc_auc"], "average_precision": m["average_precision"],
                                "recall_at_5pct": m["recall_at_5pct"],
                                "fold_aucs": [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"])
                                              for _, va in folds42],
                                "params": params, "runtime_s": round(time.time() - t, 1)}
        print(f"    tune {name:32s} AUC={m['roc_auc']:.4f} ({time.time()-t:.1f}s)", flush=True)
    best_cfg = max(tuning["grid"], key=lambda k: tuning["grid"][k]["roc_auc"])
    best_params = tuning["grid"][best_cfg]["params"]
    tuning["best_config"] = best_cfg
    tuning["best_params"] = best_params
    tuning["best_auc"] = tuning["grid"][best_cfg]["roc_auc"]
    # multiseed
    ms = {}
    for seed in R.U_SEEDS:
        oof = R.xgb_oof(X_best, y_U, folds_by_seed[seed], best_params)
        m = evaluation.evaluate(y_U, oof, rid_U)
        ms[str(seed)] = {"roc_auc": m["roc_auc"], "average_precision": m["average_precision"]}
        if seed == 42:
            oof_best = oof
    ms["mean_auc"] = float(np.mean([ms[str(s)]["roc_auc"] for s in R.U_SEEDS]))
    ms["std_auc"] = float(np.std([ms[str(s)]["roc_auc"] for s in R.U_SEEDS], ddof=1))
    tuning["multiseed"] = ms
    # cluster CI + per-window strat + user-mean
    m_best = evaluation.evaluate(y_U, oof_best, rid_U)
    ci_best = R.cluster_auc_ci(y_U, oof_best, users_U)
    strat = {
        "train_rows": evaluation.evaluate(y_U[split_U == "train"], oof_best[split_U == "train"], rid_U[split_U == "train"]),
        "test_rows": evaluation.evaluate(y_U[split_U == "test"], oof_best[split_U == "test"], rid_U[split_U == "test"]),
    }
    y_um, s_um, uid_um = R.aggregate_user_mean(y_U, oof_best, users_U)
    um_best = evaluation.evaluate(y_um, s_um, uid_um)
    best_entry = {"metrics": m_best, "cluster_auc_ci": ci_best,
                  "user_mean_metrics": {"roc_auc": um_best["roc_auc"],
                                        "average_precision": um_best["average_precision"]},
                  "stratified_by_window": {k: {"roc_auc": v["roc_auc"],
                                                "average_precision": v["average_precision"]}
                                            for k, v in strat.items()},
                  "cluster_delta_vs_struct_fixed": R.cluster_delta_ci(
                      y_U, oof_best, oofs["struct"], users_U)}

    # linear on struct only + ensemble
    Xst = U[st_cols].to_numpy(np.float64)
    mu, sd = Xst.mean(0), Xst.std(0)
    sd[sd == 0] = 1.0
    Xstn = np.nan_to_num((Xst - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
    lr_extra = {"grid": {}}
    best_lr = None
    for C in [0.01, 0.1, 1.0]:
        oof = np.zeros(len(y_U))
        for tr, va in folds42:
            m = LogisticRegression(C=C, solver="liblinear", max_iter=2000,
                                   random_state=SEED).fit(Xstn[tr], y_U[tr])
            oof[va] = m.decision_function(Xstn[va])
        m = evaluation.evaluate(y_U, oof, rid_U)
        lr_extra["grid"][f"C={C}"] = {"roc_auc": m["roc_auc"], "average_precision": m["average_precision"]}
        print(f"    LR struct C={C} U AUC={m['roc_auc']:.4f}", flush=True)
        if best_lr is None or m["roc_auc"] > best_lr[0]:
            best_lr = (m["roc_auc"], C, oof)
    lr_extra["best_C"] = best_lr[1]
    oof_lr_struct = best_lr[2]
    ens_extra = R.rank_average([oof_best, oof_lr_struct])
    m_ens = evaluation.evaluate(y_U, ens_extra, rid_U)
    best_entry["ensemble_with_struct_lr"] = {
        "metrics": {k: m_ens[k] for k in ("roc_auc", "average_precision", "recall_at_5pct")},
        "cluster_delta_vs_best_xgb": R.cluster_delta_ci(y_U, ens_extra, oof_best, users_U),
    }

    # D3 train 2-fold OOF for best model
    y_tr = lab["train"][1]
    ids_tr = np.array([f"{sid}::train" for sid in lab["train"][0]])
    tfold = list(StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED).split(np.zeros(len(y_tr)), y_tr))
    Xtr = feats["train"][cols_best].to_numpy(np.float32)
    oof_d3 = R.xgb_oof(Xtr, y_tr, tfold, best_params)
    m_d3 = evaluation.evaluate(y_tr, oof_d3, ids_tr)
    d3 = {"metrics": {k: m_d3[k] for k in ("roc_auc", "average_precision", "recall_at_5pct",
                                           "precision_at_5pct", "ks", "n", "n_pos")},
          "fold_aucs": [float(evaluation.evaluate(y_tr[va], oof_d3[va], ids_tr[va])["roc_auc"])
                        for _, va in tfold]}

    # T1 train -> test aggregate (test label is discovery pool; milestone label)
    y_te = lab["test"][1]
    ids_te = np.array([f"{sid}::test" for sid in lab["test"][0]])
    X_te = feats["test"][cols_best].to_numpy(np.float32)
    t1_models = {}
    score = xgb.XGBClassifier(**best_params).fit(Xtr, y_tr).predict_proba(X_te)[:, 1]
    m_te = evaluation.evaluate(y_te, score, ids_te)
    t1_models["xgb_best_on_best_set"] = {"metrics": {k: m_te[k] for k in
                                                      ("roc_auc", "average_precision", "recall_at_5pct",
                                                       "precision_at_5pct", "ks", "n", "n_pos")}}
    # fixed config on each compact feature set for T1 feature-set increments
    t1_sets = {}
    sets_shp = dict(sets)
    sets_shp["struct+host+path"] = R._cols(U, ["st_", "ho_", "pa_"])
    for name in ["struct", "struct+host+path", "struct+hist", "struct+pa_compact",
                 "struct+ho_compact", "struct+ho_compact+pa_compact+hist"]:
        cols = sets_shp[name]
        Xtr_s = feats["train"][cols].to_numpy(np.float32)
        Xte_s = feats["test"][cols].to_numpy(np.float32)
        sc = xgb.XGBClassifier(**R.XGB_FIXED).fit(Xtr_s, y_tr).predict_proba(Xte_s)[:, 1]
        mm = evaluation.evaluate(y_te, sc, ids_te)
        t1_sets[name] = {"n_features": len(cols), "roc_auc": mm["roc_auc"],
                         "average_precision": mm["average_precision"],
                         "recall_at_5pct": mm["recall_at_5pct"]}
        print(f"    T1 {name:34s} AUC={mm['roc_auc']:.4f}", flush=True)

    final = {**out, "best_set": best_set, "tuning": tuning, "best_model": best_entry,
             "linear_struct": lr_extra, "D3_best": d3, "T1_models": t1_models,
             "T1_feature_sets_fixed": t1_sets,
             "runtime_seconds": round(time.time() - t0, 1)}
    (RESULTS_DIR / "model1_extra.json").write_text(json.dumps(final, indent=2, default=R._j))
    print(f"[extra] done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
