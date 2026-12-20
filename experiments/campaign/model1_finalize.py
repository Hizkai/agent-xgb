"""C4 / MODEL_1 finalize: LR/ensemble, final U/D3 tables, T1/T2 milestone.

Reads results/campaign/model1_extra.json (best U feature set + tuned params),
adds sparse TF-IDF linear models and ensembles, D3 train OOF, and performs the
single v2-ledgered T1/T2 confirmation milestone read (oot flag read only after
appending results/campaign_v2_read_ledger.jsonl).  Aggregate outputs only.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation
from experiments.campaign import model1_features as MF
from experiments.campaign import model1_run as R

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "campaign"


def build_sets(U: pd.DataFrame):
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
    return {
        "struct": st_cols,
        "struct+hist": st_cols + hs_cols,
        "struct+seed": st_cols + se_cols,
        "struct+hist+seed": st_cols + hs_cols + se_cols,
        "struct+pa_compact": st_cols + pa_compact,
        "struct+ho_compact": st_cols + ho_compact,
        "struct+ho_compact+pa_compact": st_cols + ho_compact + pa_compact,
        "struct+ho_compact+pa_compact+hist": st_cols + ho_compact + pa_compact + hs_cols,
    }


def lr_oof(X, y, folds, C):
    oof = np.zeros(len(y))
    for tr, va in folds:
        m = LogisticRegression(C=C, solver="liblinear", dual=True, max_iter=500, tol=1e-3,
                               random_state=SEED).fit(X[tr], y[tr])
        oof[va] = m.decision_function(X[va])
    return oof


def main():
    t0 = time.time()
    extra = json.loads((RESULTS_DIR / "model1_extra.json").read_text())
    best_set = extra["best_set"]
    best_params = extra["tuning"]["best_params"]
    best_cfg = extra["tuning"]["best_config"]
    print(f"[fin] best set={best_set}, config={best_cfg}, nf={extra['tuning']['n_features']}", flush=True)

    feats = MF.build_all(force=False)
    hs = R.build_asof_history_features(feats)
    for s in MF.data.SPLITS:
        feats[s] = feats[s].join(hs[s], how="left")
    lab = {}
    for s in ("train", "test"):
        l = MF.data.load_labels(s).sort("sample_id")
        lab[s] = (l["sample_id"].to_list(), l["flag"].to_numpy())
    U = pd.concat([feats["train"], feats["test"]], axis=0).reset_index(drop=True)
    y_U = np.concatenate([lab["train"][1], lab["test"][1]]).astype(int)
    split_U = np.array(["train"] * len(lab["train"][0]) + ["test"] * len(lab["test"][0]))
    rid_U = np.array([f"{sid}::train" for sid in lab["train"][0]] +
                     [f"{sid}::test" for sid in lab["test"][0]])
    users_U = np.array(list(lab["train"][0]) + list(lab["test"][0]))
    folds_by_seed = {seed: R.make_folds(y_U, users_U, seed)[0] for seed in R.U_SEEDS}
    folds42 = folds_by_seed[42]
    sets = build_sets(U)
    cols_best = sets[best_set]
    cols_struct = sets["struct"]
    n_tr, n_te = len(lab["train"][0]), len(lab["test"][0])
    y_tr = lab["train"][1]
    ids_tr = np.array([f"{sid}::train" for sid in lab["train"][0]])
    y_te = lab["test"][1]
    ids_te = np.array([f"{sid}::test" for sid in lab["test"][0]])
    train_folds = list(StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
                       .split(np.zeros(len(y_tr)), y_tr))

    # --- U OOF: best XGB, struct fixed, LR variants, ensembles ---
    print("[fin] U OOF models ...", flush=True)
    oof_best = R.xgb_oof(U[cols_best].to_numpy(np.float32), y_U, folds42, best_params)
    oof_struct = R.xgb_oof(U[cols_struct].to_numpy(np.float32), y_U, folds42, R.XGB_FIXED)
    print("[fin] building sparse TF-IDF matrices ...", flush=True)
    mats, mats_s, lin_info = R.build_linear_matrix(feats)
    X_lr_tfidf = sp.vstack([mats[s] for s in ("train", "test", "oot")], format="csr")
    X_lr_struct = sp.vstack([mats_s[s] for s in ("train", "test", "oot")], format="csr")
    u_idx = np.arange(n_tr + n_te)
    oot_idx = np.arange(n_tr + n_te, n_tr + n_te + len(feats["oot"]))
    linear = {"info": lin_info, "variants": {}}
    lr_oofs = {}
    for vname, Xv in [("tfidf", X_lr_tfidf[u_idx]), ("tfidf+struct", X_lr_struct[u_idx])]:
        d = {}
        best = None
        for C in [0.005, 0.01, 0.02]:
            t = time.time()
            oof = lr_oof(Xv, y_U, folds42, C)
            m = evaluation.evaluate(y_U, oof, rid_U)
            y_um, s_um, uid_um = R.aggregate_user_mean(y_U, oof, users_U)
            um = evaluation.evaluate(y_um, s_um, uid_um)
            d[f"C={C}"] = {"roc_auc": m["roc_auc"], "average_precision": m["average_precision"],
                           "recall_at_5pct": m["recall_at_5pct"],
                           "user_mean_roc_auc": um["roc_auc"],
                           "fold_aucs": [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"])
                                         for _, va in folds42],
                           "runtime_s": round(time.time() - t, 1)}
            print(f"    LR {vname:12s} C={C:<5} U AUC={m['roc_auc']:.4f} userMean={um['roc_auc']:.4f} ({time.time()-t:.1f}s)",
                  flush=True)
            if best is None or m["roc_auc"] > best[0]:
                best = (m["roc_auc"], C, oof)
        d["best_C"] = best[1]
        d["best_auc"] = best[0]
        lr_oofs[vname] = best[2]
        linear["variants"][vname] = d
    best_lr_variant = max(linear["variants"], key=lambda v: linear["variants"][v]["best_auc"])
    C_lr = linear["variants"][best_lr_variant]["best_C"]
    oof_lr = lr_oofs[best_lr_variant]
    oof_ens = R.rank_average([oof_best, oof_lr])
    oof_ens_struct = R.rank_average([oof_struct, oof_lr])

    U_final = {}
    for name, oof in [("xgb_best", oof_best), ("xgb_struct_fixed", oof_struct),
                      ("lr_best", oof_lr), ("ensemble_xgb_lr", oof_ens),
                      ("ensemble_struct_lr", oof_ens_struct)]:
        m = evaluation.evaluate(y_U, oof, rid_U)
        ci = R.cluster_auc_ci(y_U, oof, users_U)
        y_um, s_um, uid_um = R.aggregate_user_mean(y_U, oof, users_U)
        um = evaluation.evaluate(y_um, s_um, uid_um)
        strat = {name2: evaluation.evaluate(
            y_U[split_U == name2], oof[split_U == name2], rid_U[split_U == name2])
            for name2 in ("train", "test")}
        U_final[name] = {
            "metrics": {k: m[k] for k in ("roc_auc", "average_precision", "recall_at_5pct",
                                          "precision_at_5pct", "ks", "n", "n_pos")},
            "cluster_auc_ci": ci,
            "user_mean_metrics": {"roc_auc": um["roc_auc"], "average_precision": um["average_precision"],
                                  "recall_at_5pct": um["recall_at_5pct"]},
            "stratified_by_window": {k: {"roc_auc": v["roc_auc"],
                                          "average_precision": v["average_precision"],
                                          "recall_at_5pct": v["recall_at_5pct"]}
                                      for k, v in strat.items()},
            "fold_aucs": [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"])
                          for _, va in folds42],
        }
        print(f"    U {name:22s} AUC={m['roc_auc']:.4f} CI=[{ci['ci_low']:.4f},{ci['ci_high']:.4f}] "
              f"userMean={um['roc_auc']:.4f} AP={m['average_precision']:.4f}", flush=True)
    U_final["cluster_deltas"] = {
        "xgb_best - xgb_struct_fixed": R.cluster_delta_ci(y_U, oof_best, oof_struct, users_U),
        "ensemble_xgb_lr - xgb_best": R.cluster_delta_ci(y_U, oof_ens, oof_best, users_U),
        "lr_best - xgb_best": R.cluster_delta_ci(y_U, oof_lr, oof_best, users_U),
    }

    # --- D3 train 2-fold OOF ---
    print("[fin] D3 train OOF ...", flush=True)
    Xtr_best = feats["train"][cols_best].to_numpy(np.float32)
    Xtr_struct = feats["train"][cols_struct].to_numpy(np.float32)
    oof_d3_best = R.xgb_oof(Xtr_best, y_tr, train_folds, best_params)
    oof_d3_struct = R.xgb_oof(Xtr_struct, y_tr, train_folds, R.XGB_FIXED)
    oof_d3_lr = lr_oof(X_lr_struct[:n_tr] if best_lr_variant == "tfidf+struct" else X_lr_tfidf[:n_tr],
                       y_tr, train_folds, C_lr)
    oof_d3_ens = R.rank_average([oof_d3_best, oof_d3_lr])
    D3 = {}
    for name, oof in [("xgb_best", oof_d3_best), ("xgb_struct_fixed", oof_d3_struct),
                      ("lr_best", oof_d3_lr), ("ensemble_xgb_lr", oof_d3_ens)]:
        m = evaluation.evaluate(y_tr, oof, ids_tr)
        D3[name] = {"metrics": {k: m[k] for k in ("roc_auc", "average_precision", "recall_at_5pct",
                                                   "precision_at_5pct", "ks", "n", "n_pos")},
                    "fold_aucs": [float(evaluation.evaluate(y_tr[va], oof[va], ids_tr[va])["roc_auc"])
                                  for _, va in train_folds]}
        print(f"    D3 {name:18s} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f}", flush=True)
    D3["paired_delta"] = {
        "xgb_best - xgb_struct_fixed": evaluation.paired_delta(
            y_tr, oof_d3_best, oof_d3_struct, ids_tr, B=R.B_BOOT, seed=BOOTSTRAP_SEED),
        "lr_best - xgb_struct_fixed": evaluation.paired_delta(
            y_tr, oof_d3_lr, oof_d3_struct, ids_tr, B=R.B_BOOT, seed=BOOTSTRAP_SEED),
        "ensemble - xgb_best": evaluation.paired_delta(
            y_tr, oof_d3_ens, oof_d3_best, ids_tr, B=R.B_BOOT, seed=BOOTSTRAP_SEED),
    }

    # --- T1 / T2 milestone (oot flag read after ledger append) ---
    print("[fin] T1/T2 milestone ...", flush=True)
    ledger_rec = R.append_ledger({
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "track": "T1+T2",
        "purpose": "C4 MODEL_1 Round-1 strong-baseline milestone read (T1 train->test, T2 train+test->oot; aggregate only)",
        "candidate_hash": f"model1_r1_{best_set}",
        "aggregate_only": True,
    })
    print(f"    ledger: {ledger_rec}", flush=True)
    lab_oot = MF.data.load_labels("oot").sort("sample_id")
    assert feats["oot"].index.to_list() == lab_oot["sample_id"].to_list()
    y_oot = lab_oot["flag"].to_numpy().astype(int)
    ids_oot = np.array([f"{sid}::oot" for sid in lab_oot["sample_id"].to_list()])

    def fit_xgb(Xtr, ytr, Xte, params):
        return xgb.XGBClassifier(**params).fit(Xtr, ytr).predict_proba(Xte)[:, 1]

    X_test_best = feats["test"][cols_best].to_numpy(np.float32)
    X_oot_best = feats["oot"][cols_best].to_numpy(np.float32)
    X_test_struct = feats["test"][cols_struct].to_numpy(np.float32)
    X_oot_struct = feats["oot"][cols_struct].to_numpy(np.float32)
    X_train_lr = (X_lr_struct if best_lr_variant == "tfidf+struct" else X_lr_tfidf)[:n_tr]
    X_test_lr = (mats_s["test"] if best_lr_variant == "tfidf+struct" else mats["test"])
    X_tt_lr = (X_lr_struct if best_lr_variant == "tfidf+struct" else X_lr_tfidf)[:n_tr + n_te]
    X_oot_lr = (X_lr_struct if best_lr_variant == "tfidf+struct" else X_lr_tfidf)[oot_idx]

    sc_t1 = {
        "xgb_best": fit_xgb(Xtr_best, y_tr, X_test_best, best_params),
        "xgb_struct_fixed": fit_xgb(Xtr_struct, y_tr, X_test_struct, R.XGB_FIXED),
        "lr_best": LogisticRegression(C=C_lr, solver="liblinear", dual=True, max_iter=500, tol=1e-3,
                                      random_state=SEED).fit(X_train_lr, y_tr).decision_function(X_test_lr),
    }
    sc_t1["ensemble_xgb_lr"] = R.rank_average([sc_t1["xgb_best"], sc_t1["lr_best"]])
    X_tt_best = np.vstack([Xtr_best, X_test_best])
    X_tt_struct = np.vstack([Xtr_struct, X_test_struct])
    y_tt = np.concatenate([y_tr, y_te])
    sc_t2 = {
        "xgb_best": fit_xgb(X_tt_best, y_tt, X_oot_best, best_params),
        "xgb_struct_fixed": fit_xgb(X_tt_struct, y_tt, X_oot_struct, R.XGB_FIXED),
        "lr_best": LogisticRegression(C=C_lr, solver="liblinear", dual=True, max_iter=500, tol=1e-3,
                                      random_state=SEED).fit(X_tt_lr, y_tt).decision_function(X_oot_lr),
    }
    sc_t2["ensemble_xgb_lr"] = R.rank_average([sc_t2["xgb_best"], sc_t2["lr_best"]])
    # one context fit: fixed XGB on all_base (host/path/seed included)
    cols_all_base = R._cols(U, R.FEATURE_SETS["all_base"])
    sc_t2["xgb_fixed_all_base"] = fit_xgb(
        U[cols_all_base].to_numpy(np.float32), y_U,
        feats["oot"][cols_all_base].to_numpy(np.float32), R.XGB_FIXED)

    base_ref = json.loads((PROJECT_ROOT / "results" / "baseline.json").read_text())
    milestone = {"ledger": ledger_rec, "T1": {"models": {}}, "T2": {"models": {}},
                 "reference_baselines": {}, "B_persist_diagnostic_upper": 1.0}
    for name, score in sc_t1.items():
        m = evaluation.evaluate(y_te, score, ids_te)
        entry = {"metrics": m}
        if name in ("xgb_best", "lr_best"):
            entry["single_ci"] = evaluation.single_ci(y_te, score, ids_te, B=R.B_BOOT, seed=BOOTSTRAP_SEED)
        milestone["T1"]["models"][name] = entry
        print(f"    T1 {name:22s} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f}", flush=True)
    for name, score in sc_t2.items():
        m = evaluation.evaluate(y_oot, score, ids_oot)
        entry = {"metrics": m}
        if name in ("xgb_best", "lr_best", "ensemble_xgb_lr"):
            entry["single_ci"] = evaluation.single_ci(y_oot, score, ids_oot, B=R.B_BOOT, seed=BOOTSTRAP_SEED)
        milestone["T2"]["models"][name] = entry
        print(f"    T2 {name:22s} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f}", flush=True)
    for s in ("test", "oot"):
        milestone["reference_baselines"][s] = {
            b: {k: base_ref["splits"][s]["models"][b][k]
                for k in ("roc_auc", "average_precision", "recall_at_5pct")}
            for b in ("B0", "B1", "B2b")}
    milestone["T2"]["paired_delta_ensemble_vs_xgb"] = evaluation.paired_delta(
        y_oot, sc_t2["ensemble_xgb_lr"], sc_t2["xgb_best"], ids_oot, B=R.B_BOOT, seed=BOOTSTRAP_SEED)
    milestone["T2"]["paired_delta_xgb_vs_fixed_all_base"] = evaluation.paired_delta(
        y_oot, sc_t2["xgb_best"], sc_t2["xgb_fixed_all_base"], ids_oot, B=R.B_BOOT, seed=BOOTSTRAP_SEED)
    milestone["T2"]["paired_delta_xgb_best_vs_struct_fixed"] = evaluation.paired_delta(
        y_oot, sc_t2["xgb_best"], sc_t2["xgb_struct_fixed"], ids_oot, B=R.B_BOOT, seed=BOOTSTRAP_SEED)

    # feature importance (fit on train+test, the T2 model)
    m_imp = xgb.XGBClassifier(**best_params).fit(X_tt_best, y_tt)
    imp = sorted(zip(cols_best, m_imp.feature_importances_.tolist()), key=lambda kv: -kv[1])

    # write tuning copy (from extra) for convenience
    (RESULTS_DIR / "model1_tuning.json").write_text(json.dumps({
        "track": "U_seed42", "feature_set": best_set, "n_features": len(cols_best),
        "grid": extra["tuning"]["grid"], "best_config": best_cfg,
        "best_pooled_auc": extra["tuning"]["best_auc"], "best_params": best_params,
        "best_multiseed": extra["tuning"]["multiseed"],
    }, indent=2, default=R._j))
    (RESULTS_DIR / "model1_linear.json").write_text(json.dumps(linear, indent=2, default=R._j))

    final = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "v2",
        "metrics_version": evaluation.METRICS_VERSION,
        "best_set": best_set, "best_config": best_cfg, "best_params": best_params,
        "n_features_best": len(cols_best),
        "U_final": U_final, "D3_final": D3,
        "linear": linear,
        "milestone_T1_T2": milestone,
        "feature_importance_gain_top40": [{"feature": f, "gain": g} for f, g in imp[:40]],
        "runtime_seconds": round(time.time() - t0, 1),
        "protocol_deviations": [
            "vocab/IDF/SVD statistics fit on train-split events only (label-free), not fold-local refit (PROTOCOL_V2 §3.3/§3.5.3)",
            "LR linear uses dual liblinear (L2 logistic regression on sparse host+path-token TF-IDF, optional standardized st_)",
            "Round-1 strong-baseline exploration; frozen-candidate / harness §8 validation is a follow-up",
        ],
    }
    (RESULTS_DIR / "model1_final.json").write_text(json.dumps(final, indent=2, default=R._j))
    print(f"[fin] done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
