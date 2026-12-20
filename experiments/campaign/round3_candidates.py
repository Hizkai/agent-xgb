"""Round 3 small-step candidate improvement attempts on ``struct`` (discovery only).

Uses cached U OOFs / D1 struct frames from round3_fill (no oot read).
Attempts (all recorded for transparency):
  A. XGB micro-grid (8 configs) on struct, selected by U seed42 folds
  B. Logistic regression on standardized struct (3 C values) + XGB+LR rank ensemble
  C. ExtraTrees / RandomForest on struct (3 configs)
  D. Nested top-k gain feature pruning (k = 16/24/32)
Adoption gate (task): U 3-seed consistent improvement (all 3 seeds > struct, mean >)
AND D1 main/sens not hurt (point delta > -0.01).  Only adopted candidates are
reported as new candidates for read3; struct remains default.

Writes results/campaign/round3_candidates.json.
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
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation
from experiments.campaign import c4_baseline_freeze as FZ

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "campaign"
CACHE = PROJECT_ROOT / ".cache" / "campaign_v3"
OUT = RESULTS_DIR / "round3_candidates.json"
U_SEEDS = [42, 20261220, 7]
B_BOOT = 2000
CUTS = ("2010-06-30", "2010-04-30")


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


def _write(obj):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_j(obj), indent=2, ensure_ascii=False))


def _auc(y, s, ids=None):
    return evaluation.evaluate(y, s, ids)["roc_auc"]


def _metrics(y, s, ids):
    m = evaluation.evaluate(y, s, ids)
    return {k: m[k] for k in ("roc_auc", "average_precision", "recall_at_5pct", "n", "n_pos")}


def _fit_pred(kind, Xtr, ytr, Xte, params):
    if kind == "xgb":
        p = dict(params)
        p["random_state"] = p.get("random_state", SEED)
        m = xgb.XGBClassifier(**p)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1], m
    if kind == "lr":
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr2 = np.where(np.isfinite(Xtr), Xtr, med)
        Xte2 = np.where(np.isfinite(Xte), Xte, med)
        mu = Xtr2.mean(axis=0)
        sd = Xtr2.std(axis=0)
        sd[sd == 0] = 1.0
        Xtr2 = (Xtr2 - mu) / sd
        Xte2 = (Xte2 - mu) / sd
        m = LogisticRegression(C=params["C"], solver="liblinear", max_iter=2000,
                               random_state=SEED)
        m.fit(Xtr2, ytr)
        return m.decision_function(Xte2), m
    if kind in ("et", "rf"):
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr2 = np.where(np.isfinite(Xtr), Xtr, med)
        Xte2 = np.where(np.isfinite(Xte), Xte, med)
        cls = ExtraTreesClassifier if kind == "et" else RandomForestClassifier
        m = cls(random_state=SEED, n_jobs=8, **params)
        m.fit(Xtr2, ytr)
        return m.predict_proba(Xte2)[:, 1], m
    raise ValueError(kind)


def _oof(X, y, folds, kind, params):
    oof = np.zeros(len(y))
    for tr, va in folds:
        sc, _ = _fit_pred(kind, X[tr], y[tr], X[va], params)
        oof[va] = sc
    return oof


def _nested_prune_oof(X, y, folds, k, params):
    oof = np.zeros(len(y))
    for tr, va in folds:
        p = dict(params)
        p["random_state"] = SEED
        m = xgb.XGBClassifier(**p).fit(X[tr], y[tr])
        imp = m.feature_importances_
        sel = np.argsort(-imp)[:k]
        m2 = xgb.XGBClassifier(**dict(p)).fit(X[tr][:, sel], y[tr])
        oof[va] = m2.predict_proba(X[va][:, sel])[:, 1]
    return oof


def _rank_avg(a, b):
    r1 = pd.Series(a).rank(method="average").to_numpy()
    r2 = pd.Series(b).rank(method="average").to_numpy()
    r1 = (r1 - 1) / max(len(r1) - 1, 1)
    r2 = (r2 - 1) / max(len(r2) - 1, 1)
    return 0.5 * (r1 + r2)


def _d1_eval(config, d1_frames, d1_y, d1_ids):
    """config: ("xgb", params) | ("lr", params) | ("et"/"rf", params) | ("prune", k)."""
    out = {}
    for cut in CUTS:
        Xf = d1_frames[cut][0].to_numpy(np.float32)
        Xs = d1_frames[cut][1].to_numpy(np.float32)
        kind = config[0]
        if kind == "prune":
            p = dict(FZ.XGB_FIXED); p["random_state"] = SEED
            m = xgb.XGBClassifier(**p).fit(Xf, d1_y)
            sel = np.argsort(-m.feature_importances_)[:config[1]]
            m2 = xgb.XGBClassifier(**p).fit(Xf[:, sel], d1_y)
            sc = m2.predict_proba(Xs[:, sel])[:, 1]
        elif kind == "ens_lr":
            sx, _ = _fit_pred("xgb", Xf, d1_y, Xs, FZ.XGB_FIXED)
            sl, _ = _fit_pred("lr", Xf, d1_y, Xs, config[1])
            sc = _rank_avg(sx, sl)
        else:
            sc, _ = _fit_pred(kind, Xf, d1_y, Xs, config[1])
        out[cut] = {"metrics": _metrics(d1_y, sc, d1_ids), "score": sc}
    return out


def _d3_eval(config, Xtr, ytr, folds):
    kind = config[0]
    if kind == "prune":
        oof = _nested_prune_oof(Xtr, ytr, folds, config[1], FZ.XGB_FIXED)
    elif kind == "ens_lr":
        ox = _oof(Xtr, ytr, folds, "xgb", FZ.XGB_FIXED)
        ol = _oof(Xtr, ytr, folds, "lr", config[1])
        oof = _rank_avg(ox, ol)
    else:
        oof = _oof(Xtr, ytr, folds, kind, config[1])
    return oof


def main():
    t0 = time.time()
    prep = FZ._prepare_discovery()
    keys_U = prep["row_keys_U"]
    users_U, y_U = prep["users_U"], prep["y_U"]
    st_U = prep["cand_U"]["struct"]
    X_U = st_U.to_numpy(np.float64).astype(np.float32)
    folds = {seed: prep["folds"][seed] for seed in U_SEEDS}
    folds42 = [(np.where(np.array(folds[42]["row_fold"]) != k)[0],
                np.where(np.array(folds[42]["row_fold"]) == k)[0]) for k in range(5)]
    folds_by_seed = {}
    for seed in U_SEEDS:
        fa = np.array(folds[seed]["row_fold"])
        folds_by_seed[seed] = [(np.where(fa != k)[0], np.where(fa == k)[0]) for k in range(5)]
    # D1 struct frames saved by round3_fill
    d1_frames = {}
    for cut in CUTS:
        f = pd.read_parquet(CACHE / f"d1_struct_{cut}_fit.parquet").set_index("sample_id").reindex(prep["lab"]["train"][0])
        s = pd.read_parquet(CACHE / f"d1_struct_{cut}_score.parquet").set_index("sample_id").reindex(prep["lab"]["train"][0])
        d1_frames[cut] = (f, s)
    d1_y = prep["lab"]["train"][1]
    d1_ids = prep["lab"]["train"][0]
    d1_struct = None
    # D3 struct
    st_tr = prep["cand"]["train"]["struct"].reindex(prep["lab"]["train"][0])
    X_tr = st_tr.to_numpy(np.float32)
    y_tr = prep["lab"]["train"][1]
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    d3_folds = list(skf.split(np.zeros(len(y_tr)), y_tr))
    ids_tr = [f"{u}::train" for u in prep["lab"]["train"][0]]
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "protocol": "discovery only (U/D1/D3; no oot read)",
           "struct_reference": {
               "U_seed42": _metrics(y_U, _oof(X_U, y_U, folds_by_seed[42], "xgb", FZ.XGB_FIXED), keys_U),
               "D1": {cut: _metrics(d1_y, _fit_pred("xgb", d1_frames[cut][0].to_numpy(np.float32), d1_y,
                                                    d1_frames[cut][1].to_numpy(np.float32), FZ.XGB_FIXED)[0], d1_ids)
                      for cut in CUTS},
               "D3": _metrics(y_tr, _oof(X_tr, y_tr, d3_folds, "xgb", FZ.XGB_FIXED), ids_tr),
           },
           "attempts": {}, "attempt_count": 0}
    struct_u42_oof = _oof(X_U, y_U, folds_by_seed[42], "xgb", FZ.XGB_FIXED)
    struct_u_oofs = {s: _oof(X_U, y_U, folds_by_seed[s], "xgb", FZ.XGB_FIXED) for s in U_SEEDS}
    struct_auc = {s: _auc(y_U, struct_u_oofs[s], keys_U) for s in U_SEEDS}
    struct_3seed = float(np.mean(list(struct_auc.values())))
    print("struct U AUC seeds", struct_auc, "mean", struct_3seed, flush=True)

    # ---------------- A. XGB micro-grid ----------------
    XGB_GRID = [
        ("fixed_d4_n400_lr05", dict(FZ.XGB_FIXED)),
        ("d3_n400_lr05_mcw5", {**FZ.XGB_FIXED, "max_depth": 3, "n_estimators": 400}),
        ("d3_n600_lr03_mcw5_c07", {**FZ.XGB_FIXED, "max_depth": 3, "n_estimators": 600,
                                   "learning_rate": 0.03, "colsample_bytree": 0.7}),
        ("d4_n600_lr03_mcw5_c06", {**FZ.XGB_FIXED, "max_depth": 4, "n_estimators": 600,
                                   "learning_rate": 0.03, "colsample_bytree": 0.6}),
        ("d2_n400_lr05_mcw5", {**FZ.XGB_FIXED, "max_depth": 2, "n_estimators": 400}),
        ("d4_n300_lr05_mcw3_c10", {**FZ.XGB_FIXED, "max_depth": 4, "n_estimators": 300,
                                   "min_child_weight": 3, "colsample_bytree": 1.0}),
        ("d3_n400_lr05_mcw10_s07_c06_l2", {**FZ.XGB_FIXED, "max_depth": 3, "n_estimators": 400,
                                           "min_child_weight": 10, "subsample": 0.7,
                                           "colsample_bytree": 0.6, "reg_lambda": 2.0}),
        ("d4_n400_lr05_mcw5_c10_s07", {**FZ.XGB_FIXED, "max_depth": 4, "n_estimators": 400,
                                       "colsample_bytree": 1.0, "subsample": 0.7}),
    ]
    grid_res = {}
    for name, params in XGB_GRID:
        oof42 = _oof(X_U, y_U, folds_by_seed[42], "xgb", params)
        m = _metrics(y_U, oof42, keys_U)
        fold_aucs = [float(_auc(y_U[va], oof42[va], [keys_U[i] for i in va]))
                     for _, va in folds_by_seed[42]]
        grid_res[name] = {"U_seed42": m, "fold_aucs": fold_aucs}
        print(f"  A {name:34s} U42 AUC={m['roc_auc']:.4f}", flush=True)
    out["attempt_count"] += len(XGB_GRID)
    best_grid = max(grid_res, key=lambda k: grid_res[k]["U_seed42"]["roc_auc"])
    best_params = dict(dict(XGB_GRID)[best_grid])
    # multi-seed + D1/D3 for best grid config (plus fixed reference already)
    oofs_best = {s: _oof(X_U, y_U, folds_by_seed[s], "xgb", best_params) for s in U_SEEDS}
    best_u = {s: _metrics(y_U, oofs_best[s], keys_U) for s in U_SEEDS}
    grid_3seed = float(np.mean([best_u[s]["roc_auc"] for s in U_SEEDS]))
    d1_best = _d1_eval(("xgb", best_params), d1_frames, d1_y, d1_ids)
    d3_best = _metrics(y_tr, _d3_eval(("xgb", best_params), X_tr, y_tr, d3_folds), ids_tr)
    grid_delta = FZ._pair_delta(y_U, oofs_best[42], struct_u42_oof, keys_U,
                                groups=users_U, B=B_BOOT, seed=BOOTSTRAP_SEED)
    out["attempts"]["A_xgb_grid"] = {
        "grid": grid_res, "best_config": best_grid, "best_seed42": best_u[42],
        "best_3seed": best_u, "best_3seed_mean": grid_3seed,
        "delta_vs_struct_seed42": grid_delta,
        "delta_3seed_mean": grid_3seed - struct_3seed,
        "D1": {c: d1_best[c]["metrics"] for c in CUTS},
        "D3": d3_best,
    }

    # ---------------- B. LR on struct + ensemble ----------------
    lr_grid = {}
    for Cval in (0.01, 0.1, 1.0):
        oof42 = _oof(X_U, y_U, folds_by_seed[42], "lr", {"C": Cval})
        m = _metrics(y_U, oof42, keys_U)
        lr_grid[Cval] = {"U_seed42": m, "oof42": oof42}
        print(f"  B LR C={Cval}: U42 AUC={m['roc_auc']:.4f}", flush=True)
    out["attempt_count"] += len(lr_grid)
    best_C = max(lr_grid, key=lambda k: lr_grid[k]["U_seed42"]["roc_auc"])
    lr_oofs = {s: _oof(X_U, y_U, folds_by_seed[s], "lr", {"C": best_C}) for s in U_SEEDS}
    lr_u = {s: _metrics(y_U, lr_oofs[s], keys_U) for s in U_SEEDS}
    lr_3seed = float(np.mean([lr_u[s]["roc_auc"] for s in U_SEEDS]))
    ens_oofs = {s: _rank_avg(struct_u_oofs[s], lr_oofs[s]) for s in U_SEEDS}
    ens_u = {s: _metrics(y_U, ens_oofs[s], keys_U) for s in U_SEEDS}
    ens_3seed = float(np.mean([ens_u[s]["roc_auc"] for s in U_SEEDS]))
    ens_delta42 = FZ._pair_delta(y_U, ens_oofs[42], struct_u42_oof, keys_U,
                                 groups=users_U, B=B_BOOT, seed=BOOTSTRAP_SEED)
    d1_ens = _d1_eval(("ens_lr", {"C": best_C}), d1_frames, d1_y, d1_ids)
    d3_ens = _metrics(y_tr, _d3_eval(("ens_lr", {"C": best_C}), X_tr, y_tr, d3_folds), ids_tr)
    out["attempts"]["B_lr_ensemble"] = {
        "lr_grid_seed42": {str(k): v["U_seed42"] for k, v in lr_grid.items()},
        "best_C": best_C,
        "lr_3seed": lr_u, "lr_3seed_mean": lr_3seed,
        "ensemble_3seed": ens_u, "ensemble_3seed_mean": ens_3seed,
        "ensemble_delta_vs_struct_seed42": ens_delta42,
        "ensemble_delta_3seed_mean": ens_3seed - struct_3seed,
        "D1_ensemble": {c: d1_ens[c]["metrics"] for c in CUTS},
        "D3_ensemble": d3_ens,
    }

    # ---------------- C. ExtraTrees / RandomForest ----------------
    tree_grid = {
        "et_300_leaf3_sqrt": ("et", {"n_estimators": 300, "min_samples_leaf": 3, "max_features": "sqrt"}),
        "et_500_leaf5_sqrt": ("et", {"n_estimators": 500, "min_samples_leaf": 5, "max_features": "sqrt"}),
        "rf_300_leaf3_sqrt": ("rf", {"n_estimators": 300, "min_samples_leaf": 3, "max_features": "sqrt"}),
    }
    tree_res = {}
    for name, (kind, params) in tree_grid.items():
        oof42 = _oof(X_U, y_U, folds_by_seed[42], kind, params)
        m = _metrics(y_U, oof42, keys_U)
        tree_res[name] = {"U_seed42": m, "oof42": oof42}
        print(f"  C {name:24s} U42 AUC={m['roc_auc']:.4f}", flush=True)
    out["attempt_count"] += len(tree_grid)
    best_tree = max(tree_res, key=lambda k: tree_res[k]["U_seed42"]["roc_auc"])
    tk, tp = tree_grid[best_tree]
    tree_oofs = {s: _oof(X_U, y_U, folds_by_seed[s], tk, tp) for s in U_SEEDS}
    tree_u = {s: _metrics(y_U, tree_oofs[s], keys_U) for s in U_SEEDS}
    tree_3seed = float(np.mean([tree_u[s]["roc_auc"] for s in U_SEEDS]))
    d1_tree = _d1_eval((tk, tp), d1_frames, d1_y, d1_ids)
    d3_tree = _metrics(y_tr, _d3_eval((tk, tp), X_tr, y_tr, d3_folds), ids_tr)
    out["attempts"]["C_trees"] = {
        "grid_seed42": {k: v["U_seed42"] for k, v in tree_res.items()},
        "best_tree": best_tree, "best_3seed": tree_u, "best_3seed_mean": tree_3seed,
        "delta_3seed_mean": tree_3seed - struct_3seed,
        "D1": {c: d1_tree[c]["metrics"] for c in CUTS}, "D3": d3_tree,
    }

    # ---------------- D. nested top-k feature pruning ----------------
    prune_res = {}
    for k in (16, 24, 32):
        oof42 = _nested_prune_oof(X_U, y_U, folds_by_seed[42], k, FZ.XGB_FIXED)
        m = _metrics(y_U, oof42, keys_U)
        prune_res[k] = {"U_seed42": m, "oof42": oof42}
        print(f"  D prune k={k:2d}: U42 AUC={m['roc_auc']:.4f}", flush=True)
    out["attempt_count"] += len(prune_res)
    best_k = max(prune_res, key=lambda k: prune_res[k]["U_seed42"]["roc_auc"])
    prune_oofs = {s: _nested_prune_oof(X_U, y_U, folds_by_seed[s], best_k, FZ.XGB_FIXED)
                  for s in U_SEEDS}
    prune_u = {s: _metrics(y_U, prune_oofs[s], keys_U) for s in U_SEEDS}
    prune_3seed = float(np.mean([prune_u[s]["roc_auc"] for s in U_SEEDS]))
    d1_prune = _d1_eval(("prune", best_k), d1_frames, d1_y, d1_ids)
    d3_prune = _metrics(y_tr, _d3_eval(("prune", best_k), X_tr, y_tr, d3_folds), ids_tr)
    out["attempts"]["D_pruning"] = {
        "grid_seed42": {str(k): v["U_seed42"] for k, v in prune_res.items()},
        "best_k": best_k, "best_3seed": prune_u, "best_3seed_mean": prune_3seed,
        "delta_3seed_mean": prune_3seed - struct_3seed,
        "D1": {c: d1_prune[c]["metrics"] for c in CUTS}, "D3": d3_prune,
    }

    # ---------------- adoption decision ----------------
    D1_struct = {c: out["struct_reference"]["D1"][c]["roc_auc"] for c in CUTS}
    candidates = [
        ("A_best_grid", grid_res[best_grid]["U_seed42"]["roc_auc"], grid_3seed,
         {c: d1_best[c]["metrics"]["roc_auc"] for c in CUTS}, D1_struct),
        ("B_ensemble", ens_u[42]["roc_auc"], ens_3seed,
         {c: d1_ens[c]["metrics"]["roc_auc"] for c in CUTS}, D1_struct),
        ("C_best_tree", tree_u[42]["roc_auc"], tree_3seed,
         {c: d1_tree[c]["metrics"]["roc_auc"] for c in CUTS}, D1_struct),
        ("D_prune", prune_u[42]["roc_auc"], prune_3seed,
         {c: d1_prune[c]["metrics"]["roc_auc"] for c in CUTS}, D1_struct),
    ]
    decisions = {}
    for name, u42, u3, d1_aucs, d1_ref in candidates:
        # per-seed direction for best of each attempt group
        if name == "A_best_grid":
            oofs = oofs_best
        elif name == "B_ensemble":
            oofs = ens_oofs
        elif name == "C_best_tree":
            oofs = tree_oofs
        else:
            oofs = prune_oofs
        seed_aucs = {s: _auc(y_U, oofs[s], keys_U) for s in U_SEEDS}
        seed_deltas = {str(s): seed_aucs[s] - struct_auc[s] for s in U_SEEDS}
        d1_deltas = {c: d1_aucs[c] - d1_ref[c] for c in CUTS}
        adopt = bool(all(v > 0 for v in seed_deltas.values()) and u3 > struct_3seed and
                     all(v > -0.01 for v in d1_deltas.values()))
        decisions[name] = {
            "U_seed42": u42, "U_3seed_mean": u3, "struct_seed42": struct_auc[42],
            "struct_3seed_mean": struct_3seed,
            "seed_deltas_vs_struct": seed_deltas,
            "D1_deltas_vs_struct": d1_deltas,
            "adopt": adopt,
        }
        print(f"  decision {name:14s} seed_deltas={seed_deltas} D1_delta={d1_deltas} adopt={adopt}", flush=True)
    out["decisions"] = decisions
    out["adopted_candidates"] = [k for k, v in decisions.items() if v["adopt"]]
    out["attempt_count_total_new"] = out["attempt_count"]
    out["prior_round2_attempts_referenced"] = {
        "C2 beh_/eda_ (struct+beh/+eda/+both/beh_core/eda_core)": "no increment (FEATURES_2.md)",
        "C3 sem_ (struct+sem, +/-groups, placebo)": "no increment / negative (SEMANTICS_2.md)",
    }
    out["runtime_seconds"] = round(time.time() - t0, 1)
    _write(out)
    print(f"wrote {OUT} ({time.time()-t0:.1f}s); adopted={out['adopted_candidates']}", flush=True)


if __name__ == "__main__":
    main()
