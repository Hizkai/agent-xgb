"""Compact hypothesis-driven subsets of beh_/eda_ (U + D3; no oot read)."""

from __future__ import annotations

import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from agentxgb import BOOTSTRAP_SEED, SEED, data, evaluation
from experiments.campaign import beh2_eval as BE
from experiments.campaign import model1_run as R

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "campaign" / "beh2_compact.json"

BEH_CORE = [
    "beh_frac_night0005",
    "beh_days_night0005_frac",
    "beh_frac_hour06",
    "beh_hour_hhi",
    "beh_day_last_hour_mean",
    "beh_day_cv",
    "beh_day_gini",
    "beh_last_event_pos",
    "beh_active_day_coverage",
    "beh_inner_gap_p90",
    "beh_sess_dur_mean",
    "beh_host_entropy_diff",
]
EDA_CORE = [
    "eda_night_hit",
    "eda_hour06_hit",
    "eda_wikileaks_hit",
    "eda_keylogger_hit",
    "eda_jobhunt_late",
    "eda_early_stop_heavy",
    "eda_remote_high",
]


def main() -> None:
    t0 = time.time()
    f_tr = BE.assemble_full_split("train")
    f_te = BE.assemble_full_split("test")
    ltr = data.load_labels("train").sort("sample_id")
    lte = data.load_labels("test").sort("sample_id")
    users_tr = ltr["sample_id"].to_list()
    users_te = lte["sample_id"].to_list()
    y_tr = ltr["flag"].to_numpy().astype(int)
    y_te = lte["flag"].to_numpy().astype(int)
    f_tr = f_tr.reindex(users_tr)
    f_te = f_te.reindex(users_te)
    U = pd.concat([f_tr, f_te], axis=0, ignore_index=True)
    y_U = np.concatenate([y_tr, y_te])
    users_U = np.array(users_tr + users_te)
    split_U = np.array(["train"] * len(users_tr) + ["test"] * len(users_te))
    rid_U = np.array([f"{u}::train" for u in users_tr] + [f"{u}::test" for u in users_te])
    folds = {s: R.make_folds(y_U, users_U, s)[0] for s in [42, 20261220, 7]}
    st_cols = [c for c in U.columns if c.startswith("st_")]
    sets = {
        "struct": st_cols,
        "struct+beh_core": st_cols + BEH_CORE,
        "struct+eda_core": st_cols + EDA_CORE,
        "struct+beh_core+eda_core": st_cols + BEH_CORE + EDA_CORE,
    }
    res: dict = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "beh_core": BEH_CORE,
        "eda_core": EDA_CORE,
        "U": {},
        "D3": {},
        "no_oot_read": True,
    }
    print(f"U pool {U.shape}; compact sets: {[len(v) for v in sets.values()]}", flush=True)
    oof42 = {}
    for name, cols in sets.items():
        X = U[cols].to_numpy(np.float32)
        aucs = []
        for seed in [42, 20261220, 7]:
            oof = R.xgb_oof(X, y_U, folds[seed], R.XGB_FIXED)
            m = evaluation.evaluate(y_U, oof, rid_U)
            aucs.append(m["roc_auc"])
            if seed == 42:
                oof42[name] = oof
                ci = R.cluster_auc_ci(y_U, oof, users_U)
                tr_auc = evaluation.evaluate(y_U[split_U == "train"], oof[split_U == "train"], rid_U[split_U == "train"])["roc_auc"]
                te_auc = evaluation.evaluate(y_U[split_U == "test"], oof[split_U == "test"], rid_U[split_U == "test"])["roc_auc"]
                res["U"][name] = {
                    "n_features": len(cols),
                    "auc_42": m["roc_auc"],
                    "ap_42": m["average_precision"],
                    "r5_42": m["recall_at_5pct"],
                    "ci_42": ci,
                    "train_row_auc": tr_auc,
                    "test_row_auc": te_auc,
                    "fold_aucs": [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"]) for _, va in folds[42]],
                }
        res["U"][name]["aucs_3seeds"] = aucs
        res["U"][name]["mean_auc"] = float(np.mean(aucs))
        res["U"][name]["std_auc"] = float(np.std(aucs, ddof=1))
        print(
            f"  U {name:26s} nf={len(cols):3d} 42={aucs[0]:.4f} "
            f"mean={np.mean(aucs):.4f} sd={np.std(aucs, ddof=1):.4f} "
            f"testRow={res['U'][name]['test_row_auc']:.4f}",
            flush=True,
        )
    for a, b in [("struct+beh_core", "struct"), ("struct+eda_core", "struct"),
                 ("struct+beh_core+eda_core", "struct"), ("struct+beh_core+eda_core", "struct+beh_core"),
                 ("struct+beh_core+eda_core", "struct+eda_core")]:
        cd = R.cluster_delta_ci(y_U, oof42[a], oof42[b], users_U)
        res["U"].setdefault("deltas", {})[f"{a} - {b}"] = cd
        print(f"  ΔU {a} - {b}: {cd['delta']:+.4f} CI=[{cd['ci_low']:+.4f},{cd['ci_high']:+.4f}]", flush=True)

    # D3
    rid_tr = np.array([f"{u}::train" for u in users_tr])
    skf2 = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    folds_d3 = list(skf2.split(np.zeros(len(y_tr)), y_tr))
    oofs_d3 = {}
    for name, cols in sets.items():
        X = f_tr[cols].to_numpy(np.float32)
        oof = R.xgb_oof(X, y_tr, folds_d3, R.XGB_FIXED)
        oofs_d3[name] = oof
        m = evaluation.evaluate(y_tr, oof, rid_tr)
        res["D3"][name] = {
            "n_features": len(cols),
            "auc": m["roc_auc"],
            "ap": m["average_precision"],
            "r5": m["recall_at_5pct"],
            "fold_aucs": [float(evaluation.evaluate(y_tr[va], oof[va], rid_tr[va])["roc_auc"]) for _, va in folds_d3],
        }
        print(f"  D3 {name:26s} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f}", flush=True)
    for a, b in [("struct+beh_core", "struct"), ("struct+eda_core", "struct"),
                 ("struct+beh_core+eda_core", "struct")]:
        pd_ = evaluation.paired_delta(y_tr, oofs_d3[a], oofs_d3[b], rid_tr, B=2000, seed=BOOTSTRAP_SEED)
        res["D3"].setdefault("paired_deltas", {})[f"{a} - {b}"] = pd_
        print(f"  ΔD3 {a} - {b}: {pd_['delta']['roc_auc']:+.4f} CI=[{pd_['ci_low']['roc_auc']:+.4f},{pd_['ci_high']['roc_auc']:+.4f}]", flush=True)
    res["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(BE._j(res), indent=2, ensure_ascii=False))
    print(f"wrote {OUT} ({res['runtime_s']}s)", flush=True)


if __name__ == "__main__":
    main()
