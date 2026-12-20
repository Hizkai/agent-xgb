"""Round-3 (C2): U-track candidate evaluation + struct vs B0 paired cluster delta.

Uses the C4 campaign harness (fold-local host vocab via freeze_features;
HistoryBuilder fold-local vocab; campaign.user_folds) and the frozen baseline
model params. No oot flag or oot events are read.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from agentxgb import BOOTSTRAP_SEED, evaluation
from experiments.campaign import c4_baseline_freeze as C4BF
from experiments.campaign import freeze_features as FF

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "campaign" / "r3_u.json"
BF = json.loads((ROOT / "results" / "campaign_v2_baseline_freeze.json").read_text())
TUNED = BF["b2c_tuned_params"]
XGB_FIXED = C4BF.XGB_FIXED
B_BOOT = 2000
SEEDS = [42, 20261220, 7]

# Candidate models to fit on seed 42; multiseed only for key candidates.
SEED42_MODELS = [
    "B0", "B2c-tuned", "B2ch", "struct",
    "struct+seed", "struct+hostbag", "struct+seed+hostbag",
    "struct+hist_base", "struct+hist_full",
    "struct+seed+hist_base", "struct+seed+hostbag+hist",
    "B2ch+struct",
]
MULTISEED_MODELS = [
    "B0", "B2c-tuned", "struct",
    "struct+seed+hostbag", "struct+hist_full",
    "struct+seed+hostbag+hist", "B2ch+struct",
]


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


def _one_fold(i, fold_assign, frames, params_by_model, models, y):
    tr = np.where(fold_assign != i)[0]
    va = np.where(fold_assign == i)[0]
    out = {}
    for m in models:
        X = frames[m]
        clf = xgb.XGBClassifier(**params_by_model.get(m, XGB_FIXED))
        clf.fit(X[tr], y[tr])
        out[m] = clf.predict_proba(X[va])[:, 1]
    return out


def main() -> None:
    t_all = time.time()
    prep = C4BF._prepare_discovery()
    hb = C4BF._history_builder_U(prep)
    dense, hosts = prep["dense_U"], prep["hosts"]
    rows_U, row_keys_U = prep["rows_U"], prep["row_keys_U"]
    users_U, y_U = prep["users_U"], prep["y_U"]
    b0_U, b1_U = prep["b0_U"], prep["b1_U"]
    struct_U = prep["cand_U"]["struct"]
    train_mask, test_mask = prep["train_mask_U"], prep["test_mask_U"]

    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "protocol": "v2.1",
        "track": "U train+test pool; C.user_folds 5-fold group CV x 3 seeds; no oot",
        "baseline_freeze_ref": {
            "U": BF["U"],
            "U_paired_deltas": BF["U_paired_deltas"],
            "b2c_tuned_params": TUNED,
        },
        "seeds": SEEDS,
        "seed42_models": SEED42_MODELS,
        "multiseed_models": MULTISEED_MODELS,
        "results": {},
        "deltas": {},
    }
    oof_by_seed = {}
    for seed in SEEDS:
        models = SEED42_MODELS if seed == 42 else MULTISEED_MODELS
        t_seed = time.time()
        fold_assign = np.array(prep["folds"][seed]["row_fold"])
        oofs = {m: np.zeros(len(y_U)) for m in models}
        for k in range(5):
            fit_mask = fold_assign != k
            vocab = FF.vocab_from_dense(dense, hosts, users_U, fit_mask, top_n=200)
            bag = FF.hostbag_frame(dense, hosts, vocab, row_keys_U)
            hist = hb.transform(rows_U, vocab, row_keys=row_keys_U)
            hist_host_cols = [
                c for c in hist.columns
                if c.startswith("hist1_hostbag_") or c.startswith("hist2_hostbag_") or c.startswith("rec_host_")
            ]
            hist_base = hist[[c for c in hist.columns if c not in hist_host_cols]]
            b2c = b0_U.join(b1_U, how="left").join(bag, how="left")
            b2ch = b2c.join(hist, how="left")
            frames = {
                "B0": b0_U.to_numpy(np.float32),
                "B2c-tuned": b2c.to_numpy(np.float32),
                "B2ch": b2ch.to_numpy(np.float32),
                "struct": struct_U.to_numpy(np.float32),
                "struct+seed": pd.concat([struct_U, b1_U], axis=1).to_numpy(np.float32),
                "struct+hostbag": pd.concat([struct_U, bag], axis=1).to_numpy(np.float32),
                "struct+seed+hostbag": pd.concat([struct_U, b1_U, bag], axis=1).to_numpy(np.float32),
                "struct+hist_base": pd.concat([struct_U, hist_base], axis=1).to_numpy(np.float32),
                "struct+hist_full": pd.concat([struct_U, hist], axis=1).to_numpy(np.float32),
                "struct+seed+hist_base": pd.concat([struct_U, b1_U, hist_base], axis=1).to_numpy(np.float32),
                "struct+seed+hostbag+hist": pd.concat([struct_U, b1_U, bag, hist], axis=1).to_numpy(np.float32),
                "B2ch+struct": pd.concat([b2ch, struct_U], axis=1).to_numpy(np.float32),
            }
            params_by_model = {"B2c-tuned": TUNED}
            preds = _one_fold(k, fold_assign, frames, params_by_model, models, y_U)
            for m in models:
                oofs[m][np.where(fold_assign == k)[0]] = preds[m]
        oof_by_seed[seed] = oofs
        seed_res = {}
        for m in models:
            r = C4BF._split_metrics(y_U, oofs[m], row_keys_U, users_U, train_mask, test_mask)
            r["fold_aucs"] = [
                float(evaluation.evaluate(y_U[fold_assign == k], oofs[m][fold_assign == k],
                                          [rk for rk, f in zip(row_keys_U, fold_assign) if f == k])["roc_auc"])
                for k in range(5)
            ]
            if seed == 42:
                ci = C4BF._fast_cluster_auc_ci(y_U, oofs[m], users_U, B=B_BOOT, seed=BOOTSTRAP_SEED)
                r["cluster_ci_auc"] = {"low": ci["low"], "high": ci["high"], "se": ci["se"]}
            seed_res[m] = r
            print(
                f"U seed={seed} {m:28s} AUC={r['overall']['roc_auc']:.4f} "
                f"AP={r['overall']['average_precision']:.4f} "
                f"R@5%={r['overall']['recall_at_5pct']:.3f}",
                flush=True,
            )
        out["results"][str(seed)] = seed_res
        print(f"  seed {seed} done ({time.time()-t_seed:.1f}s)", flush=True)

    # multiseed summaries
    for m in MULTISEED_MODELS:
        aucs = [out["results"][str(s)][m]["overall"]["roc_auc"] for s in SEEDS]
        out.setdefault("multiseed", {})[m] = {
            "aucs": aucs,
            "mean_auc": float(np.mean(aucs)),
            "std_auc": float(np.std(aucs, ddof=1)),
        }

    # paired cluster deltas (seed 42, B=2000)
    oofs42 = oof_by_seed[42]
    comparisons = [
        ("struct", "B0"),
        ("struct", "B2c-tuned"),
        ("B0", "B2c-tuned"),
    ]
    for cand in [
        "struct+seed", "struct+hostbag", "struct+seed+hostbag",
        "struct+hist_base", "struct+hist_full",
        "struct+seed+hist_base", "struct+seed+hostbag+hist", "B2ch+struct",
    ]:
        comparisons.append((cand, "B2c-tuned"))
        if cand in ("struct+seed+hostbag", "struct+hist_full",
                    "struct+seed+hostbag+hist", "B2ch+struct"):
            comparisons.append((cand, "B0"))
    for cand in ["struct+hostbag", "struct+hist_full", "struct+seed+hostbag+hist", "B2ch+struct"]:
        comparisons.append((cand, "struct"))
    for a, b in comparisons:
        pd_ = evaluation.paired_delta(
            y_U, oofs42[a], oofs42[b], np.array(row_keys_U),
            B=B_BOOT, seed=BOOTSTRAP_SEED, groups=users_U,
        )
        out["deltas"][f"{a} - {b}"] = {
            "delta_auc": pd_["delta"]["roc_auc"],
            "ci_low": pd_["ci_low"]["roc_auc"],
            "ci_high": pd_["ci_high"]["roc_auc"],
            "se": pd_["se"]["roc_auc"],
            "mde80": pd_["mde80"]["roc_auc"],
            "p_two_sided": pd_["p_two_sided"]["roc_auc"],
            "delta_ap": pd_["delta"]["average_precision"],
            "ci_low_ap": pd_["ci_low"]["average_precision"],
            "ci_high_ap": pd_["ci_high"]["average_precision"],
            "delta_r5": pd_["delta"]["recall_at_5pct"],
            "ci_low_r5": pd_["ci_low"]["recall_at_5pct"],
            "ci_high_r5": pd_["ci_high"]["recall_at_5pct"],
        }
        print(
            f"ΔU {a} - {b}: {pd_['delta']['roc_auc']:+.4f} "
            f"[{pd_['ci_low']['roc_auc']:+.4f},{pd_['ci_high']['roc_auc']:+.4f}] "
            f"MDE80={pd_['mde80']['roc_auc']:.4f}",
            flush=True,
        )
    out["runtime_s"] = round(time.time() - t_all, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_j(out), indent=2, ensure_ascii=False))
    print(f"wrote {OUT} ({out['runtime_s']}s)", flush=True)


if __name__ == "__main__":
    main()
