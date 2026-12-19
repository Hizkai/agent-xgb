"""E6 · Robustness supplements for the final model B3 (stage B, train-only).

Stage A already covered the baselines (B0/B1/B2b): OOF vs in-sample, audit
three questions, head/torso/tail strata, last-month drift PSI + covariate-shift
probe, power/MDE table (results/validation_stage_a.json).  This script fills
the gap for the final model B3 / candidate pool:

  R1 user-disjoint check on train: B3 OOF (each user scored by a model fit on
     the other half = user-disjoint by construction) vs in-sample memorisation;
     plus multi-seed training-noise sensitivity for B3.
     (External test/oot user-disjoint probe is part of experiments/final_oot_read.py,
      run once at the final milestone.)
  R2/R3: summarised from results/validation_e4_growth.json (B3 audit Q1–Q3,
     strata, carried out in E4).
  R4 drift for B3: last-30-day (1-month window) feature PSI + covariate-shift
     stress probe (full-window-trained B3 scored on last-month features).

Writes results/validation_e6_robustness.json.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone

import numpy as np

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation
from agentxgb import loop as L
from agentxgb import scoring as S
from agentxgb import taxonomy as tx
from experiments import common
from experiments import w3common as W
from experiments.exp_robustness import _psi

MODELS = ("B0", "B1", "B2b")


def _log(msg: str) -> None:
    W.log("E6", msg)


def run() -> dict:
    t0 = time.time()
    ids, y = common.load_train_labels()
    ids_arr = np.asarray(ids)
    folds = common.make_folds(y)
    feats_full = common.load_features("full")

    # ------------------------------------------------------------------
    # R1: B3 OOF (user-disjoint on train) vs in-sample + multi-seed noise
    # ------------------------------------------------------------------
    _log("B3 features + OOF / in-sample / multi-seed sensitivity ...")
    tax = W.train_taxonomy()
    base = W.load_base("train")
    X_main, X_tag, X_b0, units = W.b3_train_features(tax=tax, base=base, ids=ids)
    oof42 = L.oof_predict(X_main, y, folds)
    ins = evaluation.evaluate(y, L._fit_predict(X_main, y, X_main), ids_arr)["roc_auc"]
    r1 = {
        "B3_oof_auc": evaluation.evaluate(y, oof42, ids_arr)["roc_auc"],
        "B3_in_sample_auc": ins,
        "note": ("OOF is user-disjoint by construction (each user scored by a model fit on the "
                 "other half); in-sample ≈1 shows memorisation capacity"),
        "multi_seed_sensitivity": {},
    }
    for s in (43, 7):
        # fit with alternate model seed
        import xgboost as xgb
        from agentxgb import baselines as B
        params = {**B.XGB_PARAMS, "random_state": s}
        oof_alt = np.zeros(len(y))
        for tr, va in folds:
            m = xgb.XGBClassifier(**params).fit(X_main.iloc[tr], y[tr])
            oof_alt[va] = m.predict_proba(X_main.iloc[va])[:, 1]
        d = W.paired(y, oof42, oof_alt, ids_arr)
        r1["multi_seed_sensitivity"][f"B3_seed42_vs_seed{s}"] = {
            "delta_auc": d["delta"]["roc_auc"],
            "se_delta_auc": d["se"]["roc_auc"],
            "mde80_auc": d["mde80"]["roc_auc"],
            "ci_low": d["ci_low"]["roc_auc"], "ci_high": d["ci_high"]["roc_auc"],
        }
        _log(f"  B3 seed42 vs seed{s}: ΔAUC={d['delta']['roc_auc']:+.4f} "
             f"SE={d['se']['roc_auc']:.4f} MDE80={d['mde80']['roc_auc']:.4f}")

    # ------------------------------------------------------------------
    # R4 drift for B3: last-month PSI + covariate-shift stress probe
    # ------------------------------------------------------------------
    _log("building B3 features on last-month window (drift probe) ...")
    X_last, X_tag_last, X_b0_last, base_last, units_last = W.b3_variant_features(
        "lastmonth", tax=tax, ids=ids)
    psi_rows = []
    for col in X_main.columns:
        vf = X_main[col].to_numpy(float)
        vl = X_last[col].to_numpy(float)
        psi_rows.append({
            "feature": col,
            "psi": _psi(vf, vl),
            "nan_frac_full": float(np.isnan(vf).mean()),
            "nan_frac_last": float(np.isnan(vl).mean()),
        })
    psi_rows = sorted(psi_rows, key=lambda r: -(r["psi"] if math.isfinite(r["psi"]) else -1))
    valid_psi = [r["psi"] for r in psi_rows if math.isfinite(r["psi"])]
    r4 = {
        "n_features": len(psi_rows),
        "psi_summary": {
            "median": float(np.median(valid_psi)) if valid_psi else None,
            "q90": float(np.quantile(valid_psi, 0.90)) if valid_psi else None,
            "max": float(np.max(valid_psi)) if valid_psi else None,
            "n_gt_0.25": int(sum(1 for p in valid_psi if p > 0.25)),
            "n_lt_0.25": int(sum(1 for p in valid_psi if p <= 0.25)),
        },
        "top_15_psi": psi_rows[:15],
        "lowest_10_psi": psi_rows[-10:],
        "stress_probe": {},
    }
    scores = np.zeros(len(y))
    for tr, va in folds:
        scores[va] = common.fit_predict(X_main.iloc[tr], y[tr], X_last.iloc[va])
    d_stress = W.paired(y, scores, oof42, ids_arr)
    r4["stress_probe"]["B3"] = {
        "auc_full_features_oof": r1["B3_oof_auc"],
        "auc_lastmonth_features_probe": evaluation.evaluate(y, scores, ids_arr)["roc_auc"],
        "delta_probe_minus_full": W.compact_delta(d_stress),
    }
    _log(f"B3 last-month stress probe: full {r1['B3_oof_auc']:.4f} -> "
         f"{r4['stress_probe']['B3']['auc_lastmonth_features_probe']:.4f} "
         f"(PSI median {r4['psi_summary']['median']:.3f}, "
         f"{r4['psi_summary']['n_gt_0.25']}/{r4['psi_summary']['n_lt_0.25']+r4['psi_summary']['n_gt_0.25']} > 0.25)")

    # ------------------------------------------------------------------
    # carry over stage A + E4 summaries
    # ------------------------------------------------------------------
    stage_a = json.loads((common.RESULTS_DIR / "validation_stage_a.json").read_text())
    e4 = json.loads((common.RESULTS_DIR / "validation_e4_growth.json").read_text()) \
        if (common.RESULTS_DIR / "validation_e4_growth.json").exists() else None

    r2_r3 = None
    if e4 is not None:
        r2_r3 = {
            "source": "results/validation_e4_growth.json",
            "audit_q1_overlap_summary": e4.get("audit_q1_overlap", {}).get("coverage_summary"),
            "audit_q2_heavy_users": {
                "n_heavy": e4.get("audit_q2_heavy_users", {}).get("n_heavy"),
                "n_pos_in_heavy": e4.get("audit_q2_heavy_users", {}).get("n_pos_in_heavy"),
                "eval_only_drop": e4.get("audit_q2_heavy_users", {}).get("eval_only_drop", {}).get("comparisons"),
                "retrain_drop": e4.get("audit_q2_heavy_users", {}).get("retrain_drop", {}).get("comparisons"),
            },
            "audit_q3_short_window": {
                k: {
                    "B3_auc": v["models"]["B3"]["roc_auc"],
                    "B3_in_sample_auc": v["B3_in_sample_auc"],
                    "B3-B1_delta": v["comparisons"]["B3-B1"]["roc_auc"],
                    "B3-B2b_delta": v["comparisons"]["B3-B2b"]["roc_auc"],
                    "B3-B0_delta": v["comparisons"]["B3-B0"]["roc_auc"],
                } for k, v in e4.get("audit_q3_short_window", {}).get("variants", {}).items()
            },
            "strata": {
                name: {
                    "n": s["n"], "n_pos": s["n_pos"],
                    "B3_auc": s["models"]["B3"]["roc_auc"],
                    "B3-B1_delta": s["comparisons"]["B3-B1"]["roc_auc"],
                    "B3-B2b_delta": s["comparisons"]["B3-B2b"]["roc_auc"],
                } for name, s in e4.get("strata_head_torso_tail", {}).get("strata", {}).items()
            },
        }

    out = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "B",
            "experiment": "E6 robustness supplements for final model B3",
            "metrics_version": evaluation.METRICS_VERSION,
            "seeds": {"model": SEED, "bootstrap": BOOTSTRAP_SEED, "fold": SEED},
            "splits_used": ["train"],
            "oot_reads_stage_b": 0, "test_reads_stage_b": 0,
            "runtime_seconds": None,
        },
        "R1_user_disjoint_train": r1,
        "R2_R3_from_E4": r2_r3,
        "R4_drift_B3": r4,
        "stage_a_reference": {
            "source": "results/validation_stage_a.json",
            "baselines_oof_auc": {m: stage_a["oof_reconfirm"]["models"][m]["oof"]["roc_auc"]
                                  for m in MODELS},
            "baselines_in_sample_auc": {m: stage_a["oof_reconfirm"]["models"][m]["in_sample_auc"]
                                        for m in MODELS},
            "heavy_user_top1_events_n_pos": stage_a["audit_q2_heavy_users"]["top1_events_stats"]["n_pos_in_top"],
            "drift_stress_probe_baselines": {
                m: {
                    "auc_full_features_oof": v["auc_full_features_oof"],
                    "auc_lastmonth_features_probe": v["auc_lastmonth_features_probe"],
                } for m, v in stage_a["drift"]["stress_probe"].items()
            },
            "power_near_identical_mde80": stage_a["power"]["near_identical_seed_perturbation"]["mean_se_delta_auc"],
            "note": "stage A covers baselines R1-R5 in full; this file supplements B3.",
        },
    }
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    common.write_json(common.RESULTS_DIR / "validation_e6_robustness.json", out)
    _log(f"wrote results/validation_e6_robustness.json ({out['meta']['runtime_seconds']}s)")
    return out


def main() -> None:
    run()


if __name__ == "__main__":
    main()
