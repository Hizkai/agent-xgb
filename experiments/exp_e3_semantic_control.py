"""E3 · Semantic split / derive vs same-cardinality non-semantic controls.

Pre-registered protocol: docs/validation_plan.md §3.3.
Train OOF only; never reads test/oot flags.

Main = B3 (B0 + W3 seed-taxonomy tag features; 292 columns, frozen XGB, 2-fold OOF).

Candidate groups:
  1. **fixed seed semantic split** (unbiased): topic.cloud_storage →
     {cloud_drive, file_sharing, doc_sharing}; G_split computed on the residual
     with the parent's feature group removed (W3 residual protocol); controls:
     G_ctl = host-frequency quantile blocks inside the parent's hosts (same
     cardinality), G_rand = 200 random host partitions; user-level paired
     bootstrap B=2000, seed=20261220.
  2. **heterogeneity split candidates** (W3 miner; selection-biased, from the
     same residual): parent tag's hosts split by sign of Σg; children = [cand,
     parent minus cand]; residual of B3 with the parent's feature group removed;
     controls pool = parent hosts.
  3. **narrow miner derive candidates** (W3 miner; selection-biased): host sets
     from beam search with max_hit_rate/top_n caps; G_tag + controls over all
     hosts (m=1).

Gate (pre-registered): ΔG = G_sem − max(G_ctl, G_rand), user-level bootstrap
95% CI lower bound > 0.  W3's stricter `ci_low_gate = min(percentile lower,
normal-approx lower) > 0` is reported alongside (gain ½G²/(H+λ) is convex in
G, so the percentile interval is shifted up).  Placebo (×200; K·T corrected)
is reported as the cheap noise-floor pre-screen.

Writes results/gates_semantic_control.json.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation, rsi
from agentxgb import loop as L
from agentxgb import miner as M
from agentxgb import scoring as S
from agentxgb import taxonomy as tx
from experiments import common
from experiments import w3common as W

LAM = 1.0
N_BOOT = 2000
N_REPS = 200
N_PERM = 200
ALPHA = 0.05
MINED_SETTINGS = ((0.20, 8), (0.10, 4))


def _log(msg: str) -> None:
    W.log("E3", msg)


def _compact_controls(c: dict) -> dict:
    keys = ("gain", "G_ctl", "G_rand", "G_rand_q95", "G_rand_max", "p_rand", "delta",
            "ci_low", "ci_high", "se", "normal_ci_low", "normal_ci_high", "ci_low_gate",
            "n_boot", "n_reps", "seed", "alpha", "m", "lam", "gamma", "pool_size",
            "cardinality", "ctl_hosts")
    return {k: c.get(k) for k in keys}


def run() -> dict:
    t0 = time.time()
    ids, y = common.load_train_labels()
    ids_arr = np.asarray(ids)
    folds = common.make_folds(y)

    _log("building B3 features (B0 + seed taxonomy) on train ...")
    tax = W.train_taxonomy()
    base = W.load_base("train")
    X_main, X_tag, X_b0, units = W.b3_train_features(tax=tax, base=base, ids=ids)
    inc = M.user_host_incidence(base)
    if inc.users != ids:
        raise AssertionError("incidence users misaligned")
    parent_cols = {t: list(cols) for t, cols in X_tag.attrs["tag_columns"].items()}

    _log("main B3 OOF ...")
    oof_main = L.oof_predict(X_main, y, folds)
    metrics_main = evaluation.evaluate(y, oof_main, ids_arr)
    g, h = S.residuals(y, oof_main)
    _log(f"B3 main OOF AUC={metrics_main['roc_auc']:.4f} cols={X_main.shape[1]}")

    active_tags = tax.feature_tags()
    hits_active = tax.hit_users(base, tags=active_tags, sample_ids=ids, units=units)

    candidates: list[dict] = []

    # ------------------------------------------------------------------
    # 1) fixed seed semantic split: topic.cloud_storage → 3 children
    # ------------------------------------------------------------------
    parent_id = "topic.cloud_storage"
    kid_ids = tax.children(parent_id)
    parent_hits = hits_active[parent_id].to_numpy(dtype=bool)
    kid_hits = tax.hit_users(base, tags=kid_ids, sample_ids=ids, units=units)
    children = [kid_hits[k].to_numpy(dtype=bool) for k in kid_ids]
    cols = parent_cols[parent_id]
    X_wo = X_main.drop(columns=cols)
    oof_wo = L.oof_predict(X_wo, y, folds)
    g2, h2 = S.residuals(y, oof_wo)
    sg = S.split_gain(parent_hits, children, g2, h2, lam=LAM)
    sp = S.placebo_split_gain(parent_hits, children, g2, h2, lam=LAM, n_perm=N_PERM,
                              seed=BOOTSTRAP_SEED, alpha=ALPHA, n_tests=16)
    sc = S.same_cardinality_controls(None, g2, h2, inc.matrix, inc.hosts,
                                     pool_hosts=tax.get(parent_id).host_dict,
                                     children_hits=children, lam=LAM, gamma=0.0,
                                     n_reps=N_REPS, n_boot=N_BOOT, seed=BOOTSTRAP_SEED, alpha=ALPHA)
    threshold = max(sp["null_q_corr"], 0.0)
    cand = {
        "candidate_id": f"split:{parent_id}",
        "group": "fixed_seed_split",
        "kind": "split",
        "selection_biased": False,
        "parent": parent_id,
        "children": kid_ids,
        "n_parent_hits": int(parent_hits.sum()),
        "child_n_hits": [int(c.sum()) for c in children],
        "child_coverages": [float(c.mean()) for c in children],
        "removed_parent_columns": cols,
        "oof_auc_main": metrics_main["roc_auc"],
        "oof_auc_without_parent": evaluation.evaluate(y, oof_wo, ids_arr)["roc_auc"],
        "G_sem": float(sg["gain"]),
        "G_split_detail": {k: sg[k] for k in ("gain", "children_score", "parent_score", "m",
                                              "n_leaves_added", "coverage", "lam", "gamma")},
        "placebo": {k: sp[k] for k in ("gain", "null_mean", "null_std", "null_q95",
                                        "null_q_corr", "p_value", "n_perm", "seed", "alpha", "n_tests")},
        "controls": _compact_controls(sc),
        "threshold": threshold,
        "pass_placebo": bool(sg["gain"] > sp["null_q_corr"]),
        "pass_preregistered": bool(sc["ci_low"] > 0),
        "pass_strict_gate": bool(sc["ci_low_gate"] > 0),
    }
    candidates.append(cand)
    _log(f"fixed split {parent_id}: G_sem={sg['gain']:.3f} G_ctl={sc['G_ctl']:.3f} "
         f"G_rand={sc['G_rand']:.3f} delta={sc['delta']:.3f} CI=[{sc['ci_low']:.3f},{sc['ci_high']:.3f}] "
         f"gate={sc['ci_low_gate']:.3f} placebo_p={sp['p_value']:.3f}")

    # ------------------------------------------------------------------
    # 2) heterogeneity split candidates (W3 miner on B3 residuals)
    # ------------------------------------------------------------------
    _log("heterogeneity split candidates ...")
    tag_hosts = {t: tax.get(t).host_dict for t in active_tags
                 if len(tax.get(t).host_dict) >= 4}
    het = M.heterogeneity_candidates(inc, g, h, tag_hosts, lam=LAM, gamma=0.0,
                                     beta=1.0, min_users=10, min_set_size=2, max_per_tag=1)
    _log(f"heterogeneity candidates: {len(het)}")
    residual_cache: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for i, c in enumerate(het):
        parent = c.parent
        if parent not in residual_cache:
            pcols = parent_cols.get(parent, [])
            X_p = X_main.drop(columns=pcols) if pcols else X_main
            oof_p = L.oof_predict(X_p, y, folds)
            gp, hp = S.residuals(y, oof_p)
            residual_cache[parent] = (gp, hp, evaluation.evaluate(y, oof_p, ids_arr)["roc_auc"])
        gp, hp, auc_wo = residual_cache[parent]
        cand_hits = inc.hits_for(c.hosts)
        p_hits = hits_active[parent].to_numpy(dtype=bool)
        kids = [cand_hits, p_hits & ~cand_hits]
        sg2 = S.split_gain(p_hits, kids, gp, hp, lam=LAM)
        sp2 = S.placebo_split_gain(p_hits, kids, gp, hp, lam=LAM, n_perm=N_PERM,
                                   seed=BOOTSTRAP_SEED, alpha=ALPHA, n_tests=16)
        sc2 = S.same_cardinality_controls(None, gp, hp, inc.matrix, inc.hosts,
                                          pool_hosts=tax.get(parent).host_dict,
                                          children_hits=kids, lam=LAM, gamma=0.0,
                                          n_reps=N_REPS, n_boot=N_BOOT, seed=BOOTSTRAP_SEED, alpha=ALPHA)
        thr = max(sp2["null_q_corr"], 0.0)
        candidates.append({
            "candidate_id": f"het:{parent}:{i}",
            "group": "heterogeneity_split",
            "kind": "split",
            "selection_biased": True,
            "parent": parent,
            "hosts": list(c.hosts),
            "n_hits_candidate": int(cand_hits.sum()),
            "coverage_candidate": float(cand_hits.mean()),
            "removed_parent_columns": parent_cols.get(parent, []),
            "oof_auc_without_parent": auc_wo,
            "G_sem": float(sg2["gain"]),
            "G_split_detail": {k: sg2[k] for k in ("gain", "children_score", "parent_score", "m",
                                                   "n_leaves_added", "coverage", "lam", "gamma")},
            "placebo": {k: sp2[k] for k in ("gain", "null_mean", "null_std", "null_q95",
                                             "null_q_corr", "p_value", "n_perm", "seed", "alpha", "n_tests")},
            "controls": _compact_controls(sc2),
            "threshold": thr,
            "pass_placebo": bool(sg2["gain"] > sp2["null_q_corr"]),
            "pass_preregistered": bool(sc2["ci_low"] > 0),
            "pass_strict_gate": bool(sc2["ci_low_gate"] > 0),
        })
        _log(f"  het {i} parent={parent}: G_sem={sg2['gain']:.3f} delta={sc2['delta']:.3f} "
             f"CI=[{sc2['ci_low']:.3f},{sc2['ci_high']:.3f}] gate={sc2['ci_low_gate']:.3f}")

    # ------------------------------------------------------------------
    # 3) narrow miner derive candidates (m=1) on B3 residuals
    # ------------------------------------------------------------------
    _log("narrow miner derive candidates on B3 residuals ...")
    derive_specs: list[tuple[float, M.MinedCandidate]] = []
    seen: set[tuple] = set()
    for mhr, top_n in MINED_SETTINGS:
        res = M.mine_candidates(inc, g, h, lam=LAM, gamma=0.0, beta=1.0, beam_width=30,
                                max_hosts=6, max_pool=150, min_users=10, min_child_weight=1.0,
                                top_n=top_n, max_jaccard=0.6, per_size=2, min_set_size=2,
                                max_hit_rate=mhr, tag_hosts={}, max_heterogeneity=0)
        for c in res["candidates"]:
            key = tuple(sorted(c.hosts))
            if key in seen:
                continue
            seen.add(key)
            derive_specs.append((mhr, c))
    _log(f"derive candidates: {len(derive_specs)}")
    for i, (mhr, c) in enumerate(derive_specs):
        hits = inc.hits_for(c.hosts)
        stump = S.residual_gain_for_hits(hits, g, h, lam=LAM, gamma=0.0)
        pl_res = S.placebo_gain(hits, g, h, lam=LAM, gamma=0.0, n_perm=N_PERM,
                                seed=BOOTSTRAP_SEED, alpha=ALPHA, n_tests=16)
        sc3 = S.same_cardinality_controls(hits, g, h, inc.matrix, inc.hosts, lam=LAM,
                                          gamma=0.0, n_reps=N_REPS, n_boot=N_BOOT,
                                          seed=BOOTSTRAP_SEED, alpha=ALPHA)
        thr = max(pl_res["null_q_corr"], 0.0)
        candidates.append({
            "candidate_id": f"derive:{i}",
            "group": "mined_narrow_derive",
            "kind": "derive",
            "selection_biased": True,
            "hosts": list(c.hosts),
            "max_hit_rate_cap": mhr,
            "n_hits": int(hits.sum()),
            "coverage": float(hits.mean()),
            "G_sem": float(stump["score"]),
            "G_detail": stump,
            "placebo": {k: pl_res[k] for k in ("gain", "null_mean", "null_std", "null_q95",
                                                "null_q_corr", "p_value", "n_perm", "seed", "alpha", "n_tests")},
            "controls": _compact_controls(sc3),
            "threshold": thr,
            "pass_placebo": bool(stump["gain"] > pl_res["null_q_corr"]),
            "pass_preregistered": bool(sc3["ci_low"] > 0),
            "pass_strict_gate": bool(sc3["ci_low_gate"] > 0),
        })
        _log(f"  derive {i} n={int(hits.sum())} G={stump['score']:.3f} delta={sc3['delta']:.3f} "
             f"CI=[{sc3['ci_low']:.3f},{sc3['ci_high']:.3f}] gate={sc3['ci_low_gate']:.3f}")

    # ------------------------------------------------------------------
    # aggregate verdicts
    # ------------------------------------------------------------------
    def _group_summary(group: str) -> dict:
        rows = [c for c in candidates if c["group"] == group]
        n = len(rows)
        return {
            "group": group,
            "n": n,
            "selection_biased": bool(rows[0]["selection_biased"]) if rows else None,
            "n_pass_placebo": sum(1 for c in rows if c["pass_placebo"]),
            "n_pass_preregistered_ci_low_gt0": sum(1 for c in rows if c["pass_preregistered"]),
            "n_pass_strict_gate": sum(1 for c in rows if c["pass_strict_gate"]),
            "n_delta_positive": sum(1 for c in rows if c["controls"]["delta"] > 0),
            "delta_summary": {
                "mean": float(np.mean([c["controls"]["delta"] for c in rows])) if rows else None,
                "min": float(np.min([c["controls"]["delta"] for c in rows])) if rows else None,
                "max": float(np.max([c["controls"]["delta"] for c in rows])) if rows else None,
            },
            "ci_low_gate_summary": {
                "max": float(np.max([c["controls"]["ci_low_gate"] for c in rows])) if rows else None,
                "n_positive": sum(1 for c in rows if c["controls"]["ci_low_gate"] > 0),
            },
        }

    summaries = {g: _group_summary(g) for g in
                 ("fixed_seed_split", "heterogeneity_split", "mined_narrow_derive")}
    fixed_rows = [c for c in candidates if c["group"] == "fixed_seed_split"]
    passed_fixed = any(c["pass_preregistered"] for c in fixed_rows)
    passed_strict_any = any(c["pass_strict_gate"] for c in candidates)
    verdict = {
        "hypothesis": "semantic split gain exceeds same-cardinality non-semantic controls",
        "criterion_preregistered": "ΔG = G_sem − max(G_ctl, G_rand); user-level bootstrap 95% CI lower > 0",
        "criterion_strict_w3": "ci_low_gate = min(percentile lower, normal-approx lower) > 0",
        "n_candidates": len(candidates),
        "passed_preregistered_any": any(c["pass_preregistered"] for c in candidates),
        "passed_strict_gate_any": passed_strict_any,
        "fixed_unbiased_split_passed": bool(passed_fixed),
        "supported": bool(passed_fixed),
        "meaning_success": "semantic split beats same-cardinality non-semantic controls",
        "meaning_failure": ("semantic usefulness not shown beyond finer splitting; only engineering value "
                            "(effort / explainability) remains"),
        "caveat": ("heterogeneity and mined candidates are selected on the SAME residual (selection bias); "
                   "their percentile CI_low can be positive simply because the candidate maximised the gain. "
                   "The unbiased fixed seed split is the clean test; strict gate uses both CI forms."),
    }

    out = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "B",
            "experiment": "E3 semantic split vs same-cardinality controls",
            "metrics_version": evaluation.METRICS_VERSION,
            "seeds": {"model": SEED, "bootstrap": BOOTSTRAP_SEED, "fold": SEED},
            "splits_used": ["train"],
            "oot_reads_stage_b": 0, "test_reads_stage_b": 0,
            "n": len(ids), "n_pos": int(y.sum()),
            "main": "B3 (B0 + seed taxonomy tag features)",
            "main_oof_auc": float(metrics_main["roc_auc"]),
            "main_columns": int(X_main.shape[1]),
            "lam": LAM, "n_boot": N_BOOT, "n_reps": N_REPS, "n_perm": N_PERM, "alpha": ALPHA,
            "placebo_n_tests": 16,
            "runtime_seconds": None,
        },
        "summaries": summaries,
        "verdict": verdict,
        "candidates": candidates,
    }
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    common.write_json(common.RESULTS_DIR / "gates_semantic_control.json", out)
    _log(f"wrote results/gates_semantic_control.json ({out['meta']['runtime_seconds']}s)")
    for g, s in summaries.items():
        _log(f"summary {g}: n={s['n']} pass_placebo={s['n_pass_placebo']} "
             f"pass_ci_low>0={s['n_pass_preregistered_ci_low_gt0']} pass_strict={s['n_pass_strict_gate']} "
             f"delta_mean={s['delta_summary']['mean']}")
    _log(f"verdict: supported={verdict['supported']} "
         f"(fixed_unbiased_split_passed={verdict['fixed_unbiased_split_passed']}, "
         f"strict_any={verdict['passed_strict_gate_any']})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="E3 semantic vs same-cardinality controls (train only)")
    ap.parse_args()
    run()


if __name__ == "__main__":
    main()
