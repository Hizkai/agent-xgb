"""E4 · Growth validation — B3 vs B0/B1/B2b, real growth loop, audit three questions.

Stage B, train OOF only (never reads test/oot flags).

Sections
--------
1. Formal B3 recompute: B0(22) + W3 seed-taxonomy tag features (270) = 292 cols,
   frozen XGB + stratified 2-fold OOF (seed 42).  Compare B3 with B0/B1/B2b
   (paired ΔAUC / ΔAP / ΔRecall@5%, 95% CI, folds, MDE80, gates G1–G5).
2. Growth loop runs (W3 `loop.run_growth_loop`, explicit retest_mode):
     - real DSH namer, nested  (primary; cached real responses expected → 5 abstain)
     - rule-fallback, nested   (machinery/forced retest only, NOT semantic evidence)
     - rule-fallback, oof      (parallel biased comparator, selection-bias demo)
3. Audit three questions on B3 (Q1 overlap, Q2 top-1% heavy users, Q3 shortened
   feature window first 50%/25%).
4. head / torso / tail host-frequency stratification for B3 vs baselines.

Writes results/validation_e4_growth.json (plus loop artifacts in
results/validation_e4_growth_loop_*/ and results/validation_e4_case_library.jsonl).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation, rsi
from agentxgb import features as F
from agentxgb import loop as L
from agentxgb import miner as M
from agentxgb import scoring as S
from agentxgb import taxonomy as tx
from experiments import common
from experiments import w3common as W

MODELS = ("B0", "B1", "B2b")
PAIRS = (("B3", "B1"), ("B3", "B2b"), ("B3", "B0"))
B_DEFAULT = common.B_DEFAULT


def _log(msg: str) -> None:
    W.log("E4", msg)


def _fold_deltas(y, a, b, ids_arr, folds) -> dict:
    out = {}
    for k, (_, va) in enumerate(folds):
        ma = evaluation.evaluate(y[va], a[va], ids_arr[va])
        mb = evaluation.evaluate(y[va], b[va], ids_arr[va])
        out[f"fold{k}"] = {m: ma[m] - mb[m] for m in
                           ("roc_auc", "average_precision", "recall_at_5pct")}
    return out


def _pair_report(y, scores, ids_arr, folds, a: str, b: str, B: int = B_DEFAULT) -> dict:
    d = W.paired(y, scores[a], scores[b], ids_arr, B=B)
    fd = _fold_deltas(y, scores[a], scores[b], ids_arr, folds)
    return {
        "paired_delta": W.compact_delta(d),
        "fold_deltas": fd,
        "gates": L.check_gates(d, fd),
        "metrics_candidate": W.compact_metrics(evaluation.evaluate(y, scores[a], ids_arr)),
        "metrics_reference": W.compact_metrics(evaluation.evaluate(y, scores[b], ids_arr)),
    }


def _loop_summary(res: dict) -> dict:
    rounds = []
    for rd in res["rounds"]:
        cases = []
        for c in rd["cases"]:
            prop = c.get("proposal") or {}
            ev = c.get("evidence") or {}
            cases.append({
                "case_id": c["case_id"],
                "verdict": c["verdict"],
                "reasons": [r["code"] for r in c["reasons"]],
                "naming": {k: (c["naming"] or {}).get(k) for k in ("status", "source", "duration_s", "task_id")},
                "proposal_op": prop.get("op"),
                "proposal_node_id": (prop.get("node") or {}).get("id") if prop else None,
                "mined_hosts": c["mined"]["hosts"],
                "mined_n_users": c["mined"]["n_users"],
                "mined_gain": c["mined"]["gain"],
                "audit": c.get("audit") or {},
                "retest": (None if not c.get("retest") else {
                    "mode": c["retest"]["mode"], "forced": c["retest"].get("forced"),
                    "delta_auc": c["retest"]["paired_delta"]["delta"]["roc_auc"],
                    "ci_low": c["retest"]["paired_delta"]["ci_low"]["roc_auc"],
                    "ci_high": c["retest"]["paired_delta"]["ci_high"]["roc_auc"],
                    "mde80": c["retest"]["paired_delta"]["mde80"]["roc_auc"],
                    "decision": c["retest"]["decision"],
                    "gates_G1_G5": {g: v["pass"] for g, v in c["retest"]["gates"].items() if g.startswith("G")},
                }),
            })
        rounds.append({
            "round": rd["round"], "retest_mode": rd["retest_mode"], "mine_set": rd["mine_set"],
            "n_shadow": rd["n_shadow"], "n_rejected": rd["n_rejected"], "n_proposed": rd["n_proposed"],
            "selected": rd.get("info", {}).get("selected"),
            "forced_retest": rd.get("info", {}).get("forced_retest"),
            "cases": cases,
        })
    return {
        "config": {k: v for k, v in res["config"].items()
                   if k in ("rounds", "max_candidates", "max_hosts", "max_hit_rate", "min_users",
                            "retest_mode", "force_retest", "use_llm", "namer_fallback",
                            "max_heterogeneity", "split_evaluation", "retest_B")},
        "taxonomy_version": res["taxonomy"]["version"],
        "joint_version": res["joint_version"],
        "main_metrics": res["main"]["oof_metrics"],
        "namer": res["namer"],
        "rounds": rounds,
        "runtime_seconds": res["runtime_seconds"],
        "out_dir": res["out_dir"],
    }


def run_loops(project_root: Path) -> dict:
    out = {}
    case_lib = project_root / "results" / "validation_e4_case_library.jsonl"
    if case_lib.exists():
        case_lib.unlink()
    specs = [
        ("real_namer_nested", dict(use_llm=True, retest_mode="nested", namer_fallback="rule")),
        ("fallback_nested", dict(use_llm=False, retest_mode="nested", namer_fallback="rule")),
        ("fallback_oof", dict(use_llm=False, retest_mode="oof", namer_fallback="rule")),
    ]
    for name, kw in specs:
        out_dir = project_root / "results" / f"validation_e4_growth_loop_{name}"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        _log(f"growth loop run: {name} ({kw}) ...")
        cfg = L.LoopConfig(rounds=1, max_candidates=6, force_retest=True,
                           out_dir=out_dir, case_library=case_lib, **kw)
        res = L.run_growth_loop(cfg)
        out[name] = _loop_summary(res)
        _log(f"  {name}: main_auc={res['main']['oof_metrics']['roc_auc']:.4f} "
             f"shadows={sum(r['n_shadow'] for r in out[name]['rounds'])} "
             f"namer_calls={res['namer']['calls']} cache_hits={res['namer']['cache_hits']} "
             f"runtime={res['runtime_seconds']}s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="E4 growth validation (train only)")
    ap.add_argument("--skip-loops", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    project_root = common.PROJECT_ROOT
    ids, y = common.load_train_labels()
    ids_arr = np.asarray(ids)
    folds = common.make_folds(y)
    n = len(ids)

    # ------------------------------------------------------------------
    # 1) B3 formal recompute + baseline OOF scores
    # ------------------------------------------------------------------
    _log("building B3 features (B0 + seed taxonomy) ...")
    tax = W.train_taxonomy()
    base = W.load_base("train")
    X_main, X_tag, X_b0, units = W.b3_train_features(tax=tax, base=base, ids=ids)
    inc = M.user_host_incidence(base)
    active_tags = tax.feature_tags()
    _log(f"B3 columns={X_main.shape[1]} (B0 {X_b0.shape[1]} + tag {X_tag.shape[1]}), "
         f"featured tags={len(active_tags)}")

    _log("OOF: B3 + baselines ...")
    feats_full = common.load_features("full")
    scores = {}
    scores["B3"] = L.oof_predict(X_main, y, folds)
    for m in MODELS:
        scores[m] = common.oof_predict(feats_full[m].reindex(ids), y, folds)

    model_metrics = {m: W.compact_metrics(evaluation.evaluate(y, scores[m], ids_arr))
                     for m in ("B3",) + MODELS}
    # per-fold AUC for B3
    b3_folds = {}
    for k, (_, va) in enumerate(folds):
        b3_folds[f"fold{k}"] = {
            "n": int(va.size), "n_pos": int(y[va].sum()),
            "roc_auc": evaluation.evaluate(y[va], scores["B3"][va], ids_arr[va])["roc_auc"],
            "average_precision": evaluation.evaluate(y[va], scores["B3"][va], ids_arr[va])["average_precision"],
        }
    _log("B3 OOF AUC={:.4f} AP={:.4f} R@5%={:.3f}".format(
        model_metrics["B3"]["roc_auc"], model_metrics["B3"]["average_precision"],
        model_metrics["B3"]["recall_at_5pct"]))

    comparisons = {}
    for a, b in PAIRS:
        _log(f"paired comparison {a} - {b} ...")
        comparisons[f"{a}-{b}"] = _pair_report(y, scores, ids_arr, folds, a, b)
        pd_ = comparisons[f"{a}-{b}"]["paired_delta"]["roc_auc"]
        gates_str = ", ".join(
            f"{g}:{v['pass']}" for g, v in comparisons[f"{a}-{b}"]["gates"].items()
            if g.startswith("G"))
        _log(f"  ΔAUC={pd_['delta']:+.4f} [{pd_['ci_low']:+.4f},{pd_['ci_high']:+.4f}] "
             f"SE={pd_['se']:.4f} MDE80={pd_['mde80']:.4f} gates={{ {gates_str} }}")

    # baseline cross-check vs baseline.json
    base_path = common.RESULTS_DIR / "baseline.json"
    xcheck = {}
    if base_path.exists():
        bj = json.loads(base_path.read_text())
        for m in MODELS:
            ref = bj["splits"]["train_oof"]["models"][m]["roc_auc"]
            xcheck[m] = {"baseline_json": ref, "recomputed": model_metrics[m]["roc_auc"],
                         "abs_diff": abs(ref - model_metrics[m]["roc_auc"])}

    # ------------------------------------------------------------------
    # 2) growth loop runs
    # ------------------------------------------------------------------
    loops = {} if args.skip_loops else run_loops(project_root)

    # ------------------------------------------------------------------
    # 3) Audit three questions on B3
    # ------------------------------------------------------------------
    _log("audit Q1 overlap (B3 seed tags) ...")
    hits_active = tax.hit_users(base, tags=active_tags, sample_ids=ids, units=units)
    cov = hits_active.mean().sort_values(ascending=False)
    tag_overlap = {}
    # pairwise overlap on active tags (Jaccard) — report distribution + B1-equivalent checks
    tag_ids = active_tags
    jaccards = []
    for i, t1 in enumerate(tag_ids):
        for t2 in tag_ids[i + 1:]:
            a = hits_active[t1].to_numpy(bool)
            b = hits_active[t2].to_numpy(bool)
            inter = int((a & b).sum())
            union = int((a | b).sum())
            j = inter / union if union else 0.0
            jaccards.append(j)
    b1_frame = feats_full["B1"].reindex(ids)
    b1_equiv_overlap = {}
    for cat, tag_id in tx.B1_EQUIVALENT_TAGS.items():
        mask_b1 = b1_frame[f"{cat}_hit"].to_numpy() > 0
        mask_tag = hits_active[tag_id].to_numpy(bool) if tag_id in hits_active.columns else None
        if mask_tag is not None:
            b1_equiv_overlap[cat] = rsi.overlap_stats(mask_b1, mask_tag)
    q1 = {
        "coverage_summary": {
            "n_tags": len(active_tags),
            "n_tags_cov_gt_0.95": int((cov > 0.95).sum()),
            "n_tags_cov_lt_0.5": int((cov < 0.005).sum()),
            "min_coverage": float(cov.min()), "max_coverage": float(cov.max()),
            "median_coverage": float(cov.median()),
        },
        "tag_pair_jaccard": {
            "n_pairs": len(jaccards),
            "median": float(np.median(jaccards)) if jaccards else None,
            "max": float(np.max(jaccards)) if jaccards else None,
            "n_pairs_gt_0.7": int(sum(j > 0.7 for j in jaccards)),
        },
        "b1_equivalent_tag_vs_b1_rule_overlap": b1_equiv_overlap,
        "top_tags_by_coverage": {k: float(v) for k, v in cov.head(5).items()},
        "bottom_tags_by_coverage": {k: float(v) for k, v in cov.tail(5).items()},
    }

    _log("audit Q2 heavy users (B3) ...")
    b0 = feats_full["B0"].reindex(ids)
    n_events = b0["n_events"].to_numpy(float)
    k_top = max(1, int(math.ceil(0.01 * n)))
    order = evaluation.top_k_indices(n_events, ids_arr, k_top)
    heavy_mask = np.zeros(n, dtype=bool)
    heavy_mask[order] = True
    keep = ~heavy_mask
    q2 = {
        "definition": "top 1% by train n_events (20 of 2000 users); eval-only and retrain+eval drop",
        "n_heavy": int(heavy_mask.sum()),
        "n_pos_in_heavy": int(y[heavy_mask].sum()),
        "share_of_total_events": float(n_events[heavy_mask].sum() / n_events.sum()),
        "eval_only_drop": {},
        "retrain_drop": {},
    }
    keep_idx = np.where(keep)[0]
    y_k, ids_k = y[keep_idx], ids_arr[keep_idx]
    q2["eval_only_drop"]["n"] = int(len(y_k))
    q2["eval_only_drop"]["n_pos"] = int(y_k.sum())
    q2["eval_only_drop"]["models"] = {
        m: W.compact_metrics(evaluation.evaluate(y_k, scores[m][keep_idx], ids_k))
        for m in ("B3",) + MODELS
    }
    q2["eval_only_drop"]["comparisons"] = {}
    for a, b in (("B3", "B1"), ("B3", "B2b")):
        q2["eval_only_drop"]["comparisons"][f"{a}-{b}"] = W.compact_delta(
            W.paired(y_k, scores[a][keep_idx], scores[b][keep_idx], ids_k))
    folds_k = common.make_folds(y_k)
    oof_k = {}
    for m in ("B3",) + MODELS:
        Xm = (X_main if m == "B3" else feats_full[m].reindex(ids)).iloc[keep_idx]
        oof_k[m] = L.oof_predict(Xm, y_k, folds_k)
    q2["retrain_drop"] = {
        "n": int(len(y_k)), "n_pos": int(y_k.sum()),
        "models": {m: W.compact_metrics(evaluation.evaluate(y_k, oof_k[m], ids_k))
                   for m in ("B3",) + MODELS},
        "B3_in_sample_auc": evaluation.evaluate(
            y_k, common.fit_predict(X_main.iloc[keep_idx], y_k, X_main.iloc[keep_idx]), ids_k)["roc_auc"],
        "comparisons": {
            f"{a}-{b}": W.compact_delta(W.paired(y_k, oof_k[a], oof_k[b], ids_k))
            for a, b in (("B3", "B1"), ("B3", "B2b"))
        },
    }

    _log("audit Q3 shortened feature window (B3) ...")
    q3 = {"variants": {}}
    for variant in ("half", "quarter"):
        _log(f"  building B3 features on {variant} window ...")
        Xv, Xtagv, Xb0v, base_v, units_v = W.b3_variant_features(variant, tax=tax, ids=ids)
        oof_b3_v = L.oof_predict(Xv, y, folds)
        b3_auc_v = evaluation.evaluate(y, oof_b3_v, ids_arr)["roc_auc"]
        b3_ins_v = evaluation.evaluate(y, common.fit_predict(Xv, y, Xv), ids_arr)["roc_auc"]
        base_scores = {}
        feats_v = common.load_features(variant)
        for m in MODELS:
            base_scores[m] = common.oof_predict(feats_v[m].reindex(ids), y, folds)
        comps = {}
        for a, b in (("B3", "B1"), ("B3", "B2b"), ("B3", "B0")):
            sa = oof_b3_v if a == "B3" else base_scores[a]
            sb = oof_b3_v if b == "B3" else base_scores[b]
            comps[f"{a}-{b}"] = W.compact_delta(W.paired(y, sa, sb, ids_arr))
        q3["variants"][variant] = {
            "n_events": int(Xb0v["n_events"].sum()),
            "n_users_zero_events": int((Xb0v["n_events"] == 0).sum()),
            "models": {
                "B3": W.compact_metrics(evaluation.evaluate(y, oof_b3_v, ids_arr)),
                **{m: W.compact_metrics(evaluation.evaluate(y, base_scores[m], ids_arr))
                   for m in MODELS},
            },
            "B3_in_sample_auc": b3_ins_v,
            "comparisons": comps,
        }
        _log(f"  {variant}: B3 OOF={b3_auc_v:.4f} (in-sample {b3_ins_v:.4f}) "
             f"B3-B1 Δ={comps['B3-B1']['roc_auc']['delta']:+.4f} "
             f"B3-B2b Δ={comps['B3-B2b']['roc_auc']['delta']:+.4f}")

    # ------------------------------------------------------------------
    # 4) head / torso / tail strata
    # ------------------------------------------------------------------
    _log("head/torso/tail strata ...")
    hc = common.host_user_counts_train()
    hr = (
        hc.group_by("host")
        .agg(pl.len().alias("n_users"), pl.col("n_events").sum().alias("n_events"))
        .sort(["n_users", "n_events", "host"], descending=[True, True, False])
        .with_row_index("rank")
        .with_columns((pl.col("rank") + 1).cast(pl.Int64).alias("rank"))
        .to_dicts()
    )
    tier_map = {r["host"]: ("head" if r["rank"] <= 20 else
                            "torso" if r["rank"] <= 100 else "tail") for r in hr}
    tier_counts = {}
    for r in hr:
        tier_counts[tier_map[r["host"]]] = tier_counts.get(tier_map[r["host"]], 0) + 1
    hc_pd = hc.select(["sample_id", "host", "n_events"]).to_pandas()
    hc_pd["tier"] = hc_pd["host"].map(tier_map).fillna("tail")
    piv = hc_pd.groupby(["sample_id", "tier"])["n_events"].sum().unstack(fill_value=0)
    for t in ("head", "torso", "tail"):
        if t not in piv.columns:
            piv[t] = 0.0
    piv = piv.reindex(ids).fillna(0.0)
    total = piv[["head", "torso", "tail"]].sum(axis=1).replace(0, np.nan)
    tail_share = (piv["tail"] / total).fillna(0.0).to_numpy()
    q1t, q2t = np.quantile(tail_share, [1 / 3, 2 / 3])
    strata = {
        "low_tail_share": tail_share <= q1t,
        "mid_tail_share": (tail_share > q1t) & (tail_share <= q2t),
        "high_tail_share": tail_share > q2t,
    }
    strata_out = {"host_tier_counts": tier_counts,
                  "tail_share_quantiles": {"q1": float(q1t), "q2": float(q2t)},
                  "strata": {}}
    for name, mask in strata.items():
        entry = {"n": int(mask.sum()), "n_pos": int(y[mask].sum()),
                 "models": {m: W.compact_metrics(evaluation.evaluate(y[mask], scores[m][mask], ids_arr[mask]))
                            for m in ("B3",) + MODELS},
                 "comparisons": {}}
        for a, b in (("B3", "B1"), ("B3", "B2b")):
            try:
                entry["comparisons"][f"{a}-{b}"] = W.compact_delta(
                    W.paired(y[mask], scores[a][mask], scores[b][mask], ids_arr[mask]))
            except Exception as exc:  # degenerate stratum
                entry["comparisons"][f"{a}-{b}"] = {"error": str(exc)}
        strata_out["strata"][name] = entry
        _log(f"  stratum {name}: n={entry['n']} pos={entry['n_pos']} "
             f"B3={entry['models']['B3']['roc_auc']:.4f} "
             f"B3-B1 Δ={entry['comparisons']['B3-B1']['roc_auc']['delta']:+.4f}")

    # ------------------------------------------------------------------
    # write results
    # ------------------------------------------------------------------
    out = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "B",
            "experiment": "E4 growth validation (B3 vs baselines, loop, audit, strata)",
            "metrics_version": evaluation.METRICS_VERSION,
            "seeds": {"model": SEED, "bootstrap": BOOTSTRAP_SEED, "fold": SEED},
            "splits_used": ["train"],
            "oot_reads_stage_b": 0, "test_reads_stage_b": 0,
            "n": n, "n_pos": int(y.sum()),
            "B3": "B0 structural (22) + seed taxonomy tag features (270) = 292 cols; frozen XGB 2-fold OOF",
            "bootstrap_B": B_DEFAULT,
            "runtime_seconds": None,
        },
        "B3": {
            "columns": int(X_main.shape[1]),
            "n_b0": int(X_b0.shape[1]),
            "n_tag": int(X_tag.shape[1]),
            "featured_tags": active_tags,
            "oof_metrics": model_metrics["B3"],
            "per_fold": b3_folds,
            "smoke_reference_oof_auc": 0.5500188630120245,
        },
        "models": model_metrics,
        "baseline_crosscheck": xcheck,
        "comparisons": comparisons,
        "growth_loops": loops,
        "audit_q1_overlap": q1,
        "audit_q2_heavy_users": q2,
        "audit_q3_short_window": q3,
        "strata_head_torso_tail": strata_out,
    }
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    common.write_json(common.RESULTS_DIR / "validation_e4_growth.json", out)
    _log(f"wrote results/validation_e4_growth.json ({out['meta']['runtime_seconds']}s)")

    # console summary
    _log("== summary ==")
    for m in ("B3",) + MODELS:
        _log(f"  {m}: OOF AUC {model_metrics[m]['roc_auc']:.4f} AP {model_metrics[m]['average_precision']:.4f} "
             f"R@5% {model_metrics[m]['recall_at_5pct']:.3f}")
    for pair, r in comparisons.items():
        d = r["paired_delta"]["roc_auc"]
        _log(f"  {pair}: ΔAUC {d['delta']:+.4f} [{d['ci_low']:+.4f},{d['ci_high']:+.4f}] "
             f"MDE80 {d['mde80']:.4f} auto_pass={r['gates']['all_pass_G1_G5']}")


if __name__ == "__main__":
    main()
