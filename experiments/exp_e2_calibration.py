"""E2 · Calibration gate (formal, stage B) — Spearman(G, retrain ΔAUC).

Pre-registered protocol: docs/validation_plan.md §3.2 (thresholds unchanged).
Train OOF only; never reads test/oot flags.

main = B1 (B0 + 5 seed rule categories; pre-registered growth starting point).

Candidate pool (30–50, deterministic, built from W3 core):
  * mined narrow candidates (W3 `miner.mine_candidates` with max_hit_rate /
    top_n caps; mined separately on each train half → **nested primary**:
    mine on half A with inner-OOF residuals, fit on A, score untouched half B);
    settings per half: (max_hit_rate, top_n) = (0.20, 8), (0.15, 4), (0.10, 4).
  * fixed semantic seed-taxonomy tag candidates: active seed leaves not already
    in main (not B1-equivalent) with coverage ≤ 0.95 (non-degenerate);
  * fixed semantic split: topic.cloud_storage → cloud_drive / file_sharing /
    doc_sharing (W3 seed children); G_split on residual with parent's B1
    feature group removed; retrain = B1 minus parent cols + children features.
  * DSH namer probe on top-5 unique mined candidates (real call, cached;
    abstain rate recorded; abstained candidates are dropped per method §5.5).

Two parallel readings:
  * **primary = nested** (unbiased): mined candidates: G_tag on the mine half's
    inner-OOF residual, ΔAUC on the untouched eval half; fixed candidates:
    G averaged over both half inner-OOF residuals (no label-based selection),
    ΔAUC from the standard 2-fold OOF paired comparison (each user scored by a
    model fit on the other half; unbiased).
  * **oof parallel** (selection-biased for mined candidates): G_tag on the
    full-train B1 OOF residual, ΔAUC from full-train 2-fold OOF (the same
    candidates were mined on half A which is inside the full train set).

Criterion (docs/validation_plan.md §3.2): Spearman rho > 0 and one-sided
permutation p < 0.05 (n_perm=10000, seed=20261220); bootstrap CI over
candidates (n_boot=2000).

Writes results/gates_calibration.json.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation, rsi
from agentxgb import features as F
from agentxgb import loop as L
from agentxgb import miner as M
from agentxgb import scoring as S
from agentxgb import taxonomy as tx
from experiments import common
from experiments import w3common as W

LAM = 1.0
MINED_SETTINGS = ((0.20, 8), (0.15, 4), (0.10, 4))
FIXED_COVERAGE_MAX = 0.95
NAMER_PROBE_N = 5


def _log(msg: str) -> None:
    W.log("E2", msg)


def run(skip_namer: bool = False) -> dict:
    t0 = time.time()
    ids, y = common.load_train_labels()
    ids_arr = np.asarray(ids)
    folds = common.make_folds(y)
    n = len(ids)

    _log("loading cached B1 features + frozen OOF (main = B1)")
    feats_full = common.load_features("full")
    if feats_full is None:
        raise SystemExit("missing .cache/w4 features; run experiments.exp_robustness --build-only")
    b1 = feats_full["B1"].reindex(ids)
    main_oof = common.oof_predict(b1, y, folds)
    main_metrics = evaluation.evaluate(y, main_oof, ids_arr)
    g_full, h_full = S.residuals(y, main_oof)
    _log(f"main B1 OOF AUC={main_metrics['roc_auc']:.4f} n={n} n_pos={int(y.sum())}")

    # ------------------------------------------------------------------
    # W3 train-only context
    # ------------------------------------------------------------------
    _log("events → sessionised base + unit table + incidence + seed taxonomy")
    base = W.load_base("train")
    units = tx.unit_table(base)
    inc = M.user_host_incidence(base)
    if inc.users != ids:
        raise AssertionError("incidence users misaligned with label ids")
    tax = W.train_taxonomy()
    active_tags = tax.feature_tags()

    # ------------------------------------------------------------------
    # train halves: inner-OOF residuals on each half (for nested protocol)
    # ------------------------------------------------------------------
    _log("inner 2-fold OOF on each half (main B1)")
    half_info: dict[int, dict] = {}
    for k, (tr, va) in enumerate(folds):
        H = va  # the half used to mine / fit; E = tr is its complement (untouched)
        E = tr
        if set(H.tolist()) & set(E.tolist()) or (len(H) + len(E) != n):
            raise AssertionError("folds are not a partition")
        oof_H = L.oof_predict(b1.iloc[H], y[H])
        g_H, h_H = S.residuals(y[H], oof_H)
        half_info[k] = {
            "H": H, "E": E,
            "ids_H": [ids[i] for i in H], "ids_E": [ids[i] for i in E],
            "n_pos_H": int(y[H].sum()), "n_pos_E": int(y[E].sum()),
            "inner_oof_auc": evaluation.evaluate(y[H], oof_H, ids_arr[H])["roc_auc"],
            "g_H": g_H, "h_H": h_H,
            # main model fitted on H, scored on the untouched half E (frozen params)
            "p_main_E": common.fit_predict(b1.iloc[H], y[H], b1.iloc[E]),
        }
        _log(f"half{k}: n={len(H)} pos={half_info[k]['n_pos_H']} "
             f"inner_oof_auc={half_info[k]['inner_oof_auc']:.4f}")

    # ------------------------------------------------------------------
    # candidate 1: mined narrow candidates (nested, per half)
    # ------------------------------------------------------------------
    _log("mining narrow candidates per half (W3 miner)")
    mined_specs: list[dict] = []
    seen_host_sets: set[tuple] = set()
    duplicates_skipped = 0
    for k in (0, 1):
        info = half_info[k]
        inc_H = M.Incidence(users=info["ids_H"], hosts=inc.hosts,
                            matrix=inc.matrix[info["H"]], n_events=inc.n_events[info["H"]])
        for mhr, top_n in MINED_SETTINGS:
            mined = M.mine_candidates(
                inc_H, info["g_H"], info["h_H"], lam=LAM, gamma=0.0, beta=1.0,
                beam_width=30, max_hosts=6, max_pool=150, min_users=10,
                min_child_weight=1.0, top_n=top_n, max_jaccard=0.6, per_size=2,
                min_set_size=2, max_hit_rate=mhr, tag_hosts={}, max_heterogeneity=0)
            for c in mined["candidates"]:
                key = tuple(sorted(c.hosts))
                if key in seen_host_sets:
                    duplicates_skipped += 1
                    continue
                seen_host_sets.add(key)
                mined_specs.append({"half": k, "mhr": mhr, "cand": c})
    _log(f"mined candidates kept={len(mined_specs)} (duplicates skipped={duplicates_skipped})")

    # ------------------------------------------------------------------
    # candidate 2: fixed semantic seed-taxonomy tags (+ cloud_storage split)
    # ------------------------------------------------------------------
    _log("fixed semantic candidates from seed taxonomy")
    hits_active = tax.hit_users(base, tags=active_tags, sample_ids=ids, units=units)
    b1_equiv = set(tx.B1_EQUIVALENT_TAGS.values())
    fixed_tags: list[str] = []
    fixed_excluded: dict[str, str] = {}
    for t in active_tags:
        cov = float(hits_active[t].mean())
        if t in b1_equiv:
            fixed_excluded[t] = "already_in_main (B1-equivalent)"
        elif cov > FIXED_COVERAGE_MAX:
            fixed_excluded[t] = f"near_constant coverage={cov:.3f} > {FIXED_COVERAGE_MAX}"
        else:
            fixed_tags.append(t)
    cloud_parent = "topic.cloud_storage"
    cloud_kids = tax.children(cloud_parent)  # sorted child ids (shadow in seed)
    hits_cloud_kids = tax.hit_users(base, tags=cloud_kids, sample_ids=ids, units=units)
    _log(f"fixed semantic tags={len(fixed_tags)}: {fixed_tags}")
    _log(f"excluded from fixed tags: {len(fixed_excluded)}; cloud split children={cloud_kids}")

    # ------------------------------------------------------------------
    # build candidate tag features once (single build_tag_features call)
    # ------------------------------------------------------------------
    temp_nodes: dict[str, tx.TagNode] = {}
    for t in fixed_tags + cloud_kids:
        node = tx.TagNode.from_dict(tax.get(t).to_dict())
        node.parent = None  # standalone in the temporary feature taxonomy
        node.state = "active"
        temp_nodes[node.id] = node
    for i, spec in enumerate(mined_specs):
        tid = f"e2.mined.h{spec['half']}.c{i:02d}"
        spec["tag_id"] = tid
        temp_nodes[tid] = W.tag_node(spec["cand"].hosts, tid,
                                     name=f"mined {spec['cand'].hosts[:2]}")
    temp_tax = tx.Taxonomy(nodes=temp_nodes)
    all_tag_ids = fixed_tags + cloud_kids + [s["tag_id"] for s in mined_specs]
    _log(f"building tag features for {len(all_tag_ids)} candidate tags ...")
    t_feat = time.time()
    X_cand = F.build_tag_features(base, temp_tax, F.DEFAULT_TEMPLATES, F.DEFAULT_WINDOWS,
                                  tags=all_tag_ids, sample_ids=ids, units=units)
    colmap = X_cand.attrs["tag_columns"]
    _log(f"candidate features built in {time.time()-t_feat:.1f}s ({X_cand.shape[1]} cols)")

    # ------------------------------------------------------------------
    # evaluate mined candidates: nested (primary) + oof (parallel)
    # ------------------------------------------------------------------
    _log("retraining mined candidates (nested primary + oof parallel) ...")
    mined_results: list[dict] = []
    for i, spec in enumerate(mined_specs):
        c = spec["cand"]
        k = spec["half"]
        info = half_info[k]
        H, E = info["H"], info["E"]
        tags = sorted(c.hosts)
        cols = colmap[spec["tag_id"]]
        X_cf_full = b1.join(X_cand[cols])
        hits_full = inc.hits_for(c.hosts)  # aligned with `ids`

        # --- nested: fit on H, score untouched half E ---
        p_cf_E = common.fit_predict(X_cf_full.iloc[H], y[H], X_cf_full.iloc[E])
        d_nested = W.paired(y[E], p_cf_E, info["p_main_E"], ids_arr[E], B=common.B_DEFAULT)
        G_nested = S.residual_gain_for_hits(hits_full[H], info["g_H"], info["h_H"], lam=LAM)["score"]

        # --- oof parallel (selection-biased for these mined candidates) ---
        oof_cf = common.oof_predict(X_cf_full, y, folds)
        d_oof = W.paired(y, oof_cf, main_oof, ids_arr, B=common.B_DEFAULT)
        G_oof = S.residual_gain_for_hits(hits_full, g_full, h_full, lam=LAM)["score"]

        rec = {
            "candidate_id": spec["tag_id"],
            "source": "mined_narrow",
            "kind": "derive",
            "hosts": tags,
            "n_hosts": len(tags),
            "mine_half": k,
            "max_hit_rate_cap": spec["mhr"],
            "mined_gain_half": float(c.gain),
            "n_hit_half": int(hits_full[H].sum()),
            "coverage_half": float(hits_full[H].mean()),
            "n_hit_full": int(hits_full.sum()),
            "coverage_full": float(hits_full.mean()),
            "gain_kind": "G_tag",
            "G_primary": G_nested,
            "G_oof": G_oof,
            "primary_mode": "nested_half",
            "delta_primary": W.compact_delta(d_nested),
            "delta_oof": W.compact_delta(d_oof),
        }
        mined_results.append(rec)
        if (i + 1) % 4 == 0:
            _log(f"  mined {i+1}/{len(mined_specs)} done ({time.time()-t0:.0f}s)")
    mined_results_sorted = sorted(mined_results, key=lambda r: (-r["G_primary"], r["candidate_id"]))

    # ------------------------------------------------------------------
    # evaluate fixed semantic tags (derive, m=1)
    # ------------------------------------------------------------------
    _log("retraining fixed semantic tag candidates ...")
    fixed_results: list[dict] = []
    for t in fixed_tags:
        hits = hits_active[t].to_numpy(dtype=bool)
        cols = colmap[t]
        X_cf_full = b1.join(X_cand[cols])
        oof_cf = common.oof_predict(X_cf_full, y, folds)
        d_oof = W.paired(y, oof_cf, main_oof, ids_arr, B=common.B_DEFAULT)
        G_full = S.residual_gain_for_hits(hits, g_full, h_full, lam=LAM)["score"]
        g_halves = []
        for k in (0, 1):
            info = half_info[k]
            g_halves.append(S.residual_gain_for_hits(
                hits[info["H"]], info["g_H"], info["h_H"], lam=LAM)["score"])
        G_half = float(np.mean(g_halves))
        fixed_results.append({
            "candidate_id": t,
            "source": "fixed_semantic_tag",
            "kind": "derive",
            "tag_id": t,
            "name": tax.get(t).name,
            "n_hit_full": int(hits.sum()),
            "coverage_full": float(hits.mean()),
            "gain_kind": "G_tag",
            "G_primary": G_half,
            "G_half_halves": [float(x) for x in g_halves],
            "G_oof": G_full,
            "primary_mode": "oof_2fold_fixed",
            "delta_primary": W.compact_delta(d_oof),
            "delta_oof": W.compact_delta(d_oof),
        })
        _log(f"  fixed {t}: cov={hits.mean():.3f} G_half={G_half:.3f} G_full={G_full:.3f} "
             f"dAUC={d_oof['delta']['roc_auc']:+.4f}")

    # ------------------------------------------------------------------
    # fixed semantic split: topic.cloud_storage → cloud_drive / file_sharing / doc_sharing
    # ------------------------------------------------------------------
    _log("evaluating fixed semantic split topic.cloud_storage ...")
    parent_hits = hits_active[cloud_parent].to_numpy(dtype=bool)
    child_hits = [hits_cloud_kids[cid].to_numpy(dtype=bool) for cid in cloud_kids]
    parent_b1_cols = [c for c in b1.columns if c.startswith("cloud_upload_")]
    X_wo = b1.drop(columns=parent_b1_cols)
    main_wo_oof = common.oof_predict(X_wo, y, folds)
    g_wo, h_wo = S.residuals(y, main_wo_oof)
    sg_full = S.split_gain(parent_hits, child_hits, g_wo, h_wo, lam=LAM)
    G_split_full = float(sg_full["gain"])
    G_split_halves = []
    for k in (0, 1):
        info = half_info[k]
        H = info["H"]
        oof_wo_H = L.oof_predict(X_wo.iloc[H], y[H])
        gw, hw = S.residuals(y[H], oof_wo_H)
        sg_h = S.split_gain(parent_hits[H], [ch[H] for ch in child_hits], gw, hw, lam=LAM)
        G_split_halves.append(float(sg_h["gain"]))
    G_split_half = float(np.mean(G_split_halves))
    child_cols = [c for cid in cloud_kids for c in colmap[cid]]
    X_cf_split = X_wo.join(X_cand[child_cols])
    oof_cf_split = common.oof_predict(X_cf_split, y, folds)
    d_split = W.paired(y, oof_cf_split, main_oof, ids_arr, B=common.B_DEFAULT)
    split_result = {
        "candidate_id": f"split:{cloud_parent}",
        "source": "fixed_semantic_split",
        "kind": "split",
        "parent": cloud_parent,
        "children": cloud_kids,
        "removed_parent_columns": parent_b1_cols,
        "parent_coverage": float(parent_hits.mean()),
        "child_coverages": {cid: float(hits_cloud_kids[cid].mean()) for cid in cloud_kids},
        "gain_kind": "G_split",
        "G_primary": G_split_half,
        "G_half_halves": G_split_halves,
        "G_oof": G_split_full,
        "split_gain_detail_full": {
            "gain": G_split_full,
            "parent_score": float(sg_full["parent_score"]),
            "children_score": float(sg_full["children_score"]),
            "coverage": float(sg_full["coverage"]),
            "m": int(sg_full["m"]),
        },
        "primary_mode": "oof_2fold_fixed",
        "delta_primary": W.compact_delta(d_split),
        "delta_oof": W.compact_delta(d_split),
        "oof_auc_without_parent": evaluation.evaluate(y, main_wo_oof, ids_arr)["roc_auc"],
    }
    _log(f"  split cloud_storage: G_split_half={G_split_half:.3f} G_split_full={G_split_full:.3f} "
         f"dAUC={d_split['delta']['roc_auc']:+.4f}")

    # ------------------------------------------------------------------
    # DSH namer probe on top mined candidates (real call; cached)
    # ------------------------------------------------------------------
    namer_summary: dict = {"skipped": bool(skip_namer)}
    namer_records: list[dict] = []
    if not skip_namer and mined_specs:
        _log(f"DSH namer probe on top-{NAMER_PROBE_N} mined candidates ...")
        existing = [{"id": t, "name": tax.get(t).name, "definition": tax.get(t).definition}
                    for t in active_tags]
        namer = L.NamerClient(cache_path=None, timeout_s=90.0, enabled=True, fallback="rule")
        probe = sorted(mined_specs, key=lambda s: (-float(s["cand"].gain), tuple(sorted(s["cand"].hosts))))[:NAMER_PROBE_N]
        for i, spec in enumerate(probe):
            c = spec["cand"]
            payload = M.namer_payload(c, task_id=f"e2-probe-{i:02d}", existing_labels=existing,
                                      playbook_rules=L.SEED_PLAYBOOK, max_hosts=50)
            ts = time.time()
            naming = namer.name(payload)
            rec_resp = naming.response or {}
            namer_records.append({
                "task_id": f"e2-probe-{i:02d}",
                "hosts": list(c.hosts),
                "coverage_half": float(c.n_users / len(half_info[spec["half"]]["H"])),
                "status": naming.status,
                "source": naming.source,
                "duration_s": round(time.time() - ts, 2),
                "name": rec_resp.get("name"),
                "reason": rec_resp.get("reason"),
                "error": naming.error,
            })
            _log(f"  namer probe {i}: status={naming.status} source={naming.source} "
                 f"reason={str(rec_resp.get('reason'))[:70]}")
        namer_summary = {
            "skipped": False,
            "n_probe": len(probe),
            "n_ok": sum(1 for r in namer_records if r["status"] == "ok"),
            "n_abstain": sum(1 for r in namer_records if r["status"] == "abstain"),
            "n_error": sum(1 for r in namer_records if r["status"] == "error"),
            "calls": namer.n_calls,
            "cache_hits": namer.n_cache_hits,
            "errors": namer.n_errors,
            "note": "DSH namer abstained candidates are dropped per method §5.5 (naming failure = discard)",
        }
        _log(f"namer summary: {json.dumps({k: namer_summary[k] for k in ('n_probe','n_ok','n_abstain','n_error','calls','cache_hits')})}")

    # ------------------------------------------------------------------
    # calibration statistics
    # ------------------------------------------------------------------
    all_candidates = mined_results_sorted + fixed_results + [split_result]
    primary_pairs = [(r["G_primary"], r["delta_primary"]["roc_auc"]["delta"]) for r in all_candidates]
    oof_pairs = [(r["G_oof"], r["delta_oof"]["roc_auc"]["delta"]) for r in all_candidates]

    cal_primary = rsi.spearman_calibration(
        [p[0] for p in primary_pairs], [p[1] for p in primary_pairs], seed=BOOTSTRAP_SEED)
    cal_oof = rsi.spearman_calibration(
        [p[0] for p in oof_pairs], [p[1] for p in oof_pairs], seed=BOOTSTRAP_SEED)

    def _subset_stats(rows, key_g, mode="primary"):
        gs = [r[key_g] for r in rows]
        ds = [r[f"delta_{mode}"]["roc_auc"]["delta"] for r in rows]
        if len(rows) < 3:
            return {"n": len(rows)}
        c = rsi.spearman_calibration(gs, ds, seed=BOOTSTRAP_SEED)
        return {"n": len(rows), "rho": c["rho"], "p_perm_one_sided": c["p_perm_one_sided"],
                "ci_low": c["ci_low"], "ci_high": c["ci_high"], "passed": c["passed"]}

    def _delta_summary(rows, mode):
        ds = [r[f"delta_{mode}"]["roc_auc"]["delta"] for r in rows]
        return {
            "n": len(ds), "mean": float(np.mean(ds)), "sd": float(np.std(ds, ddof=1)) if len(ds) > 1 else None,
            "min": float(np.min(ds)), "max": float(np.max(ds)),
            "n_positive": int(sum(1 for d in ds if d > 0)),
        }

    subset_stats = {
        "mined_nested_only": _subset_stats(mined_results_sorted, "G_primary", "primary"),
        "mined_oof_only": _subset_stats(mined_results_sorted, "G_oof", "oof"),
        "fixed_semantic_only": _subset_stats(fixed_results + [split_result], "G_primary", "primary"),
    }
    delta_summary = {
        "mined_nested": _delta_summary(mined_results_sorted, "primary"),
        "mined_oof": _delta_summary(mined_results_sorted, "oof"),
        "fixed_semantic": _delta_summary(fixed_results + [split_result], "primary"),
    }

    verdict = {
        "passed": bool(cal_primary["passed"]),
        "criterion": "Spearman rho > 0 and one-sided permutation p < 0.05 (docs/validation_plan.md §3.2)",
        "rho_primary": cal_primary["rho"],
        "p_one_sided_primary": cal_primary["p_perm_one_sided"],
        "rho_oof_parallel": cal_oof["rho"],
        "p_one_sided_oof_parallel": cal_oof["p_perm_one_sided"],
        "meaning_success": "residual gain orders retrain ΔAUC — cheap pre-screen is valid",
        "meaning_failure": "cheap pre-screen not shown valid -> expensive retrain or route A",
    }

    out = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "B",
            "experiment": "E2 calibration gate (formal)",
            "metrics_version": evaluation.METRICS_VERSION,
            "seeds": {"model": SEED, "bootstrap": BOOTSTRAP_SEED, "fold": SEED},
            "splits_used": ["train"],
            "oot_reads_stage_b": 0, "test_reads_stage_b": 0,
            "n": n, "n_pos": int(y.sum()),
            "main": "B1",
            "main_oof_auc": float(main_metrics["roc_auc"]),
            "lam": LAM,
            "mined_settings_per_half": [{"max_hit_rate": m, "top_n": k} for m, k in MINED_SETTINGS],
            "fixed_coverage_max": FIXED_COVERAGE_MAX,
            "n_candidates_total": len(all_candidates),
            "n_mined": len(mined_results_sorted),
            "n_fixed_tag": len(fixed_results),
            "n_fixed_split": 1,
            "n_mined_duplicates_skipped": duplicates_skipped,
            "protocol": {
                "primary": ("nested (unbiased): mined candidates mined on half A with inner-OOF residuals, "
                            "G_tag on half-A inner-OOF residual, ΔAUC on untouched half B (models fit on A); "
                            "fixed semantic candidates: G averaged over both half inner-OOF residuals, "
                            "ΔAUC from the standard 2-fold OOF paired comparison (unbiased, each user scored by "
                            "a model fit on the other half)"),
                "oof_parallel": ("full-train B1 OOF residual G and full-train 2-fold OOF ΔAUC; for mined "
                                 "candidates selection-biased (mined on half A inside full train)"),
                "delta": "candidate − main(B1), paired_delta B=2000, seed 20261220; point + CI per candidate",
            },
            "namer": namer_summary,
            "runtime_seconds": None,
        },
        "calibration_primary_nested": cal_primary,
        "calibration_oof_parallel": cal_oof,
        "subset_stats": subset_stats,
        "delta_summary": delta_summary,
        "verdict": verdict,
        "candidates": all_candidates,
        "mined_candidates": mined_results_sorted,
        "fixed_candidates": fixed_results + [split_result],
        "namer_probe": namer_records,
    }
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    common.write_json(common.RESULTS_DIR / "gates_calibration.json", out)
    _log(f"wrote results/gates_calibration.json ({out['meta']['runtime_seconds']}s)")
    _log(f"PRIMARY nested: rho={cal_primary['rho']:+.4f} p_one={cal_primary['p_perm_one_sided']:.4f} "
         f"CI=[{cal_primary['ci_low']:+.4f},{cal_primary['ci_high']:+.4f}] passed={cal_primary['passed']}")
    _log(f"OOF parallel:   rho={cal_oof['rho']:+.4f} p_one={cal_oof['p_perm_one_sided']:.4f} "
         f"CI=[{cal_oof['ci_low']:+.4f},{cal_oof['ci_high']:+.4f}] passed={cal_oof['passed']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="E2 calibration gate (train only)")
    ap.add_argument("--skip-namer", action="store_true")
    args = ap.parse_args()
    run(skip_namer=args.skip_namer)


if __name__ == "__main__":
    main()
