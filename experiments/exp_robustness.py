"""E6 · Independent robustness readings (stage A) — train-only.

Deliverables (called by ``uv run python -m experiments.exp_robustness``):
  results/validation_stage_a.json
  (human report: reports/validation_notes_stage_a.md)

Reads only the ``train`` split (events + train flag).  NEVER touches test/oot
flags (stage A discipline; OOT budget untouched).

Sections
--------
1. oof_reconfirm      : train 2-fold OOF vs in-sample (unseen-user) audit.
2. audit_q1_overlap   : overlap of seed hits / vocab / top-100 users / features.
3. audit_q2_heavy     : drop top 1% heavy users (eval-only and retrain).
4. audit_q3_short     : first-50% (and 25%) feature window; does the gain persist?
5. strata             : head / torso / tail host-frequency stratification.
6. drift              : last-month (1-month window) PSI + covariate-shift probe.
7. power              : MDE / sample size / paired-correlation / rounds table.

Options
-------
  --build-only          build & cache feature variants, then exit
  --rebuild-features    ignore .cache/w4 feature caches
  --skip-parity         skip W1 parity rebuild of full features (faster)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import polars as pl

from agentxgb import BOOTSTRAP_SEED, SEED, baselines as B, data, evaluation, rsi
from experiments import common, features as F

MODELS = ("B0", "B1", "B2b")
PAIRS = (("B2b", "B0"), ("B1", "B0"), ("B2b", "B1"))
CMA = ("roc_auc", "average_precision", "recall_at_5pct")
B_DEFAULT = common.B_DEFAULT
BOOT_SEED = common.BOOT_SEED


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------
def compact_metrics(m: dict) -> dict:
    keys = ("roc_auc", "average_precision", "recall_at_5pct",
            "precision_at_5pct", "recall_at_100", "ks", "n", "n_pos")
    return {k: m.get(k) for k in keys}


def compact_delta(d: dict) -> dict:
    out = {}
    for m in CMA + ("recall_at_1pct", "recall_at_2pct"):
        out[m] = {
            "delta": d["delta"][m],
            "ci_low": d["ci_low"][m],
            "ci_high": d["ci_high"][m],
            "se": d["se"][m],
            "mde80": d["mde80"][m],
            "p_two_sided": d["p_two_sided"][m],
        }
    out["B"] = d["B"]
    out["seed"] = d["seed"]
    out["n"] = d["n"]
    out["n_pos"] = d["n_pos"]
    return out


def pdel(y, a, b, ids, B=B_DEFAULT):
    return evaluation.paired_delta(y, a, b, ids, B=B, seed=BOOT_SEED)


def top_mask(values, ids, k: int) -> np.ndarray:
    order = evaluation.top_k_indices(np.asarray(values, dtype=float), np.asarray(ids), k)
    m = np.zeros(len(values), dtype=bool)
    m[order] = True
    return m


# --------------------------------------------------------------------------
# feature cache building
# --------------------------------------------------------------------------
def build_variant(variant: str, vocab: list[str], ids: list[str], rebuild: bool,
                  check_parity: bool) -> tuple[dict[str, pd.DataFrame], dict]:
    if not rebuild:
        cached = common.load_features(variant)
        if cached is not None:
            # verify alignment
            for m in MODELS:
                if cached[m].index.to_list() != ids:
                    raise AssertionError(f"cached {variant}/{m} index misaligned")
            return cached, {
                "cached": True,
                "n_events": int(cached["B0"]["n_events"].sum()),
                "n_users_zero_events": int((cached["B0"]["n_events"] == 0).sum()),
            }

    t0 = time.time()
    log(f"building features variant={variant} ...")
    ev = common.events_variant(variant)
    n_events = int(ev.select(pl.len()).collect().item())
    feats = F.build_features_from_events(ev, vocab, ids)
    info = {
        "cached": False,
        "build_seconds": round(time.time() - t0, 1),
        "n_events": n_events,
        "n_users_zero_events": int((feats["B0"]["n_events"] == 0).sum()),
    }
    if check_parity and variant == "full":
        log("parity check: rebuilding W1 baselines.build_features('train', vocab) ...")
        ref = B.build_features("train", vocab)
        diffs = {}
        for m in MODELS:
            a = feats[m].reindex(ids)
            b = ref[m].reindex(ids)
            cols = sorted(set(a.columns) | set(b.columns))
            a2, b2 = a.reindex(columns=cols), b.reindex(columns=cols)
            same_nan = bool(np.array_equal(a2.isna().to_numpy(), b2.isna().to_numpy()))
            max_diff = float(np.nanmax(np.abs(a2.to_numpy() - b2.to_numpy())))
            diffs[m] = {"same_nan_mask": same_nan, "max_abs_diff": max_diff,
                        "n_cols": len(cols)}
            if not same_nan or max_diff > 1e-9:
                raise AssertionError(f"feature parity failed for {m}: {diffs[m]}")
        info["parity_vs_w1_baselines"] = diffs
        log(f"parity OK: {json.dumps(diffs)}")
    common.save_features(variant, feats)
    return feats, info


# --------------------------------------------------------------------------
# 1) OOF vs in-sample reconfirm
# --------------------------------------------------------------------------
def section_oof_reconfirm(feats_full, ids, y, folds, ids_arr):
    log("section 1: OOF vs in-sample reconfirm ...")
    oof = {}
    per_model = {}
    for m in MODELS:
        X = feats_full[m].reindex(ids)
        s_oof = common.oof_predict(X, y, folds)
        oof[m] = s_oof
        s_ins = common.fit_predict(X, y, X)
        per_fold = {}
        for k, (_, va) in enumerate(folds):
            per_fold[f"fold{k}"] = {
                "n": int(va.size), "n_pos": int(y[va].sum()),
                "roc_auc": evaluation.evaluate(y[va], s_oof[va], ids_arr[va])["roc_auc"],
                "average_precision": evaluation.evaluate(y[va], s_oof[va], ids_arr[va])["average_precision"],
            }
        per_model[m] = {
            "oof": compact_metrics(evaluation.evaluate(y, s_oof, ids_arr)),
            "in_sample_auc": evaluation.evaluate(y, s_ins, ids_arr)["roc_auc"],
            "per_fold": per_fold,
        }
    comps = {f"{a}-{b}": compact_delta(pdel(y, oof[a], oof[b], ids_arr)) for a, b in PAIRS}
    folds_d = {f"{a}-{b}": common.fold_deltas(y, oof[a], oof[b], ids_arr, folds)
               for a, b in PAIRS}

    # cross-check against W1 baseline.json
    xcheck = {}
    bpath = common.RESULTS_DIR / "baseline.json"
    if bpath.exists():
        base = json.loads(bpath.read_text())
        for m in MODELS:
            ref = base["splits"]["train_oof"]["models"][m]["roc_auc"]
            got = per_model[m]["oof"]["roc_auc"]
            xcheck[m] = {"baseline_json_oof_auc": ref, "recomputed_oof_auc": got,
                         "abs_diff": abs(ref - got)}
        xcheck["v21_warning"] = "baseline.json includes test/oot metrics; only train_oof fields read here"
    return {"models": per_model, "comparisons": comps, "fold_deltas": folds_d,
            "baseline_crosscheck": xcheck}, oof


# --------------------------------------------------------------------------
# 2) Audit Q1 — overlap
# --------------------------------------------------------------------------
def section_q1(feats_full, ids, y, oof, vocab, hc: pl.DataFrame):
    log("section 2: audit Q1 overlap ...")
    b1 = feats_full["B1"].reindex(ids)
    b2 = feats_full["B2b"].reindex(ids)
    ids_arr = np.asarray(ids)
    cats = list(B.B1_CATEGORIES.keys())
    masks = {c: (b1[f"{c}_hit"].to_numpy() > 0) for c in cats}

    per_cat = {}
    for c in cats:
        mk = masks[c]
        per_cat[c] = {
            "n_hit": int(mk.sum()),
            "hit_rate": float(mk.mean()),
            "n_pos_hit": int(y[mk].sum()),
            "precision_on_pos": float(y[mk].mean()) if mk.any() else None,
            "recall_on_pos": float(mk[y == 1].mean()) if (y == 1).any() else None,
        }

    pairwise = {}
    for i, c1 in enumerate(cats):
        for c2 in cats[i + 1:]:
            pairwise[f"{c1}|{c2}"] = rsi.overlap_stats(masks[c1], masks[c2])

    # host rank table (train user frequency, tie-break events desc, host asc)
    hr = (
        hc.group_by("host")
        .agg(pl.len().alias("n_users"), pl.col("n_events").sum().alias("n_events"))
        .sort(["n_users", "n_events", "host"], descending=[True, True, False])
        .with_row_index("rank")
        .with_columns((pl.col("rank") + 1).cast(pl.Int64).alias("rank"))
        .to_dicts()
    )
    host_info = {r["host"]: r for r in hr}
    vocab_set = set(vocab)

    seed_hosts = {}
    for c, spec in B.B1_CATEGORIES.items():
        hosts = []
        for h in spec["hosts"]:
            ri = host_info.get(h)
            hosts.append({
                "host": h, "in_vocab": h in vocab_set,
                "rank": ri["rank"] if ri else None,
                "n_users": ri["n_users"] if ri else 0,
                "n_events": ri["n_events"] if ri else 0,
                "tier": (None if not ri else ("head" if ri["rank"] <= 20 else
                                              "torso" if ri["rank"] <= 100 else "tail")),
            })
        kw_hosts = []
        if spec["keywords"]:
            import re
            pat = re.compile(spec["keywords"])
            kw_hosts = [h for h in host_info if pat.search(h)]
        seed_hosts[c] = {"hosts": hosts, "keyword_hosts": sorted(kw_hosts)}
    all_seed_hosts = sorted({h for spec in B.B1_CATEGORIES.values() for h in spec["hosts"]})
    vocab_overlap = {
        "n_seed_hosts": len(all_seed_hosts),
        "n_seed_hosts_in_vocab": len(set(all_seed_hosts) & vocab_set),
        "seed_hosts_in_vocab": sorted(set(all_seed_hosts) & vocab_set),
        "seed_hosts_not_in_vocab": sorted(set(all_seed_hosts) - vocab_set),
        "vocab_size": len(vocab),
    }

    # top-100 user overlap between model OOF scores (and with positives)
    topm = {m: top_mask(oof[m], ids, 100) for m in MODELS}
    topk_overlap = {}
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            topk_overlap[f"{a}|{b}"] = rsi.overlap_stats(topm[a], topm[b])
    topk_vs_pos = {m: {
        "n_pos_in_top100": int((topm[m] & (y == 1)).sum()),
        "overlap_with_positives": rsi.overlap_stats(topm[m], y == 1),
    } for m in MODELS}

    # feature-level redundancy: B1 category counts vs B2b host columns (Pearson)
    feat_corr = {}
    for c in cats:
        v = b1[f"{c}_n_events"].to_numpy(dtype=float)
        if np.std(v) == 0:
            feat_corr[c] = None
            continue
        best_h, best_r = None, 0.0
        for h in vocab:
            w = b2[h].to_numpy(dtype=float)
            if np.std(w) == 0:
                continue
            r = float(np.corrcoef(v, w)[0, 1])
            if abs(r) > abs(best_r):
                best_h, best_r = h, r
        feat_corr[c] = {"max_abs_corr_host": best_h, "pearson_r": best_r}

    return {
        "b1_category_hits": per_cat,
        "b1_category_pairwise_overlap": pairwise,
        "b1_hosts_vs_b2b_vocab": vocab_overlap,
        "b1_host_details": seed_hosts,
        "top100_user_overlap": topk_overlap,
        "top100_vs_positives": topk_vs_pos,
        "b1_feature_vs_b2b_host_max_corr": feat_corr,
        "note": "Q1 overlap: Jaccard > 0.5 flags redundancy (validation_plan §3.6 R2)",
    }


# --------------------------------------------------------------------------
# 3) Audit Q2 — drop top 1% heavy users
# --------------------------------------------------------------------------
def _eval_subset(mask, oof, y, ids_arr, pairs=PAIRS):
    out = {"n": int(mask.sum()), "n_pos": int(y[mask].sum())}
    out["models"] = {m: compact_metrics(evaluation.evaluate(y[mask], oof[m][mask], ids_arr[mask]))
                     for m in MODELS}
    out["comparisons"] = {
        f"{a}-{b}": compact_delta(pdel(y[mask], oof[a][mask], oof[b][mask], ids_arr[mask]))
        for a, b in pairs
    }
    return out


def section_q2(feats_full, ids, y, folds, oof, ids_arr):
    log("section 3: audit Q2 heavy users ...")
    b0 = feats_full["B0"].reindex(ids)
    n_events = b0["n_events"].to_numpy(dtype=float)
    n_active = b0["n_active_days"].to_numpy(dtype=float)
    n = len(y)
    out = {}

    def _stats(mask, values):
        vals = values[mask]
        return {
            "k": int(mask.sum()), "frac": float(mask.mean()),
            "metric_min_in_top": float(vals.min()) if vals.size else None,
            "metric_median_in_top": float(np.median(vals)) if vals.size else None,
            "share_of_total_events": float(n_events[mask].sum() / n_events.sum()),
            "n_pos_in_top": int(y[mask].sum()),
            "pos_rate_in_top": float(y[mask].mean()) if mask.any() else None,
            "pos_enrichment": (float(y[mask].mean() / y.mean()) if mask.any() else None),
        }

    # primary: top 1% by event count
    m_ev1 = top_mask(n_events, ids, max(1, math.ceil(0.01 * n)))
    out["definitions"] = {
        "primary": "top 1% by train n_events (20 of 2000 users)",
        "sensitivity": ["top 1% by n_active_days", "top 5% by n_events"],
    }
    out["top1_events_stats"] = _stats(m_ev1, n_events)
    out["top1_events_eval_only_drop"] = _eval_subset(~m_ev1, oof, y, ids_arr)

    # retrain + eval without the heavy users (same pipeline, re-folded)
    keep_idx = np.where(~m_ev1)[0]
    y_sub = y[keep_idx]
    ids_sub = ids_arr[keep_idx]
    folds_sub = common.make_folds(y_sub)
    oof_sub = {}
    insample_sub = {}
    for m in MODELS:
        X_sub = feats_full[m].reindex(ids).iloc[keep_idx]
        oof_sub[m] = common.oof_predict(X_sub, y_sub, folds_sub)
        s_ins = common.fit_predict(X_sub, y_sub, X_sub)
        insample_sub[m] = evaluation.evaluate(y_sub, s_ins, ids_sub)["roc_auc"]
    out["top1_events_retrain_drop"] = {
        "n": int(len(y_sub)), "n_pos": int(y_sub.sum()),
        "models": {m: compact_metrics(evaluation.evaluate(y_sub, oof_sub[m], ids_sub))
                   for m in MODELS},
        "in_sample_auc": insample_sub,
        "comparisons": {f"{a}-{b}": compact_delta(pdel(y_sub, oof_sub[a], oof_sub[b], ids_sub))
                        for a, b in PAIRS},
    }

    # sensitivities (eval-only; two main pairs to bound runtime)
    sens_pairs = (("B2b", "B0"), ("B1", "B0"))
    m_act1 = top_mask(n_active, ids, max(1, math.ceil(0.01 * n)))
    out["top1_active_days_stats"] = _stats(m_act1, n_active)
    out["top1_active_days_eval_only_drop"] = _eval_subset(~m_act1, oof, y, ids_arr, pairs=sens_pairs)
    m_ev5 = top_mask(n_events, ids, max(1, math.ceil(0.05 * n)))
    out["top5_events_stats"] = _stats(m_ev5, n_events)
    out["top5_events_eval_only_drop"] = _eval_subset(~m_ev5, oof, y, ids_arr, pairs=sens_pairs)
    out["overlap_top1_events_vs_top1_active"] = rsi.overlap_stats(m_ev1, m_act1)
    return out


# --------------------------------------------------------------------------
# 4) Audit Q3 — shortened feature window
# --------------------------------------------------------------------------
def section_q3(feats_variants, ids, y, folds, ids_arr, info_variants):
    log("section 4: audit Q3 shortened feature window ...")
    out = {"variants": {}}
    for variant in ("half", "quarter"):
        feats = feats_variants[variant]
        oof = {}
        ins = {}
        models = {}
        for m in MODELS:
            X = feats[m].reindex(ids)
            oof[m] = common.oof_predict(X, y, folds)
            models[m] = compact_metrics(evaluation.evaluate(y, oof[m], ids_arr))
            s_ins = common.fit_predict(X, y, X)
            ins[m] = evaluation.evaluate(y, s_ins, ids_arr)["roc_auc"]
        comps = {f"{a}-{b}": compact_delta(pdel(y, oof[a], oof[b], ids_arr))
                 for a, b in PAIRS}
        folds_d = {f"{a}-{b}": common.fold_deltas(y, oof[a], oof[b], ids_arr, folds)
                   for a, b in PAIRS}
        out["variants"][variant] = {
            "n_events": info_variants[variant].get("n_events"),
            "n_users_zero_events": info_variants[variant].get("n_users_zero_events"),
            "models": models,
            "in_sample_auc": ins,
            "comparisons": comps,
            "fold_deltas": folds_d,
        }
    out["note"] = ("features from events in first 50% / 25% of train time span; "
                   "same label (full-window flag), same vocab, same folds")
    return out


# --------------------------------------------------------------------------
# 5) head / torso / tail strata
# --------------------------------------------------------------------------
def section_strata(feats_full, ids, y, oof, ids_arr, hc: pl.DataFrame):
    log("section 5: head/torso/tail strata ...")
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
        t = tier_map[r["host"]]
        tier_counts[t] = tier_counts.get(t, 0) + 1

    hc_pd = hc.select(["sample_id", "host", "n_events"]).to_pandas()
    hc_pd["tier"] = hc_pd["host"].map(tier_map).fillna("tail")
    piv = hc_pd.groupby(["sample_id", "tier"])["n_events"].sum().unstack(fill_value=0)
    for t in ("head", "torso", "tail"):
        if t not in piv.columns:
            piv[t] = 0.0
    piv = piv.reindex(ids).fillna(0.0)
    total = piv[["head", "torso", "tail"]].sum(axis=1).replace(0, np.nan)
    tail_share = (piv["tail"] / total).fillna(0.0).to_numpy()
    q1, q2 = np.quantile(tail_share, [1 / 3, 2 / 3])
    strata = {
        "low_tail_share": tail_share <= q1,
        "mid_tail_share": (tail_share > q1) & (tail_share <= q2),
        "high_tail_share": tail_share > q2,
    }
    strata_out = {"host_tier_counts": tier_counts,
                  "host_tier_def": {"head": "rank 1-20", "torso": "rank 21-100", "tail": "rank > 100"},
                  "tail_share_quantiles": {"q1": float(q1), "q2": float(q2)},
                  "strata": {}}
    pairs_strata = (("B1", "B0"), ("B2b", "B0"))
    for name, mask in strata.items():
        entry = {"n": int(mask.sum()), "n_pos": int(y[mask].sum()),
                 "models": {m: compact_metrics(evaluation.evaluate(y[mask], oof[m][mask], ids_arr[mask]))
                            for m in MODELS},
                 "comparisons": {}}
        for a, b in pairs_strata:
            try:
                entry["comparisons"][f"{a}-{b}"] = compact_delta(
                    pdel(y[mask], oof[a][mask], oof[b][mask], ids_arr[mask]))
            except Exception as e:  # degenerate stratum
                entry["comparisons"][f"{a}-{b}"] = {"error": str(e)}
        strata_out["strata"][name] = entry
    return strata_out


# --------------------------------------------------------------------------
# 6) Drift — last-month PSI + covariate-shift probe
# --------------------------------------------------------------------------
def _psi(base: np.ndarray, target: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index with decile bins; sparse features fall back to
    zero-vs-positive split (>=50% zeros: quantile bins collapse)."""
    b = base[np.isfinite(base)]
    t = target[np.isfinite(target)]
    if b.size == 0 or t.size == 0:
        return float("nan")
    if float(b.min()) == float(b.max()):
        if float(t.min()) == float(t.max()) and np.isclose(b.min(), t.min()):
            return 0.0
        return float("nan")
    qs = np.unique(np.quantile(b, np.linspace(0, 1, bins + 1)))
    if qs.size >= 3:
        edges = qs.copy()
        edges[0] = -np.inf
        edges[-1] = np.inf
    else:
        med = float(np.median(b))
        lo, hi = float(b.min()), float(b.max())
        # numpy bins are [a, b): split just above `lo` when median == min (e.g.
        # a sparse feature whose zero-vs-positive split is the only meaningful bin)
        split = float(np.nextafter(lo, np.inf)) if (med == lo and lo < hi) else med
        edges = np.array([-np.inf, split, np.inf], dtype=float)
    bc = np.histogram(b, bins=edges)[0] / b.size
    tc = np.histogram(t, bins=edges)[0] / t.size
    bc = np.clip(bc, eps, None)
    tc = np.clip(tc, eps, None)
    return float(np.sum((bc - tc) * np.log(bc / tc)))


def section_drift(feats_full, feats_last, ids, y, folds, oof_full, ids_arr):
    log("section 6: drift (last-month PSI + covariate-shift probe) ...")
    out = {}
    psi_tables = {}
    for model in ("B0", "B1"):
        Xf = feats_full[model].reindex(ids)
        Xl = feats_last[model].reindex(ids)
        rows = []
        for col in Xf.columns:
            v_full = Xf[col].to_numpy(dtype=float)
            v_last = Xl[col].to_numpy(dtype=float)
            rows.append({
                "feature": col,
                "psi": _psi(v_full, v_last),
                "nan_frac_full": float(np.isnan(v_full).mean()),
                "nan_frac_last": float(np.isnan(v_last).mean()),
                "zero_frac_full": float(np.mean(v_full == 0)),
                "zero_frac_last": float(np.mean(v_last == 0)),
                "median_full": float(np.nanmedian(v_full)) if np.isfinite(v_full).any() else None,
                "median_last": float(np.nanmedian(v_last)) if np.isfinite(v_last).any() else None,
            })
        rows = sorted(rows, key=lambda r: (-(r["psi"] if math.isfinite(r["psi"]) else -1)))
        psi_tables[model] = rows
    out["psi_last_month_vs_full"] = psi_tables
    out["psi_threshold_note"] = "PSI < 0.25 is the method §5.9 gate threshold (informational here)"

    # covariate-shift stress test: train on full-fold features, score held-out fold with last-month features
    stress = {}
    for m in MODELS:
        Xf = feats_full[m].reindex(ids)
        Xl = feats_last[m].reindex(ids)
        scores = np.zeros(len(y))
        for tr, va in folds:
            scores[va] = common.fit_predict(Xf.iloc[tr], y[tr], Xl.iloc[va])
        stress[m] = {
            "auc_full_features_oof": evaluation.evaluate(y, oof_full[m], ids_arr)["roc_auc"],
            "auc_lastmonth_features_probe": evaluation.evaluate(y, scores, ids_arr)["roc_auc"],
            "delta_probe_minus_full": compact_delta(pdel(y, scores, oof_full[m], ids_arr)),
        }
    out["stress_probe"] = stress
    out["stress_note"] = ("diagnostic only: train on full-window features (train fold), score the "
                          "held-out fold with last-month features; labels are still full-window flags")
    return out


# --------------------------------------------------------------------------
# 7) Power / threshold table
# --------------------------------------------------------------------------
def hm_se(A: float, n_pos: int, n_neg: int) -> float:
    """Hanley-McNeil SE of a single ROC-AUC."""
    if n_pos <= 0 or n_neg <= 0:
        return float("nan")
    Q1 = A / (2 - A)
    Q2 = 2 * A * A / (1 + A)
    num = A * (1 - A) + (n_pos - 1) * (Q1 - A * A) + (n_neg - 1) * (Q2 - A * A)
    return float(math.sqrt(num / (n_pos * n_neg)))


def section_power(feats_full, ids, y, folds, oof, ids_arr, oof_reconfirm):
    log("section 7: power table ...")
    # observed paired SE_Δ on train OOF
    observed = {
        pair: {
            "se_delta_auc": oof_reconfirm["comparisons"][pair]["roc_auc"]["se"],
            "mde80_auc": oof_reconfirm["comparisons"][pair]["roc_auc"]["mde80"],
            "delta_auc": oof_reconfirm["comparisons"][pair]["roc_auc"]["delta"],
        } for pair in [f"{a}-{b}" for a, b in PAIRS]
    }

    # near-identical pair: same features, different model seeds (realistic best-case pairing)
    near = {}
    for s in (43, 7):
        X = feats_full["B2b"].reindex(ids)
        oof_s = common.oof_predict(X, y, folds, model_seed=s)
        d = pdel(y, oof["B2b"], oof_s, ids_arr)
        near[f"B2b_seed42_vs_seed{s}"] = {
            "delta_auc": d["delta"]["roc_auc"],
            "se_delta_auc": d["se"]["roc_auc"],
            "mde80_auc": d["mde80"]["roc_auc"],
            "ci_low": d["ci_low"]["roc_auc"],
            "ci_high": d["ci_high"]["roc_auc"],
        }
    se_near = [v["se_delta_auc"] for v in near.values()]
    near_summary = {
        "mean_se_delta_auc": float(np.mean(se_near)),
        "min_se_delta_auc": float(np.min(se_near)),
        "max_se_delta_auc": float(np.max(se_near)),
    }

    # empirical single-model bootstrap (light: frozen evaluate() per resample)
    def _boot_single_auc(scores, B=2000, seed=BOOT_SEED):
        rng = np.random.default_rng(seed)
        vals = np.full(B, np.nan)
        n_ = len(y)
        for i in range(B):
            idx = rng.integers(0, n_, size=n_)
            yb = y[idx]
            if yb.sum() == 0 or yb.sum() == n_:
                continue
            vals[i] = evaluation.evaluate(yb, scores[idx], ids_arr[idx])["roc_auc"]
        v = vals[np.isfinite(vals)]
        lo, hi = np.quantile(v, [0.025, 0.975])
        return {
            "auc": evaluation.evaluate(y, scores, ids_arr)["roc_auc"],
            "ci_low": float(lo), "ci_high": float(hi),
            "se_approx": float((hi - lo) / 3.92),
        }

    single = {"B2b": _boot_single_auc(oof["B2b"])}

    # analytic: Hanley-McNeil single SE + implied pairing correlation
    n, n_pos = len(y), int(y.sum())
    n_neg = n - n_pos
    pos_rate = n_pos / n
    a_vals = {"B0": oof_reconfirm["models"]["B0"]["oof"]["roc_auc"],
              "B1": oof_reconfirm["models"]["B1"]["oof"]["roc_auc"],
              "B2b": oof_reconfirm["models"]["B2b"]["oof"]["roc_auc"]}
    hm_single = {m: hm_se(a_vals[m], n_pos, n_neg) for m in MODELS}
    implied_rho = {}
    for a, b in PAIRS:
        se_a, se_b = hm_single[a], hm_single[b]
        se_d = oof_reconfirm["comparisons"][f"{a}-{b}"]["roc_auc"]["se"]
        rho_eff = (se_a ** 2 + se_b ** 2 - se_d ** 2) / (2 * se_a * se_b)
        implied_rho[f"{a}-{b}"] = {
            "hm_single_se_a": se_a, "hm_single_se_b": se_b, "observed_se_delta": se_d,
            "implied_rho_eff": float(min(1.0, max(-1.0, rho_eff))),
        }

    # required sample size: 2.8 * se_delta <= target
    def required_n(target_delta: float, rho: float, A: float = 0.60) -> dict:
        target_se = target_delta / 2.8

        def se_delta_at(np_pos: int) -> float:
            n_neg_ = int(round(np_pos * (1 - pos_rate) / pos_rate))
            if n_neg_ <= 0:
                return float("inf")
            return hm_se(A, np_pos, n_neg_) * math.sqrt(2 * (1 - rho))

        lo, hi = 1, 10_000_000
        if se_delta_at(hi) > target_se:
            return {"n_pos": None, "n_total": None, "feasible": False}
        while lo < hi:
            mid = (lo + hi) // 2
            if se_delta_at(mid) <= target_se:
                hi = mid
            else:
                lo = mid + 1
        np_req = lo
        nt = int(round(np_req / pos_rate))
        return {"n_pos": int(np_req), "n_total": int(nt), "feasible": True,
                "se_delta": se_delta_at(np_req)}

    sample_table = {}
    for target in (0.01, 0.02, 0.03, 0.05):
        row = {}
        for rho in (0.90, 0.95, 0.99):
            row[f"rho_{rho:.2f}"] = required_n(target, rho)
        sample_table[f"delta_{target:.2f}"] = row

    # empirical projection from measured SE (scale n linearly at fixed pos rate)
    emp_rows = {}
    for label, se1 in {
        "near_identical_mean": near_summary["mean_se_delta_auc"],
        "B1-B0": observed["B1-B0"]["se_delta_auc"],
        "B2b-B0": observed["B2b-B0"]["se_delta_auc"],
    }.items():
        row = {}
        for target in (0.01, 0.02, 0.03, 0.05):
            target_se = target / 2.8
            factor = (se1 / target_se) ** 2
            row[f"delta_{target:.2f}"] = {
                "n_scale_factor": float(factor),
                "n_total_equiv": float(factor * n),
                "independent_rounds_equiv": float(factor),
                "adequate_at_current_n": bool(se1 <= target_se),
            }
        emp_rows[label] = {"se_delta_auc": se1, "rows": row}

    # power at current measured SE (normal approx, two-sided alpha=.05)
    def power_at(delta: float, se: float) -> float:
        if se <= 0 or not math.isfinite(se):
            return float("nan")
        z = delta / se - 1.96
        return float(0.5 * (1 + math.erf(z / math.sqrt(2))))

    power_current = {}
    for label, se1 in {
        "near_identical_mean": near_summary["mean_se_delta_auc"],
        "B1-B0": observed["B1-B0"]["se_delta_auc"],
        "B2b-B0": observed["B2b-B0"]["se_delta_auc"],
        "oot_se_0.010_rho0.95": 0.010,
        "oot_se_0.014_rho0.90": 0.014,
        "test_se_0.009_rho0.95": 0.009,
    }.items():
        power_current[label] = {
            "se_delta": se1,
            "mde80": 2.8 * se1,
            "power_delta_0.005": power_at(0.005, se1),
            "power_delta_0.01": power_at(0.01, se1),
            "power_delta_0.02": power_at(0.02, se1),
            "power_delta_0.03": power_at(0.03, se1),
            "power_delta_0.05": power_at(0.05, se1),
        }

    return {
        "n": n, "n_pos": n_pos, "pos_rate": pos_rate,
        "observed_train_oof": observed,
        "near_identical_seed_perturbation": {"pairs": near, **near_summary},
        "empirical_single_auc": single,
        "hm_single_se": hm_single,
        "implied_rho_eff": implied_rho,
        "required_sample_size_A0.60": sample_table,
        "empirical_scale_from_measured_se": emp_rows,
        "power_at_measured_se": power_current,
        "oot_test_reference_from_metrics_md": {
            "oot_n_pos": 76, "test_n_pos": 86,
            "note": "docs/metrics.md §5.2: single AUC SE ~0.031 (oot) / 0.029 (test); "
                    "paired SE_Δ ~0.014 (rho=.90) / 0.010 (rho=.95); MDE80 ~0.027 / 0.026",
        },
        "multi_round_note": (
            "SE_Δ scales ~1/sqrt(n) with independent evaluation units. Repeated retrains / "
            "repeated bootstrap on the SAME 2000 users do NOT shrink the CI; multi-round "
            "accumulation helps only if each round adds fresh independent users/windows "
            "(R_indep = (SE1/target_SE)^2), or via very high candidate-vs-main pairing "
            "correlation (near_identical row is the empirical best case)."
        ),
    }


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="W4 stage A robustness readings (train-only)")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--rebuild-features", action="store_true")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    ids = common.train_ids()
    _, y = common.load_train_labels()
    ids_arr = np.asarray(ids)
    folds = common.make_folds(y)
    vocab = json.loads((common.RESULTS_DIR / "baseline.json").read_text())["vocab"]
    if len(vocab) != common.VOCAB_TOP_N:
        raise AssertionError("unexpected vocab size")
    log(f"train: n={len(ids)} n_pos={int(y.sum())} vocab={len(vocab)}")

    feats_variants = {}
    variant_info = {}
    for variant in ("full", "half", "quarter", "lastmonth"):
        feats, info = build_variant(
            variant, vocab, ids, rebuild=args.rebuild_features,
            check_parity=(variant == "full" and not args.skip_parity),
        )
        feats_variants[variant] = feats
        variant_info[variant] = info
    if args.build_only:
        log(f"build-only done in {time.time()-t0:.1f}s")
        return

    feats_full = feats_variants["full"]
    hc = common.host_user_counts_train()

    results = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "A",
            "metrics_version": evaluation.METRICS_VERSION,
            "seeds": {"model": SEED, "bootstrap": BOOTSTRAP_SEED, "fold": SEED},
            "splits_used": ["train"],
            "oot_reads_stage_a": 0,
            "test_reads_stage_a": 0,
            "n": len(ids), "n_pos": int(y.sum()),
            "feature_variants": variant_info,
        },
    }

    sec1, oof = section_oof_reconfirm(feats_full, ids, y, folds, ids_arr)
    results["oof_reconfirm"] = sec1
    results["audit_q1_overlap"] = section_q1(feats_full, ids, y, oof, vocab, hc)
    results["audit_q2_heavy_users"] = section_q2(feats_full, ids, y, folds, oof, ids_arr)
    results["audit_q3_short_window"] = section_q3(feats_variants, ids, y, folds, ids_arr,
                                                  variant_info)
    results["strata_head_torso_tail"] = section_strata(feats_full, ids, y, oof, ids_arr, hc)
    results["drift"] = section_drift(feats_full, feats_variants["lastmonth"], ids, y, folds,
                                     oof, ids_arr)
    results["power"] = section_power(feats_full, ids, y, folds, oof, ids_arr, sec1)
    results["meta"]["runtime_seconds"] = round(time.time() - t0, 1)

    out = common.RESULTS_DIR / "validation_stage_a.json"
    common.write_json(out, results)
    log(f"wrote {out} (runtime {results['meta']['runtime_seconds']}s)")

    # console summary
    log("== summary ==")
    for m in MODELS:
        pm = sec1["models"][m]
        log(f"  {m}: OOF AUC {pm['oof']['roc_auc']:.4f} | in-sample {pm['in_sample_auc']:.4f}")
    for pair, d in sec1["comparisons"].items():
        log(f"  {pair}: ΔAUC {d['roc_auc']['delta']:+.4f} "
            f"[{d['roc_auc']['ci_low']:+.4f}, {d['roc_auc']['ci_high']:+.4f}] "
            f"SE {d['roc_auc']['se']:.4f} MDE80 {d['roc_auc']['mde80']:.4f}")


if __name__ == "__main__":
    main()
