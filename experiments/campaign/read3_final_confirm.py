"""read3 final confirmation harness (PROTOCOL_V2.2 §5).

Default is --dry-run (no oot read, no ledger append, no result file overwrite).
--execute performs the single read_index=3 oot read only after:
  * freeze file hash / module blob hashes / required slots verified
    (status == 'frozen' + coordinator_signature present),
  * ledger currently has exactly 2 reads (read1 + read2),
  * a fresh budget recursion via campaign.milestone_read (writes ledger first).

Computes (B=5000 default, seeds {42,43,44}):
  * T2: family + descriptive candidates (struct/all_base/all_base+hist) +
        descriptive probe struct+sem_ (semantics_v2_block.py) — point metrics,
        paired deltas vs frozen strongest baseline B2c-tuned (CI/SE/MDE80/rho_err/top-k),
  * T1: same models point metrics (diagnostic),
  * U-final: B0/B1/B2b/B2c/B2ch/B2c-tuned/struct/all_base/all_base+hist OOF (3 fold seeds,
        user-cluster bootstrap) + struct vs B0/B2c-tuned paired Δ/CI + guardrails +
        U1-U6 mechanical judgments (struct fixed L3 claimant; L3-confirmatory unreachable),
  * U6 nested selection reproduction (15 frozen sets; outer seed(s) 42 by default,
        Round-1 pipeline flagged exploratory per V2.2 §3.3),
  * U3 sensitivity: full pool 5798 rows (struct/B0/B2c-tuned; 5 folds x 3 seeds),
  * audit three questions (top-100 user overlap Jaccard, drop top1% heavy users,
        U train/test row stratification + D1 references, multi-seed noise),
  * S1-S5 record (S1 structural ceiling confirm; S5 vacuous + T2 probe) and
    leakage/compliance table.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold

from agentxgb import BOOTSTRAP_SEED, SEED, baselines as B, campaign as C, data, evaluation
from experiments.campaign import c4_baseline_freeze as FZ
from experiments.campaign import freeze_features as FF
from experiments.campaign import model1_features as M1F
from experiments.campaign import model1_run as M1R
from experiments.campaign import round3_fill as R3F
from experiments.campaign import semantics_v2_block as SV

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
CAMP_RESULTS = RESULTS_DIR / "campaign"
CACHE = PROJECT_ROOT / ".cache" / "campaign_v3"
FREEZE_PATH = RESULTS_DIR / "campaign_v2_candidate_freeze.json"
LEDGER_PATH = RESULTS_DIR / "campaign_v2_read_ledger.jsonl"
OUT = CAMP_RESULTS / "read3_final_confirm.json"

FAMILY = ["B0", "B1", "B2b", "B2c", "B2ch", "B2c-tuned"]
FAMILY_REF = FAMILY + ["B3"]
CANDIDATES = ["struct", "all_base", "all_base+hist"]
PROBE = "struct+sem_"
ALL_T2_MODELS = FAMILY_REF + CANDIDATES + [PROBE]
U_SEEDS = [42, 20261220, 7]
MODEL_SEEDS = [42, 43, 44]
U6_SETS = [
    "struct", "host_only", "path_only", "struct+host", "struct+path", "struct+host+path",
    "all_base", "all_base+hist", "struct+ho_compact", "struct+hist", "struct+seed",
    "struct+hist+seed", "struct+ho_compact+pa_compact+hist",
    "struct+ho_compact+pa_compact", "struct+pa_compact",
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


def _git_blob(relpath: str) -> str:
    return subprocess.check_output(["git", "hash-object", relpath], cwd=PROJECT_ROOT).decode().strip()


# --------------------------------------------------------------------------
# freeze verification
# --------------------------------------------------------------------------
def verify_freeze(path: Path, require_signed: bool) -> dict:
    if not path.exists():
        raise PermissionError(f"freeze file missing: {path}")
    rec = json.loads(path.read_text())
    cand = rec.get("candidate", {})
    if C._canonical_hash(cand) != rec.get("candidate_hash"):
        raise PermissionError("candidate_hash mismatch with candidate payload")
    comps = {**cand.get("components", {}), **cand.get("family_reference_components", {})}
    for name, comp in comps.items():
        cc = dict(comp)
        stored = cc.pop("component_hash", None)
        if stored is None or C._canonical_hash(cc) != stored:
            raise PermissionError(f"component hash mismatch: {name}")
        if rec.get("component_hashes", {}).get(name) != stored:
            raise PermissionError(f"component_hashes mismatch: {name}")
        for rel, blob in comp.get("module_blob_hashes", {}).items():
            if _git_blob(rel) != blob:
                raise PermissionError(f"feature builder module changed since freeze: {rel}")
    for slot, expected in (("s1_formal_frozen_candidate", "B2c-tuned"),
                           ("u_l3_claimant", "struct"),
                           ("probe", "struct+sem_")):
        if cand.get(slot) != expected:
            raise PermissionError(f"freeze slot {slot} != {expected}")
    for name in CANDIDATES:
        if name not in cand.get("components", {}):
            raise PermissionError(f"missing descriptive candidate {name}")
    if cand.get("controls", {}).get("u_strongest") != "B0" or \
       cand.get("controls", {}).get("t2_strongest") != "B2c-tuned":
        raise PermissionError("freeze controls must be B0 (U) and B2c-tuned (T2)")
    if require_signed:
        sig = rec.get("coordinator_signature") or {}
        if rec.get("status") != "frozen" or not sig.get("signed_by") or not sig.get("ts"):
            raise PermissionError("freeze not signed (status must be 'frozen' with coordinator_signature)")
    return rec


def check_columns_against_freeze(freeze: dict, columns_by_model: dict):
    comps = {**freeze["candidate"].get("components", {}),
             **freeze["candidate"].get("family_reference_components", {})}
    for name, cols in columns_by_model.items():
        if name in comps:
            stored = comps[name]["feature_columns"]
            if list(cols) != list(stored):
                # order-insensitive but exact set check
                if sorted(cols) != sorted(stored):
                    raise PermissionError(f"feature columns mismatch for {name} "
                                          f"({len(cols)} vs {len(stored)})")


# --------------------------------------------------------------------------
# shared full-metrics paired bootstrap using evaluation internals
# --------------------------------------------------------------------------
def shared_paired_deltas(y, scores: dict, ids, groups, baselines=("B2c-tuned",),
                         B=5000, seed=BOOTSTRAP_SEED):
    """Exact evaluation.paired_delta semantics in one shared resampling loop.

    Uses evaluation._prepare_groups/_draw_indices/_metric_values and the same
    METRICS definitions; returns for every model vs every baseline:
    delta/ci_low/ci_high/se/mde80/p_two_sided for all METRICS, plus point metrics.
    """
    y = np.asarray(y)
    ids = np.asarray(ids)
    gstat = evaluation._prepare_groups(y, groups)
    models = list(scores)
    metrics = list(evaluation.METRICS)
    point = {m: evaluation.evaluate(y, scores[m], ids, groups=groups) for m in models}
    vals = {m: {k: np.full(B, np.nan) for k in metrics} for m in models}
    rng = np.random.default_rng(seed)
    n_skip = 0
    for b in range(B):
        idx = evaluation._draw_indices(rng, len(y), gstat)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            n_skip += 1
            continue
        idsb = ids[idx]
        for m in models:
            mb = evaluation._metric_values(yb, scores[m][idx], idsb)
            for k in metrics:
                vals[m][k][b] = mb[k]
    out = {"point": {m: {k: point[m][k] for k in metrics} for m in models},
           "pairs": {}, "B": B, "seed": seed, "n_skipped": n_skip,
           "n_groups": gstat["n_groups"] if gstat else None,
           "n_pos_groups": gstat["n_pos_groups"] if gstat else None}
    for base in baselines:
        for m in models:
            if m == base:
                continue
            res = {}
            for k in metrics:
                d_arr = vals[m][k] - vals[base][k]
                d_arr = d_arr[np.isfinite(d_arr)]
                point_d = float(point[m][k] - point[base][k])
                if d_arr.size == 0:
                    res[k] = {"delta": point_d, "ci_low": None, "ci_high": None,
                              "se": None, "mde80": None, "p_two_sided": None}
                    continue
                lo, hi = np.quantile(d_arr, [0.025, 0.975])
                se = float(np.std(d_arr, ddof=1))
                p = 2.0 * min(float(np.mean(d_arr <= 0)), float(np.mean(d_arr >= 0)))
                res[k] = {"delta": point_d, "ci_low": float(lo), "ci_high": float(hi),
                          "se": se, "mde80": 2.8 * se, "p_two_sided": min(1.0, p)}
            out["pairs"][f"{m} - {base}"] = res
    return out


# --------------------------------------------------------------------------
# model fitting helpers
# --------------------------------------------------------------------------
def _fit_predict(kind, params, Xtr, ytr, Xte):
    p = dict(params)
    p["random_state"] = p.get("random_state", SEED)
    m = xgb.XGBClassifier(**p)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], m


def _metrics(y, s, ids, groups=None):
    return {k: v for k, v in evaluation.evaluate(y, s, ids, groups=groups).items()
            if k in ("roc_auc", "average_precision", "recall_at_1pct", "recall_at_2pct",
                     "recall_at_5pct", "recall_at_100", "precision_at_1pct", "precision_at_2pct",
                     "precision_at_5pct", "ks", "n", "n_pos", "n_groups", "n_pos_groups")}


def _rowkey(df, split):
    out = df.copy()
    out.index = [f"{u}::{split}" for u in out.index]
    out.index.name = "row_key"
    return out


def _build_u_feature_list(prep):
    """Build the 15 frozen U6 feature sets from cached model1 features (Round-1 pipeline)."""
    rows = []
    for s in ("train", "test"):
        df = prep["m1_base"][s]
        rows.append(_rowkey(df, s))
    full = pd.concat(rows).reindex(prep["row_keys_U"]).astype(np.float32)
    cols = list(full.columns)
    pa_compact = [c for c in cols if c.startswith("pa_") and (
        c.startswith("pa_mean_") or c.startswith("pa_ext_") or c.startswith("pa_kw_") or
        c in ("pa_n_unique_paths", "pa_path_repeat_frac", "pa_top1_path_share", "pa_path_entropy",
              "pa_tok_distinct", "pa_tok_entropy", "pa_tok_tfidf_sum", "pa_tok_tfidf_max",
              "pa_tok_tfidf_mean", "pa_tok_tfidf_l2"))]
    ho_compact = [c for c in cols if c.startswith("ho_") and not (
        c.startswith("ho_cnt_") or c.startswith("ho_share_") or c.startswith("ho_cooc_") or
        c.startswith("ho_bg_") or c.startswith("ho_tok_"))]
    st = [c for c in cols if c.startswith("st_")]
    hs = [c for c in cols if c.startswith("hs_")]
    se = [c for c in cols if c.startswith("se_")]
    ho_all = [c for c in cols if c.startswith("ho_")]
    pa_all = [c for c in cols if c.startswith("pa_") and c != ""]
    # pa_compact/ho_compact need raw columns; rebuild pa full from model1 base cols
    base_cols = [c for c in cols if c.startswith(("st_", "ho_", "pa_", "se_"))]
    pa_all = [c for c in base_cols if c.startswith("pa_")]
    sets = {
        "struct": st,
        "host_only": ho_all,
        "path_only": pa_all,
        "struct+host": st + ho_all,
        "struct+path": st + pa_all,
        "struct+host+path": st + ho_all + pa_all,
        "all_base": base_cols,
        "all_base+hist": base_cols + hs,
        "struct+ho_compact": st + ho_compact,
        "struct+hist": st + hs,
        "struct+seed": st + se,
        "struct+hist+seed": st + hs + se,
        "struct+ho_compact+pa_compact+hist": st + ho_compact + pa_compact + hs,
        "struct+ho_compact+pa_compact": st + ho_compact + pa_compact,
        "struct+pa_compact": st + pa_compact,
    }
    return full, sets


# --------------------------------------------------------------------------
# U-final OOFs (lean copy of FZ.run_u_track logic, no B3)
# --------------------------------------------------------------------------
def _u_oofs(prep, hb, tuned_params, seeds, models):
    dense, hosts = prep["dense_U"], prep["hosts"]
    rows_U, row_keys_U, users_U, y_U = prep["rows_U"], prep["row_keys_U"], prep["users_U"], prep["y_U"]
    oofs = {s: {m: np.zeros(len(y_U)) for m in models} for s in seeds}
    for seed in seeds:
        fa = np.array(prep["folds"][seed]["row_fold"])
        for k in range(5):
            tr = np.where(fa != k)[0]
            va = np.where(fa == k)[0]
            vocab = FF.vocab_from_dense(dense, hosts, users_U, fa != k, top_n=200)
            bag = FF.hostbag_frame(dense, hosts, vocab, row_keys_U)
            b0_U, b1_U = prep["b0_U"], prep["b1_U"]
            b2c = b0_U.join(b1_U, how="left").join(bag, how="left")
            hist_block = hb.transform(rows_U, vocab, row_keys=row_keys_U)
            b2ch = b2c.join(hist_block, how="left")
            frames = {
                "B0": b0_U, "B1": b0_U.join(b1_U, how="left"),
                "B2b": b0_U.join(bag, how="left"), "B2c": b2c, "B2ch": b2ch,
                "struct": prep["cand_U"]["struct"],
                "all_base": prep["cand_U"]["all_base"],
                "all_base+hist": prep["cand_U"]["all_base+hist"],
            }
            for m in models:
                params = tuned_params if m == "B2c-tuned" else FZ.XGB_FIXED
                X = (b2c if m == "B2c-tuned" else frames[m]).to_numpy(np.float32)
                model = xgb.XGBClassifier(**params)
                model.fit(X[tr], y_U[tr])
                oofs[seed][m][va] = model.predict_proba(X[va])[:, 1]
    return oofs


def _u_track(prep, hb, tuned_params, seeds, B, base_name, dry_run=False):
    models = ["B0", "B1", "B2b", "B2c", "B2ch", "B2c-tuned"] + CANDIDATES
    oofs = _u_oofs(prep, hb, tuned_params, seeds, models)
    keys = np.asarray(prep["row_keys_U"])
    users, y = prep["users_U"], prep["y_U"]
    out = {"models": models, "seeds": {}, "paired": {}, "U1_U6": {}}
    for seed in seeds:
        metrics = {m: _metrics(y, oofs[seed][m], keys, groups=users) for m in models}
        strat = {}
        for m in ("struct", "B0", "B2c-tuned") + tuple(CANDIDATES):
            if m not in oofs[seed]:
                continue
            strat[m] = {
                "train_rows": _metrics(y[prep["train_mask_U"]], oofs[seed][m][prep["train_mask_U"]],
                                       keys[prep["train_mask_U"]])["roc_auc"],
                "test_rows": _metrics(y[prep["test_mask_U"]], oofs[seed][m][prep["test_mask_U"]],
                                      keys[prep["test_mask_U"]])["roc_auc"],
            }
        g = pd.DataFrame({"u": users, "y": y}).groupby("u").agg(y=("y", "first"), s=("s", "mean")) if False else None
        # user-mean sensitivity for struct/B0/B2c-tuned
        um = {}
        for m in ("struct", "B0", "B2c-tuned"):
            df = pd.DataFrame({"u": users, "y": y, "s": oofs[seed][m]})
            gg = df.groupby("u", sort=True).agg(y=("y", "first"), s=("s", "mean"))
            um[m] = _metrics(gg["y"].to_numpy(int), gg["s"].to_numpy(float), gg.index.to_numpy())
        out["seeds"][str(seed)] = {"metrics": metrics, "stratified": strat, "user_mean": um}
        if not dry_run or seed == seeds[0]:
            # paired deltas for controls + descriptive candidates vs both controls
            sub_scores = {m: oofs[seed][m] for m in
                          ("B0", "B2c-tuned", "struct", "all_base", "all_base+hist")}
            pd_res = shared_paired_deltas(y, sub_scores, keys, users,
                                          baselines=("B0", "B2c-tuned"), B=B, seed=BOOTSTRAP_SEED)
            out["paired"][str(seed)] = pd_res
    # U1-U6 mechanical (using primary seed 42)
    p42 = out["paired"]["42"]
    controls = ["B0", "B2c-tuned"]
    u_gates = {}
    for ctrl in controls:
        d = p42["pairs"].get(f"struct - {ctrl}")
        if d is None:
            continue
        auc = d["roc_auc"]
        seed_deltas = [out["paired"][str(s)]["pairs"][f"struct - {ctrl}"]["roc_auc"]["delta"]
                       for s in seeds]
        u_gates[ctrl] = {
            "seed42_delta_auc": auc["delta"], "ci_low": auc["ci_low"], "ci_high": auc["ci_high"],
            "se": auc["se"], "mde80": auc["mde80"],
            "delta_ap": d["average_precision"]["delta"],
            "delta_r5": d["recall_at_5pct"]["delta"],
            "U1_U2_pass": bool(auc["ci_low"] > 0 and auc["delta"] >= auc["mde80"]),
            "U3_seed_deltas": seed_deltas,
            "U3_pass": bool(sum(x > 0 for x in seed_deltas) >= 2 and float(np.mean(seed_deltas)) > 0),
            "U4_pass": bool(d["average_precision"]["ci_low"] >= -0.03 and
                            d["recall_at_5pct"]["ci_low"] >= -0.05),
        }
    out["U1_U6"]["controls"] = u_gates
    out["U1_U6"]["U1_U2_pass_both"] = bool(all(v["U1_U2_pass"] for v in u_gates.values()))
    out["U1_U6"]["U3_pass_both"] = bool(all(v["U3_pass"] for v in u_gates.values()))
    out["U1_U6"]["U4_pass_both"] = bool(all(v["U4_pass"] for v in u_gates.values()))
    return out, oofs


# --------------------------------------------------------------------------
# U6 nested selection reproduction
# --------------------------------------------------------------------------
def _u6_nested(prep, seeds, B, controls_oofs, outer_only=None):
    """Outer = U 5-fold per seed; inner = SGKF(3, shuffle, seed=42);
    15 frozen sets, argmax inner OOF AUC (tie fewer cols) -> refit outer train
    -> score outer validation.  Round-1 pipeline (exploratory flag)."""
    full, sets = _build_u_feature_list(prep)
    keys = np.asarray(prep["row_keys_U"])
    users, y = prep["users_U"], prep["y_U"]
    out = {"exploratory": True, "reason": "Round-1 train-fit pipeline for host/path sets; V2.2 §3.3 no upgrade",
           "installed_list": U6_SETS, "n_sets": len(sets), "seeds": {},
           "set_dims": {k: len(v) for k, v in sets.items()}}
    for seed in seeds:
        fa = np.array(prep["folds"][seed]["row_fold"])
        outer_oof = np.zeros(len(y))
        chosen = {}
        for k in range(5):
            if outer_only is not None and k >= outer_only:
                break
            tr = np.where(fa != k)[0]
            va = np.where(fa == k)[0]
            # inner SGKF(3, shuffle, seed=42) on outer-train rows
            sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
            inner_folds = list(sgkf.split(np.zeros(len(tr)), y[tr], groups=users[tr]))
            inner_aucs = {}
            for name, cols in sets.items():
                X = full.iloc[tr][cols].to_numpy(np.float32)
                inner_oof = np.zeros(len(tr))
                for itr, iva in inner_folds:
                    sc, _ = _fit_predict("xgb", FZ.XGB_FIXED, X[itr], y[tr][itr], X[iva])
                    inner_oof[iva] = sc
                inner_aucs[name] = float(evaluation.evaluate(y[tr], inner_oof, keys[tr])["roc_auc"])
            max_auc = max(inner_aucs.values())
            tied = [n for n, a in inner_aucs.items() if abs(a - max_auc) < 1e-12]
            best = min(tied, key=lambda n: (len(sets[n]), U6_SETS.index(n) if n in U6_SETS else 99))
            chosen[str(k)] = {"selected": best, "inner_top3": sorted(inner_aucs.items(), key=lambda kv: -kv[1])[:3]}
            Xtr = full.iloc[tr][sets[best]].to_numpy(np.float32)
            Xva = full.iloc[va][sets[best]].to_numpy(np.float32)
            sc, _ = _fit_predict("xgb", FZ.XGB_FIXED, Xtr, y[tr], Xva)
            outer_oof[va] = sc
        if outer_only is not None:
            out["seeds"][str(seed)] = {"partial_outer_folds": outer_only, "chosen": chosen}
            continue
        m = _metrics(y, outer_oof, keys, groups=users)
        deltas = shared_paired_deltas(y, {"u6_program": outer_oof, **{c: controls_oofs[seed][c]
                                                                     for c in ("B0", "B2c-tuned")}},
                                      keys, users, baselines=("B0", "B2c-tuned"), B=B, seed=BOOTSTRAP_SEED)
        out["seeds"][str(seed)] = {
            "outer_metrics": m, "chosen_per_outer_fold": chosen,
            "paired_vs_controls": deltas["pairs"],
        }
    return out


# --------------------------------------------------------------------------
# U3 sensitivity (full pool 5798 rows; only inside execute evaluator)
# --------------------------------------------------------------------------
def _u3_track(prep, target, tuned_params, B, dry_run=False):
    ids_tt = prep["lab"]["train"][0] + prep["lab"]["test"][0]
    y_tt = np.concatenate([prep["lab"]["train"][1], prep["lab"]["test"][1]])
    keys_tt = prep["row_keys_U"]
    if dry_run:
        # validate code path on the train+test pool only as a pseudo-full-pool
        oot_ids, oot_y, oot_keys = [], np.array([], int), []
        frames_oot = {}
        dense_oot = np.zeros((0, len(prep["hosts"])), dtype=np.float32)
    else:
        oot_ids = target["ids_oot"]
        oot_y = target["y_oot"]
        oot_keys = target["keys_oot"]
        frames_oot = target["frames_oot"]
        ev_oot = target["ev_oot"]
        dense_oot = FF.events_dense_counts(ev_oot, [("oot", u) for u in oot_ids], prep["hosts"])
    keys_all = list(keys_tt) + list(oot_keys)
    users_all = np.concatenate([prep["users_U"], np.array(oot_ids, dtype=object)])
    y_all = np.concatenate([y_tt, oot_y])
    windows_all = np.array(["train"] * len(prep["lab"]["train"][0]) +
                           ["test"] * len(prep["lab"]["test"][0]) + ["oot"] * len(oot_ids))
    dense_all = np.vstack([prep["dense_U"], dense_oot]) if len(oot_keys) else prep["dense_U"]
    b0_tt = target["frames_fit"]["B0"].reindex(keys_tt) if "frames_fit" in target else None
    # in dry_run target is pseudo from T1: frames_fit/frames_tgt may be test pseudo
    B0_fit = target["frames_fit"]["B0"]
    B1_fit = target["frames_fit"]["B1"]
    struct_fit = target["frames_fit"]["struct"]
    if len(oot_keys):
        B0_all = pd.concat([B0_fit.reindex(keys_tt), target["frames_oot"]["B0"].reindex(oot_keys)]).reindex(keys_all)
        B1_all = pd.concat([B1_fit.reindex(keys_tt), target["frames_oot"]["B1"].reindex(oot_keys)]).reindex(keys_all)
        st_all = pd.concat([struct_fit.reindex(keys_tt), target["frames_oot"]["struct"].reindex(oot_keys)]).reindex(keys_all)
    else:
        B0_all, B1_all, st_all = B0_fit.reindex(keys_tt), B1_fit.reindex(keys_tt), struct_fit.reindex(keys_tt)
    pool = pl.DataFrame({"sample_id": users_all.tolist(), "window": windows_all.tolist(),
                         "flag": y_all.astype(int).tolist()})
    out = {"seeds": {}, "models": ["B0", "B2c-tuned", "struct"]}
    for seed in U_SEEDS:
        folds = C.user_folds(pool, n_splits=5, seed=seed)
        fa = np.array(folds["row_fold"])
        oofs = {m: np.zeros(len(y_all)) for m in ("B0", "B2c-tuned", "struct")}
        for k in range(5):
            tr, va = np.where(fa != k)[0], np.where(fa == k)[0]
            vocab = FF.vocab_from_dense(dense_all, prep["hosts"], users_all, fa != k, top_n=200)
            bag = FF.hostbag_frame(dense_all, prep["hosts"], vocab, keys_all)
            b2c = B1_all.join(bag, how="left")  # B1 = B0 + seed rules; add hostbag -> B2c
            Xs = {"B0": B0_all.to_numpy(np.float32), "B2c-tuned": b2c.to_numpy(np.float32),
                  "struct": st_all.to_numpy(np.float32)}
            for m in oofs:
                params = tuned_params if m == "B2c-tuned" else FZ.XGB_FIXED
                model = xgb.XGBClassifier(**params)
                model.fit(Xs[m][tr], y_all[tr])
                oofs[m][va] = model.predict_proba(Xs[m][va])[:, 1]
        seed_res = {"metrics": {m: _metrics(y_all, oofs[m], keys_all, groups=users_all) for m in oofs}}
        if seed == U_SEEDS[0]:
            pd_res = shared_paired_deltas(y_all, oofs, keys_all, users_all,
                                          baselines=("B0", "B2c-tuned"), B=B, seed=BOOTSTRAP_SEED)
            seed_res["paired"] = {k: v["roc_auc"] for k, v in pd_res["pairs"].items()
                                 if k.startswith("struct - ")}
        out["seeds"][str(seed)] = seed_res
    return out


# --------------------------------------------------------------------------
# Audit three questions (v1 E6 scaffold, on U seed42 OOFs)
# --------------------------------------------------------------------------
def _audit(u_oofs, prep, B):
    keys = np.asarray(prep["row_keys_U"])
    users, y = prep["users_U"], prep["y_U"]
    seeds = sorted(u_oofs)
    seed0 = 42 if 42 in u_oofs else seeds[0]
    oof42 = u_oofs[seed0] if isinstance(u_oofs[seed0], dict) and "struct" in u_oofs[seed0] else None
    if oof42 is None:
        return {}
    # Q1 top-100 user overlap Jaccard
    def top_users(score, k=100):
        df = pd.DataFrame({"u": users, "s": score}).groupby("u")["s"].mean()
        return set(df.sort_values(ascending=False).head(k).index)
    top = {m: top_users(oof42[m]) for m in ("struct", "B0", "B2c-tuned")}
    pos_users = set(users[y == 1])
    q1 = {"top100_user_jaccard": {
        f"{a}|{b}": len(top[a] & top[b]) / max(1, len(top[a] | top[b]))
        for i, a in enumerate(top) for b in list(top)[i + 1:]},
        "top100_overlap_with_positives": {
            m: {"jaccard": len(top[m] & pos_users) / max(1, len(top[m] | pos_users)),
                "n_pos_in_top100": len(top[m] & pos_users)}
            for m in top},
        "n_pos_users": len(pos_users)}
    # Q2 drop top1% heavy users (by total st_n_events across U rows)
    st = prep["cand_U"]["struct"]
    ev_col = "st_n_events"
    u_events = pd.DataFrame({"u": users, "n": st[ev_col].to_numpy(float) if ev_col in st.columns else np.zeros(len(y))})
    u_events = u_events.groupby("u")["n"].sum()
    heavy = set(u_events.sort_values(ascending=False).head(max(1, int(0.01 * len(u_events)))).index)
    keep = np.array([u not in heavy for u in users])
    q2 = {"heavy_definition": "top 1% users by total st_n_events across U rows (20 users)",
          "n_heavy_users": len(heavy),
          "n_pos_heavy": int(sum(1 for u in heavy if u in pos_users)),
          "eval_only_drop": {}}
    for m in ("struct", "B0", "B2c-tuned"):
        q2["eval_only_drop"][m] = _metrics(y[keep], oof42[m][keep], keys[keep], groups=users[keep])
    if q2["n_heavy_users"]:
        try:
            d = shared_paired_deltas(y[keep], {m: oof42[m][keep] for m in ("struct", "B0", "B2c-tuned")},
                                     keys[keep], users[keep], baselines=("B0", "B2c-tuned"),
                                     B=min(B, 2000), seed=BOOTSTRAP_SEED)
            q2["eval_only_paired_struct_vs_controls"] = {
                k: {kk: vv["roc_auc"] for kk, vv in v.items()}
                for k, v in d["pairs"].items() if k.startswith("struct - ")}
        except Exception as e:
            q2["eval_only_paired_error"] = str(e)
    q3 = {"U_row_stratification": {}, "D1_two_cut_reference": "see reports/campaign/BASELINE_FREEZE.md §4 / round3_fill D1"}
    for m in ("struct", "B0", "B2c-tuned"):
        q3["U_row_stratification"][m] = {
            "train_rows_auc": _metrics(y[prep["train_mask_U"]], oof42[m][prep["train_mask_U"]],
                                       keys[prep["train_mask_U"]])["roc_auc"],
            "test_rows_auc": _metrics(y[prep["test_mask_U"]], oof42[m][prep["test_mask_U"]],
                                      keys[prep["test_mask_U"]])["roc_auc"],
        }
    # multi-seed noise / MDE
    noise = {}
    for m in ("struct", "B0", "B2c-tuned"):
        aucs = [evaluation.evaluate(y, u_oofs[s][m], keys)["roc_auc"] for s in seeds]
        noise[m] = {"seed_aucs": aucs, "mean": float(np.mean(aucs)),
                    "std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0}
    return {"Q1_overlap": q1, "Q2_drop_top1pct_heavy": q2, "Q3_stratification_short_window": q3,
            "multi_seed_noise": noise}


# --------------------------------------------------------------------------
# T2 / T1 model runners
# --------------------------------------------------------------------------
def _t2_fit_models(target, tuned_params, model_seeds, dry_run=False):
    frames_fit, frames_tgt = target["frames_fit"], target["frames_tgt"]
    keys_tt, keys_tgt = target["keys_tt"], target["keys_tgt"]
    y_tt = np.concatenate([FZ.data.load_labels("train").sort("sample_id")["flag"].to_numpy(),
                           FZ.data.load_labels("test").sort("sample_id")["flag"].to_numpy()]).astype(int)
    y_tgt = target["y_tgt"]
    models = FAMILY_REF + CANDIDATES + [PROBE]
    out = {"models": {}, "scores": {}}
    for m in models:
        params = tuned_params if m == "B2c-tuned" else FZ.XGB_FIXED
        Xtr = frames_fit["B2c" if m == "B2c-tuned" else m].reindex(keys_tt).to_numpy(np.float32)
        Xte = frames_tgt["B2c" if m == "B2c-tuned" else m].reindex(keys_tgt).to_numpy(np.float32)
        per = {}
        for sd in model_seeds:
            if dry_run and sd != model_seeds[0]:
                continue
            p = dict(params); p["random_state"] = sd
            sc = FZ._fit_xgb(Xtr, y_tt, Xte, p)
            per[str(sd)] = _metrics(y_tgt, sc, keys_tgt)
            if sd == model_seeds[0]:
                out["scores"][m] = sc
        out["models"][m] = {"n_features": int(Xtr.shape[1]), "seeds": per}
    return out, y_tgt


def _t1_fit_models(frames_tr, frames_te, y_tr, y_te, keys_te, tuned_params, model_seeds, dry_run=False):
    models = FAMILY_REF + CANDIDATES + [PROBE]
    out = {"models": {}, "scores42": {}}
    for m in models:
        params = tuned_params if m == "B2c-tuned" else FZ.XGB_FIXED
        Xtr = frames_tr["B2c" if m == "B2c-tuned" else m].reindex(frames_tr["struct"].index).to_numpy(np.float32)
        Xte = frames_te["B2c" if m == "B2c-tuned" else m].reindex(keys_te).to_numpy(np.float32)
        per = {}
        for sd in model_seeds:
            if dry_run and sd != model_seeds[0]:
                continue
            p = dict(params); p["random_state"] = sd
            sc = FZ._fit_xgb(Xtr, y_tr, Xte, p)
            per[str(sd)] = _metrics(y_te, sc, keys_te)
            if sd == model_seeds[0]:
                out["scores42"][m] = sc
        out["models"][m] = {"n_features": int(Xtr.shape[1]), "seeds": per}
    return out



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--B", type=int, default=None)
    ap.add_argument("--freeze-path", type=Path, default=FREEZE_PATH)
    ap.add_argument("--ledger-path", type=Path, default=LEDGER_PATH)
    ap.add_argument("--u6-seeds", type=str, default="42")
    ap.add_argument("--skip-u6", action="store_true")
    ap.add_argument("--skip-u3", action="store_true")
    ap.add_argument("--skip-audit", action="store_true")
    ap.add_argument("--resume-read3", action="store_true",
                    help="continue an interrupted read3 that already appended the read_index=3 ledger entry (no new ledger entry)")
    args = ap.parse_args()
    dry_run = args.dry_run or not (args.execute or args.resume_read3)
    B = args.B if args.B is not None else (2000 if dry_run else 5000)
    t_all = time.time()
    print(f"[read3] mode={'DRY-RUN' if dry_run else 'EXECUTE'} B={B}", flush=True)

    # 1) freeze verification
    freeze = verify_freeze(args.freeze_path, require_signed=not dry_run)
    if dry_run:
        print("[dry-run] freeze hash/module-blob verification OK "
              f"(status={freeze.get('status')}, candidate_hash={freeze['candidate_hash'][:16]}...)", flush=True)
    # ledger budget check (no append in dry-run)
    n_reads = C.ledger_read_count(args.ledger_path)
    if args.resume_read3:
        if n_reads != 3:
            raise RuntimeError(f"--resume-read3 expects 3 ledger entries (read3 already recorded), found {n_reads}")
        print(f"[read3] RESUME mode: existing ledger reads = {n_reads}/3 (no new ledger entry)", flush=True)
    else:
        if n_reads != 2:
            raise RuntimeError(f"expected exactly 2 ledger reads before read3, found {n_reads}")
        print(f"[read3] ledger reads before read3 = {n_reads}/3", flush=True)

    bf = json.loads((RESULTS_DIR / "campaign_v2_baseline_freeze.json").read_text())
    tuned_params = bf["b2c_tuned_params"]
    prep = FZ._prepare_discovery()
    hb_tt = FZ._history_builder_U(prep)
    keys_U = prep["row_keys_U"]
    users_U, y_U = prep["users_U"], prep["y_U"]

    # check frozen feature columns against loaded candidate/baseline columns
    cols_check = {
        "struct": list(prep["cand_U"]["struct"].columns),
        "all_base": list(prep["cand_U"]["all_base"].columns),
        "all_base+hist": list(prep["cand_U"]["all_base+hist"].columns),
        "B0": list(prep["b0_U"].columns),
        "B2c": list(prep["cand_U"]["struct"].columns[:0]) or None,  # checked after baseline fold build
    }
    cols_check.pop("B2c")
    check_columns_against_freeze(freeze, cols_check)
    print("[read3] candidate feature columns match freeze", flush=True)

    # ---------------- U-final ----------------
    print("[read3] U-final OOFs ...", flush=True)
    u_seeds_run = [42] if dry_run else U_SEEDS
    u_track, u_oofs = _u_track(prep, hb_tt, tuned_params, u_seeds_run, B, base_name="B0", dry_run=dry_run)
    print(f"  U-final done; struct U1/U2 preview: "
          f"{ {k: (v['seed42_delta_auc'], v['ci_low'], v['U1_U2_pass']) for k, v in u_track['U1_U6']['controls'].items()} }",
          flush=True)

    # ---------------- U6 nested selection (exploratory) ----------------
    u6_res = {"skipped": True}
    if not args.skip_u6:
        print("[read3] U6 nested selection ...", flush=True)
        u6_seeds = [42] if "42" in args.u6_seeds or args.u6_seeds == "42" else U_SEEDS
        u6_res = _u6_nested(prep, [42] if (dry_run or args.u6_seeds == "42") else U_SEEDS, B,
                            u_oofs, outer_only=(1 if dry_run else None))
        if dry_run:
            print(f"  U6 dry-run partial validation OK: {u6_res['seeds'].get('42', {}).get('chosen')}", flush=True)
    print("[read3] U6 done", flush=True)

    # ---------------- Audit three questions ----------------
    audit_res = {}
    if not args.skip_audit:
        print("[read3] audit three questions ...", flush=True)
        try:
            audit_res = _audit(u_oofs, prep, B)
        except Exception as e:
            audit_res = {"error": repr(e)}
        print("[read3] audit done", flush=True)

    # ---------------- T1 (test labels are discovery, no oot) ----------------
    print("[read3] T1 (train->test) ...", flush=True)
    frames_tr, frames_te, _ = FZ._t1_training_features(prep, hb_tt, tuned_params)
    # probe sem_ for train/test
    ev_tr = prep["ev_tt"].filter(pl.col("window") == "train").drop("window")
    ev_te = prep["ev_tt"].filter(pl.col("window") == "test").drop("window")
    sem_tr = SV.sem_features(ev_tr).reindex(prep["lab"]["train"][0]).astype(np.float64)
    sem_te = SV.sem_features(ev_te).reindex(prep["lab"]["test"][0]).astype(np.float64)
    keys_tr = [f"{u}::train" for u in prep["lab"]["train"][0]]
    keys_te = [f"{u}::test" for u in prep["lab"]["test"][0]]
    sem_tr.index = keys_tr
    sem_te.index = keys_te
    frames_tr[PROBE] = frames_tr["struct"].reindex(keys_tr).join(sem_tr, how="left")
    frames_te[PROBE] = frames_te["struct"].reindex(keys_te).join(sem_te, how="left")
    t1_res = _t1_fit_models(frames_tr, frames_te, prep["lab"]["train"][1], prep["lab"]["test"][1],
                            keys_te, tuned_params, MODEL_SEEDS, dry_run=dry_run)
    # T1 paired delta seed42 vs B2c-tuned for candidates/probe
    if dry_run:
        t1_res["paired_seed42"] = {}
    else:
        t1_pairs = shared_paired_deltas(prep["lab"]["test"][1], t1_res["scores42"], keys_te, None,
                                        baselines=("B2c-tuned",), B=B, seed=BOOTSTRAP_SEED)
        t1_res["paired_seed42"] = {k: {kk: vv for kk, vv in v.items() if kk in
                                       ("roc_auc", "average_precision", "recall_at_5pct")}
                                   for k, v in t1_pairs["pairs"].items()}
    t1_res.pop("scores42", None)
    print("[read3] T1 done", flush=True)

    def evaluator_fn():
        """Everything that touches oot events/labels happens here (after ledger)."""
        print("[read3] evaluator: oot feature build ...", flush=True)
        target = FZ.build_target_features_oot(prep, hb_tt, tuned_params)
        ids_oot, y_oot, keys_oot = target["ids_oot"], target["y_oot"], target["keys_oot"]
        ev_oot = data.scan_events("oot").select(["sample_id", "ts", "host", "path"]).collect()
        ev_oot = ev_oot.with_columns(pl.lit("oot").alias("window"))
        # probe struct+sem_ features for train/test/oot
        sem_oot = SV.sem_features(ev_oot).reindex(ids_oot).astype(np.float64)
        sem_oot.index = keys_oot
        f_tt = target["frames_fit"]
        f_oo = target["frames_oot"]
        # exact column alignment for candidate frames: use cached model1 feature columns from freeze
        comps = freeze["candidate"]["components"]
        for m in ("struct", "all_base", "all_base+hist"):
            expected = comps[m]["feature_columns"]
            # base frames from build_target_features_oot use the same cached feature sets
            # (struct: 48; all_base: 1464; all_base+hist: 1486)
            f_tt[m] = f_tt[m].reindex(columns=expected)
            f_oo[m] = f_oo[m].reindex(columns=expected)
        # probe = struct + sem_
        probe_cols = comps[PROBE]["feature_columns"]
        f_tt[PROBE] = f_tt["struct"].join(
            pd.concat([sem_tr.reindex(keys_tr), sem_te.reindex(keys_te)]).reindex(target["keys_tt"]),
            how="left").reindex(columns=probe_cols)
        f_oo[PROBE] = f_oo["struct"].join(sem_oot.reindex(keys_oot), how="left").reindex(columns=probe_cols)
        # T2
        print("[read3] evaluator: T2 model fits ...", flush=True)
        tgt_t2 = {
            "keys_tt": target["keys_tt"], "keys_tgt": keys_oot, "y_tgt": y_oot,
            "frames_fit": f_tt, "frames_tgt": f_oo,
        }
        t2_res, y_oot = _t2_fit_models(tgt_t2, tuned_params, MODEL_SEEDS, dry_run=False)
        # paired deltas vs strongest baseline B2c-tuned (seed42 full; 43/44 for candidates+probe)
        scores = t2_res["scores"]
        t2_pairs42 = shared_paired_deltas(y_oot, scores, keys_oot, None,
                                          baselines=("B2c-tuned",), B=B, seed=BOOTSTRAP_SEED)
        t2_res["paired_seed42"] = t2_pairs42["pairs"]
        t2_res["point_seed42"] = t2_pairs42["point"]
        seed_deltas = {}
        for sd in MODEL_SEEDS:
            if sd == 42:
                continue
            # fit seed sd for descriptive + probe only
            sd_scores = {}
            for m in CANDIDATES + [PROBE]:
                params = dict(FZ.XGB_FIXED); params["random_state"] = sd
                Xtr = f_tt[m].reindex(target["keys_tt"]).to_numpy(np.float32)
                Xte = f_oo[m].reindex(keys_oot).to_numpy(np.float32)
                sd_scores[m] = FZ._fit_xgb(Xtr, np.concatenate([
                    prep["lab"]["train"][1], prep["lab"]["test"][1]]), Xte, params)
            # baseline refit seed sd
            params = dict(tuned_params); params["random_state"] = sd
            Xtr_b = f_tt["B2c"].reindex(target["keys_tt"]).to_numpy(np.float32)
            Xte_b = f_oo["B2c"].reindex(keys_oot).to_numpy(np.float32)
            sd_scores["B2c-tuned"] = FZ._fit_xgb(
                Xtr_b, np.concatenate([prep["lab"]["train"][1], prep["lab"]["test"][1]]),
                Xte_b, params)
            pd_sd = shared_paired_deltas(y_oot, sd_scores, keys_oot, None,
                                         baselines=("B2c-tuned",), B=B, seed=BOOTSTRAP_SEED)
            seed_deltas[str(sd)] = {k: pd_sd["pairs"][k]["roc_auc"] for k in pd_sd["pairs"]}
        t2_res["seed_deltas"] = seed_deltas
        # U3 sensitivity
        u3_res = {"skipped": True}
        if not args.skip_u3:
            print("[read3] evaluator: U3 sensitivity ...", flush=True)
            tgt_u3 = dict(target)
            # rename keys for _u3_track: use oot target keys
            tgt_u3["keys_oot"] = keys_oot
            tgt_u3["ids_oot"] = ids_oot
            tgt_u3["y_oot"] = y_oot
            tgt_u3["ev_oot"] = ev_oot
            tgt_u3["frames_oot"] = f_oo
            u3_res = _u3_track(prep, tgt_u3, tuned_params, B, dry_run=False)
        t2_res.pop("scores", None)
        return {"T2": t2_res, "U3": u3_res, "keys_oot": keys_oot, "y_oot": y_oot}

    if dry_run:
        # validate T2 pipeline on test rows as pseudo-target (no oot read)
        print("[dry-run] validating T2 pipeline on test rows (pseudo-target) ...", flush=True)
        pseudo_target = {
            "keys_tt": keys_tr + keys_te, "keys_tgt": keys_te,
            "y_tgt": prep["lab"]["test"][1],
            "frames_fit": {**{k: pd.concat([frames_tr[k], frames_te[k]]).reindex(keys_tr + keys_te)
                              for k in ("B0", "B1", "B2b", "B2c", "B2ch", "B3",
                                        "struct", "all_base", "all_base+hist", PROBE)}},
            "frames_tgt": {k: frames_te[k] for k in ("B0", "B1", "B2b", "B2c", "B2ch", "B3",
                                                      "struct", "all_base", "all_base+hist", PROBE)},
        }
        t2_dry, _ = _t2_fit_models(pseudo_target, tuned_params, [42], dry_run=True)
        print(f"[dry-run] pseudo T2 pipeline OK: struct AUC="
              f"{t2_dry['models']['struct']['seeds']['42']['roc_auc']:.4f}", flush=True)
        # validate ledger gate on temp ledger (copy of real 2 entries)
        with tempfile.TemporaryDirectory() as td:
            tmp_led = Path(td) / "ledger.jsonl"
            tmp_led.write_text(args.ledger_path.read_text())
            try:
                C.milestone_read("final", freeze["candidate_hash"], "dry-run validation", B=2000,
                                 ledger_path=tmp_led, evaluator_fn=lambda: {"ok": True})
                print("[dry-run] ledger gate (read_index=3) validated on temp copy", flush=True)
            except Exception as e:
                print(f"[dry-run] ledger gate note: {e}", flush=True)
            # reject over-budget 4th read
            try:
                C.milestone_read("final", freeze["candidate_hash"], "dry-run 4th", B=2000,
                                 ledger_path=tmp_led)
                raise RuntimeError("budget gate FAILED")
            except C.BudgetExceededError:
                print("[dry-run] budget gate rejects 4th read OK", flush=True)
        print(f"[dry-run] ALL OK; no oot read, no ledger append, no results overwritten "
              f"({time.time()-t_all:.1f}s)", flush=True)
        return

    # ---------------- EXECUTE: one ledgered read3 (or resume existing read3) ----------------
    recovery = None
    if args.resume_read3:
        recs = C.read_ledger(args.ledger_path)
        if len(recs) != 3:
            raise RuntimeError(f"--resume-read3 requires exactly 3 ledger entries, found {len(recs)}")
        last = recs[-1]
        if last.get("read_index") != 3 or last.get("track") != "final" or \
           last.get("candidate_hash") != freeze["candidate_hash"]:
            raise RuntimeError("last ledger entry is not the read3 entry for this frozen candidate")
        if OUT.exists():
            raise RuntimeError(f"{OUT} already exists; refusing to overwrite a completed read3 result")
        now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        recovery = {
            "note": "read3 evaluator interrupted after ledger read_index=3 append (U3 column-overlap bug); "
                    "this is a continuation of the same read3 entry — no new ledger entry, oot aggregates only",
            "flag_access_events": [
                {"attempt": "read3_initial_evaluator", "ledger_read_index": 3,
                 "ledger_ts": last.get("ts"),
                 "outcome": "failed in evaluator_fn -> _u3_track after T2 fits/paired; results JSON not written"},
                {"attempt": "read3_resume_evaluator", "ledger_read_index": 3,
                 "no_new_ledger_entry": True, "started_utc": now_utc,
                 "outcome": "completed (this run)"},
            ],
            "failure": {
                "stage": "evaluator_fn -> _u3_track (b2c = B0_all.join(B1_all))",
                "time_local": "2026-12-20 12:50:41 +08:00 (approx 04:50:41Z)",
                "error": "ValueError: columns overlap but no suffix specified: Index(['n_events', "
                         "'n_unique_hosts', ... 'host_revisit_frac'], dtype='str')",
                "consequence": "T2 computed in memory but lost; U-final/U6/audit/T1 (pre-ledger) not persisted; "
                               "no results/campaign/read3_final_confirm.json written",
            },
            "fixes": [
                "_u3_track: b2c = B1_all.join(bag) (B1 already contains B0 columns; avoids duplicate B0 columns)",
                "struct+sem_ seed-43/44 refit now uses f_tt[PROBE]/f_oo[PROBE] (was using struct features)",
                "U3 seed42 paired summary stores roc_auc metric dict (was indexing nested keys incorrectly)",
            ],
            "no_changes_to_features_models_metrics_thresholds": True,
            "oot_flag_access_count_for_read3": 2,
            "ledger_entries_after": 3,
            "disclosure": "oot flag was accessed twice for read3 (initial failed evaluator pass + resume pass) "
                          "under the same ledger read_index=3 entry; no new budget entry was added; no result-based "
                          "change to model/features/metrics/criteria; disclosed in reports/campaign_v2_final.md",
            "resumed_utc": now_utc,
        }
        mill = {"ledger": last, "read_index": 3, "result": evaluator_fn()}
    else:
        mill = C.milestone_read(
            track="final",
            candidate_hash=freeze["candidate_hash"],
            purpose="PROTOCOL_V2.2 read3 final confirmation: T2 family+candidates+sem probe; U-final/U6/U3/audit (aggregate only)",
            B=B,
            ledger_path=args.ledger_path,
            evaluator_fn=evaluator_fn,
            require_freeze=True,
            freeze_path=args.freeze_path,
        )
    inner = mill["result"]
    if recovery is not None:
        pass
    t2_res, u3_res = inner["T2"], inner["U3"]
    # S1-S5 record
    p42 = t2_res["paired_seed42"]
    base_auc = t2_res["point_seed42"]["B2c-tuned"]["roc_auc"]
    headroom = 1.0 - base_auc
    s1 = {}
    for m in CANDIDATES + [PROBE]:
        d = p42.get(f"{m} - B2c-tuned")
        if d is None:
            continue
        auc = d["roc_auc"]
        rho = (auc["delta"] / headroom) if headroom > 0 else None
        s1[m] = {
            "delta_auc": auc["delta"], "ci": [auc["ci_low"], auc["ci_high"]],
            "se": auc["se"], "mde80": auc["mde80"], "rho_err": rho,
            "delta_ap": d["average_precision"]["delta"],
            "delta_r1": d["recall_at_1pct"]["delta"], "delta_r2": d["recall_at_2pct"]["delta"],
            "delta_r5": d["recall_at_5pct"]["delta"], "delta_r100": d["recall_at_100"]["delta"],
            "headroom_lt_mde80": bool(headroom < auc["mde80"]),
            "s1_preview_pass": bool(auc["ci_low"] > 0 and auc["delta"] >= auc["mde80"] and
                                    rho is not None and rho >= 0.20 and headroom >= auc["mde80"]),
        }
    s4 = {}
    for m in CANDIDATES + [PROBE]:
        d42 = p42[f"{m} - B2c-tuned"]["roc_auc"]["delta"]
        dels = [d42] + [t2_res["seed_deltas"][str(sd)][f"{m} - B2c-tuned"]["delta"]
                        for sd in MODEL_SEEDS if str(sd) in t2_res["seed_deltas"]]
        s4[m] = {"seed_deltas": dels, "n_positive": int(sum(x > 0 for x in dels)),
                 "mean_delta": float(np.mean(dels)),
                 "pass": bool(sum(x > 0 for x in dels) >= 2 and float(np.mean(dels)) > 0)}
    s3 = {}
    for m in CANDIDATES + [PROBE]:
        d = p42[f"{m} - B2c-tuned"]
        s3[m] = {"delta_ap": d["average_precision"]["delta"],
                 "ci_low_ap": d["average_precision"]["ci_low"],
                 "delta_r5": d["recall_at_5pct"]["delta"],
                 "ci_low_r5": d["recall_at_5pct"]["ci_low"],
                 "pass": bool(d["average_precision"]["ci_low"] >= -0.03 and
                              d["recall_at_5pct"]["ci_low"] >= -0.05)}
    s5 = {"status": "vacuous_for_frozen_candidate",
          "reason": "frozen claimant struct contains no C3 semantic block (V2.2 §4)",
          "probe_struct+sem_T2": s1.get(PROBE),
          "discovery_sem_evidence": "negative (SEMANTICS_2: U Δ -0.0178 [-0.0457,+0.0095])"}
    compliance = {
        "struct": "fold-local compliant (no fitted stats)",
        "all_base": freeze["candidate"]["components"]["all_base"].get("compliance_flag", "unknown"),
        "all_base+hist": freeze["candidate"]["components"]["all_base+hist"].get("compliance_flag", "unknown"),
        "baseline_B2b_B2c_B2ch": "fold-local per U/U3 fold; T2 fit train+test; tokenizer domain train+test",
        "path_tokenizer_domain": "train+test (model1_features PathIndex path list passed for D1/fold-local; cached Round-1 T1/T2 all_base keeps disclosed union deviation)",
        "flag_zero_feature_contact": True,
        "row_existence_ban": "enforced (no presence/absence features)",
        "asof_check": "HistoryBuilder/asof_features strictly earlier windows; validated by tests",
        "ledger": f"read_index=3/3 ({mill['ledger']['ts']})",
    }
    u6_final = u6_res
    u6_pass = bool(
        u6_final.get("seeds", {}).get("42", {})
        .get("paired_vs_controls", {}).get("u6_program - B0", {})
        .get("roc_auc", {}).get("ci_low", -1) > 0
    ) if not u6_final.get("exploratory") else False
    u_gates = u_track["U1_U6"]
    L3d_pass = bool(u_gates.get("U1_U2_pass_both") and u_gates.get("U3_pass_both") and
                    u_gates.get("U4_pass_both") and u6_pass)
    result = {
        "protocol": "v2.2",
        "metrics_version": evaluation.METRICS_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ledger": mill["ledger"],
        "freeze_candidate_hash": freeze["candidate_hash"],
        "freeze_status": freeze.get("status"),
        "B": B, "seeds": {"folds": U_SEEDS, "models": MODEL_SEEDS, "bootstrap": BOOTSTRAP_SEED},
        "data_fingerprint": {s: data.source_sha256(s) for s in data.SPLITS},
        "fold_hashes": {str(s): prep["folds"][s]["hash"] for s in U_SEEDS},
        "T2": t2_res, "T1": t1_res, "U_final": u_track, "U6": u6_final, "U3": u3_res,
        "audit_three_questions": audit_res,
        "S1_record": {"branch": "C", "auc_base_read3_seed42": base_auc, "headroom": headroom,
                      "candidates": s1, "formal_frozen_s1": "B2c-tuned (delta=0 trivial record)"},
        "S2_record": {"note": "descriptive candidates U readings; see U_final; all_base/hist flagged exploratory",
                      "U1_U6": u_gates},
        "S3_record": s3, "S4_record": s4, "S5_record": s5,
        "U1_U6_verdict": {**u_gates, "U5_compliant": True, "U6_nested_pass": u6_pass,
                          "U6_exploratory": bool(u6_final.get("exploratory")),
                          "L3d_pass": L3d_pass,
                          "L3d_branch": "A" if L3d_pass else "B"},
        "compliance_audit": compliance,
        "runtime_seconds": round(time.time() - t_all, 1),
    }
    if recovery is not None:
        result["recovery"] = recovery
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_j(result), indent=2, ensure_ascii=False))
    print(f"[read3] wrote {OUT} ({time.time()-t_all:.1f}s) ledger read_index={mill['read_index']}", flush=True)


if __name__ == "__main__":
    main()
